"""Three-scenario negative-binomial single-cell assumption-breaking stress suite.

Probes the empirical breaking points of CalGEP's three core assumptions using discrete
negative-binomial count generation followed by library-size log(1 + CP10K) normalization
(keeping the calgep/ core library strictly untouched; zero external datasets required):

  1. Scenario 1 — Nonlinear Michaelis-Menten expression saturation (additive assumption):
     Applies r_tilde = r / (1 + gamma * r) to CP10K rates before NB sampling, calibrated so
     95th-percentile reference marker rates are compressed by {0%, 20%, 50%, 70%, 80%}.
     Runs both matched-protocol saturation (both Y and X saturated; k_new in {0, 1}) and a
     query-only saturation mismatch arm (Y linear, X saturated; k_new = 0).

  2. Scenario 2 — Extreme sparsity and ultra-low UMI depth (residual tails & k-NN weights):
     4 x 3 grid over median library depth in {4000, 1000, 500, 200} UMI and NB dispersion in
     {0.35, 0.80, 1.50} for both k_new = 0 and k_new = 1, plus a density-ratio weighting
     sensitivity contrast across k_nn in {0 (uniform), 15 (default), 30} with Kish N_e / N_0.

  3. Scenario 3 — Collinear donor batch effects & affected-donor sparsity (identifiability):
     Multi-donor NB cohorts (D_ref = 8, D_q = 8, 180 cells/donor) with exchangeable per-donor
     structured batch shifts having controlled gene-level cosine rho in {0.0, 0.3, 0.6, 0.9}
     with W*, crossed against m in {1, 2, 4, 8} affected query donors (plus k_new = 0 nulls).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch
from calgep.core import _compute_usage_match_weights, sketch_mean_vector
from benchmarks.lib import (
    eval_unsupervised_anomaly_prauc,
    fit_calgep_fixed_k,
    fit_fixed_h_mcr_als,
    novelty_norm_scores,
    ref_gene_mask,
    reference_q_residual_gate,
    res_path,
    screenot_k,
)


def _norm_log1p(mat: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    rs = np.maximum(mat.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(mat / rs * target_sum)


def _fit_ref_nmf(X_ref: np.ndarray, k_ref: int, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        nmf = NMF(n_components=k_ref, init="nndsvda", max_iter=200, random_state=seed)
        nmf.fit(X_ref)
    H = nmf.components_.astype(np.float64, copy=True)
    norms = np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    return H / norms


def _build_base_programs(
    n_genes: int,
    k_ref: int,
    overlap_frac: float,
    seed: int,
    *,
    w_add_cp10k_sum: float = 900.0,
    bystander_coupled: bool = True,
) -> dict[str, Any]:
    """Build baseline gene rates, K reference fold-change profiles, and 1 overlapping novel program."""
    rng = np.random.default_rng(seed)
    base_rate = rng.lognormal(mean=-1.2, sigma=0.65, size=n_genes)

    markers_per_ref = 45
    markers_per_new = 50
    gene_pool = rng.permutation(n_genes)
    H_fc = np.ones((k_ref, n_genes), dtype=np.float64)
    ref_marker_sets = []
    cursor = 0
    for k in range(k_ref):
        m_g = gene_pool[cursor : cursor + markers_per_ref]
        cursor += markers_per_ref
        ref_marker_sets.append(m_g)
        H_fc[k, m_g] = rng.lognormal(mean=1.45, sigma=0.32, size=markers_per_ref) + 1.2

    H_prob = H_fc * base_rate[None, :]
    H_prob /= H_prob.sum(axis=1, keepdims=True)
    H_cp10k = H_prob * 1e4

    # Novel program sharing overlap_frac of its 50 markers with correlated bystander reference program(s)
    n_shared = int(round(markers_per_new * overlap_frac))
    n_unique = markers_per_new - n_shared
    if bystander_coupled:
        # Concentrate shared markers onto bystander reference program 1 (mirroring CD14+ -> FCGR3A+ leakage)
        shared_pool = ref_marker_sets[1] if n_shared <= len(ref_marker_sets[1]) else np.concatenate(ref_marker_sets[1:3])
    else:
        shared_pool = np.concatenate(ref_marker_sets[: min(3, k_ref)])
    shared_genes = rng.choice(shared_pool, size=n_shared, replace=False)
    unused_genes = gene_pool[cursor:]
    unique_genes = rng.choice(unused_genes, size=n_unique, replace=False)

    w_fc = np.zeros(n_genes, dtype=np.float64)
    w_fc[shared_genes] = rng.lognormal(mean=1.35, sigma=0.28, size=n_shared) + 1.2
    w_fc[unique_genes] = rng.lognormal(mean=1.35, sigma=0.28, size=n_unique) + 1.2
    w_add_cp10k = w_fc * base_rate
    w_add_cp10k = w_add_cp10k / max(float(w_add_cp10k.sum()), 1e-12) * float(w_add_cp10k_sum)

    # Reference 95th-percentile marker CP10K rate for interpretable Michaelis-Menten saturation calibration
    marker_rates = np.concatenate([H_cp10k[k, ref_marker_sets[k]] for k in range(k_ref)])
    r95_marker = float(np.percentile(marker_rates, 95))

    return {
        "H_cp10k": H_cp10k,
        "w_add_cp10k": w_add_cp10k,
        "ref_marker_sets": ref_marker_sets,
        "novel_markers": np.sort(np.concatenate([shared_genes, unique_genes])),
        "r95_marker": r95_marker,
    }


def _apply_saturation(rate_cp10k: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0.0:
        return rate_cp10k
    return rate_cp10k / (1.0 + gamma * rate_cp10k)


def _sample_nb_from_rates(
    rate_cp10k: np.ndarray,
    lib_sizes: np.ndarray,
    dispersion: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    probs = rate_cp10k / np.maximum(rate_cp10k.sum(axis=1, keepdims=True), 1e-12)
    lam = probs * lib_sizes[:, None]
    shape = 1.0 / max(float(dispersion), 1e-6)
    gamma_rate = rng.gamma(shape=shape, scale=lam / shape)
    counts = rng.poisson(gamma_rate).astype(np.float64)
    return _norm_log1p(counts), counts


def _best_w_cosine(H_new: np.ndarray, w_true_unit: np.ndarray) -> float:
    if H_new is None or H_new.shape[0] == 0:
        return 0.0
    wn = np.linalg.norm(H_new, axis=1)
    best = 0.0
    for j in range(H_new.shape[0]):
        if wn[j] > 1e-12:
            c = float(np.dot(H_new[j] / wn[j], w_true_unit))
            if c > best:
                best = c
    return best


def _active_c_nrmse(C_est: np.ndarray, C_true: np.ndarray, active_mask: np.ndarray) -> float:
    if not np.any(active_mask):
        return float(np.linalg.norm(C_est - C_true) / max(float(np.linalg.norm(C_true)), 1e-12))
    return float(
        np.linalg.norm(C_est[active_mask] - C_true[active_mask])
        / max(float(np.linalg.norm(C_true[active_mask])), 1e-12)
    )


def _max_hw_cos(H_ref: np.ndarray, H_new: np.ndarray) -> float:
    if H_new is None or H_new.shape[0] == 0:
        return 0.0
    wn = np.maximum(np.linalg.norm(H_new, axis=1, keepdims=True), 1e-12)
    return float(np.max(np.abs(H_ref @ (H_new / wn).T)))


def _eval_gates_and_solvers(
    X_ref: np.ndarray,
    X_q: np.ndarray,
    X_q_clean_exp: np.ndarray,
    w_true_unit: np.ndarray,
    active_mask: np.ndarray,
    k_ref: int,
    seed: int,
    *,
    ref_donors: np.ndarray | None = None,
    query_donors: np.ndarray | None = None,
    n_neighbors: int = 15,
    enable_usage_matching: bool = True,
    run_solvers: bool = True,
) -> dict[str, Any]:
    """Run reference-only gene filter, NMF, Stage-2 gates (CalGEP, Ref-Q, ScreeNOT), and Stage-3 solvers."""
    gmask = ref_gene_mask(X_ref, min_frac=0.01)
    Xr = X_ref[:, gmask]
    Xq = X_q[:, gmask]
    Xq_clean = X_q_clean_exp[:, gmask]
    w_true = w_true_unit[gmask]
    w_norm = float(np.linalg.norm(w_true))
    if w_norm > 1e-12:
        w_true = w_true / w_norm

    H_ref = _fit_ref_nmf(Xr, k_ref=k_ref, seed=seed)
    C_true = fit_nnls_batch(Xq_clean, H_ref)
    C_nnls = fit_nnls_batch(Xq, H_ref)

    sketch = build_reference_sketch(
        Xr,
        H_ref,
        ref_donors=ref_donors,
        enable_usage_matching=bool(enable_usage_matching),
        seed=seed,
    )
    k_nn_use = max(int(n_neighbors), 1)
    res_cal = fit_calgep(
        Xq,
        H_ref,
        ref_sketch=sketch,
        query_donors=query_donors,
        alpha=0.01,
        n_neighbors=k_nn_use,
        ortho_beta=1.0,
        n_draws=200,
        seed=seed,
    )
    k_hat = int(res_cal["k_new"])
    s1_over_tau = float(res_cal["singular_values"][0] / max(float(res_cal["null_threshold"]), 1e-12))

    # Exact same usage weights & centered residual R for matched Reference Q-gate & ScreeNOT
    match_feat = sketch.get("match_features")
    if enable_usage_matching and match_feat is not None:
        knn_c = sketch.get("knn_cache")
        if knn_c is not None and int(knn_c.get("n_neighbors", -1)) != k_nn_use:
            knn_c = None
        w_vec = _compute_usage_match_weights(
            C_nnls,
            match_feat,
            n_neighbors=k_nn_use,
            append_l1=bool(sketch.get("match_append_l1", True)),
            knn_cache=knn_c,
        )
    else:
        w_vec = np.full(Xr.shape[0], 1.0 / float(Xr.shape[0]), dtype=np.float64)
    n_eff_ratio = float((1.0 / max(float(np.sum(w_vec * w_vec)), 1e-12)) / max(float(Xr.shape[0]), 1.0))
    mu_hat = sketch_mean_vector(sketch, ref_weights=w_vec)
    R_q = Xq - C_nnls @ H_ref - mu_hat[None, :]

    q_res = reference_q_residual_gate(
        R_q,
        sketch,
        ref_weights=w_vec,
        query_donors=query_donors,
        n_draws=200,
        alpha=0.01,
        seed=seed,
    )
    sc_k, _, _, _ = screenot_k(R_q, k_cap=20)

    out: dict[str, Any] = {
        "n_genes_kept": int(np.sum(gmask)),
        "neff_ratio": n_eff_ratio,
        "calgep_k": k_hat,
        "calgep_trig": int(k_hat > 0),
        "calgep_s1_over_tau": s1_over_tau,
        "ref_q_trig": int(q_res["triggered"]),
        "screenot_trig": int(sc_k > 0),
        "screenot_k": int(sc_k),
    }

    has_pos = bool(np.any(active_mask))
    base_rate = float(np.mean(active_mask)) if has_pos else 0.0

    # Active-cell novelty PR-AUC (NaN if null)
    if has_pos:
        sc_cal = novelty_norm_scores(res_cal["C_new"], res_cal["H_new"]) if k_hat > 0 else np.zeros(Xq.shape[0])
        out["calgep_prauc"] = float(eval_unsupervised_anomaly_prauc(sc_cal, active_mask.astype(int))) if k_hat > 0 else base_rate
    else:
        out["calgep_prauc"] = np.nan

    out["nnls_c_nrmse"] = _active_c_nrmse(C_nnls, C_true, active_mask)
    out["calgep_c_nrmse"] = _active_c_nrmse(res_cal["C_ref"], C_true, active_mask)
    out["calgep_w_cos"] = _best_w_cosine(res_cal["H_new"], w_true) if k_hat > 0 else 0.0
    out["calgep_max_hw"] = _max_hw_cos(H_ref, res_cal["H_new"]) if k_hat > 0 else 0.0

    if run_solvers:
        if k_hat > 0:
            res_b0 = fit_calgep_fixed_k(
                Xq, H_ref, k_new=k_hat, C_ref0=C_nnls, mu_ref=mu_hat, ortho_beta=0.0, seed=seed
            )
            res_mcr = fit_fixed_h_mcr_als(
                Xq, H_ref, k_new=k_hat, C_ref0=C_nnls, mu_ref=mu_hat, seed=seed
            )
            out["beta0_c_nrmse"] = _active_c_nrmse(res_b0["C_ref"], C_true, active_mask)
            out["beta0_w_cos"] = _best_w_cosine(res_b0["H_raw"], w_true)
            out["beta0_max_hw"] = _max_hw_cos(H_ref, res_b0["H_raw"])
            out["mcr_c_nrmse"] = _active_c_nrmse(res_mcr["C_ref"], C_true, active_mask)
            out["mcr_w_cos"] = _best_w_cosine(res_mcr["H_raw"], w_true)
            out["mcr_max_hw"] = _max_hw_cos(H_ref, res_mcr["H_raw"])
        else:
            out["beta0_c_nrmse"] = out["nnls_c_nrmse"]
            out["beta0_w_cos"] = 0.0
            out["beta0_max_hw"] = 0.0
            out["mcr_c_nrmse"] = out["nnls_c_nrmse"]
            out["mcr_w_cos"] = 0.0
            out["mcr_max_hw"] = 0.0

    return out


# ==============================================================================
# Scenario 1: Nonlinear Michaelis-Menten Expression Saturation
# ==============================================================================
def _worker_saturation(args: tuple[int, float, str, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed, comp_frac, mode, k_new = args

    n_ref, n_q, n_genes, k_ref = 1200, 1200, 1000, 6
    prog = _build_base_programs(
        n_genes=n_genes, k_ref=k_ref, overlap_frac=0.50, seed=1000 + seed,
        w_add_cp10k_sum=1100.0, bystander_coupled=True,
    )
    H_cp10k = prog["H_cp10k"]
    w_add = prog["w_add_cp10k"]
    r95 = prog["r95_marker"]
    gamma_q = (comp_frac / (1.0 - comp_frac)) / max(r95, 1e-12) if comp_frac > 0.0 else 0.0
    gamma_ref = gamma_q if mode == "matched_protocol" else 0.0

    rng = np.random.default_rng(2000 + seed * 31 + int(round(comp_frac * 100)) + k_new * 7)
    ct_ref = rng.integers(0, k_ref, size=n_ref)
    rate_ref = _apply_saturation(H_cp10k[ct_ref], gamma_ref)
    lib_ref = rng.lognormal(mean=np.log(3600.0), sigma=0.35, size=n_ref)
    X_ref, _ = _sample_nb_from_rates(rate_ref, lib_ref, dispersion=0.35, rng=rng)

    ct_q = rng.integers(0, k_ref, size=n_q)
    rate_q_clean = _apply_saturation(H_cp10k[ct_q], gamma_q)
    X_q_clean_exp = _norm_log1p(rate_q_clean)

    active_mask = np.zeros(n_q, dtype=bool)
    rate_q_raw = H_cp10k[ct_q].copy()
    if k_new > 0:
        # Activate on lineages 0 and 2 (distinct from bystander lineage 1 sharing 50% of novel markers)
        elig = np.where(np.isin(ct_q, [0, 2]))[0]
        n_act = min(int(round(0.28 * n_q)), len(elig))
        act_idx = rng.choice(elig, size=n_act, replace=False)
        active_mask[act_idx] = True
        u_amp = np.clip(rng.normal(loc=1.0, scale=0.18, size=n_act), 0.55, 1.55)
        rate_q_raw[act_idx] += u_amp[:, None] * w_add[None, :]

    rate_q_sat = _apply_saturation(rate_q_raw, gamma_q)
    X_q_act_exp = _norm_log1p(rate_q_sat)
    if k_new > 0:
        delta_exp = np.maximum(X_q_act_exp[active_mask].mean(axis=0) - X_q_clean_exp[active_mask].mean(axis=0), 0.0)
        w_true_unit = delta_exp / max(float(np.linalg.norm(delta_exp)), 1e-12)
    else:
        w_true_unit = np.zeros(n_genes, dtype=np.float64)

    lib_q = rng.lognormal(mean=np.log(3600.0), sigma=0.35, size=n_q)
    X_q, counts_q = _sample_nb_from_rates(rate_q_sat, lib_q, dispersion=0.35, rng=rng)

    res = _eval_gates_and_solvers(
        X_ref,
        X_q,
        X_q_clean_exp,
        w_true_unit,
        active_mask,
        k_ref=k_ref,
        seed=seed,
        run_solvers=(k_new > 0),
    )
    res.update({
        "scenario": "nonlinear_saturation",
        "mode": mode,
        "seed": seed,
        "comp_frac": comp_frac,
        "gamma": gamma_q,
        "k_new_true": k_new,
        "zero_frac": float(np.mean(counts_q == 0.0)),
    })
    return res


def run_scenario_saturation(n_seeds: int = 5, max_workers: int = 8) -> pd.DataFrame:
    tasks: list[tuple[int, float, str, int]] = []
    comp_grid = [0.0, 0.20, 0.50, 0.70, 0.80]
    for comp in comp_grid:
        for k_new in (0, 1):
            for s in range(n_seeds):
                tasks.append((s, comp, "matched_protocol", k_new))
    # Query-only saturation mismatch arm (Y linear, X saturated, k_new=0)
    for comp in (0.20, 0.50, 0.70, 0.80):
        for s in range(n_seeds):
            tasks.append((s, comp, "query_only_mismatch", 0))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_worker_saturation, tasks))
    df = pd.DataFrame(rows).sort_values(["mode", "k_new_true", "comp_frac", "seed"]).reset_index(drop=True)
    out_p = res_path("synthetic_stress_saturation.csv")
    df.to_csv(out_p, index=False)
    print(f"[Scenario 1] Saved {len(df)} rows -> {out_p}")
    return df


# ==============================================================================
# Scenario 2: Extreme Sparsity & Ultra-Low UMI Depth (+ k-NN Weighting Audit)
# ==============================================================================
def _worker_sparsity(args: tuple[int, float, float, int, int, bool]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed, median_umi, dispersion, k_new, k_nn, use_match = args

    n_ref, n_q, n_genes, k_ref = 1200, 1200, 1000, 6
    prog = _build_base_programs(
        n_genes=n_genes, k_ref=k_ref, overlap_frac=0.35, seed=3000 + seed,
        w_add_cp10k_sum=880.0, bystander_coupled=True,
    )
    H_cp10k = prog["H_cp10k"]
    w_add = prog["w_add_cp10k"]

    rng = np.random.default_rng(4000 + seed * 37 + int(median_umi) + int(round(dispersion * 100)) + k_new * 13)
    ct_ref = rng.integers(0, k_ref, size=n_ref)
    lib_ref = rng.lognormal(mean=np.log(median_umi), sigma=0.35, size=n_ref)
    X_ref, _ = _sample_nb_from_rates(H_cp10k[ct_ref], lib_ref, dispersion=dispersion, rng=rng)

    ct_q = rng.integers(0, k_ref, size=n_q)
    rate_q_clean = H_cp10k[ct_q].copy()
    X_q_clean_exp = _norm_log1p(rate_q_clean)

    active_mask = np.zeros(n_q, dtype=bool)
    rate_q = rate_q_clean.copy()
    if k_new > 0:
        elig = np.where(np.isin(ct_q, [0, 2]))[0]
        n_act = min(int(round(0.25 * n_q)), len(elig))
        act_idx = rng.choice(elig, size=n_act, replace=False)
        active_mask[act_idx] = True
        u_amp = np.clip(rng.normal(loc=1.0, scale=0.18, size=n_act), 0.55, 1.55)
        rate_q[act_idx] += u_amp[:, None] * w_add[None, :]
        X_q_act_exp = _norm_log1p(rate_q)
        delta_exp = np.maximum(X_q_act_exp[active_mask].mean(axis=0) - X_q_clean_exp[active_mask].mean(axis=0), 0.0)
        w_true_unit = delta_exp / max(float(np.linalg.norm(delta_exp)), 1e-12)
    else:
        w_true_unit = np.zeros(n_genes, dtype=np.float64)

    lib_q = rng.lognormal(mean=np.log(median_umi), sigma=0.35, size=n_q)
    X_q, counts_q = _sample_nb_from_rates(rate_q, lib_q, dispersion=dispersion, rng=rng)

    res = _eval_gates_and_solvers(
        X_ref,
        X_q,
        X_q_clean_exp,
        w_true_unit,
        active_mask,
        k_ref=k_ref,
        seed=seed,
        n_neighbors=max(k_nn, 1),
        enable_usage_matching=use_match,
        run_solvers=(k_new > 0 and k_nn == 15 and use_match),
    )
    res.update({
        "scenario": "extreme_sparsity",
        "seed": seed,
        "median_umi": int(median_umi),
        "dispersion": dispersion,
        "k_new_true": k_new,
        "knn_setting": ("uniform_off" if not use_match else f"knn_{k_nn}"),
        "zero_frac": float(np.mean(counts_q == 0.0)),
        "obs_median_umi": float(np.median(counts_q.sum(axis=1))),
    })
    return res


def run_scenario_sparsity(n_seeds: int = 5, max_workers: int = 8) -> pd.DataFrame:
    tasks: list[tuple[int, float, float, int, int, bool]] = []
    # Main 4 x 3 depth x dispersion grid at canonical k_nn = 15
    for umi in (4000, 1000, 500, 200):
        for disp in (0.35, 0.80, 1.50):
            for k_new in (0, 1):
                for s in range(n_seeds):
                    tasks.append((s, float(umi), float(disp), k_new, 15, True))

    # k_nn weighting sensitivity contrast (uniform off vs. k_nn=30) at 4000, 500, 200 UMI
    for umi in (4000, 500, 200):
        for disp in (0.35, 1.50):
            for k_new in (0, 1):
                for k_nn, use_m in ((0, False), (30, True)):
                    for s in range(n_seeds):
                        tasks.append((s, float(umi), float(disp), k_new, k_nn, use_m))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_worker_sparsity, tasks))
    df = pd.DataFrame(rows).sort_values(["knn_setting", "k_new_true", "median_umi", "dispersion", "seed"]).reset_index(drop=True)
    out_p = res_path("synthetic_stress_sparsity.csv")
    df.to_csv(out_p, index=False)
    print(f"[Scenario 2] Saved {len(df)} rows -> {out_p}")
    return df


# ==============================================================================
# Scenario 3: Collinear Donor Batch Effect & Affected-Donor Sparsity
# ==============================================================================
def _worker_collinear(args: tuple[int, float, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed, rho_batch, m_affected = args

    n_donors = 8
    cells_per_donor = 180
    n_ref = n_donors * cells_per_donor
    n_q = n_donors * cells_per_donor
    n_genes = 1000
    k_ref = 6
    k_new = 1 if m_affected > 0 else 0

    prog = _build_base_programs(
        n_genes=n_genes, k_ref=k_ref, overlap_frac=0.40, seed=5000 + seed,
        w_add_cp10k_sum=1750.0, bystander_coupled=True,
    )
    H_cp10k = prog["H_cp10k"]
    w_add = prog["w_add_cp10k"]

    # Construct unit novel log-shift direction and an exact-cosine rho_batch structured donor batch direction
    rng_dir = np.random.default_rng(6000 + seed * 17)
    base_mean = H_cp10k.mean(axis=0)
    v_new_raw = np.log1p(base_mean + w_add) - np.log1p(base_mean)
    v_new = v_new_raw / max(float(np.linalg.norm(v_new_raw)), 1e-12)

    # Sparse orthogonal direction on non-novel genes with matching L2 spread (50 genes)
    non_nov = np.setdiff1d(np.arange(n_genes), prog["novel_markers"])
    ortho_genes = rng_dir.choice(non_nov, size=50, replace=False)
    v_orth = np.zeros(n_genes, dtype=np.float64)
    v_orth[ortho_genes] = rng_dir.normal(loc=0.0, scale=1.0, size=50)
    v_orth -= float(np.dot(v_orth, v_new)) * v_new
    v_orth /= max(float(np.linalg.norm(v_orth)), 1e-12)

    v_batch = rho_batch * v_new + np.sqrt(max(1.0 - rho_batch * rho_batch, 0.0)) * v_orth
    v_batch /= max(float(np.linalg.norm(v_batch)), 1e-12)

    rng = np.random.default_rng(7000 + seed * 43 + int(round(rho_batch * 100)) * 7 + m_affected)

    def _draw_donor_scales(d_count: int) -> np.ndarray:
        # Exchangeable per-donor structured batch + isotropic gene-level donor variation
        z_d = rng.normal(loc=0.0, scale=1.0, size=(d_count, 1))
        eps_d = rng.normal(loc=0.0, scale=0.14, size=(d_count, n_genes))
        # Realistic strong structured donor batch (per-gene SD ~0.44 in log space) competing with W*
        log_shift = 0.44 * np.sqrt(50.0) * (z_d * v_batch[None, :]) + eps_d
        return np.exp(np.clip(log_shift, -1.8, 1.8))

    ref_scales = _draw_donor_scales(n_donors)
    q_scales = _draw_donor_scales(n_donors)

    ref_donors = np.repeat(np.arange(n_donors), cells_per_donor)
    q_donors = np.repeat(np.arange(n_donors), cells_per_donor)

    ct_ref = rng.integers(0, k_ref, size=n_ref)
    rate_ref = H_cp10k[ct_ref] * ref_scales[ref_donors]
    lib_ref = rng.lognormal(mean=np.log(3600.0), sigma=0.35, size=n_ref)
    X_ref, _ = _sample_nb_from_rates(rate_ref, lib_ref, dispersion=0.35, rng=rng)

    ct_q = rng.integers(0, k_ref, size=n_q)
    rate_q_clean = H_cp10k[ct_q] * q_scales[q_donors]
    X_q_clean_exp = _norm_log1p(rate_q_clean)

    active_mask = np.zeros(n_q, dtype=bool)
    rate_q = rate_q_clean.copy()
    if m_affected > 0:
        aff_donors = rng.choice(n_donors, size=m_affected, replace=False)
        for d_id in aff_donors:
            d_elig = np.where((q_donors == d_id) & np.isin(ct_q, [0, 1, 2]))[0]
            n_act_d = min(int(round(0.50 * cells_per_donor)), len(d_elig))
            if n_act_d > 0:
                chosen = rng.choice(d_elig, size=n_act_d, replace=False)
                active_mask[chosen] = True
        n_act_tot = int(np.sum(active_mask))
        u_amp = np.clip(rng.normal(loc=1.0, scale=0.18, size=n_act_tot), 0.55, 1.55)
        rate_q[active_mask] += (u_amp[:, None] * w_add[None, :]) * q_scales[q_donors[active_mask]]
        X_q_act_exp = _norm_log1p(rate_q)
        delta_exp = np.maximum(X_q_act_exp[active_mask].mean(axis=0) - X_q_clean_exp[active_mask].mean(axis=0), 0.0)
        w_true_unit = delta_exp / max(float(np.linalg.norm(delta_exp)), 1e-12)
    else:
        w_true_unit = np.zeros(n_genes, dtype=np.float64)

    lib_q = rng.lognormal(mean=np.log(3600.0), sigma=0.35, size=n_q)
    X_q, _ = _sample_nb_from_rates(rate_q, lib_q, dispersion=0.35, rng=rng)

    # Primary: Donor-Block CalGEP + matched Donor-Block Ref-Q + ScreeNOT + Stage-3 solvers
    res = _eval_gates_and_solvers(
        X_ref,
        X_q,
        X_q_clean_exp,
        w_true_unit,
        active_mask,
        k_ref=k_ref,
        seed=seed,
        ref_donors=ref_donors,
        query_donors=q_donors,
        run_solvers=(k_new > 0),
    )

    # Comparator on identical X_ref/X_q: Cell-Level CalGEP (no donor-block resampling)
    gmask = ref_gene_mask(X_ref, min_frac=0.01)
    Xr = X_ref[:, gmask]
    Xq = X_q[:, gmask]
    H_ref = _fit_ref_nmf(Xr, k_ref=k_ref, seed=seed)
    sk_cell = build_reference_sketch(Xr, H_ref, ref_donors=None, seed=seed)
    res_cell = fit_calgep(Xq, H_ref, ref_sketch=sk_cell, query_donors=None, alpha=0.01, n_draws=200, seed=seed)
    res["cell_level_trig"] = int(res_cell["k_new"] > 0)
    res["cell_level_k"] = int(res_cell["k_new"])

    res.update({
        "scenario": "collinear_donor_batch",
        "seed": seed,
        "rho_batch": rho_batch,
        "m_affected": m_affected,
        "n_donors": n_donors,
        "k_new_true": k_new,
        "active_frac": float(np.mean(active_mask)),
    })
    return res


def run_scenario_collinear(n_seeds: int = 5, max_workers: int = 8) -> pd.DataFrame:
    tasks: list[tuple[int, float, int]] = []
    for rho in (0.0, 0.3, 0.6, 0.9):
        for m_aff in (0, 1, 2, 4, 8):
            for s in range(n_seeds):
                tasks.append((s, rho, m_aff))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_worker_collinear, tasks))
    df = pd.DataFrame(rows).sort_values(["m_affected", "rho_batch", "seed"]).reset_index(drop=True)
    out_p = res_path("synthetic_stress_collinear_batch.csv")
    df.to_csv(out_p, index=False)
    print(f"[Scenario 3] Saved {len(df)} rows -> {out_p}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="CalGEP 3-scenario NB breaking-point stress suite.")
    parser.add_argument("--suite", choices=["all", "saturation", "sparsity", "collinear"], default="all")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.suite in ("all", "saturation"):
        run_scenario_saturation(n_seeds=args.seeds, max_workers=args.workers)
    if args.suite in ("all", "sparsity"):
        run_scenario_sparsity(n_seeds=args.seeds, max_workers=args.workers)
    if args.suite in ("all", "collinear"):
        run_scenario_collinear(n_seeds=args.seeds, max_workers=args.workers)
    print(f"All requested NB breaking-point stress suites finished in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
