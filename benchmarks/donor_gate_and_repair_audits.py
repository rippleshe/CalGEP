"""Targeted first-principles audits:
1. Experiment 1A/1B: 8-fold donor-isolated Kang LODO 3-gate comparison (Full-Gene, Raw Sketch, BBP Sketch)
   plus exact-vs-sketch matched mean discrepancy across all 8 LODO folds and 19 covariate shifts.
2. Experiment 2: 8-fold Kang LODO & 27-condition Spike-In coordinate repair vs equal-strength centroid shrinkage
   control (strictly fitted on training donors, zero test leakage) with bidirectional monocyte precision/recall.
3. M1 Invariance & Cross-Init Stability: ||(UW)_i||_2 vs sum(U) ranking audit on L >= 2 queries plus 10-restart
   Hungarian-aligned dictionary/usage/invariant-score stability on Kang PBMC (L=2).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils.extmath import randomized_svd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, compute_novelty_score, fit_calgep, fit_nnls_batch, sketch_mean_vector, spectral_novelty_gate
from calgep.core import (
    _anova_donor_shrinkage_factors,
    _compute_usage_match_weights,
    _donor_block_null_s1,
    _make_residual_operator,
    _rsvd_operator,
    _run_anchored_cone_hals,
    _spectral_norm_ref,
)
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    build_reference_atlas,
    corr_signed,
    eval_ct_transfer,
    fit_fixed_h_mcr_als,
    fit_joint_mu_nmf,
    load_baron_donors,
    load_h5ad_filtered,
    load_kang_with_donors,
    ref_gene_mask,
    reference_q_residual_gate,
    res_path,
    screenot_k,
    slice_genes,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# Experiment 1A: 8-Fold Kang LODO 3-Gate Comparison + Exact vs Sketch Mean Audit
# =============================================================================

def _fullgene_donor_block_null_s1(
    R_ref: np.ndarray,
    ref_donors: np.ndarray,
    w_vec: np.ndarray,
    n_q: int,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact un-sketched full-gene ANOVA-inspired donor-block bootstrap (zero low-rank compression)."""
    d_arr = np.asarray(ref_donors).ravel()
    valid_ids = [did for did in np.unique(d_arr) if int(np.sum(d_arr == did)) >= 50]
    n_donors = len(valid_ids)
    n_ref, g = R_ref.shape

    codes = np.full(n_ref, -1, dtype=np.int32)
    d_counts = np.zeros(n_donors, dtype=np.float64)
    n_eff_d = np.zeros(n_donors, dtype=np.float64)
    donor_means = np.zeros((n_donors, g), dtype=np.float64)
    R_w = R_ref.copy()

    # Exact within-donor variance estimate across full gene space
    var_within_sum = 0.0
    n_valid = 0
    for idx_d, did in enumerate(valid_ids):
        m = d_arr == did
        nd = int(np.sum(m))
        codes[m] = idx_d
        d_counts[idx_d] = float(nd)
        n_valid += nd
        mu_unw = R_ref[m].mean(axis=0)
        var_within_sum += float(np.sum((R_ref[m] - mu_unw[None, :]) ** 2))

    mcs = var_within_sum / float(max(n_valid - n_donors, 1))
    valid_mask = codes >= 0
    w_db = np.where(valid_mask, w_vec, 0.0)
    ws = float(w_db.sum())
    w_db = (w_db / ws) if (ws > 0.0 and int(np.sum(w_db > 0.0)) >= 2) else (valid_mask.astype(np.float64) / float(valid_mask.sum()))

    for idx_d in range(n_donors):
        m = codes == idx_d
        wd = w_db[m]
        wds = float(wd.sum())
        wdn = (wd / wds) if wds > 0.0 else np.full(int(np.sum(m)), 1.0 / int(np.sum(m)), dtype=np.float64)
        mu_d = wdn @ R_ref[m]
        donor_means[idx_d] = mu_d
        R_w[m] -= mu_d[None, :]
        n_eff_d[idx_d] = max(1.0 / max(float(np.sum(wdn * wdn)), 1e-12), 1.0)

    offsets = donor_means - donor_means.mean(axis=0, keepdims=True)
    full_sq = np.sum(offsets * offsets, axis=1)
    psi_d, _ = _anova_donor_shrinkage_factors(full_sq, n_eff_d, n_eff_d, mcs, 0.0)
    d_shifts = offsets * psi_d[:, None]

    # Exact top singular value of each full-gene bootstrap draw via randomized SVD (n_iter=3)
    s_null = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        dq = int(rng.integers(0, n_donors))
        dr = rng.integers(0, n_donors, size=n_donors)
        d_net = d_shifts[dq] - d_shifts[dr].mean(axis=0)
        iq = rng.choice(n_ref, size=n_q, replace=True, p=w_db)
        R_b = R_w[iq] + d_net[None, :]
        _, sb, _ = randomized_svd(R_b, n_components=1, n_iter=3, random_state=int(rng.integers(0, 2**31 - 1)))
        s_null[b] = float(sb[0])
    return s_null


def _raw_sketch_donor_block_null_s1(
    sketch: dict,
    w_vec: np.ndarray,
    n_q: int,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Un-deflated Raw Sketch donor-block bootstrap (eta == 1, no BBP shrinkage, legacy quadrature)."""
    Z_global = sketch["Z_global"]
    perp_raw = sketch["cell_perp_sq"]
    r_use = Z_global.shape[1]
    codes = sketch["donor_codes"]
    d_counts = sketch["donor_counts"]
    G_pd = sketch["G_perp_donor"]
    mcs = float(sketch["mean_cell_sq"])
    mcs_sub = float(sketch.get("mean_cell_sq_sub", mcs))
    mcs_perp = float(sketch.get("mean_cell_sq_perp", 0.0))
    n_donors = len(d_counts)

    valid_mask = codes >= 0
    w_db = np.where(valid_mask, w_vec, 0.0)
    ws = float(w_db.sum())
    w_db = (w_db / ws) if (ws > 0.0 and int(np.sum(w_db > 0.0)) >= 2) else (valid_mask.astype(np.float64) / float(valid_mask.sum()))
    e_perp_db = max(float(np.sum(w_db * perp_raw)), 0.0)
    n_eff_db = max(int(np.floor(1.0 / max(float(np.sum(w_db * w_db)), 1e-12))), 2)

    Z_w = Z_global.copy()
    z_donor_means = np.zeros((n_donors, r_use), dtype=np.float64)
    n_eff_d = np.zeros(n_donors, dtype=np.float64)
    for idx_d in range(n_donors):
        m = codes == idx_d
        wd = w_db[m]
        wds = float(wd.sum())
        wdn = (wd / wds) if wds > 0.0 else np.full(int(np.sum(m)), 1.0 / int(np.sum(m)), dtype=np.float64)
        z_bar_d = wdn @ Z_global[m]
        z_donor_means[idx_d] = z_bar_d
        Z_w[m] -= z_bar_d[None, :]
        n_eff_d[idx_d] = max(1.0 / max(float(np.sum(wdn * wdn)), 1e-12), 1.0)

    z_offsets = z_donor_means - z_donor_means.mean(axis=0, keepdims=True)
    full_sq = np.sum(z_offsets * z_offsets, axis=1) + np.maximum(np.diag(G_pd), 0.0)
    psi_d, _ = _anova_donor_shrinkage_factors(full_sq, n_eff_d, d_counts.astype(np.float64), mcs_sub, mcs_perp)
    z_shifts = z_offsets * psi_d[:, None]
    evals_p, evecs_p = np.linalg.eigh(psi_d[:, None] * G_pd * psi_d[None, :])
    P_d = evecs_p * np.sqrt(np.maximum(evals_p, 0.0))[None, :]

    e_legacy = float(np.sqrt(max(e_perp_db * (1.0 + float(n_q) / float(n_eff_db)), 0.0)))
    s_null = np.empty(n_draws, dtype=np.float64)
    G_b = np.empty((r_use + n_donors, r_use + n_donors), dtype=np.float64)
    for b in range(n_draws):
        d_q = rng.integers(0, n_donors, size=1)
        d_r = rng.integers(0, n_donors, size=n_donors)
        z_bar_r = z_shifts[d_r].mean(axis=0)
        p_bar_r = P_d[d_r].mean(axis=0)
        m_tot = rng.multinomial(n_q, w_db).astype(np.float64)
        Zw_sums = (m_tot @ Z_w)[None, :]
        Zd_mat = z_shifts[d_q] - z_bar_r[None, :]
        Pd_mat = P_d[d_q] - p_bar_r[None, :]
        q_cnt = np.array([float(n_q)])
        G_b[:r_use, :r_use] = (
            (Z_w.T * m_tot[None, :]) @ Z_w
            + (Zw_sums.T @ Zd_mat)
            + (Zd_mat.T @ Zw_sums)
            + ((Zd_mat * q_cnt[:, None]).T @ Zd_mat)
        )
        cross_zp = Zw_sums.T @ Pd_mat + Zd_mat.T @ (q_cnt[:, None] * Pd_mat)
        G_b[:r_use, r_use:] = cross_zp
        G_b[r_use:, :r_use] = cross_zp.T
        G_b[r_use:, r_use:] = Pd_mat.T @ (q_cnt[:, None] * Pd_mat)
        sz_sq = max(float(np.linalg.eigvalsh(G_b)[-1]), 0.0)
        s_null[b] = float(np.hypot(np.sqrt(sz_sq), e_legacy))
    return s_null


def _lodo_gate_donor_worker(d_idx: int) -> list[dict]:
    """Run strict donor-isolated 3-gate + mean discrepancy audit for one held-out Kang donor."""
    os.environ["OMP_NUM_THREADS"] = "2"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond = obs_k["condition"].astype(str).values
    donors = obs_k["donor"].astype(str).values
    uniq_d = sorted(np.unique(donors))
    held_d = uniq_d[d_idx]

    rng = np.random.default_rng(4100 + d_idx)
    ref_pool = np.where((cond == "control") & (donors != held_d))[0]
    ref_idx = rng.choice(ref_pool, size=min(4000, len(ref_pool)), replace=False) if len(ref_pool) > 4000 else ref_pool
    ctrl_d = np.where((cond == "control") & (donors == held_d))[0]
    stim_d = np.where((cond == "stimulated") & (donors == held_d))[0]

    # Strict reference-only gene filter, NMF dictionary, full R_ref, and compressed ReferenceSketch
    gm = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_k[ref_idx], gm, to_dense_f64=True)
    d_ref = donors[ref_idx]
    C_ref, H_ref, R_ref = build_reference_atlas(X_ref, k_ref=7, seed=42)
    sk_bbp = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=d_ref, seed=42)

    X_cd = slice_genes(X_k[ctrl_d], gm, to_dense_f64=True)
    X_sd = slice_genes(X_k[stim_d], gm, to_dense_f64=True)

    n_draws = 200
    alpha = 0.01
    q_lvl = min(1.0, float(np.ceil((1.0 - alpha) * (n_draws + 1.0)) / n_draws))

    # Build 4 strictly held-out scenarios from donor held_d
    n_c_tot, n_s_tot = len(X_cd), len(X_sd)
    n_rare_s = max(10, int(round(0.05 * min(1500, n_c_tot + n_s_tot))))
    n_rare_s = min(n_rare_s, n_s_tot)
    n_rare_c = min(n_c_tot, int(round(n_rare_s * 19)))
    n_mix = min(n_c_tot, n_s_tot, 750)
    scenarios = [
        ("Null_Unstim", 0.0, X_cd),
        ("Pert_Rare5pct", n_rare_s / float(n_rare_c + n_rare_s), np.vstack([
            X_cd[rng.choice(n_c_tot, size=n_rare_c, replace=False)],
            X_sd[rng.choice(n_s_tot, size=n_rare_s, replace=False)],
        ])),
        ("Pert_Mixed50pct", 0.50, np.vstack([
            X_cd[rng.choice(n_c_tot, size=n_mix, replace=False)],
            X_sd[rng.choice(n_s_tot, size=n_mix, replace=False)],
        ])),
        ("Pert_Pure100pct", 1.00, X_sd),
    ]

    rows: list[dict] = []
    for sc_name, fp, Xq in scenarios:
        n_q = Xq.shape[0]
        C0 = fit_nnls_batch(Xq, H_ref)
        w = _compute_usage_match_weights(C0, sk_bbp["match_features"], append_l1=True)
        if int(np.sum(w > 0.0)) < 2:
            w = np.full(sk_bbp["n_ref"], 1.0 / sk_bbp["n_ref"], dtype=np.float64)
        n_eff = max(int(np.floor(1.0 / max(float(np.sum(w * w)), 1e-12))), 2)

        mu_exact = w @ R_ref
        mu_sketch = sketch_mean_vector(sk_bbp, w)
        delta_mu_l2 = float(np.linalg.norm(mu_exact - mu_sketch))
        sqrt_n_delta_mu = float(np.sqrt(n_q) * delta_mu_l2)

        R_q_exact = (Xq - C0 @ H_ref) - mu_exact[None, :]
        R_q_sketch = (Xq - C0 @ H_ref) - mu_sketch[None, :]
        k_eval = min(7, n_q - 1, Xq.shape[1] - 1)
        _, S_exact, _ = randomized_svd(R_q_exact, n_components=k_eval, n_iter=4, random_state=42)
        _, S_sketch, _ = randomized_svd(R_q_sketch, n_components=k_eval, n_iter=4, random_state=42)
        s1_exact, s1_sketch = float(S_exact[0]), float(S_sketch[0])

        # 1. Exact Full-Gene Donor-Block Bootstrap (same R_ref, zero sketch compression)
        s_fg = _fullgene_donor_block_null_s1(R_ref, d_ref, w, n_q, n_draws, np.random.default_rng(142))
        tau_fg = float(np.quantile(s_fg, q_lvl))
        k_fg = int(np.sum(S_exact > tau_fg))

        # 2. CalGEP BBP-Shrunk Sketch Donor-Block (default online gate)
        Z_boot = sk_bbp["Z_boot"]
        Z_c = Z_boot - (w @ Z_boot)[None, :]
        e_perp_w = max(float(np.sum(w * sk_bbp["cell_perp_boot"])), 0.0)
        s_bbp = _donor_block_null_s1(sk_bbp, Z_c, w @ Z_boot, w, n_q, n_eff, e_perp_w, None, n_draws, np.random.default_rng(142))
        tau_bbp = float(np.quantile(s_bbp, q_lvl))
        k_bbp_sketch = int(np.sum(S_sketch > tau_bbp))
        k_bbp_exact_mu = int(np.sum(S_exact > tau_bbp))

        # 3. Raw Un-deflated Sketch Donor-Block (eta=1, legacy quadrature)
        s_raw = _raw_sketch_donor_block_null_s1(sk_bbp, w, n_q, n_draws, np.random.default_rng(142))
        tau_raw = float(np.quantile(s_raw, q_lvl))
        k_raw = int(np.sum(S_sketch > tau_raw))

        # 4. Reference-free single-matrix denoising MSE baseline (ScreeNOT)
        k_sn, rat_sn, tau_sn, k_sn_raw = screenot_k(R_q_sketch, k_cap=k_eval)

        rows.append({
            "donor": held_d,
            "scenario": sc_name,
            "is_null": bool(fp == 0.0),
            "frac_pos": round(fp, 4),
            "n_ref": int(X_ref.shape[0]),
            "n_q": int(n_q),
            "delta_mu_l2": delta_mu_l2,
            "sqrt_n_delta_mu": sqrt_n_delta_mu,
            "rel_spectral_mean_err": sqrt_n_delta_mu / max(s1_exact, 1e-12),
            "s1_exact": s1_exact,
            "s1_sketch": s1_sketch,
            "tau_fullgene": tau_fg,
            "tau_bbp_sketch": tau_bbp,
            "tau_raw_sketch": tau_raw,
            "tau_screenot": tau_sn,
            "s1_over_tau_fullgene": s1_exact / max(tau_fg, 1e-12),
            "s1_over_tau_bbp_sketch": s1_sketch / max(tau_bbp, 1e-12),
            "s1_over_tau_bbp_exact_mu": s1_exact / max(tau_bbp, 1e-12),
            "s1_over_tau_raw_sketch": s1_sketch / max(tau_raw, 1e-12),
            "s1_over_tau_screenot": rat_sn,
            "k_fullgene": k_fg,
            "k_bbp_sketch": k_bbp_sketch,
            "k_bbp_exact_mu": k_bbp_exact_mu,
            "k_raw_sketch": k_raw,
            "k_screenot": k_sn_raw,
            "det_fullgene": int(k_fg > 0),
            "det_bbp_sketch": int(k_bbp_sketch > 0),
            "det_bbp_exact_mu": int(k_bbp_exact_mu > 0),
            "det_raw_sketch": int(k_raw > 0),
            "det_screenot": int(k_sn_raw > 0),
            "gate_flip_exact_vs_sketch_mu": int((k_bbp_sketch > 0) != (k_bbp_exact_mu > 0)),
        })
    print(f"  [exp1_lodo] donor={held_d} done", flush=True)
    return rows


def run_exp1_lodo_gate_and_mean_audit(out_dir: Path) -> None:
    """Run Experiment 1A (8-fold Kang LODO 3-gate + mean audit) and 1B (19 covariate shifts mean audit)."""
    t0 = time.perf_counter()
    rows_lodo: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for r_d in pool.map(_lodo_gate_donor_worker, range(8)):
            rows_lodo.extend(r_d)
    df_lodo = pd.DataFrame(rows_lodo)
    df_lodo.to_csv(res_path("lodo_gate_and_mean_audit.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp1a] Saved {len(df_lodo)} 8-fold LODO gate/mean audit rows in {time.perf_counter() - t0:.1f}s", flush=True)

    # Experiment 1B: Exact vs rank-r sketch matched mean discrepancy across all 19 covariate shifts (Table S6)
    t1 = time.perf_counter()
    cov_rows: list[dict] = []

    def _audit_cov(dataset: str, scenario: str, is_null: bool, Xq, H_ref: np.ndarray, R_ref: np.ndarray, sk: dict) -> dict:
        Xq_d = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
        C0 = fit_nnls_batch(Xq_d, H_ref)
        w = _compute_usage_match_weights(C0, sk["match_features"], append_l1=True)
        if int(np.sum(w > 0.0)) < 2:
            w = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
        mu_ex = w @ R_ref
        mu_sk = sketch_mean_vector(sk, w)
        dmu = float(np.linalg.norm(mu_ex - mu_sk))
        res_sk = fit_calgep(Xq_d, H_ref, ref_sketch=sk, seed=0)
        res_ex = fit_calgep(Xq_d, H_ref, ref_sketch=sk, ref_mean=mu_ex, seed=0)
        s1_sk = float(res_sk["singular_values"][0])
        s1_ex = float(res_ex["singular_values"][0])
        tau = float(res_sk["null_threshold"])
        return {
            "dataset": dataset,
            "scenario": scenario,
            "is_null": is_null,
            "n_q": int(Xq_d.shape[0]),
            "delta_mu_l2": dmu,
            "sqrt_n_delta_mu": float(np.sqrt(Xq_d.shape[0]) * dmu),
            "rel_spectral_mean_err": float(np.sqrt(Xq_d.shape[0]) * dmu / max(s1_ex, 1e-12)),
            "s1_exact": s1_ex,
            "s1_sketch": s1_sk,
            "tau": tau,
            "s1_over_tau_exact": s1_ex / max(tau, 1e-12),
            "s1_over_tau_sketch": s1_sk / max(tau, 1e-12),
            "delta_s1_over_tau": (s1_sk - s1_ex) / max(tau, 1e-12),
            "k_exact": int(res_ex["k_new"]),
            "k_sketch": int(res_sk["k_new"]),
            "gate_flip": int((int(res_ex["k_new"]) > 0) != (int(res_sk["k_new"]) > 0)),
        }

    # Kang 7 nulls + 2 perts (identical splits to run_covariate_suite)
    X_k_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond, ct = obs_k["condition"].astype(str).values, obs_k["cell_type"].astype(str).values
    n_cnt = np.asarray(obs_k["n_counts"], dtype=np.float64)
    ctrl_i, stim_i = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
    rng = np.random.default_rng(700)
    perm = rng.permutation(ctrl_i)
    ref_i, pool_i = perm[:4000], perm[4000:]
    gk = ref_gene_mask(X_k_all[ref_i], min_frac=0.01)
    X_k = slice_genes(X_k_all, gk)
    del X_k_all
    C_k, H_k, R_k = build_reference_atlas(X_k[ref_i], k_ref=12, seed=0, recompute_nnls=True)
    sk_k = build_reference_sketch(X_k[ref_i], H_k, C_ref=C_k, seed=0)
    pool_ct, pool_nc = ct[pool_i], n_cnt[pool_i]
    is_mono = np.isin(pool_ct, ["CD14+Mono", "FCGR3A+Mono"])
    is_lymph = np.isin(pool_ct, ["CD4T", "CD8T", "B", "NK"])
    is_cd4 = pool_ct == "CD4T"
    med_nc = float(np.median(pool_nc))
    n_mono_q = min(1125, int(is_mono.sum()))
    for name, is_null, q_idx in [
        ("Null_Matched", True, rng.choice(pool_i, 1500, replace=False)),
        ("Null_Mono75", True, np.concatenate([rng.choice(pool_i[is_mono], n_mono_q, replace=False), rng.choice(pool_i[~is_mono], 375, replace=False)])),
        ("Null_Lymph100", True, rng.choice(pool_i[is_lymph], min(1500, int(is_lymph.sum())), replace=False)),
        ("Null_CD4_100", True, rng.choice(pool_i[is_cd4], min(1200, int(is_cd4.sum())), replace=False)),
        ("Null_HighUMI", True, rng.choice(pool_i[pool_nc >= med_nc], 1500, replace=False)),
        ("Null_LowUMI", True, rng.choice(pool_i[pool_nc < med_nc], 1500, replace=False)),
        ("Null_SmallSub200", True, rng.choice(pool_i[is_mono], 200, replace=False)),
        ("Pert_IFNb50", False, np.concatenate([rng.choice(pool_i, 750, replace=False), rng.choice(stim_i, 750, replace=False)])),
        ("Pert_Mono25", False, np.concatenate([rng.choice(pool_i[is_mono], n_mono_q, replace=False), rng.choice(stim_i, 375, replace=False)])),
    ]:
        cov_rows.append(_audit_cov("Kang_PBMC", name, is_null, X_k[q_idx], H_k, R_k, sk_k))
    del X_k, R_k
    gc.collect()

    # Papalexi 6 nulls + 1 pert
    X_p_all, _, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p, phase_p = obs_p["gene_target"].astype(str).values, obs_p["phase"].astype(str).values
    nc_p = np.asarray(obs_p["n_counts"], dtype=np.float64)
    nt_i = np.where(tgt_p == "NT")[0]
    ifn_i = np.where(np.isin(tgt_p, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    rng_p = np.random.default_rng(701)
    perm_p = rng_p.permutation(nt_i)
    ref_p, pool_p = perm_p[:1200], perm_p[1200:]
    gp = ref_gene_mask(X_p_all[ref_p], min_frac=0.01)
    X_p = slice_genes(X_p_all, gp)
    del X_p_all
    C_p, H_p, R_p = build_reference_atlas(X_p[ref_p], k_ref=12, seed=0, recompute_nnls=True)
    sk_p = build_reference_sketch(X_p[ref_p], H_p, C_ref=C_p, seed=0)
    p_ph, p_nc = phase_p[pool_p], nc_p[pool_p]
    med_np = float(np.median(p_nc))
    for name, is_null, q_idx in [
        ("Null_Matched", True, rng_p.choice(pool_p, min(800, len(pool_p)), replace=False)),
        ("Null_G1_Only", True, rng_p.choice(pool_p[p_ph == "G1"], min(450, int(np.sum(p_ph == "G1"))), replace=False)),
        ("Null_S_Only", True, rng_p.choice(pool_p[p_ph == "S"], min(450, int(np.sum(p_ph == "S"))), replace=False)),
        ("Null_G2M_Only", True, rng_p.choice(pool_p[p_ph == "G2M"], min(450, int(np.sum(p_ph == "G2M"))), replace=False)),
        ("Null_HighUMI", True, rng_p.choice(pool_p[p_nc >= med_np], min(500, int(np.sum(p_nc >= med_np))), replace=False)),
        ("Null_LowUMI", True, rng_p.choice(pool_p[p_nc < med_np], min(500, int(np.sum(p_nc < med_np))), replace=False)),
        ("Pert_IFNGR50", False, np.concatenate([rng_p.choice(pool_p, 400, replace=False), rng_p.choice(ifn_i, min(400, len(ifn_i)), replace=False)])),
    ]:
        cov_rows.append(_audit_cov("Papalexi_ECCITE", name, is_null, X_p[q_idx], H_p, R_p, sk_p))
    del X_p, R_p
    gc.collect()

    # Baron 6 nulls
    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
    mask_b = np.isin(np.asarray(obsp["celltype"]), ["alpha", "beta", "ductal", "acinar", "delta", "gamma"]) & (np.asarray(obsp["sample"]) == "Baron")
    Xb, ctb = Xp[mask_b], np.asarray(obsp["celltype"])[mask_b]
    del Xp
    gc.collect()
    no_ac = np.where(ctb != "acinar")[0]
    rng_b = np.random.default_rng(702)
    perm_b = rng_b.permutation(no_ac)
    ref_b, pool_b = perm_b[:3000], perm_b[3000:]
    C_b, H_b, R_b = build_reference_atlas(Xb[ref_b], k_ref=10, seed=0, recompute_nnls=True)
    sk_b = build_reference_sketch(Xb[ref_b], H_b, C_ref=C_b, seed=0)
    p_ctb = ctb[pool_b]
    b_alpha = pool_b[p_ctb == "alpha"]
    b_beta = pool_b[p_ctb == "beta"]
    b_duct = pool_b[p_ctb == "ductal"]
    b_endo = pool_b[np.isin(p_ctb, ["alpha", "beta", "delta", "gamma"])]
    n_al, n_be, n_du = min(800, len(b_alpha)), min(800, len(b_beta)), min(400, len(b_duct))
    for name, is_null, q_idx in [
        ("Null_Matched", True, rng_b.choice(pool_b, min(1500, len(pool_b)), replace=False)),
        ("Null_Alpha80", True, np.concatenate([rng_b.choice(b_alpha, n_al, replace=False), rng_b.choice(pool_b[p_ctb != "alpha"], max(100, n_al // 4), replace=False)])),
        ("Null_Beta80", True, np.concatenate([rng_b.choice(b_beta, n_be, replace=False), rng_b.choice(pool_b[p_ctb != "beta"], max(100, n_be // 4), replace=False)])),
        ("Null_EndocrineOnly", True, rng_b.choice(b_endo, min(1500, len(b_endo)), replace=False)),
        ("Null_Ductal80", True, np.concatenate([rng_b.choice(b_duct, n_du, replace=False), rng_b.choice(pool_b[p_ctb != "ductal"], max(50, n_du // 4), replace=False)])),
        ("Null_Sub200_Alpha", True, rng_b.choice(b_alpha, min(200, len(b_alpha)), replace=False)),
    ]:
        cov_rows.append(_audit_cov("Baron_Pancreas", name, is_null, Xb[q_idx], H_b, R_b, sk_b))
    df_cov = pd.DataFrame(cov_rows)
    df_cov.to_csv(res_path("covariate_mean_discrepancy.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp1b] Saved {len(df_cov)} covariate mean discrepancy rows in {time.perf_counter() - t1:.1f}s", flush=True)


# =============================================================================
# Experiment 2: Coordinate Repair vs Equal-Strength Centroid Shrinkage (M3)
# =============================================================================

def _fit_train_shrinkage_alpha(
    C0_stim_tr: np.ndarray,
    C_cg_stim_tr: np.ndarray,
    C_ctrl_tr: np.ndarray,
    ct_stim_tr: np.ndarray,
    ct_ctrl_tr: np.ndarray,
    c_bar_ref: np.ndarray,
) -> tuple[float, float]:
    """Fit global-centroid shrinkage weight alpha strictly on training donors (zero test leakage).

    Returns (alpha_match_drift, alpha_match_l1):
      - alpha_match_drift minimizes |mean_ct_drift(shrink(alpha)) - mean_ct_drift(CalGEP)| on training donors
      - alpha_match_l1 matches CalGEP's mean scalar norm attenuation (1 - ||C_cg|| / ||C0||) on training donors
    """
    cts = sorted(set(ct_stim_tr) & set(ct_ctrl_tr))
    valid_cts = [c for c in cts if (ct_stim_tr == c).sum() >= 10 and (ct_ctrl_tr == c).sum() >= 10]
    ctrl_cens = {c: C_ctrl_tr[ct_ctrl_tr == c].mean(axis=0) for c in valid_cts}
    cg_drift = float(np.mean([np.linalg.norm(C_cg_stim_tr[ct_stim_tr == c].mean(axis=0) - ctrl_cens[c]) for c in valid_cts]))

    alphas = np.linspace(0.0, 0.95, 191)
    best_a, best_gap = 0.0, np.inf
    for a in alphas:
        C_sh = (1.0 - a) * C0_stim_tr + a * c_bar_ref[None, :]
        dr = float(np.mean([np.linalg.norm(C_sh[ct_stim_tr == c].mean(axis=0) - ctrl_cens[c]) for c in valid_cts]))
        gap = abs(dr - cg_drift)
        if gap < best_gap:
            best_gap = gap
            best_a = float(a)

    l1_ratio = float(C_cg_stim_tr.sum(axis=1).mean() / max(C0_stim_tr.sum(axis=1).mean(), 1e-12))
    alpha_l1 = float(np.clip(1.0 - l1_ratio, 0.0, 0.95))
    return best_a, alpha_l1


def _lodo_repair_donor_worker(d_idx: int) -> list[dict]:
    """8-fold Kang LODO comparison: Closed-NNLS, Equal-Strength Centroid Shrinkage, Joint-MU+gate, CalGEP beta=0/1."""
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond = obs_k["condition"].astype(str).values
    ct = obs_k["cell_type"].astype(str).values
    donors = obs_k["donor"].astype(str).values
    uniq_d = sorted(np.unique(donors))
    held_d = uniq_d[d_idx]

    rng = np.random.default_rng(4200 + d_idx)
    tr_ctrl_all = np.where((cond == "control") & (donors != held_d))[0]
    tr_stim_all = np.where((cond == "stimulated") & (donors != held_d))[0]
    te_ctrl = np.where((cond == "control") & (donors == held_d))[0]
    te_stim = np.where((cond == "stimulated") & (donors == held_d))[0]

    # Disjoint training-donor split: reference atlas (up to 3500) + healthy lineage classifier (remaining control)
    perm_tr = rng.permutation(tr_ctrl_all)
    n_ref = min(3500, int(0.75 * len(perm_tr)))
    ref_idx = perm_tr[:n_ref]
    clf_idx = perm_tr[n_ref:]
    tr_stim_sub = rng.choice(tr_stim_all, size=min(1500, len(tr_stim_all)), replace=False)

    gm = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_k[ref_idx], gm, to_dense_f64=True)
    X_clf = slice_genes(X_k[clf_idx], gm, to_dense_f64=True)
    X_tr_stim = slice_genes(X_k[tr_stim_sub], gm, to_dense_f64=True)
    X_te_ctrl = slice_genes(X_k[te_ctrl], gm, to_dense_f64=True)
    X_te_stim = slice_genes(X_k[te_stim], gm, to_dense_f64=True)

    # Fit frozen dictionary H (K=10), donor-block sketch, and unperturbed lineage classifier strictly on 7 training donors
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=42)
    sk = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=donors[ref_idx], seed=42)
    c_bar_ref = C_ref.mean(axis=0)

    C_clf = fit_nnls_batch(X_clf, H_ref)
    ct_clf = ct[clf_idx]
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(C_clf / (C_clf.sum(axis=1, keepdims=True) + 1e-12), ct_clf)

    # Fit shrinkage weight alpha strictly on the 7 training donors (ZERO test donor access!)
    C0_tr_stim = fit_nnls_batch(X_tr_stim, H_ref)
    res_cg_tr = fit_calgep(X_tr_stim, H_ref, ref_sketch=sk, seed=42)
    alpha_drift, alpha_l1 = _fit_train_shrinkage_alpha(
        C0_tr_stim, res_cg_tr["C_ref"], C_clf, ct[tr_stim_sub], ct_clf, c_bar_ref
    )

    # Reference geometry on held-out donor's own unstimulated cells (for paired drift & inter-lineage separation)
    C_te_ctrl = fit_nnls_batch(X_te_ctrl, H_ref)
    ct_te_ctrl = ct[te_ctrl]
    ct_te_stim = ct[te_stim]
    true_de_donor = X_te_stim.mean(axis=0) - X_te_ctrl.mean(axis=0)

    valid_cts = [c for c in sorted(np.unique(ct_te_stim)) if (ct_te_stim == c).sum() >= 10 and (ct_te_ctrl == c).sum() >= 10]
    ctrl_cens = {c: C_te_ctrl[ct_te_ctrl == c].mean(axis=0) for c in valid_cts}
    ctrl_inter_dist = float(np.mean(pdist(np.vstack([ctrl_cens[c] for c in valid_cts])))) if len(valid_cts) >= 2 else 1.0

    rows: list[dict] = []
    for sc_name, Xq, yq, ctq in [
        (
            "Mixed50",
            np.vstack([X_te_ctrl, X_te_stim]),
            np.concatenate([np.zeros(len(X_te_ctrl), int), np.ones(len(X_te_stim), int)]),
            np.concatenate([ct_te_ctrl, ct_te_stim]),
        ),
        (
            "Pure100",
            X_te_stim,
            np.ones(len(X_te_stim), int),
            ct_te_stim,
        ),
    ]:
        C0 = fit_nnls_batch(Xq, H_ref)
        res_b1 = fit_calgep(Xq, H_ref, ref_sketch=sk, ortho_beta=1.0, seed=42)
        k_gate = int(res_b1["k_new"])
        res_b0 = fit_calgep(Xq, H_ref, ref_sketch=sk, ortho_beta=0.0, seed=42)
        if k_gate > 0:
            res_jm = fit_joint_mu_nmf(Xq, H_ref, k_new=k_gate, n_iter=120, seed=42, mu_ref=res_b1["mu_ref"], C_ref0=C0)
            C_jm, Cn_jm, Hn_jm, Hs_jm = res_jm["C_ref"], res_jm["C_new"], res_jm["H_raw"], res_jm["H_ols"]
            res_mcr = fit_fixed_h_mcr_als(Xq, H_ref, k_new=k_gate, n_iter=35, tol=1e-4, seed=42, mu_ref=res_b1["mu_ref"], C_ref0=C0)
            C_mcr, Cn_mcr, Hn_mcr, Hs_mcr = res_mcr["C_ref"], res_mcr["C_new"], res_mcr["H_raw"], res_mcr["H_ols"]
        else:
            C_jm, Cn_jm, Hn_jm, Hs_jm = C0.copy(), np.zeros((len(Xq), 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1]))
            C_mcr, Cn_mcr, Hn_mcr, Hs_mcr = C0.copy(), np.zeros((len(Xq), 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1]))

        # Two leak-free training-fitted centroid-shrinkage controls
        C_sh_drift = (1.0 - alpha_drift) * C0 + alpha_drift * c_bar_ref[None, :]
        C_sh_scalar = (1.0 - alpha_l1) * C0

        pm = yq == 1
        drift_nnls = float(np.mean([np.linalg.norm(C0[pm & (ctq == c)].mean(axis=0) - ctrl_cens[c]) for c in valid_cts]))

        candidates = [
            ("Closed_NNLS", C0, np.zeros((len(Xq), 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1])), 0),
            ("Centroid_Shrink_Control", C_sh_drift, np.zeros((len(Xq), 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1])), 0),
            ("Scalar_Shrink_Control", C_sh_scalar, np.zeros((len(Xq), 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1])), 0),
            ("Fixed_H_MCR_ALS_Gated", C_mcr, Cn_mcr, Hn_mcr, Hs_mcr, k_gate),
            ("Joint_MU_Gated", C_jm, Cn_jm, Hn_jm, Hs_jm, k_gate),
            ("CalGEP_Beta0", res_b0["C_ref"], res_b0["C_new"], res_b0["H_new"], res_b0["H_signed"], int(res_b0["k_new"])),
            ("CalGEP_Beta1", res_b1["C_ref"], res_b1["C_new"], res_b1["H_new"], res_b1["H_signed"], k_gate),
        ]

        for mname, C_hat, Cn_hat, Hn_hat, Hs_hat, k_hat in candidates:
            C_stim_hat = C_hat[pm]
            ct_s = ctq[pm]
            pred = clf.predict(C_stim_hat / (C_stim_hat.sum(axis=1, keepdims=True) + 1e-12))

            drift_l2 = float(np.mean([np.linalg.norm(C_stim_hat[ct_s == c].mean(axis=0) - ctrl_cens[c]) for c in valid_cts]))
            drift_red = 100.0 * (drift_nnls - drift_l2) / max(drift_nnls, 1e-12)
            stim_cens = np.vstack([C_stim_hat[ct_s == c].mean(axis=0) for c in valid_cts])
            inter_dist_ratio = float(np.mean(pdist(stim_cens)) / max(ctrl_inter_dist, 1e-12)) if len(valid_cts) >= 2 else float("nan")

            macro_f1 = float(f1_score(ct_s, pred, average="macro", zero_division=0))
            micro_acc = float(np.mean(pred == ct_s))

            def _pr_rc(lbl: str) -> tuple[float, float]:
                m_true = ct_s == lbl
                if m_true.sum() == 0:
                    return float("nan"), float("nan")
                y_t = m_true.astype(int)
                y_p = (pred == lbl).astype(int)
                return float(precision_score(y_t, y_p, zero_division=0)), float(recall_score(y_t, y_p, zero_division=0))

            cd14_p, cd14_r = _pr_rc("CD14+Mono")
            fcgr_p, fcgr_r = _pr_rc("FCGR3A+Mono")
            dc_p, dc_r = _pr_rc("Dendritic")
            cd14_to_fcgr = float(np.mean(pred[ct_s == "CD14+Mono"] == "FCGR3A+Mono")) if (ct_s == "CD14+Mono").sum() > 0 else float("nan")
            fcgr_to_cd14 = float(np.mean(pred[ct_s == "FCGR3A+Mono"] == "CD14+Mono")) if (ct_s == "FCGR3A+Mono").sum() > 0 else float("nan")

            if yq.min() < yq.max():
                sc_inv = compute_novelty_score(Cn_hat, Hn_hat) if k_hat > 0 else np.zeros(len(Xq))
                pert_pr = float(average_precision_score(yq, sc_inv)) if k_hat > 0 else float(yq.mean())
            else:
                pert_pr = float("nan")
            signed_r = corr_signed(Cn_hat.mean(axis=0) @ Hs_hat, true_de_donor) if k_hat > 0 else 0.0
            if k_hat > 0 and Hn_hat.shape[0] > 0:
                Hn_u = Hn_hat / np.maximum(np.linalg.norm(Hn_hat, axis=1, keepdims=True), 1e-12)
                max_cos_h = float(np.max(np.abs(H_ref @ Hn_u.T)))
            else:
                max_cos_h = 0.0

            rows.append({
                "donor": held_d,
                "scenario": sc_name,
                "method": mname,
                "k_used": k_hat,
                "train_alpha_drift": round(alpha_drift, 4),
                "train_alpha_l1": round(alpha_l1, 4),
                "paired_drift_l2": drift_l2,
                "drift_reduction_pct": drift_red,
                "inter_lineage_geom_ratio": inter_dist_ratio,
                "macro_f1": macro_f1,
                "micro_acc": micro_acc,
                "cd14_prec": cd14_p,
                "cd14_rec": cd14_r,
                "fcgr3a_prec": fcgr_p,
                "fcgr3a_rec": fcgr_r,
                "dc_rec": dc_r,
                "cd14_to_fcgr3a": cd14_to_fcgr,
                "fcgr3a_to_cd14": fcgr_to_cd14,
                "pert_prauc_inv": pert_pr,
                "signed_r_true": signed_r,
                "max_cos_h_ref": max_cos_h,
            })
    print(f"  [exp2_lodo] donor={held_d} (alpha_tr={alpha_drift:.2f}) done", flush=True)
    return rows


def run_exp2_repair_vs_shrinkage(out_dir: Path) -> None:
    """Run Experiment 2: 8-fold Kang LODO + 27-condition Spike-In repair vs training-fitted centroid shrinkage."""
    t0 = time.perf_counter()
    rows_lodo: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for r_d in pool.map(_lodo_repair_donor_worker, range(8)):
            rows_lodo.extend(r_d)
    df_lodo = pd.DataFrame(rows_lodo)
    df_lodo.to_csv(res_path("lodo_repair_vs_shrinkage.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp2_lodo] Saved {len(df_lodo)} rows in {time.perf_counter() - t0:.1f}s", flush=True)

    # Known-truth Spike-In companion (27 paired conditions: 3 seeds x 3 fracs x 3 strengths)
    t1 = time.perf_counter()
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = obs_k["condition"].astype(str).values
    ctrl_idx, stim_idx = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
    sp_rows: list[dict] = []

    for seed in (0, 1, 2):
        rng = np.random.default_rng(700 + seed)
        perm_c = rng.permutation(ctrl_idx)
        perm_s = rng.permutation(stim_idx)
        tpl_c, ref_idx, cal_idx, base_idx = perm_c[:500], perm_c[500:3500], perm_c[3500:4000], perm_c[4000:5500]
        tpl_s = perm_s[:500]
        gm = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
        X_ref_m = slice_genes(X_k[ref_idx], gm, to_dense_f64=True)
        delta_raw = np.asarray(
            slice_genes(X_k[tpl_s], gm).mean(axis=0) - slice_genes(X_k[tpl_c], gm).mean(axis=0),
            dtype=np.float64,
        ).ravel()
        C_rr, H_ref, _ = build_reference_atlas(X_ref_m, k_ref=10, seed=seed)
        sk = build_reference_sketch(X_ref_m, H_ref, C_ref=C_rr, seed=seed)
        c_bar_ref = C_rr.mean(axis=0)

        # Estimate shrinkage alpha strictly on disjoint calibration split (cal_idx, never test base_idx!)
        X_cal = slice_genes(X_k[cal_idx], gm, to_dense_f64=True)
        C_cal_true = fit_nnls_batch(X_cal, H_ref)
        X_cal_sp = np.maximum(X_cal + delta_raw[None, :], 0.0)
        C0_cal = fit_nnls_batch(X_cal_sp, H_ref)
        res_cal_cg = fit_calgep(X_cal_sp, H_ref, ref_sketch=sk, seed=seed)
        # Match CalGEP's mean scalar attenuation on calibration cells (zero test labels!)
        alpha_sp = float(np.clip(1.0 - res_cal_cg["C_ref"].sum(1).mean() / max(C0_cal.sum(1).mean(), 1e-12), 0.0, 0.95))

        X_clean = slice_genes(X_k[base_idx], gm, to_dense_f64=True)
        C_ref_true = fit_nnls_batch(X_clean, H_ref)
        for frac in (0.20, 0.50, 1.00):
            for strength in (0.75, 1.00, 1.50):
                n_sp = int(round(len(X_clean) * frac))
                act = np.zeros(len(X_clean), dtype=bool)
                act[:n_sp] = True
                w_s = rng.uniform(0.6, 1.4, size=n_sp) * strength
                X_sp = X_clean.copy()
                X_sp[act] = np.maximum(X_sp[act] + w_s[:, None] * delta_raw[None, :], 0.0)

                C0 = fit_nnls_batch(X_sp, H_ref)
                err_c0 = float(np.mean(np.linalg.norm(C0[act] - C_ref_true[act], axis=1)))
                res_cg = fit_calgep(X_sp, H_ref, ref_sketch=sk, ortho_beta=1.0, seed=seed)
                k_g = max(int(res_cg["k_new"]), 1)
                res_b0 = fit_calgep(X_sp, H_ref, ref_sketch=sk, ortho_beta=0.0, seed=seed)
                res_mcr = fit_fixed_h_mcr_als(X_sp, H_ref, k_new=k_g, n_iter=35, tol=1e-4, seed=seed, mu_ref=res_cg["mu_ref"], C_ref0=C0)
                res_jm = fit_joint_mu_nmf(X_sp, H_ref, k_new=k_g, n_iter=120, seed=seed, mu_ref=res_cg["mu_ref"], C_ref0=C0)
                C_sh_cen = (1.0 - alpha_sp) * C0 + alpha_sp * c_bar_ref[None, :]
                C_sh_sca = (1.0 - alpha_sp) * C0

                for mname, C_hat in [
                    ("Closed_NNLS", C0),
                    ("Centroid_Shrink_Control", C_sh_cen),
                    ("Scalar_Shrink_Control", C_sh_sca),
                    ("Fixed_H_MCR_ALS_Gated", res_mcr["C_ref"]),
                    ("Joint_MU_Gated", res_jm["C_ref"]),
                    ("CalGEP_Beta0", res_b0["C_ref"]),
                    ("CalGEP_Beta1", res_cg["C_ref"]),
                ]:
                    diff = C_hat[act] - C_ref_true[act]
                    err_l2 = float(np.mean(np.linalg.norm(diff, axis=1)))
                    sp_rows.append({
                        "seed": seed,
                        "frac": frac,
                        "strength": strength,
                        "method": mname,
                        "cal_alpha": round(alpha_sp, 4),
                        "truth_l2_err": err_l2,
                        "l2_reduction_vs_nnls_pct": 100.0 * (err_c0 - err_l2) / max(err_c0, 1e-12),
                        "pos_inflation": float(np.mean(np.maximum(diff, 0.0).sum(axis=1))),
                        "neg_shrinkage": float(np.mean(np.maximum(-diff, 0.0).sum(axis=1))),
                        "net_bias": float(np.mean(diff.sum(axis=1))),
                        "truth_corr_r": float(np.corrcoef(C_hat[act].ravel(), C_ref_true[act].ravel())[0, 1]),
                    })
    df_sp = pd.DataFrame(sp_rows)
    df_sp.to_csv(res_path("spikein_repair_vs_shrinkage.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp2_spikein] Saved {len(df_sp)} rows in {time.perf_counter() - t1:.1f}s", flush=True)


# =============================================================================
# Experiment 3 (M1): ||UW||_2 vs sum(U) Audit & 10-Restart Multi-Program Stability
# =============================================================================

def _run_hals_random_init(
    X_mat, H_ref: np.ndarray, C0: np.ndarray, mu: np.ndarray, k_new: int, init_seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run CalGEP Stage-3 anchor-constrained cone HALS (beta=1) from independent random positive initialization."""
    rng = np.random.default_rng(init_seed)
    n, g = X_mat.shape
    # Build random positive initial (U_0, W_0) passed via synthetic rank-k SVD surrogate matching _nndsvd_from_svd
    U_rand = rng.uniform(0.05, 1.0, size=(n, k_new))
    V_rand = rng.uniform(0.05, 1.0, size=(k_new, g))
    V_rand /= np.maximum(np.linalg.norm(V_rand, axis=1, keepdims=True), 1e-12)
    U_rand /= np.maximum(np.linalg.norm(U_rand, axis=0, keepdims=True), 1e-12)
    S_rand = np.full(k_new, np.sqrt(max(float(X_mat.mean()), 0.1) * n), dtype=np.float64)
    # _nndsvd_from_svd takes positive parts of (U[:,j], Vt[j,:]) directly since both are strictly positive!
    C_ref, C_new, H_new, H_sig, _ = _run_anchored_cone_hals(
        X_mat, H_ref, C0, mu, U_rand, S_rand, V_rand, k_new, ortho_beta=1.0, n_iter=35, tol=1e-4
    )
    return C_ref, C_new, H_new, H_sig


def run_m1_invariance_and_stability_audit(out_dir: Path) -> None:
    """Audit ||UW||_2 vs sum(U) on L>=2 cohorts AND 10-restart cross-init stability on Kang (L=2) & Lee 2020 (L=3)."""
    t0 = time.perf_counter()
    rows: list[dict] = []

    # 1. Kang PBMC Mix50 (L=2) — 10 independent random restarts vs default NNDSVD
    rng_k = np.random.default_rng(42)
    Xk_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    yk = (obs_k["condition"].astype(str).values == "stimulated").astype(int)
    ctrl_k, stim_k = np.where(yk == 0)[0], np.where(yk == 1)[0]
    perm_k = rng_k.permutation(ctrl_k)
    ref_k, held_k = perm_k[:3000], perm_k[3000:]
    gk = ref_gene_mask(Xk_all[ref_k], min_frac=0.01)
    Xk_ref = slice_genes(Xk_all[ref_k], gk, to_dense_f64=True)
    Cr_k, Hr_k, _ = build_reference_atlas(Xk_ref, k_ref=10, seed=42)
    sk_k = build_reference_sketch(Xk_ref, Hr_k, C_ref=Cr_k, seed=42)
    qk = np.concatenate([rng_k.choice(held_k, 1500, replace=False), rng_k.choice(stim_k, 1500, replace=False)])
    Xq_k = slice_genes(Xk_all[qk], gk, to_dense_f64=True)
    yq_k = yk[qk]
    de_k = np.asarray(slice_genes(Xk_all[stim_k], gk).mean(axis=0) - slice_genes(Xk_all[ctrl_k], gk).mean(axis=0)).ravel()

    res_k0 = fit_calgep(Xq_k, Hr_k, ref_sketch=sk_k, seed=42)
    k_kang = int(res_k0["k_new"])
    C0_k = fit_nnls_batch(Xq_k, Hr_k)
    a_inv_k0 = res_k0["novelty_score"]
    a_sum_k0 = res_k0["C_new"].sum(axis=1)
    ap_inv_k0 = float(average_precision_score(yq_k, a_inv_k0))
    ap_sum_k0 = float(average_precision_score(yq_k, a_sum_k0))
    rho_inv_sum_k = float(spearmanr(a_inv_k0, a_sum_k0).statistic)
    agg_sig_k0 = res_k0["C_new"].mean(axis=0) @ res_k0["H_signed"]

    w_cos_k, u_cor_k, inv_cor_k, cref_cor_k, sig_cor_k = [], [], [], [], []
    for r_sd in range(1, 11):
        Cr_r, Cn_r, Hn_r, Hs_r = _run_hals_random_init(Xq_k, Hr_k, C0_k, res_k0["mu_ref"], k_kang, init_seed=500 + r_sd)
        sim = np.clip(res_k0["H_new"] @ Hn_r.T, 0.0, 1.0)
        ri, ci = linear_sum_assignment(-sim)
        w_cos_k.append(float(sim[ri, ci].mean()))
        u_cor_k.append(float(np.mean([np.corrcoef(res_k0["C_new"][:, i], Cn_r[:, j])[0, 1] for i, j in zip(ri, ci)])))
        a_inv_r = compute_novelty_score(Cn_r, Hn_r)
        inv_cor_k.append(float(np.corrcoef(a_inv_k0, a_inv_r)[0, 1]))
        cref_cor_k.append(float(np.corrcoef(res_k0["C_ref"].ravel(), Cr_r.ravel())[0, 1]))
        sig_cor_k.append(corr_signed(Cn_r.mean(axis=0) @ Hs_r, agg_sig_k0))

    rows.append({
        "cohort": "Kang_PBMC_Mix50",
        "k_new": k_kang,
        "n_restarts": 10,
        "metric_inv_score": ap_inv_k0,
        "metric_sum_u": ap_sum_k0,
        "delta_inv_minus_sum": ap_inv_k0 - ap_sum_k0,
        "spearman_inv_vs_sum": rho_inv_sum_k,
        "matched_W_cos_mean": float(np.mean(w_cos_k)),
        "matched_W_cos_min": float(np.min(w_cos_k)),
        "matched_U_corr_mean": float(np.mean(u_cor_k)),
        "matched_U_corr_min": float(np.min(u_cor_k)),
        "inv_novelty_corr_mean": float(np.mean(inv_cor_k)),
        "inv_novelty_corr_min": float(np.min(inv_cor_k)),
        "cref_corr_mean": float(np.mean(cref_cor_k)),
        "agg_signed_readout_corr_mean": float(np.mean(sig_cor_k)),
        "true_signed_de_r": corr_signed(agg_sig_k0, de_k),
    })
    del Xk_all, Xk_ref, Xq_k
    gc.collect()

    df_m1 = pd.DataFrame(rows)
    df_m1.to_csv(res_path("m1_invariance_and_init_stability.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp3_m1] Saved {len(df_m1)} M1 invariance & 10-restart stability rows in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Experiment 4: 2x2 Semi-Synthetic Factorial (Leakage Removal vs True C* Shift)
# =============================================================================

def run_factorial_2x2_leakage_vs_stateshift(out_dir: Path) -> None:
    """2x2 factorial on Kang PBMC (5 seeds): (No/Yes Novel Program) x (No/Yes Genuine C* Reference Shift)."""
    t0 = time.perf_counter()
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = obs_k["condition"].astype(str).values
    ctrl_idx, stim_idx = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
    rows: list[dict] = []

    for seed in range(5):
        rng = np.random.default_rng(9100 + seed * 29)
        perm_c = rng.permutation(ctrl_idx)
        perm_s = rng.permutation(stim_idx)
        tpl_c, ref_idx, cal_idx, base_idx = perm_c[:500], perm_c[500:3500], perm_c[3500:4000], perm_c[4000:5500]
        tpl_s = perm_s[:500]

        gm = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
        X_ref = slice_genes(X_k[ref_idx], gm, to_dense_f64=True)
        delta_ifn = np.asarray(
            slice_genes(X_k[tpl_s], gm).mean(axis=0) - slice_genes(X_k[tpl_c], gm).mean(axis=0),
            dtype=np.float64,
        ).ravel()

        C_rr, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed)
        sk = build_reference_sketch(X_ref, H_ref, C_ref=C_rr, seed=seed)
        c_bar_ref = C_rr.mean(axis=0)
        c_std_ref = C_rr.std(axis=0)

        # Fit centroid-shrinkage control weight strictly on disjoint calibration split (cal_idx)
        X_cal = slice_genes(X_k[cal_idx], gm, to_dense_f64=True)
        X_cal_sp = np.maximum(X_cal + delta_ifn[None, :], 0.0)
        C0_cal = fit_nnls_batch(X_cal_sp, H_ref)
        res_cal_cg = fit_calgep(X_cal_sp, H_ref, ref_sketch=sk, seed=seed)
        alpha_sp = float(np.clip(1.0 - res_cal_cg["C_ref"].sum(1).mean() / max(C0_cal.sum(1).mean(), 1e-12), 0.0, 0.95))

        X_clean = slice_genes(X_k[base_idx], gm, to_dense_f64=True)
        C_base = fit_nnls_batch(X_clean, H_ref)
        n_q = len(X_clean)
        n_act = n_q // 2
        act = np.zeros(n_q, dtype=bool)
        act[:n_act] = True

        # Genuine reference-cone state shift Delta C* >= 0 on two top-variance reference programs
        top_progs = np.argsort(c_std_ref)[-2:]
        Delta_C = np.zeros_like(C_base)
        for p_k in top_progs:
            Delta_C[act, p_k] = rng.uniform(0.8, 1.6, size=n_act) * c_std_ref[p_k]
        X_shift_only = X_clean + Delta_C @ H_ref  # strictly >= X_clean >= 0 (zero clipping artifact)

        w_ifn = rng.uniform(0.6, 1.4, size=n_act)
        novel_add = np.zeros_like(X_clean)
        novel_add[act] = w_ifn[:, None] * delta_ifn[None, :]

        regimes = [
            ("Pure_Null", False, False, X_clean.copy(), C_base.copy()),
            ("Pure_Leakage", True, False, np.maximum(X_clean + novel_add, 0.0), C_base.copy()),
            ("True_State_Shift", False, True, X_shift_only.copy(), C_base + Delta_C),
            ("Coexisting_Shift_Leakage", True, True, np.maximum(X_shift_only + novel_add, 0.0), C_base + Delta_C),
        ]

        for reg_name, has_novel, has_shift, Xq, C_true in regimes:
            C0 = fit_nnls_batch(Xq, H_ref)
            res_b1 = fit_calgep(Xq, H_ref, ref_sketch=sk, ortho_beta=1.0, seed=seed)
            k_hat = int(res_b1["k_new"])
            res_b0 = fit_calgep(Xq, H_ref, ref_sketch=sk, ortho_beta=0.0, seed=seed)
            if k_hat > 0:
                res_jm = fit_joint_mu_nmf(Xq, H_ref, k_new=k_hat, n_iter=120, seed=seed, mu_ref=res_b1["mu_ref"], C_ref0=C0)
                C_jm = res_jm["C_ref"]
                res_mcr = fit_fixed_h_mcr_als(Xq, H_ref, k_new=k_hat, n_iter=35, tol=1e-4, seed=seed, mu_ref=res_b1["mu_ref"], C_ref0=C0)
                C_mcr = res_mcr["C_ref"]
            else:
                C_jm = C0.copy()
                C_mcr = C0.copy()
            C_sh_cen = (1.0 - alpha_sp) * C0 + alpha_sp * c_bar_ref[None, :]

            err_nnls_act = float(np.mean(np.linalg.norm(C0[act] - C_true[act], axis=1)))
            err_nnls_all = float(np.mean(np.linalg.norm(C0 - C_true, axis=1)))

            for mname, C_hat, k_m in [
                ("Closed_NNLS", C0, 0),
                ("Centroid_Shrink_Control", C_sh_cen, 0),
                ("Fixed_H_MCR_ALS_Gated", C_mcr, k_hat),
                ("Joint_MU_Gated", C_jm, k_hat),
                ("CalGEP_Beta0", res_b0["C_ref"], int(res_b0["k_new"])),
                ("CalGEP_Beta1", res_b1["C_ref"], k_hat),
            ]:
                diff_act = C_hat[act] - C_true[act]
                err_act = float(np.mean(np.linalg.norm(diff_act, axis=1)))
                err_all = float(np.mean(np.linalg.norm(C_hat - C_true, axis=1)))
                l2_red = (100.0 * (err_nnls_act - err_act) / err_nnls_act) if err_nnls_act > 1e-9 else 0.0
                truth_r = float(np.corrcoef(C_hat[act].ravel(), C_true[act].ravel())[0, 1])

                if has_shift:
                    est_delta = C_hat[act] - C_base[act]
                    true_delta = Delta_C[act]
                    proj_num = np.sum(est_delta * true_delta, axis=1)
                    proj_den = np.maximum(np.sum(true_delta * true_delta, axis=1), 1e-12)
                    shift_ret = float(np.mean(proj_num / proj_den) * 100.0)
                    shift_r = float(np.corrcoef(est_delta.ravel(), true_delta.ravel())[0, 1])
                    nonshift_mask = np.ones(H_ref.shape[0], dtype=bool)
                    nonshift_mask[top_progs] = False
                    nonshift_err = float(np.mean(np.linalg.norm(diff_act[:, nonshift_mask], axis=1)))
                else:
                    shift_ret = float("nan")
                    shift_r = float("nan")
                    nonshift_err = float("nan")

                rows.append({
                    "seed": seed,
                    "regime": reg_name,
                    "has_novel": bool(has_novel),
                    "has_shift": bool(has_shift),
                    "method": mname,
                    "k_hat": int(k_m),
                    "detected": int(k_m > 0),
                    "truth_l2_err_act": err_act,
                    "truth_l2_err_all": err_all,
                    "l2_red_vs_nnls_pct": l2_red,
                    "truth_corr_r": truth_r,
                    "shift_retained_pct": shift_ret,
                    "shift_corr_r": shift_r,
                    "nonshift_err_l2": nonshift_err,
                })

    df_f = pd.DataFrame(rows)
    df_f.to_csv(res_path("factorial_2x2_leakage_vs_stateshift.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp4_2x2] Saved {len(df_f)} rows in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Experiment 5: Stage-2 vs Stage-3 Orthogonal Background-Residual Coexistence
# =============================================================================

def run_stage3_background_coexistence_audit(out_dir: Path) -> None:
    """5-seed Kang PBMC audit testing Stage-2 centering vs Stage-3 uncentered X under persistent orthogonal background b."""
    t0 = time.perf_counter()
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = obs_k["condition"].astype(str).values
    ctrl_idx, stim_idx = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
    rows: list[dict] = []

    for seed in range(5):
        rng = np.random.default_rng(9500 + seed * 31)
        perm_c = rng.permutation(ctrl_idx)
        perm_s = rng.permutation(stim_idx)
        tpl_c, ref_idx, base_idx = perm_c[:500], perm_c[500:3500], perm_c[3500:5000]
        tpl_s = perm_s[:500]

        gm = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
        X_ref = slice_genes(X_k[ref_idx], gm, to_dense_f64=True)
        X_clean = slice_genes(X_k[base_idx], gm, to_dense_f64=True)
        delta_ifn = np.asarray(
            slice_genes(X_k[tpl_s], gm).mean(axis=0) - slice_genes(X_k[tpl_c], gm).mean(axis=0),
            dtype=np.float64,
        ).ravel()
        delta_pos = np.maximum(delta_ifn, 0.0)
        delta_pos_norm = float(np.linalg.norm(delta_pos))

        C_rr, H_ref, R_rr = build_reference_atlas(X_ref, k_ref=10, seed=seed)
        mu_real = R_rr.mean(axis=0)
        mu_real_norm = float(np.linalg.norm(mu_real))
        C_base = fit_nnls_batch(X_clean, H_ref)

        # Two shared-background geometries:
        # (1) near_orth: low-H non-IFN genes (||P b||/||b|| ~ 0.008)
        # (2) near_h_overlap: high-H active reference-IFN overlap genes (P0-5 stress test!)
        gene_load = np.linalg.norm(H_ref, axis=0)
        top_ifn_mask = np.zeros(H_ref.shape[1], dtype=bool)
        top_ifn_mask[np.argsort(np.abs(delta_ifn))[-200:]] = True
        cand_genes = np.where(~top_ifn_mask)[0]
        bg_genes_orth = cand_genes[np.argsort(gene_load[cand_genes])[:100]]
        b_orth = np.zeros(H_ref.shape[1], dtype=np.float64)
        b_orth[bg_genes_orth] = rng.uniform(0.5, 1.5, size=len(bg_genes_orth))
        b_orth /= float(np.linalg.norm(b_orth))

        # High-H + IFN-overlapping shared background (explicitly tests P0-5 boundary!)
        overlap_score = (gene_load / max(float(gene_load.max()), 1e-12)) * (np.abs(delta_ifn) / max(float(np.abs(delta_ifn).max()), 1e-12) + 0.25)
        bg_genes_near = np.argsort(overlap_score)[-100:]
        b_near = np.zeros(H_ref.shape[1], dtype=np.float64)
        b_near[bg_genes_near] = rng.uniform(0.5, 1.5, size=len(bg_genes_near))
        b_near /= float(np.linalg.norm(b_near))

        G_inv = np.linalg.inv(H_ref @ H_ref.T)
        n_q = len(X_clean)
        w_ifn_all = rng.uniform(0.6, 1.4, size=n_q)
        act50 = np.zeros(n_q, dtype=bool)
        act50[: n_q // 2] = True
        act100 = np.ones(n_q, dtype=bool)

        for bg_type, b_unit in [("near_orth", b_orth), ("near_h_overlap", b_near)]:
            proj_b = H_ref.T @ (G_inv @ (H_ref @ b_unit))
            bg_orth_leak = float(np.linalg.norm(proj_b))

            for bg_mult in (0.0, 1.0, 2.0, 4.0):
                b_vec = (bg_mult * mu_real_norm) * b_unit
                X_ref_bg = X_ref + b_vec[None, :]
                C_rr_bg = fit_nnls_batch(X_ref_bg, H_ref)
                sk_bg = build_reference_sketch(X_ref_bg, H_ref, C_ref=C_rr_bg, seed=seed)

                X_base_bg = X_clean + b_vec[None, :]
                C_true_bg = fit_nnls_batch(X_base_bg, H_ref)
                novel50 = np.zeros_like(X_clean)
                novel50[act50] = w_ifn_all[act50, None] * delta_ifn[None, :]
                novel100 = w_ifn_all[:, None] * delta_ifn[None, :]

                regimes = [
                    ("Null_0pct", 0.0, X_base_bg.copy(), None),
                    ("Mixed_50pct", 0.5, np.maximum(X_base_bg + novel50, 0.0), act50),
                    ("Pure_100pct", 1.0, np.maximum(X_base_bg + novel100, 0.0), act100),
                ]
                for reg_name, prev, Xq, act_mask in regimes:
                    C0 = fit_nnls_batch(Xq, H_ref)
                    res = fit_calgep(Xq, H_ref, ref_sketch=sk_bg, ortho_beta=1.0, seed=seed)
                    k_hat = int(res["k_new"])
                    s1_tau = float(res["singular_values"][0] / max(res["null_threshold"], 1e-12))

                    if act_mask is not None:
                        err_nnls = float(np.mean(np.linalg.norm(C0[act_mask] - C_true_bg[act_mask], axis=1)))
                        err_cg = float(np.mean(np.linalg.norm(res["C_ref"][act_mask] - C_true_bg[act_mask], axis=1)))
                        c_red_pct = 100.0 * (err_nnls - err_cg) / max(err_nnls, 1e-12)
                        pr_auc = (
                            float(average_precision_score(act_mask.astype(int), res["novelty_score"]))
                            if (0.0 < prev < 1.0 and k_hat > 0)
                            else (float(act_mask.mean()) if (0.0 < prev < 1.0) else float("nan"))
                        )
                        if k_hat > 0:
                            u_bar = res["C_new"].mean(axis=0)
                            w_agg = u_bar @ res["H_new"]
                            w_agg_nrm = max(float(np.linalg.norm(w_agg)), 1e-12)
                            w_pm_agg = u_bar @ res["H_signed"]
                            w_pm_nrm = max(float(np.linalg.norm(w_pm_agg)), 1e-12)
                            w_bg_cos_agg = float(abs(np.dot(w_agg, b_unit)) / w_agg_nrm)
                            w_bg_cos_max = float(np.max(np.abs(res["H_new"] @ b_unit)))
                            w_pm_bg_cos = float(abs(np.dot(w_pm_agg, b_unit)) / w_pm_nrm)
                            w_novel_cos = float(np.dot(w_agg, delta_pos) / (w_agg_nrm * max(delta_pos_norm, 1e-12)))
                            w_pm_de_r = corr_signed(w_pm_agg, delta_ifn)
                        else:
                            w_bg_cos_agg = w_bg_cos_max = w_pm_bg_cos = w_novel_cos = w_pm_de_r = 0.0
                    else:
                        c_red_pct = pr_auc = w_bg_cos_agg = w_bg_cos_max = w_pm_bg_cos = w_novel_cos = w_pm_de_r = float("nan")

                    rows.append({
                        "seed": seed,
                        "bg_type": bg_type,
                        "bg_mult_mu": float(bg_mult),
                        "mu_real_norm": mu_real_norm,
                        "bg_norm": float(bg_mult * mu_real_norm),
                        "bg_orth_leak": bg_orth_leak,
                        "regime": reg_name,
                        "prevalence": prev,
                        "k_hat": k_hat,
                        "detected": int(k_hat > 0),
                        "s1_over_tau": s1_tau,
                        "c_l2_red_pct": c_red_pct,
                        "pr_auc": pr_auc,
                        "w_bg_cos_agg": w_bg_cos_agg,
                        "w_bg_cos_max": w_bg_cos_max,
                        "w_pm_bg_cos": w_pm_bg_cos,
                        "w_novel_cos": w_novel_cos,
                        "w_pm_de_r": w_pm_de_r,
                    })

    df_bg = pd.DataFrame(rows)
    df_bg.to_csv(res_path("stage3_background_coexistence.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp5_bg] Saved {len(df_bg)} Stage-2/3 background coexistence rows in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Experiment 6 (P0-3): Reference Q/Frobenius Gate vs CalGEP Spectral Gate
# =============================================================================

def run_ref_q_gate_comparison_audit(out_dir: Path, lodo_only: bool = False) -> None:
    """Compare CalGEP sigma_1(R) gate vs matched-protocol Reference Q/Frobenius (SIMCA-like) gate
    across real single-cell nulls (Kang/Baron/Papalexi/Zheng), 12 healthy LODO donors (exact Table S3A protocol),
    and weak/low-prevalence real perturbations."""
    t0 = time.perf_counter()
    rows: list[dict] = []

    def _eval_pair(
        cohort: str,
        category: str,
        scenario: str,
        is_null: bool,
        seed: int,
        Xq: np.ndarray,
        H_ref: np.ndarray,
        sk: dict,
        q_donors: np.ndarray | None = None,
    ) -> dict:
        C0 = fit_nnls_batch(Xq, H_ref)
        w = _compute_usage_match_weights(
            C0, sk["match_features"], append_l1=bool(sk.get("match_append_l1", True)), knn_cache=sk.get("knn_cache")
        )
        if int(np.sum(w > 0.0)) < 2:
            w = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
        mu = sketch_mean_vector(sk, w)
        R_c = (Xq - C0 @ H_ref) - mu[None, :]
        k_cg, S_cg, tau_cg, _ = spectral_novelty_gate(
            R_c, ref_sketch=sk, ref_weights=w, query_donors=q_donors, k_max=20, n_draws=200, alpha=0.01, seed=seed
        )
        q_res = reference_q_residual_gate(
            R_c, ref_sketch=sk, ref_weights=w, query_donors=q_donors, n_draws=200, alpha=0.01, seed=seed
        )
        return {
            "cohort": cohort,
            "category": category,
            "scenario": scenario,
            "is_null": int(is_null),
            "seed": seed,
            "calgep_triggered": int(k_cg > 0),
            "calgep_k_hat": int(k_cg),
            "calgep_ratio": float(S_cg[0] / max(tau_cg, 1e-12)),
            "ref_q_triggered": int(q_res["triggered"]),
            "ref_q_ratio": float(q_res["q_over_tau"]),
            "ref_q_z": float(q_res["z_score"]),
        }

    # 1. 12 Healthy LODO donors (8 Kang + 4 Baron) matching Table S3A exact protocol (k_ref=7, n_ref<=4000, seed=42)
    rng_lodo = np.random.default_rng(42)
    X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond_k = obs_k["condition"].astype(str).values
    don_k = obs_k["donor"].astype(str).values
    ctrl_k_idx = np.where(cond_k == "control")[0]
    don_kc = don_k[ctrl_k_idx]
    uniq_kd = sorted(np.unique(don_kc), key=lambda d: -int(np.sum(don_kc == d)))
    for d_id in uniq_kd:
        qm = don_kc == d_id
        ri = np.where(~qm)[0]
        if len(ri) > 4000:
            ri = rng_lodo.choice(ri, 4000, replace=False)
        ref_i = ctrl_k_idx[ri]
        ho_i = ctrl_k_idx[qm]
        gm = ref_gene_mask(X_k[ref_i], min_frac=0.01)
        Xr = slice_genes(X_k[ref_i], gm, to_dense_f64=True)
        Xq = slice_genes(X_k[ho_i], gm, to_dense_f64=True)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=7, seed=42)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, ref_donors=don_k[ref_i], seed=42)
        rows.append(_eval_pair("Kang_PBMC", "LODO_Null", f"donor_{d_id}", True, 42, Xq, Hr, sk, q_donors=None))

    X_b, _, obs_b = load_baron_donors(min_frac=0.0, sparse_csr=True)
    don_b = obs_b["donor"].astype(str).values
    for d_id in ("human1", "human2", "human3", "human4"):
        qm = don_b == d_id
        ri = np.where(~qm)[0]
        if len(ri) > 4000:
            ri = rng_lodo.choice(ri, 4000, replace=False)
        gm = ref_gene_mask(X_b[ri], min_frac=0.01)
        Xr = slice_genes(X_b[ri], gm, to_dense_f64=True)
        Xq = slice_genes(X_b[qm], gm, to_dense_f64=True)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=7, seed=42)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, ref_donors=don_b[ri], seed=42)
        rows.append(_eval_pair("Baron_Pancreas", "LODO_Null", f"donor_{d_id}", True, 42, Xq, Hr, sk, q_donors=None))

    if lodo_only:
        out_p = res_path("ref_q_gate_comparison.csv", base_dir=out_dir, mkdir=True)
        df_new = pd.DataFrame(rows)
        if out_p.exists():
            df_old = pd.read_csv(out_p)
            df_old = df_old[df_old["category"] != "LODO_Null"]
            df_q = pd.concat([df_new, df_old], ignore_index=True)
        else:
            df_q = df_new
        df_q.to_csv(out_p, index=False)
        print(f"[exp6_qgate_lodo] Updated 12 LODO rows ({len(df_q)} total) in {time.perf_counter() - t0:.1f}s", flush=True)
        print(df_new[["cohort", "scenario", "calgep_triggered", "calgep_ratio", "ref_q_triggered", "ref_q_ratio"]].to_string(index=False))
        return

    # 2. Multi-cohort Null blocks + Low-prevalence Perturbation Power (Kang, Baron, Papalexi, Zheng-68k)
    ctrl_k = np.where(cond_k == "control")[0]
    stim_k = np.where(cond_k == "stimulated")[0]
    for sd in range(5):
        rng = np.random.default_rng(7100 + sd)
        perm_c = rng.permutation(ctrl_k)
        ref_i = perm_c[:3000]
        gm = ref_gene_mask(X_k[ref_i], min_frac=0.01)
        Xr = slice_genes(X_k[ref_i], gm, to_dense_f64=True)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=10, seed=sd)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
        pool_c = perm_c[3000:]
        # 4 non-overlapping null blocks per seed (20 Kang nulls)
        for bi in range(4):
            qi = pool_c[bi * 1000 : (bi + 1) * 1000]
            if len(qi) < 800:
                continue
            rows.append(_eval_pair("Kang_PBMC", "Matched_Null", f"null_b{bi}", True, 7100 + sd * 10 + bi, slice_genes(X_k[qi], gm, to_dense_f64=True), Hr, sk))
        for prev in (0.02, 0.05, 0.10, 0.25, 0.50):
            n_q = 1500
            n_p = int(round(n_q * prev))
            qi = np.concatenate([rng.choice(pool_c, n_q - n_p, replace=False), rng.choice(stim_k, n_p, replace=False)])
            rows.append(_eval_pair("Kang_PBMC", "LowPrev_Power", f"prev_{int(round(prev*100))}pct", False, 7200 + sd * 10 + int(prev * 100), slice_genes(X_k[qi], gm, to_dense_f64=True), Hr, sk))

    # Baron unseen acinar nulls + low-prevalence (2%, 5%, 10%, 15%)
    Xpan, _, obspan = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, return_linear=False)
    mb = (obspan["sample"].astype(str).values == "Baron") & np.isin(obspan["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
    Xb_p, ctb_p = Xpan[mb], obspan["celltype"].astype(str).values[mb]
    b_ctrl = np.where(ctb_p != "acinar")[0]
    b_ac = np.where(ctb_p == "acinar")[0]
    for sd in range(5):
        rng = np.random.default_rng(7300 + sd)
        perm_c = rng.permutation(b_ctrl)
        ref_i, pool_c = perm_c[:3000], perm_c[3000:]
        Xr = Xb_p[ref_i].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[ref_i], dtype=np.float64)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=10, seed=sd)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
        for bi in range(2):
            qi = pool_c[bi * 1000 : (bi + 1) * 1000]
            Xq = Xb_p[qi].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[qi], dtype=np.float64)
            rows.append(_eval_pair("Baron_Pancreas", "Matched_Null", f"null_b{bi}", True, 7300 + sd * 10 + bi, Xq, Hr, sk))
        for prev in (0.02, 0.05, 0.10, 0.15):
            n_q = 1200
            n_p = int(round(n_q * prev))
            qi = np.concatenate([rng.choice(pool_c, n_q - n_p, replace=False), rng.choice(b_ac, n_p, replace=False)])
            Xq = Xb_p[qi].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[qi], dtype=np.float64)
            rows.append(_eval_pair("Baron_Pancreas", "LowPrev_Power", f"prev_{int(round(prev*100))}pct", False, 7400 + sd * 10 + int(prev * 100), Xq, Hr, sk))

    # Papalexi NT nulls + low-prevalence IFNGR KO (5%, 10%, 20%, 50%)
    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt = obsp["gene_target"].astype(str).values
    p_nt = np.where(tgt == "NT")[0]
    p_ko = np.where(np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    for sd in range(5):
        rng = np.random.default_rng(7500 + sd)
        perm_c = rng.permutation(p_nt)
        ref_i, pool_c = perm_c[:1200], perm_c[1200:]
        gm = ref_gene_mask(Xp[ref_i], min_frac=0.01)
        Xr = slice_genes(Xp[ref_i], gm, to_dense_f64=True)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=6, seed=sd)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
        rows.append(_eval_pair("Papalexi_ECCITE", "Matched_Null", "null_b0", True, 7500 + sd, slice_genes(Xp[pool_c[:1000]], gm, to_dense_f64=True), Hr, sk))
        for prev in (0.05, 0.10, 0.20, 0.50):
            n_q = 1000
            n_p = int(round(n_q * prev))
            qi = np.concatenate([rng.choice(pool_c, n_q - n_p, replace=False), rng.choice(p_ko, n_p, replace=False)])
            rows.append(_eval_pair("Papalexi_ECCITE", "LowPrev_Power", f"prev_{int(round(prev*100))}pct", False, 7600 + sd * 10 + int(prev * 100), slice_genes(Xp[qi], gm, to_dense_f64=True), Hr, sk))

    # Zheng-68k external healthy nulls (5 splits x 4 non-overlapping blocks = 20 external nulls)
    Xz, _, _ = load_h5ad_filtered(DATA_RAW_DIR / "zheng_68k_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    for sd in range(5):
        rng = np.random.default_rng(7700 + sd)
        perm_z = rng.permutation(Xz.shape[0])
        ref_i = perm_z[:3000]
        gm = ref_gene_mask(Xz[ref_i], min_frac=0.01)
        Xr = slice_genes(Xz[ref_i], gm, to_dense_f64=True)
        Cr, Hr, _ = build_reference_atlas(Xr, k_ref=10, seed=sd)
        sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
        for bi in range(4):
            qi = perm_z[3000 + bi * 1500 : 3000 + (bi + 1) * 1500]
            rows.append(_eval_pair("Zheng_68k", "Matched_Null", f"null_b{bi}", True, 7700 + sd * 10 + bi, slice_genes(Xz[qi], gm, to_dense_f64=True), Hr, sk))

    df_q = pd.DataFrame(rows)
    df_q.to_csv(res_path("ref_q_gate_comparison.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp6_qgate] Saved {len(df_q)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    print(df_q.groupby(["cohort", "category", "scenario"])[["calgep_triggered", "ref_q_triggered", "calgep_ratio", "ref_q_ratio"]].mean().round(3))


# =============================================================================
# Experiment 7 (P1): Disjoint Y_dict/Y_cal Split, N_e/N_0 Audit & Full Monocyte PR
# =============================================================================

def run_disjoint_cal_neff_monocyte_audit(out_dir: Path) -> None:
    """Run P1 lightweight audits:
    (A) Dictionary-fit vs calibration-disjoint Y split on Kang PBMC & Baron pancreas;
    (B) Empirical N_e / N_0 effective sample size ratios across covariate shifts & unseen lineages;
    (C) Complete bidirectional CD14+ / FCGR3A+ precision, recall, F1, Macro-F1 & Micro-F1 on Kang Pure100."""
    t0 = time.perf_counter()
    X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond_k = obs_k["condition"].astype(str).values
    ct_k = obs_k["cell_type"].astype(str).values
    ctrl_k = np.where(cond_k == "control")[0]
    stim_k = np.where(cond_k == "stimulated")[0]

    # --- (A) Disjoint Y_dict / Y_cal vs Pooled Y ---
    disj_rows: list[dict] = []
    for seed in range(5):
        rng = np.random.default_rng(8100 + seed)
        perm_c = rng.permutation(ctrl_k)
        y_all_i = perm_c[:3000]
        y_dict_i, y_cal_i = y_all_i[:1500], y_all_i[1500:]
        pool_c = perm_c[3000:]

        # Pooled Y (fits H and sketch on same 3000 cells)
        gm_p = ref_gene_mask(X_k[y_all_i], min_frac=0.01)
        Xp_r = slice_genes(X_k[y_all_i], gm_p, to_dense_f64=True)
        Cp_r, Hp_r, _ = build_reference_atlas(Xp_r, k_ref=10, seed=seed)
        sk_p = build_reference_sketch(Xp_r, Hp_r, C_ref=Cp_r, seed=seed)

        # Strictly disjoint Y_dict (fits H) and Y_cal (calibrates sketch mu, tau)
        gm_d = ref_gene_mask(X_k[y_dict_i], min_frac=0.01)
        Xd_r = slice_genes(X_k[y_dict_i], gm_d, to_dense_f64=True)
        Xc_r = slice_genes(X_k[y_cal_i], gm_d, to_dense_f64=True)
        _, Hd_r, _ = build_reference_atlas(Xd_r, k_ref=10, seed=seed)
        Cc_r = fit_nnls_batch(Xc_r, Hd_r)
        sk_d = build_reference_sketch(Xc_r, Hd_r, C_ref=Cc_r, seed=seed)

        q_null = rng.choice(pool_c, 1500, replace=False)
        q_5 = np.concatenate([rng.choice(pool_c, 1425, replace=False), rng.choice(stim_k, 75, replace=False)])
        q_50 = np.concatenate([rng.choice(pool_c, 750, replace=False), rng.choice(stim_k, 750, replace=False)])

        for mode, gm_m, Hr_m, sk_m in [("pooled_Y", gm_p, Hp_r, sk_p), ("disjoint_Ydict_Ycal", gm_d, Hd_r, sk_d)]:
            for sc_n, is_n, qi in [("Null_0pct", True, q_null), ("Rare_5pct", False, q_5), ("Mixed_50pct", False, q_50)]:
                res = fit_calgep(slice_genes(X_k[qi], gm_m, to_dense_f64=True), Hr_m, ref_sketch=sk_m, seed=seed)
                disj_rows.append({
                    "cohort": "Kang_PBMC", "seed": seed, "cal_split_mode": mode,
                    "scenario": sc_n, "is_null": int(is_n),
                    "k_hat": int(res["k_new"]), "triggered": int(res["k_new"] > 0),
                    "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                })

    # Baron disjoint Y_dict / Y_cal
    Xpan, _, obspan = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, return_linear=False)
    mb = (obspan["sample"].astype(str).values == "Baron") & np.isin(obspan["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
    Xb_p, ctb_p = Xpan[mb], obspan["celltype"].astype(str).values[mb]
    b_ctrl = np.where(ctb_p != "acinar")[0]
    b_ac = np.where(ctb_p == "acinar")[0]
    for seed in range(5):
        rng = np.random.default_rng(8200 + seed)
        perm_c = rng.permutation(b_ctrl)
        y_all_i = perm_c[:3000]
        y_dict_i, y_cal_i = y_all_i[:1500], y_all_i[1500:]
        pool_c = perm_c[3000:]
        X_all = Xb_p[y_all_i].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[y_all_i], dtype=np.float64)
        X_dict = X_all[:1500]
        X_cal = X_all[1500:]
        Cp_r, Hp_r, _ = build_reference_atlas(X_all, k_ref=10, seed=seed)
        sk_p = build_reference_sketch(X_all, Hp_r, C_ref=Cp_r, seed=seed)
        _, Hd_r, _ = build_reference_atlas(X_dict, k_ref=10, seed=seed)
        sk_d = build_reference_sketch(X_cal, Hd_r, C_ref=fit_nnls_batch(X_cal, Hd_r), seed=seed)

        q_null = rng.choice(pool_c, 1200, replace=False)
        q_15 = np.concatenate([rng.choice(pool_c, 1020, replace=False), rng.choice(b_ac, 180, replace=False)])
        for mode, Hr_m, sk_m in [("pooled_Y", Hp_r, sk_p), ("disjoint_Ydict_Ycal", Hd_r, sk_d)]:
            for sc_n, is_n, qi in [("Null_0pct", True, q_null), ("Unseen_15pct", False, q_15)]:
                Xq = Xb_p[qi].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[qi], dtype=np.float64)
                res = fit_calgep(Xq, Hr_m, ref_sketch=sk_m, seed=seed)
                disj_rows.append({
                    "cohort": "Baron_Pancreas", "seed": seed, "cal_split_mode": mode,
                    "scenario": sc_n, "is_null": int(is_n),
                    "k_hat": int(res["k_new"]), "triggered": int(res["k_new"] > 0),
                    "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                })
    df_disj = pd.DataFrame(disj_rows)
    df_disj.to_csv(res_path("disjoint_dict_cal_audit.csv", base_dir=out_dir, mkdir=True), index=False)

    # --- (B) Effective Sample Size N_e / N_0 Distribution across Covariate Shifts & Unseen Lineages ---
    neff_rows: list[dict] = []
    rng = np.random.default_rng(8300)
    perm_c = rng.permutation(ctrl_k)
    ref_i, pool_c = perm_c[:3000], perm_c[3000:]
    gm = ref_gene_mask(X_k[ref_i], min_frac=0.01)
    Xr = slice_genes(X_k[ref_i], gm, to_dense_f64=True)
    Cr, Hr, _ = build_reference_atlas(Xr, k_ref=10, seed=42)
    sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=42)
    ct_pool = ct_k[pool_c]
    lib_pool = np.asarray(X_k[pool_c].sum(axis=1)).ravel()
    cov_scenarios = [
        ("Matched_Null", pool_c[:1500]),
        ("CD4T_Enriched_70pct", np.concatenate([pool_c[ct_pool == "CD4T"][:1050], pool_c[ct_pool != "CD4T"][:450]])),
        ("Myeloid_Enriched_70pct", np.concatenate([pool_c[np.isin(ct_pool, ["CD14+Mono", "FCGR3A+Mono"])][:1050], pool_c[~np.isin(ct_pool, ["CD14+Mono", "FCGR3A+Mono"])][:450]])),
        ("B_Enriched_50pct", np.concatenate([pool_c[ct_pool == "B"][:400], pool_c[ct_pool != "B"][:400]])),
        ("High_LibSize_Top30pct", pool_c[lib_pool >= np.quantile(lib_pool, 0.70)][:1200]),
        ("Low_LibSize_Bot30pct", pool_c[lib_pool <= np.quantile(lib_pool, 0.30)][:1200]),
        ("IFN_Mixed_50pct", np.concatenate([pool_c[:750], rng.choice(stim_k, 750, replace=False)])),
        ("IFN_Pure_100pct", rng.choice(stim_k, 1500, replace=False)),
    ]
    for sc_n, qi in cov_scenarios:
        Xq = slice_genes(X_k[qi], gm, to_dense_f64=True)
        C0 = fit_nnls_batch(Xq, Hr)
        w = _compute_usage_match_weights(C0, sk["match_features"], append_l1=True, knn_cache=sk.get("knn_cache"))
        n_eff = float(1.0 / max(float(np.sum(w * w)), 1e-12))
        res = fit_calgep(Xq, Hr, ref_sketch=sk, seed=42)
        neff_rows.append({
            "cohort": "Kang_PBMC", "scenario": sc_n,
            "n_ref": int(sk["n_ref"]), "n_q": int(len(qi)),
            "n_eff": n_eff, "neff_over_n0": n_eff / float(sk["n_ref"]),
            "max_weight_over_unif": float(np.max(w) * sk["n_ref"]),
            "k_hat": int(res["k_new"]),
            "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
        })
    # Add Baron unseen acinar 15% & 100%
    perm_b = rng.permutation(b_ctrl)
    Xb_r = Xb_p[perm_b[:3000]].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[perm_b[:3000]], dtype=np.float64)
    Cb_r, Hb_r, _ = build_reference_atlas(Xb_r, k_ref=10, seed=42)
    sk_b = build_reference_sketch(Xb_r, Hb_r, C_ref=Cb_r, seed=42)
    for sc_n, qi in [("Baron_Null", perm_b[3000:4200]), ("Baron_Acinar_15pct", np.concatenate([perm_b[3000:4020], b_ac[:180]])), ("Baron_Acinar_100pct", b_ac[:min(800, len(b_ac))])]:
        Xq = Xb_p[qi].toarray().astype(np.float64) if sparse.issparse(Xb_p) else np.asarray(Xb_p[qi], dtype=np.float64)
        C0 = fit_nnls_batch(Xq, Hb_r)
        w = _compute_usage_match_weights(C0, sk_b["match_features"], append_l1=True, knn_cache=sk_b.get("knn_cache"))
        n_eff = float(1.0 / max(float(np.sum(w * w)), 1e-12))
        res = fit_calgep(Xq, Hb_r, ref_sketch=sk_b, seed=42)
        neff_rows.append({
            "cohort": "Baron_Pancreas", "scenario": sc_n,
            "n_ref": int(sk_b["n_ref"]), "n_q": int(len(qi)),
            "n_eff": n_eff, "neff_over_n0": n_eff / float(sk_b["n_ref"]),
            "max_weight_over_unif": float(np.max(w) * sk_b["n_ref"]),
            "k_hat": int(res["k_new"]),
            "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
        })
    df_neff = pd.DataFrame(neff_rows)
    df_neff.to_csv(res_path("neff_covariate_audit.csv", base_dir=out_dir, mkdir=True), index=False)

    # --- (C) Full Monocyte Precision / Recall / F1 + Unified 5-Seed 7x7 Confusion Matrix on Kang Pure-100% ---
    mono_rows: list[dict] = []
    ct_order_7 = ["CD14+Mono", "FCGR3A+Mono", "Dendritic", "CD4T", "CD8T", "B", "NK"]
    conf_counts: dict[str, np.ndarray] = {}
    for seed in range(5):
        rng_m = np.random.default_rng(8400 + seed)
        perm_c = rng_m.permutation(ctrl_k)
        ref_i, clf_i = perm_c[:3000], perm_c[3000:4500]
        q_s = rng_m.choice(stim_k, 2000, replace=False)
        gm_m = ref_gene_mask(X_k[ref_i], min_frac=0.01)
        Xr_m = slice_genes(X_k[ref_i], gm_m, to_dense_f64=True)
        Xc_m = slice_genes(X_k[clf_i], gm_m, to_dense_f64=True)
        Xq_m = slice_genes(X_k[q_s], gm_m, to_dense_f64=True)
        Cr_m, Hr_m, _ = build_reference_atlas(Xr_m, k_ref=10, seed=seed)
        sk_m = build_reference_sketch(Xr_m, Hr_m, C_ref=Cr_m, seed=seed)
        C_clf_m = fit_nnls_batch(Xc_m, Hr_m)
        clf_m = LogisticRegression(max_iter=500, random_state=seed)
        clf_m.fit(C_clf_m / (C_clf_m.sum(axis=1, keepdims=True) + 1e-12), ct_k[clf_i])

        C0_m = fit_nnls_batch(Xq_m, Hr_m)
        r_b1 = fit_calgep(Xq_m, Hr_m, ref_sketch=sk_m, ortho_beta=1.0, seed=seed)
        r_b0 = fit_calgep(Xq_m, Hr_m, ref_sketch=sk_m, ortho_beta=0.0, seed=seed)
        k_g = max(int(r_b1["k_new"]), 1)
        r_mcr = fit_fixed_h_mcr_als(Xq_m, Hr_m, k_new=k_g, n_iter=35, tol=1e-4, seed=seed, mu_ref=r_b1["mu_ref"], C_ref0=C0_m)
        r_jm = fit_joint_mu_nmf(Xq_m, Hr_m, k_new=k_g, n_iter=120, seed=seed, mu_ref=r_b1["mu_ref"], C_ref0=C0_m)
        ct_true = ct_k[q_s]

        for mname, C_hat in [
            ("Closed_NNLS", C0_m),
            ("Fixed_H_MCR_ALS_Gated", r_mcr["C_ref"]),
            ("Joint_MU_Gated", r_jm["C_ref"]),
            ("CalGEP_Beta0", r_b0["C_ref"]),
            ("CalGEP_Beta1", r_b1["C_ref"]),
        ]:
            pred = clf_m.predict(C_hat / (C_hat.sum(axis=1, keepdims=True) + 1e-12))
            macro_f1 = float(f1_score(ct_true, pred, average="macro", zero_division=0))
            micro_f1 = float(f1_score(ct_true, pred, average="micro", zero_division=0))

            if mname not in conf_counts:
                conf_counts[mname] = np.zeros((len(ct_order_7), len(ct_order_7)), dtype=np.int64)
            ct_idx_map = {c: idx for idx, c in enumerate(ct_order_7)}
            for tc, pc in zip(ct_true, pred):
                if tc in ct_idx_map and pc in ct_idx_map:
                    conf_counts[mname][ct_idx_map[tc], ct_idx_map[pc]] += 1

            def _prf(lbl: str) -> tuple[float, float, float]:
                yt = (ct_true == lbl).astype(int)
                yp = (pred == lbl).astype(int)
                return (
                    float(precision_score(yt, yp, zero_division=0)),
                    float(recall_score(yt, yp, zero_division=0)),
                    float(f1_score(yt, yp, zero_division=0)),
                )

            c14_p, c14_r, c14_f = _prf("CD14+Mono")
            fcg_p, fcg_r, fcg_f = _prf("FCGR3A+Mono")
            mono_rows.append({
                "seed": seed, "method": mname,
                "macro_f1": macro_f1, "micro_f1": micro_f1,
                "cd14_prec": c14_p, "cd14_rec": c14_r, "cd14_f1": c14_f,
                "fcgr3a_prec": fcg_p, "fcgr3a_rec": fcg_r, "fcgr3a_f1": fcg_f,
            })

    df_mono = pd.DataFrame(mono_rows)
    df_mono.to_csv(res_path("monocyte_precision_recall_audit.csv", base_dir=out_dir, mkdir=True), index=False)

    # Export unified 5-seed pooled 7x7 confusion matrix (exact 10,000 stimulated cells across 5 seeds)
    mf1_by_m = df_mono.groupby("method")["macro_f1"].mean().to_dict()
    mic_by_m = df_mono.groupby("method")["micro_f1"].mean().to_dict()
    conf_rows: list[dict] = []
    for mname, mat_c in conf_counts.items():
        row_tot = np.maximum(mat_c.sum(axis=1), 1)
        for i, tc in enumerate(ct_order_7):
            for j, pc in enumerate(ct_order_7):
                conf_rows.append({
                    "method": mname,
                    "true_ct": tc,
                    "pred_ct": pc,
                    "count_5seed": int(mat_c[i, j]),
                    "true_total_5seed": int(mat_c[i].sum()),
                    "frac": float(mat_c[i, j] / row_tot[i]),
                    "macro_f1_mean": float(mf1_by_m[mname]),
                    "micro_f1_mean": float(mic_by_m[mname]),
                })
    pd.DataFrame(conf_rows).to_csv(res_path("kang_stim_confusion_5seed.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[exp7_p1] Saved disjoint_cal ({len(df_disj)}), neff ({len(df_neff)}), monocyte PR ({len(df_mono)}), unified 5-seed confusion ({len(conf_rows)}) in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- Disjoint Y_dict/Y_cal ---")
    print(df_disj.groupby(["cohort", "cal_split_mode", "scenario"])[["triggered", "s1_over_tau"]].mean().round(3))
    print("\n--- N_e / N_0 ---")
    print(df_neff[["cohort", "scenario", "neff_over_n0", "max_weight_over_unif", "k_hat"]].round(3))
    print("\n--- Monocyte Precision/Recall/F1 + Macro/Micro-F1 (Kang Pure100, 5 seeds) ---")
    print(df_mono.groupby("method")[["macro_f1", "micro_f1", "cd14_prec", "cd14_rec", "cd14_f1", "fcgr3a_prec", "fcgr3a_rec", "fcgr3a_f1"]].mean().round(3))


def main() -> None:
    parser = argparse.ArgumentParser(description="Donor-isolated gate/mean audit, shrinkage control, M1 stability, 2x2 factorial, Stage-3 background, Reference Q-gate & P1 audits.")
    parser.add_argument(
        "--suite",
        choices=["all", "exp1", "exp2", "m1", "factorial2x2", "bg_stage3", "q_gate", "q_gate_lodo", "disjoint_cal", "cils_upgrade"],
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "exp1"):
        run_exp1_lodo_gate_and_mean_audit(args.out_dir)
    if args.suite in ("all", "exp2", "cils_upgrade"):
        run_exp2_repair_vs_shrinkage(args.out_dir)
    if args.suite in ("all", "m1"):
        run_m1_invariance_and_stability_audit(args.out_dir)
    if args.suite in ("all", "factorial2x2", "cils_upgrade"):
        run_factorial_2x2_leakage_vs_stateshift(args.out_dir)
    if args.suite in ("all", "bg_stage3", "cils_upgrade"):
        run_stage3_background_coexistence_audit(args.out_dir)
    if args.suite in ("all", "q_gate", "cils_upgrade"):
        run_ref_q_gate_comparison_audit(args.out_dir, lodo_only=False)
    if args.suite == "q_gate_lodo":
        run_ref_q_gate_comparison_audit(args.out_dir, lodo_only=True)
    if args.suite in ("all", "disjoint_cal", "cils_upgrade"):
        run_disjoint_cal_neff_monocyte_audit(args.out_dir)


if __name__ == "__main__":
    main()
