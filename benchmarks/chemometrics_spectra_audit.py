"""Synthetic non-negative overlapping spectra benchmark for chemometric validation (P0-2, P0-3, P0-4).

Evaluates CalGEP on controlled overlapping non-negative spectra (K = 3, L in {0, 1, 2}, G = 512, 5 seeds)
under AR(1) channel-correlated baseline noise, comparing:
  1. Compact-support (truncated-peak) exact selective anchors vs. smooth Gaussian-tail approximate anchors,
     across BOTH precursor-coupled (active rotational ambiguity A > 0) and uncoupled mixtures.
  2. Reference-calibrated spectral gate sigma_1(R) vs. matched-protocol Reference Q/Frobenius (SIMCA-like)
     gate vs. single-matrix ScreeNOT across null FPR and weak-to-strong localized (15%) and broad (50%)
     perturbation power (both at nominal alpha = 0.01 and at empirical matched FPR).
  3. True reference concentration C* NRMSE, signed bias, unknown spectrum cosine, objective trajectory,
     and runtime across Closed-NNLS, Fixed-H MCR-ALS (alternating exact NNLS), Joint-MU-NMF,
     CalGEP (beta = 0), and CalGEP (beta = 1), plus beta in [0, 4] sweep.
  4. Multi-component rank estimation accuracy for L in {0, 1, 2} and unknown spectrum fidelity vs. overlap.

All results are strictly simulated synthetic spectra (labeled explicitly in manuscript & outputs).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.extmath import randomized_svd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch, spectral_novelty_gate
from calgep.core import _compute_usage_match_weights, sketch_mean_vector
from calgep.gate import _anova_donor_shrinkage_factors
from calgep.solver import _run_anchored_cone_hals, _spectral_norm_ref
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    build_reference_atlas,
    exact_singular_values_fast,
    fit_fixed_h_mcr_als,
    fit_joint_mu_nmf,
    load_h5ad_filtered,
    load_kang_with_donors,
    ref_gene_mask,
    reference_q_residual_gate,
    res_path,
    screenot_k,
    slice_genes,
)


def _truncated_peak(x: np.ndarray, center: float, half_width: float) -> np.ndarray:
    """Strictly compact-support smooth raised-cosine peak (exact zeros outside [c-hw, c+hw])."""
    d = np.abs(x - center) / max(half_width, 1e-6)
    out = np.zeros_like(x, dtype=np.float64)
    m = d < 1.0
    out[m] = 0.5 * (1.0 + np.cos(np.pi * d[m]))
    return out


def _gaussian_peak(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    """Smooth Gaussian spectral peak with non-zero global tails (approximate anchors only)."""
    return np.exp(-0.5 * ((x - center) / max(sigma, 1e-6)) ** 2)


def make_spectral_dictionary(
    g: int = 512,
    anchor_mode: str = "exact_compact",
    overlap_level: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct K=3 reference spectra H (unit-L2 rows) and L=2 overlapping unknown spectra W*."""
    x = np.linspace(0.0, 1.0, g)
    s_w = float(np.clip(overlap_level, 0.05, 0.96))
    if anchor_mode == "exact_compact":
        # Three reference components with selective anchor bands + shared interior bands
        h1 = 1.0 * _truncated_peak(x, 0.14, 0.085) + 0.85 * _truncated_peak(x, 0.42, 0.095)
        h2 = 1.0 * _truncated_peak(x, 0.28, 0.085) + 0.80 * _truncated_peak(x, 0.56, 0.095)
        h3 = 1.0 * _truncated_peak(x, 0.86, 0.085) + 0.75 * _truncated_peak(x, 0.70, 0.095)
        H = np.vstack([h1, h2, h3])
        H /= np.linalg.norm(H, axis=1, keepdims=True)

        # Unknown 1 overlaps H1 & H2 interior bands; strictly zero on selective anchor bands
        shared1 = np.where((x >= 0.36) & (x <= 0.66), 0.75 * H[0] + 0.55 * H[1], 0.0)
        shared1 /= max(float(np.linalg.norm(shared1)), 1e-12)
        novel1 = np.where((x >= 0.38) & (x <= 0.75), _truncated_peak(x, 0.49, 0.055), 0.0)
        novel1 /= max(float(np.linalg.norm(novel1)), 1e-12)
        w1 = np.sqrt(s_w) * shared1 + np.sqrt(max(1.0 - s_w, 0.02)) * novel1
        w1 /= np.linalg.norm(w1)

        # Unknown 2 overlaps H2 & H3 interior bands; strictly zero on selective anchor bands
        shared2 = np.where((x >= 0.46) & (x <= 0.77), 0.45 * H[1] + 0.80 * H[2], 0.0)
        shared2 /= max(float(np.linalg.norm(shared2)), 1e-12)
        novel2 = np.where((x >= 0.46) & (x <= 0.77), _truncated_peak(x, 0.63, 0.055), 0.0)
        novel2 /= max(float(np.linalg.norm(novel2)), 1e-12)
        w2 = np.sqrt(s_w) * shared2 + np.sqrt(max(1.0 - s_w, 0.02)) * novel2
        w2 /= np.linalg.norm(w2)
    else:
        # Smooth Gaussian-tail peaks (no channel is strictly zero anywhere -> approximate anchors)
        h1 = 1.0 * _gaussian_peak(x, 0.16, 0.055) + 0.75 * _gaussian_peak(x, 0.42, 0.065)
        h2 = 1.0 * _gaussian_peak(x, 0.30, 0.055) + 0.75 * _gaussian_peak(x, 0.56, 0.065)
        h3 = 1.0 * _gaussian_peak(x, 0.84, 0.055) + 0.70 * _gaussian_peak(x, 0.70, 0.065)
        H = np.vstack([h1, h2, h3])
        H /= np.linalg.norm(H, axis=1, keepdims=True)

        sh1 = 0.70 * _gaussian_peak(x, 0.42, 0.060) + 0.50 * _gaussian_peak(x, 0.56, 0.060)
        sh1 /= np.linalg.norm(sh1)
        nv1 = _gaussian_peak(x, 0.49, 0.045)
        nv1 /= np.linalg.norm(nv1)
        w1 = np.sqrt(s_w) * sh1 + np.sqrt(max(1.0 - s_w, 0.02)) * nv1
        w1 /= np.linalg.norm(w1)

        sh2 = 0.45 * _gaussian_peak(x, 0.56, 0.060) + 0.75 * _gaussian_peak(x, 0.70, 0.060)
        sh2 /= np.linalg.norm(sh2)
        nv2 = _gaussian_peak(x, 0.63, 0.045)
        nv2 /= np.linalg.norm(nv2)
        w2 = np.sqrt(s_w) * sh2 + np.sqrt(max(1.0 - s_w, 0.02)) * nv2
        w2 /= np.linalg.norm(w2)

    return H, np.vstack([w1, w2]), x


def _ar1_correlated_noise(
    n: int, g: int, sigma: float, phi: float, rng: np.random.Generator
) -> np.ndarray:
    """Stationary AR(1) channel-correlated baseline noise plus subtle low-rank instrument drift."""
    eps = rng.normal(0.0, 1.0, size=(n, g))
    scale = np.sqrt(max(1.0 - phi * phi, 1e-6))
    E = np.empty_like(eps)
    E[:, 0] = eps[:, 0]
    for j in range(1, g):
        E[:, j] = phi * E[:, j - 1] + scale * eps[:, j]
    x = np.linspace(0.0, 1.0, g)
    b1 = np.cos(np.pi * x)
    b2 = np.sin(2.0 * np.pi * x)
    b1 /= np.linalg.norm(b1)
    b2 /= np.linalg.norm(b2)
    z = rng.normal(0.0, 1.0, size=(n, 2))
    drift = z @ np.vstack([b1, b2]) * (sigma * np.sqrt(g) * 0.22)
    return sigma * E + drift


def simulate_spectral_cohort(
    H: np.ndarray,
    W_true: np.ndarray,
    n_ref: int = 400,
    n_q: int = 250,
    l_true: int = 1,
    amp: float = 1.5,
    frac_active: float = 0.50,
    coupled_precursor: bool = False,
    noise_sigma: float = 0.05,
    ar_phi: float = 0.55,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate non-negative reference Y and query X with correlated baseline noise.

    When coupled_precursor=True, unknown component m activates preferentially on samples
    with positive baseline concentration in precursor H_m (creating genuine MCR rotational
    ambiguity A > 0 where C* - U A >= 0 stays feasible, mirroring within-lineage scRNA-seq
    perturbations and matrix-coupled analytical interferents).
    """
    rng = np.random.default_rng(seed)
    k_ref, g = H.shape

    if coupled_precursor:
        # Three distinct baseline mixture strata (mirroring cell types / matrix classes)
        def _sample_c(n_s: int) -> np.ndarray:
            cls = rng.integers(0, k_ref, size=n_s)
            C = rng.uniform(0.15, 0.55, size=(n_s, k_ref))
            for idx_i, c_k in enumerate(cls):
                C[idx_i, c_k] += rng.uniform(1.6, 2.6)
            return C

        C_ref = _sample_c(n_ref)
        C_q_true = _sample_c(n_q)
    else:
        C_ref = rng.lognormal(mean=0.2, sigma=0.45, size=(n_ref, k_ref))
        C_q_true = rng.lognormal(mean=0.2, sigma=0.45, size=(n_q, k_ref))

    E_ref = _ar1_correlated_noise(n_ref, g, sigma=noise_sigma, phi=ar_phi, rng=rng)
    E_q = _ar1_correlated_noise(n_q, g, sigma=noise_sigma, phi=ar_phi, rng=rng)

    Y = np.maximum(C_ref @ H + E_ref, 0.0)
    U_true = np.zeros((n_q, l_true), dtype=np.float64)
    if l_true > 0 and amp > 0.0:
        if coupled_precursor:
            # Unknown component m emerges inside samples where precursor H_m is dominant
            for m in range(l_true):
                dom_m = np.where(np.argmax(C_q_true, axis=1) == m)[0]
                n_act = max(1, int(round(len(dom_m) * min(frac_active * 2.0, 1.0))))
                idx = rng.choice(dom_m, size=min(n_act, len(dom_m)), replace=False)
                # Proportional to precursor concentration with random modulation -> strong A > 0 valley!
                U_true[idx, m] = amp * (0.45 + 0.35 * C_q_true[idx, m]) * rng.uniform(0.85, 1.15, size=len(idx))
        else:
            n_act = max(1, int(round(n_q * frac_active)))
            for m in range(l_true):
                idx = rng.choice(n_q, size=n_act, replace=False)
                U_true[idx, m] = amp * rng.uniform(0.7, 1.3, size=n_act)
        X = np.maximum(C_q_true @ H + U_true @ W_true[:l_true] + E_q, 0.0)
    else:
        X = np.maximum(C_q_true @ H + E_q, 0.0)

    return {
        "Y": Y,
        "X": X,
        "C_ref_true": C_ref,
        "C_q_true": C_q_true,
        "U_true": U_true,
        "W_true": W_true[:l_true],
    }


def _matched_w_cosine(W_hat: np.ndarray, W_true: np.ndarray) -> float:
    if W_hat.shape[0] == 0 or W_true.shape[0] == 0:
        return 0.0
    Wn = W_hat / np.maximum(np.linalg.norm(W_hat, axis=1, keepdims=True), 1e-12)
    Wt = W_true / np.maximum(np.linalg.norm(W_true, axis=1, keepdims=True), 1e-12)
    sim = np.abs(Wt @ Wn.T)
    ri, ci = linear_sum_assignment(-sim)
    return float(np.mean(sim[ri, ci]))


def _compute_overlap_rho(H: np.ndarray, w: np.ndarray) -> float:
    P_w = H.T @ np.linalg.solve(H @ H.T, H @ w)
    return float(np.linalg.norm(P_w) / max(float(np.linalg.norm(w)), 1e-12))


def run_chemometrics_spectra_benchmark(out_dir: Path) -> None:
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 0. Save representative overlapping spectral profiles (G = 512) for Fig. 1a
    # -------------------------------------------------------------------------
    H_ex, W_ex, grid_x = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=0.55)
    H_ga, W_ga, _ = make_spectral_dictionary(g=512, anchor_mode="gaussian_tail", overlap_level=0.55)
    prof_rows = []
    for i in range(len(grid_x)):
        prof_rows.append({
            "channel": i,
            "x_axis": float(grid_x[i]),
            "H1_exact": float(H_ex[0, i]),
            "H2_exact": float(H_ex[1, i]),
            "H3_exact": float(H_ex[2, i]),
            "W1_exact": float(W_ex[0, i]),
            "W2_exact": float(W_ex[1, i]),
            "H1_gauss": float(H_ga[0, i]),
            "H2_gauss": float(H_ga[1, i]),
            "H3_gauss": float(H_ga[2, i]),
            "W1_gauss": float(W_ga[0, i]),
        })
    pd.DataFrame(prof_rows).to_csv(res_path("chemometrics_spectra_profiles.csv", base_dir=out_dir, mkdir=True), index=False)

    # -------------------------------------------------------------------------
    # 1. Gate Comparison (P0-3 & P0-4): CalGEP sigma_1 vs Ref Q-gate vs ScreeNOT
    #    Localized 15% interferent subpopulation across G=512 channels
    #    100 null draws (20 queries x 5 seeds) + 50 per-amplitude draws -> exact matched-FPR power!
    # -------------------------------------------------------------------------
    gate_rows: list[dict] = []
    amps = [0.0, 0.25, 0.40, 0.55, 0.75, 1.00, 1.40, 1.90]
    rho_ex = _compute_overlap_rho(H_ex, W_ex[0])
    print(f"[spectra] Running gate FPR-power sweep (K=3, G=512, rho={rho_ex:.3f}, frac=15%)...", flush=True)

    for seed in range(5):
        sim_ref = simulate_spectral_cohort(
            H_ex, W_ex, n_ref=400, n_q=250, l_true=0,
            noise_sigma=0.055, ar_phi=0.55, seed=1000 + seed,
        )
        Y = sim_ref["Y"]
        C_y = fit_nnls_batch(Y, H_ex)
        sk = build_reference_sketch(Y, H_ex, C_ref=C_y, seed=seed)

        for amp in amps:
            n_rep = 20 if amp == 0.0 else 10
            for rep in range(n_rep):
                q_seed = 2000 + seed * 600 + int(round(amp * 100)) * 30 + rep
                sim_q = simulate_spectral_cohort(
                    H_ex, W_ex, n_ref=10, n_q=250,
                    l_true=(0 if amp == 0.0 else 1),
                    amp=amp, frac_active=0.15, noise_sigma=0.055, ar_phi=0.55, seed=q_seed,
                )
                Xq = sim_q["X"]
                C0 = fit_nnls_batch(Xq, H_ex)
                w = _compute_usage_match_weights(C0, sk["match_features"], append_l1=True, knn_cache=sk.get("knn_cache"))
                if int(np.sum(w > 0.0)) < 2:
                    w = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
                mu = sketch_mean_vector(sk, w)
                R_c = (Xq - C0 @ H_ex) - mu[None, :]

                k_cg, S_cg, tau_cg, _ = spectral_novelty_gate(
                    R_c, ref_sketch=sk, ref_weights=w, k_max=10, n_draws=200, alpha=0.01, seed=q_seed
                )
                q_res = reference_q_residual_gate(
                    R_c, ref_sketch=sk, ref_weights=w, n_draws=200, alpha=0.01, seed=q_seed
                )
                s_full = exact_singular_values_fast(R_c)
                k_sn, rat_sn, _, _ = screenot_k(R_c, k_cap=10, s=s_full)

                gate_rows.append({
                    "seed": seed,
                    "rep": rep,
                    "amplitude": float(amp),
                    "is_null": int(amp == 0.0),
                    "overlap_rho": rho_ex,
                    "calgep_triggered": int(k_cg > 0),
                    "calgep_k_hat": int(k_cg),
                    "calgep_ratio": float(S_cg[0] / max(tau_cg, 1e-12)),
                    "ref_q_triggered": int(q_res["triggered"]),
                    "ref_q_ratio": float(q_res["q_over_tau"]),
                    "ref_q_z": float(q_res["z_score"]),
                    "screenot_triggered": int(k_sn > 0),
                    "screenot_ratio": float(rat_sn),
                })

    df_gate = pd.DataFrame(gate_rows)
    df_gate.to_csv(res_path("chemometrics_spectra_gate.csv", base_dir=out_dir, mkdir=True), index=False)

    # -------------------------------------------------------------------------
    # 2. Concentration C* & Unknown Spectrum W* Recovery (P0-2 & P0-4)
    #    Three regimes:
    #      - exact_coupled: compact selective anchors + precursor-coupled baseline (active A>0 ambiguity)
    #      - gaussian_coupled: smooth Gaussian-tail anchors + precursor-coupled baseline
    #      - exact_uncoupled: compact selective anchors + uncoupled baseline (local-rank zero-conc. limit)
    # -------------------------------------------------------------------------
    rec_rows: list[dict] = []
    beta_rows: list[dict] = []
    print("[spectra] Running solver recovery & beta sweep across 3 regimes...", flush=True)

    regimes = [
        ("exact_coupled", "exact_compact", True),
        ("gaussian_coupled", "gaussian_tail", True),
        ("exact_uncoupled", "exact_compact", False),
    ]
    for reg_label, anchor_mode, coupled in regimes:
        H, W_true, _ = make_spectral_dictionary(g=512, anchor_mode=anchor_mode, overlap_level=0.55)
        rho_val = _compute_overlap_rho(H, W_true[0])
        for seed in range(5):
            sim = simulate_spectral_cohort(
                H, W_true, n_ref=400, n_q=300, l_true=1,
                amp=(1.6 if coupled else 1.8), frac_active=0.50, coupled_precursor=coupled,
                noise_sigma=0.045, ar_phi=0.55, seed=3000 + seed * 17,
            )
            Y, X, C_true, U_true, Wt = sim["Y"], sim["X"], sim["C_q_true"], sim["U_true"], sim["W_true"]
            act = U_true[:, 0] > 0.0
            C_y = fit_nnls_batch(Y, H)
            sk = build_reference_sketch(Y, H, C_ref=C_y, seed=seed)
            C0 = fit_nnls_batch(X, H)

            t_b1_0 = time.perf_counter()
            res_b1 = fit_calgep(X, H, ref_sketch=sk, ortho_beta=1.0, seed=seed)
            t_b1 = time.perf_counter() - t_b1_0
            k_hat = max(int(res_b1["k_new"]), 1)
            mu = res_b1["mu_ref"]

            t_b0_0 = time.perf_counter()
            res_b0 = fit_calgep(X, H, ref_sketch=sk, ortho_beta=0.0, seed=seed)
            t_b0 = time.perf_counter() - t_b0_0

            res_mcr = fit_fixed_h_mcr_als(
                X, H, k_new=k_hat, n_iter=35, tol=1e-4, seed=seed, mu_ref=mu, C_ref0=C0, record_trace=True
            )
            res_jmu = fit_joint_mu_nmf(X, H, k_new=k_hat, n_iter=120, seed=seed, mu_ref=mu, C_ref0=C0)

            c_true_norm = float(np.linalg.norm(C_true[act]))
            c_nnls_nrmse = float(np.linalg.norm(C0[act] - C_true[act]) / max(c_true_norm, 1e-12))

            solvers = [
                ("Closed_NNLS", C0, np.zeros((X.shape[0], 0)), np.zeros((0, X.shape[1])), 0, 0.0),
                ("Fixed_H_MCR_ALS", res_mcr["C_ref"], res_mcr["C_new"], res_mcr["H_raw"], res_mcr["n_iter_used"], res_mcr["runtime"]),
                ("Joint_MU_NMF", res_jmu["C_ref"], res_jmu["C_new"], res_jmu["H_raw"], 120, res_jmu["runtime"]),
                ("CalGEP_Beta0", res_b0["C_ref"], res_b0["C_new"], res_b0["H_new"], res_b0["n_iter_used"], t_b0),
                ("CalGEP_Beta1", res_b1["C_ref"], res_b1["C_new"], res_b1["H_new"], res_b1["n_iter_used"], t_b1),
            ]
            for mname, C_hat, U_hat, W_hat, n_it, rt in solvers:
                diff = C_hat[act] - C_true[act]
                nrmse = float(np.linalg.norm(diff) / max(c_true_norm, 1e-12))
                nrmse_all = float(np.linalg.norm(C_hat - C_true) / max(float(np.linalg.norm(C_true)), 1e-12))
                signed_bias = float(np.mean(diff.sum(axis=1)))
                abs_bias = float(np.mean(np.abs(diff).sum(axis=1)))
                red_pct = 100.0 * (c_nnls_nrmse - nrmse) / max(c_nnls_nrmse, 1e-12)
                w_cos = _matched_w_cosine(W_hat, Wt)
                max_hw = float(np.max(np.abs(H @ W_hat.T))) if W_hat.shape[0] > 0 else 0.0
                recon = 0.5 * float(np.sum((X - C_hat @ H - (U_hat @ W_hat if W_hat.shape[0] > 0 else 0.0)) ** 2))
                rec_rows.append({
                    "regime": reg_label,
                    "anchor_mode": anchor_mode,
                    "coupled_precursor": bool(coupled),
                    "overlap_rho": rho_val,
                    "seed": seed,
                    "method": mname,
                    "k_hat": int(k_hat if mname != "Closed_NNLS" else 0),
                    "c_nrmse_act": nrmse,
                    "c_nrmse_all": nrmse_all,
                    "c_red_vs_nnls_pct": red_pct,
                    "c_signed_bias": signed_bias,
                    "c_l1_err": abs_bias,
                    "w_cosine": w_cos,
                    "max_cos_hw": max_hw,
                    "recon_obj": recon,
                    "n_iter": int(n_it),
                    "runtime_sec": float(rt),
                })

            for beta in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                rb = fit_calgep(X, H, ref_sketch=sk, ortho_beta=beta, seed=seed)
                diff = rb["C_ref"][act] - C_true[act]
                nrmse = float(np.linalg.norm(diff) / max(c_true_norm, 1e-12))
                beta_rows.append({
                    "regime": reg_label,
                    "anchor_mode": anchor_mode,
                    "coupled_precursor": bool(coupled),
                    "seed": seed,
                    "beta": float(beta),
                    "c_nrmse_act": nrmse,
                    "c_signed_bias": float(np.mean(diff.sum(axis=1))),
                    "w_cosine": _matched_w_cosine(rb["H_new"], Wt),
                    "max_cos_hw": float(np.max(np.abs(H @ rb["H_new"].T))) if rb["H_new"].shape[0] > 0 else 0.0,
                })

    pd.DataFrame(rec_rows).to_csv(res_path("chemometrics_spectra_recovery.csv", base_dir=out_dir, mkdir=True), index=False)
    pd.DataFrame(beta_rows).to_csv(res_path("chemometrics_spectra_beta.csv", base_dir=out_dir, mkdir=True), index=False)

    # -------------------------------------------------------------------------
    # 3. Multi-Component Rank Accuracy (L in {0, 1, 2}) & Overlap Sweep (coupled)
    # -------------------------------------------------------------------------
    rank_rows: list[dict] = []
    print("[spectra] Running rank L={0,1,2} & overlap sweep...", flush=True)
    for ov in (0.20, 0.45, 0.70, 0.88):
        H_ov, W_ov, _ = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=ov)
        rho1 = _compute_overlap_rho(H_ov, W_ov[0])
        for l_true in (0, 1, 2):
            for seed in range(5):
                sim = simulate_spectral_cohort(
                    H_ov, W_ov, n_ref=400, n_q=300, l_true=l_true,
                    amp=(0.0 if l_true == 0 else 1.6), frac_active=0.50, coupled_precursor=True,
                    noise_sigma=0.045, ar_phi=0.55, seed=5000 + int(ov * 100) * 10 + l_true * 30 + seed,
                )
                Y, X, C_true, Wt = sim["Y"], sim["X"], sim["C_q_true"], sim["W_true"]
                C_y = fit_nnls_batch(Y, H_ov)
                sk = build_reference_sketch(Y, H_ov, C_ref=C_y, seed=seed)
                res = fit_calgep(X, H_ov, ref_sketch=sk, ortho_beta=1.0, seed=seed)
                C0 = fit_nnls_batch(X, H_ov)
                res_mcr = fit_fixed_h_mcr_als(
                    X, H_ov, k_new=max(int(res["k_new"]), 0), n_iter=35, tol=1e-4,
                    seed=seed, mu_ref=res["mu_ref"], C_ref0=C0,
                )
                c_norm = max(float(np.linalg.norm(C_true)), 1e-12)
                rank_rows.append({
                    "overlap_param": float(ov),
                    "overlap_rho": rho1,
                    "l_true": int(l_true),
                    "seed": seed,
                    "k_hat": int(res["k_new"]),
                    "exact_rank": int(res["k_new"] == l_true),
                    "w_cosine_calgep": _matched_w_cosine(res["H_new"], Wt) if l_true > 0 else float("nan"),
                    "w_cosine_mcr": _matched_w_cosine(res_mcr["H_raw"], Wt) if l_true > 0 else float("nan"),
                    "c_nrmse_calgep": float(np.linalg.norm(res["C_ref"] - C_true) / c_norm),
                    "c_nrmse_mcr": float(np.linalg.norm(res_mcr["C_ref"] - C_true) / c_norm),
                    "c_nrmse_nnls": float(np.linalg.norm(C0 - C_true) / c_norm),
                })

    pd.DataFrame(rank_rows).to_csv(res_path("chemometrics_spectra_rank.csv", base_dir=out_dir, mkdir=True), index=False)

    # -------------------------------------------------------------------------
    # 4. Oracle-Based Structured Initialization Diagnostic (P0-1/P0-2/P0-4)
    # -------------------------------------------------------------------------
    df_band, df_init_sum = run_init_sensitivity_audit(out_dir)

    print(f"[spectra] Completed synthetic spectra benchmark in {time.perf_counter() - t0:.1f}s", flush=True)

    print("\n--- Initialization-Sensitivity Range Summary (min..max across a_init in [0, 0.8]) ---")
    print(df_band.groupby(["anchor_mode", "solver", "beta"])["c_nrmse_act"].agg(["min", "mean", "max"]).round(3))

    # Console summary including matched empirical FPR=0.05 power
    null_g = df_gate[df_gate["is_null"] == 1]
    t_cg_05 = float(np.quantile(null_g["calgep_ratio"], 0.95))
    t_q_05 = float(np.quantile(null_g["ref_q_ratio"], 0.95))
    df_gate["cg_fpr05"] = (df_gate["calgep_ratio"] > t_cg_05).astype(int)
    df_gate["q_fpr05"] = (df_gate["ref_q_ratio"] > t_q_05).astype(int)
    print("\n--- Gate Summary (G=512, 15% localized interferent) ---")
    print(df_gate.groupby("amplitude")[["calgep_triggered", "ref_q_triggered", "screenot_triggered", "cg_fpr05", "q_fpr05"]].mean().round(3))

    df_r = pd.DataFrame(rec_rows)
    print("\n--- Recovery Summary ---")
    print(df_r.groupby(["regime", "method"])[["c_nrmse_act", "c_red_vs_nnls_pct", "c_signed_bias", "w_cosine", "max_cos_hw", "runtime_sec"]].mean().round(4))

    df_rk = pd.DataFrame(rank_rows)
    print("\n--- Rank Summary (coupled) ---")
    print(df_rk.groupby(["overlap_param", "l_true"])[["exact_rank", "w_cosine_calgep", "w_cosine_mcr", "c_nrmse_calgep", "c_nrmse_mcr", "c_nrmse_nnls"]].mean().round(3))


def run_init_sensitivity_audit(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oracle-based structured initialization diagnostic (a_init in [0, 0.8]) logging C-diff, final_obj & convergence."""
    t0 = time.perf_counter()
    band_rows: list[dict] = []
    summary_rows: list[dict] = []
    print("[audit_init] Running structured nonnegative initialization diagnostic (5 seeds)...", flush=True)

    for anchor_mode in ("exact_compact", "gaussian_tail"):
        H_b, Wt_b, _ = make_spectral_dictionary(g=512, anchor_mode=anchor_mode, overlap_level=0.55)
        H_bar = _spectral_norm_ref(H_b)
        for seed in range(5):
            sim = simulate_spectral_cohort(
                H_b, Wt_b, n_ref=400, n_q=300, l_true=1,
                amp=1.6, frac_active=0.50, coupled_precursor=True,
                noise_sigma=0.045, ar_phi=0.55, seed=6000 + seed * 19,
            )
            X, C_true, U_true, Wt = sim["X"], sim["C_q_true"], sim["U_true"], sim["W_true"]
            act = U_true[:, 0] > 0.0
            C0 = fit_nnls_batch(X, H_b)
            mu_zero = np.zeros(X.shape[1], dtype=np.float64)
            cn = max(float(np.linalg.norm(C_true[act])), 1e-12)
            c0_nrmse = float(np.linalg.norm(C0[act] - C_true[act]) / cn)

            def _eval_obj(Cr: np.ndarray, Cn: np.ndarray, Wn: np.ndarray, beta_val: float) -> float:
                res_m = X - Cr @ H_b - Cn @ Wn
                data_term = 0.5 * float(np.sum(res_m * res_m))
                if beta_val <= 0.0 or Wn.shape[0] == 0:
                    return data_term
                pen = 0.0
                for m_idx in range(Wn.shape[0]):
                    hw = H_bar @ Wn[m_idx]
                    pen += float(np.dot(Cn[:, m_idx], Cn[:, m_idx])) * float(np.dot(hw, hw))
                return data_term + 0.5 * beta_val * pen

            # Collect per-(solver, beta) recovered (C_act, W, obj, nrmse, converged) across a_init
            solutions: dict[tuple[str, float], list[tuple[np.ndarray, np.ndarray, float, float, int]]] = {}

            for a_init in (0.0, 0.2, 0.4, 0.6, 0.8):
                w0 = Wt[0] + a_init * H_b[0]
                w0 /= float(np.linalg.norm(w0))
                u0 = U_true.copy()

                # (a) Fixed-H MCR-ALS (exact alternating NNLS, beta=0, 45 iterations)
                H_mcr = w0[None, :].copy()
                prev_obj_m = float("inf")
                rel_chg_m = float("inf")
                for _it in range(45):
                    C_all = fit_nnls_batch(X, np.vstack([H_b, H_mcr]))
                    Cr_m, Cn_m = C_all[:, :3], C_all[:, 3:]
                    R_rem = X - Cr_m @ H_b
                    den = max(float(np.dot(Cn_m[:, 0], Cn_m[:, 0])), 1e-12)
                    H_mcr = np.maximum((Cn_m[:, 0] @ R_rem) / den, 0.0)[None, :]
                    nrm = float(np.linalg.norm(H_mcr[0]))
                    if nrm > 1e-12:
                        H_mcr[0] /= nrm
                        Cn_m[:, 0] *= nrm
                    if _it >= 43:
                        cur_obj_m = _eval_obj(Cr_m, Cn_m, H_mcr, 0.0)
                        if _it == 44:
                            rel_chg_m = abs(prev_obj_m - cur_obj_m) / max(prev_obj_m, 1.0)
                        prev_obj_m = cur_obj_m
                obj_m = prev_obj_m
                conv_m = int(rel_chg_m <= 1e-4)
                diff_m = Cr_m[act] - C_true[act]
                nrmse_m = float(np.linalg.norm(diff_m) / cn)
                band_rows.append({
                    "anchor_mode": anchor_mode, "seed": seed, "solver": "Fixed_H_MCR_ALS",
                    "beta": 0.0, "a_init": float(a_init), "closed_nnls_nrmse": c0_nrmse,
                    "c_nrmse_act": nrmse_m,
                    "c_signed_bias": float(np.mean(diff_m.sum(axis=1))),
                    "w_cosine": _matched_w_cosine(H_mcr, Wt),
                    "max_cos_hw": float(np.max(np.abs(H_b @ H_mcr.T))),
                    "final_obj": float(obj_m),
                    "n_iter_used": 45,
                    "rel_obj_change": float(rel_chg_m),
                    "converged_1e4": conv_m,
                })
                solutions.setdefault(("Fixed_H_MCR_ALS", 0.0), []).append(
                    (Cr_m[act].copy(), H_mcr[0].copy(), float(obj_m), nrmse_m, conv_m)
                )

                # (b) CalGEP HALS across beta in [0, 4]
                U_s = u0 / max(float(np.linalg.norm(u0)), 1e-12)
                S_s = np.array([float(np.linalg.norm(u0))], dtype=np.float64)
                Vt_s = w0[None, :]
                for beta in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                    Cr_h, Cn_h, Hn_h, _, it_h = _run_anchored_cone_hals(
                        X, H_b, C0, mu_zero, U_s, S_s, Vt_s, 1, ortho_beta=beta, n_iter=60, tol=1e-6
                    )
                    obj_h = _eval_obj(Cr_h, Cn_h, Hn_h, beta)
                    conv_h = int(it_h < 60)
                    diff_h = Cr_h[act] - C_true[act]
                    nrmse_h = float(np.linalg.norm(diff_h) / cn)
                    band_rows.append({
                        "anchor_mode": anchor_mode, "seed": seed, "solver": "CalGEP_HALS",
                        "beta": float(beta), "a_init": float(a_init), "closed_nnls_nrmse": c0_nrmse,
                        "c_nrmse_act": nrmse_h,
                        "c_signed_bias": float(np.mean(diff_h.sum(axis=1))),
                        "w_cosine": _matched_w_cosine(Hn_h, Wt),
                        "max_cos_hw": float(np.max(np.abs(H_b @ Hn_h.T))) if Hn_h.shape[0] > 0 else 0.0,
                        "final_obj": float(obj_h),
                        "n_iter_used": int(it_h),
                        "rel_obj_change": float("nan"),
                        "converged_1e4": conv_h,
                    })
                    w_vec_h = Hn_h[0].copy() if Hn_h.shape[0] > 0 else np.zeros(X.shape[1])
                    solutions.setdefault(("CalGEP_HALS", float(beta)), []).append(
                        (Cr_h[act].copy(), w_vec_h, float(obj_h), nrmse_h, conv_h)
                    )

            for (sname, bval), sol_list in solutions.items():
                max_c_diff = 0.0
                max_w_diff = 0.0
                for i in range(len(sol_list)):
                    for j in range(i + 1, len(sol_list)):
                        c_d = float(np.linalg.norm(sol_list[i][0] - sol_list[j][0]) / cn)
                        w_d = float(np.linalg.norm(sol_list[i][1] - sol_list[j][1]))
                        max_c_diff = max(max_c_diff, c_d)
                        max_w_diff = max(max_w_diff, w_d)
                objs = [s[2] for s in sol_list]
                nrmses = [s[3] for s in sol_list]
                convs = [s[4] for s in sol_list]
                summary_rows.append({
                    "anchor_mode": anchor_mode,
                    "seed": seed,
                    "solver": sname,
                    "beta": bval,
                    "c_nrmse_min": float(min(nrmses)),
                    "c_nrmse_max": float(max(nrmses)),
                    "c_nrmse_span": float(max(nrmses) - min(nrmses)),
                    "max_c_pair_diff": max_c_diff,
                    "max_w_pair_diff": max_w_diff,
                    "obj_min": float(min(objs)),
                    "obj_max": float(max(objs)),
                    "obj_rel_span": float((max(objs) - min(objs)) / max(min(objs), 1e-12)),
                    "converged_frac": float(np.mean(convs)),
                })

    df_band = pd.DataFrame(band_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_band.to_csv(res_path("chemometrics_spectra_band.csv", base_dir=out_dir, mkdir=True), index=False)
    df_sum.to_csv(res_path("chemometrics_spectra_init_summary.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[audit_init] Saved band ({len(df_band)}) & init_summary ({len(df_sum)}) in {time.perf_counter() - t0:.1f}s", flush=True)
    print(df_sum.groupby(["anchor_mode", "solver", "beta"])[["c_nrmse_span", "max_c_pair_diff", "max_w_pair_diff", "obj_rel_span", "converged_frac"]].mean().round(5))
    return df_band, df_sum


def run_val_null_gate_audit(out_dir: Path) -> pd.DataFrame:
    """Independent 100-null validation set (P0-3) to decouple matched-1%-FPR operating cutoff from test evaluation."""
    t0 = time.perf_counter()
    H_ex, W_ex, _ = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=0.55)
    rho_ex = _compute_overlap_rho(H_ex, W_ex[0])
    val_rows: list[dict] = []
    print("[audit_val_null] Generating 100 independent validation nulls (5 seeds x 20)...", flush=True)

    for seed_idx in range(5):
        ref_seed = 8000 + seed_idx
        sim_ref = simulate_spectral_cohort(
            H_ex, W_ex, n_ref=400, n_q=250, l_true=0,
            noise_sigma=0.055, ar_phi=0.55, seed=ref_seed,
        )
        Y = sim_ref["Y"]
        C_y = fit_nnls_batch(Y, H_ex)
        sk = build_reference_sketch(Y, H_ex, C_ref=C_y, seed=ref_seed)
        for rep in range(20):
            q_seed = 9000 + seed_idx * 100 + rep
            sim_q = simulate_spectral_cohort(
                H_ex, W_ex, n_ref=10, n_q=250, l_true=0,
                amp=0.0, frac_active=0.15, noise_sigma=0.055, ar_phi=0.55, seed=q_seed,
            )
            Xq = sim_q["X"]
            C0 = fit_nnls_batch(Xq, H_ex)
            w = _compute_usage_match_weights(C0, sk["match_features"], append_l1=True, knn_cache=sk.get("knn_cache"))
            if int(np.sum(w > 0.0)) < 2:
                w = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
            mu = sketch_mean_vector(sk, w)
            R_c = (Xq - C0 @ H_ex) - mu[None, :]
            k_cg, S_cg, tau_cg, _ = spectral_novelty_gate(
                R_c, ref_sketch=sk, ref_weights=w, k_max=10, n_draws=200, alpha=0.01, seed=q_seed
            )
            q_res = reference_q_residual_gate(
                R_c, ref_sketch=sk, ref_weights=w, n_draws=200, alpha=0.01, seed=q_seed
            )
            val_rows.append({
                "seed_idx": seed_idx,
                "rep": rep,
                "overlap_rho": rho_ex,
                "calgep_triggered_nom": int(k_cg > 0),
                "calgep_ratio": float(S_cg[0] / max(tau_cg, 1e-12)),
                "ref_q_triggered_nom": int(q_res["triggered"]),
                "ref_q_ratio": float(q_res["q_over_tau"]),
            })

    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(res_path("chemometrics_spectra_gate_val.csv", base_dir=out_dir, mkdir=True), index=False)

    # Evaluate out-of-sample matched-1%-FPR operating point on primary chemometrics_spectra_gate.csv
    p_prim = res_path("chemometrics_spectra_gate.csv", base_dir=out_dir)
    if p_prim.exists():
        df_g = pd.read_csv(p_prim)
        # 99th percentile on independent 100 validation nulls (empirical 1% operating point)
        cut_cg = float(np.quantile(df_val["calgep_ratio"], 0.99))
        cut_q = float(np.quantile(df_val["ref_q_ratio"], 0.99))
        df_g["calgep_val1pct"] = (df_g["calgep_ratio"] > cut_cg).astype(int)
        df_g["ref_q_val1pct"] = (df_g["ref_q_ratio"] > cut_q).astype(int)
        print(f"[audit_val_null] Val-set nominal FP: CalGEP={df_val['calgep_triggered_nom'].sum()}/100, Q={df_val['ref_q_triggered_nom'].sum()}/100 | cut_cg={cut_cg:.4f}, cut_q={cut_q:.4f} ({time.perf_counter() - t0:.1f}s)")
        print(df_g.groupby("amplitude")[["calgep_triggered", "ref_q_triggered", "calgep_val1pct", "ref_q_val1pct"]].mean().round(3))
    return df_val


def _fast_exact_top_sv(R_b: np.ndarray, rng: np.random.Generator, n_iter: int = 5, block: int = 2) -> float:
    """Fast exact leading singular value sigma_1(R_b) via float32 block subspace iteration (exact to <1e-4)."""
    R32 = R_b.astype(np.float32, copy=False)
    v = rng.standard_normal((R32.shape[1], block)).astype(np.float32)
    for _ in range(n_iter):
        u = R32 @ v
        u, _ = np.linalg.qr(u, mode="reduced")
        v = R32.T @ u
        v, _ = np.linalg.qr(v, mode="reduced")
    u = R32 @ v
    # Exact singular value of the 2-column projection
    s_vals = np.linalg.svd(u.astype(np.float64), compute_uv=False)
    return float(s_vals[0])


def _fullgene_multinomial_q_and_s1(
    R_ref: np.ndarray,
    w_vec: np.ndarray,
    n_q: int,
    n_draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact full-gene Q = ||R_b||_F^2 and sigma_1(R_b) on IDENTICAL explicit resampled matrices R_b."""
    rng = np.random.default_rng(seed)
    n_ref = R_ref.shape[0]
    w = np.asarray(w_vec, dtype=np.float64).ravel()
    w = w / max(float(np.sum(w)), 1e-12)
    n_eff = max(int(np.floor(1.0 / max(float(np.sum(w * w)), 1e-12))), 2)
    mu_w = w @ R_ref
    R_c = (R_ref - mu_w[None, :]).astype(np.float32)
    q_null = np.empty(n_draws, dtype=np.float64)
    s1_null = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        iq = rng.choice(n_ref, size=n_q, replace=True, p=w)
        ir = rng.choice(n_ref, size=n_eff, replace=True, p=w)
        d_mu = R_c[ir].mean(axis=0, dtype=np.float64).astype(np.float32)
        R_b = R_c[iq] - d_mu[None, :]
        q_null[b] = float(np.sum(R_b.astype(np.float64) ** 2))
        s1_null[b] = _fast_exact_top_sv(R_b, rng, n_iter=4, block=2)
    return q_null, s1_null


def _fullgene_donorblock_q_and_s1(
    R_ref: np.ndarray,
    ref_donors: np.ndarray,
    w_vec: np.ndarray,
    n_q: int,
    n_draws: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact un-sketched full-gene ANOVA donor-block bootstrap computing BOTH Q and sigma_1 on identical explicit R_b."""
    rng = np.random.default_rng(seed)
    d_arr = np.asarray(ref_donors).ravel()
    valid_ids = [did for did in np.unique(d_arr) if int(np.sum(d_arr == did)) >= 50]
    n_donors = len(valid_ids)
    n_ref, g = R_ref.shape

    codes = np.full(n_ref, -1, dtype=np.int32)
    n_eff_d = np.zeros(n_donors, dtype=np.float64)
    donor_means = np.zeros((n_donors, g), dtype=np.float64)
    R_w = R_ref.copy()
    var_within_sum = 0.0
    n_valid = 0
    for idx_d, did in enumerate(valid_ids):
        m = d_arr == did
        nd = int(np.sum(m))
        codes[m] = idx_d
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
    d_shifts = (offsets * psi_d[:, None]).astype(np.float32)
    R_w32 = R_w.astype(np.float32)

    q_null = np.empty(n_draws, dtype=np.float64)
    s1_null = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        dq = int(rng.integers(0, n_donors))
        dr = rng.integers(0, n_donors, size=n_donors)
        d_net = d_shifts[dq] - d_shifts[dr].mean(axis=0)
        iq = rng.choice(n_ref, size=n_q, replace=True, p=w_db)
        R_b = R_w32[iq] + d_net[None, :]
        q_null[b] = float(np.sum(R_b.astype(np.float64) ** 2))
        s1_null[b] = _fast_exact_top_sv(R_b, rng, n_iter=4, block=2)
    return q_null, s1_null


def _eval_fullgene_vs_sketch_case(
    cohort: str,
    category: str,
    scenario: str,
    is_null: bool,
    seed: int,
    Xq: np.ndarray,
    H_ref: np.ndarray,
    R_ref: np.ndarray,
    sk: dict,
    ref_donors: np.ndarray | None = None,
    n_draws: int = 200,
    alpha: float = 0.01,
) -> dict:
    """Compare exact full-gene Q & sigma_1 vs compact-sketch Q & sigma_1 on identical query & reference."""
    C0 = fit_nnls_batch(Xq, H_ref)
    w = _compute_usage_match_weights(C0, sk["match_features"], append_l1=True, knn_cache=sk.get("knn_cache"))
    if int(np.sum(w > 0.0)) < 2:
        w = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
    mu_ex = w @ R_ref
    mu_sk = sketch_mean_vector(sk, w)
    R_ex = (Xq - C0 @ H_ref) - mu_ex[None, :]
    R_sk = (Xq - C0 @ H_ref) - mu_sk[None, :]

    q_obs_ex = float(np.sum(R_ex * R_ex))
    q_obs_sk = float(np.sum(R_sk * R_sk))
    _, s_ex, _ = randomized_svd(R_ex, n_components=1, n_oversamples=4, n_iter=4, random_state=seed)
    s1_obs_ex = float(s_ex[0])

    # Sketch gates (exact calls used in manuscript)
    k_sk, S_sk, tau_s1_sk, _ = spectral_novelty_gate(
        R_sk, ref_sketch=sk, ref_weights=w, k_max=5, n_draws=n_draws, alpha=alpha, seed=seed
    )
    q_sk_res = reference_q_residual_gate(
        R_sk, ref_sketch=sk, ref_weights=w, n_draws=n_draws, alpha=alpha, seed=seed
    )

    # Full-gene explicit draws (identical explicit R_b for BOTH Q and sigma_1)
    if ref_donors is not None:
        q_fg_draws, s1_fg_draws = _fullgene_donorblock_q_and_s1(R_ref, ref_donors, w, Xq.shape[0], n_draws, seed)
    else:
        q_fg_draws, s1_fg_draws = _fullgene_multinomial_q_and_s1(R_ref, w, Xq.shape[0], n_draws, seed)

    q_lvl = min(1.0, float(np.ceil((1.0 - alpha) * (n_draws + 1.0)) / n_draws))
    tau_q_fg = float(np.quantile(q_fg_draws, q_lvl))
    tau_s1_fg = float(np.quantile(s1_fg_draws, q_lvl))

    trig_s1_fg = int(s1_obs_ex > tau_s1_fg)
    trig_s1_sk = int(k_sk > 0)
    trig_q_fg = int(q_obs_ex > tau_q_fg)
    trig_q_sk = int(q_sk_res["triggered"])

    return {
        "cohort": cohort,
        "category": category,
        "scenario": scenario,
        "is_null": int(is_null),
        "mode": "donor_block" if ref_donors is not None else "multinomial",
        "n_q": int(Xq.shape[0]),
        "n_genes": int(Xq.shape[1]),
        "s1_obs_fg": s1_obs_ex,
        "tau_s1_fg": tau_s1_fg,
        "tau_s1_sk": float(tau_s1_sk),
        "tau_s1_sk_over_fg": float(tau_s1_sk / max(tau_s1_fg, 1e-12)),
        "trig_s1_fg": trig_s1_fg,
        "trig_s1_sk": trig_s1_sk,
        "s1_agree": int(trig_s1_fg == trig_s1_sk),
        "q_obs_fg": q_obs_ex,
        "q_obs_sk": q_obs_sk,
        "tau_q_fg": tau_q_fg,
        "tau_q_sk": float(q_sk_res["tau_q"]),
        "tau_q_sk_over_fg": float(q_sk_res["tau_q"] / max(tau_q_fg, 1e-12)),
        "trig_q_fg": trig_q_fg,
        "trig_q_sk": trig_q_sk,
        "q_agree": int(trig_q_fg == trig_q_sk),
    }


def _kang_lodo_fg_worker(d_idx: int) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond_k = obs_k["condition"].astype(str).values
    don_k = obs_k["donor"].astype(str).values
    ctrl_idx = np.where(cond_k == "control")[0]
    don_c = don_k[ctrl_idx]
    uniq_d = sorted(np.unique(don_c))
    d_id = uniq_d[d_idx]
    rng = np.random.default_rng(42 + d_idx)
    qm = don_c == d_id
    ri = np.where(~qm)[0]
    if len(ri) > 4000:
        ri = rng.choice(ri, 4000, replace=False)
    ref_i, ho_i = ctrl_idx[ri], ctrl_idx[qm]
    gm = ref_gene_mask(X_k[ref_i], min_frac=0.01)
    Xr = slice_genes(X_k[ref_i], gm, to_dense_f64=True)
    Xq = slice_genes(X_k[ho_i], gm, to_dense_f64=True)
    Cr, Hr, Rr = build_reference_atlas(Xr, k_ref=7, seed=42)
    sk = build_reference_sketch(Xr, Hr, C_ref=Cr, ref_donors=don_k[ref_i], seed=42)
    res = _eval_fullgene_vs_sketch_case(
        "Kang_PBMC", "LODO_Null", f"donor_{d_id}", True, 42, Xq, Hr, Rr, sk, ref_donors=don_k[ref_i]
    )
    print(f"  [fg_q] LODO donor_{d_id}: s1_fg={res['trig_s1_fg']}/sk={res['trig_s1_sk']}, q_fg={res['trig_q_fg']}/sk={res['trig_q_sk']}", flush=True)
    return res


def _cohort_fg_worker(task_name: str) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    out: list[dict] = []
    if task_name == "kang_null":
        X_k, _, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
        ctrl_k = np.where(obs_k["condition"].astype(str).values == "control")[0]
        for sd in range(5):
            rng = np.random.default_rng(7100 + sd)
            perm_c = rng.permutation(ctrl_k)
            ref_i, qi = perm_c[:3000], perm_c[3000:4000]
            gm = ref_gene_mask(X_k[ref_i], min_frac=0.01)
            Xr = slice_genes(X_k[ref_i], gm, to_dense_f64=True)
            Xq = slice_genes(X_k[qi], gm, to_dense_f64=True)
            Cr, Hr, Rr = build_reference_atlas(Xr, k_ref=10, seed=sd)
            sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
            out.append(_eval_fullgene_vs_sketch_case("Kang_PBMC", "Matched_Null", f"s{sd}_null", True, 7100 + sd * 10, Xq, Hr, Rr, sk))
    elif task_name == "zheng_null":
        Xz, _, _ = load_h5ad_filtered(DATA_RAW_DIR / "zheng_68k_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        for sd in range(5):
            rng = np.random.default_rng(7700 + sd)
            perm_z = rng.permutation(Xz.shape[0])
            ref_i, qi = perm_z[:3000], perm_z[3000:4500]
            gm = ref_gene_mask(Xz[ref_i], min_frac=0.01)
            Xr = slice_genes(Xz[ref_i], gm, to_dense_f64=True)
            Xq = slice_genes(Xz[qi], gm, to_dense_f64=True)
            Cr, Hr, Rr = build_reference_atlas(Xr, k_ref=10, seed=sd)
            sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
            out.append(_eval_fullgene_vs_sketch_case("Zheng_68k", "External_Null", f"s{sd}_null", True, 7700 + sd * 10, Xq, Hr, Rr, sk))
    elif task_name == "papalexi_ko":
        Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        tgt = obsp["gene_target"].astype(str).values
        p_nt = np.where(tgt == "NT")[0]
        p_ko = np.where(np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
        for sd in range(3):
            rng = np.random.default_rng(7500 + sd)
            perm_c = rng.permutation(p_nt)
            ref_i, pool_c = perm_c[:1200], perm_c[1200:]
            gm = ref_gene_mask(Xp[ref_i], min_frac=0.01)
            Xr = slice_genes(Xp[ref_i], gm, to_dense_f64=True)
            Cr, Hr, Rr = build_reference_atlas(Xr, k_ref=6, seed=sd)
            sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
            for prev in (0.20, 0.50):
                n_q = 1000
                n_p = int(round(n_q * prev))
                qi = np.concatenate([rng.choice(pool_c, n_q - n_p, replace=False), rng.choice(p_ko, n_p, replace=False)])
                Xq = slice_genes(Xp[qi], gm, to_dense_f64=True)
                out.append(_eval_fullgene_vs_sketch_case(
                    "Papalexi_ECCITE", "LowPrev_Power", f"s{sd}_prev{int(prev*100)}", False, 7600 + sd * 10 + int(prev * 100), Xq, Hr, Rr, sk
                ))
    print(f"  [fg_q] Finished {task_name} ({len(out)} cases)", flush=True)
    return out


def run_fullgene_q_vs_sigma1_audit(out_dir: Path) -> pd.DataFrame:
    """P0-4 audit: exact explicit full-gene R_b comparing Q and sigma_1 directly against compact-sketch versions."""
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    rows: list[dict] = []
    print("[audit_fg_q] Running exact full-gene explicit R_b audit (synthetic + Kang + Zheng + Papalexi)...", flush=True)

    # 1. Synthetic overlapping spectra (G=512, 5 seeds x {Null 0.0, Pert 0.55})
    H_ex, W_ex, _ = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=0.55)
    for seed in range(5):
        sim_ref = simulate_spectral_cohort(H_ex, W_ex, n_ref=400, n_q=250, l_true=0, noise_sigma=0.055, ar_phi=0.55, seed=1000 + seed)
        Y = sim_ref["Y"]
        C_y = fit_nnls_batch(Y, H_ex)
        R_y = Y - C_y @ H_ex
        sk = build_reference_sketch(Y, H_ex, C_ref=C_y, seed=seed)
        for amp, sc_n, is_n in [(0.0, "null_amp0", True), (0.55, "pert_amp0.55_15pct", False)]:
            q_seed = 2000 + seed * 600 + int(round(amp * 100)) * 30
            sim_q = simulate_spectral_cohort(
                H_ex, W_ex, n_ref=10, n_q=250, l_true=(0 if is_n else 1),
                amp=amp, frac_active=0.15, noise_sigma=0.055, ar_phi=0.55, seed=q_seed,
            )
            rows.append(_eval_fullgene_vs_sketch_case(
                "Synth_Spectra_G512", "Null" if is_n else "Weak_Pert", f"s{seed}_{sc_n}", is_n, q_seed, sim_q["X"], H_ex, R_y, sk
            ))
    print(f"  [fg_q] Finished synthetic G=512 (10 cases) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Run all 8 Kang LODO + 3 real cohort groups in parallel (single-threaded BLAS per worker)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futs_lodo = [pool.submit(_kang_lodo_fg_worker, d_idx) for d_idx in range(8)]
        futs_coh = [pool.submit(_cohort_fg_worker, tn) for tn in ("kang_null", "zheng_null", "papalexi_ko")]
        for f in futs_lodo:
            rows.append(f.result())
        for f in futs_coh:
            rows.extend(f.result())

    df_fg = pd.DataFrame(rows)
    df_fg.to_csv(res_path("fullgene_q_vs_sigma1_audit.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[audit_fg_q] Saved {len(df_fg)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    print(df_fg.groupby(["cohort", "category"])[["tau_s1_sk_over_fg", "trig_s1_fg", "trig_s1_sk", "s1_agree", "tau_q_sk_over_fg", "trig_q_fg", "trig_q_sk", "q_agree"]].mean().round(3))
    return df_fg


def run_blind_opa_and_resolved_spectra(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """100% blind measured-spectrum (OPA/SIMPLISMA-style) multi-start audit + resolved spectral profiles.

    Initializes Fixed-H MCR-ALS and CalGEP HALS strictly from the top-10 highest-residual measured
    query spectra x_i / ||x_i||_2 (zero oracle knowledge of W*), exposing rotational-ambiguity
    trapping in unregularized MCR-ALS and exporting representative resolved spectra for Fig. 1d.
    """
    t0 = time.perf_counter()
    opa_rows: list[dict] = []
    res_prof_rows: list[dict] = []
    print("[audit_blind_opa] Running blind measured-spectrum (OPA) multi-start audit (5 seeds x 10 starts)...", flush=True)

    for anchor_mode in ("exact_compact", "gaussian_tail"):
        H_b, Wt_b, grid_x = make_spectral_dictionary(g=512, anchor_mode=anchor_mode, overlap_level=0.55)
        for seed in range(5):
            sim = simulate_spectral_cohort(
                H_b, Wt_b, n_ref=400, n_q=300, l_true=1,
                amp=1.6, frac_active=0.50, coupled_precursor=True,
                noise_sigma=0.045, ar_phi=0.55, seed=6000 + seed * 19,
            )
            X, C_true, U_true, Wt = sim["X"], sim["C_q_true"], sim["U_true"], sim["W_true"]
            act = U_true[:, 0] > 0.0
            C0 = fit_nnls_batch(X, H_b)
            mu_zero = np.zeros(X.shape[1], dtype=np.float64)
            cn = max(float(np.linalg.norm(C_true[act])), 1e-12)
            res_norms = np.linalg.norm(X - C0 @ H_b, axis=1)
            top_rows = np.argsort(-res_norms)[:10]

            rep_w_mcr = None
            rep_w_b025 = None
            rep_w_b1 = None

            for rank_idx, row_i in enumerate(top_rows):
                w0 = np.maximum(X[row_i], 0.0).copy()
                w0 /= max(float(np.linalg.norm(w0)), 1e-12)
                u0 = np.maximum(X @ w0, 1e-6)[:, None]

                # (a) Fixed-H MCR-ALS (beta=0, 45 exact alternating NNLS iterations)
                H_mcr = w0[None, :].copy()
                for _it in range(45):
                    C_all = fit_nnls_batch(X, np.vstack([H_b, H_mcr]))
                    Cr_m, Cn_m = C_all[:, :3], C_all[:, 3:]
                    den = max(float(np.dot(Cn_m[:, 0], Cn_m[:, 0])), 1e-12)
                    H_mcr = np.maximum((Cn_m[:, 0] @ (X - Cr_m @ H_b)) / den, 0.0)[None, :]
                    nrm = float(np.linalg.norm(H_mcr[0]))
                    if nrm > 1e-12:
                        H_mcr[0] /= nrm
                        Cn_m[:, 0] *= nrm
                opa_rows.append({
                    "anchor_mode": anchor_mode,
                    "seed": seed,
                    "start_rank": int(rank_idx),
                    "solver": "Fixed_H_MCR_ALS",
                    "beta": 0.0,
                    "c_nrmse_act": float(np.linalg.norm(Cr_m[act] - C_true[act]) / cn),
                    "w_cosine": _matched_w_cosine(H_mcr, Wt),
                    "max_cos_hw": float(np.max(np.abs(H_b @ H_mcr.T))),
                })
                if anchor_mode == "exact_compact" and seed == 0 and rank_idx == 0:
                    rep_w_mcr = H_mcr[0].copy()

                # (b) CalGEP HALS across beta in {0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0}
                U_s = u0 / max(float(np.linalg.norm(u0)), 1e-12)
                S_s = np.array([float(np.linalg.norm(u0))], dtype=np.float64)
                for beta in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                    Cr_h, _, Hn_h, _, _ = _run_anchored_cone_hals(
                        X, H_b, C0, mu_zero, U_s, S_s, w0[None, :], 1, ortho_beta=beta, n_iter=60, tol=1e-6
                    )
                    opa_rows.append({
                        "anchor_mode": anchor_mode,
                        "seed": seed,
                        "start_rank": int(rank_idx),
                        "solver": "CalGEP_HALS",
                        "beta": float(beta),
                        "c_nrmse_act": float(np.linalg.norm(Cr_h[act] - C_true[act]) / cn),
                        "w_cosine": _matched_w_cosine(Hn_h, Wt),
                        "max_cos_hw": float(np.max(np.abs(H_b @ Hn_h.T))) if Hn_h.shape[0] > 0 else 0.0,
                    })
                    if anchor_mode == "exact_compact" and seed == 0 and rank_idx == 0:
                        if abs(beta - 0.25) < 1e-9:
                            rep_w_b025 = Hn_h[0].copy()
                        elif abs(beta - 1.0) < 1e-9:
                            rep_w_b1 = Hn_h[0].copy()

            if anchor_mode == "exact_compact" and seed == 0 and rep_w_mcr is not None:
                for ch_i, xv in enumerate(grid_x):
                    res_prof_rows.append({
                        "channel": ch_i,
                        "x_axis": float(xv),
                        "H1_ref": float(H_b[0, ch_i]),
                        "W1_true": float(Wt[0, ch_i]),
                        "W1_mcr_blind_opa": float(rep_w_mcr[ch_i]),
                        "W1_calgep_b025_opa": float(rep_w_b025[ch_i]),
                        "W1_calgep_b1_opa": float(rep_w_b1[ch_i]),
                    })

    df_opa = pd.DataFrame(opa_rows)
    df_res = pd.DataFrame(res_prof_rows)
    df_opa.to_csv(res_path("chemometrics_spectra_blind_opa.csv", base_dir=out_dir, mkdir=True), index=False)
    df_res.to_csv(res_path("chemometrics_spectra_resolved.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[audit_blind_opa] Saved blind_opa ({len(df_opa)}) & resolved ({len(df_res)}) in {time.perf_counter() - t0:.1f}s", flush=True)
    print(df_opa.groupby(["anchor_mode", "solver", "beta"])[["c_nrmse_act", "w_cosine", "max_cos_hw"]].agg(["min", "mean", "max"]).round(4))
    return df_opa, df_res


def _nb1000_papalexi_worker(sd: int) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt = obsp["gene_target"].astype(str).values
    p_nt = np.where(tgt == "NT")[0]
    p_ko = np.where(np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    rng = np.random.default_rng(7500 + sd)
    perm_c = rng.permutation(p_nt)
    ref_i, pool_c = perm_c[:1200], perm_c[1200:]
    gm = ref_gene_mask(Xp[ref_i], min_frac=0.01)
    Xr = slice_genes(Xp[ref_i], gm, to_dense_f64=True)
    Cr, Hr, Rr = build_reference_atlas(Xr, k_ref=6, seed=sd)
    sk = build_reference_sketch(Xr, Hr, C_ref=Cr, seed=sd)
    out = []
    for prev in (0.20, 0.50):
        n_q = 1000
        n_p = int(round(n_q * prev))
        qi = np.concatenate([rng.choice(pool_c, n_q - n_p, replace=False), rng.choice(p_ko, n_p, replace=False)])
        Xq = slice_genes(Xp[qi], gm, to_dense_f64=True)
        r_1k = _eval_fullgene_vs_sketch_case(
            "Papalexi_ECCITE", "LowPrev_Power", f"s{sd}_prev{int(prev*100)}", False,
            7600 + sd * 10 + int(prev * 100), Xq, Hr, Rr, sk, n_draws=1000,
        )
        r_1k["n_draws"] = 1000
        out.append(r_1k)
        print(f"  [nb1000] Papalexi s{sd}_prev{int(prev*100)}: fg={r_1k['trig_s1_fg']}, sk={r_1k['trig_s1_sk']}, ratio={r_1k['tau_s1_sk_over_fg']:.3f}", flush=True)
    return out


def run_fullgene_nb1000_boundary_audit(out_dir: Path) -> pd.DataFrame:
    """Verify whether boundary flips in Table S14C (Papalexi 20%/50% and Synth G=512 weak amp=0.55)
    persist at N_b = 1,000 draws, separating structural BBP-sketch margin from Monte Carlo quantile variance.
    """
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    rows: list[dict] = []
    print("[audit_fg_nb1000] Running parallel N_b=1,000 check on Table S14C boundary cases (Synth weak + Papalexi 20%/50%)...", flush=True)

    # 1. Synthetic G=512 weak amp=0.55 (5 seeds)
    H_ex, W_ex, _ = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=0.55)
    for seed in range(5):
        sim_ref = simulate_spectral_cohort(H_ex, W_ex, n_ref=400, n_q=250, l_true=0, noise_sigma=0.055, ar_phi=0.55, seed=1000 + seed)
        Y = sim_ref["Y"]
        C_y = fit_nnls_batch(Y, H_ex)
        R_y = Y - C_y @ H_ex
        sk = build_reference_sketch(Y, H_ex, C_ref=C_y, seed=seed)
        q_seed = 2000 + seed * 600 + 55 * 30
        sim_q = simulate_spectral_cohort(
            H_ex, W_ex, n_ref=10, n_q=250, l_true=1,
            amp=0.55, frac_active=0.15, noise_sigma=0.055, ar_phi=0.55, seed=q_seed,
        )
        r_1k = _eval_fullgene_vs_sketch_case(
            "Synth_Spectra_G512", "Weak_Pert", f"s{seed}_pert_amp0.55_15pct", False, q_seed,
            sim_q["X"], H_ex, R_y, sk, n_draws=1000,
        )
        r_1k["n_draws"] = 1000
        rows.append(r_1k)
    print(f"  [nb1000] Finished 5 synth weak cases in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Papalexi ECCITE-seq 20% and 50% (3 seeds in parallel)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for res_list in pool.map(_nb1000_papalexi_worker, range(3)):
            rows.extend(res_list)

    df_1k = pd.DataFrame(rows)
    df_1k.to_csv(res_path("fullgene_q_vs_sigma1_nb1000.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[audit_fg_nb1000] Saved {len(df_1k)} rows in {time.perf_counter() - t0:.1f}s", flush=True)
    print(df_1k[["cohort", "scenario", "s1_obs_fg", "tau_s1_fg", "tau_s1_sk", "tau_s1_sk_over_fg", "trig_s1_fg", "trig_s1_sk", "trig_q_fg", "trig_q_sk"]].to_string(index=False))
    return df_1k


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic non-negative overlapping spectra benchmark & v1.1.1 audits.")
    parser.add_argument(
        "--suite",
        choices=["all", "spectra", "audit_v111", "init_audit", "val_null", "fg_q_audit", "fg_nb1000", "blind_opa"],
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite in ("all", "spectra"):
        run_chemometrics_spectra_benchmark(args.out_dir)
    if args.suite in ("all", "audit_v111", "init_audit"):
        if args.suite != "all":
            run_init_sensitivity_audit(args.out_dir)
    if args.suite in ("all", "audit_v111", "val_null"):
        run_val_null_gate_audit(args.out_dir)
    if args.suite in ("all", "audit_v111", "fg_q_audit"):
        run_fullgene_q_vs_sigma1_audit(args.out_dir)
    if args.suite in ("all", "fg_nb1000"):
        run_fullgene_nb1000_boundary_audit(args.out_dir)
    if args.suite in ("all", "blind_opa"):
        run_blind_opa_and_resolved_spectra(args.out_dir)


if __name__ == "__main__":
    main()
