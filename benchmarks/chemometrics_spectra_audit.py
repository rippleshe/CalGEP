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
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch, spectral_novelty_gate
from calgep.core import _compute_usage_match_weights, sketch_mean_vector
from benchmarks.lib import (
    RESULTS_DIR,
    exact_singular_values_fast,
    fit_fixed_h_mcr_als,
    fit_joint_mu_nmf,
    reference_q_residual_gate,
    res_path,
    screenot_k,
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
    # 4. MCR-BANDS-Style Feasible Rotational Ambiguity Band Sweep (P0-1/P0-2/P0-4)
    #    Probes feasible starts W^(0) ~ W* + a * H_1 (a in [0, 0.8]) across
    #    Fixed-H MCR-ALS (beta=0) vs CalGEP HALS (beta in [0, 4]) on 5 seeds
    # -------------------------------------------------------------------------
    from calgep.solver import _run_anchored_cone_hals

    band_rows: list[dict] = []
    print("[spectra] Running MCR feasible rotational-ambiguity band sweep (5 seeds)...", flush=True)
    for anchor_mode in ("exact_compact", "gaussian_tail"):
        H_b, Wt_b, _ = make_spectral_dictionary(g=512, anchor_mode=anchor_mode, overlap_level=0.55)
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

            for a_init in (0.0, 0.2, 0.4, 0.6, 0.8):
                w0 = Wt[0] + a_init * H_b[0]
                w0 /= float(np.linalg.norm(w0))
                u0 = U_true.copy()
                # (a) Fixed-H MCR-ALS (exact alternating NNLS, beta=0)
                H_mcr = w0[None, :].copy()
                for _ in range(45):
                    C_all = fit_nnls_batch(X, np.vstack([H_b, H_mcr]))
                    Cr_m, Cn_m = C_all[:, :3], C_all[:, 3:]
                    R_rem = X - Cr_m @ H_b
                    den = max(float(np.dot(Cn_m[:, 0], Cn_m[:, 0])), 1e-12)
                    H_mcr = np.maximum((Cn_m[:, 0] @ R_rem) / den, 0.0)[None, :]
                    nrm = float(np.linalg.norm(H_mcr[0]))
                    if nrm > 1e-12:
                        H_mcr[0] /= nrm
                        Cn_m[:, 0] *= nrm
                diff_m = Cr_m[act] - C_true[act]
                band_rows.append({
                    "anchor_mode": anchor_mode, "seed": seed, "solver": "Fixed_H_MCR_ALS",
                    "beta": 0.0, "a_init": float(a_init), "closed_nnls_nrmse": c0_nrmse,
                    "c_nrmse_act": float(np.linalg.norm(diff_m) / cn),
                    "c_signed_bias": float(np.mean(diff_m.sum(axis=1))),
                    "w_cosine": _matched_w_cosine(H_mcr, Wt),
                    "max_cos_hw": float(np.max(np.abs(H_b @ H_mcr.T))),
                })

                # (b) CalGEP HALS across beta in [0, 4]
                U_s = u0 / max(float(np.linalg.norm(u0)), 1e-12)
                S_s = np.array([float(np.linalg.norm(u0))], dtype=np.float64)
                Vt_s = w0[None, :]
                for beta in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
                    Cr_h, Cn_h, Hn_h, _, _ = _run_anchored_cone_hals(
                        X, H_b, C0, mu_zero, U_s, S_s, Vt_s, 1, ortho_beta=beta, n_iter=60, tol=1e-6
                    )
                    diff_h = Cr_h[act] - C_true[act]
                    band_rows.append({
                        "anchor_mode": anchor_mode, "seed": seed, "solver": "CalGEP_HALS",
                        "beta": float(beta), "a_init": float(a_init), "closed_nnls_nrmse": c0_nrmse,
                        "c_nrmse_act": float(np.linalg.norm(diff_h) / cn),
                        "c_signed_bias": float(np.mean(diff_h.sum(axis=1))),
                        "w_cosine": _matched_w_cosine(Hn_h, Wt),
                        "max_cos_hw": float(np.max(np.abs(H_b @ Hn_h.T))) if Hn_h.shape[0] > 0 else 0.0,
                    })

    df_band = pd.DataFrame(band_rows)
    df_band.to_csv(res_path("chemometrics_spectra_band.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[spectra] Completed synthetic spectra benchmark in {time.perf_counter() - t0:.1f}s", flush=True)

    print("\n--- Feasible Band Width Summary (min..max across a_init in [0, 0.8]) ---")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic non-negative overlapping spectra benchmark.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_chemometrics_spectra_benchmark(args.out_dir)


if __name__ == "__main__":
    main()
