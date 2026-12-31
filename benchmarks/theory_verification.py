"""Targeted numerical verification of Theorems 1, 2A, 2B, and 3 for CalGEP.

Four concise suites directly validating each mathematical proposition:
1. prop1:      Closed-set KKT leakage inequality, exact energy conservation, and the
               reconstruction-vs-interpretation paradox (rho vs sqrt(1 - rho^2)).
2. prop2a:     Known rank-1 (K_true = 1) prevalence scaling under reference-mean
               (sqrt(p)) vs query-mean (sqrt(p(1-p))) centering.
3. prop2b_3:   2D Anchor-Energy x Overlap phase diagram (exact noiseless check +
               5-seed real Kang PBMC cells) verifying delta*(beta)/delta_NNLS =
               beta*s / ((1 - s) + beta*s), shared-gene recovery vs anchor-marker
               theft, and Oracle Anchor upper bound.
4. real_anchor: Empirical unperturbed anchor energy (1 - s) and overlap (rho) of four
               real biological perturbations against their healthy dictionaries.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    res_path,
    build_reference_atlas,
    load_h5ad_filtered,
    load_lee2020_with_donors,
    ref_gene_mask,
    slice_genes,
)
from calgep.core import _run_anchored_cone_hals

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# Suite 1: Theorem 1 — KKT Leakage, Energy Conservation & Paradox
# =============================================================================

def _prop1_seed_worker(seed: int) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "2"
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ctrl_idx = np.where(obs_k["condition"].astype(str).values == "control")[0]

    rng = np.random.default_rng(3100 + seed)
    perm = rng.permutation(ctrl_idx)
    ref_idx, base_idx = perm[:3000], perm[3000:4000]
    g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_k[ref_idx], g_mask, to_dense_f64=True)
    X_clean = slice_genes(X_k[base_idx], g_mask, to_dense_f64=True)

    _, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed)
    C_true = fit_nnls_batch(X_clean, H_ref)
    X_noiseless_base = C_true @ H_ref

    G_r = H_ref @ H_ref.T
    G_r_inv = np.linalg.inv(G_r)
    h_spec_sq = float(np.linalg.eigvalsh(G_r)[-1])

    # Dominant reference program k*
    k_star = int(np.argmax(C_true.mean(axis=0)))
    h_star = H_ref[k_star] / max(float(np.linalg.norm(H_ref[k_star])), 1e-12)

    # Strictly reference-orthogonal unit vector v_perp (using lowest-load genes & exact projection for noiseless test)
    gene_load = np.linalg.norm(H_ref, axis=0)
    orth_genes = np.argsort(gene_load)[:150]
    v_perp = np.zeros(H_ref.shape[1], dtype=np.float64)
    v_perp[orth_genes] = rng.uniform(0.5, 1.5, size=len(orth_genes))
    v_perp /= float(np.linalg.norm(v_perp))
    # Compute exact subspace projection of v_perp onto row(H_ref)
    c0_sub = float(np.dot(v_perp, h_star))

    c_new_true = rng.uniform(4.0, 8.0, size=X_clean.shape[0])

    rows: list[dict] = []
    for rho_target in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
        if rho_target <= c0_sub + 1e-6:
            h_true = v_perp.copy()
        else:
            a = -c0_sub + rho_target * np.sqrt(max(1.0 - c0_sub * c0_sub, 1e-12)) / np.sqrt(max(1.0 - rho_target * rho_target, 1e-12))
            h_true = v_perp + a * h_star
            h_true /= float(np.linalg.norm(h_true))

        # Exact subspace overlap cosine rho_sub = ||P_r h_true||_2 / ||h_true||_2
        proj_coef = G_r_inv @ (H_ref @ h_true)
        proj_vec = proj_coef @ H_ref
        rho_sub = float(np.linalg.norm(proj_vec))
        perp_norm_ana = float(np.sqrt(max(1.0 - rho_sub * rho_sub, 0.0)))

        # Noiseless exact closed-set NNLS verification of Theorem 1
        V_sig = c_new_true[:, None] * h_true[None, :]
        X_nl = X_noiseless_base + V_sig
        C0_nl = fit_nnls_batch(X_nl, H_ref)
        Delta = C0_nl - C_true
        R0_nl = X_nl - C0_nl @ H_ref

        # 1. Universal KKT inequality: G_r delta_i >= M_rn c_{n,i}^*
        M_rn = H_ref @ h_true  # (K_r,)
        lhs_kkt = Delta @ G_r.T  # (N, K_r)
        rhs_kkt = c_new_true[:, None] * M_rn[None, :]
        kkt_min_slack = float(np.min(lhs_kkt - rhs_kkt))
        kkt_sat_frac = float(np.mean(np.all(lhs_kkt >= rhs_kkt - 1e-8, axis=1)))

        # 2. Non-vacuous lower bound: ||delta_i||_2 >= ||M_rn c_{n,i}^*||_2 / ||H_r||_2^2
        delta_norms = np.linalg.norm(Delta, axis=1)
        lb_norms = (c_new_true * float(np.linalg.norm(M_rn))) / max(h_spec_sq, 1e-12)
        lb_sat_frac = float(np.mean(delta_norms >= lb_norms - 1e-8))

        # 3. Exact energy conservation: ||H_r^T delta_i||^2 + ||r_{0,i}||^2 + 2(-c_i^{*T} H_r r_{0,i}) = ||v_i||^2
        leak_vec = Delta @ H_ref
        leak_sq = np.sum(leak_vec * leak_vec, axis=1)
        res_sq = np.sum(R0_nl * R0_nl, axis=1)
        v_sq = np.sum(V_sig * V_sig, axis=1)
        cross_term = -np.sum((C_true @ H_ref) * R0_nl, axis=1)
        cons_rel_err = np.abs(leak_sq + res_sq + 2.0 * cross_term - v_sq) / np.maximum(v_sq, 1e-12)

        rel_leak = float(np.mean(np.sqrt(leak_sq / np.maximum(v_sq, 1e-12))))
        rel_res = float(np.mean(np.sqrt(res_sq / np.maximum(v_sq, 1e-12))))
        cos_res_true = float(np.mean((R0_nl @ h_true) / np.maximum(np.sqrt(res_sq), 1e-12)))

        # 4. Real noisy Kang cells check (noise stability & paradox on real data)
        X_noisy = X_clean + V_sig
        C0_noisy = fit_nnls_batch(X_noisy, H_ref)
        Delta_noisy = C0_noisy - C_true
        rel_leak_noisy = float(np.mean(np.linalg.norm(Delta_noisy @ H_ref, axis=1) / np.sqrt(np.maximum(v_sq, 1e-12))))
        R0_clean = X_clean - C_true @ H_ref
        R0_noisy = X_noisy - C0_noisy @ H_ref
        # Excess residual over clean baseline residual
        rel_res_noisy = float(np.mean(np.linalg.norm(R0_noisy - R0_clean, axis=1) / np.sqrt(np.maximum(v_sq, 1e-12))))

        rows.append({
            "regime": "Kang_RealAtlas",
            "seed": seed,
            "rho_target": rho_target,
            "rho_subspace": rho_sub,
            "ana_sqrt_1_minus_rho2": perp_norm_ana,
            "kkt_satisfied_frac": kkt_sat_frac,
            "kkt_min_slack": kkt_min_slack,
            "lb_satisfied_frac": lb_sat_frac,
            "energy_cons_max_rel_err": float(np.max(cons_rel_err)),
            "cross_term_min": float(np.min(cross_term)),
            "rel_leakage_noiseless": rel_leak,
            "rel_residual_noiseless": rel_res,
            "cos_residual_true_noiseless": cos_res_true,
            "rel_leakage_real_noisy": rel_leak_noisy,
            "rel_excess_residual_real_noisy": rel_res_noisy,
        })
    return rows


def run_prop1_suite(out_dir: Path) -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []

    # Exact canonical 2-gene & 3-gene toy cases
    # 2-gene: h_r = (1, 0), h_n = (0.6, 0.8), x = 2 h_r + h_n = (2.6, 0.8)
    H2 = np.array([[1.0, 0.0]])
    hn2 = np.array([0.6, 0.8])
    x2 = np.array([[2.6, 0.8]])
    c2 = fit_nnls_batch(x2, H2)
    r2 = x2 - c2 @ H2
    rows.append({
        "regime": "Toy_2Gene_Unidentifiable",
        "seed": 0,
        "rho_target": 0.6,
        "rho_subspace": 0.6,
        "ana_sqrt_1_minus_rho2": 0.8,
        "kkt_satisfied_frac": 1.0,
        "kkt_min_slack": float((c2[0, 0] - 2.0) - 0.6),
        "lb_satisfied_frac": 1.0,
        "energy_cons_max_rel_err": float(abs((c2[0, 0] - 2.0) ** 2 + np.sum(r2 ** 2) - 1.0)),
        "cross_term_min": 0.0,
        "rel_leakage_noiseless": float(abs(c2[0, 0] - 2.0)),
        "rel_residual_noiseless": float(np.linalg.norm(r2)),
        "cos_residual_true_noiseless": float((r2[0] @ hn2) / np.linalg.norm(r2[0])),
        "rel_leakage_real_noisy": float("nan"),
        "rel_excess_residual_real_noisy": float("nan"),
    })

    # 3-gene anchor case: h_r = (0.5, sqrt(3)/2, 0), h_n = (0.6, 0, 0.8), s=0.25, rho=0.30
    H3 = np.array([[0.5, np.sqrt(0.75), 0.0]])
    hn3 = np.array([0.6, 0.0, 0.8])
    x3 = 2.0 * H3 + hn3[None, :]
    c3 = fit_nnls_batch(x3, H3)
    r3 = x3 - c3 @ H3
    rows.append({
        "regime": "Toy_3Gene_Anchor",
        "seed": 0,
        "rho_target": 0.3,
        "rho_subspace": 0.3,
        "ana_sqrt_1_minus_rho2": float(np.sqrt(1.0 - 0.09)),
        "kkt_satisfied_frac": 1.0,
        "kkt_min_slack": float((c3[0, 0] - 2.0) - 0.3),
        "lb_satisfied_frac": 1.0,
        "energy_cons_max_rel_err": float(abs((c3[0, 0] - 2.0) ** 2 + np.sum(r3 ** 2) - 1.0)),
        "cross_term_min": 0.0,
        "rel_leakage_noiseless": float(abs(c3[0, 0] - 2.0)),
        "rel_residual_noiseless": float(np.linalg.norm(r3)),
        "cos_residual_true_noiseless": float((r3[0] @ hn3) / np.linalg.norm(r3[0])),
        "rel_leakage_real_noisy": float("nan"),
        "rel_excess_residual_real_noisy": float("nan"),
    })

    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as pool:
        for seed_rows in pool.map(_prop1_seed_worker, range(5)):
            rows.extend(seed_rows)

    df = pd.DataFrame(rows)
    df.to_csv(res_path("theory_prop1_leakage_paradox.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[prop1] Saved {len(df)} rows to {out_dir / 'theory_prop1_leakage_paradox.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Suite 2: Theorem 2A — Known K_true=1 Prevalence Law (sqrt(p) vs sqrt(p(1-p)))
# =============================================================================

def _prop2a_seed_worker(seed: int) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "2"
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ctrl_idx = np.where(obs_k["condition"].astype(str).values == "control")[0]

    rng = np.random.default_rng(3200 + seed)
    perm = rng.permutation(ctrl_idx)
    ref_idx, held_idx = perm[:3000], perm[3000:]
    g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_k[ref_idx], g_mask, to_dense_f64=True)
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed)
    sk = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, seed=seed)

    # Known rank-1 uniform novel shift (K_true = 1) supported on 100 low-reference-load genes
    gene_load = np.linalg.norm(H_ref, axis=0)
    orth_genes = np.argsort(gene_load)[:100]
    h_rank1 = np.zeros(H_ref.shape[1], dtype=np.float64)
    h_rank1[orth_genes] = 1.0 / np.sqrt(len(orth_genes))
    gamma = 4.0  # uniform activation amplitude across perturbed cells

    n_q = 1200
    rows: list[dict] = []
    for p in (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00):
        q_idx = rng.choice(held_idx, size=n_q, replace=False)
        Xq = slice_genes(X_k[q_idx], g_mask, to_dense_f64=True)
        n_pos = int(round(n_q * p))
        if n_pos > 0:
            Xq[:n_pos] += gamma * h_rank1[None, :]
        y_q = np.zeros(n_q, dtype=int)
        y_q[:n_pos] = 1

        res_ref = fit_calgep(Xq, H_ref, ref_sketch=sk, seed=seed)
        C0 = fit_nnls_batch(Xq, H_ref)
        mu_q = Xq.mean(axis=0) - C0.mean(axis=0) @ H_ref
        res_qm = fit_calgep(Xq, H_ref, ref_sketch=sk, ref_mean=mu_q, seed=seed)

        ap_ref = float(average_precision_score(y_q, res_ref["C_new"].sum(axis=1))) if (0 < n_pos < n_q and res_ref["k_new"] > 0) else float("nan")
        ap_qm = float(average_precision_score(y_q, res_qm["C_new"].sum(axis=1))) if (0 < n_pos < n_q and res_qm["k_new"] > 0) else float("nan")

        rows.append({
            "seed": seed,
            "prevalence": p,
            "k_true": int(p > 0.0),
            "ana_sqrt_p": float(np.sqrt(p)),
            "ana_sqrt_p1mp": float(np.sqrt(p * (1.0 - p))),
            "s1_refcenter": float(res_ref["singular_values"][0]),
            "tau_refcenter": float(res_ref["null_threshold"]),
            "s1_over_tau_refcenter": float(res_ref["singular_values"][0] / max(res_ref["null_threshold"], 1e-12)),
            "k_pred_refcenter": int(res_ref["k_new"]),
            "prauc_refcenter": ap_ref,
            "s1_querycenter": float(res_qm["singular_values"][0]),
            "tau_querycenter": float(res_qm["null_threshold"]),
            "s1_over_tau_querycenter": float(res_qm["singular_values"][0] / max(res_qm["null_threshold"], 1e-12)),
            "k_pred_querycenter": int(res_qm["k_new"]),
            "prauc_querycenter": ap_qm,
        })
    return rows


def run_prop2a_suite(out_dir: Path) -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 3)) as pool:
        for seed_rows in pool.map(_prop2a_seed_worker, (0, 1, 2)):
            rows.extend(seed_rows)
    df = pd.DataFrame(rows)
    df.to_csv(res_path("theory_prop2a_centering_rank1.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[prop2a] Saved {len(df)} rows to {out_dir / 'theory_prop2a_centering_rank1.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Suite 3: Theorems 2B & 3 — 2D Anchor-Energy x Overlap Phase Diagram
# =============================================================================

def _construct_anchored_novel_program(
    h_star: np.ndarray,
    H_ref: np.ndarray,
    s_target: float,
    rho_target: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Construct exact unit-norm h_true >= 0 with shared energy s_act ~ s_target,
    anchor mask A (h_true[A] == 0), and cos(h_true, h_star) = rho_target."""
    g = h_star.shape[0]
    nz = np.where(h_star > 1e-8)[0]
    if s_target >= 0.999:
        shared_idx = nz
        anchor_idx = np.array([], dtype=int)
    else:
        perm_nz = rng.permutation(nz)
        cum_sq = np.cumsum(h_star[perm_nz] ** 2)
        cut = int(np.searchsorted(cum_sq, s_target)) + 1
        cut = min(max(cut, 1), len(perm_nz) - 1)
        shared_idx = perm_nz[:cut]
        anchor_idx = perm_nz[cut:]

    u_s = np.zeros(g, dtype=np.float64)
    u_s[shared_idx] = h_star[shared_idx]
    s_act = float(np.dot(u_s, u_s))
    u_s /= np.sqrt(max(s_act, 1e-12))

    # Build novel-specific orthogonal support disjoint from both shared_idx and anchor_idx
    avail = np.setdiff1d(np.arange(g), nz)
    if len(avail) >= 60:
        # Pick lowest total H_ref load among genes outside supp(h_star)
        avail_load = np.linalg.norm(H_ref[:, avail], axis=0)
        orth_idx = avail[np.argsort(avail_load)[: min(100, len(avail))]]
    else:
        # Fallback for dense synthetic H_ref: pick lowest load outside shared_idx
        rem = np.setdiff1d(np.arange(g), shared_idx)
        rem_load = np.linalg.norm(H_ref[:, rem], axis=0)
        orth_idx = rem[np.argsort(rem_load)[: min(80, len(rem))]]
        anchor_idx = np.setdiff1d(anchor_idx, orth_idx)

    v_perp = np.zeros(g, dtype=np.float64)
    v_perp[orth_idx] = rng.uniform(0.6, 1.4, size=len(orth_idx))
    v_perp /= float(np.linalg.norm(v_perp))

    alpha = min(rho_target / np.sqrt(max(s_act, 1e-12)), 0.98)
    h_true = alpha * u_s + np.sqrt(max(1.0 - alpha * alpha, 0.0)) * v_perp
    h_true /= float(np.linalg.norm(h_true))
    rho_act = float(np.dot(h_true, h_star))
    s_final = float(np.sum(h_star[shared_idx] ** 2))
    return h_true, shared_idx, anchor_idx, s_final, rho_act


def _run_noiseless_exact_anchor_check() -> list[dict]:
    """Exact noiseless single-reference verification of Theorem 3:
    delta*(beta) / delta_NNLS == beta * s / ((1 - s) + beta * s)."""
    rng = np.random.default_rng(2027)
    g = 240
    n_cells = 120
    # Construct unit-norm h_r supported on first 120 genes (uniform weights for exact s control)
    h_r = np.zeros(g, dtype=np.float64)
    h_r[:120] = 1.0 / np.sqrt(120.0)
    H_ref = h_r[None, :]
    c_r_true = rng.uniform(2.5, 4.5, size=(n_cells, 1))
    c_n_true = np.zeros((n_cells, 1), dtype=np.float64)
    c_n_true[: n_cells // 2, 0] = rng.uniform(0.8, 1.6, size=n_cells // 2)
    act = c_n_true[:, 0] > 0

    rows: list[dict] = []
    rho_target = 0.35
    for s_target in (0.15, 0.30, 0.50, 0.75, 1.00):
        n_shared = int(round(120 * s_target))
        shared_idx = np.arange(n_shared)
        anchor_idx = np.arange(n_shared, 120)
        s_act = float(n_shared / 120.0)

        u_s = np.zeros(g, dtype=np.float64)
        u_s[shared_idx] = h_r[shared_idx] / np.sqrt(s_act)
        v_perp = np.zeros(g, dtype=np.float64)
        v_perp[120:] = 1.0 / np.sqrt(120.0)

        alpha = rho_target / np.sqrt(s_act)
        h_true = alpha * u_s + np.sqrt(1.0 - alpha * alpha) * v_perp

        X = c_r_true @ H_ref + c_n_true @ h_true[None, :]
        C0 = fit_nnls_batch(X, H_ref)
        delta_nnls = float(np.mean((C0[act, 0] - c_r_true[act, 0]) / c_n_true[act, 0]))
        err_nnls = float(np.mean(np.abs(C0[act, 0] - c_r_true[act, 0])))

        # Oracle Anchor Projection using known A
        if len(anchor_idx) > 0:
            H_anc = H_ref[:, anchor_idx]
            C_ora = X[:, anchor_idx] @ np.linalg.pinv(H_anc)
            err_ora = float(np.mean(np.abs(C_ora[act, 0] - c_r_true[act, 0])))
            ora_red = 100.0 * (err_nnls - err_ora) / max(err_nnls, 1e-12)
        else:
            err_ora, ora_red = float("nan"), float("nan")

        R0 = X - C0 @ H_ref
        U, S, Vt = np.linalg.svd(R0, full_matrices=False)
        mu0 = np.zeros(g, dtype=np.float64)

        for beta in (0.0, 0.05, 0.25, 0.50, 1.00, 2.00, 4.00):
            # Run converged HALS directly to exact stationary point
            Cr, Cn, Hn, _, iters = _run_anchored_cone_hals(
                X, H_ref, C0, mu0, U[:, :1], S[:1], Vt[:1, :], k_new=1, ortho_beta=beta, n_iter=600, tol=1e-11
            )
            delta_hat = float(np.mean((Cr[act, 0] - c_r_true[act, 0]) / c_n_true[act, 0]))
            err_hat = float(np.mean(np.abs(Cr[act, 0] - c_r_true[act, 0])))
            l2_red = 100.0 * (err_nnls - err_hat) / max(err_nnls, 1e-12)
            leak_ratio = delta_hat / max(delta_nnls, 1e-12)
            theory_ratio = (beta * s_act) / ((1.0 - s_act) + beta * s_act) if beta > 0.0 else 0.0

            hn_u = Hn[0] / max(float(np.linalg.norm(Hn[0])), 1e-12)
            cos_all = float(np.dot(hn_u, h_true))
            sh_norm = float(np.linalg.norm(hn_u[shared_idx]))
            cos_sh = float(np.dot(hn_u[shared_idx], h_true[shared_idx]) / max(sh_norm * float(np.linalg.norm(h_true[shared_idx])), 1e-12))
            anc_theft = float(np.linalg.norm(hn_u[anchor_idx])) if len(anchor_idx) > 0 else 0.0

            rows.append({
                "regime": "Noiseless_Exact",
                "seed": 0,
                "s_target": s_target,
                "s_actual": s_act,
                "anchor_energy": 1.0 - s_act,
                "rho_target": rho_target,
                "rho_actual": rho_target,
                "ortho_beta": beta,
                "beta_eff": beta,
                "delta_nnls": delta_nnls,
                "delta_hat": delta_hat,
                "leakage_ratio": leak_ratio,
                "theory_leakage_ratio": theory_ratio,
                "theory_abs_err": abs(leak_ratio - theory_ratio),
                "nnls_l2_err": err_nnls,
                "calgep_l2_err": err_hat,
                "l2_reduction_pct": l2_red,
                "oracle_anchor_l2_err": err_ora,
                "oracle_anchor_red_pct": ora_red,
                "h_new_cos_true": cos_all,
                "sqrt_1_minus_rho2": float(np.sqrt(1.0 - rho_target ** 2)),
                "h_new_shared_cos": cos_sh,
                "anchor_theft_norm": anc_theft,
                "h_new_max_cos_ref": float(np.dot(hn_u, h_r)),
                "iters": iters,
            })
    return rows


def _prop2b_3_real_seed_worker(seed: int) -> list[dict]:
    """5-seed real Kang PBMC 2D Anchor-Energy x Overlap phase diagram."""
    os.environ["OMP_NUM_THREADS"] = "2"
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ctrl_idx = np.where(obs_k["condition"].astype(str).values == "control")[0]

    rng = np.random.default_rng(3300 + seed)
    perm = rng.permutation(ctrl_idx)
    ref_idx, base_idx = perm[:3000], perm[3000:4500]
    g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_k[ref_idx], g_mask, to_dense_f64=True)
    X_clean = slice_genes(X_k[base_idx], g_mask, to_dense_f64=True)

    C_rr, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed)
    sketch = build_reference_sketch(X_ref, H_ref, C_ref=C_rr, seed=seed)
    C_true = fit_nnls_batch(X_clean, H_ref)

    # Dominant reference program k*
    k_star = int(np.argmax(C_true.mean(axis=0)))
    h_star = H_ref[k_star] / max(float(np.linalg.norm(H_ref[k_star])), 1e-12)
    # Effective operator scaling of program k* under H_bar = H_ref_unit / ||H_ref_unit||_2
    H_u = H_ref / np.maximum(np.linalg.norm(H_ref, axis=1, keepdims=True), 1e-12)
    s_top = float(np.sqrt(max(float(np.linalg.eigvalsh(H_u @ H_u.T)[-1]), 1e-12)))
    H_bar = H_u / s_top
    op_scale_kstar = float(np.dot(H_bar @ h_star, H_bar @ h_star))

    n_clean = X_clean.shape[0]
    n_sp = n_clean // 2
    act = np.zeros(n_clean, dtype=bool)
    act[:n_sp] = True
    amp_vec = rng.uniform(5.0, 8.0, size=n_sp)

    rows: list[dict] = []
    rho_target = 0.35
    for s_target in (0.15, 0.30, 0.50, 0.75, 1.00):
        h_true, shared_idx, anchor_idx, s_act, rho_act = _construct_anchored_novel_program(
            h_star, H_ref, s_target, rho_target, rng
        )
        X_sp = X_clean.copy()
        X_sp[act] = X_sp[act] + amp_vec[:, None] * h_true[None, :]
        C0 = fit_nnls_batch(X_sp, H_ref)
        err_nnls = float(np.mean(np.linalg.norm(C0[act] - C_true[act], axis=1)))
        delta_k_nnls = float(np.mean((C0[act, k_star] - C_true[act, k_star]) / amp_vec))

        # Oracle Anchor Projection using all unperturbed genes {g : h_true[g] == 0}
        anc_all = np.where(h_true <= 1e-12)[0]
        if len(anc_all) >= H_ref.shape[0] and np.linalg.matrix_rank(H_ref[:, anc_all]) == H_ref.shape[0]:
            C_ora = fit_nnls_batch(X_sp[:, anc_all], H_ref[:, anc_all])
            err_ora = float(np.mean(np.linalg.norm(C_ora[act] - C_true[act], axis=1)))
            ora_red = 100.0 * (err_nnls - err_ora) / max(err_nnls, 1e-12)
        else:
            err_ora, ora_red = float("nan"), float("nan")

        for beta in (0.0, 0.25, 0.50, 1.00, 2.00, 4.00):
            res = fit_calgep(X_sp, H_ref, ref_sketch=sketch, ortho_beta=beta, n_iter=60, tol=1e-5, seed=seed)
            Cr = res["C_ref"]
            err_hat = float(np.mean(np.linalg.norm(Cr[act] - C_true[act], axis=1)))
            l2_red = 100.0 * (err_nnls - err_hat) / max(err_nnls, 1e-12)
            delta_k_hat = float(np.mean((Cr[act, k_star] - C_true[act, k_star]) / amp_vec))
            leak_ratio = delta_k_hat / max(delta_k_nnls, 1e-12)
            b_eff = beta * op_scale_kstar
            theory_ratio = (b_eff * s_act) / ((1.0 - s_act) + b_eff * s_act) if beta > 0.0 else 0.0

            if res["k_new"] > 0:
                hn_u = res["H_new"] / np.maximum(np.linalg.norm(res["H_new"], axis=1, keepdims=True), 1e-12)
                best_m = int(np.argmax(hn_u @ h_true))
                hm = hn_u[best_m]
                cos_all = float(np.dot(hm, h_true))
                sh_n = float(np.linalg.norm(hm[shared_idx]))
                cos_sh = float(np.dot(hm[shared_idx], h_true[shared_idx]) / max(sh_n * float(np.linalg.norm(h_true[shared_idx])), 1e-12)) if sh_n > 1e-12 else 0.0
                anc_theft = float(np.linalg.norm(hm[anchor_idx])) if len(anchor_idx) > 0 else 0.0
                max_cos_r = float(np.max(hm @ H_ref.T))
            else:
                cos_all = cos_sh = anc_theft = max_cos_r = 0.0

            rows.append({
                "regime": "Kang_RealNoisy",
                "seed": seed,
                "s_target": s_target,
                "s_actual": s_act,
                "anchor_energy": 1.0 - s_act,
                "rho_target": rho_target,
                "rho_actual": rho_act,
                "ortho_beta": beta,
                "beta_eff": b_eff,
                "delta_nnls": delta_k_nnls,
                "delta_hat": delta_k_hat,
                "leakage_ratio": leak_ratio,
                "theory_leakage_ratio": theory_ratio,
                "theory_abs_err": abs(leak_ratio - theory_ratio),
                "nnls_l2_err": err_nnls,
                "calgep_l2_err": err_hat,
                "l2_reduction_pct": l2_red,
                "oracle_anchor_l2_err": err_ora,
                "oracle_anchor_red_pct": ora_red,
                "h_new_cos_true": cos_all,
                "sqrt_1_minus_rho2": float(np.sqrt(max(1.0 - rho_act ** 2, 0.0))),
                "h_new_shared_cos": cos_sh,
                "anchor_theft_norm": anc_theft,
                "h_new_max_cos_ref": max_cos_r,
                "iters": int(res["n_iter_used"]),
            })
    return rows


def run_prop2b_3_suite(out_dir: Path) -> None:
    t0 = time.perf_counter()
    rows = _run_noiseless_exact_anchor_check()
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as pool:
        for seed_rows in pool.map(_prop2b_3_real_seed_worker, range(5)):
            rows.extend(seed_rows)
    df = pd.DataFrame(rows)
    df.to_csv(res_path("theory_prop2b_3_anchor_phase.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[prop2b_3] Saved {len(df)} rows to {out_dir / 'theory_prop2b_3_anchor_phase.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


# =============================================================================
# Suite 4: Empirical Unperturbed Anchor Energy (1 - s) on Four Real Cohorts
# =============================================================================

def _measure_cohort_anchor(cohort: str, X_ref: np.ndarray, X_pert: np.ndarray, k_ref: int, seed: int = 0) -> dict:
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=k_ref, seed=seed)
    delta_raw = np.asarray(X_pert.mean(axis=0) - X_ref.mean(axis=0), dtype=np.float64).ravel()
    delta_pos = np.maximum(delta_raw, 0.0)
    delta_abs = np.abs(delta_raw)
    h_pos = delta_pos / max(float(np.linalg.norm(delta_pos)), 1e-12)
    h_abs = delta_abs / max(float(np.linalg.norm(delta_abs)), 1e-12)

    # Identify active perturbation gene set carrying 90% (primary) and 95% (strict) of positive shift energy
    def _energy_support(vec: np.ndarray, frac: float) -> np.ndarray:
        order = np.argsort(vec ** 2)[::-1]
        cum = np.cumsum(vec[order] ** 2)
        n_keep = int(np.searchsorted(cum, frac)) + 1
        mask = np.zeros(len(vec), dtype=bool)
        mask[order[: min(n_keep, len(vec))]] = True
        return mask

    s90_pos = _energy_support(h_pos, 0.90)
    s95_pos = _energy_support(h_pos, 0.95)
    s90_abs = _energy_support(h_abs, 0.90)

    # Reference program overlap and shared/anchor energies
    cos_pos = H_ref @ h_pos
    k_max_ov = int(np.argmax(cos_pos))
    usage_w = C_ref.mean(axis=0)
    usage_w = usage_w / max(float(usage_w.sum()), 1e-12)

    s_all_90 = np.sum(H_ref[:, s90_pos] ** 2, axis=1)
    s_all_95 = np.sum(H_ref[:, s95_pos] ** 2, axis=1)
    s_all_abs90 = np.sum(H_ref[:, s90_abs] ** 2, axis=1)

    s_kmax_90 = float(s_all_90[k_max_ov])
    s_wmean_90 = float(np.dot(usage_w, s_all_90))
    s_wmean_95 = float(np.dot(usage_w, s_all_95))
    s_wmean_abs90 = float(np.dot(usage_w, s_all_abs90))

    return {
        "cohort": cohort,
        "k_ref": k_ref,
        "n_genes": int(H_ref.shape[1]),
        "n_pert_genes_90pct": int(s90_pos.sum()),
        "pert_gene_frac_90pct": float(s90_pos.mean()),
        "max_cos_overlap_pos": float(cos_pos[k_max_ov]),
        "mean_cos_overlap_pos": float(np.dot(usage_w, cos_pos)),
        "shared_energy_s_maxov_90": s_kmax_90,
        "anchor_energy_1ms_maxov_90": 1.0 - s_kmax_90,
        "shared_energy_s_wmean_90": s_wmean_90,
        "anchor_energy_1ms_wmean_90": 1.0 - s_wmean_90,
        "shared_energy_s_wmean_95": s_wmean_95,
        "anchor_energy_1ms_wmean_95": 1.0 - s_wmean_95,
        "shared_energy_s_abs_wmean_90": s_wmean_abs90,
        "anchor_energy_1ms_abs_wmean_90": 1.0 - s_wmean_abs90,
        "theory_repair_frac_beta1_maxov": 1.0 - s_kmax_90,
        "theory_repair_frac_beta1_wmean": 1.0 - s_wmean_90,
    }


def run_real_anchor_suite(out_dir: Path) -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []
    rng = np.random.default_rng(42)

    # 1. Kang PBMC IFN-beta
    Xk, _, obsk = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ck = obsk["condition"].astype(str).values
    ci, si = np.where(ck == "control")[0], np.where(ck == "stimulated")[0]
    ri = rng.choice(ci, 3000, replace=False)
    gmk = ref_gene_mask(Xk[ri], min_frac=0.01)
    rows.append(_measure_cohort_anchor("Kang_PBMC_IFNb", slice_genes(Xk[ri], gmk, to_dense_f64=True), slice_genes(Xk[rng.choice(si, 2000, replace=False)], gmk, to_dense_f64=True), k_ref=10))

    # 2. Baron Pancreas Unseen Acinar
    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
    mb = (obsp["sample"].astype(str).values == "Baron") & np.isin(obsp["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
    Xb, ctb = Xp[mb], obsp["celltype"].astype(str).values[mb]
    seen_i, ac_i = np.where(ctb != "acinar")[0], np.where(ctb == "acinar")[0]
    rows.append(_measure_cohort_anchor("Baron_Unseen_Acinar", Xb[rng.choice(seen_i, 3000, replace=False)].toarray().astype(np.float64), Xb[ac_i].toarray().astype(np.float64), k_ref=10))

    # 3. Papalexi ECCITE-seq IFNGR-KO
    Xe, _, obse = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt = obse["gene_target"].astype(str).values
    nt_i = np.where(tgt == "NT")[0]
    ko_i = np.where(np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    ri_e = rng.choice(nt_i, 1200, replace=False)
    gme = ref_gene_mask(Xe[ri_e], min_frac=0.01)
    rows.append(_measure_cohort_anchor("Papalexi_IFNGR_KO", slice_genes(Xe[ri_e], gme, to_dense_f64=True), slice_genes(Xe[rng.choice(ko_i, 1200, replace=False)], gme, to_dense_f64=True), k_ref=6))

    # 4. Lee 2020 Clinical Viral (COVID-19 + Flu vs Healthy)
    if (DATA_RAW_DIR / "lee2020_covid_pbmc.h5ad").exists():
        Xl, _, obsl = load_lee2020_with_donors(min_frac=0.0, sparse_csr=True)
        cl = obsl["condition"].astype(str).values
        hi, vi = np.where(cl == "Healthy")[0], np.where(cl != "Healthy")[0]
        ri_l = rng.choice(hi, min(3000, len(hi)), replace=False)
        gml = ref_gene_mask(Xl[ri_l], min_frac=0.01)
        rows.append(_measure_cohort_anchor("Lee2020_Clinical_Viral", slice_genes(Xl[ri_l], gml, to_dense_f64=True), slice_genes(Xl[rng.choice(vi, 2500, replace=False)], gml, to_dense_f64=True), k_ref=12))

    df = pd.DataFrame(rows)
    df.to_csv(res_path("theory_real_anchor_energy.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[real_anchor] Saved {len(df)} rows to {out_dir / 'theory_real_anchor_energy.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted verification of Theorems 1, 2A, 2B, and 3.")
    parser.add_argument("--suite", choices=["all", "prop1", "prop2a", "prop2b_3", "real_anchor"], default="all")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "prop1"):
        run_prop1_suite(args.out_dir)
    if args.suite in ("all", "prop2a"):
        run_prop2a_suite(args.out_dir)
    if args.suite in ("all", "prop2b_3"):
        run_prop2b_3_suite(args.out_dir)
    if args.suite in ("all", "real_anchor"):
        run_real_anchor_suite(args.out_dir)


if __name__ == "__main__":
    main()
