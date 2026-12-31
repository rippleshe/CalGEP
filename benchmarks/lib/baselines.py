"""Baseline gates, open-set solvers, embedding mappers, and controlled ablation runners."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF
from sklearn.utils.extmath import randomized_svd

from calgep.core import (
    _compute_usage_match_weights,
    _fast_recon_sq_error,
    _make_residual_operator,
    _run_anchored_cone_hals,
    _rsvd_operator,
    build_reference_sketch,
    fit_calgep,
    fit_nnls_batch,
    sketch_mean_vector,
    spectral_novelty_gate,
)
from benchmarks.lib.metrics import eval_centered_ols_with_shift, safe_ols


def _nndsvd_from_svd_legacy(
    U: np.ndarray, S: np.ndarray, Vt: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly positive NNDSVD initialization for legacy multiplicative-update ablation."""
    n, g = U.shape[0], Vt.shape[1]
    C = np.zeros((n, k), dtype=np.float64)
    H = np.zeros((k, g), dtype=np.float64)
    for j in range(k):
        u, v = U[:, j], Vt[j, :]
        u_p, v_p = np.maximum(u, 0.0), np.maximum(v, 0.0)
        u_n, v_n = np.maximum(-u, 0.0), np.maximum(-v, 0.0)
        m_p = np.linalg.norm(u_p) * np.linalg.norm(v_p)
        m_n = np.linalg.norm(u_n) * np.linalg.norm(v_n)
        if m_p >= m_n:
            scale = np.sqrt(max(S[j] * m_p, 1e-8))
            C[:, j] = (u_p / (np.linalg.norm(u_p) + 1e-12)) * scale
            H[j, :] = (v_p / (np.linalg.norm(v_p) + 1e-12)) * scale
        else:
            scale = np.sqrt(max(S[j] * m_n, 1e-8))
            C[:, j] = (u_n / (np.linalg.norm(u_n) + 1e-12)) * scale
            H[j, :] = (v_n / (np.linalg.norm(v_n) + 1e-12)) * scale
    return np.maximum(C, 1e-6), np.maximum(H, 1e-6)


def exact_singular_values_fast(M: np.ndarray) -> np.ndarray:
    """Compute exact singular values via smaller-dimension Gram eigendecomposition."""
    n, g = M.shape
    gram = (M @ M.T) if n <= g else (M.T @ M)
    eigvals = np.linalg.eigvalsh(gram)
    return np.sqrt(np.maximum(eigvals[::-1], 0.0))


def gavish_donoho_k(
    R: np.ndarray,
    k_cap: int = 5,
    s: np.ndarray | None = None,
) -> tuple[int, float, float, int]:
    """Return (k_capped, s1_over_tau, tau, k_raw) using Gavish-Donoho (2014) optimal SVHT."""
    m, n = R.shape
    if s is None:
        s = exact_singular_values_fast(R)
    beta = min(m, n) / max(m, n)
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    tau = float(omega * np.median(s))
    k_raw = int(np.sum(s > tau))
    return min(k_raw, k_cap), float(s[0] / (tau + 1e-12)), tau, k_raw


def marchenko_pastur_k(
    R: np.ndarray,
    k_cap: int = 5,
    s: np.ndarray | None = None,
    use_std: bool = True,
) -> tuple[int, float, float, int]:
    """Return (k_capped, s1_over_tau, tau, k_raw) using Marchenko-Pastur upper bulk edge."""
    m, n = R.shape
    if s is None:
        s = exact_singular_values_fast(R)
    sigma = float(np.std(R)) if use_std else float(np.linalg.norm(R, "fro") / np.sqrt(m * n))
    tau = float(sigma * (np.sqrt(max(m, n)) + np.sqrt(min(m, n))))
    k_raw = int(np.sum(s > tau))
    return min(k_raw, k_cap), float(s[0] / (tau + 1e-12)), tau, k_raw


def screenot_k(
    R: np.ndarray,
    k_cap: int = 20,
    s: np.ndarray | None = None,
    strategy: str = "i",
) -> tuple[int, float, float, int]:
    """Return (k_capped, s1_over_tau, tau, k_raw) via official Donoho-Gavish-Romanov (2023) ScreeNOT."""
    from screenot.ScreeNOT import computeOptThreshold, createPseudoNoise

    m, n = R.shape
    if s is None:
        s = exact_singular_values_fast(R)
    s_arr = np.asarray(s, dtype=np.float64)
    p = s_arr.size
    k_upper = min(int(k_cap), max(1, (p - 2) // 2))
    gamma = float(min(m, n)) / float(max(m, n))
    fZ = createPseudoNoise(s_arr, k_upper, strategy=strategy)
    tau = float(computeOptThreshold(fZ, gamma))
    k_raw = int(np.sum(s_arr > tau))
    return min(k_raw, int(k_cap)), float(s_arr[0] / (tau + 1e-12)), tau, k_raw


def fit_calgep_fixed_k(
    Xq: Any,
    H_ref: np.ndarray,
    k_new: int,
    *,
    C_ref0: np.ndarray | None = None,
    mu_ref: np.ndarray | None = None,
    ortho_beta: float = 1.0,
    n_iter: int = 35,
    tol: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run CalGEP Stage-3 spectral-normalized cone HALS at an externally supplied rank k_new."""
    t0 = time.perf_counter()
    X_mat = Xq.tocsr() if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
    H_arr = np.asarray(H_ref, dtype=np.float64)
    n_q, g = X_mat.shape
    C0 = fit_nnls_batch(X_mat, H_arr) if C_ref0 is None else np.asarray(C_ref0, dtype=np.float64)
    if mu_ref is None:
        x_mean = np.asarray(X_mat.mean(axis=0), dtype=np.float64).ravel()
        mu = x_mean - C0.mean(axis=0) @ H_arr
    else:
        mu = np.asarray(mu_ref, dtype=np.float64).ravel()

    if k_new <= 0:
        return {
            "k_new": 0,
            "C_ref": C0,
            "C_new": np.zeros((n_q, 0), dtype=np.float64),
            "H_raw": np.zeros((0, g), dtype=np.float64),
            "H_ols": np.zeros((0, g), dtype=np.float64),
            "n_iter_used": 0,
            "runtime": time.perf_counter() - t0,
        }

    op = _make_residual_operator(X_mat, C0, H_arr, mu)
    U, S, Vt = _rsvd_operator(op, n_components=int(k_new), n_iter=4, seed=seed)
    C_ref, C_new, H_new, H_signed, n_iter_used = _run_anchored_cone_hals(
        X_mat, H_arr, C0, mu, U, S, Vt, int(k_new), ortho_beta=ortho_beta, n_iter=n_iter, tol=tol
    )
    return {
        "k_new": int(k_new),
        "C_ref": C_ref,
        "C_new": C_new,
        "H_raw": H_new,
        "H_ols": H_signed,
        "n_iter_used": n_iter_used,
        "runtime": time.perf_counter() - t0,
    }


def fit_residual_svd(
    Xq: np.ndarray,
    H_ref: np.ndarray,
    k_new: int,
    seed: int = 42,
    mu_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """Linear baseline: NNLS residual + truncated SVD + fair OLS readout."""
    t0 = time.perf_counter()
    C_ref0 = fit_nnls_batch(Xq, H_ref)
    R_q = Xq - C_ref0 @ H_ref
    if mu_ref is not None:
        R_q = R_q - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
    if k_new <= 0:
        return {
            "C_ref": C_ref0,
            "C_new": np.zeros((Xq.shape[0], 0)),
            "H_raw": np.zeros((0, Xq.shape[1])),
            "H_ols": np.zeros((0, Xq.shape[1])),
            "runtime": time.perf_counter() - t0,
        }
    U, S, Vt = randomized_svd(R_q, n_components=k_new, random_state=seed)
    C_new = U * S[None, :]
    H_ols = safe_ols(C_new, R_q)
    return {
        "C_ref": C_ref0,
        "C_new": C_new,
        "H_raw": Vt,
        "H_ols": H_ols,
        "runtime": time.perf_counter() - t0,
    }


def fit_2step_resnmf(
    Xq: np.ndarray,
    H_ref: np.ndarray,
    k_new: int,
    max_iter: int = 120,
    seed: int = 42,
    mu_ref: np.ndarray | None = None,
    C_ref0: np.ndarray | None = None,
) -> dict[str, Any]:
    """2-step residual NMF baseline clipping negative residual entries to zero before factorization."""
    t0 = time.perf_counter()
    if C_ref0 is None:
        C_ref0 = fit_nnls_batch(Xq, H_ref)
    if k_new <= 0:
        return {
            "C_ref": C_ref0,
            "C_new": np.zeros((Xq.shape[0], 0)),
            "H_raw": np.zeros((0, Xq.shape[1])),
            "H_ols": np.zeros((0, Xq.shape[1])),
            "runtime": time.perf_counter() - t0,
        }
    R_q = Xq - C_ref0 @ H_ref
    if mu_ref is not None:
        R_q = R_q - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
    R_pos = np.maximum(R_q, 0.0)
    nmf = NMF(n_components=k_new, init="nndsvda", max_iter=max_iter, random_state=seed)
    C_new = nmf.fit_transform(R_pos)
    H_new = nmf.components_
    H_ols = safe_ols(C_new, R_q)
    return {
        "C_ref": C_ref0,
        "C_new": C_new,
        "H_raw": H_new,
        "H_ols": H_ols,
        "runtime": time.perf_counter() - t0,
    }


def fit_joint_mu_nmf(
    Xq: np.ndarray,
    H_ref: np.ndarray,
    k_new: int = 4,
    n_iter: int = 120,
    seed: int = 42,
    mu_ref: np.ndarray | None = None,
    C_ref0: np.ndarray | None = None,
    init_mode: str = "nndsvd",
) -> dict[str, Any]:
    """Fixed-rank Joint-MU-NMF baseline (Lee-Seung MU with matched NNDSVD init & Stage-1 R0 OLS readout)."""
    t0 = time.perf_counter()
    n, g = Xq.shape
    if C_ref0 is None:
        C_ref0 = fit_nnls_batch(Xq, H_ref)
    C_ref = np.maximum(C_ref0.copy(), 1e-4)
    R_0 = Xq - C_ref0 @ H_ref
    if mu_ref is not None:
        R_0 = R_0 - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
    if init_mode == "nndsvd":
        from calgep.solver import _nndsvd_from_svd

        U_init, S_init, Vt_init = randomized_svd(R_0, n_components=k_new, n_iter=4, random_state=seed)
        C_nnd, H_nnd = _nndsvd_from_svd(U_init, S_init, Vt_init, k=k_new)
        # Standard nndsvda positive floor so multiplicative updates can move away from exact zeros
        C_new = np.maximum(C_nnd, 1e-4)
        H_new = np.maximum(H_nnd, 1e-4)
        H_new /= np.maximum(np.linalg.norm(H_new, axis=1, keepdims=True), 1e-12)
    else:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(max(float(Xq.mean()), 1e-4) / k_new)
        C_new = rng.uniform(0.01, 1.0, size=(n, k_new)) * scale
        H_new = rng.uniform(0.01, 1.0, size=(k_new, g)) * scale
    eps = 1e-10
    XH_ref = Xq @ H_ref.T
    HH_rr = H_ref @ H_ref.T
    for _ in range(n_iter):
        XH_new = Xq @ H_new.T
        HH_rn = H_ref @ H_new.T
        HH_nn = H_new @ H_new.T
        C_ref *= XH_ref / (C_ref @ HH_rr + C_new @ HH_rn.T + eps)
        C_new *= XH_new / (C_ref @ HH_rn + C_new @ HH_nn + eps)
        H_new *= (C_new.T @ Xq) / ((C_new.T @ C_ref) @ H_ref + (C_new.T @ C_new) @ H_new + eps)
    H_ols = safe_ols(C_new, R_0)
    return {
        "C_ref": C_ref,
        "C_new": C_new,
        "H_raw": H_new,
        "H_ols": H_ols,
        "runtime": time.perf_counter() - t0,
    }


fit_joint_seminmf = fit_joint_mu_nmf


def fit_fixed_h_mcr_als(
    Xq: np.ndarray,
    H_ref: np.ndarray,
    k_new: int = 1,
    n_iter: int = 35,
    tol: float = 1e-4,
    seed: int = 42,
    mu_ref: np.ndarray | None = None,
    C_ref0: np.ndarray | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Fixed-spectrum MCR-ALS (exact alternating NNLS with equality-constrained frozen H_ref).

    Minimizes the unregularized (beta = 0) Frobenius objective 0.5 * ||X - C H_ref - U W||_F^2
    subject to C >= 0, U >= 0, W >= 0 with H_ref held strictly fixed and unit-L2 spectral
    normalization on W rows, using identical NNDSVD initialization and Stage-1 R0 OLS readout.
    """
    t0 = time.perf_counter()
    X_arr = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
    H_arr = np.asarray(H_ref, dtype=np.float64)
    n, g = X_arr.shape
    k_ref = H_arr.shape[0]
    C0 = fit_nnls_batch(X_arr, H_arr) if C_ref0 is None else np.asarray(C_ref0, dtype=np.float64)

    if k_new <= 0:
        return {
            "C_ref": C0,
            "C_new": np.zeros((n, 0), dtype=np.float64),
            "H_raw": np.zeros((0, g), dtype=np.float64),
            "H_ols": np.zeros((0, g), dtype=np.float64),
            "n_iter_used": 0,
            "obj_trace": [] if record_trace else None,
            "runtime": time.perf_counter() - t0,
        }

    R_0 = X_arr - C0 @ H_arr
    if mu_ref is not None:
        R_0 = R_0 - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]

    from calgep.solver import _nndsvd_from_svd

    U_init, S_init, Vt_init = randomized_svd(R_0, n_components=int(k_new), n_iter=4, random_state=seed)
    C_new, H_new = _nndsvd_from_svd(U_init, S_init, Vt_init, k=int(k_new))
    norms = np.linalg.norm(H_new, axis=1)
    nz = norms > 1e-12
    H_new[nz] /= norms[nz, None]
    C_new[:, nz] *= norms[None, nz]
    # Guard zero-initialized rows with tiny positive floor so first NNLS concentration solve stays full-rank
    if not np.all(nz):
        rng = np.random.default_rng(seed)
        for j in np.where(~nz)[0]:
            v = rng.uniform(0.01, 1.0, size=g)
            H_new[j] = v / max(float(np.linalg.norm(v)), 1e-12)

    C_ref = C0.copy()
    obj_trace: list[float] = []
    prev_obj = float("inf")
    n_iter_used = 0

    for it in range(1, int(n_iter) + 1):
        n_iter_used = it
        # Step 1: Exact non-negative concentrations [C_ref, C_new] for frozen H_ref and current H_new
        H_aug = np.vstack([H_arr, H_new])
        C_all = fit_nnls_batch(X_arr, H_aug)
        C_ref = C_all[:, :k_ref]
        C_new = C_all[:, k_ref:]

        # Step 2: Exact non-negative unknown spectra H_new on signed residual R_rem = X - C_ref H_ref
        if float(np.linalg.norm(C_new)) > 1e-12:
            R_rem = X_arr - C_ref @ H_arr
            k_act = C_new.shape[1]
            if k_act == 1:
                denom = max(float(np.dot(C_new[:, 0], C_new[:, 0])), 1e-12)
                H_new = np.maximum((C_new[:, 0] @ R_rem) / denom, 0.0)[None, :]
            else:
                from scipy.optimize import nnls as _scipy_nnls

                Q_u, R_u = np.linalg.qr(C_new, mode="reduced")
                QtR = Q_u.T @ R_rem  # shape (k_act, g)
                H_new = np.zeros((k_act, g), dtype=np.float64)
                for j_col in range(g):
                    H_new[:, j_col], _ = _scipy_nnls(R_u, QtR[:, j_col])
            norms = np.linalg.norm(H_new, axis=1)
            nz = norms > 1e-12
            H_new[nz] /= norms[nz, None]
            C_new[:, nz] *= norms[None, nz]
            if np.any(~nz):
                H_new[~nz] = 0.0
                C_new[:, ~nz] = 0.0

        # Convergence check (matching CalGEP relative objective tolerance)
        if record_trace or it == 1 or (it % 2 == 0) or it == int(n_iter):
            res_mat = X_arr - C_ref @ H_arr - C_new @ H_new
            obj = 0.5 * float(np.sum(res_mat * res_mat))
            if record_trace:
                obj_trace.append(obj)
            if np.isfinite(prev_obj) and abs(prev_obj - obj) <= tol * max(prev_obj, 1.0):
                break
            prev_obj = obj

    H_ols = safe_ols(C_new, R_0)
    return {
        "C_ref": C_ref,
        "C_new": C_new,
        "H_raw": H_new,
        "H_ols": H_ols,
        "n_iter_used": n_iter_used,
        "obj_trace": obj_trace if record_trace else None,
        "runtime": time.perf_counter() - t0,
    }


def reference_q_residual_gate(
    R_centered: np.ndarray,
    ref_sketch: dict[str, Any],
    ref_weights: np.ndarray | None = None,
    query_donors: Any | None = None,
    n_draws: int = 200,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Cohort-level SIMCA / Q-residual Frobenius norm gate calibrated on identical reference sketch & draws.

    Uses the exact same usage weights, Multinomial / unbalanced ANOVA donor-block resampling,
    and Phipson--Smyth linear quantile cutoff as CalGEP's spectral gate, replacing only the
    test statistic from leading singular value sigma_1(R) to total squared residual Q(R) = ||R||_F^2.
    """
    from calgep.gate import _anova_donor_shrinkage_factors

    R_arr = R_centered.toarray().astype(np.float64) if sparse.issparse(R_centered) else np.asarray(R_centered, dtype=np.float64)
    n_q = R_arr.shape[0]
    q_obs = float(np.sum(R_arr * R_arr))

    rng = np.random.default_rng(seed)
    n_ref = int(ref_sketch["n_ref"])
    if ref_weights is None:
        w_vec = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)
    else:
        w_vec = np.asarray(ref_weights, dtype=np.float64).ravel()
        w_vec = w_vec / max(float(np.sum(w_vec)), 1e-12)

    n_eff = max(int(np.floor(1.0 / max(float(np.sum(w_vec * w_vec)), 1e-12))), 2)
    Z_boot = np.asarray(ref_sketch.get("Z_boot", ref_sketch["Z_global"]), dtype=np.float64)
    perp_boot = np.asarray(ref_sketch.get("cell_perp_boot", ref_sketch["cell_perp_sq"]), dtype=np.float64)
    z_mu_w = w_vec @ Z_boot
    Z_c = Z_boot - z_mu_w[None, :]
    z_c_sq = np.sum(Z_c * Z_c, axis=1)
    e_perp_w = max(float(np.sum(w_vec * perp_boot)), 0.0)

    q_null = np.empty(int(n_draws), dtype=np.float64)

    if "donor_codes" in ref_sketch:
        Z_global = np.asarray(ref_sketch["Z_global"], dtype=np.float64)
        bbp_shrink = ref_sketch.get("bbp_shrink")
        perp_arr = np.asarray(
            ref_sketch.get("cell_perp_within_donor", ref_sketch.get("cell_perp_boot", ref_sketch["cell_perp_sq"])),
            dtype=np.float64,
        )
        codes = np.asarray(ref_sketch["donor_codes"], dtype=np.int64)
        d_counts = np.asarray(ref_sketch["donor_counts"], dtype=np.int64)
        G_pd = np.asarray(ref_sketch["G_perp_donor"], dtype=np.float64)
        mcs = float(ref_sketch["mean_cell_sq"])
        mcs_sub = float(ref_sketch.get("mean_cell_sq_sub", mcs))
        mcs_perp = float(ref_sketch.get("mean_cell_sq_perp", 0.0))
        n_donors = len(d_counts)

        valid_mask = codes >= 0
        if not np.all(valid_mask):
            w_db = np.where(valid_mask, w_vec, 0.0)
            w_db_sum = float(np.sum(w_db))
            w_db = (
                (w_db / w_db_sum)
                if (w_db_sum > 1e-12 and int(np.sum(w_db > 0.0)) >= 2)
                else (valid_mask.astype(np.float64) / max(int(np.sum(valid_mask)), 1))
            )
            e_perp_db = max(float(np.sum(w_db * perp_arr)), 0.0)
            n_eff_db = max(int(np.floor(1.0 / max(float(np.sum(w_db * w_db)), 1e-12))), 2)
        else:
            w_db = w_vec
            e_perp_db = max(float(np.sum(w_vec * perp_arr)), 0.0)
            n_eff_db = n_eff

        Z_w = Z_global.copy()
        z_donor_means = np.zeros((n_donors, Z_global.shape[1]), dtype=np.float64)
        n_eff_d = np.zeros(n_donors, dtype=np.float64)
        for idx_d in range(n_donors):
            m = codes == idx_d
            wd = w_db[m]
            wds = float(np.sum(wd))
            wdn = (wd / wds) if wds > 1e-12 else np.full(int(np.sum(m)), 1.0 / max(int(np.sum(m)), 1))
            z_bar_d = wdn @ Z_global[m]
            z_donor_means[idx_d] = z_bar_d
            Z_w[m] -= z_bar_d[None, :]
            n_eff_d[idx_d] = max(1.0 / max(float(np.sum(wdn * wdn)), 1e-12), 1.0)
        if not np.all(valid_mask):
            Z_w[~valid_mask] -= (w_db @ Z_global)[None, :]

        z_offsets = z_donor_means - z_donor_means.mean(axis=0, keepdims=True)
        full_sq = np.sum(z_offsets * z_offsets, axis=1) + np.maximum(np.diag(G_pd), 0.0)
        psi_d, _ = _anova_donor_shrinkage_factors(full_sq, n_eff_d, d_counts.astype(np.float64), mcs_sub, mcs_perp)
        z_shifts = z_offsets * psi_d[:, None]
        if bbp_shrink is not None:
            Z_w = Z_w * np.asarray(bbp_shrink, dtype=np.float64)[None, :]

        evals_p, evecs_p = np.linalg.eigh(psi_d[:, None] * G_pd * psi_d[None, :])
        P_d = evecs_p * np.sqrt(np.maximum(evals_p, 0.0))[None, :]

        if query_donors is not None:
            qd_arr = np.asarray(query_donors).ravel()
            _, q_counts = np.unique(qd_arr, return_counts=True)
            q_counts = q_counts.astype(np.int64)
        else:
            q_counts = np.array([n_q], dtype=np.int64)
        d_q = len(q_counts)
        q_counts_f = q_counts.astype(np.float64)
        zw_sq = np.sum(Z_w * Z_w, axis=1)
        n_eff_f = float(n_eff_db)

        for b in range(int(n_draws)):
            idx_q = rng.integers(0, n_donors, size=d_q)
            idx_r = rng.integers(0, n_donors, size=n_donors)
            z_bar_ref = z_shifts[idx_r].mean(axis=0)
            p_bar_ref = P_d[idx_r].mean(axis=0)
            Zd = z_shifts[idx_q] - z_bar_ref[None, :]
            Pd = P_d[idx_q] - p_bar_ref[None, :]

            m_tot = np.zeros(n_ref, dtype=np.float64)
            sw_dot_zd = 0.0
            for j in range(d_q):
                mj = rng.multinomial(int(q_counts[j]), w_db).astype(np.float64)
                m_tot += mj
                nz = mj > 0.0
                sw_j = mj[nz] @ Z_w[nz]
                sw_dot_zd += float(np.dot(sw_j, Zd[j]))

            nz_t = m_tot > 0.0
            sub_sq = (
                float(np.sum(m_tot[nz_t] * zw_sq[nz_t]))
                + 2.0 * sw_dot_zd
                + float(np.sum(q_counts_f * np.sum(Zd * Zd, axis=1)))
            )
            donor_perp_sq = float(np.sum(q_counts_f * np.sum(Pd * Pd, axis=1)))
            win_perp_sq = float(np.sum(m_tot[nz_t] * perp_arr[nz_t])) + (float(n_q) / n_eff_f) * e_perp_db
            q_null[b] = max(sub_sq, 0.0) + max(donor_perp_sq, 0.0) + max(win_perp_sq, 0.0)
    else:
        n_eff_f = float(n_eff)
        for b in range(int(n_draws)):
            m_q = rng.multinomial(n_q, w_vec).astype(np.float64)
            m_r = rng.multinomial(n_eff, w_vec).astype(np.float64)
            nz_q = m_q > 0.0
            nz_r = m_r > 0.0
            z_sum = m_q[nz_q] @ Z_c[nz_q]
            d_mu = (m_r[nz_r] @ Z_c[nz_r]) / n_eff_f
            sub_sq = (
                float(np.sum(m_q[nz_q] * z_c_sq[nz_q]))
                - 2.0 * float(np.dot(z_sum, d_mu))
                + float(n_q) * float(np.dot(d_mu, d_mu))
            )
            perp_sq = float(np.sum(m_q[nz_q] * perp_boot[nz_q])) + (float(n_q) / n_eff_f) * e_perp_w
            q_null[b] = max(sub_sq, 0.0) + max(perp_sq, 0.0)

    q_lvl = min(1.0, float(np.ceil((1.0 - alpha) * (n_draws + 1.0)) / n_draws))
    tau_q = float(np.quantile(q_null, q_lvl))
    mu_null = float(np.mean(q_null))
    sd_null = max(float(np.std(q_null)), 1e-12)
    return {
        "triggered": int(q_obs > tau_q),
        "q_obs": q_obs,
        "tau_q": tau_q,
        "q_over_tau": float(q_obs / max(tau_q, 1e-12)),
        "z_score": float((q_obs - mu_null) / sd_null),
        "q_null_mean": mu_null,
    }


def fit_inmf_liger(
    X_ref: np.ndarray,
    Xq: np.ndarray,
    H_ref: np.ndarray,
    k_extra: int,
    lam: float = 5.0,
    n_iter: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """LIGER/iNMF baseline with shared metagenes W and dataset-specific effects V_r, V_q."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _, g = H_ref.shape
    k_tot = H_ref.shape[0] + max(k_extra, 1)
    Xr = np.asarray(X_ref, dtype=np.float64)

    C_ref0 = fit_nnls_batch(Xq, H_ref)
    R_pos = np.maximum(Xq - C_ref0 @ H_ref, 0.0)
    _, _, Vt = randomized_svd(R_pos, n_components=max(k_extra, 1), random_state=seed)
    H_extra_init = np.maximum(np.abs(Vt), 1e-4)
    H_extra_init /= np.linalg.norm(H_extra_init, axis=1, keepdims=True) + 1e-12

    W = np.vstack([H_ref.copy(), H_extra_init])
    V_r = rng.uniform(1e-4, 1e-2, size=(k_tot, g))
    V_q = rng.uniform(1e-4, 1e-2, size=(k_tot, g))
    C_r = np.maximum(fit_nnls_batch(Xr, W), 1e-4)
    C_q = np.maximum(fit_nnls_batch(Xq, W), 1e-4)

    eps = 1e-10
    for _ in range(n_iter):
        Wr = W + V_r
        Wq = W + V_q
        C_r *= (Xr @ Wr.T) / (C_r @ (Wr @ Wr.T + lam * (V_r @ V_r.T)) + eps)
        C_q *= (Xq @ Wq.T) / (C_q @ (Wq @ Wq.T + lam * (V_q @ V_q.T)) + eps)
        CrCr = C_r.T @ C_r
        CqCq = C_q.T @ C_q
        CrTXr = C_r.T @ Xr
        CqTXq = C_q.T @ Xq
        V_r *= CrTXr / (CrCr @ (W + (1.0 + lam) * V_r) + eps)
        V_q *= CqTXq / (CqCq @ (W + (1.0 + lam) * V_q) + eps)
        num_w = CrTXr + CqTXq
        den_w = CrCr @ (W + V_r) + CqCq @ (W + V_q) + eps
        W *= num_w / den_w
        scale = np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
        W /= scale
        V_r /= scale
        V_q /= scale
        C_r *= scale.T
        C_q *= scale.T

    R_q = Xq - C_ref0 @ H_ref
    H_ols_res = safe_ols(C_q, R_q)
    H_ols_full = safe_ols(C_q, Xq)
    C_q_nnls = fit_nnls_batch(Xq, W + V_q)
    return {
        "C_ref": C_q,
        "W": W,
        "V_r": V_r,
        "V_q": V_q,
        "C_new": C_q,
        "C_q_nnls": C_q_nnls,
        "H_raw": W + V_q,
        "H_priv": V_q,
        "H_ols": H_ols_res,
        "H_ols_full": H_ols_full,
        "runtime": time.perf_counter() - t0,
    }


def _fit_symphony_backbone(
    X_ref_log: np.ndarray,
    ct_ref: np.ndarray,
    X_held_tr_log: np.ndarray,
    Xq_log: np.ndarray,
    genes: np.ndarray,
    y_q: np.ndarray | None = None,
    X_ctrl_eval_log: np.ndarray | None = None,
    X_held_ev_log: np.ndarray | None = None,
    n_comps: int = 20,
    map_ref_eval: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit shared Symphony ridge-PCA reference backbone and map query/control splits."""
    try:
        import anndata as ad
        import scanpy as sc
        import symphonypy as sym
    except ImportError as exc:
        raise ImportError("Optional packages 'symphonypy' and 'scanpy' are required.") from exc

    def _map_query(X_mat: np.ndarray, batch_label: str, prefix: str) -> ad.AnnData:
        X_arr = np.asarray(X_mat, dtype=np.float64)
        adata = ad.AnnData(
            X=X_arr.copy(),
            obs=pd.DataFrame({"batch": [batch_label] * X_arr.shape[0]}, index=[f"{prefix}_{i}" for i in range(X_arr.shape[0])]),
            var=pd.DataFrame(index=genes),
        )
        adata.uns["log1p"] = {"base": None}
        sym.tl.map_embedding(adata, ad_ref, key="batch")
        return adata

    t0 = time.perf_counter()
    n_ref, g = X_ref_log.shape
    half = n_ref // 2
    ref_batches = ["r0" if i < half else "r1" for i in range(n_ref)]
    ad_ref = ad.AnnData(
        X=np.asarray(X_ref_log, dtype=np.float64).copy(),
        obs=pd.DataFrame({"cell_type": np.asarray(ct_ref, dtype=str), "batch": ref_batches}, index=[f"r_{i}" for i in range(n_ref)]),
        var=pd.DataFrame(index=genes),
    )
    ad_ref.var["highly_variable"] = True
    sc.pp.scale(ad_ref, max_value=10)
    n_pca = min(n_comps, n_ref - 1, g - 1)
    sc.tl.pca(ad_ref, n_comps=n_pca, zero_center=True, random_state=seed)
    sym.pp.harmony_integrate(ad_ref, key="batch")
    t_ref_build = time.perf_counter() - t0

    ad_tr = _map_query(X_held_tr_log, "tr", "tr")
    t_q0 = time.perf_counter()
    ad_q = _map_query(Xq_log, "q", "q")
    sym.tl.transfer_labels_kNN(ad_q, ad_ref, "cell_type", ref_basis="X_pca_harmony", query_basis="X_pca_harmony")
    pred_knn = ad_q.obs["cell_type"].astype(str).values
    t_query_map = time.perf_counter() - t_q0

    Z_tr = np.asarray(ad_tr.obsm["X_pca_harmony"], dtype=np.float64)
    Z_q_har = np.asarray(ad_q.obsm["X_pca_harmony"], dtype=np.float64)
    Z_q_ref = np.asarray(ad_q.obsm["X_pca_reference"], dtype=np.float64)

    shift_erasure = float("nan")
    if y_q is not None and np.any(y_q == 1) and np.any(y_q == 0):
        mp = y_q == 1
        s_ref = float(np.linalg.norm(Z_q_ref[mp].mean(axis=0) - Z_q_ref[~mp].mean(axis=0)))
        s_har = float(np.linalg.norm(Z_q_har[mp].mean(axis=0) - Z_q_har[~mp].mean(axis=0)))
        shift_erasure = 100.0 * max(0.0, 1.0 - s_har / max(s_ref, 1e-12))

    mean_g = ad_ref.var["mean"].to_numpy(dtype=np.float64)
    std_g = ad_ref.var["std"].to_numpy(dtype=np.float64)
    pcs = np.asarray(ad_ref.varm["PCs"], dtype=np.float64)
    X_hat = (Z_q_har @ pcs.T) * std_g + mean_g
    R_sym = np.asarray(Xq_log, dtype=np.float64) - X_hat

    Z_ref_har, R_ref_sym = None, None
    if map_ref_eval:
        ad_re = _map_query(X_ref_log, "ref_eval", "refe")
        Z_ref_har = np.asarray(ad_re.obsm["X_pca_harmony"], dtype=np.float64)
        R_ref_sym = np.asarray(X_ref_log, dtype=np.float64) - ((Z_ref_har @ pcs.T) * std_g + mean_g)

    R_ev = None
    if X_ctrl_eval_log is not None:
        ad_ev = _map_query(X_ctrl_eval_log, "ev", "ev")
        Z_ev_har = np.asarray(ad_ev.obsm["X_pca_harmony"], dtype=np.float64)
        R_ev = np.asarray(X_ctrl_eval_log, dtype=np.float64) - ((Z_ev_har @ pcs.T) * std_g + mean_g)

    Z_held_ev = np.zeros((0, Z_tr.shape[1]), dtype=np.float64)
    if X_held_ev_log is not None:
        ad_held_ev = _map_query(X_held_ev_log, "hev", "hev")
        Z_held_ev = np.asarray(ad_held_ev.obsm["X_pca_harmony"], dtype=np.float64)

    return {
        "Z_tr": Z_tr,
        "Z_held_ev": Z_held_ev,
        "Z_q_har": Z_q_har,
        "pred_knn": pred_knn,
        "R_sym": R_sym,
        "R_ev": R_ev,
        "Z_ref_har": Z_ref_har,
        "R_ref_sym": R_ref_sym,
        "shift_erasure_pct": shift_erasure,
        "t0": t0,
        "t_ref_build_sec": t_ref_build,
        "t_query_map_sec": t_query_map,
    }


def fit_symphony_ref(
    X_ref_log: np.ndarray,
    ct_ref: np.ndarray,
    X_held_tr_log: np.ndarray,
    Xq_log: np.ndarray,
    genes: np.ndarray,
    y_q: np.ndarray | None = None,
    X_ctrl_eval_log: np.ndarray | None = None,
    X_held_ev_log: np.ndarray | None = None,
    n_comps: int = 20,
    k_extra: int = 2,
    return_residual: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Symphony ridge-PCA reference mapper + fixed-rank residual SVD open-set baseline."""
    bb = _fit_symphony_backbone(
        X_ref_log, ct_ref, X_held_tr_log, Xq_log, genes,
        y_q=y_q, X_ctrl_eval_log=X_ctrl_eval_log, X_held_ev_log=X_held_ev_log,
        n_comps=n_comps, map_ref_eval=False, seed=seed,
    )
    R_sym = bb["R_sym"]
    t_q_svd0 = time.perf_counter()
    k_use = max(k_extra, 1)
    U_s, S_s, Vt_s = randomized_svd(R_sym, n_components=k_use, random_state=seed)
    C_new = U_s * S_s[None, :]
    H_ols = safe_ols(C_new, R_sym)
    t_query_total = bb["t_query_map_sec"] + (time.perf_counter() - t_q_svd0)
    C_new_ev = (bb["R_ev"] @ Vt_s.T) if bb["R_ev"] is not None else np.zeros((0, k_use), dtype=np.float64)
    out = {
        "C_tr": bb["Z_tr"],
        "C_ev": bb["Z_held_ev"],
        "C_ref": bb["Z_q_har"],
        "pred_knn": bb["pred_knn"],
        "C_new": C_new,
        "C_new_ev": C_new_ev,
        "H_raw": Vt_s,
        "H_ols": H_ols,
        "shift_erasure_pct": bb["shift_erasure_pct"],
        "runtime": time.perf_counter() - bb["t0"],
        "t_ref_build_sec": bb["t_ref_build_sec"],
        "t_query_map_sec": t_query_total,
    }
    if return_residual:
        out["R_sym"] = R_sym
    return out


def fit_residual_svd_gated(
    Xq: Any,
    H_ref: np.ndarray,
    ref_sketch: dict[str, Any],
    query_donors: Any | None = None,
    X_ctrl_eval: np.ndarray | None = None,
    k_max: int | None = None,
    n_draws: int = 200,
    alpha: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Track-2 plug-in baseline: linear Residual-SVD paired with RefCal-Gate."""
    t0 = time.perf_counter()
    C_ref0 = fit_nnls_batch(Xq, H_ref)
    w = _compute_usage_match_weights(
        C_ref0,
        ref_sketch["match_features"],
        append_l1=bool(ref_sketch.get("match_append_l1", True)),
        knn_cache=ref_sketch.get("knn_cache"),
    )
    if int(np.sum(w > 0.0)) < 2:
        w = np.full(ref_sketch["n_ref"], 1.0 / ref_sketch["n_ref"], dtype=np.float64)
    mu_w = sketch_mean_vector(ref_sketch, w)
    op_q = _make_residual_operator(Xq, C_ref0, H_ref, mu_w)
    k_cap = min(20, H_ref.shape[0]) if k_max is None else int(k_max)
    k_new, s_vals, tau, (U, S, Vt) = spectral_novelty_gate(
        op_q, ref_sketch=ref_sketch, ref_weights=w, query_donors=query_donors,
        k_max=k_cap, n_draws=n_draws, alpha=alpha, seed=seed,
    )
    if k_new == 0:
        n_ev = X_ctrl_eval.shape[0] if X_ctrl_eval is not None else 0
        return {
            "k_new": 0, "C_ref": C_ref0,
            "C_new": np.zeros((Xq.shape[0], 0), dtype=np.float64),
            "C_new_ev": np.zeros((n_ev, 0), dtype=np.float64),
            "H_raw": np.zeros((0, Xq.shape[1]), dtype=np.float64),
            "H_ols": np.zeros((0, Xq.shape[1]), dtype=np.float64),
            "null_threshold": tau, "singular_values": s_vals,
            "runtime": time.perf_counter() - t0,
        }
    C_new = U[:, :k_new] * S[:k_new][None, :]
    H_raw = Vt[:k_new, :]
    CtC = C_new.T @ C_new + 1e-8 * np.eye(k_new, dtype=np.float64)
    CtR = (np.asarray((Xq.T @ C_new).T, dtype=np.float64) - C_new.sum(axis=0)[:, None] * mu_w[None, :]) - (C_new.T @ C_ref0) @ H_ref
    H_ols = np.linalg.solve(CtC, CtR)
    C_new_ev = np.zeros((0, k_new), dtype=np.float64)
    if X_ctrl_eval is not None:
        C_ev0 = fit_nnls_batch(X_ctrl_eval, H_ref)
        R_ev = (X_ctrl_eval - C_ev0 @ H_ref) - mu_w[None, :]
        C_new_ev = R_ev @ H_raw.T
    return {
        "k_new": k_new, "C_ref": C_ref0, "C_new": C_new, "C_new_ev": C_new_ev,
        "H_raw": H_raw, "H_ols": H_ols, "null_threshold": tau, "singular_values": s_vals,
        "runtime": time.perf_counter() - t0,
    }


def fit_symphony_gated(
    X_ref_log: np.ndarray,
    ct_ref: np.ndarray,
    X_held_tr_log: np.ndarray,
    Xq_log: np.ndarray,
    genes: np.ndarray,
    ref_donors: Any | None = None,
    query_donors: Any | None = None,
    y_q: np.ndarray | None = None,
    X_ctrl_eval_log: np.ndarray | None = None,
    X_held_ev_log: np.ndarray | None = None,
    n_comps: int = 20,
    k_max: int = 10,
    n_draws: int = 200,
    alpha: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Track-2 plug-in demonstration: Symphony ridge-PCA residuals paired with RefCal-Gate."""
    bb = _fit_symphony_backbone(
        X_ref_log, ct_ref, X_held_tr_log, Xq_log, genes,
        y_q=y_q, X_ctrl_eval_log=X_ctrl_eval_log, X_held_ev_log=X_held_ev_log,
        n_comps=n_comps, map_ref_eval=True, seed=seed,
    )
    sketch_sym = build_reference_sketch(
        R_ref=bb["R_ref_sym"], ref_features=bb["Z_ref_har"], ref_donors=ref_donors, seed=seed,
    )
    w_sym = _compute_usage_match_weights(bb["Z_q_har"], sketch_sym["match_features"], append_l1=False)
    if int(np.sum(w_sym > 0.0)) < 2:
        w_sym = np.full(sketch_sym["n_ref"], 1.0 / sketch_sym["n_ref"], dtype=np.float64)
    mu_w = sketch_mean_vector(sketch_sym, w_sym)
    R_centered = bb["R_sym"] - mu_w[None, :]
    k_new, s_vals, tau, (U, S, Vt) = spectral_novelty_gate(
        R_centered, ref_sketch=sketch_sym, ref_weights=w_sym, query_donors=query_donors,
        k_max=k_max, n_draws=n_draws, alpha=alpha, seed=seed,
    )
    if k_new == 0:
        n_ev = bb["R_ev"].shape[0] if bb["R_ev"] is not None else 0
        return {
            "k_new": 0, "C_tr": bb["Z_tr"], "C_ev": bb["Z_held_ev"], "C_ref": bb["Z_q_har"],
            "pred_knn": bb["pred_knn"],
            "C_new": np.zeros((Xq_log.shape[0], 0), dtype=np.float64),
            "C_new_ev": np.zeros((n_ev, 0), dtype=np.float64),
            "H_raw": np.zeros((0, Xq_log.shape[1]), dtype=np.float64),
            "H_ols": np.zeros((0, Xq_log.shape[1]), dtype=np.float64),
            "null_threshold": tau, "singular_values": s_vals,
            "shift_erasure_pct": bb["shift_erasure_pct"],
            "runtime": time.perf_counter() - bb["t0"],
        }
    C_new = U[:, :k_new] * S[:k_new][None, :]
    H_raw = Vt[:k_new, :]
    H_ols = safe_ols(C_new, R_centered)
    C_new_ev = ((bb["R_ev"] - mu_w[None, :]) @ H_raw.T) if bb["R_ev"] is not None else np.zeros((0, k_new), dtype=np.float64)
    return {
        "k_new": k_new, "C_tr": bb["Z_tr"], "C_ev": bb["Z_held_ev"], "C_ref": bb["Z_q_har"],
        "pred_knn": bb["pred_knn"], "C_new": C_new, "C_new_ev": C_new_ev,
        "H_raw": H_raw, "H_ols": H_ols, "null_threshold": tau, "singular_values": s_vals,
        "shift_erasure_pct": bb["shift_erasure_pct"], "runtime": time.perf_counter() - bb["t0"],
    }


def fit_scpnmf_basis(
    X_ref_log: np.ndarray,
    k_ref: int,
    n_iter: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Fit Song et al. (2021) Projective NMF reference basis W (g x k_ref)."""
    nmf_init = NMF(n_components=k_ref, init="nndsvda", max_iter=60, random_state=seed)
    nmf_init.fit(X_ref_log)
    W = np.maximum(nmf_init.components_.T.astype(np.float64, copy=True), 1e-6)
    eps = 1e-10
    W /= np.linalg.norm(W, axis=0, keepdims=True) + eps
    for _ in range(n_iter):
        XXtW = X_ref_log.T @ (X_ref_log @ W)
        WtXXtW = W.T @ XXtW
        denom = W @ WtXXtW + XXtW @ (W.T @ W) + eps
        W *= np.sqrt((2.0 * XXtW) / denom)
    return W


def fit_scpnmf(
    X_ref_log: np.ndarray,
    X_held_tr_log: np.ndarray,
    Xq_log: np.ndarray,
    k_ref: int,
    X_ctrl_eval_log: np.ndarray | None = None,
    k_extra: int = 2,
    n_iter: int = 100,
    seed: int = 42,
    W_precomputed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Song et al. (2021) Projective NMF reference mapping + residual SVD baseline."""
    t0 = time.perf_counter()
    W = np.asarray(W_precomputed, dtype=np.float64) if W_precomputed is not None else fit_scpnmf_basis(X_ref_log, k_ref=k_ref, n_iter=n_iter, seed=seed)
    S_tr = X_held_tr_log @ W
    S_q = Xq_log @ W
    R_p = Xq_log - S_q @ W.T
    k_use = max(k_extra, 1)
    U_p, Sv_p, Vt_p = randomized_svd(R_p, n_components=k_use, random_state=seed)
    C_new = U_p * Sv_p[None, :]
    H_ols = safe_ols(C_new, R_p)
    C_new_ev = np.zeros((0, k_use), dtype=np.float64)
    if X_ctrl_eval_log is not None:
        X_ev = np.asarray(X_ctrl_eval_log, dtype=np.float64)
        C_new_ev = (X_ev - (X_ev @ W) @ W.T) @ Vt_p.T
    return {
        "C_tr": S_tr, "C_ref": S_q, "W": W.T, "C_new": C_new, "C_new_ev": C_new_ev,
        "H_raw": Vt_p, "H_ols": H_ols, "runtime": time.perf_counter() - t0,
    }


_CUDA_DLL_INITIALIZED = False


def _scvi_accelerator() -> str:
    """Detect GPU acceleration for external scVI baselines when available."""
    global _CUDA_DLL_INITIALIZED
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if not _CUDA_DLL_INITIALIZED:
        _CUDA_DLL_INITIALIZED = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        if os.name == "nt":
            cand_dirs = [
                Path(sys.prefix) / "bin",
                Path(sys.prefix) / "Library" / "bin",
                Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
            ]
            cur_path = os.environ.get("PATH", "")
            for d in cand_dirs:
                if d.is_dir():
                    ds = str(d)
                    if ds not in cur_path:
                        os.environ["PATH"] = ds + os.pathsep + os.environ.get("PATH", "")
                        cur_path = os.environ["PATH"]
                    try:
                        os.add_dll_directory(ds)
                    except OSError:
                        pass
    return "gpu"


def _make_scvi_anndata(X_lin: Any, batch_name: str, genes: np.ndarray, prefix: str):
    import anndata as ad

    X_csr = sparse.csr_matrix(X_lin, dtype=np.float32) if not sparse.issparse(X_lin) else X_lin.tocsr().astype(np.float32)
    X_csr.data = np.rint(np.maximum(X_csr.data, 0.0)).astype(np.float32)
    X_csr.eliminate_zeros()
    n = X_csr.shape[0]
    return ad.AnnData(
        X=X_csr,
        obs=pd.DataFrame({"batch": [batch_name] * n}, index=[f"{prefix}_{i}" for i in range(n)]),
        var=pd.DataFrame(index=genes),
    )


def fit_ldvae_scvi(
    X_ref_lin: Any, X_held_tr_lin: Any, Xq_lin: Any, Xq_log: np.ndarray, genes: np.ndarray,
    X_ctrl_eval_lin: Any | None = None, X_held_ev_lin: Any | None = None,
    n_latent: int = 9, max_epochs: int = 80, seed: int = 42,
) -> dict[str, Any]:
    """Auxiliary cross-paradigm LinearSCVI (LDVAE) reference baseline (operates on rounded expm1 pseudo-counts when raw UMI absent)."""
    try:
        import scvi
    except ImportError as exc:
        raise ImportError("Optional package 'scvi-tools' is required for LDVAE baseline.") from exc

    t0 = time.perf_counter()
    scvi.settings.seed = seed
    ad_ref = _make_scvi_anndata(X_ref_lin, "ref", genes, "r")
    ad_tr = _make_scvi_anndata(X_held_tr_lin, "ref", genes, "tr")
    ad_q = _make_scvi_anndata(Xq_lin, "query", genes, "q")
    bs = min(256, max(64, ad_ref.n_obs // 12))

    scvi.model.LinearSCVI.setup_anndata(ad_ref)
    model = scvi.model.LinearSCVI(ad_ref, n_latent=n_latent)
    model.train(max_epochs=max_epochs, early_stopping=False, batch_size=bs, accelerator=_scvi_accelerator(), enable_progress_bar=False)
    Z_tr = model.get_latent_representation(ad_tr)
    Z_q = model.get_latent_representation(ad_q)
    Z_ev = model.get_latent_representation(_make_scvi_anndata(X_ctrl_eval_lin, "ref", genes, "ev")) if X_ctrl_eval_lin is not None else np.zeros((0, n_latent))
    Z_held_ev = model.get_latent_representation(_make_scvi_anndata(X_held_ev_lin, "ref", genes, "hev")) if X_held_ev_lin is not None else np.zeros((0, n_latent))
    W_load = model.get_loadings().values.T
    H_ols, shift_vec = eval_centered_ols_with_shift(Z_tr, Z_q, Xq_log)
    return {
        "C_tr": Z_tr, "C_ev": Z_held_ev, "C_ref": Z_q, "C_new": Z_q, "C_new_ev": Z_ev,
        "shift_vec": shift_vec, "H_raw": W_load, "H_ols": H_ols, "runtime": time.perf_counter() - t0,
    }


def fit_scarches_scvi(
    X_ref_lin: Any, X_held_tr_lin: Any, Xq_lin: Any, Xq_log: np.ndarray, genes: np.ndarray,
    X_ctrl_eval_lin: Any | None = None, X_held_ev_lin: Any | None = None,
    n_latent: int = 10, max_epochs_ref: int = 80, max_epochs_q: int = 60, seed: int = 42,
) -> dict[str, Any]:
    """Auxiliary cross-paradigm scArches-style SCVI reference surgery baseline."""
    try:
        import scvi
    except ImportError as exc:
        raise ImportError("Optional package 'scvi-tools' is required for scArches baseline.") from exc

    t0 = time.perf_counter()
    scvi.settings.seed = seed
    ad_ref = _make_scvi_anndata(X_ref_lin, "ref", genes, "r")
    ad_tr = _make_scvi_anndata(X_held_tr_lin, "ref", genes, "tr")
    ad_q = _make_scvi_anndata(Xq_lin, "query", genes, "q")

    scvi.model.SCVI.setup_anndata(ad_ref, batch_key="batch")
    model_ref = scvi.model.SCVI(
        ad_ref, n_latent=n_latent, encode_covariates=True, deeply_inject_covariates=False,
        use_layer_norm="both", use_batch_norm="none",
    )
    bs_ref = min(256, max(64, ad_ref.n_obs // 12))
    bs_q = min(256, max(64, ad_q.n_obs // 12))
    accel = _scvi_accelerator()
    model_ref.train(max_epochs=max_epochs_ref, batch_size=bs_ref, accelerator=accel, enable_progress_bar=False)
    t_ref_build = time.perf_counter() - t0
    t_q0 = time.perf_counter()
    model_q = scvi.model.SCVI.load_query_data(ad_q, model_ref)
    model_q.train(max_epochs=max_epochs_q, batch_size=bs_q, accelerator=accel, enable_progress_bar=False, plan_kwargs={"weight_decay": 0.0})
    Z_q = model_q.get_latent_representation(ad_q)
    t_query_map = time.perf_counter() - t_q0
    Z_tr = model_q.get_latent_representation(ad_tr)
    Z_ev = model_q.get_latent_representation(_make_scvi_anndata(X_ctrl_eval_lin, "ref", genes, "ev")) if X_ctrl_eval_lin is not None else np.zeros((0, n_latent))
    Z_held_ev = model_q.get_latent_representation(_make_scvi_anndata(X_held_ev_lin, "ref", genes, "hev")) if X_held_ev_lin is not None else np.zeros((0, n_latent))
    H_ols, shift_vec = eval_centered_ols_with_shift(Z_tr, Z_q, Xq_log)
    return {
        "C_tr": Z_tr, "C_ev": Z_held_ev, "C_ref": Z_q, "C_new": Z_q, "C_new_ev": Z_ev,
        "shift_vec": shift_vec, "H_raw": H_ols, "H_ols": H_ols, "runtime": time.perf_counter() - t0,
        "t_ref_build_sec": t_ref_build, "t_query_map_sec": t_query_map,
    }


def run_mu_custom(
    Xq: np.ndarray, H_ref: np.ndarray, k_new: int, C_ref0: np.ndarray,
    init_mode: str = "nndsvd", n_iter: int = 120, tol: float = 0.0,
    seed: int = 0, mu_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Configurable Semi-Frozen multiplicative update solver for ablation benchmarks."""
    if k_new <= 0:
        err0 = float(np.linalg.norm(Xq - C_ref0 @ H_ref) ** 2)
        return C_ref0.copy(), np.zeros((Xq.shape[0], 0)), np.zeros((0, Xq.shape[1])), np.zeros((0, Xq.shape[1])), err0, 0

    n, g = Xq.shape
    C_ref = np.maximum(C_ref0.copy(), 1e-8)
    if init_mode == "nndsvd":
        R_q = Xq - C_ref0 @ H_ref
        U, S, Vt = randomized_svd(R_q, n_components=k_new, random_state=seed)
        C_new, H_new = _nndsvd_from_svd_legacy(U, S, Vt, k=k_new)
        C_new = np.maximum(C_new, 1e-8)
        H_new = np.maximum(H_new, 1e-8)
    elif isinstance(init_mode, tuple):
        C_new = np.maximum(init_mode[0].copy(), 1e-6)
        H_new = np.maximum(init_mode[1].copy(), 1e-6)
    else:
        rng = np.random.default_rng(seed)
        sc = np.sqrt(max(float(Xq.mean()), 1e-4) / k_new)
        C_new = rng.uniform(0.01, 1.0, size=(n, k_new)) * sc
        H_new = rng.uniform(0.01, 1.0, size=(k_new, g)) * sc

    eps = 1e-10
    XH_ref = Xq @ H_ref.T
    HH_rr = H_ref @ H_ref.T
    XH_new = Xq @ H_new.T
    HH_rn = H_ref @ H_new.T
    HH_nn = H_new @ H_new.T
    x_sq_norm = float(np.sum(Xq * Xq))
    prev_err = np.inf
    n_iter_used = n_iter
    err = np.nan

    for it in range(1, n_iter + 1):
        C_ref *= XH_ref / (C_ref @ HH_rr + C_new @ HH_rn.T + eps)
        C_new *= XH_new / (C_ref @ HH_rn + C_new @ HH_nn + eps)
        H_new *= (C_new.T @ Xq) / ((C_new.T @ C_ref) @ H_ref + (C_new.T @ C_new) @ H_new + eps)
        XH_new = Xq @ H_new.T
        HH_rn = H_ref @ H_new.T
        HH_nn = H_new @ H_new.T
        if tol > 0.0 and (it % 10 == 0):
            err = _fast_recon_sq_error(x_sq_norm, C_ref, C_new, XH_ref, XH_new, HH_rr, HH_rn, HH_nn)
            if (prev_err - err) / max(prev_err, 1e-12) < tol:
                n_iter_used = it
                break
            prev_err = err

    norms = np.maximum(np.linalg.norm(H_new, axis=1, keepdims=True), 1e-12)
    H_new = H_new / norms
    C_new = C_new * norms.T
    R_0 = Xq - C_ref0 @ H_ref
    if mu_ref is not None:
        R_0 = R_0 - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
    H_signed = safe_ols(C_new, R_0)
    if np.isnan(err):
        err = float(np.sum((Xq - C_ref @ H_ref - C_new @ H_new) ** 2))
    return C_ref, C_new, H_new, H_signed, float(err), int(n_iter_used)


def _cnmf_factorize_worker(args: tuple[str, int, int]) -> None:
    tmpdir, worker_i, total_workers = args
    import cnmf

    cnmf_obj = cnmf.cNMF(output_dir=tmpdir, name="run")
    cnmf_obj.factorize(worker_i=worker_i, total_workers=total_workers)


def run_official_cnmf(
    X_lin: Any, genes: np.ndarray, components: int | list[int],
    n_iter: int = 10, density_threshold: float = 0.1, seed: int = 42,
    max_nmf_iter: int = 400, n_workers: int = 1,
) -> tuple[Any, ...]:
    """Run official cNMF package (lazy import) on single rank k or candidate rank list."""
    try:
        import anndata as ad
        import cnmf
    except ImportError as exc:
        raise ImportError("Optional packages 'cnmf' and 'anndata' are required.") from exc

    single_k = isinstance(components, int)
    ks = [components] if single_k else list(components)
    tmpdir = tempfile.mkdtemp(prefix="calgep_cnmf_")
    try:
        counts_fn = os.path.join(tmpdir, "counts.h5ad")
        genes_fn = os.path.join(tmpdir, "genes.txt")
        adata = ad.AnnData(
            X=sparse.csr_matrix(X_lin),
            obs=pd.DataFrame(index=[f"c_{i}" for i in range(X_lin.shape[0])]),
            var=pd.DataFrame(index=genes),
        )
        adata.write_h5ad(counts_fn)
        with open(genes_fn, "w", encoding="utf-8") as f:
            for g in genes:
                f.write(f"{g}\n")

        t0 = time.perf_counter()
        cnmf_obj = cnmf.cNMF(output_dir=tmpdir, name="run")
        cnmf_obj.prepare(counts_fn=counts_fn, components=ks, n_iter=n_iter, seed=seed, genes_file=genes_fn, max_NMF_iter=max_nmf_iter)
        nw = max(1, min(int(n_workers), len(ks) * n_iter))
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw) as pool:
                list(pool.map(_cnmf_factorize_worker, [(tmpdir, i, nw) for i in range(nw)]))
        else:
            cnmf_obj.factorize(worker_i=0, total_workers=1)
        cnmf_obj.combine()

        if single_k:
            k = ks[0]
            cnmf_obj.consensus(k=k, density_threshold=density_threshold, local_neighborhood_size=0.3, show_clustering=False, build_ref=False, refit_usage=True, close_clustergram_fig=True)
            usage, spectra_scores, spectra_tpm, _ = cnmf_obj.load_results(K=k, density_threshold=density_threshold)
            elapsed = time.perf_counter() - t0
            return (
                np.nan_to_num(usage.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spectra_scores.values.T.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spectra_tpm.values.T.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                elapsed,
            )

        from cnmf.cnmf import load_df_from_npz

        cnmf_obj.k_selection_plot(close_fig=True)
        k_stats = load_df_from_npz(cnmf_obj.paths["k_selection_stats"])
        k_best = int(k_stats.sort_values("silhouette", ascending=False).iloc[0]["k"])
        results = {}
        for k in ks:
            cnmf_obj.consensus(k=k, density_threshold=density_threshold, local_neighborhood_size=0.3, show_clustering=False, build_ref=False, refit_usage=True, close_clustergram_fig=True)
            usage, spectra_scores, spectra_tpm, _ = cnmf_obj.load_results(K=k, density_threshold=density_threshold)
            results[k] = (
                np.nan_to_num(usage.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spectra_scores.values.T.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spectra_tpm.values.T.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0),
            )
        elapsed = time.perf_counter() - t0
        return results, k_best, k_stats.to_dict("records"), elapsed
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def run_calgep_ablation_variant(
    variant: str, Xq: Any, H_ref: np.ndarray, X_ref: Any, C_ref_ref: np.ndarray,
    *, ref_sketch: dict[str, Any] | None = None, ref_donors: Any | None = None,
    alpha: float = 0.01, n_draws: int = 200, k_max: int | None = None, seed: int = 42,
) -> dict[str, Any]:
    """Run one controlled CalGEP design-choice variant for mechanism ablations."""
    t0 = time.perf_counter()
    Xq_dense = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
    if variant == "CalGEP_Full":
        sk = ref_sketch if ref_sketch is not None else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=ref_donors, seed=seed)
        res = fit_calgep(Xq, H_ref, ref_sketch=sk, alpha=alpha, n_draws=n_draws, k_max=k_max, seed=seed)
        res["runtime"] = time.perf_counter() - t0
        return res

    if variant == "Abl1_QueryMeanCenter":
        sk = ref_sketch if ref_sketch is not None else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=ref_donors, seed=seed)
        C0 = fit_nnls_batch(Xq, H_ref)
        mu_q = np.asarray(Xq_dense.mean(axis=0), dtype=np.float64).ravel() - C0.mean(axis=0) @ H_ref
        res = fit_calgep(Xq, H_ref, ref_sketch=sk, ref_mean=mu_q, alpha=alpha, n_draws=n_draws, k_max=k_max, seed=seed)
        res["runtime"] = time.perf_counter() - t0
        return res

    if variant == "Abl2_UniformRefCal":
        sk = (
            ref_sketch
            if (ref_sketch is not None and ref_sketch.get("match_features") is None)
            else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=ref_donors, enable_usage_matching=False, seed=seed)
        )
        res = fit_calgep(Xq, H_ref, ref_sketch=sk, alpha=alpha, n_draws=n_draws, k_max=k_max, seed=seed)
        res["runtime"] = time.perf_counter() - t0
        return res

    if variant == "Abl3_CellLevelNoDonorBlock":
        sk = (
            ref_sketch
            if (ref_sketch is not None and "donor_codes" not in ref_sketch)
            else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=None, seed=seed)
        )
        res = fit_calgep(Xq, H_ref, ref_sketch=sk, alpha=alpha, n_draws=n_draws, k_max=k_max, seed=seed)
        res["runtime"] = time.perf_counter() - t0
        return res

    if variant == "Abl5_UnregularizedHALS":
        sk = ref_sketch if ref_sketch is not None else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=ref_donors, seed=seed)
        res = fit_calgep(Xq, H_ref, ref_sketch=sk, alpha=alpha, n_draws=n_draws, k_max=k_max, ortho_beta=0.0, seed=seed)
        res["runtime"] = time.perf_counter() - t0
        return res

    sk = ref_sketch if ref_sketch is not None else build_reference_sketch(X_ref, H_ref, C_ref=C_ref_ref, ref_donors=ref_donors, seed=seed)
    C0 = fit_nnls_batch(Xq, H_ref)
    match_feat = sk.get("match_features")
    if match_feat is not None:
        w_ab = _compute_usage_match_weights(C0, match_feat, append_l1=bool(sk.get("match_append_l1", True)))
        if int(np.sum(w_ab > 0.0)) < 2:
            w_ab = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
    else:
        w_ab = np.full(sk["n_ref"], 1.0 / sk["n_ref"], dtype=np.float64)
    mu_ab = sketch_mean_vector(sk, w_ab)
    k_eval_max = min(20, H_ref.shape[0], Xq_dense.shape[0] - 1, Xq_dense.shape[1] - 1) if k_max is None else int(k_max)
    op_ab = _make_residual_operator(Xq, C0, H_ref, mu_ab)
    k_new, s_vals, threshold, (U_ab, S_ab, Vt_ab) = spectral_novelty_gate(
        op_ab, ref_sketch=sk, ref_weights=w_ab, k_max=k_eval_max, n_draws=n_draws, alpha=alpha, seed=seed
    )
    if k_new == 0:
        return {
            "k_new": 0, "C_ref": C0,
            "C_new": np.zeros((Xq_dense.shape[0], 0), dtype=np.float64),
            "H_new": np.zeros((0, Xq_dense.shape[1]), dtype=np.float64),
            "H_signed": np.zeros((0, Xq_dense.shape[1]), dtype=np.float64),
            "mu_ref": mu_ab, "singular_values": s_vals, "null_threshold": threshold,
            "n_iter_used": 0, "runtime": time.perf_counter() - t0,
        }

    if variant == "Abl4_TwoStepNoJointHALS":
        # Genuine non-negative 2Step-ResNMF with frozen closed-set C0 (matching Track-1 2Step_ResNMF)
        res_2s = fit_2step_resnmf(Xq_dense, H_ref, k_new=k_new, max_iter=120, seed=seed, mu_ref=mu_ab, C_ref0=C0)
        H_2s = np.asarray(res_2s["H_raw"], dtype=np.float64)
        C_2s = np.asarray(res_2s["C_new"], dtype=np.float64)
        row_nrm = np.linalg.norm(H_2s, axis=1)
        valid_r = row_nrm > 1e-12
        H_2s[valid_r] /= row_nrm[valid_r, None]
        C_2s[:, valid_r] *= row_nrm[None, valid_r]
        return {
            "k_new": k_new, "C_ref": C0, "C_new": C_2s, "H_new": H_2s,
            "H_signed": res_2s["H_ols"], "mu_ref": mu_ab, "singular_values": s_vals,
            "null_threshold": threshold, "n_iter_used": 120, "runtime": time.perf_counter() - t0,
        }

    if variant in ("Abl5_MU_Legacy", "Abl6_MU_Legacy"):
        Cr, Cn, Hn, Hs, _, iters = run_mu_custom(
            Xq_dense, H_ref, k_new, C0, init_mode="nndsvd", n_iter=120, tol=1e-4, seed=seed, mu_ref=mu_ab
        )
        return {
            "k_new": k_new, "C_ref": Cr, "C_new": Cn, "H_new": Hn, "H_signed": Hs,
            "mu_ref": mu_ab, "singular_values": s_vals, "null_threshold": threshold,
            "n_iter_used": iters, "runtime": time.perf_counter() - t0,
        }

    raise ValueError(f"Unknown ablation variant: {variant}")
