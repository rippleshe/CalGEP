"""Spectral-normalized orthogonal-anchored cone HALS solver and Stage-1 signed residual readout."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _nndsvd_from_svd(U: np.ndarray, S: np.ndarray, Vt: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic NNDSVD initialization of non-negative (C_new, H_new) with unit-norm H_new rows."""
    n, g = U.shape[0], Vt.shape[1]
    C = np.zeros((n, k), dtype=np.float64)
    H = np.zeros((k, g), dtype=np.float64)
    for j in range(k):
        u_j, v_j = U[:, j], Vt[j, :]
        u_p, u_n = np.maximum(u_j, 0.0), np.maximum(-u_j, 0.0)
        v_p, v_n = np.maximum(v_j, 0.0), np.maximum(-v_j, 0.0)
        vp_nrm, vn_nrm = float(np.linalg.norm(v_p)), float(np.linalg.norm(v_n))
        mp, mn = float(np.linalg.norm(u_p)) * vp_nrm, float(np.linalg.norm(u_n)) * vn_nrm
        if mp >= mn and mp > 1e-12:
            H[j], C[:, j] = v_p / vp_nrm, u_p * (S[j] * vp_nrm)
        elif mn > 1e-12:
            H[j], C[:, j] = v_n / vn_nrm, u_n * (S[j] * vn_nrm)
        else:
            v_abs = np.abs(v_j)
            va_nrm = float(np.linalg.norm(v_abs))
            if va_nrm > 1e-12:
                H[j], C[:, j] = v_abs / va_nrm, np.abs(u_j) * (S[j] * va_nrm)
    return C, H


def _spectral_norm_ref(H_ref: np.ndarray) -> np.ndarray:
    """Canonical spectral-normalized reference operator H_bar = H_ref_unit / ||H_ref_unit||_2 (||H_bar||_2 == 1)."""
    H_u = H_ref / np.maximum(np.linalg.norm(H_ref, axis=1, keepdims=True), 1e-12)
    s_top = float(np.sqrt(max(float(np.linalg.eigvalsh(H_u @ H_u.T)[-1]), 1e-12)))
    return H_u / s_top


def compute_novelty_score(C_new: np.ndarray, H_new: np.ndarray) -> np.ndarray:
    """Compute mixing-invariant per-cell novel signal norm a_i = ||(U W)_{i,:}||_2 via O(L^2) Gram.

    Strictly invariant under every invertible mixing (U, W) -> (U B^{-1}, B W), including all L >= 2
    non-negative mixings admissible under Theorem 2B; reduces identically to U_{i,1} when L = 1 and ||w_1||_2 = 1.
    """
    U = np.asarray(C_new, dtype=np.float64)
    W = np.asarray(H_new, dtype=np.float64)
    if U.ndim != 2 or W.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got C_new={U.shape}, H_new={W.shape}.")
    if U.shape[1] != W.shape[0]:
        raise ValueError(f"Rank mismatch: C_new has {U.shape[1]} columns, H_new has {W.shape[0]} rows.")
    if U.shape[1] == 0:
        return np.zeros(U.shape[0], dtype=np.float64)
    G_w = W @ W.T
    return np.sqrt(np.maximum(np.sum((U @ G_w) * U, axis=1), 0.0))


def compute_relative_novelty_score(
    X_mat: np.ndarray | sparse.spmatrix,
    C_new: np.ndarray,
    H_new: np.ndarray,
) -> np.ndarray:
    """Compute mixing-invariant relative novel norm ||(U W)_{i,:}||_2 / ||x_i||_2 without dense N x G expansion."""
    a = compute_novelty_score(C_new, H_new)
    if a.size == 0 or not np.any(a > 0.0):
        return a
    x_sq = (
        np.asarray(X_mat.power(2).sum(axis=1), dtype=np.float64).ravel()
        if sparse.issparse(X_mat)
        else np.sum(np.asarray(X_mat, dtype=np.float64) ** 2, axis=1)
    )
    return a / np.maximum(np.sqrt(np.maximum(x_sq, 0.0)), 1e-12)


def _fast_recon_sq_error(
    x_sq_norm: float,
    C_ref: np.ndarray,
    C_new: np.ndarray,
    XH_ref: np.ndarray,
    XH_new: np.ndarray,
    HH_rr: np.ndarray,
    HH_rn: np.ndarray,
    HH_nn: np.ndarray,
) -> float:
    """Compute ||X_q - C_ref H_ref - C_new H_new||_F^2 via O(K^2) Gram traces."""
    cross = -2.0 * (float(np.sum(C_ref * XH_ref)) + float(np.sum(C_new * XH_new)))
    quad = (
        float(np.sum((C_ref.T @ C_ref) * HH_rr))
        + 2.0 * float(np.sum((C_ref.T @ C_new) * HH_rn))
        + float(np.sum((C_new.T @ C_new) * HH_nn))
    )
    return max(x_sq_norm + cross + quad, 0.0)


def _fast_anchored_obj(
    x_sq_norm: float,
    C_ref: np.ndarray,
    C_new: np.ndarray,
    XH_ref: np.ndarray,
    XH_new: np.ndarray,
    HH_rr: np.ndarray,
    HH_rn: np.ndarray,
    HH_nn: np.ndarray,
    ortho_beta: float,
    H_bar_Hn: np.ndarray | None = None,
) -> float:
    """Compute exact 2*J = ||X - C_ref H_ref - C_new H_new||_F^2 + beta * sum_m ||c_m||^2 ||H_bar h_m||^2."""
    err = _fast_recon_sq_error(x_sq_norm, C_ref, C_new, XH_ref, XH_new, HH_rr, HH_rn, HH_nn)
    if ortho_beta <= 0.0 or C_new.shape[1] == 0:
        return err
    ov = HH_rn if H_bar_Hn is None else H_bar_Hn
    return err + ortho_beta * float(np.dot(np.sum(C_new * C_new, axis=0), np.sum(ov * ov, axis=0)))


def _run_anchored_cone_hals(
    X_mat: np.ndarray | sparse.csr_matrix,
    H_arr: np.ndarray,
    C_ref0: np.ndarray,
    mu: np.ndarray,
    U: np.ndarray,
    S: np.ndarray,
    Vt: np.ndarray,
    k_new: int,
    *,
    ortho_beta: float = 1.0,
    n_iter: int = 35,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Spectral-normalized orthogonal-anchored cone HALS (canonical L_h = 2) + Stage-1 R_0 signed OLS."""
    k_ref = H_arr.shape[0]
    C_new, H_new = _nndsvd_from_svd(U, S, Vt, k=k_new)
    C_ref = C_ref0.copy()
    k_tot = k_ref + k_new

    XH_ref = np.asarray(X_mat @ H_arr.T, dtype=np.float64)
    HH_rr = H_arr @ H_arr.T
    XH_new = np.asarray(X_mat @ H_new.T, dtype=np.float64)
    HH_rn = H_arr @ H_new.T
    HH_nn = H_new @ H_new.T
    x_sq_norm = (
        float(np.dot(X_mat.data.astype(np.float64), X_mat.data.astype(np.float64)))
        if sparse.issparse(X_mat)
        else float(np.sum(X_mat * X_mat))
    )

    H_bar = _spectral_norm_ref(H_arr) if ortho_beta > 0.0 else H_arr
    lip_h = 1.0 + ortho_beta  # Exact Lipschitz constant since ||H_bar||_2 == 1.0 (L_h = 2 at canonical unit weight)
    Hb_Hn = (H_bar @ H_new.T) if ortho_beta > 0.0 else HH_rn

    prev_err = np.inf
    n_iter_used = n_iter
    for it in range(1, n_iter + 1):
        G_H = np.block([[HH_rr, HH_rn], [HH_rn.T, HH_nn]])
        if ortho_beta > 0.0:
            h_ov_sq = np.sum(Hb_Hn * Hb_Hn, axis=0)
            for m in range(k_new):
                G_H[k_ref + m, k_ref + m] += ortho_beta * float(h_ov_sq[m])
        XH = np.hstack([XH_ref, XH_new])
        C_all = np.hstack([C_ref, C_new])
        for k_col in range(k_tot):
            diag_k = float(G_H[k_col, k_col])
            if diag_k > 1e-12:
                grad_k = XH[:, k_col] - (C_all @ G_H[:, k_col] - C_all[:, k_col] * diag_k)
                C_all[:, k_col] = np.maximum(0.0, grad_k / diag_k)
        C_ref, C_new = C_all[:, :k_ref], C_all[:, k_ref:]

        CX = np.asarray((X_mat.T @ C_new).T, dtype=np.float64)
        CC_nr = C_new.T @ C_ref
        CC_nn = C_new.T @ C_new
        CR_H = CC_nr @ H_arr
        for m in range(k_new):
            d_m = float(CC_nn[m, m])
            if d_m > 1e-12:
                target_m = (CX[m] - CR_H[m] - (CC_nn[m] @ H_new - d_m * H_new[m])) / d_m
                if ortho_beta > 0.0:
                    h_m = H_new[m]
                    grad_m = h_m + ortho_beta * ((h_m @ H_bar.T) @ H_bar) - target_m
                    h_m = np.maximum(0.0, h_m - grad_m / lip_h)
                else:
                    h_m = np.maximum(0.0, target_m)
                nrm = float(np.linalg.norm(h_m))
                if nrm > 1e-12:
                    H_new[m] = h_m / nrm
                    C_new[:, m] *= nrm
                    CC_nn[:, m] *= nrm
                    CC_nn[m, :] *= nrm
                    CC_nr[m, :] *= nrm
                    CR_H[m] *= nrm
                    CX[m] *= nrm
                else:
                    # Finite-precision degeneracy guard (||w_m^+||_2 <= 1e-12): zero tiny component to avoid division-by-zero overflow
                    H_new[m] = 0.0
                    C_new[:, m] = 0.0
                    CC_nn[:, m] = 0.0
                    CC_nn[m, :] = 0.0
                    CC_nr[m, :] = 0.0
                    CR_H[m] = 0.0
                    CX[m] = 0.0

        XH_new = np.asarray(X_mat @ H_new.T, dtype=np.float64)
        HH_rn = H_arr @ H_new.T
        HH_nn = H_new @ H_new.T
        Hb_Hn = (H_bar @ H_new.T) if ortho_beta > 0.0 else HH_rn

        if tol > 0.0 and (it % 5 == 0):
            err = _fast_anchored_obj(x_sq_norm, C_ref, C_new, XH_ref, XH_new, HH_rr, HH_rn, HH_nn, ortho_beta, Hb_Hn)
            if it >= 10 and (prev_err - err) / max(prev_err, 1e-12) < tol:
                n_iter_used = it
                break
            prev_err = err

    CtC = C_new.T @ C_new + 1e-8 * np.eye(k_new, dtype=np.float64)
    CtR = (
        np.asarray((X_mat.T @ C_new).T, dtype=np.float64)
        - C_new.sum(axis=0)[:, None] * mu[None, :]
        - (C_new.T @ C_ref0) @ H_arr
    )
    H_signed = np.linalg.solve(CtC, CtR)
    return C_ref, C_new, H_new, H_signed, n_iter_used
