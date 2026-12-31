"""Validation helpers, matrix-free residual operators, and exact QR/SVD-reduced NNLS."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from scipy.sparse.linalg import LinearOperator


def _to_dense_2d(
    X: Any,
    name: str,
    *,
    nonneg: bool = False,
    min_rows: int = 1,
    min_cols: int = 1,
) -> np.ndarray:
    """Validate and convert dense or scipy.sparse 2D input to contiguous float64."""
    arr = X.toarray().astype(np.float64, copy=False) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}.")
    if arr.shape[0] < min_rows or arr.shape[1] < min_cols:
        raise ValueError(f"{name} must have shape >= ({min_rows}, {min_cols}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if nonneg:
        min_val = float(arr.min())
        if min_val < -1e-12:
            raise ValueError(f"{name} must be non-negative, got min={min_val:.3e}.")
        if min_val < 0.0:
            arr = np.maximum(arr, 0.0)
    return np.ascontiguousarray(arr)


def _validate_query_matrix(
    X: Any,
    name: str,
    *,
    nonneg: bool = True,
    min_rows: int = 1,
    min_cols: int = 1,
) -> np.ndarray | sparse.csr_matrix:
    """Validate 2D matrix while preserving scipy.sparse CSR to avoid dense N_q x G allocation."""
    if sparse.issparse(X):
        mat = X.tocsr()
        if mat.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape {mat.shape}.")
        if mat.shape[0] < min_rows or mat.shape[1] < min_cols:
            raise ValueError(f"{name} must have shape >= ({min_rows}, {min_cols}), got {mat.shape}.")
        if mat.nnz > 0:
            if not np.all(np.isfinite(mat.data)):
                raise ValueError(f"{name} contains NaN or Inf values.")
            if nonneg:
                min_val = float(mat.data.min())
                if min_val < -1e-12:
                    raise ValueError(f"{name} must be non-negative, got min={min_val:.3e}.")
                if min_val < 0.0:
                    mat = mat.copy()
                    mat.data = np.maximum(mat.data, 0.0)
        return mat
    return _to_dense_2d(X, name, nonneg=nonneg, min_rows=min_rows, min_cols=min_cols)


def _make_residual_operator(
    X_mat: np.ndarray | sparse.csr_matrix,
    C_ref: np.ndarray,
    H_ref: np.ndarray,
    mu_vec: np.ndarray,
) -> LinearOperator:
    """Zero-copy LinearOperator for R_0 = X - C_ref @ H_ref - 1 @ mu_vec^T."""
    n_q, g = X_mat.shape
    mu_col = np.asarray(mu_vec, dtype=np.float64).ravel()

    def _matmat(V: np.ndarray) -> np.ndarray:
        V64 = np.asarray(V, dtype=np.float64)
        return np.asarray(X_mat @ V64, dtype=np.float64) - C_ref @ (H_ref @ V64) - (mu_col @ V64)

    def _rmatmat(U: np.ndarray) -> np.ndarray:
        U64 = np.asarray(U, dtype=np.float64)
        return (
            np.asarray(X_mat.T @ U64, dtype=np.float64)
            - H_ref.T @ (C_ref.T @ U64)
            - mu_col[:, None] * U64.sum(axis=0, keepdims=True)
        )

    return LinearOperator(
        shape=(n_q, g),
        matvec=lambda v: _matmat(v[:, None]).ravel(),
        rmatvec=lambda u: _rmatmat(u[:, None]).ravel(),
        matmat=_matmat,
        rmatmat=_rmatmat,
        dtype=np.float64,
    )


def _rsvd_operator(
    op: LinearOperator,
    n_components: int,
    n_iter: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrix-free Halko-Martinsson-Tropp randomized SVD with deterministic sign convention."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = op.shape
    n_over = min(n_components + 10, min(n_rows, n_cols))
    Q, _ = np.linalg.qr(op.matmat(rng.standard_normal((n_cols, n_over))), mode="reduced")
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(op.rmatmat(Q), mode="reduced")
        Q, _ = np.linalg.qr(op.matmat(Z), mode="reduced")
    Ub, S, Vt = np.linalg.svd(op.rmatmat(Q).T, full_matrices=False)
    U = Q @ Ub
    max_rows = np.argmax(np.abs(U[:, :n_components]), axis=0)
    signs = np.sign(U[max_rows, np.arange(n_components)])
    signs[signs == 0.0] = 1.0
    return U[:, :n_components] * signs, S[:n_components], Vt[:n_components, :] * signs[:, None]


def fit_nnls_batch(X: Any, H: Any) -> np.ndarray:
    """Solve exact row-wise closed-set NNLS ``min_{C >= 0} ||X - C H||_F^2`` without ridge jitter.

    Reduces each cell's ``G``-dimensional regression to a ``K``-dimensional active-set problem via
    thin QR factorization of ``H^T``, verifying conditioning from the exact singular values of the
    ``K x K`` factor ``R`` and falling back cleanly to thin SVD when ``H`` is ill-conditioned or
    rank-deficient.

    Parameters
    ----------
    X : ndarray or scipy.sparse.spmatrix, shape (N, G)
        Non-negative expression matrix.
    H : ndarray, shape (K, G)
        Non-negative dictionary matrix.

    Returns
    -------
    C : ndarray, shape (N, K)
        Exact non-negative least squares usage matrix.
    """
    X_mat = _validate_query_matrix(X, "X", nonneg=True)
    H_arr = _to_dense_2d(H, "H", nonneg=True)
    if X_mat.shape[1] != H_arr.shape[1]:
        raise ValueError(f"Gene dimension mismatch: X has {X_mat.shape[1]} genes, H has {H_arr.shape[1]}.")
    n, g = X_mat.shape
    k = H_arr.shape[0]
    C = np.zeros((n, k), dtype=np.float64)

    use_svd = k > g
    if not use_svd:
        Q, R = np.linalg.qr(H_arr.T, mode="reduced")
        # Exact singular-value condition check on K x K factor R (sigma(R) == sigma(H) identically)
        s_r = np.linalg.svd(R, compute_uv=False)
        s_max = float(s_r[0]) if s_r.size > 0 else 0.0
        if s_max <= 1e-15:
            return C
        if float(s_r[-1]) <= 1e-10 * s_max:
            use_svd = True

    if not use_svd:
        Z = np.asarray(X_mat @ Q, dtype=np.float64)
        for i in range(n):
            C[i], _ = nnls(R, Z[i])
        return C

    V_s, s_vals, Ut_s = np.linalg.svd(H_arr.T, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if s_max <= 1e-15:
        return C
    keep = s_vals > 1e-12 * s_max
    V_r = V_s[:, keep]
    A_r = s_vals[keep, None] * Ut_s[keep, :]
    Z = np.asarray(X_mat @ V_r, dtype=np.float64)
    for i in range(n):
        C[i], _ = nnls(A_r, Z[i])
    return C
