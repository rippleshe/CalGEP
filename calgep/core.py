"""CalGEP: Calibrated Open-Set Gene Program Detection and Coordinate Recovery.

Top-level orchestrator combining:
1. Stage 1 (`calgep.nnls`): Exact thin-QR/SVD closed-set NNLS (zero ridge jitter) and matrix-free residual operator.
2. Stage 2 (`calgep.sketch`, `calgep.gate`): Ionides-truncated k-NN usage-matched, BBP-shrunk ReferenceSketch & RefCal-Gate.
3. Stage 3 (`calgep.solver`): Spectral-normalized orthogonal-anchored cone HALS (canonical beta=1, L_h=2) + signed OLS readout.
"""

from __future__ import annotations

import time
import warnings
from typing import Any
import numpy as np
from scipy import sparse

from calgep.gate import (
    _anova_donor_shrinkage_factors,
    _bbp_quadrature,
    _donor_block_null_s1,
    _multinomial_null_s1,
    spectral_novelty_gate,
)
from calgep.nnls import (
    _make_residual_operator,
    _rsvd_operator,
    _to_dense_2d,
    _validate_query_matrix,
    fit_nnls_batch,
)
from calgep.sketch import (
    _bbp_oos_shrink_factors,
    _compute_usage_match_weights,
    build_reference_sketch,
    sketch_mean_vector,
)
from calgep.solver import (
    _fast_anchored_obj,
    _fast_recon_sq_error,
    _nndsvd_from_svd,
    _run_anchored_cone_hals,
    _spectral_norm_ref,
    compute_novelty_score,
    compute_relative_novelty_score,
)


def fit_calgep(
    X_query: Any,
    H_ref: Any,
    *,
    ref_sketch: dict[str, Any] | None = None,
    R_ref: Any | None = None,
    C_ref_ref: Any | None = None,
    ref_donors: Any | None = None,
    query_donors: Any | None = None,
    ref_mean: Any | None = None,
    exact_ref_mean: bool = False,
    allow_perm_fallback: bool = False,
    k_max: int | None = None,
    n_draws: int = 200,
    alpha: float = 0.01,
    n_neighbors: int = 15,
    ortho_beta: float = 1.0,
    n_iter: int = 35,
    tol: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Map a non-negative log-normalized scRNA-seq query onto a frozen reference dictionary.

    Executes three matrix-free CPU stages:
    1. Exact closed-set NNLS projection onto frozen ``H_ref`` (thin-QR with SVD fallback).
    2. Empirical reference-residual spectral calibration (usage-matched BBP-shrunk Multinomial-Gram
       or split-subspace ANOVA donor-block resampling) to estimate novel program rank ``k_new``.
    3. Monotonic anchor-constrained cone HALS recovery (when ``k_new > 0``) to repair leaked
       reference usages ``C_ref`` and isolate novel programs ``(C_new, H_new)``, followed by
       post-hoc signed OLS readout ``H_signed`` on Stage-1 reference-centered residuals.

    Parameters
    ----------
    X_query : ndarray or scipy.sparse.spmatrix, shape (N, G)
        Non-negative log-normalized query expression matrix (e.g., ``log1p(CP10K)``).
    H_ref : ndarray, shape (K, G)
        Frozen non-negative reference dictionary with unit-L2 normalized rows.
    ref_sketch : dict, optional
        Precomputed compact reference residual summary from :func:`build_reference_sketch`.
    R_ref : ndarray, optional
        Full reference residual matrix (used to construct a sketch on the fly if ``ref_sketch``
        is omitted, or to compute the exact matched mean when ``exact_ref_mean=True``).
    C_ref_ref : ndarray, optional
        Reference usages paired with ``R_ref`` for usage-matched k-NN weighting.
    ref_donors : array-like, optional
        Donor labels for reference cells when building a sketch from ``R_ref``.
    query_donors : array-like, optional
        Donor labels of length ``N`` for multi-donor query block calibration.
    ref_mean : ndarray, optional
        Explicit reference residual mean vector of length ``G``.
    exact_ref_mean : bool, default=False
        If True and ``R_ref`` is supplied alongside ``ref_sketch``, compute exact ``R_ref^T pi``
        instead of the rank-r projected mean.
    allow_perm_fallback : bool, default=False
        Allow Horn's parallel analysis permutation fallback when neither ``ref_sketch`` nor
        ``R_ref`` is provided (not recommended for real scRNA-seq tissues).
    k_max : int, optional
        Maximum candidate novel rank evaluated by randomized SVD (default ``min(20, N-1, G-1)``).
    n_draws : int, default=200
        Number of empirical bootstrap replicates for spectral calibration.
    alpha : float, default=0.01
        Nominal empirical gate significance level in ``(0, 1)``.
    n_neighbors : int, default=15
        Number of nearest neighbors for truncated k-NN usage-matching weights.
    ortho_beta : float, default=1.0
        Canonical overlap penalty weight on spectrally normalized ``H_bar``.
    n_iter : int, default=35
        Maximum alternating cone HALS iterations.
    tol : float, default=1e-4
        Relative objective tolerance checked every 5 iterations starting at iteration 10.
    seed : int, default=0
        Random seed for deterministic SVD and bootstrap draws.

    Returns
    -------
    dict
        Result dictionary containing ``k_new``, ``C_ref`` (N, K), ``C_new`` (N, k_new),
        ``H_new`` (k_new, G), ``H_signed`` (k_new, G), mixing-invariant ``novelty_score`` (N,),
        ``mu_ref`` (G,), ``mu_source``, ``singular_values``, ``null_threshold``, ``n_iter_used``,
        and per-stage ``timings``.
    """
    X_mat = _validate_query_matrix(X_query, "X_query", nonneg=True, min_rows=2, min_cols=2)
    H_arr = _to_dense_2d(H_ref, "H_ref", nonneg=True, min_rows=1, min_cols=2)
    n_q, g = X_mat.shape
    k_ref = H_arr.shape[0]
    if g != H_arr.shape[1]:
        raise ValueError(f"Gene dimension mismatch: X_query has {g}, H_ref has {H_arr.shape[1]}.")
    h_norms = np.linalg.norm(H_arr, axis=1)
    if np.max(np.abs(h_norms - 1.0)) > 1e-3:
        warnings.warn(
            "H_ref rows are not unit-L2 normalized; CalGEP assumes unit-L2 reference rows for canonical beta scaling.",
            UserWarning,
            stacklevel=2,
        )
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter}.")
    if tol < 0.0 or not np.isfinite(tol):
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")
    if ortho_beta < 0.0 or not np.isfinite(ortho_beta):
        raise ValueError(f"ortho_beta must be finite and >= 0, got {ortho_beta}.")
    if n_neighbors < 1:
        raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}.")
    if query_donors is not None and np.asarray(query_donors).ravel().shape[0] != n_q:
        raise ValueError("query_donors length does not match X_query row count.")

    R_ref_arr = None
    if ref_sketch is None and R_ref is not None:
        R_ref_arr = _to_dense_2d(R_ref, "R_ref", nonneg=False, min_rows=2, min_cols=2)
        if R_ref_arr.shape[1] != g:
            raise ValueError(f"Gene mismatch: X_query has {g}, R_ref has {R_ref_arr.shape[1]}.")
        ref_sketch = build_reference_sketch(R_ref=R_ref_arr, C_ref=C_ref_ref, ref_donors=ref_donors, seed=seed)
    elif ref_sketch is not None and int(ref_sketch["n_genes"]) != g:
        raise ValueError(f"Gene mismatch: X_query has {g}, ref_sketch has {ref_sketch['n_genes']}.")
    elif exact_ref_mean and R_ref is not None:
        R_ref_arr = _to_dense_2d(R_ref, "R_ref", nonneg=False, min_rows=2, min_cols=2)
        if R_ref_arr.shape[1] != g or R_ref_arr.shape[0] != int(ref_sketch["n_ref"]):
            raise ValueError("R_ref shape does not match ref_sketch for exact_ref_mean=True.")

    t_start = time.perf_counter()
    C_ref0 = fit_nnls_batch(X_mat, H_arr)
    t_nnls = time.perf_counter() - t_start

    t_knn0 = time.perf_counter()
    ref_weights = None
    if ref_sketch is not None:
        n_ref = int(ref_sketch["n_ref"])
        match_feat = ref_sketch.get("match_features")
        if match_feat is not None:
            ref_weights = _compute_usage_match_weights(
                C_ref0,
                match_feat,
                n_neighbors=int(n_neighbors),
                append_l1=bool(ref_sketch.get("match_append_l1", True)),
                knn_cache=ref_sketch.get("knn_cache"),
            )
            if int(np.sum(ref_weights > 0.0)) < 2:
                ref_weights = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)
        else:
            ref_weights = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)
    t_knn = time.perf_counter() - t_knn0

    t_gate0 = time.perf_counter()
    if ref_mean is not None:
        mu_ref_vec = np.asarray(ref_mean, dtype=np.float64).ravel()
        if mu_ref_vec.shape[0] != g or not np.all(np.isfinite(mu_ref_vec)):
            raise ValueError(f"ref_mean must be a finite 1D vector of length {g}.")
        mu_source = "explicit"
    elif exact_ref_mean and R_ref_arr is not None and ref_weights is not None:
        mu_ref_vec = np.asarray(ref_weights @ R_ref_arr, dtype=np.float64).ravel()
        mu_source = "exact_R_ref"
    elif ref_sketch is not None:
        mu_ref_vec = sketch_mean_vector(ref_sketch, ref_weights)
        mu_source = "sketch_rank_r"
    else:
        mu_ref_vec = np.asarray(X_mat.mean(axis=0), dtype=np.float64).ravel() - C_ref0.mean(axis=0) @ H_arr
        mu_source = "query_fallback"

    k_eval_max = min(20, n_q - 1, g - 1) if k_max is None else int(k_max)
    if k_eval_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_eval_max}.")

    if ref_sketch is not None:
        R_for_gate: Any = _make_residual_operator(X_mat, C_ref0, H_arr, mu_ref_vec)
    else:
        X_d = X_mat.toarray().astype(np.float64, copy=False) if sparse.issparse(X_mat) else X_mat
        R_for_gate = (X_d - C_ref0 @ H_arr) - mu_ref_vec[None, :]

    k_new, s_vals, threshold, (U, S, Vt) = spectral_novelty_gate(
        R_for_gate,
        ref_sketch=ref_sketch,
        ref_weights=ref_weights,
        query_donors=query_donors,
        allow_perm_fallback=allow_perm_fallback,
        k_max=k_eval_max,
        n_draws=n_draws,
        alpha=alpha,
        seed=seed,
    )
    t_gate = time.perf_counter() - t_gate0

    if k_new == 0:
        t_tot = time.perf_counter() - t_start
        return {
            "k_new": 0,
            "C_ref": C_ref0,
            "C_new": np.zeros((n_q, 0), dtype=np.float64),
            "H_new": np.zeros((0, g), dtype=np.float64),
            "H_signed": np.zeros((0, g), dtype=np.float64),
            "novelty_score": np.zeros(n_q, dtype=np.float64),
            "mu_ref": mu_ref_vec,
            "mu_source": mu_source,
            "singular_values": s_vals,
            "null_threshold": threshold,
            "n_iter_used": 0,
            "timings": {
                "stage1_nnls_sec": t_nnls,
                "stage2_knn_sec": t_knn,
                "stage2_gate_rsvd_sec": t_gate,
                "stage3_hals_sec": 0.0,
                "total_sec": t_tot,
            },
        }

    t_hals0 = time.perf_counter()
    C_ref, C_new, H_new, H_signed, n_iter_used = _run_anchored_cone_hals(
        X_mat, H_arr, C_ref0, mu_ref_vec, U, S, Vt, k_new, ortho_beta=ortho_beta, n_iter=n_iter, tol=tol
    )
    t_hals = time.perf_counter() - t_hals0
    t_tot = time.perf_counter() - t_start
    return {
        "k_new": k_new,
        "C_ref": C_ref,
        "C_new": C_new,
        "H_new": H_new,
        "H_signed": H_signed,
        "novelty_score": compute_novelty_score(C_new, H_new),
        "mu_ref": mu_ref_vec,
        "mu_source": mu_source,
        "singular_values": s_vals,
        "null_threshold": threshold,
        "n_iter_used": n_iter_used,
        "timings": {
            "stage1_nnls_sec": t_nnls,
            "stage2_knn_sec": t_knn,
            "stage2_gate_rsvd_sec": t_gate,
            "stage3_hals_sec": t_hals,
            "total_sec": t_tot,
        },
    }


__all__ = [
    "fit_nnls_batch",
    "build_reference_sketch",
    "sketch_mean_vector",
    "spectral_novelty_gate",
    "compute_novelty_score",
    "compute_relative_novelty_score",
    "fit_calgep",
    "_to_dense_2d",
    "_validate_query_matrix",
    "_make_residual_operator",
    "_rsvd_operator",
    "_bbp_oos_shrink_factors",
    "_compute_usage_match_weights",
    "_anova_donor_shrinkage_factors",
    "_bbp_quadrature",
    "_multinomial_null_s1",
    "_donor_block_null_s1",
    "_nndsvd_from_svd",
    "_spectral_norm_ref",
    "_fast_recon_sq_error",
    "_fast_anchored_obj",
    "_run_anchored_cone_hals",
]
