"""Compact raw-count-free ReferenceSketch with truncated k-NN importance weighting and BBP shrinkage."""

from __future__ import annotations

from typing import Any
import warnings
import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from calgep.nnls import (
    _make_residual_operator,
    _rsvd_operator,
    _to_dense_2d,
    _validate_query_matrix,
    fit_nnls_batch,
)


def _bbp_oos_shrink_factors(
    Z_global: np.ndarray,
    cell_perp_sq: np.ndarray,
    n_ref: int,
    n_genes: int,
) -> np.ndarray:
    """Asymptotic Benaych-Georges & Nadakuditi (2012) rectangular BBP-inspired singular-value shrinkage.

    Reduces finite-sample right-subspace overfitting in Z_global = U_r S_r when G >> N_ref under an isotropic
    orthogonal-complement approximation with zero tuning parameters.
    """
    r = Z_global.shape[1]
    if r == 0 or n_genes <= r:
        return np.ones(r, dtype=np.float64)
    s_sq = np.sum(Z_global * Z_global, axis=0)
    dof_fac = max(1.0 - float(r) / float(n_ref), 0.1)
    e_perp_oos = float(np.mean(cell_perp_sq)) / dof_fac
    tau2 = e_perp_oos / float(n_genes - r)
    if tau2 <= 0.0:
        return np.ones(r, dtype=np.float64)

    n_f, g_f = float(n_ref), float(n_genes)
    bulk_edge_sq = tau2 * (np.sqrt(n_f) + np.sqrt(g_f)) ** 2
    shrink = np.ones(r, dtype=np.float64)
    for j in range(r):
        sj2 = float(s_sq[j])
        if sj2 <= 1e-12:
            shrink[j] = 0.0
        elif sj2 <= bulk_edge_sq:
            shrink[j] = float(np.sqrt(min(1.0, (n_f * tau2) / sj2)))
        else:
            b_term = sj2 - (n_f + g_f) * tau2
            disc = max(b_term * b_term - 4.0 * n_f * g_f * (tau2 * tau2), 0.0)
            th2 = 0.5 * (b_term + np.sqrt(disc))
            c_right_sq = max(th2 * th2 - n_f * g_f * tau2 * tau2, 0.0) / max(th2 * (th2 + g_f * tau2), 1e-12)
            oos_sj2 = th2 * c_right_sq + n_f * tau2
            shrink[j] = float(np.sqrt(min(1.0, max(oos_sj2, 0.0) / sj2)))
    return shrink


def _fit_knn_match_cache(
    F_ref: np.ndarray,
    n_neighbors: int = 15,
    append_l1: bool = True,
) -> dict[str, Any]:
    """Precompute reference standardization, k-NN index, and self-inclusive reference in-degree offline."""
    Fr = _to_dense_2d(F_ref, "F_ref", nonneg=False)
    n_ref = Fr.shape[0]
    Fr_a = np.column_stack([Fr, np.abs(Fr).sum(axis=1)]) if append_l1 else Fr
    mu = Fr_a.mean(axis=0, keepdims=True)
    sd = Fr_a.std(axis=0, keepdims=True) + 1e-8
    Fr_s = (Fr_a - mu) / sd
    k_use = min(max(1, int(n_neighbors)), n_ref)
    nn = NearestNeighbors(n_neighbors=k_use, algorithm="auto").fit(Fr_s)
    _, r_nbrs = nn.kneighbors(Fr_s)
    in_deg = np.maximum(np.bincount(r_nbrs.ravel(), minlength=n_ref).astype(np.float64), 1.0)
    return {
        "n_neighbors": int(k_use),
        "append_l1": bool(append_l1),
        "mu": mu,
        "sd": sd,
        "nn": nn,
        "in_deg": in_deg,
    }


def _compute_usage_match_weights(
    F_query: np.ndarray,
    F_ref: np.ndarray,
    n_neighbors: int = 15,
    append_l1: bool = True,
    ref_in_degree: np.ndarray | None = None,
    knn_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute Ionides (2008) sqrt(N_0)-truncated self-inclusive k-NN density-ratio weights.

    Dimensionless density ratio:
        rho_i = (N_0 / N) * (d_{q->r}(i) / d_{r->r}(i)),   tilde{rho}_i = min(rho_i, sqrt(N_0)),   pi_i = tilde{rho}_i / sum_j tilde{rho}_j.
    When Q = R (self-copy), rho_i = 1 <= sqrt(N_0) identically so pi_i = 1 / N_0 to machine precision.
    When an out-of-support unseen lineage funnels onto isolated boundary reference cells (d_{r->r}(i) = 1),
    canonical sqrt(N_0) truncation prevents infinite-variance importance-weight collapse without extra hyperparameters.
    """
    Fq = _to_dense_2d(F_query, "F_query", nonneg=False)
    Fr = _to_dense_2d(F_ref, "F_ref", nonneg=False)
    if Fq.shape[1] != Fr.shape[1]:
        raise ValueError(f"Coordinate dimension mismatch: query {Fq.shape[1]} vs ref {Fr.shape[1]}.")
    n_q = Fq.shape[0]
    n_ref = Fr.shape[0]
    k_use = min(max(1, int(n_neighbors)), n_ref)

    if (
        knn_cache is not None
        and int(knn_cache.get("n_neighbors", -1)) == k_use
        and bool(knn_cache.get("append_l1", None)) == bool(append_l1)
        and knn_cache.get("in_deg") is not None
        and len(knn_cache["in_deg"]) == n_ref
    ):
        mu = knn_cache["mu"]
        sd = knn_cache["sd"]
        nn = knn_cache["nn"]
        in_deg = knn_cache["in_deg"]
        Fq_a = np.column_stack([Fq, np.abs(Fq).sum(axis=1)]) if append_l1 else Fq
        Fq_s = (Fq_a - mu) / sd
        _, q_nbrs = nn.kneighbors(Fq_s)
    else:
        Fr_a = np.column_stack([Fr, np.abs(Fr).sum(axis=1)]) if append_l1 else Fr
        Fq_a = np.column_stack([Fq, np.abs(Fq).sum(axis=1)]) if append_l1 else Fq
        mu = Fr_a.mean(axis=0, keepdims=True)
        sd = Fr_a.std(axis=0, keepdims=True) + 1e-8
        Fr_s = (Fr_a - mu) / sd
        Fq_s = (Fq_a - mu) / sd
        nn = NearestNeighbors(n_neighbors=k_use, algorithm="auto").fit(Fr_s)
        _, q_nbrs = nn.kneighbors(Fq_s)
        if ref_in_degree is not None and ref_in_degree.shape[0] == n_ref:
            in_deg = np.maximum(np.asarray(ref_in_degree, dtype=np.float64), 1.0)
        else:
            _, r_nbrs = nn.kneighbors(Fr_s)
            in_deg = np.maximum(np.bincount(r_nbrs.ravel(), minlength=n_ref).astype(np.float64), 1.0)

    q_counts = np.bincount(q_nbrs.ravel(), minlength=n_ref).astype(np.float64)
    rho = (float(n_ref) / float(max(n_q, 1))) * (q_counts / in_deg)
    rho = np.minimum(rho, np.sqrt(float(n_ref)))
    tot = float(rho.sum())
    return rho / tot if tot > 0.0 else np.full(n_ref, 1.0 / n_ref, dtype=np.float64)


def sketch_mean_vector(ref_sketch: dict[str, Any], ref_weights: np.ndarray | None = None) -> np.ndarray:
    """Reconstruct rank-r sketch-projected matched reference mean mu_hat = mu_global + Phi Z^T pi in O((N_ref + G) * r).

    Exact whenever pi is uniform or R_perp^T pi = 0; omits the orthogonal-complement mean shift R_perp^T pi
    because the compact raw-count-free sketch does not store the N_ref x G residual matrix R_perp.
    """
    mu_g = np.asarray(ref_sketch["mu_global"], dtype=np.float64)
    if ref_weights is None:
        return mu_g.copy()
    w = np.asarray(ref_weights, dtype=np.float64).ravel()
    return mu_g + (w @ ref_sketch["Z_global"]) @ ref_sketch["V_ref"]


def build_reference_sketch(
    X_ref: Any | None = None,
    H_ref: Any | None = None,
    *,
    C_ref: Any | None = None,
    R_ref: Any | None = None,
    ref_donors: Any | None = None,
    ref_features: Any | None = None,
    enable_usage_matching: bool = True,
    rank: int = 64,
    min_donor_cells: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Precompute a compact, raw-count-free low-rank ReferenceSketch offline.

    Compresses centered reference closed-set residuals into a rank-r BBP-shrunk score matrix,
    right singular vectors, conserved per-cell orthogonal residual energies, and an offline k-NN
    index cache (plus split-subspace ANOVA donor statistics when ``ref_donors`` includes at least
    two donors with ``>= min_donor_cells`` cells; ``D >= 6`` recommended).

    Parameters
    ----------
    X_ref : ndarray or scipy.sparse.spmatrix, optional
        Unperturbed reference expression matrix of shape ``(N_0, G)`` (non-negative log1p scale).
    H_ref : ndarray, optional
        Frozen unit-L2 reference dictionary of shape ``(K, G)``.
    C_ref : ndarray, optional
        Precomputed closed-set reference usages of shape ``(N_0, K)``; solved via NNLS if omitted.
    R_ref : ndarray, optional
        Precomputed reference residual matrix of shape ``(N_0, G)`` (alternative to ``X_ref, H_ref``).
    ref_donors : array-like, optional
        Donor labels of length ``N_0`` enabling split-subspace ANOVA donor-block resampling.
    ref_features : ndarray, optional
        Optional custom feature matrix for k-NN composition matching (defaults to ``C_ref``).
    enable_usage_matching : bool, default=True
        Whether to build the k-NN usage-matching cache.
    rank : int, default=64
        Maximum truncated SVD rank stored in the compact sketch.
    min_donor_cells : int, default=50
        Minimum cell count required for a reference donor to enter donor-block estimation.
    seed : int, default=0
        Random seed for truncated SVD.

    Returns
    -------
    dict
        Compact sketch dictionary passed directly to :func:`fit_calgep` or :func:`spectral_novelty_gate`.
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}.")
    if min_donor_cells < 2:
        raise ValueError(f"min_donor_cells must be >= 2, got {min_donor_cells}.")

    if R_ref is not None:
        R_arr = _to_dense_2d(R_ref, "R_ref", nonneg=False, min_rows=2, min_cols=2)
        n_ref, g = R_arr.shape
        mu_global = R_arr.mean(axis=0)
        R_c = R_arr - mu_global[None, :]
        r_use = min(rank, n_ref - 1, g - 1)
        Ur, Sr, Vtr = randomized_svd(R_c, n_components=r_use, n_iter=3, random_state=seed)
        Z_global = Ur * Sr[None, :]
        r_row_sq = np.sum(R_c * R_c, axis=1)
        C_arr = _to_dense_2d(C_ref, "C_ref", nonneg=False, min_rows=n_ref, min_cols=1) if C_ref is not None else None
        if C_arr is not None and C_arr.shape[0] != n_ref:
            raise ValueError(f"Row mismatch: C_ref has {C_arr.shape[0]} rows, R_ref has {n_ref}.")
        X_mat, H_arr = None, None
    elif X_ref is not None and H_ref is not None:
        X_mat = _validate_query_matrix(X_ref, "X_ref", nonneg=True, min_rows=2, min_cols=2)
        H_arr = _to_dense_2d(H_ref, "H_ref", nonneg=True, min_rows=1, min_cols=2)
        n_ref, g = X_mat.shape
        if H_arr.shape[1] != g:
            raise ValueError(f"Gene dimension mismatch: X_ref has {g} genes, H_ref has {H_arr.shape[1]}.")
        if np.max(np.abs(np.linalg.norm(H_arr, axis=1) - 1.0)) > 1e-3:
            warnings.warn(
                "H_ref rows are not unit-L2 normalized; CalGEP assumes unit-L2 reference rows for canonical beta scaling.",
                UserWarning,
                stacklevel=2,
            )
        if C_ref is None:
            C_arr = fit_nnls_batch(X_mat, H_arr)
        else:
            C_arr = _to_dense_2d(C_ref, "C_ref", nonneg=True, min_rows=n_ref, min_cols=1)
            if C_arr.shape[0] != n_ref or C_arr.shape[1] != H_arr.shape[0]:
                raise ValueError(f"C_ref shape {C_arr.shape} incompatible with ({n_ref}, {H_arr.shape[0]}).")

        mu_global = np.asarray(X_mat.mean(axis=0), dtype=np.float64).ravel() - C_arr.mean(axis=0) @ H_arr
        r_use = min(rank, n_ref - 1, g - 1)
        op_ref = _make_residual_operator(X_mat, C_arr, H_arr, mu_global)
        Ur, Sr, Vtr = _rsvd_operator(op_ref, n_components=r_use, n_iter=3, seed=seed)
        Z_global = Ur * Sr[None, :]

        x_row_sq = (
            np.asarray(X_mat.power(2).sum(axis=1), dtype=np.float64).ravel()
            if sparse.issparse(X_mat)
            else np.sum(X_mat * X_mat, axis=1)
        )
        XH_r = np.asarray(X_mat @ H_arr.T, dtype=np.float64)
        x_mu = np.asarray(X_mat @ mu_global, dtype=np.float64).ravel()
        HH_rr = H_arr @ H_arr.T
        h_mu = H_arr @ mu_global
        mu_sq = float(np.dot(mu_global, mu_global))
        r_row_sq = np.maximum(
            x_row_sq
            - 2.0 * np.sum(C_arr * XH_r, axis=1)
            - 2.0 * x_mu
            + np.sum((C_arr @ HH_rr) * C_arr, axis=1)
            + 2.0 * (C_arr @ h_mu)
            + mu_sq,
            0.0,
        )
        R_c = None
    else:
        raise ValueError("build_reference_sketch requires either `(X_ref, H_ref)` or `R_ref`.")

    z_row_sq = np.sum(Z_global * Z_global, axis=1)
    cell_perp_sq = np.maximum(r_row_sq - z_row_sq, 0.0)

    # Energy-conserving rectangular BBP-inspired singular-value shrinkage
    bbp_shrink = _bbp_oos_shrink_factors(Z_global, cell_perp_sq, n_ref=n_ref, n_genes=g)
    Z_boot = Z_global * bbp_shrink[None, :]
    cell_perp_boot = np.maximum(r_row_sq - np.sum(Z_boot * Z_boot, axis=1), 0.0)

    if not enable_usage_matching:
        match_feat, match_append_l1 = None, False
    elif ref_features is not None:
        match_feat = _to_dense_2d(ref_features, "ref_features", nonneg=False, min_rows=n_ref, min_cols=1)
        if match_feat.shape[0] != n_ref:
            raise ValueError(f"Row mismatch: ref_features has {match_feat.shape[0]} rows, expected {n_ref}.")
        match_append_l1 = False
    elif C_arr is not None:
        match_feat = C_arr
        match_append_l1 = bool(np.all(C_arr >= 0.0))
    else:
        match_feat, match_append_l1 = None, False

    knn_cache = _fit_knn_match_cache(match_feat, n_neighbors=15, append_l1=match_append_l1) if match_feat is not None else None

    sketch: dict[str, Any] = {
        "n_ref": int(n_ref),
        "n_genes": int(g),
        "rank": int(r_use),
        "mu_global": np.ascontiguousarray(mu_global, dtype=np.float64),
        "Z_global": np.ascontiguousarray(Z_global, dtype=np.float64),
        "Z_boot": np.ascontiguousarray(Z_boot, dtype=np.float64),
        "bbp_shrink": np.ascontiguousarray(bbp_shrink, dtype=np.float64),
        "V_ref": np.ascontiguousarray(Vtr, dtype=np.float64),
        "cell_perp_sq": np.ascontiguousarray(cell_perp_sq, dtype=np.float64),
        "cell_perp_boot": np.ascontiguousarray(cell_perp_boot, dtype=np.float64),
        "match_features": match_feat,
        "match_append_l1": match_append_l1,
        "knn_cache": knn_cache,
    }

    if ref_donors is not None:
        d_arr = np.asarray(ref_donors).ravel()
        if d_arr.shape[0] != n_ref:
            raise ValueError(f"Length mismatch: ref_donors has {d_arr.shape[0]} entries, expected {n_ref}.")
        valid_ids = [did for did in np.unique(d_arr) if int(np.sum(d_arr == did)) >= min_donor_cells]
        if len(valid_ids) >= 2:
            codes = np.full(n_ref, -1, dtype=np.int32)
            d_perp_list: list[np.ndarray] = []
            d_counts: list[int] = []
            d_energies = np.zeros(len(valid_ids), dtype=np.float64)
            cell_perp_within_donor = cell_perp_boot.copy()
            var_within_sum = 0.0
            var_within_sub_sum = 0.0
            n_valid = 0
            for idx_d, did in enumerate(valid_ids):
                m = d_arr == did
                nd = int(np.sum(m))
                codes[m] = idx_d
                mu_du = (
                    R_c[m].mean(axis=0)
                    if R_c is not None
                    else (
                        np.asarray(X_mat[m].mean(axis=0), dtype=np.float64).ravel()
                        - C_arr[m].mean(axis=0) @ H_arr
                        - mu_global
                    )
                )
                d_sq = float(np.dot(mu_du, mu_du))
                d_energies[idx_d] = d_sq
                # Exact matrix-free within-donor squared residual norm ||(r_i - mu_global) - mu_du||_2^2
                if R_c is not None:
                    r_wd_sq = np.maximum(r_row_sq[m] - 2.0 * (R_c[m] @ mu_du) + d_sq, 0.0)
                else:
                    r_dot_mu_du = (
                        np.asarray(X_mat[m] @ mu_du, dtype=np.float64).ravel()
                        - C_arr[m] @ (H_arr @ mu_du)
                        - float(np.dot(mu_global, mu_du))
                    )
                    r_wd_sq = np.maximum(r_row_sq[m] - 2.0 * r_dot_mu_du + d_sq, 0.0)
                z_d_mean = Z_global[m].mean(axis=0)
                z_wd_boot = (Z_global[m] - z_d_mean[None, :]) * bbp_shrink[None, :]
                cell_perp_within_donor[m] = np.maximum(r_wd_sq - np.sum(z_wd_boot * z_wd_boot, axis=1), 0.0)
                var_within_sum += max(float(np.sum(r_row_sq[m])) - float(nd) * d_sq, 0.0)
                var_within_sub_sum += max(float(np.sum(z_row_sq[m])) - float(nd) * float(np.dot(z_d_mean, z_d_mean)), 0.0)
                n_valid += nd
                d_counts.append(nd)
                d_perp_list.append(mu_du - (mu_du @ Vtr.T) @ Vtr)
            D_perp = np.vstack(d_perp_list)
            D_perp = D_perp - D_perp.mean(axis=0, keepdims=True)
            tot_e = float(d_energies.sum())
            donor_leverage = (
                d_energies / tot_e if tot_e > 1e-12 else np.full(len(valid_ids), 1.0 / len(valid_ids), dtype=np.float64)
            )
            if len(valid_ids) < 6:
                warnings.warn(
                    f"ANOVA Donor-Block initialized with D={len(valid_ids)} reference donors (recommended D >= 6).",
                    UserWarning,
                    stacklevel=2,
                )
            denom_dof = float(max(n_valid - len(valid_ids), 1))
            mean_cell_sq = float(var_within_sum / denom_dof)
            mean_cell_sq_sub = min(float(var_within_sub_sum / denom_dof), mean_cell_sq)
            mean_cell_sq_perp = max(mean_cell_sq - mean_cell_sq_sub, 0.0)
            sketch.update(
                donor_ids=valid_ids,
                donor_codes=codes,
                donor_counts=np.asarray(d_counts, dtype=np.int64),
                donor_leverage=np.ascontiguousarray(donor_leverage, dtype=np.float64),
                G_perp_donor=np.ascontiguousarray(D_perp @ D_perp.T, dtype=np.float64),
                cell_perp_within_donor=np.ascontiguousarray(cell_perp_within_donor, dtype=np.float64),
                mean_cell_sq=mean_cell_sq,
                mean_cell_sq_sub=mean_cell_sq_sub,
                mean_cell_sq_perp=mean_cell_sq_perp,
            )

    return sketch
