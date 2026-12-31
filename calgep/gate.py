"""RefCal-Gate: Empirical reference-calibrated spectral gating (Multinomial-Gram & ANOVA Donor-Block)."""

from __future__ import annotations

from typing import Any
import warnings
import numpy as np
from scipy.sparse.linalg import LinearOperator
from sklearn.utils.extmath import randomized_svd

from calgep.nnls import _rsvd_operator, _to_dense_2d
from calgep.sketch import build_reference_sketch


def _bbp_quadrature(
    sz_sq: float,
    e_perp_w: float,
    n_q: int,
    n_eff: int,
    g_minus_r: int,
) -> float:
    """Rectangular BBP-inspired orthogonal-complement quadrature with Marchenko-Pastur bulk floor."""
    if e_perp_w <= 0.0:
        return float(np.sqrt(max(sz_sq, 0.0)))
    aspect = float(n_q) / float(max(g_minus_r, 1))
    mean_fac = float(n_q) / float(max(n_eff, 1))
    s_bbp_sq = (
        sz_sq
        + e_perp_w * (1.0 + aspect + mean_fac)
        + aspect * (e_perp_w * e_perp_w) / max(sz_sq, e_perp_w, 1e-12)
    )
    s_bulk_sq = e_perp_w * ((1.0 + np.sqrt(aspect)) ** 2 + mean_fac)
    return float(np.sqrt(max(s_bbp_sq, s_bulk_sq, 0.0)))


def _multinomial_null_s1(
    Z_c: np.ndarray,
    w_vec: np.ndarray,
    n_q: int,
    n_eff: int,
    e_perp_w: float,
    n_draws: int,
    rng: np.random.Generator,
    g_minus_r: int | None = None,
) -> np.ndarray:
    """Bootstrap top singular values via Multinomial(n_q, w) r x r Gram + BBP-inspired orthogonal quadrature."""
    s_null = np.empty(n_draws, dtype=np.float64)
    n_eff_f = float(n_eff)
    use_bbp = g_minus_r is not None and g_minus_r > 0
    e_perp_legacy = float(np.sqrt(max(e_perp_w * (1.0 + float(n_q) / n_eff_f), 0.0)))
    for b in range(n_draws):
        m_q = rng.multinomial(n_q, w_vec).astype(np.float64)
        m_r = rng.multinomial(n_eff, w_vec).astype(np.float64)
        nz_q = m_q > 0.0
        Zq, mq_nz = Z_c[nz_q], m_q[nz_q]
        z_sum = mq_nz @ Zq
        nz_r = m_r > 0.0
        d_mu = (m_r[nz_r] @ Z_c[nz_r]) / n_eff_f
        G_b = (
            (Zq.T * mq_nz[None, :]) @ Zq
            - np.outer(z_sum, d_mu)
            - np.outer(d_mu, z_sum)
            + float(n_q) * np.outer(d_mu, d_mu)
        )
        sz_sq = max(float(np.linalg.eigvalsh(G_b)[-1]), 0.0)
        if use_bbp:
            s_null[b] = _bbp_quadrature(sz_sq, e_perp_w, n_q, n_eff, int(g_minus_r))
        else:
            s_null[b] = float(np.hypot(np.sqrt(sz_sq), e_perp_legacy))
    return s_null


def _anova_donor_shrinkage_factors(
    full_sq: np.ndarray,
    n_eff_sub: np.ndarray,
    n_counts_perp: np.ndarray,
    mcs_sub: float,
    mcs_perp: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact finite-donor weighted ANOVA-inspired radial shrinkage factors psi_d.

    For unweighted D-donor centering Delta_d = bar{r}_d - (1/D) sum_{d'} bar{r}_{d'},
        E[||Delta_d||_2^2] = (1 - 1/D) * tau^2 + c_d^{win}(n_eff_sub) * sigma_sub^2 + c_d^{win}(n_counts_perp) * sigma_perp^2,
    where c_d^{win}(m) = (1 - 2/D)/m_d + (1/D^2) sum_{d'} 1/m_{d'}.
    Returns (psi_d, pre_trunc_tau2_d), where pre_trunc_tau2_d is unbiased for tau^2 on both balanced and unbalanced donors
    prior to non-negative truncation [.]_+ and square-root radial shrinkage.
    """
    n_donors = int(len(full_sq))
    c_don = max(1.0 - 1.0 / float(n_donors), 1e-12)
    inv_sub = 1.0 / np.maximum(np.asarray(n_eff_sub, dtype=np.float64), 1.0)
    inv_perp = 1.0 / np.maximum(np.asarray(n_counts_perp, dtype=np.float64), 1.0)
    c_win_sub = (1.0 - 2.0 / float(n_donors)) * inv_sub + float(np.sum(inv_sub)) / float(n_donors * n_donors)
    c_win_perp = (1.0 - 2.0 / float(n_donors)) * inv_perp + float(np.sum(inv_perp)) / float(n_donors * n_donors)
    var_win = c_win_sub * float(mcs_sub) + c_win_perp * float(mcs_perp)
    pre_trunc = (np.asarray(full_sq, dtype=np.float64) - var_win) / c_don
    psi = np.where(full_sq > 0.0, np.sqrt(np.maximum(pre_trunc, 0.0) / np.maximum(full_sq, 1e-12)), 0.0)
    return psi, pre_trunc


def _donor_block_null_s1(
    sketch: dict[str, Any],
    Z_c: np.ndarray,
    z_mu_w: np.ndarray,
    w_vec: np.ndarray,
    n_q: int,
    n_eff: int,
    e_perp_w: float,
    query_donors: Any | None,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """One-way random-effects ANOVA-inspired Donor-Block bootstrap in (r + D) x (r + D) Gram space."""
    Z_global = sketch["Z_global"]
    bbp_shrink = sketch.get("bbp_shrink")
    # Strictly within-donor orthogonal residual energy avoids double-counting between-donor orthogonal variance P_d
    perp_arr = sketch.get("cell_perp_within_donor", sketch.get("cell_perp_boot", sketch["cell_perp_sq"]))
    n_ref = int(Z_global.shape[0])
    r_use = Z_global.shape[1]
    g_minus_r = max(int(sketch["n_genes"]) - r_use, 1)
    codes = sketch["donor_codes"]
    d_counts = sketch["donor_counts"]
    G_pd = sketch["G_perp_donor"]
    mcs = float(sketch["mean_cell_sq"])
    mcs_sub = float(sketch.get("mean_cell_sq_sub", mcs))
    mcs_perp = float(sketch.get("mean_cell_sq_perp", 0.0))
    n_donors = len(d_counts)

    if query_donors is not None:
        qd_arr = np.asarray(query_donors).ravel()
        if qd_arr.shape[0] != n_q:
            raise ValueError(f"Length mismatch: query_donors has {qd_arr.shape[0]}, query has {n_q}.")
        _, q_cnts = np.unique(qd_arr, return_counts=True)
        q_cnts_arr = np.asarray(q_cnts, dtype=np.int64)
        n_q_donors = int(len(q_cnts_arr))
    else:
        q_cnts_arr = np.array([n_q], dtype=np.int64)
        n_q_donors = 1

    valid_mask = codes >= 0
    if not np.all(valid_mask):
        w_db = np.where(valid_mask, w_vec, 0.0)
        ws = float(w_db.sum())
        w_db = (w_db / ws) if (ws > 0.0 and int(np.sum(w_db > 0.0)) >= 2) else (valid_mask.astype(np.float64) / float(valid_mask.sum()))
        e_perp_db = max(float(np.sum(w_db * perp_arr)), 0.0)
        n_eff_db = max(int(np.floor(1.0 / max(float(np.sum(w_db * w_db)), 1e-12))), 2)
    else:
        w_db = w_vec
        e_perp_db = max(float(np.sum(w_vec * perp_arr)), 0.0)
        n_eff_db = n_eff

    Z_w = Z_global.copy()
    z_donor_means = np.zeros((n_donors, r_use), dtype=np.float64)
    n_eff_d = np.zeros(n_donors, dtype=np.float64)
    for idx_d in range(n_donors):
        m = codes == idx_d
        n_d = int(np.sum(m))
        wd = w_db[m]
        wds = float(wd.sum())
        wdn = (wd / wds) if wds > 0.0 else np.full(n_d, 1.0 / n_d, dtype=np.float64)
        z_bar_d = wdn @ Z_global[m]
        z_donor_means[idx_d] = z_bar_d
        Z_w[m] -= z_bar_d[None, :]
        n_eff_d[idx_d] = max(1.0 / max(float(np.sum(wdn * wdn)), 1e-12), 1.0)
    if not np.all(valid_mask):
        Z_w[~valid_mask] -= (w_db @ Z_global)[None, :]

    z_grand_don = z_donor_means.mean(axis=0)
    z_offsets = z_donor_means - z_grand_don[None, :]
    full_sq = np.sum(z_offsets * z_offsets, axis=1) + np.maximum(np.diag(G_pd), 0.0)
    psi_d, _ = _anova_donor_shrinkage_factors(full_sq, n_eff_d, d_counts.astype(np.float64), mcs_sub, mcs_perp)
    z_shifts = z_offsets * psi_d[:, None]
    deb_p_scale = psi_d

    # Apply BBP-inspired shrinkage strictly to within-donor cell residuals (donor means use ANOVA-inspired radial shrinkage)
    if bbp_shrink is not None:
        Z_w = Z_w * bbp_shrink[None, :]

    evals_p, evecs_p = np.linalg.eigh(deb_p_scale[:, None] * G_pd * deb_p_scale[None, :])
    P_d = evecs_p * np.sqrt(np.maximum(evals_p, 0.0))[None, :]

    s_null = np.empty(n_draws, dtype=np.float64)
    q_cnts_f = q_cnts_arr.astype(np.float64)
    G_b = np.empty((r_use + n_donors, r_use + n_donors), dtype=np.float64)
    Zw_sums = np.empty((n_q_donors, r_use), dtype=np.float64)

    for b in range(n_draws):
        d_q = rng.integers(0, n_donors, size=n_q_donors)
        d_r = rng.integers(0, n_donors, size=n_donors)
        z_bar_r = z_shifts[d_r].mean(axis=0)
        p_bar_r = P_d[d_r].mean(axis=0)

        # Sparse non-zero aggregation avoids O(D_q * N_0) dense matrix allocation and O(D_q * N_0 * r) dense multiply
        m_tot = np.zeros(n_ref, dtype=np.float64)
        for j_d, cnt in enumerate(q_cnts_arr):
            m_j = rng.multinomial(int(cnt), w_db)
            nz_j = m_j > 0
            m_nz = m_j[nz_j].astype(np.float64)
            m_tot[nz_j] += m_nz
            Zw_sums[j_d] = m_nz @ Z_w[nz_j]
        nz_tot = m_tot > 0.0
        Zw_nz = Z_w[nz_tot]
        mt_nz = m_tot[nz_tot]
        Zd_mat = z_shifts[d_q] - z_bar_r[None, :]
        Pd_mat = P_d[d_q] - p_bar_r[None, :]

        G_b[:r_use, :r_use] = (
            (Zw_nz.T * mt_nz[None, :]) @ Zw_nz
            + (Zw_sums.T @ Zd_mat)
            + (Zd_mat.T @ Zw_sums)
            + ((Zd_mat * q_cnts_f[:, None]).T @ Zd_mat)
        )
        cross_zp = Zw_sums.T @ Pd_mat + Zd_mat.T @ (q_cnts_f[:, None] * Pd_mat)
        G_b[:r_use, r_use:] = cross_zp
        G_b[r_use:, :r_use] = cross_zp.T
        G_b[r_use:, r_use:] = Pd_mat.T @ (q_cnts_f[:, None] * Pd_mat)
        sz_sq = max(float(np.linalg.eigvalsh(G_b)[-1]), 0.0)
        s_null[b] = _bbp_quadrature(sz_sq, e_perp_db, n_q, n_eff_db, g_minus_r)

    return s_null


def spectral_novelty_gate(
    R_centered: Any,
    ref_sketch: dict[str, Any] | None = None,
    R_ref: Any | None = None,
    ref_weights: Any | None = None,
    ref_donors: Any | None = None,
    query_donors: Any | None = None,
    allow_perm_fallback: bool = False,
    k_max: int | None = None,
    n_draws: int = 200,
    alpha: float = 0.01,
    seed: int = 0,
) -> tuple[int, np.ndarray, float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Estimate novel program rank via empirically calibrated reference-residual spectral gating.

    Parameters
    ----------
    R_centered : ndarray or LinearOperator, shape (N, G)
        Reference-centered query residual matrix or matrix-free operator ``X - C_0 H - 1 mu^T``.
    ref_sketch : dict, optional
        Compact reference summary from :func:`calgep.build_reference_sketch`.
    R_ref : ndarray, optional
        Raw reference residuals used to build a sketch on the fly if ``ref_sketch`` is omitted.
    ref_weights : ndarray, optional
        Non-negative composition-matching resampling weights over the ``N_0`` reference cells.
    ref_donors : array-like, optional
        Reference donor labels used only when building a sketch from ``R_ref``.
    query_donors : array-like, optional
        Query donor labels of length ``N`` for multi-donor block calibration.
    allow_perm_fallback : bool, default=False
        Explicit opt-in for Horn's parallel analysis permutation fallback when no reference is supplied.
    k_max : int, optional
        Maximum number of leading singular values evaluated (default ``min(20, N-1, G-1)``).
    n_draws : int, default=200
        Number of bootstrap replicates for Phipson--Smyth quantile thresholding.
    alpha : float, default=0.01
        Nominal significance level in ``(0, 1)``.
    seed : int, default=0
        Random seed for SVD and resampling draws.

    Returns
    -------
    k_new : int
        Number of query residual singular values exceeding ``threshold``.
    singular_values : ndarray, shape (k_eval,)
        Leading singular values of ``R_centered``.
    threshold : float
        Calibrated spectral threshold ``tau_alpha``.
    svd_factors : tuple of (U, S, Vt)
        Leading randomized SVD factors used to initialize Stage-3 cone HALS.
    """
    is_linop = isinstance(R_centered, LinearOperator)
    if is_linop:
        n_q, g = R_centered.shape
        R_op = R_centered
    else:
        R_op = _to_dense_2d(R_centered, "R_centered", nonneg=False, min_rows=2, min_cols=2)
        n_q, g = R_op.shape

    if k_max is not None and k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}.")
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}.")
    if not (0.0 < alpha < 1.0) or not np.isfinite(alpha):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    if query_donors is not None and np.asarray(query_donors).ravel().shape[0] != n_q:
        raise ValueError("query_donors length does not match R_centered row count.")

    k_eval = min(20 if k_max is None else int(k_max), n_q - 1, g - 1)
    U, S, Vt = (
        _rsvd_operator(R_op, n_components=k_eval, n_iter=4, seed=seed)
        if is_linop
        else randomized_svd(R_op, n_components=k_eval, n_iter=4, random_state=seed)
    )
    rng = np.random.default_rng(seed + 100)

    if ref_sketch is None and R_ref is not None:
        ref_sketch = build_reference_sketch(R_ref=R_ref, ref_donors=ref_donors, seed=seed)

    if ref_sketch is not None:
        if int(ref_sketch["n_genes"]) != g:
            raise ValueError(f"Gene mismatch: R_centered has {g}, sketch has {ref_sketch['n_genes']}.")
        n_ref = int(ref_sketch["n_ref"])
        if ref_weights is not None:
            w_vec = np.asarray(ref_weights, dtype=np.float64).ravel()
            if w_vec.shape[0] != n_ref or not np.all(np.isfinite(w_vec)) or np.any(w_vec < 0.0):
                raise ValueError(f"ref_weights must be finite non-negative of length {n_ref}.")
            w_sum = float(w_vec.sum())
            if w_sum <= 0.0:
                raise ValueError("ref_weights must have positive sum.")
            w_vec = w_vec / w_sum
        else:
            w_vec = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)
        if int(np.sum(w_vec > 0.0)) < 2:
            w_vec = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)

        n_eff = max(int(np.floor(1.0 / max(float(np.sum(w_vec * w_vec)), 1e-12))), 2)
        Z_boot = ref_sketch.get("Z_boot", ref_sketch["Z_global"])
        perp_boot = ref_sketch.get("cell_perp_boot", ref_sketch["cell_perp_sq"])
        z_mu_w = w_vec @ Z_boot
        Z_c = Z_boot - z_mu_w[None, :]
        e_perp_w = max(float(np.sum(w_vec * perp_boot)), 0.0)
        g_minus_r = max(g - int(ref_sketch["rank"]), 1)

        if "donor_codes" in ref_sketch:
            s_null = _donor_block_null_s1(
                ref_sketch, Z_c, z_mu_w, w_vec, n_q, n_eff, e_perp_w, query_donors, n_draws, rng
            )
        else:
            s_null = _multinomial_null_s1(
                Z_c, w_vec, n_q, n_eff, e_perp_w, n_draws, rng, g_minus_r=g_minus_r
            )
    else:
        if not allow_perm_fallback:
            raise ValueError("RefCal-Gate requires `ref_sketch` or `R_ref` (or explicit `allow_perm_fallback=True`).")
        if is_linop:
            raise ValueError("Horn's PA permutation fallback requires a dense array, not a LinearOperator.")
        warnings.warn(
            "Using Horn's PA permutation fallback (allow_perm_fallback=True); "
            "known to produce high false positives on real scRNA-seq tissues.",
            UserWarning,
            stacklevel=2,
        )
        s_null = np.empty(n_draws, dtype=np.float64)
        for b in range(n_draws):
            R_perm = R_op.copy()
            for j in range(g):
                rng.shuffle(R_perm[:, j])
            _, s_p, _ = randomized_svd(R_perm, n_components=1, n_iter=3, random_state=seed + 100 + b)
            s_null[b] = float(s_p[0])

    q_lvl = min(1.0, float(np.ceil((1.0 - alpha) * (n_draws + 1.0)) / n_draws))
    threshold = float(np.quantile(s_null, q_lvl))
    return int(np.sum(S > threshold)), S, threshold, (U, S, Vt)
