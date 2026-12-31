"""AnnData native adapter for mapping query single-cell datasets onto a frozen reference dictionary."""

from __future__ import annotations

from typing import Any
import warnings
import numpy as np
from scipy import sparse

from calgep.core import fit_calgep


def fit_calgep_anndata(
    adata_query: Any,
    H_ref: Any,
    ref_genes: Any,
    *,
    ref_sketch: dict[str, Any] | None = None,
    layer: str | None = None,
    donor_key: str | None = None,
    min_gene_overlap: float = 0.80,
    copy: bool = False,
    **calgep_kwargs: Any,
) -> dict[str, Any] | tuple[Any, dict[str, Any]]:
    """Map an AnnData query onto a frozen reference dictionary with gene alignment and scale checks.

    Validates non-negative log-normalized input, aligns query genes to ``ref_genes`` (zero-filling
    missing reference genes when overlap meets ``min_gene_overlap``), runs :func:`calgep.fit_calgep`,
    and stores outputs in ``adata.obsm["X_calgep_ref"]``, ``adata.obsm["X_calgep_new"]``,
    ``adata.obs["calgep_novelty"]``, and ``adata.uns["calgep"]``.

    Parameters
    ----------
    adata_query : anndata.AnnData
        Query single-cell dataset on non-negative log1p scale.
    H_ref : ndarray, shape (K, G)
        Frozen unit-L2 reference program dictionary aligned with ``ref_genes``.
    ref_genes : sequence of str, length G
        Unique gene identifiers matching the columns of ``H_ref``.
    ref_sketch : dict, optional
        Precomputed reference sketch from :func:`calgep.build_reference_sketch`.
    layer : str, optional
        Optional ``adata_query.layers`` key to map instead of ``adata_query.X``.
    donor_key : str, optional
        Column in ``adata_query.obs`` supplying query donor labels for donor-block calibration.
    min_gene_overlap : float, default=0.80
        Minimum fraction of ``ref_genes`` required in ``adata_query.var_names``.
    copy : bool, default=False
        If True, annotate and return a copy ``(adata, result)`` instead of mutating in place.
    **calgep_kwargs
        Additional keyword arguments forwarded to :func:`calgep.fit_calgep`.

    Returns
    -------
    dict or tuple of (AnnData, dict)
        Result dictionary from :func:`calgep.fit_calgep`, or ``(adata_copy, result)`` when ``copy=True``.
    """
    adata = adata_query.copy() if copy else adata_query
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in adata.layers.")
        X_raw = adata.layers[layer]
    else:
        X_raw = adata.X

    q_genes = np.asarray([str(x) for x in adata.var_names], dtype=str)
    r_genes = np.asarray([str(x) for x in ref_genes], dtype=str)
    if np.unique(q_genes).size != q_genes.size:
        raise ValueError("adata_query.var_names must be unique before reference alignment.")
    if np.unique(r_genes).size != r_genes.size:
        raise ValueError("ref_genes must be unique.")

    H_arr = np.asarray(H_ref, dtype=np.float64)
    if H_arr.ndim != 2 or H_arr.shape[1] != r_genes.size:
        raise ValueError(f"H_ref gene dimension ({H_arr.shape}) does not match len(ref_genes)={r_genes.size}.")

    X_csr = X_raw.tocsr() if sparse.issparse(X_raw) else None
    vals = X_csr.data if X_csr is not None else np.asarray(X_raw, dtype=np.float64).ravel()
    if vals.size > 0:
        min_v, max_v = float(np.min(vals)), float(np.max(vals))
        if min_v < -1e-6:
            raise ValueError(f"Input matrix contains negative values (min={min_v:.3f}); expected non-negative log1p.")
        if max_v > 25.0 and np.allclose(vals[: min(2000, vals.size)], np.rint(vals[: min(2000, vals.size)])):
            warnings.warn(
                f"Input matrix appears to contain untransformed integer counts (max={max_v:.1f}); expected log1p.",
                UserWarning,
                stacklevel=2,
            )

    q_index = {g: idx for idx, g in enumerate(q_genes)}
    matched_r_idx = [r_i for r_i, g in enumerate(r_genes) if g in q_index]
    matched_q_idx = [q_index[r_genes[r_i]] for r_i in matched_r_idx]
    overlap_frac = float(len(matched_r_idx)) / float(max(r_genes.size, 1))
    if overlap_frac < min_gene_overlap:
        raise ValueError(f"Matched gene overlap ({overlap_frac:.1%}) below min_gene_overlap={min_gene_overlap:.1%}.")
    if overlap_frac < 1.0:
        warnings.warn(f"Query covers {overlap_frac:.1%} of reference genes; missing genes zero-filled.", UserWarning, stacklevel=2)

    n_q, n_g = adata.n_obs, r_genes.size
    if len(matched_r_idx) == n_g and matched_q_idx == list(range(n_g)) and q_genes.size == n_g:
        X_aligned = X_csr if X_csr is not None else np.asarray(X_raw, dtype=np.float64)
    elif X_csr is not None:
        X_sub = X_csr[:, matched_q_idx].tocoo()
        col_map = np.asarray(matched_r_idx, dtype=np.int32)
        X_aligned = sparse.csr_matrix((X_sub.data, (X_sub.row, col_map[X_sub.col])), shape=(n_q, n_g), dtype=np.float64)
    else:
        X_aligned = np.zeros((n_q, n_g), dtype=np.float64)
        X_aligned[:, matched_r_idx] = np.asarray(X_raw, dtype=np.float64)[:, matched_q_idx]

    q_donors = None
    if donor_key is not None:
        if donor_key not in adata.obs.columns:
            raise KeyError(f"donor_key {donor_key!r} not found in adata_query.obs.")
        q_donors = adata.obs[donor_key].astype(str).to_numpy()

    res = fit_calgep(X_aligned, H_arr, ref_sketch=ref_sketch, query_donors=q_donors, **calgep_kwargs)
    res["matched_gene_frac"] = overlap_frac
    adata.obsm["X_calgep_ref"] = res["C_ref"]
    adata.obsm["X_calgep_new"] = res["C_new"]
    adata.obs["calgep_novelty"] = res["novelty_score"]
    adata.uns["calgep"] = {
        "k_new": int(res["k_new"]),
        "null_threshold": float(res["null_threshold"]),
        "singular_values": np.asarray(res["singular_values"], dtype=np.float64),
        "n_iter_used": int(res["n_iter_used"]),
        "matched_gene_frac": overlap_frac,
        "mu_source": str(res["mu_source"]),
        "H_new": np.asarray(res["H_new"], dtype=np.float64),
        "H_signed": np.asarray(res["H_signed"], dtype=np.float64),
        "ref_genes": r_genes,
    }
    return (adata, res) if copy else res
