"""Controlled negative-binomial synthetic scRNA-seq generator for open-set GEP mapping."""

from __future__ import annotations
import numpy as np


def _normalize_log1p(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    lib = counts.sum(axis=1, keepdims=True)
    lib = np.maximum(lib, 1.0)
    return np.log1p(counts / lib * target_sum)


def generate_openset_dataset(
    n_ref: int = 1200,
    n_query: int = 1200,
    n_genes: int = 800,
    k_ref: int = 8,
    k_new: int = 1,
    overlap_frac: float = 0.35,
    new_active_cell_frac: float | list[float] = 0.35,
    new_strength: float | list[float] = 0.45,
    batch_gene_sigma: float = 0.0,
    dispersion: float = 0.35,
    seed: int = 42,
) -> dict:
    """
    Generate realistic NB-count reference and query scRNA-seq matrices.

    Parameters
    ----------
    k_ref : int
        Number of known reference identity programs.
    k_new : int
        Number of unseen query-specific programs (0 for null query).
    overlap_frac : float
        Fraction of each novel program's marker genes overlapping with reference markers.
    new_active_cell_frac : float or list[float]
        Fraction of query cells expressing each novel program.
    new_strength : float or list[float]
        Mean relative mixing weight of each novel program in active cells.
    batch_gene_sigma : float
        Std of log-normal multiplicative per-gene technical capture shift in query
        (0.0 = no batch shift; 0.30 = realistic protocol/donor batch shift).
    """
    rng = np.random.default_rng(seed)

    if isinstance(new_active_cell_frac, (int, float)):
        fracs = [float(new_active_cell_frac)] * k_new
    else:
        fracs = list(new_active_cell_frac)
    if isinstance(new_strength, (int, float)):
        strengths = [float(new_strength)] * k_new
    else:
        strengths = list(new_strength)

    # 1. Baseline gene expression profile (log-normal)
    base_rate = rng.lognormal(mean=-1.2, sigma=0.7, size=n_genes)

    # 2. Construct reference program fold-change profiles
    markers_per_ref = 45
    markers_per_new = 50
    min_genes = k_ref * markers_per_ref + k_new * int(round(markers_per_new * (1.0 - overlap_frac)))
    if n_genes < min_genes:
        raise ValueError(f"n_genes={n_genes} is too small for k_ref={k_ref}, k_new={k_new}; need >= {min_genes}.")
    H_ref_fc = np.ones((k_ref, n_genes), dtype=np.float64)
    ref_marker_sets = []
    gene_pool = rng.permutation(n_genes)
    cursor = 0
    for k in range(k_ref):
        m_genes = gene_pool[cursor : cursor + markers_per_ref]
        cursor += markers_per_ref
        ref_marker_sets.append(m_genes)
        fc = rng.lognormal(mean=1.4, sigma=0.35, size=markers_per_ref) + 1.0
        H_ref_fc[k, m_genes] = fc

    H_ref_true = H_ref_fc * base_rate[None, :]
    H_ref_true /= H_ref_true.sum(axis=1, keepdims=True)

    # 3. Construct unseen query-specific program(s) with controlled gene overlap
    H_new_true = np.zeros((k_new, n_genes), dtype=np.float64)
    new_marker_info = []
    unused_genes = gene_pool[cursor:]

    for j in range(k_new):
        n_shared = int(round(markers_per_new * overlap_frac))
        n_unique = markers_per_new - n_shared
        shared_pool = np.concatenate(ref_marker_sets[: min(3, k_ref)])
        shared_genes = rng.choice(shared_pool, size=min(n_shared, len(shared_pool)), replace=False)
        unique_genes = rng.choice(unused_genes, size=n_unique, replace=False)
        unused_genes = np.setdiff1d(unused_genes, unique_genes)

        fc_new = np.ones(n_genes, dtype=np.float64)
        fc_new[shared_genes] = rng.lognormal(mean=1.5, sigma=0.3, size=len(shared_genes)) + 1.5
        fc_new[unique_genes] = rng.lognormal(mean=1.5, sigma=0.3, size=len(unique_genes)) + 1.5

        prof = fc_new * base_rate
        H_new_true[j] = prof / prof.sum()
        new_marker_info.append(
            {
                "shared_genes": np.sort(shared_genes),
                "unique_genes": np.sort(unique_genes),
                "all_genes": np.sort(np.concatenate([shared_genes, unique_genes])),
            }
        )

    # Optional multiplicative per-gene batch capture shift on query
    if batch_gene_sigma > 0.0:
        batch_scale = rng.lognormal(mean=0.0, sigma=batch_gene_sigma, size=n_genes)
    else:
        batch_scale = np.ones(n_genes, dtype=np.float64)

    def _sample_cells(n_cells: int, with_novel: bool, gene_scale: np.ndarray):
        cell_types = rng.integers(0, k_ref, size=n_cells)
        C_ref = np.zeros((n_cells, k_ref), dtype=np.float64)
        C_ref[np.arange(n_cells), cell_types] = 1.0
        C_new = np.zeros((n_cells, k_new), dtype=np.float64)

        if with_novel and k_new > 0:
            for j in range(k_new):
                # Each novel program activates in a subset of cell types
                start_ct = (j * 2) % k_ref
                eligible_cts = [(start_ct + offset) % k_ref for offset in range(max(2, k_ref // 2))]
                eligible = np.where(np.isin(cell_types, eligible_cts))[0]
                n_act = min(int(round(n_cells * fracs[j])), len(eligible))
                act_idx = rng.choice(eligible, size=n_act, replace=False)
                weights = np.clip(
                    rng.normal(loc=strengths[j], scale=0.10, size=n_act), 0.15, 0.70
                )
                C_new[act_idx, j] = weights
            total_new = C_new.sum(axis=1)
            C_ref = C_ref * np.maximum(1.0 - total_new, 0.2)[:, None]
            row_sum = C_ref.sum(axis=1) + C_new.sum(axis=1)
            C_ref /= row_sum[:, None]
            C_new /= row_sum[:, None]

        mu = C_ref @ H_ref_true
        if k_new > 0:
            mu = mu + C_new @ H_new_true
        mu = mu * gene_scale[None, :]
        mu /= mu.sum(axis=1, keepdims=True)

        lib_sizes = rng.lognormal(mean=8.2, sigma=0.35, size=n_cells)
        lam = mu * lib_sizes[:, None]

        shape = 1.0 / dispersion
        gamma_rate = rng.gamma(shape=shape, scale=lam / shape)
        counts = rng.poisson(gamma_rate).astype(np.float64)
        X_log = _normalize_log1p(counts)
        return X_log, counts, C_ref, C_new, cell_types

    X_ref, _, _, _, ct_ref = _sample_cells(n_ref, with_novel=False, gene_scale=np.ones(n_genes))
    X_q, _, C_ref_q, C_new_q, ct_q = _sample_cells(n_query, with_novel=(k_new > 0), gene_scale=batch_scale)

    H_ref_log = np.zeros((k_ref, n_genes), dtype=np.float64)
    for k in range(k_ref):
        H_ref_log[k] = X_ref[ct_ref == k].mean(axis=0)

    H_new_log = np.zeros((k_new, n_genes), dtype=np.float64)
    for j in range(k_new):
        act = C_new_q[:, j] > 0.15
        inact = C_new_q[:, j] == 0
        if act.any() and inact.any():
            H_new_log[j] = np.maximum(X_q[act].mean(axis=0) - X_q[inact].mean(axis=0), 0.0)

    return {
        "X_ref": X_ref,
        "X_query": X_q,
        "H_ref_log": H_ref_log,
        "H_new_log": H_new_log,
        "C_ref_true": C_ref_q,
        "C_new_true": C_new_q,
        "ct_ref": ct_ref,
        "ct_query": ct_q,
        "ref_marker_sets": ref_marker_sets,
        "new_marker_info": new_marker_info,
        "batch_scale": batch_scale,
    }
