"""Lightweight upstream QC boundary stress test: heterotypic doublets (1%--10%) and ambient RNA soup (5%--15%).

Evaluated strictly within two core human cohorts (Kang PBMC and Baron raw-UMI pancreas) in count space
followed by library-size normalization to log1p(CP10K), quantifying the empirical upstream decontamination
and doublet-filtering operating boundary for CalGEP's alpha = 0.01 reference-null gate.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.lib import (
    RESULTS_DIR,
    build_reference_atlas,
    load_baron_donors_raw_umi,
    load_kang_with_donors,
    ref_gene_mask,
    slice_genes,
)
from calgep import build_reference_sketch, compute_novelty_score, fit_calgep


def _renorm_log1p(X_lin: np.ndarray) -> np.ndarray:
    lib = np.maximum(X_lin.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(X_lin / lib * 1e4)


def _inject_heterotypic_doublets(
    X_lin: np.ndarray,
    ct: np.ndarray,
    frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace a fraction of query cells with count-space sums of pairs from distinct cell types."""
    n = X_lin.shape[0]
    n_dbl = int(round(frac * n))
    X_out = X_lin.copy()
    is_dbl = np.zeros(n, dtype=bool)
    if n_dbl <= 0:
        return X_out, is_dbl
    target_idx = rng.choice(n, size=n_dbl, replace=False)
    for idx in target_idx:
        other_pool = np.where(ct != ct[idx])[0]
        partner = int(rng.choice(other_pool)) if len(other_pool) > 0 else int(rng.integers(0, n))
        X_out[idx] = X_lin[idx] + X_lin[partner]
        is_dbl[idx] = True
    return X_out, is_dbl


def _inject_ambient_soup(
    X_lin: np.ndarray,
    amb_profile: np.ndarray,
    frac: float,
) -> np.ndarray:
    """Mix cohort-level ambient RNA soup into each cell in count space: (1-f)*x_i + f*||x_i||_1*p_amb."""
    if frac <= 0.0:
        return X_lin.copy()
    lib = X_lin.sum(axis=1, keepdims=True)
    return (1.0 - frac) * X_lin + frac * lib * amb_profile[None, :]


def _run_cohort_seed(args: tuple[str, int]) -> list[dict]:
    cohort, seed = args
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    rng = np.random.default_rng(700 + seed)

    if cohort == "Kang_PBMC":
        X_log_all, _, obs = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
        ctrl_idx = np.where(obs["condition"].astype(str).values == "control")[0]
        ct_all = obs["cell_type"].astype(str).values
        perm = rng.permutation(ctrl_idx)
        ref_i, q_i = perm[:3000], perm[3000:4200]
        g_mask = ref_gene_mask(X_log_all[ref_i], min_frac=0.01)
        # Reconstruct full-gene linear profiles so reference and query share the identical CP10K->log1p transform
        X_ref_lin_all = np.expm1(X_log_all[ref_i].toarray().astype(np.float64))
        Xq_lin_all = np.expm1(X_log_all[q_i].toarray().astype(np.float64))
        X_ref_log = _renorm_log1p(X_ref_lin_all)[:, g_mask]
        amb_raw = X_ref_lin_all.mean(axis=0)
        amb_prof = amb_raw / max(float(amb_raw.sum()), 1e-12)
        ct_q = ct_all[q_i]
        k_ref = 10
        slice_after_norm = True
    else:
        X_umi_all, X_log_all, _, obs = load_baron_donors_raw_umi(min_frac=0.0, sparse_csr=True)
        ct_all = obs["cell_type"].astype(str).values
        perm = rng.permutation(X_umi_all.shape[0])
        ref_i, q_i = perm[:2500], perm[2500:3500]
        g_mask = ref_gene_mask(X_umi_all[ref_i], min_frac=0.01)
        X_ref_log = slice_genes(X_log_all[ref_i], g_mask, to_dense_f64=True)
        Xq_lin_all = X_umi_all[q_i].toarray().astype(np.float64)
        X_ref_umi_all = X_umi_all[ref_i].toarray().astype(np.float64)
        amb_raw = X_ref_umi_all.sum(axis=0)
        amb_prof = amb_raw / max(float(amb_raw.sum()), 1e-12)
        ct_q = ct_all[q_i]
        k_ref = 10
        slice_after_norm = True

    C_ref, H_ref, _ = build_reference_atlas(X_ref_log, k_ref=k_ref, seed=seed)
    sketch = build_reference_sketch(X_ref_log, H_ref, C_ref=C_ref, seed=seed)

    rows: list[dict] = []
    # Baseline clean null + 4 doublet levels + 3 ambient soup levels
    specs: list[tuple[str, float]] = [
        ("Clean_Null", 0.00),
        ("Doublet", 0.01),
        ("Doublet", 0.03),
        ("Doublet", 0.05),
        ("Doublet", 0.10),
        ("Ambient_Soup", 0.05),
        ("Ambient_Soup", 0.10),
        ("Ambient_Soup", 0.15),
    ]
    for stress_type, level in specs:
        is_dbl = np.zeros(Xq_lin_all.shape[0], dtype=bool)
        if stress_type == "Clean_Null":
            Xq_full = _renorm_log1p(Xq_lin_all)
        elif stress_type == "Doublet":
            X_mix, is_dbl = _inject_heterotypic_doublets(Xq_lin_all, ct_q, level, rng)
            Xq_full = _renorm_log1p(X_mix)
        else:
            X_mix = _inject_ambient_soup(Xq_lin_all, amb_prof, level)
            Xq_full = _renorm_log1p(X_mix)
        Xq = Xq_full[:, g_mask] if slice_after_norm else Xq_full

        res = fit_calgep(Xq, H_ref, ref_sketch=sketch, alpha=0.01, seed=seed)
        k_pred = int(res["k_new"])
        s1 = float(res["singular_values"][0]) if len(res["singular_values"]) else 0.0
        tau = float(res["null_threshold"])
        ratio = s1 / max(tau, 1e-12)

        dbl_contrast = float("nan")
        if stress_type == "Doublet" and k_pred > 0 and np.any(is_dbl):
            a_sc = compute_novelty_score(res["C_new"], res["H_new"])
            dbl_contrast = float(a_sc[is_dbl].mean() / max(float(a_sc[~is_dbl].mean()), 1e-12))

        rows.append({
            "cohort": cohort,
            "stress_type": stress_type,
            "level": level,
            "seed": seed,
            "n_ref": int(len(ref_i)),
            "n_query": int(len(q_i)),
            "k_pred": k_pred,
            "triggered": int(k_pred > 0),
            "s1_over_tau": ratio,
            "doublet_novelty_ratio": dbl_contrast,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    jobs = [(c, s) for c in ("Kang_PBMC", "Baron_Pancreas") for s in (0, 1, 2)]
    n_workers = min(6, max(1, (os.cpu_count() or 2) // 2))
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res_rows in pool.map(_run_cohort_seed, jobs):
            rows.extend(res_rows)
    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "calibration" / "qc_doublet_ambient_stress.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[qc_boundary_stress] Saved {len(df)} rows to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    summary = (
        df.groupby(["cohort", "stress_type", "level"], sort=False)
        .agg(
            trig=("triggered", lambda s: f"{int(s.sum())}/{len(s)}"),
            s1_tau=("s1_over_tau", "mean"),
            k_mean=("k_pred", "mean"),
            dbl_ratio=("doublet_novelty_ratio", "mean"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
