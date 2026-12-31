"""Single-threaded inline-timed CPU sparse scaling benchmark on Zheng-68k PBMC + large-reference/donor-block stress."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    build_reference_atlas,
    get_peak_rss_mb,
    ref_gene_mask,
    res_path,
    slice_genes,
)
from calgep import build_reference_sketch, fit_calgep


def _build_realistic_shared_shift_matrix(
    n_cells: int,
    n_genes: int,
    H_ref: np.ndarray,
    active_mask: np.ndarray,
    amp: float = 4.0,
) -> sparse.csr_matrix:
    """Construct a sparse shift sharing 30% of its marker genes with H_ref (converges in 10 HALS iterations at tol=1e-4)."""
    gene_load = np.linalg.norm(H_ref, axis=0)
    order = np.argsort(gene_load)
    orth_genes = order[:70]
    shared_genes = order[-30:]
    gene_idx = np.concatenate([orth_genes, shared_genes])
    active_rows = np.where(active_mask)[0]
    k_g = len(gene_idx)
    val = float(amp / np.sqrt(k_g))
    rows = np.repeat(active_rows, k_g)
    cols = np.tile(gene_idx, len(active_rows))
    data = np.full(rows.size, val, dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_cells, n_genes), dtype=np.float32)


def _run_single_point(
    n_query: int,
    regime: str,
    n_ref: int = 4000,
    n_donors: int = 0,
    n_q_donors: int = 0,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict:
    """Run one isolated (N_ref, N_query, regime) point in a fresh single-threaded subprocess for exact peak RSS & median timings."""
    adata = ad.read_h5ad(DATA_RAW_DIR / "zheng_68k_pbmc.h5ad")
    X_all = adata.X.tocsr().astype(np.float32)
    n_total = X_all.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    ref_idx = perm[:n_ref]
    pool_idx = perm[n_ref:]

    g_mask = ref_gene_mask(X_all[ref_idx], min_frac=0.01)
    X_ref = slice_genes(X_all[ref_idx], g_mask)
    q_take = min(int(n_query), len(pool_idx))
    X_q = slice_genes(X_all[pool_idx[:q_take]], g_mask).tocsr()
    del adata, X_all
    gc.collect()

    ref_donors = np.arange(n_ref) % n_donors if n_donors >= 2 else None
    query_donors = np.arange(q_take) % n_q_donors if (n_donors >= 2 and n_q_donors >= 1) else None

    t_ref0 = time.perf_counter()
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed, recompute_nnls=True)
    sketch = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=ref_donors, seed=seed)
    t_sketch = time.perf_counter() - t_ref0

    if regime == "perturbed_k1":
        active = np.zeros(q_take, dtype=bool)
        active[: q_take // 2] = True
        X_shift = _build_realistic_shared_shift_matrix(q_take, X_q.shape[1], H_ref, active, amp=4.0)
        X_q = (X_q + X_shift).tocsr()
        del X_shift
        gc.collect()

    nnz_q = int(X_q.nnz)
    density_pct = 100.0 * nnz_q / max(q_take * X_q.shape[1], 1)

    # Warm-up 1 call (not timed) followed by n_repeats exact inline-timed calls (sum of stages == total_sec)
    res_last = fit_calgep(X_q, H_ref, ref_sketch=sketch, query_donors=query_donors, alpha=0.01, seed=seed)
    tot_list, s1_list, s2k_list, s2g_list, s3_list = [], [], [], [], []
    for rep in range(n_repeats):
        res_last = fit_calgep(X_q, H_ref, ref_sketch=sketch, query_donors=query_donors, alpha=0.01, seed=seed + rep)
        tm = res_last["timings"]
        tot_list.append(float(tm["total_sec"]))
        s1_list.append(float(tm["stage1_nnls_sec"]))
        s2k_list.append(float(tm["stage2_knn_sec"]))
        s2g_list.append(float(tm["stage2_gate_rsvd_sec"]))
        s3_list.append(float(tm["stage3_hals_sec"]))

    peak_rss_mb = get_peak_rss_mb()
    tot_med = float(np.median(tot_list))
    s1_med = float(np.median(s1_list))
    s2k_med = float(np.median(s2k_list))
    s2g_med = float(np.median(s2g_list))
    s3_med = float(np.median(s3_list))

    return {
        "regime": regime,
        "n_ref": int(n_ref),
        "n_donors": int(n_donors),
        "n_q_donors": int(n_q_donors),
        "n_query": int(q_take),
        "n_genes": int(X_q.shape[1]),
        "nnz_query": nnz_q,
        "density_pct": round(density_pct, 2),
        "k_pred": int(res_last["k_new"]),
        "n_iter_used": int(res_last["n_iter_used"]),
        "n_repeats": int(n_repeats),
        "fit_calgep_sec": round(tot_med, 3),
        "fit_iqr_low_sec": round(float(np.quantile(tot_list, 0.25)), 3),
        "fit_iqr_high_sec": round(float(np.quantile(tot_list, 0.75)), 3),
        "stage1_nnls_sec": round(s1_med, 3),
        "stage2_knn_sec": round(s2k_med, 3),
        "stage2_gate_rsvd_sec": round(s2g_med, 3),
        "stage3_hals_sec": round(s3_med, 3),
        "sum_stages_over_total": round((s1_med + s2k_med + s2g_med + s3_med) / max(tot_med, 1e-12), 4),
        "ref_sketch_sec": round(t_sketch, 3),
        "peak_rss_mib": round(peak_rss_mb, 1),
    }


def summarize_track1_runtimes(out_dir: Path) -> pd.DataFrame:
    """Summarize Track 1 core-6 human benchmark CPU wall-clock runtimes from benchmark_track1_gep.csv."""
    p_t1 = res_path("benchmark_track1_gep.csv", base_dir=out_dir)
    df = pd.read_csv(p_t1)
    df = df[~df["dataset"].str.contains("Lee", case=False)]
    rows = []
    for method, grp in df.groupby("method"):
        pert = grp[grp["frac_pos"] > 0.0]["runtime_sec"]
        null = grp[grp["frac_pos"] == 0.0]["runtime_sec"]
        all_r = grp["runtime_sec"]
        rows.append({
            "method": method,
            "n_runs_all": int(len(all_r)),
            "median_sec_all": round(float(all_r.median()), 3),
            "mean_sec_all": round(float(all_r.mean()), 3),
            "p25_sec_all": round(float(all_r.quantile(0.25)), 3),
            "p75_sec_all": round(float(all_r.quantile(0.75)), 3),
            "median_sec_pert": round(float(pert.median()), 3) if len(pert) else float("nan"),
            "mean_sec_pert": round(float(pert.mean()), 3) if len(pert) else float("nan"),
            "median_sec_null": round(float(null.median()), 3) if len(null) else float("nan"),
        })
    out_df = pd.DataFrame(rows).sort_values("median_sec_all").reset_index(drop=True)
    out_df.to_csv(res_path("track1_runtime_summary.csv", base_dir=out_dir, mkdir=True), index=False)
    return out_df


def run_scaling_suite(out_dir: Path) -> None:
    """Spawn strictly single-threaded isolated child processes sequentially for exact clean timings and peak RSS."""
    specs: list[tuple[str, int, int, int, int]] = []
    for regime in ("null_silent", "perturbed_k1"):
        for n_q in (1000, 5000, 10000, 25000, 50000, 64579):
            specs.append((regime, n_q, 4000, 0, 0))
    # Large-reference (N_0 = 20,000) & multi-donor-block (D=10, D_q=10) scalability stress checks
    specs.append(("null_silent", 48579, 20000, 0, 0))
    specs.append(("perturbed_k1", 48579, 20000, 0, 0))
    specs.append(("null_silent", 48579, 20000, 10, 10))
    specs.append(("perturbed_k1", 48579, 20000, 10, 10))

    rows: list[dict] = []
    script_path = Path(__file__).resolve()
    env_1t = dict(os.environ)
    env_1t["OMP_NUM_THREADS"] = "1"
    env_1t["OPENBLAS_NUM_THREADS"] = "1"
    env_1t["MKL_NUM_THREADS"] = "1"
    env_1t["NUMEXPR_NUM_THREADS"] = "1"
    t_all = time.perf_counter()

    for regime, n_q, n_ref, n_don, n_qdon in specs:
        cmd = [
            sys.executable,
            str(script_path),
            "--worker",
            "--n-query",
            str(n_q),
            "--regime",
            regime,
            "--n-ref",
            str(n_ref),
            "--n-donors",
            str(n_don),
            "--n-q-donors",
            str(n_qdon),
            "--n-repeats",
            "5",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env_1t)
        line = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")][-1]
        rec = json.loads(line)
        rows.append(rec)
        print(
            f"  [scaling] {regime:12s} N0={rec['n_ref']:5d} D={rec['n_donors']:2d}/{rec['n_q_donors']:2d} "
            f"N={rec['n_query']:5d} k={rec['k_pred']} it={rec['n_iter_used']:2d} "
            f"med={rec['fit_calgep_sec']:6.2f}s (sum/tot={rec['sum_stages_over_total']:.3f}) "
            f"rss={rec['peak_rss_mib']:6.1f} MiB",
            flush=True,
        )
    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(res_path("cpu_sparse_scaling.csv", base_dir=out_dir, mkdir=True), index=False)
    df_rt = summarize_track1_runtimes(out_dir)
    print(f"[cpu_scaling] Saved {len(df_sc)} scaling rows & {len(df_rt)} Track 1 runtime rows in {time.perf_counter() - t_all:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zheng-68k sparse CSR CPU scaling & Track 1 runtime summary.")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--n-query", type=int, default=1000)
    parser.add_argument("--n-ref", type=int, default=4000)
    parser.add_argument("--n-donors", type=int, default=0)
    parser.add_argument("--n-q-donors", type=int, default=0)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--regime", choices=["null_silent", "perturbed_k1"], default="null_silent")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.worker:
        rec = _run_single_point(
            args.n_query,
            args.regime,
            n_ref=args.n_ref,
            n_donors=args.n_donors,
            n_q_donors=args.n_q_donors,
            n_repeats=args.n_repeats,
        )
        print(json.dumps(rec), flush=True)
    else:
        run_scaling_suite(args.out_dir)


if __name__ == "__main__":
    main()
