"""Quickstart example: Within-atlas open-set mapping of a sparse scRNA-seq query.

Demonstrates CalGEP v5.0 with native scipy.sparse CSR on CPU:
- Uses Kang et al. (2018) PBMC IFN-beta (data/raw/kang_pbmc.h5ad) when available locally.
- Automatically falls back to a self-contained synthetic AnnData/CSR benchmark
  (or pass --synthetic) so reviewers can verify the full pipeline immediately after git clone.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from calgep import build_reference_sketch, fit_calgep
from benchmarks.lib import ref_gene_mask, slice_genes
from calgep.synthetic import generate_openset_dataset


def _load_kang_pbmc(h5ad_path: Path):
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    X_sparse = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    genes_all = np.asarray(adata.var_names)
    cond = np.asarray(adata.obs["condition"])

    rng = np.random.default_rng(42)
    ctrl_idx = np.where(cond == "control")[0]
    stim_idx = np.where(cond == "stimulated")[0]
    perm = rng.permutation(ctrl_idx)
    ref_idx = perm[:3000]
    q_idx = np.concatenate([perm[3000:4000], rng.choice(stim_idx, 1000, replace=False)])

    # Filter expressed genes strictly on the healthy reference split (zero query leakage)
    g_mask = ref_gene_mask(X_sparse[ref_idx], min_frac=0.01)
    X_ref_csr = slice_genes(X_sparse[ref_idx], g_mask)
    X_query_csr = slice_genes(X_sparse[q_idx], g_mask)
    genes = genes_all[g_mask]
    return X_ref_csr, X_query_csr, genes, 12, "Kang et al. (2018) PBMC IFN-beta"


def _load_synthetic_demo():
    ds = generate_openset_dataset(
        n_ref=800,
        n_query=600,
        n_genes=600,
        k_ref=6,
        k_new=1,
        overlap_frac=0.35,
        new_active_cell_frac=0.40,
        new_strength=0.45,
        seed=42,
    )
    X_ref_csr = sparse.csr_matrix(ds["X_ref"])
    X_query_csr = sparse.csr_matrix(ds["X_query"])
    genes = np.array([f"Gene_{i:04d}" for i in range(X_ref_csr.shape[1])])
    return X_ref_csr, X_query_csr, genes, 6, "Self-contained synthetic open-set scRNA-seq demo"


def main():
    parser = argparse.ArgumentParser(description="CalGEP v5.0 quickstart demo.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force self-contained synthetic demo even when data/raw/kang_pbmc.h5ad exists.",
    )
    args = parser.parse_args()

    t0 = time.time()
    h5ad_path = REPO_ROOT / "data/raw/kang_pbmc.h5ad"
    if not args.synthetic and h5ad_path.exists():
        X_ref_csr, X_query_sparse, genes, k_ref, label = _load_kang_pbmc(h5ad_path)
    else:
        if not args.synthetic:
            print(f"[Info] {h5ad_path.name} not found locally; running self-contained synthetic demo.")
        X_ref_csr, X_query_sparse, genes, k_ref, label = _load_synthetic_demo()

    # 1. Fit control reference atlas and precompute compact raw-count-free ReferenceSketch once
    nmf = NMF(n_components=k_ref, init="nndsvda", max_iter=200, random_state=42)
    C_ref_ref = nmf.fit_transform(X_ref_csr)
    H_ref = nmf.components_
    hn = np.linalg.norm(H_ref, axis=1, keepdims=True) + 1e-12
    H_ref, C_ref_ref = H_ref / hn, C_ref_ref * hn.T
    ref_sketch = build_reference_sketch(X_ref_csr, H_ref, C_ref=C_ref_ref, seed=42)

    # 2. Open-set map sparse query with CalGEP
    t1 = time.time()
    res = fit_calgep(X_query_sparse, H_ref, ref_sketch=ref_sketch, seed=42)
    print(f"Dataset: {label}")
    print(
        f"CalGEP mapped {X_query_sparse.shape[0]} cells x {X_query_sparse.shape[1]} genes "
        f"(sparse CSR) in {time.time() - t1:.2f}s (total {time.time() - t0:.2f}s, "
        f"HALS iters={res['n_iter_used']})"
    )
    print(f"Detected novel programs: k_new = {res['k_new']} (tau={res['null_threshold']:.2f})")

    for j in range(res["k_new"]):
        h_s = res["H_signed"][j]
        top_up = [str(g) for g in genes[np.argsort(h_s)[::-1][:6]]]
        top_dn = [str(g) for g in genes[np.argsort(h_s)[:5]]]
        print(f"  Novel Program {j}: Activated(+)={top_up} | Repressed(-)={top_dn}")


if __name__ == "__main__":
    main()
