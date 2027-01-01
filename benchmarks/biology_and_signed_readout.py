"""Benchmark module: Single-cell UMAP manifold, lineage specificity, bidirectional genes, and pathway enrichment."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, compute_novelty_score, fit_calgep, fit_nnls_batch
from benchmarks.lib import (
    DATA_RAW_DIR,
    GENE_SETS_HUMAN,
    RESULTS_DIR,
    res_path,
    bh_fdr,
    build_reference_atlas,
    corr_abs,
    corr_signed,
    load_h5ad_filtered,
    load_msigdb_hallmark_gmt,
    ref_gene_mask,
    run_hypergeom_enrichment,
    run_rank_enrichment,
    slice_genes,
)


def run_umap_and_enrichment(out_dir: Path, seed: int = 42) -> None:
    enr_rows: list[dict] = []
    hallmark_rows: list[dict] = []
    hallmark_rank_rows: list[dict] = []
    topn_sens_rows: list[dict] = []
    hallmark_sets = load_msigdb_hallmark_gmt() if (REPO_ROOT / "data" / "msigdb_hallmark_2020.gmt").exists() else None
    top_gene_rows: list[dict] = []

    # 1. Kang PBMC Mixed 50% UMAP + Lineage + Bidirectional Enrichment (strict ref-only gene filter)
    rng_k = np.random.default_rng(seed)
    Xk_all, genes_k_all, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    y_k = (obs_k["condition"].astype(str).values == "stimulated").astype(int)
    ct_k = obs_k["cell_type"].astype(str).values
    ctrl_k, stim_k = np.where(y_k == 0)[0], np.where(y_k == 1)[0]
    perm_ck = rng_k.permutation(ctrl_k)
    ref_k, held_ck = perm_ck[:3000], perm_ck[3000:]
    gk_mask = ref_gene_mask(Xk_all[ref_k], min_frac=0.01)
    genes_k = genes_k_all[gk_mask]
    Xk_ref = slice_genes(Xk_all[ref_k], gk_mask, to_dense_f64=True)

    C_ref_k, H_ref_k, _ = build_reference_atlas(Xk_ref, k_ref=10, seed=seed)
    sk_k = build_reference_sketch(Xk_ref, H_ref_k, C_ref=C_ref_k, seed=seed)
    q_idx_k = np.concatenate([rng_k.choice(held_ck, size=1500, replace=False), rng_k.choice(stim_k, size=1500, replace=False)])
    Xq_k = slice_genes(Xk_all[q_idx_k], gk_mask, to_dense_f64=True)
    yq_k, ctq_k = y_k[q_idx_k], ct_k[q_idx_k]

    res_k = fit_calgep(Xq_k, H_ref_k, ref_sketch=sk_k, seed=seed)
    k_new_k = int(res_k["k_new"])
    C_new_k, H_sig_k = res_k["C_new"], res_k["H_signed"]

    myeloid_mask = np.isin(ctq_k, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"]) & (yq_k == 1)
    idx_mye = int(np.argmax([C_new_k[myeloid_mask, j].mean() for j in range(k_new_k)]))
    idx_lym = 1 - idx_mye if k_new_k >= 2 else 0

    ad_q = ad.AnnData(X=Xq_k.astype(np.float32))
    ad_q.var_names = genes_k
    sc.pp.pca(ad_q, n_comps=20, random_state=seed)
    sc.pp.neighbors(ad_q, n_neighbors=15, random_state=seed)
    sc.tl.umap(ad_q, random_state=seed)
    umap_xy = ad_q.obsm["X_umap"]

    umap_df = pd.DataFrame({
        "umap1": umap_xy[:, 0],
        "umap2": umap_xy[:, 1],
        "condition": np.where(yq_k == 1, "Stimulated", "Control"),
        "cell_type": ctq_k,
        "prog_myeloid": C_new_k[:, idx_mye],
        "prog_lymphoid": C_new_k[:, idx_lym] if k_new_k >= 2 else np.zeros(len(yq_k)),
    })
    umap_df.to_csv(res_path("biology_umap_coords.csv", base_dir=out_dir, mkdir=True), index=False)

    lin_rows = []
    for ct in sorted(np.unique(ctq_k)):
        m_c = (ctq_k == ct) & (yq_k == 0)
        m_s = (ctq_k == ct) & (yq_k == 1)
        if m_c.sum() < 5 or m_s.sum() < 5:
            continue
        for pname, col in [("Myeloid_Chemokine", "prog_myeloid"), ("Lymphoid_CoreISG", "prog_lymphoid")]:
            vc, vs = umap_df.loc[m_c, col].values, umap_df.loc[m_s, col].values
            _, p_mw = mannwhitneyu(vs, vc, alternative="greater")
            lin_rows.append({
                "dataset": "Kang_PBMC",
                "cell_type": ct,
                "program": pname,
                "ctrl_mean": float(vc.mean()),
                "ctrl_median": float(np.median(vc)),
                "stim_mean": float(vs.mean()),
                "stim_median": float(np.median(vs)),
                "mwu_pval": float(p_mw),
            })
    pd.DataFrame(lin_rows).to_csv(res_path("biology_lineage_stats.csv", base_dir=out_dir, mkdir=True), index=False)

    for pname, j in [("Kang_Myeloid_Chemokine", idx_mye), ("Kang_Lymphoid_CoreISG", idx_lym)]:
        enr_rows.extend(run_hypergeom_enrichment("Kang_PBMC", pname, H_sig_k[j], genes_k, GENE_SETS_HUMAN, top_n=50, min_size=1))
        if hallmark_sets is not None:
            hallmark_rows.extend(run_hypergeom_enrichment("Kang_PBMC", pname, H_sig_k[j], genes_k, hallmark_sets, top_n=50, min_size=10))
            hallmark_rank_rows.extend(run_rank_enrichment("Kang_PBMC", pname, H_sig_k[j], genes_k, hallmark_sets, min_size=10))
            for tn in (30, 50, 100):
                for rr in run_hypergeom_enrichment("Kang_PBMC", pname, H_sig_k[j], genes_k, hallmark_sets, top_n=tn, min_size=10):
                    rr["top_n_setting"] = tn
                    topn_sens_rows.append(rr)
        for rank, gi in enumerate(np.argsort(H_sig_k[j])[::-1][:15], 1):
            top_gene_rows.append({"dataset": "Kang_PBMC", "program": pname, "direction": "Activated (+)", "rank": rank, "gene": genes_k[gi], "loading": float(H_sig_k[j, gi])})
        for rank, gi in enumerate(np.argsort(H_sig_k[j])[:15], 1):
            top_gene_rows.append({"dataset": "Kang_PBMC", "program": pname, "direction": "Repressed (-)", "rank": rank, "gene": genes_k[gi], "loading": float(H_sig_k[j, gi])})
    del Xk_all, Xk_ref
    gc.collect()

    # 2. Papalexi 2021 ECCITE-seq IFNGR Pathway Knockout Bidirectional Enrichment (strict ref-only filter)
    rng_p = np.random.default_rng(seed)
    Xp_all, genes_p_all, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    nt_p = np.where(tgt_p == "NT")[0]
    ko_p = np.where(np.isin(tgt_p, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    perm_cp = rng_p.permutation(nt_p)
    ref_p, held_cp = perm_cp[:1000], perm_cp[1000:]
    gp_mask = ref_gene_mask(Xp_all[ref_p], min_frac=0.01)
    genes_p = genes_p_all[gp_mask]
    Xp_ref = slice_genes(Xp_all[ref_p], gp_mask, to_dense_f64=True)
    C_ref_p, H_ref_p, _ = build_reference_atlas(Xp_ref, k_ref=6, seed=seed)
    sk_p = build_reference_sketch(Xp_ref, H_ref_p, C_ref=C_ref_p, seed=seed)
    q_idx_p = np.concatenate([rng_p.choice(held_cp, size=600, replace=False), rng_p.choice(ko_p, size=600, replace=False)])
    Xq_p = slice_genes(Xp_all[q_idx_p], gp_mask, to_dense_f64=True)
    res_p = fit_calgep(Xq_p, H_ref_p, ref_sketch=sk_p, seed=seed)
    if res_p["k_new"] > 0:
        H_sig_p = res_p["H_signed"]
        enr_rows.extend(run_hypergeom_enrichment("Papalexi_ECCITE", "Papalexi_IFNGR_KO", H_sig_p[0], genes_p, GENE_SETS_HUMAN, top_n=50, min_size=1))
        if hallmark_sets is not None:
            hallmark_rows.extend(run_hypergeom_enrichment("Papalexi_ECCITE", "Papalexi_IFNGR_KO", H_sig_p[0], genes_p, hallmark_sets, top_n=50, min_size=10))
            hallmark_rank_rows.extend(run_rank_enrichment("Papalexi_ECCITE", "Papalexi_IFNGR_KO", H_sig_p[0], genes_p, hallmark_sets, min_size=10))
            for tn in (30, 50, 100):
                for rr in run_hypergeom_enrichment("Papalexi_ECCITE", "Papalexi_IFNGR_KO", H_sig_p[0], genes_p, hallmark_sets, top_n=tn, min_size=10):
                    rr["top_n_setting"] = tn
                    topn_sens_rows.append(rr)
        for rank, gi in enumerate(np.argsort(H_sig_p[0])[::-1][:15], 1):
            top_gene_rows.append({"dataset": "Papalexi_ECCITE", "program": "Papalexi_IFNGR_KO", "direction": "Activated (+)", "rank": rank, "gene": genes_p[gi], "loading": float(H_sig_p[0, gi])})
        for rank, gi in enumerate(np.argsort(H_sig_p[0])[:15], 1):
            top_gene_rows.append({"dataset": "Papalexi_ECCITE", "program": "Papalexi_IFNGR_KO", "direction": "Repressed (-)", "rank": rank, "gene": genes_p[gi], "loading": float(H_sig_p[0, gi])})
    del Xp_all, Xp_ref
    gc.collect()

    # Per-cohort Benjamini-Hochberg FDR (strictly never pooled across unrelated cohorts)
    enr_df = pd.DataFrame(enr_rows)
    enr_df["fdr"] = np.nan
    for ds_key, idxs in enr_df.groupby("dataset").groups.items():
        enr_df.loc[idxs, "fdr"] = bh_fdr(enr_df.loc[idxs, "pval"].values)
    enr_df.sort_values(["dataset", "program", "pval"]).to_csv(res_path("biology_enrichment.csv", base_dir=out_dir, mkdir=True), index=False)
    if hallmark_rows:
        hm_df = pd.DataFrame(hallmark_rows)
        hm_df["fdr"] = np.nan
        for ds_key, idxs in hm_df.groupby("dataset").groups.items():
            hm_df.loc[idxs, "fdr"] = bh_fdr(hm_df.loc[idxs, "pval"].values)
        hm_df.sort_values(["dataset", "program", "pval"]).to_csv(res_path("biology_enrichment_hallmark.csv", base_dir=out_dir, mkdir=True), index=False)
    if hallmark_rank_rows:
        rk_df = pd.DataFrame(hallmark_rank_rows)
        rk_df["fdr"] = np.nan
        for ds_key, idxs in rk_df.groupby("dataset").groups.items():
            rk_df.loc[idxs, "fdr"] = bh_fdr(rk_df.loc[idxs, "pval"].values)
        rk_df.sort_values(["dataset", "program", "pval"]).to_csv(res_path("biology_enrichment_hallmark_rank.csv", base_dir=out_dir, mkdir=True), index=False)
    if topn_sens_rows:
        tn_df = pd.DataFrame(topn_sens_rows)
        tn_df["fdr"] = np.nan
        for (ds_key, tn_val), idxs in tn_df.groupby(["dataset", "top_n_setting"]).groups.items():
            tn_df.loc[idxs, "fdr"] = bh_fdr(tn_df.loc[idxs, "pval"].values)
        tn_df.sort_values(["dataset", "program", "top_n_setting", "pval"]).to_csv(res_path("biology_enrichment_topn_sensitivity.csv", base_dir=out_dir, mkdir=True), index=False)
    pd.DataFrame(top_gene_rows).to_csv(res_path("biology_top_genes.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[umap_enrichment] Saved biology ORA, continuous-rank GSEA & Top-N sensitivity CSVs to {out_dir}")


def run_repression_probe(out_dir: Path) -> None:
    rows = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(500 + seed)
        n_ref, n_q, g, k_ref = 1000, 1000, 600, 6
        H_ref_true = rng.gamma(shape=0.3, scale=0.4, size=(k_ref, g)) + 0.05
        rep_genes = np.arange(0, 40)
        H_ref_true[:, rep_genes] += 1.2
        H_ref_true /= np.linalg.norm(H_ref_true, axis=1, keepdims=True)

        C_ref_true = rng.dirichlet(np.ones(k_ref) * 0.5, size=n_ref) * 8.0
        X_ref = np.maximum(C_ref_true @ H_ref_true + rng.normal(0, 0.12, size=(n_ref, g)), 0.0)
        C_q_true = rng.dirichlet(np.ones(k_ref) * 0.5, size=n_q) * 8.0
        X_q = C_q_true @ H_ref_true
        y_rep = np.zeros(n_q, dtype=int)
        y_rep[:300] = 1
        X_q[:300, rep_genes] *= 0.25
        X_q = np.maximum(X_q + rng.normal(0, 0.12, size=(n_q, g)), 0.0)

        sk = build_reference_sketch(X_ref, H_ref_true, seed=seed)
        res = fit_calgep(X_q, H_ref_true, ref_sketch=sk, k_max=4, seed=seed)
        kn = int(res["k_new"])
        nn_auc = float(roc_auc_score(y_rep, res["novelty_score"])) if kn > 0 else 0.5
        if kn > 0:
            Hs = res["H_signed"]
            neg_scores = [float(-np.sum(np.sort(Hs[j])[:40])) for j in range(kn)]
            j_star = int(np.argmax(neg_scores))
            hs_auc = float(roc_auc_score(y_rep, res["C_new"][:, j_star]))
            top40_rec = len(set(np.argsort(Hs[j_star])[:40]) & set(rep_genes)) / 40.0
        else:
            hs_auc, top40_rec = 0.5, 0.0
        rows.append({
            "seed": seed,
            "k_pred": kn,
            "nn_mu_auroc": nn_auc,
            "h_signed_auroc": hs_auc,
            "rep_gene_recall40": top40_rec,
        })

    pd.DataFrame(rows).to_csv(res_path("biology_signed_repression_probe.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[repression_probe] Saved {len(rows)} rows")


def run_signed_r_diagnosis(out_dir: Path) -> None:
    X_log_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = (obs["condition"].astype(str).values == "stimulated").astype(int)
    ct = obs["cell_type"].astype(str).values
    ctrl_idx, stim_idx = np.where(cond == 0)[0], np.where(cond == 1)[0]
    lymph_cts = ["CD4T", "CD8T", "B", "NK"]
    myel_cts = ["CD14+Mono", "FCGR3A+Mono", "Dendritic"]
    de_global_full = np.asarray(X_log_all[stim_idx].mean(axis=0) - X_log_all[ctrl_idx].mean(axis=0)).ravel()
    de_lymph_full = np.asarray(X_log_all[(cond == 1) & np.isin(ct, lymph_cts)].mean(axis=0) - X_log_all[(cond == 0) & np.isin(ct, lymph_cts)].mean(axis=0)).ravel()
    de_myel_full = np.asarray(X_log_all[(cond == 1) & np.isin(ct, myel_cts)].mean(axis=0) - X_log_all[(cond == 0) & np.isin(ct, myel_cts)].mean(axis=0)).ravel()

    rows = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        perm_c = rng.permutation(ctrl_idx)
        ref_idx, held_c = perm_c[:3000], perm_c[3000:]
        g_mask = ref_gene_mask(X_log_all[ref_idx], min_frac=0.01)
        de_global, de_lymph, de_myel = de_global_full[g_mask], de_lymph_full[g_mask], de_myel_full[g_mask]
        X_ref_m = slice_genes(X_log_all[ref_idx], g_mask, to_dense_f64=True)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_m, k_ref=10, seed=seed)
        sk = build_reference_sketch(X_ref_m, H_ref, C_ref=C_ref, seed=seed)

        for frac in (0.05, 0.15, 0.25, 0.50, 0.75, 1.00):
            n_q = 3000
            n_p = int(round(n_q * frac))
            n_c = n_q - n_p
            q_idx = np.concatenate([
                rng.choice(held_c, size=n_c, replace=False) if n_c > 0 else np.array([], dtype=int),
                rng.choice(stim_idx, size=n_p, replace=False) if n_p > 0 else np.array([], dtype=int),
            ])
            Xq = slice_genes(X_log_all[q_idx], g_mask, to_dense_f64=True)
            res = fit_calgep(Xq, H_ref, ref_sketch=sk, seed=seed)
            k_new = int(res["k_new"])
            Hs, Cn = res["H_signed"], res["C_new"]
            best_single_r = max((corr_abs(Hs[j], de_global) for j in range(k_new)), default=0.0)
            comb_vec = (Cn.mean(axis=0) @ Hs) if k_new > 0 else np.zeros(Xq.shape[1])
            combined_weighted_r = corr_signed(comb_vec, de_global)
            lymph_branch_r = max((corr_abs(Hs[j], de_lymph) for j in range(k_new)), default=0.0)
            myel_branch_r = max((corr_abs(Hs[j], de_myel) for j in range(k_new)), default=0.0)
            rows.append({
                "seed": seed,
                "frac_pos": frac,
                "k_new": k_new,
                "best_single_r": best_single_r,
                "combined_weighted_r": combined_weighted_r,
                "lymph_branch_r": lymph_branch_r,
                "myeloid_branch_r": myel_branch_r,
            })

    pd.DataFrame(rows).to_csv(res_path("biology_signed_r_diagnosis.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[signed_r_diagnosis] Saved {len(rows)} rows")


def _umap_2d(mat: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.35, seed: int = 42) -> np.ndarray:
    """Compute reproducible 2D UMAP embedding directly on a low-dimensional representation."""
    ad_tmp = ad.AnnData(X=np.asarray(mat, dtype=np.float32))
    ad_tmp.obsm["X_rep"] = np.asarray(mat, dtype=np.float32)
    sc.pp.neighbors(ad_tmp, use_rep="X_rep", n_neighbors=n_neighbors, random_state=seed)
    sc.tl.umap(ad_tmp, min_dist=min_dist, random_state=seed)
    return np.asarray(ad_tmp.obsm["X_umap"], dtype=np.float64)


def run_umap_comparison_suite(out_dir: Path, seed: int = 42) -> None:
    """Generate multi-method UMAP comparisons (Kang PBMC) and multi-cohort discovery UMAPs (Baron Unseen Acinar, Papalexi KO)."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import average_precision_score, silhouette_score
    from benchmarks.lib import eval_ct_macro_f1, eval_knn_anomaly_scores, fit_inmf_liger, has_optional_package

    # 1. Kang PBMC 3,000-cell Multi-Method Representation UMAP Comparison (Main Fig 2 & Supp Fig S1A)
    rng = np.random.default_rng(seed)
    Xk_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    y_k = (obs_k["condition"].astype(str).values == "stimulated").astype(int)
    ct_k = obs_k["cell_type"].astype(str).values
    ctrl_k, stim_k = np.where(y_k == 0)[0], np.where(y_k == 1)[0]
    perm_ck = rng.permutation(ctrl_k)
    ref_k, clf_k, held_ck = perm_ck[:3000], perm_ck[3000:3800], perm_ck[3800:]
    gk_mask = ref_gene_mask(Xk_all[ref_k], min_frac=0.01)

    X_ref_mat = slice_genes(Xk_all[ref_k], gk_mask, to_dense_f64=True)
    X_clf = slice_genes(Xk_all[clf_k], gk_mask, to_dense_f64=True)
    C_ref_k, H_ref_k, _ = build_reference_atlas(X_ref_mat, k_ref=10, seed=seed)
    sk_k = build_reference_sketch(X_ref_mat, H_ref_k, C_ref=C_ref_k, seed=seed)
    q_idx_k = np.concatenate([rng.choice(held_ck, size=1500, replace=False), rng.choice(stim_k, size=1500, replace=False)])
    Xq_k = slice_genes(Xk_all[q_idx_k], gk_mask, to_dense_f64=True)
    yq_k, ctq_k = y_k[q_idx_k], ct_k[q_idx_k]
    ct_clf = ct_k[clf_k]
    C_clf_nnls = fit_nnls_batch(X_clf, H_ref_k)

    def _l1_norm(M: np.ndarray) -> np.ndarray:
        return M / np.maximum(M.sum(axis=1, keepdims=True), 1e-8)

    # Method 1: Closed-NNLS
    C_nnls = fit_nnls_batch(Xq_k, H_ref_k)
    f1_nnls = eval_ct_macro_f1(C_clf_nnls, ct_clf, C_nnls[yq_k == 1], ctq_k[yq_k == 1], seed)

    # Method 2: Harmony (20-PC Ref+Clf+Query integration; classifier strictly trained on identical 800 clf_k cells)
    if has_optional_package("harmonypy"):
        import harmonypy as hm
        n_r, n_c = len(ref_k), len(clf_k)
        Z_pca = PCA(n_components=20, random_state=seed).fit_transform(np.vstack([X_ref_mat, X_clf, Xq_k]))
        meta = pd.DataFrame({"role": ["ref"] * (n_r + n_c) + ["query"] * len(Xq_k)})
        ho = hm.run_harmony(Z_pca, meta, "role", random_state=seed, verbose=False)
        Z_hm = ho.Z_corr.T if ho.Z_corr.shape[0] == 20 else ho.Z_corr
        Z_hm_ref, Z_hm_clf, Z_hm_q = Z_hm[:n_r], Z_hm[n_r : n_r + n_c], Z_hm[n_r + n_c :]
        f1_hm = eval_ct_macro_f1(Z_hm_clf, ct_clf, Z_hm_q[yq_k == 1], ctq_k[yq_k == 1], seed)
        shift_pca = float(np.linalg.norm(Z_pca[n_r + n_c :][yq_k == 1].mean(0) - Z_pca[:n_r].mean(0)))
        shift_hm = float(np.linalg.norm(Z_hm_q[yq_k == 1].mean(0) - Z_hm_ref.mean(0)))
        erasure_hm = 100.0 * (1.0 - shift_hm / max(shift_pca, 1e-12))
    else:
        Z_hm_q = PCA(n_components=20, random_state=seed).fit_transform(Xq_k)
        f1_hm, erasure_hm = float("nan"), float("nan")

    # Method 3: iNMF / LIGER (joint re-factorization with oracle k_extra=2, matching Track-1 n_iter=80)
    res_inmf = fit_inmf_liger(X_ref_mat, Xq_k, H_ref_k, k_extra=2, n_iter=80, seed=seed)
    C_inmf_q = res_inmf["C_q_nnls"]
    C_inmf_clf = fit_nnls_batch(X_clf, res_inmf["W"] + res_inmf["V_r"])
    f1_inmf = eval_ct_macro_f1(C_inmf_clf[:, :10], ct_clf, C_inmf_q[yq_k == 1, :10], ctq_k[yq_k == 1], seed)
    ap_inmf = float(average_precision_score(yq_k, eval_knn_anomaly_scores(C_inmf_clf, C_inmf_q, n_neighbors=15)))

    # Method 4: Unregularized Cone HALS (ortho_beta=0.0, Supp Fig S1A)
    res_unreg = fit_calgep(Xq_k, H_ref_k, ref_sketch=sk_k, ortho_beta=0.0, seed=seed)
    f1_unreg = eval_ct_macro_f1(C_clf_nnls, ct_clf, res_unreg["C_ref"][yq_k == 1], ctq_k[yq_k == 1], seed)

    # Method 5: CalGEP Spectral-Normalized Ortho-HALS (parameter-free canonical unit H_bar)
    res_cg = fit_calgep(Xq_k, H_ref_k, ref_sketch=sk_k, seed=seed)
    f1_cg = eval_ct_macro_f1(C_clf_nnls, ct_clf, res_cg["C_ref"][yq_k == 1], ctq_k[yq_k == 1], seed)
    ap_cg = float(average_precision_score(yq_k, res_cg["novelty_score"])) if res_cg["k_new"] > 0 else 0.5

    u_nnls = _umap_2d(_l1_norm(C_nnls), seed=seed)
    u_hm = _umap_2d(Z_hm_q, seed=seed)
    u_inmf_ref = _umap_2d(_l1_norm(C_inmf_q[:, :10]), seed=seed)
    u_inmf_all = _umap_2d(_l1_norm(C_inmf_q), seed=seed)
    u_unreg = _umap_2d(_l1_norm(res_unreg["C_ref"]), seed=seed)
    u_cg_ref = _umap_2d(_l1_norm(res_cg["C_ref"]), seed=seed)
    u_cg_open = _umap_2d(_l1_norm(np.hstack([res_cg["C_ref"], res_cg["C_new"]])), seed=seed)

    pd.DataFrame({
        "condition": np.where(yq_k == 1, "IFN-beta", "Control"),
        "cell_type": ctq_k,
        "nnls_u1": u_nnls[:, 0], "nnls_u2": u_nnls[:, 1],
        "harmony_u1": u_hm[:, 0], "harmony_u2": u_hm[:, 1],
        "inmf_ref_u1": u_inmf_ref[:, 0], "inmf_ref_u2": u_inmf_ref[:, 1],
        "inmf_all_u1": u_inmf_all[:, 0], "inmf_all_u2": u_inmf_all[:, 1],
        "unreg_u1": u_unreg[:, 0], "unreg_u2": u_unreg[:, 1],
        "calgep_ref_u1": u_cg_ref[:, 0], "calgep_ref_u2": u_cg_ref[:, 1],
        "calgep_open_u1": u_cg_open[:, 0], "calgep_open_u2": u_cg_open[:, 1],
        "calgep_c_new_sum": res_cg["novelty_score"],
    }).to_csv(res_path("umap_multimethod_kang.csv", base_dir=out_dir, mkdir=True), index=False)

    pd.DataFrame([
        {"method": "Closed-NNLS", "pert_ct_f1": f1_nnls, "cond_sil_ref": float(silhouette_score(_l1_norm(C_nnls), yq_k)), "cond_sil_open": float(silhouette_score(_l1_norm(C_nnls), yq_k)), "pert_prauc": float(yq_k.mean()), "extra_note": "0 discovery"},
        {"method": "Harmony", "pert_ct_f1": f1_hm, "cond_sil_ref": float(silhouette_score(Z_hm_q, yq_k)), "cond_sil_open": float(silhouette_score(Z_hm_q, yq_k)), "pert_prauc": float("nan"), "extra_note": f"-{erasure_hm:.1f}% shift"},
        {"method": "iNMF/LIGER", "pert_ct_f1": f1_inmf, "cond_sil_ref": float(silhouette_score(_l1_norm(C_inmf_q[:, :10]), yq_k)), "cond_sil_open": float(silhouette_score(_l1_norm(C_inmf_q), yq_k)), "pert_prauc": ap_inmf, "extra_note": "22/22 Null FP"},
        {"method": "Unreg-HALS (beta=0)", "pert_ct_f1": f1_unreg, "cond_sil_ref": float(silhouette_score(_l1_norm(res_unreg["C_ref"]), yq_k)), "cond_sil_open": float(silhouette_score(_l1_norm(np.hstack([res_unreg["C_ref"], res_unreg["C_new"]])), yq_k)), "pert_prauc": float(average_precision_score(yq_k, res_unreg["novelty_score"])), "extra_note": "Gauge theft"},
        {"method": "CalGEP (Ortho-HALS)", "pert_ct_f1": f1_cg, "cond_sil_ref": float(silhouette_score(_l1_norm(res_cg["C_ref"]), yq_k)), "cond_sil_open": float(silhouette_score(_l1_norm(np.hstack([res_cg["C_ref"], res_cg["C_new"]])), yq_k)), "pert_prauc": ap_cg, "extra_note": "0/22 Null FP"},
    ]).to_csv(res_path("umap_multimethod_metrics.csv", base_dir=out_dir, mkdir=True), index=False)
    del Xk_all, X_ref_mat, X_clf
    gc.collect()

    # 2. Baron Pancreas Unseen Acinar Holdout (15% unseen acinar; Main Fig 3 & Supp Fig S1B)
    rng_b = np.random.default_rng(seed)
    Xp_b, genes_b, obs_b = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, return_linear=False)
    mb = (obs_b["sample"].astype(str).values == "Baron") & np.isin(obs_b["celltype"].astype(str).values, ["alpha", "beta", "delta", "gamma", "ductal", "acinar"])
    Xb, ctb = np.asarray(Xp_b[mb], dtype=np.float64), obs_b["celltype"].astype(str).values[mb]
    del Xp_b
    gc.collect()
    seen_b, uns_b = np.where(ctb != "acinar")[0], np.where(ctb == "acinar")[0]
    pb = rng_b.permutation(seen_b)
    ref_b, held_b = pb[:3000], pb[3000:]
    C_rb, H_rb, _ = build_reference_atlas(Xb[ref_b], k_ref=10, seed=seed)
    sk_b = build_reference_sketch(Xb[ref_b], H_rb, C_ref=C_rb, seed=seed)
    qb_idx = np.concatenate([rng_b.choice(held_b, size=1275, replace=False), rng_b.choice(uns_b, size=225, replace=False)])
    Xqb, ctqb = Xb[qb_idx], ctb[qb_idx]
    yb = (ctqb == "acinar").astype(int)
    res_b = fit_calgep(Xqb, H_rb, ref_sketch=sk_b, seed=seed)
    C_nnls_b = fit_nnls_batch(Xqb, H_rb)
    # Expression UMAP + NNLS vs CalGEP representation UMAPs
    Z_pca_b = PCA(n_components=20, random_state=seed).fit_transform(Xqb)
    u_expr_b = _umap_2d(Z_pca_b, seed=seed)
    u_nnls_b = _umap_2d(_l1_norm(C_nnls_b), seed=seed)
    u_cg_b = _umap_2d(_l1_norm(np.hstack([res_b["C_ref"], res_b["C_new"]])), seed=seed)
    pd.DataFrame({
        "cell_type": ctqb,
        "is_unseen": yb,
        "expr_u1": u_expr_b[:, 0], "expr_u2": u_expr_b[:, 1],
        "nnls_u1": u_nnls_b[:, 0], "nnls_u2": u_nnls_b[:, 1],
        "calgep_open_u1": u_cg_b[:, 0], "calgep_open_u2": u_cg_b[:, 1],
        "calgep_c_new": res_b["novelty_score"],
    }).to_csv(res_path("umap_multicohort_baron_acinar.csv", base_dir=out_dir, mkdir=True), index=False)
    del Xb
    gc.collect()

    # 3. Papalexi ECCITE-seq IFNGR-KO (batch-unconfounded CRISPR LOF; Main Fig 3; strict ref-only filter)
    rng_p = np.random.default_rng(seed)
    Xp_all, _, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    nt_p = np.where(tgt_p == "NT")[0]
    ko_p = np.where(np.isin(tgt_p, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    pp = rng_p.permutation(nt_p)
    ref_p, held_p = pp[:1000], pp[1000:]
    gp_mask = ref_gene_mask(Xp_all[ref_p], min_frac=0.01)
    Xp_ref = slice_genes(Xp_all[ref_p], gp_mask, to_dense_f64=True)
    C_rp, H_rp, _ = build_reference_atlas(Xp_ref, k_ref=6, seed=seed)
    sk_p = build_reference_sketch(Xp_ref, H_rp, C_ref=C_rp, seed=seed)
    qp_idx = np.concatenate([rng_p.choice(held_p, size=600, replace=False), rng_p.choice(ko_p, size=600, replace=False)])
    Xqp = slice_genes(Xp_all[qp_idx], gp_mask, to_dense_f64=True)
    yp = (tgt_p[qp_idx] != "NT").astype(int)
    res_p = fit_calgep(Xqp, H_rp, ref_sketch=sk_p, seed=seed)
    Z_pca_p = PCA(n_components=20, random_state=seed).fit_transform(Xqp)
    u_expr_p = _umap_2d(Z_pca_p, seed=seed)
    u_cg_p = _umap_2d(_l1_norm(np.hstack([res_p["C_ref"], res_p["C_new"]])), seed=seed)
    pd.DataFrame({
        "gene_target": tgt_p[qp_idx],
        "is_ko": yp,
        "expr_u1": u_expr_p[:, 0], "expr_u2": u_expr_p[:, 1],
        "calgep_open_u1": u_cg_p[:, 0], "calgep_open_u2": u_cg_p[:, 1],
        "calgep_c_new": res_p["novelty_score"],
    }).to_csv(res_path("umap_multicohort_papalexi_ko.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[umap_comparison] Saved multi-method Kang, Baron Unseen Acinar, and Papalexi KO UMAP CSVs to {out_dir}")


def run_deep_bio_validation_suite(out_dir: Path, seed: int = 42) -> None:
    """Independent DE validation & 25-guide CRISPR cascade recovery (Papalexi) + 20-patient clinical severity stratification (Lee 2020)."""
    # --- Part 1: Papalexi ECCITE-seq Independent DE Validation + All-25-Guide Projection + LORO Null ---
    rng_p = np.random.default_rng(seed)
    Xp_all, genes_p_all, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    rep_p = obs_p["replicate"].astype(str).values
    ifngr_set = {"IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"}
    nt_p = np.where(tgt_p == "NT")[0]
    ko_p = np.where(np.isin(tgt_p, list(ifngr_set)))[0]

    perm_cp = rng_p.permutation(nt_p)
    ref_p, held_cp = perm_cp[:1000], perm_cp[1000:]
    gp_mask = ref_gene_mask(Xp_all[ref_p], min_frac=0.01)
    genes_p = genes_p_all[gp_mask]
    Xp_ref = slice_genes(Xp_all[ref_p], gp_mask, to_dense_f64=True)
    C_ref_p, H_ref_p, _ = build_reference_atlas(Xp_ref, k_ref=6, seed=seed)
    sk_p = build_reference_sketch(Xp_ref, H_ref_p, C_ref=C_ref_p, seed=seed)

    # Fit CalGEP on balanced 600 NT + 600 IFNGR-KO (identical split to Section 3.3)
    q_idx_p = np.concatenate([rng_p.choice(held_cp, size=600, replace=False), rng_p.choice(ko_p, size=600, replace=False)])
    Xq_p = slice_genes(Xp_all[q_idx_p], gp_mask, to_dense_f64=True)
    res_p = fit_calgep(Xq_p, H_ref_p, ref_sketch=sk_p, seed=seed)
    h_sig_p = res_p["H_signed"][0].copy()
    # Orient sign so positive C_new corresponds to KO cells (higher mean C_new in KO)
    y_q_p = np.isin(tgt_p[q_idx_p], list(ifngr_set)).astype(int)
    if res_p["C_new"][y_q_p == 1, 0].mean() < res_p["C_new"][y_q_p == 0, 0].mean():
        h_sig_p = -h_sig_p

    # Independent replicate-level DE strictly on cells NOT used in the 1,000-cell reference (or strictly disjoint from q_idx_p & ref_p!)
    used_mask = np.zeros(Xp_all.shape[0], dtype=bool)
    used_mask[ref_p] = True
    used_mask[q_idx_p] = True
    ind_nt = np.where((tgt_p == "NT") & (~used_mask))[0]
    ind_ko = np.where(np.isin(tgt_p, list(ifngr_set)) & (~used_mask))[0]
    X_ind_nt = slice_genes(Xp_all[ind_nt], gp_mask, to_dense_f64=True)
    X_ind_ko = slice_genes(Xp_all[ind_ko], gp_mask, to_dense_f64=True)
    rep_ind_nt, rep_ind_ko = rep_p[ind_nt], rep_p[ind_ko]

    # Replicate-balanced mean logFC across rep1, rep2, rep3
    rep_lfcs = []
    for r_id in sorted(np.unique(rep_p)):
        m_n = rep_ind_nt == r_id
        m_k = rep_ind_ko == r_id
        if m_n.sum() >= 20 and m_k.sum() >= 20:
            rep_lfcs.append(X_ind_ko[m_k].mean(axis=0) - X_ind_nt[m_n].mean(axis=0))
    ind_lfc = np.mean(np.vstack(rep_lfcs), axis=0)
    # Two-sided Welch/Mann-Whitney p-values per gene on independent held-out cells (fast vectorized Welch t-stat)
    mu_ko, mu_nt = X_ind_ko.mean(axis=0), X_ind_nt.mean(axis=0)
    var_ko = X_ind_ko.var(axis=0, ddof=1) / max(len(ind_ko), 1)
    var_nt = X_ind_nt.var(axis=0, ddof=1) / max(len(ind_nt), 1)
    t_stat = (mu_ko - mu_nt) / np.sqrt(np.maximum(var_ko + var_nt, 1e-12))
    from scipy.stats import norm
    p_de = 2.0 * norm.sf(np.abs(t_stat))
    fdr_de = bh_fdr(p_de)

    r_pear, _ = pearsonr(h_sig_p, ind_lfc)
    r_spear, _ = spearmanr(h_sig_p, ind_lfc)
    is_down_de = (fdr_de < 0.01) & (ind_lfc < -0.15)
    is_up_de = (fdr_de < 0.01) & (ind_lfc > 0.15)
    auroc_down = float(roc_auc_score(is_down_de.astype(int), -h_sig_p)) if is_down_de.sum() >= 5 else float("nan")
    auroc_up = float(roc_auc_score(is_up_de.astype(int), h_sig_p)) if is_up_de.sum() >= 5 else float("nan")
    top50_neg_idx = set(np.argsort(h_sig_p)[:50])
    down_de_idx = set(np.where((fdr_de < 0.01) & (ind_lfc < 0.0))[0])
    top50_neg_confirm = len(top50_neg_idx & down_de_idx)

    canonical_ifngr_targets = {
        "CD74", "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1",
        "STAT1", "IRF1", "TAP1", "PSMB8", "PSMB9", "CXCL10", "GBP1", "GBP4", "WARS",
        "IDO1", "CD274", "IFI27", "IFI6", "SOCS1", "B2M", "GBP2", "APOL6", "SERPING1",
    }
    in_canon = np.array([g.upper() in canonical_ifngr_targets for g in genes_p], dtype=int)
    auroc_canon = float(roc_auc_score(in_canon, -h_sig_p)) if in_canon.sum() >= 5 else float("nan")

    de_df = pd.DataFrame({
        "gene": genes_p,
        "h_signed": h_sig_p,
        "ind_rep_logfc": ind_lfc,
        "ind_welch_t": t_stat,
        "ind_fdr": fdr_de,
        "is_canonical_ifngr_target": in_canon,
    })
    de_df.to_csv(res_path("papalexi_independent_de_genes.csv", base_dir=out_dir, mkdir=True), index=False)
    pd.DataFrame([{
        "n_genes": int(len(genes_p)),
        "n_ind_nt": int(len(ind_nt)),
        "n_ind_ko": int(len(ind_ko)),
        "pearson_r_h_signed_vs_ind_lfc": float(r_pear),
        "spearman_rho_h_signed_vs_ind_lfc": float(r_spear),
        "n_ind_down_genes_lfc015": int(is_down_de.sum()),
        "auroc_neg_h_signed_on_ind_down": auroc_down,
        "n_ind_up_genes_lfc015": int(is_up_de.sum()),
        "auroc_pos_h_signed_on_ind_up": auroc_up,
        "top50_neg_confirmed_down_de": int(top50_neg_confirm),
        "n_canonical_targets_present": int(in_canon.sum()),
        "auroc_neg_h_signed_on_canonical_ifngr": auroc_canon,
    }]).to_csv(res_path("papalexi_independent_de_validation.csv", base_dir=out_dir, mkdir=True), index=False)

    # All-25-Target (+ NT = 26 groups) Unsupervised Projection onto frozen NT dictionary (zero perturbation labels!)
    from math import comb
    eval_all_idx = np.where(~np.isin(np.arange(Xp_all.shape[0]), ref_p))[0]
    X_all25 = slice_genes(Xp_all[eval_all_idx], gp_mask)
    res_all25 = fit_calgep(X_all25, H_ref_p, ref_sketch=sk_p, seed=seed)
    sc_inv_all25 = res_all25["novelty_score"]
    sc_sum_all25 = res_all25["C_new"].sum(axis=1) if res_all25["k_new"] > 0 else np.zeros(len(eval_all_idx))
    tgt_eval = tgt_p[eval_all_idx]
    nt_scores = sc_inv_all25[tgt_eval == "NT"]
    guide_rows = []
    for g_name in sorted(np.unique(tgt_eval)):
        m_g = tgt_eval == g_name
        sc_g = sc_inv_all25[m_g]
        if g_name == "NT":
            p_mw, auc_g = 1.0, 0.5
        else:
            _, p_mw = mannwhitneyu(sc_g, nt_scores, alternative="greater")
            auc_g = float(roc_auc_score(np.concatenate([np.zeros(len(nt_scores)), np.ones(len(sc_g))]), np.concatenate([nt_scores, sc_g])))
        guide_rows.append({
            "gene_target": g_name,
            "is_ifngr_pathway": int(g_name in ifngr_set),
            "n_cells": int(len(sc_g)),
            "mean_novelty_norm": float(sc_g.mean()),
            "median_novelty_norm": float(np.median(sc_g)),
            "mean_c_new": float(sc_g.mean()),  # synced to mixing-invariant ||(UW)_i||_2 (equals sum_u at k=1)
            "mean_c_new_sum": float(sc_sum_all25[m_g].mean()),
            "median_c_new": float(np.median(sc_g)),
            "auroc_vs_nt": auc_g,
            "cell_mwu_pval_vs_nt": float(p_mw),
            "mwu_pval_vs_nt": float(p_mw),
            "k_new_all25": int(res_all25["k_new"]),
        })
    df_g25 = pd.DataFrame(guide_rows).sort_values("mean_novelty_norm", ascending=False).reset_index(drop=True)
    df_g25["rank"] = np.arange(1, len(df_g25) + 1)
    # Exact exchangeable group-rank permutation p-value (m6): 5 prespecified IFNGR targets in top-5 of 26 groups
    top5_hits = int(df_g25.iloc[:5]["is_ifngr_pathway"].sum())
    df_g25["group_rank_exact_p"] = (1.0 / comb(len(df_g25), 5)) if top5_hits == 5 else float("nan")
    # Cell-level exploratory BH-FDR strictly across the 25 non-NT target groups vs NT
    non_nt = df_g25["gene_target"] != "NT"
    df_g25["fdr_vs_nt"] = 1.0
    df_g25.loc[non_nt, "fdr_vs_nt"] = bh_fdr(df_g25.loc[non_nt, "cell_mwu_pval_vs_nt"].values)
    df_g25.to_csv(res_path("papalexi_25guide_ranking.csv", base_dir=out_dir, mkdir=True), index=False)

    # 3-Fold Leave-One-Replicate-Out (LORO) Target-Group Generalization across rep1, rep2, rep3
    # Evaluates BOTH (a) true frozen-W_train out-of-replicate projection (fit strictly on 2 training replicates)
    # and (b) independent held-out replicate fit_calgep for full transparency alongside papalexi_loro_null.csv.
    loro_target_rows: list[dict] = []
    for held_rep in sorted(np.unique(rep_p)):
        ri_tr = nt_p[rep_p[nt_p] != held_rep]
        qi_tr = np.where(rep_p != held_rep)[0]
        qi_ho = np.where(rep_p == held_rep)[0]
        gm_lo = ref_gene_mask(Xp_all[ri_tr], min_frac=0.01)
        Xr_lo = slice_genes(Xp_all[ri_tr], gm_lo, to_dense_f64=True)
        Xq_tr = slice_genes(Xp_all[qi_tr], gm_lo)
        Xq_ho = slice_genes(Xp_all[qi_ho], gm_lo)
        Cr_lo, Hr_lo, _ = build_reference_atlas(Xr_lo, k_ref=6, seed=seed)
        sk_lo = build_reference_sketch(Xr_lo, Hr_lo, C_ref=Cr_lo, seed=seed)

        # (a) True out-of-replicate frozen-W projection: fit CalGEP strictly on the 2 training replicates
        res_tr = fit_calgep(Xq_tr, Hr_lo, ref_sketch=sk_lo, seed=seed)
        k_train = int(res_tr["k_new"])
        W_train = res_tr["H_new"]
        if k_train > 0:
            H_comb = np.vstack([Hr_lo, W_train])
            C_ho_all = fit_nnls_batch(Xq_ho, H_comb)
            U_ho_frozen = C_ho_all[:, Hr_lo.shape[0] :]
            sc_frozen = compute_novelty_score(U_ho_frozen, W_train)
        else:
            sc_frozen = np.zeros(Xq_ho.shape[0], dtype=np.float64)

        # (b) Per-replicate unsupervised fit_calgep directly on the held-out replicate
        res_ho = fit_calgep(Xq_ho, Hr_lo, ref_sketch=sk_lo, seed=seed)
        sc_ho = res_ho["novelty_score"]

        tgt_lo = tgt_p[qi_ho]
        nt_frz = sc_frozen[tgt_lo == "NT"]
        nt_ho = sc_ho[tgt_lo == "NT"]
        fold_recs = []
        for g_nm in sorted(np.unique(tgt_lo)):
            sf_g = sc_frozen[tgt_lo == g_nm]
            sh_g = sc_ho[tgt_lo == g_nm]
            auc_frz = 0.5 if g_nm == "NT" else float(roc_auc_score(np.concatenate([np.zeros(len(nt_frz)), np.ones(len(sf_g))]), np.concatenate([nt_frz, sf_g])))
            auc_ho = 0.5 if g_nm == "NT" else float(roc_auc_score(np.concatenate([np.zeros(len(nt_ho)), np.ones(len(sh_g))]), np.concatenate([nt_ho, sh_g])))
            fold_recs.append({
                "held_out_rep": held_rep,
                "gene_target": g_nm,
                "is_ifngr_pathway": int(g_nm in ifngr_set),
                "n_cells": int(len(sf_g)),
                "k_new_train": k_train,
                "k_new_held": int(res_ho["k_new"]),
                "mean_novelty_frozen": float(sf_g.mean()),
                "auroc_frozen_vs_nt": auc_frz,
                "mean_novelty_held": float(sh_g.mean()),
                "auroc_held_vs_nt": auc_ho,
            })
        df_fold = pd.DataFrame(fold_recs).sort_values("mean_novelty_frozen", ascending=False).reset_index(drop=True)
        df_fold["rank_frozen"] = np.arange(1, len(df_fold) + 1)
        n_top5_frz = int(df_fold.iloc[:5]["is_ifngr_pathway"].sum())
        df_fold["top5_ifngr_hits_frozen"] = n_top5_frz
        df_fold["rep_group_rank_exact_p_frozen"] = (1.0 / comb(len(df_fold), 5)) if n_top5_frz == 5 else float("nan")
        # Also compute rank & top-5 hits for per-replicate held-out fit
        ho_order = df_fold["mean_novelty_held"].rank(ascending=False, method="first").astype(int)
        df_fold["rank_held"] = ho_order
        n_top5_ho = int(df_fold.loc[df_fold["rank_held"] <= 5, "is_ifngr_pathway"].sum())
        df_fold["top5_ifngr_hits_held"] = n_top5_ho
        # Keep backward-compatible alias columns for reporting.py
        df_fold["top5_ifngr_hits"] = n_top5_frz
        df_fold["rep_group_rank_exact_p"] = df_fold["rep_group_rank_exact_p_frozen"]
        loro_target_rows.extend(df_fold.to_dict("records"))
    pd.DataFrame(loro_target_rows).to_csv(res_path("papalexi_loro_26target_ranking.csv", base_dir=out_dir, mkdir=True), index=False)

    # 3-Replicate Leave-One-Replicate-Out (LORO) Null Check on NT controls
    loro_rows = []
    for held_rep in sorted(np.unique(rep_p[nt_p])):
        ri_r = nt_p[rep_p[nt_p] != held_rep]
        qi_r = nt_p[rep_p[nt_p] == held_rep]
        gmr = ref_gene_mask(Xp_all[ri_r], min_frac=0.01)
        Xr_r = slice_genes(Xp_all[ri_r], gmr, to_dense_f64=True)
        Xq_r = slice_genes(Xp_all[qi_r], gmr, to_dense_f64=True)
        Cr_r, Hr_r, _ = build_reference_atlas(Xr_r, k_ref=6, seed=seed)
        sk_cell_r = build_reference_sketch(Xr_r, Hr_r, C_ref=Cr_r, seed=seed)
        sk_rb_r = build_reference_sketch(Xr_r, Hr_r, C_ref=Cr_r, ref_donors=rep_p[ri_r], seed=seed)
        res_cr = fit_calgep(Xq_r, Hr_r, ref_sketch=sk_cell_r, seed=seed)
        res_rr = fit_calgep(Xq_r, Hr_r, ref_sketch=sk_rb_r, seed=seed)
        loro_rows.append({
            "held_out_rep": held_rep, "n_ref": int(len(ri_r)), "n_q": int(len(qi_r)),
            "cell_level_k": int(res_cr["k_new"]), "cell_level_s1_tau": float(res_cr["singular_values"][0] / max(res_cr["null_threshold"], 1e-12)),
            "rep_block_k": int(res_rr["k_new"]), "rep_block_s1_tau": float(res_rr["singular_values"][0] / max(res_rr["null_threshold"], 1e-12)),
        })
    pd.DataFrame(loro_rows).to_csv(res_path("papalexi_loro_null.csv", base_dir=out_dir, mkdir=True), index=False)
    del Xp_all, Xp_ref, X_ind_nt, X_ind_ko
    gc.collect()

    print(f"[deep_bio] Saved Papalexi independent DE, 25-guide ranking, and 3-fold LORO CSVs to {out_dir}")


def run_wpm_subspace_audit(out_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Audit empirical in-subspace energy ||P R||_F^2 / ||R||_F^2 of Stage-1 NNLS residual R
    and compare post-hoc W_pm regressed on R vs explicitly orthogonalized R P^perp against held-out DE.
    """
    rows: list[dict] = []

    def _subspace_eval(cohort_name: str, X_q: np.ndarray, H_ref: np.ndarray, res: dict, gt_de: np.ndarray, canon_mask: np.ndarray | None = None) -> dict:
        C0 = fit_nnls_batch(X_q, H_ref)
        mu = np.asarray(res["mu_ref"], dtype=np.float64).ravel()
        R = X_q - C0 @ H_ref - mu[None, :]
        # Exact orthonormal basis Q of row(H_ref) via thin QR of H_ref.T
        Q, _ = np.linalg.qr(H_ref.T, mode="reduced")  # (G, K)
        R_in = (R @ Q) @ Q.T
        R_perp = R - R_in
        tot_sq = float(np.sum(R * R))
        in_frac = float(np.sum(R_in * R_in) / max(tot_sq, 1e-12))
        U = res["C_new"]
        lam = 1e-8
        G_u = U.T @ U + lam * np.eye(U.shape[1])
        W_pm_raw = np.linalg.solve(G_u, U.T @ R)
        W_pm_perp = np.linalg.solve(G_u, U.T @ R_perp)
        u_bar = U.mean(axis=0)
        agg_raw = u_bar @ W_pm_raw
        agg_perp = u_bar @ W_pm_perp
        r_raw = float(pearsonr(agg_raw, gt_de)[0])
        r_perp = float(pearsonr(agg_perp, gt_de)[0])
        if r_raw < 0:
            agg_raw, agg_perp = -agg_raw, -agg_perp
            r_raw, r_perp = -r_raw, -r_perp
        cos_w = float(np.dot(agg_raw, agg_perp) / max(np.linalg.norm(agg_raw) * np.linalg.norm(agg_perp), 1e-12))
        # Also compare against P^perp gt_de
        gt_perp = gt_de - Q @ (Q.T @ gt_de)
        r_raw_p = float(pearsonr(agg_raw, gt_perp)[0])
        r_perp_p = float(pearsonr(agg_perp, gt_perp)[0])
        rec = {
            "cohort": cohort_name,
            "n_cells": int(X_q.shape[0]),
            "n_genes": int(X_q.shape[1]),
            "k_ref": int(H_ref.shape[0]),
            "k_new": int(U.shape[1]),
            "in_subspace_energy_frac": in_frac,
            "wpm_raw_vs_perp_cos": cos_w,
            "r_raw_vs_de": r_raw,
            "r_perp_vs_de": r_perp,
            "r_raw_vs_perp_de": r_raw_p,
            "r_perp_vs_perp_de": r_perp_p,
            "canon_auroc_raw": float(roc_auc_score(canon_mask, -agg_raw)) if canon_mask is not None else float("nan"),
            "canon_auroc_perp": float(roc_auc_score(canon_mask, -agg_perp)) if canon_mask is not None else float("nan"),
        }
        return rec

    # 1. Kang PBMC Mixed 50% (held-out disjoint DE)
    rng_k = np.random.default_rng(seed)
    Xk_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    y_k = (obs_k["condition"].astype(str).values == "stimulated").astype(int)
    ctrl_k, stim_k = np.where(y_k == 0)[0], np.where(y_k == 1)[0]
    perm_ck, perm_sk = rng_k.permutation(ctrl_k), rng_k.permutation(stim_k)
    ref_k = perm_ck[:3000]
    gk = ref_gene_mask(Xk_all[ref_k], min_frac=0.01)
    Xr_k = slice_genes(Xk_all[ref_k], gk, to_dense_f64=True)
    Cr_k, Hr_k, _ = build_reference_atlas(Xr_k, k_ref=10, seed=seed)
    sk_k = build_reference_sketch(Xr_k, Hr_k, C_ref=Cr_k, seed=seed)
    q_k = np.concatenate([perm_ck[3000:4500], perm_sk[:1500]])
    Xq_k = slice_genes(Xk_all[q_k], gk, to_dense_f64=True)
    res_k = fit_calgep(Xq_k, Hr_k, ref_sketch=sk_k, seed=seed)
    de_c = slice_genes(Xk_all[perm_ck[4500:]], gk, to_dense_f64=True).mean(axis=0)
    de_s = slice_genes(Xk_all[perm_sk[1500:]], gk, to_dense_f64=True).mean(axis=0)
    rows.append(_subspace_eval("Kang_PBMC_Mix50", Xq_k, Hr_k, res_k, de_s - de_c))
    del Xk_all, Xr_k, Xq_k
    gc.collect()

    # 2. Papalexi ECCITE-seq (exact same split as deep_bio disjoint DE)
    rng_p = np.random.default_rng(seed)
    Xp_all, genes_p_all, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    rep_p = obs_p["replicate"].astype(str).values
    ifngr_set = {"IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"}
    nt_p = np.where(tgt_p == "NT")[0]
    ko_p = np.where(np.isin(tgt_p, list(ifngr_set)))[0]
    perm_cp = rng_p.permutation(nt_p)
    ref_p, held_cp = perm_cp[:1000], perm_cp[1000:]
    gp = ref_gene_mask(Xp_all[ref_p], min_frac=0.01)
    genes_p = genes_p_all[gp]
    Xr_p = slice_genes(Xp_all[ref_p], gp, to_dense_f64=True)
    Cr_p, Hr_p, _ = build_reference_atlas(Xr_p, k_ref=6, seed=seed)
    sk_p = build_reference_sketch(Xr_p, Hr_p, C_ref=Cr_p, seed=seed)
    q_p = np.concatenate([rng_p.choice(held_cp, size=600, replace=False), rng_p.choice(ko_p, size=600, replace=False)])
    Xq_p = slice_genes(Xp_all[q_p], gp, to_dense_f64=True)
    res_p = fit_calgep(Xq_p, Hr_p, ref_sketch=sk_p, seed=seed)
    used_mask = np.zeros(Xp_all.shape[0], dtype=bool)
    used_mask[ref_p] = True
    used_mask[q_p] = True
    ind_nt = np.where((tgt_p == "NT") & (~used_mask))[0]
    ind_ko = np.where(np.isin(tgt_p, list(ifngr_set)) & (~used_mask))[0]
    X_in_nt = slice_genes(Xp_all[ind_nt], gp, to_dense_f64=True)
    X_in_ko = slice_genes(Xp_all[ind_ko], gp, to_dense_f64=True)
    rep_lfcs = [
        X_in_ko[rep_p[ind_ko] == rid].mean(axis=0) - X_in_nt[rep_p[ind_nt] == rid].mean(axis=0)
        for rid in sorted(np.unique(rep_p))
        if (rep_p[ind_nt] == rid).sum() >= 20 and (rep_p[ind_ko] == rid).sum() >= 20
    ]
    ind_lfc = np.mean(np.vstack(rep_lfcs), axis=0)
    canon_set = {
        "CD74", "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1",
        "STAT1", "IRF1", "TAP1", "PSMB8", "PSMB9", "CXCL10", "GBP1", "GBP4", "WARS",
        "IDO1", "CD274", "IFI27", "IFI6", "SOCS1", "B2M", "GBP2", "APOL6", "SERPING1",
    }
    in_canon = np.array([g.upper() in canon_set for g in genes_p], dtype=int)
    # Orient W_pm so negative corresponds to repression (match ind_lfc sign)
    rows.append(_subspace_eval("Papalexi_IFNGR_KO", Xq_p, Hr_p, res_p, ind_lfc, canon_mask=in_canon))

    df_sub = pd.DataFrame(rows)
    df_sub.to_csv(res_path("wpm_subspace_audit.csv", base_dir=out_dir, mkdir=True), index=False)
    print("[wpm_subspace_audit]")
    print(df_sub.to_string(index=False))
    return df_sub


def main() -> None:
    parser = argparse.ArgumentParser(description="Biology manifold, enrichment, and signed readout diagnostics.")
    parser.add_argument(
        "--suite",
        choices=["all", "umap_enrichment", "umap_comparison", "repression_probe", "signed_r_diagnosis", "deep_bio", "wpm_subspace"],
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "umap_enrichment"):
        run_umap_and_enrichment(args.out_dir)
    if args.suite in ("all", "umap_comparison"):
        run_umap_comparison_suite(args.out_dir)
    if args.suite in ("all", "repression_probe"):
        run_repression_probe(args.out_dir)
    if args.suite in ("all", "signed_r_diagnosis"):
        run_signed_r_diagnosis(args.out_dir)
    if args.suite in ("all", "deep_bio"):
        run_deep_bio_validation_suite(args.out_dir)
    if args.suite in ("all", "wpm_subspace"):
        run_wpm_subspace_audit(args.out_dir)


if __name__ == "__main__":
    main()
