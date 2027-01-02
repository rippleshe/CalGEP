"""Pre-compute lightweight pure-CSV visual caches for all 7 CalGEP figure scripts.

Separates heavy AnnData/Scanpy/NMF computation from plotting so every figure script
under ``figures/Fig*.py`` depends strictly on ``numpy``, ``matplotlib``, and stdlib
(portable inside Tavotto's render worker with zero external dependency friction).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

FIG_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIG_DIR.parent
CACHE_DIR = FIG_DIR / "cache"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sync_result_caches() -> None:
    """Copy lightweight result CSVs needed by Figs. 2-5 and S2-S4 into figures/cache/."""
    from benchmarks.lib import res_path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    extra_copies = [
        ("null_covariate_stress.csv", "fig2_covariate_stress.csv"),
        ("donor_lodo_null_and_rare.csv", "fig2_lodo_audit.csv"),
        ("ref_q_gate_comparison.csv", "fig1_ref_q_comparison.csv"),
        ("fullgene_q_vs_sigma1_audit.csv", "fig1_fullgene_parity.csv"),
        ("fullgene_q_vs_sigma1_nb1000.csv", "fig1_fullgene_nb1000.csv"),
        ("synthetic_stress_saturation.csv", "figs2_stress_saturation.csv"),
        ("synthetic_stress_sparsity.csv", "figs2_stress_sparsity.csv"),
        ("synthetic_stress_collinear_batch.csv", "figs2_stress_collinear_batch.csv"),
        ("chemometrics_spectra_profiles.csv", "fig1_spectra_profiles.csv"),
        ("chemometrics_spectra_gate.csv", "fig1_spectra_gate.csv"),
        ("chemometrics_spectra_band.csv", "fig1_spectra_band.csv"),
        ("chemometrics_spectra_beta.csv", "fig1_spectra_beta.csv"),
        ("chemometrics_spectra_init_summary.csv", "fig1_spectra_init_summary.csv"),
        ("chemometrics_spectra_recovery.csv", "fig1_spectra_recovery.csv"),
        ("chemometrics_spectra_rank.csv", "fig1_spectra_rank.csv"),
        ("chemometrics_spectra_blind_opa.csv", "fig1_spectra_blind_opa.csv"),
        ("chemometrics_spectra_resolved.csv", "fig1_spectra_resolved.csv"),
        ("wpm_subspace_audit.csv", "fig4_wpm_subspace_audit.csv"),
        ("real_leakage_donor_stats.csv", "fig3_donor_repair.csv"),
        ("lodo_repair_vs_shrinkage.csv", "fig3_lodo_repair_vs_shrinkage.csv"),
        ("monocyte_precision_recall_audit.csv", "fig3_monocyte_pr_audit.csv"),
        ("factorial_2x2_leakage_vs_stateshift.csv", "fig3_factorial_2x2.csv"),
        ("spikein_ground_truth_recovery.csv", "fig3_spikein_recovery.csv"),
        ("kang_stim_confusion_5seed.csv", "fig3_kang_confusion_5seed.csv"),
        ("papalexi_25guide_ranking.csv", "fig5_papalexi_25guide.csv"),
        ("papalexi_loro_26target_ranking.csv", "fig5_papalexi_loro.csv"),
        ("cpu_sparse_scaling.csv", "figS1_cpu_sparse_scaling.csv"),
        ("prevalence_bbp_frontier.csv", "figS2_prevalence_frontier.csv"),
        ("overlap_boundary_sweep.csv", "figS2_overlap_sweep.csv"),
        ("ortho_beta_multicohort_sensitivity.csv", "figS2_beta_sensitivity.csv"),
        ("multiprog_rank_confusion.csv", "figS4_rank_confusion.csv"),
        ("donor_count_power.csv", "figS4_donor_power.csv"),
    ]
    for src, dst in extra_copies:
        src_p = res_path(src)
        if src_p.exists():
            shutil.copyfile(src_p, CACHE_DIR / dst)
    print(f"  Synced {len(extra_copies)} result CSVs into {CACHE_DIR}", flush=True)


if __name__ == "__main__" and "--results-only" in sys.argv:
    sync_result_caches()
    sys.exit(0)

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import beta as beta_dist
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def _as_csr(X):
    return X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)


from benchmarks.lib import res_path
from benchmarks.lib.baselines import (
    fit_2step_resnmf,
    fit_calgep_fixed_k,
    fit_fixed_h_mcr_als,
    fit_inmf_liger,
    fit_joint_mu_nmf,
    fit_residual_svd,
    screenot_k,
)
from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch


def _compute_umap(X_dense_or_csr, seed: int = 0) -> np.ndarray:
    """Compute clean reproducible 2D UMAP on log-normalized expression matrix."""
    a = ad.AnnData(X=X_dense_or_csr.copy())
    n_pcs = min(25, a.n_obs - 2, a.n_vars - 2)
    sc.tl.pca(a, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(a, n_neighbors=15, n_pcs=n_pcs, random_state=seed)
    sc.tl.umap(a, min_dist=0.35, random_state=seed)
    return np.asarray(a.obsm["X_umap"], dtype=np.float64)


def _fit_ref_nmf(X_ref, k_ref: int = 10, seed: int = 0) -> np.ndarray:
    nmf = NMF(n_components=k_ref, init="nndsvda", max_iter=300, random_state=seed)
    nmf.fit(X_ref)
    H = np.asarray(nmf.components_, dtype=np.float64)
    return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)


def _predict_ct(C_tr: np.ndarray, ct_tr: np.ndarray, C_te: np.ndarray, seed: int = 42) -> np.ndarray:
    """Exact reference-normalized logistic regression lineage transfer (mirrors metrics.eval_ct_transfer)."""
    if np.any(C_tr < 0.0) or np.any(C_te < 0.0):
        X_tr = C_tr / (np.linalg.norm(C_tr, axis=1, keepdims=True) + 1e-12)
        X_te = C_te / (np.linalg.norm(C_te, axis=1, keepdims=True) + 1e-12)
    else:
        X_tr = C_tr / (C_tr.sum(axis=1, keepdims=True) + 1e-12)
        X_te = C_te / (C_te.sum(axis=1, keepdims=True) + 1e-12)
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(X_tr, ct_tr)
    return clf.predict(X_te)


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def build_fig1_and_s1_caches() -> None:
    print("[1/5] Building Fig 1 & Fig S1 UMAP caches (Kang null + Kang predicted lineages + Zheng 68k null)...", flush=True)
    adata = ad.read_h5ad(REPO_ROOT / "data" / "raw" / "kang_pbmc.h5ad")
    X = adata.X.tocsr()
    cond = adata.obs["condition"].astype(str).values
    cts = adata.obs["cell_type"].astype(str).values

    rng = np.random.default_rng(0)
    ctrl_idx = np.where(cond == "control")[0]
    stim_idx = np.where(cond == "stimulated")[0]
    rng.shuffle(ctrl_idx)
    rng.shuffle(stim_idx)

    ref_idx = ctrl_idx[:4000]
    null_idx = ctrl_idx[4000:5500]
    clf_idx = ctrl_idx[5500:7000]
    stim_q_idx = stim_idx[:1500]

    X_ref = X[ref_idx]
    keep = np.asarray((X_ref > 0).mean(axis=0)).ravel() >= 0.01
    X_ref = X_ref[:, keep]
    X_ref_dense = X_ref.toarray().astype(np.float64)
    X_null = X[null_idx][:, keep]
    X_null_dense = X_null.toarray().astype(np.float64)

    H_ref = _fit_ref_nmf(X_ref, k_ref=10, seed=0)
    C_ref = fit_nnls_batch(X_ref, H_ref)
    sketch = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, seed=0)
    mu_ref = np.asarray(X_ref.mean(axis=0), dtype=np.float64).ravel() - C_ref.mean(axis=0) @ H_ref

    # ---- Row 1: Pure healthy PBMC null (1,500 cells) across 4 methods ----
    # Unified basis-invariant physical metric: ||x_hat_new_i||_2 / ||x_i||_2 * 100 (% expr. norm)
    x_null_norms = np.maximum(np.linalg.norm(X_null_dense, axis=1), 1e-12)

    res_cal = fit_calgep(X_null, H_ref, ref_sketch=sketch, alpha=0.01, seed=0)
    k_cal = int(res_cal["k_new"])
    if k_cal > 0:
        x_cal_new = res_cal["C_new"] @ res_cal["H_new"]
        cal_score = 100.0 * np.linalg.norm(x_cal_new, axis=1) / x_null_norms
    else:
        cal_score = np.zeros(X_null.shape[0], dtype=np.float64)

    C0 = fit_nnls_batch(X_null, H_ref)
    R0 = X_null_dense - C0 @ H_ref - mu_ref[None, :]
    k_scr, _, _, _ = screenot_k(R0, k_cap=10)
    res_scr = fit_residual_svd(X_null_dense, H_ref, k_new=max(k_scr, 1), seed=0, mu_ref=mu_ref)
    x_scr_new = res_scr["C_new"] @ res_scr["H_raw"]
    scr_score = 100.0 * np.linalg.norm(x_scr_new, axis=1) / x_null_norms

    res_jmu = fit_joint_mu_nmf(X_null_dense, H_ref, k_new=1, n_iter=120, seed=0, mu_ref=mu_ref, C_ref0=C0)
    x_jmu_new = res_jmu["C_new"] @ res_jmu["H_raw"]
    jmu_score = 100.0 * np.linalg.norm(x_jmu_new, axis=1) / x_null_norms

    res_inmf_null = fit_inmf_liger(X_ref_dense, X_null_dense, H_ref, k_extra=1, n_iter=60, seed=0)
    k_ref_h = H_ref.shape[0]
    x_inmf_new = res_inmf_null["C_new"][:, k_ref_h:] @ res_inmf_null["H_raw"][k_ref_h:, :]
    inmf_score = 100.0 * np.linalg.norm(x_inmf_new, axis=1) / x_null_norms

    print(
        f"  Fig1 Kang null (% expr. norm, median): CalGEP={np.median(cal_score):.1f}%, "
        f"ScreeNOT={np.median(scr_score):.1f}%, Joint-MU={np.median(jmu_score):.1f}%, iNMF={np.median(inmf_score):.1f}%",
        flush=True,
    )

    umap_xy = _compute_umap(X_null, seed=0)
    pd.DataFrame({
        "umap1": umap_xy[:, 0],
        "umap2": umap_xy[:, 1],
        "cell_type": cts[null_idx],
        "screenot_score": scr_score,
        "jointmu_score": jmu_score,
        "inmf_score": inmf_score,
        "calgep_score": cal_score,
    }).to_csv(CACHE_DIR / "fig1_healthy_null_umap.csv", index=False)

    # ---- Row 2: IFN-beta stimulated PBMC (1,500 cells) predicted reference lineages ----
    X_clf = X[clf_idx][:, keep]
    X_clf_dense = X_clf.toarray().astype(np.float64)
    ct_clf = cts[clf_idx]
    C_clf_ref = fit_nnls_batch(X_clf, H_ref)

    X_stim = X[stim_q_idx][:, keep]
    X_stim_dense = X_stim.toarray().astype(np.float64)
    ct_stim = cts[stim_q_idx]

    C0_stim = fit_nnls_batch(X_stim, H_ref)
    res_cal_s = fit_calgep(X_stim, H_ref, ref_sketch=sketch, alpha=0.01, ortho_beta=1.0, seed=0)
    k_s = max(int(res_cal_s["k_new"]), 2)
    res_b0_s = fit_calgep_fixed_k(X_stim, H_ref, k_new=k_s, C_ref0=C0_stim, mu_ref=mu_ref, ortho_beta=0.0, seed=0)
    res_inmf_s = fit_inmf_liger(X_ref_dense, X_stim_dense, H_ref, k_extra=2, n_iter=60, seed=0)
    C_clf_inmf = fit_nnls_batch(X_clf_dense, res_inmf_s["W"] + res_inmf_s["V_r"])

    pred_cal = _predict_ct(C_clf_ref, ct_clf, res_cal_s["C_ref"], seed=42)
    pred_nnls = _predict_ct(C_clf_ref, ct_clf, C0_stim, seed=42)
    pred_b0 = _predict_ct(C_clf_ref, ct_clf, res_b0_s["C_ref"], seed=42)
    pred_inmf = _predict_ct(C_clf_inmf, ct_clf, res_inmf_s["C_ref"], seed=42)

    stim_umap = _compute_umap(X_stim, seed=0)
    pd.DataFrame({
        "umap1": stim_umap[:, 0],
        "umap2": stim_umap[:, 1],
        "true_ct": ct_stim,
        "pred_calgep": pred_cal,
        "pred_nnls": pred_nnls,
        "pred_unreg": pred_b0,
        "pred_inmf": pred_inmf,
    }).to_csv(CACHE_DIR / "fig1_kang_pred_umap.csv", index=False)

    cd14_mask = ct_stim == "CD14+Mono"
    pred_stats = {}
    for key, pr in [
        ("calgep", pred_cal),
        ("nnls", pred_nnls),
        ("unreg", pred_b0),
        ("inmf", pred_inmf),
    ]:
        cd14_rec = float(np.mean(pr[cd14_mask] == "CD14+Mono"))
        cd14_to_fcgr = float(np.mean(pr[cd14_mask] == "FCGR3A+Mono"))
        mf1 = float(f1_score(ct_stim, pr, average="macro"))
        acc = float(np.mean(pr == ct_stim))
        pred_stats[key] = {
            "cd14_acc": cd14_rec,
            "cd14_to_fcgr3a": cd14_to_fcgr,
            "macro_f1": mf1,
            "acc": acc,
        }
        print(f"  Fig1 Row2 [{key:6s}] CD14+ rec={cd14_rec:.3f} (->FCGR3A+ {cd14_to_fcgr:.3f}), Macro-F1={mf1:.3f}, Acc={acc:.3f}", flush=True)

    (CACHE_DIR / "fig1_meta.json").write_text(
        json.dumps({
            "k_screenot": int(k_scr),
            "k_jointmu": 1,
            "k_inmf": 1,
            "k_calgep": int(k_cal),
            "k_stim_calgep": int(res_cal_s["k_new"]),
            "pred_stats": pred_stats,
        }, indent=2),
        encoding="utf-8",
    )

    shutil.copyfile(res_path("umap_multimethod_kang.csv"), CACHE_DIR / "fig1_kang_multimethod_umap.csv")
    shutil.copyfile(res_path("biology_umap_coords.csv"), CACHE_DIR / "fig1_kang_dual_umap.csv")

    # ---- External untouched Zheng 68k PBMC null UMAP (symmetric 4 methods, % expr. norm) ----
    ad_z = ad.read_h5ad(REPO_ROOT / "data" / "raw" / "zheng_68k_pbmc.h5ad")
    rng_z = np.random.default_rng(7)
    z_all = rng_z.permutation(ad_z.n_obs)
    X_z_ref = ad_z.X.tocsr()[z_all[:4000]]
    keep_z = np.asarray((X_z_ref > 0).mean(axis=0)).ravel() >= 0.01
    X_z_ref = X_z_ref[:, keep_z]
    X_z_ref_d = X_z_ref.toarray().astype(np.float64)
    X_z_q = ad_z.X.tocsr()[z_all[4000:5500]][:, keep_z]
    X_z_qd = X_z_q.toarray().astype(np.float64)
    x_z_norms = np.maximum(np.linalg.norm(X_z_qd, axis=1), 1e-12)

    H_z = _fit_ref_nmf(X_z_ref, k_ref=10, seed=0)
    C_z_ref = fit_nnls_batch(X_z_ref, H_z)
    sk_z = build_reference_sketch(X_z_ref, H_z, C_ref=C_z_ref, seed=0)
    res_z_cal = fit_calgep(X_z_q, H_z, ref_sketch=sk_z, alpha=0.01, seed=0)
    k_z_cal = int(res_z_cal["k_new"])
    if k_z_cal > 0:
        x_z_cal_new = res_z_cal["C_new"] @ res_z_cal["H_new"]
        z_cal_score = 100.0 * np.linalg.norm(x_z_cal_new, axis=1) / x_z_norms
    else:
        z_cal_score = np.zeros(X_z_q.shape[0], dtype=np.float64)

    C_z0 = fit_nnls_batch(X_z_q, H_z)
    mu_z = np.asarray(X_z_ref.mean(axis=0), dtype=np.float64).ravel() - C_z_ref.mean(axis=0) @ H_z
    R_z0 = X_z_qd - C_z0 @ H_z - mu_z[None, :]
    k_z_scr, _, _, _ = screenot_k(R_z0, k_cap=10)
    res_z_scr = fit_residual_svd(X_z_qd, H_z, k_new=max(k_z_scr, 1), seed=0, mu_ref=mu_z)
    z_scr_score = 100.0 * np.linalg.norm(res_z_scr["C_new"] @ res_z_scr["H_raw"], axis=1) / x_z_norms

    res_z_jmu = fit_joint_mu_nmf(X_z_qd, H_z, k_new=1, n_iter=120, seed=0, mu_ref=mu_z, C_ref0=C_z0)
    z_jmu_score = 100.0 * np.linalg.norm(res_z_jmu["C_new"] @ res_z_jmu["H_raw"], axis=1) / x_z_norms

    res_z_inmf = fit_inmf_liger(X_z_ref_d, X_z_qd, H_z, k_extra=1, n_iter=60, seed=0)
    k_ref_z = H_z.shape[0]
    z_inmf_score = 100.0 * np.linalg.norm(
        res_z_inmf["C_new"][:, k_ref_z:] @ res_z_inmf["H_raw"][k_ref_z:, :], axis=1
    ) / x_z_norms

    print(
        f"  Fig1 Zheng-68k null (% expr. norm, median): CalGEP={np.median(z_cal_score):.1f}%, "
        f"ScreeNOT={np.median(z_scr_score):.1f}%, Joint-MU={np.median(z_jmu_score):.1f}%, iNMF={np.median(z_inmf_score):.1f}%",
        flush=True,
    )

    z_umap = _compute_umap(X_z_q, seed=0)
    pd.DataFrame({
        "umap1": z_umap[:, 0],
        "umap2": z_umap[:, 1],
        "screenot_score": z_scr_score,
        "jointmu_score": z_jmu_score,
        "inmf_score": z_inmf_score,
        "calgep_score": z_cal_score,
    }).to_csv(CACHE_DIR / "fig2_zheng68k_null_umap.csv", index=False)

    (CACHE_DIR / "fig2_meta.json").write_text(
        json.dumps({
            "zheng_k_screenot": int(k_z_scr),
            "zheng_k_jointmu": 1,
            "zheng_k_inmf": 1,
            "zheng_k_calgep": int(k_z_cal),
        }, indent=2),
        encoding="utf-8",
    )


def build_fig2_multicohort_caches() -> None:
    print("[2/5] Building cross-tissue UMAP caches (Baron acinar + Papalexi KO)...", flush=True)
    shutil.copyfile(res_path("umap_multicohort_baron_acinar.csv"), CACHE_DIR / "fig2_baron_acinar_umap.csv")
    shutil.copyfile(res_path("umap_multicohort_papalexi_ko.csv"), CACHE_DIR / "fig2_papalexi_ko_umap.csv")


def build_fig3_dictionary_caches() -> None:
    print("[3/5] Building Fig 3 caches (4-method H_n de-theft + 10x2 cross-overlap + multi-tissue dotplot)...", flush=True)
    ad_k = ad.read_h5ad(REPO_ROOT / "data" / "raw" / "kang_pbmc.h5ad")
    X = ad_k.X.tocsr()
    cond = ad_k.obs["condition"].astype(str).values
    cts = ad_k.obs["cell_type"].astype(str).values

    rng = np.random.default_rng(0)
    ctrl_idx = np.where(cond == "control")[0]
    stim_idx = np.where(cond == "stimulated")[0]
    rng.shuffle(ctrl_idx)
    rng.shuffle(stim_idx)
    ref_idx = ctrl_idx[:4000]
    q_idx = np.concatenate([ctrl_idx[4000:5500], stim_idx[:1500]])

    X_ref = X[ref_idx]
    keep = np.asarray((X_ref > 0).mean(axis=0)).ravel() >= 0.01
    genes_k = np.asarray(ad_k.var_names.astype(str))[keep]
    gmap_k = {g: i for i, g in enumerate(genes_k)}
    X_ref = X_ref[:, keep]
    X_q = X[q_idx][:, keep]
    X_q_dense = X_q.toarray().astype(np.float64)

    H_ref = _fit_ref_nmf(X_ref, k_ref=10, seed=0)
    C_ref = fit_nnls_batch(X_ref, H_ref)
    sketch = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, seed=0)
    mu_ref = np.asarray(X_ref.mean(axis=0), dtype=np.float64).ravel() - C_ref.mean(axis=0) @ H_ref
    C0_q = fit_nnls_batch(X_q, H_ref)

    # Clean dominant cell-type label per reference program
    ct_ref = cts[ref_idx]
    unique_cts = sorted(np.unique(ct_ref))
    ct_means = np.vstack([C_ref[ct_ref == c].mean(axis=0) for c in unique_cts])
    short_map = {
        "CD14+Mono": "CD14+ Mono",
        "FCGR3A+Mono": "FCGR3A+ Mono",
        "Dendritic": "DC",
        "CD4T": "CD4+ T",
        "CD8T": "CD8+ T",
        "B": "B",
        "NK": "NK",
    }
    raw_doms = [short_map.get(unique_cts[int(np.argmax(ct_means[:, k]))], f"R{k+1}") for k in range(10)]
    counts: dict[str, int] = {}
    for d in raw_doms:
        counts[d] = counts.get(d, 0) + 1
    seen_now: dict[str, int] = {}
    ref_labels = []
    for d in raw_doms:
        seen_now[d] = seen_now.get(d, 0) + 1
        ref_labels.append(f"{d} {seen_now[d]}" if counts[d] > 1 else d)

    # Fit 5 frozen-H methods on identical H_ref & query X_q (k_new = 2)
    res_cal = fit_calgep(X_q, H_ref, ref_sketch=sketch, alpha=0.01, ortho_beta=1.0, seed=0)
    k_det = max(int(res_cal["k_new"]), 2)
    res_mcr = fit_fixed_h_mcr_als(X_q_dense, H_ref, k_new=k_det, n_iter=35, tol=1e-4, seed=0, mu_ref=mu_ref, C_ref0=C0_q)
    res_b0 = fit_calgep_fixed_k(X_q, H_ref, k_new=k_det, C_ref0=C0_q, mu_ref=mu_ref, ortho_beta=0.0, seed=0)
    res_jmu = fit_joint_mu_nmf(X_q_dense, H_ref, k_new=k_det, n_iter=120, seed=0, mu_ref=mu_ref, C_ref0=C0_q)
    res_2s = fit_2step_resnmf(X_q_dense, H_ref, k_new=k_det, max_iter=120, seed=0, mu_ref=mu_ref, C_ref0=C0_q)

    def _norm_and_orient(H_raw: np.ndarray) -> np.ndarray:
        Hn = np.asarray(H_raw, dtype=np.float64)
        Hn = Hn / np.maximum(np.linalg.norm(Hn, axis=1, keepdims=True), 1e-12)
        mye_idx = [gmap_k[g] for g in ("CXCL10", "APOBEC3A", "IDO1", "RSAD2") if g in gmap_k]
        lym_idx = [gmap_k[g] for g in ("ISG15", "IFI6", "IFIT3", "IFIT1") if g in gmap_k]
        s0 = float(Hn[0, mye_idx].sum() - Hn[0, lym_idx].sum())
        s1 = float(Hn[1, mye_idx].sum() - Hn[1, lym_idx].sum())
        if s1 > s0:
            Hn = Hn[[1, 0]]
        return Hn

    method_H = {
        "CalGEP": _norm_and_orient(res_cal["H_new"]),
        "FixedHMCR": _norm_and_orient(res_mcr["H_raw"]),
        "Unreg": _norm_and_orient(res_b0["H_raw"]),
        "JointMU": _norm_and_orient(res_jmu["H_raw"]),
        "ResNMF2Step": _norm_and_orient(res_2s["H_raw"]),
    }

    # Order 10 frozen reference programs by Unreg cross-overlap descending
    cos_b0 = H_ref @ method_H["Unreg"].T
    ref_ord = np.argsort(-cos_b0.max(axis=1))
    H_ref_ord = H_ref[ref_ord]
    ref_labels_ord = [ref_labels[i] for i in ref_ord]

    # 18-gene panel: 8 genuine IFN markers + 10 reference backbone genes prone to theft
    ifn_mye = [g for g in ("CXCL10", "APOBEC3A", "IDO1", "RSAD2") if g in gmap_k]
    ifn_lym = [g for g in ("ISG15", "IFI6", "IFIT3", "IFIT1") if g in gmap_k]
    backbone = [g for g in ("FTH1", "FTL", "B2M", "HLA-DRA", "RPL13", "RPL21", "RPS2", "RPS18", "RPS6", "RPL13A") if g in gmap_k]
    panel_genes = ifn_mye + ifn_lym + backbone
    panel_groups = (["IFN_Myeloid"] * len(ifn_mye)) + (["IFN_Lymphoid"] * len(ifn_lym)) + (["Ref_Backbone"] * len(backbone))

    hn_rows = []
    for m_name, Hn in method_H.items():
        for g_j, (g_name, g_grp) in enumerate(zip(panel_genes, panel_groups)):
            col_i = gmap_k[g_name]
            hn_rows.append({
                "method": m_name,
                "gene_idx": g_j,
                "gene": g_name,
                "gene_group": g_grp,
                "ref_max": float(H_ref[:, col_i].max()),
                "n1_myeloid": float(Hn[0, col_i]),
                "n2_lymphoid": float(Hn[1, col_i]),
            })
    pd.DataFrame(hn_rows).to_csv(CACHE_DIR / "fig3_4method_hn.csv", index=False)

    cross_rows = []
    meta_cross = {}
    for m_name, Hn in method_H.items():
        C_ov = H_ref_ord @ Hn.T  # (10, 2)
        meta_cross[m_name] = {
            "max_cos": float(C_ov.max()),
            "mean_cos": float(C_ov.mean()),
            "backbone_sum": float(sum(Hn[:, gmap_k[g]].sum() for g in backbone)),
            "ifn_sum": float(sum(Hn[:, gmap_k[g]].sum() for g in (ifn_mye + ifn_lym))),
        }
        print(
            f"  Fig3 [{m_name:11s}] max_cos={C_ov.max():.3f}, mean_cos={C_ov.mean():.3f}, "
            f"backbone_sum={meta_cross[m_name]['backbone_sum']:.3f}, ifn_sum={meta_cross[m_name]['ifn_sum']:.3f}",
            flush=True,
        )
        for r_i in range(10):
            cross_rows.append({
                "method": m_name,
                "ref_idx": r_i,
                "ref_label": ref_labels_ord[r_i],
                "cos_n1": float(C_ov[r_i, 0]),
                "cos_n2": float(C_ov[r_i, 1]),
            })
    pd.DataFrame(cross_rows).to_csv(CACHE_DIR / "fig3_4method_cross.csv", index=False)
    (CACHE_DIR / "fig3_4method_meta.json").write_text(json.dumps(meta_cross, indent=2), encoding="utf-8")

    # Multi-tissue prior-free discovered marker dotplot (for Fig S3a)
    ad_p = ad.read_h5ad(REPO_ROOT / "data" / "raw" / "pancreas.h5ad")
    if ad_p.raw is not None:
        raw_idx = [ad_p.raw.var_names.get_loc(g) for g in ad_p.var_names]
        X_p_raw = _as_csr(ad_p.raw.X)[:, raw_idx]
        ad_p = ad.AnnData(X=X_p_raw, obs=ad_p.obs.copy(), var=ad_p.var.copy())
    ad_baron = ad_p[ad_p.obs["sample"].astype(str) == "Baron"].copy()
    ct_b = ad_baron.obs["celltype"].astype(str).values
    seen_mask = np.isin(ct_b, ["alpha", "beta", "delta", "gamma", "ductal"])
    acinar_mask = ct_b == "acinar"
    baron_genes_sel = [g for g in ["CELA3B", "PLA2G1B", "CELA2A", "CPB1"] if g in set(ad_baron.var_names)]

    kang_mye_genes = [g for g in ["CXCL10", "APOBEC3A", "IDO1", "RSAD2"] if g in set(ad_k.var_names)]
    kang_lym_genes = [g for g in ["ISG15", "IFI6", "IFIT3", "IFIT1"] if g in set(ad_k.var_names)]

    all_genes = kang_mye_genes + kang_lym_genes + baron_genes_sel
    gene_modules = (
        ["Myeloid IFN"] * len(kang_mye_genes)
        + ["Lymphoid ISG"] * len(kang_lym_genes)
        + ["Unseen Acinar"] * len(baron_genes_sel)
    )
    k_mye_cts = {"CD14+Mono", "FCGR3A+Mono", "Dendritic"}
    k_lym_cts = {"CD4T", "CD8T", "B", "NK"}
    k_cond = ad_k.obs["condition"].astype(str).values
    k_ct = ad_k.obs["cell_type"].astype(str).values

    group_specs = [
        ("PBMC unstim.", ad_k, k_cond == "control"),
        ("PBMC myeloid IFN", ad_k, (k_cond == "stimulated") & np.isin(k_ct, list(k_mye_cts))),
        ("PBMC lymphoid IFN", ad_k, (k_cond == "stimulated") & np.isin(k_ct, list(k_lym_cts))),
        ("Pancreas seen", ad_baron, seen_mask),
        ("Pancreas acinar", ad_baron, acinar_mask),
    ]
    dot_rows = []
    for g_idx, (grp_name, ad_obj, mask) in enumerate(group_specs):
        vset = set(ad_obj.var_names.astype(str))
        X_sub = _as_csr(ad_obj.X)[mask]
        v_map = {str(v): i for i, v in enumerate(ad_obj.var_names.astype(str))}
        for j, (gene, mod) in enumerate(zip(all_genes, gene_modules)):
            if gene in vset:
                col_vals = X_sub[:, v_map[gene]].toarray().ravel()
                pct = float(np.mean(col_vals > 0.0))
                mean_v = float(np.mean(col_vals))
                present = 1
            else:
                pct, mean_v, present = np.nan, np.nan, 0
            dot_rows.append({
                "group_idx": g_idx,
                "group": grp_name,
                "gene_idx": j,
                "gene": gene,
                "module": mod,
                "pct_expr": pct,
                "mean_expr": mean_v,
                "present": present,
            })
    df_dot = pd.DataFrame(dot_rows)
    df_dot["scaled_expr"] = np.nan
    for gene, gdf in df_dot.groupby("gene"):
        valid = gdf["present"] == 1
        vals = gdf.loc[valid, "mean_expr"].to_numpy(float)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        df_dot.loc[gdf.index[valid], "scaled_expr"] = (vals - vmin) / max(vmax - vmin, 1e-8)
    df_dot.to_csv(CACHE_DIR / "fig3_multitissue_dotplot.csv", index=False)


def build_fig4_biology_caches() -> None:
    print("[4/5] Building Fig 4 caches (Papalexi 26-guide cliff + core 8-guide heatmap + Hallmark + DE)...", flush=True)
    ad_p = ad.read_h5ad(REPO_ROOT / "data" / "raw" / "papalexi_eccite.h5ad")
    df_rk = pd.read_csv(res_path("papalexi_25guide_ranking.csv")).sort_values("mean_novelty_norm", ascending=False).reset_index(drop=True)

    cand_genes = ["CD74", "HLA-DRA", "TAP1", "GBP1", "GBP5", "WARS", "CXCL10", "IRF1", "STAT1", "PSMB9"]
    v_map = {str(v): i for i, v in enumerate(ad_p.var_names.astype(str))}
    sel_genes = [g for g in cand_genes if g in v_map]
    X_p = _as_csr(ad_p.X)
    gt_col = ad_p.obs["gene_target"].astype(str).values
    nt_mask = gt_col == "NT"
    nt_means = {g: float(np.mean(X_p[nt_mask, v_map[g]].toarray().ravel())) for g in sel_genes}
    nt_sds = {g: max(float(np.std(X_p[nt_mask, v_map[g]].toarray().ravel())), 0.15) for g in sel_genes}

    hm_rows = []
    for r_i, row in df_rk.iterrows():
        gt = str(row["gene_target"])
        gmask = gt_col == gt
        for c_i, g in enumerate(sel_genes):
            v_g = X_p[gmask, v_map[g]].toarray().ravel()
            delta = float(np.mean(v_g) - nt_means[g])
            pct_g = float(np.mean(v_g > 0.0))
            hm_rows.append({
                "guide_rank": int(r_i),
                "gene_target": gt,
                "is_ifngr_pathway": int(row["is_ifngr_pathway"]),
                "mean_c_new": float(row["mean_c_new"]),
                "gene_idx": c_i,
                "gene": g,
                "delta_vs_nt": delta,
                "z_vs_nt": delta / nt_sds[g],
                "pct_expr": pct_g,
            })
    pd.DataFrame(hm_rows).to_csv(CACHE_DIR / "fig4_papalexi_guide_heatmap.csv", index=False)

    df_de = pd.read_csv(res_path("papalexi_independent_de_genes.csv"))
    x_de = df_de["ind_rep_logfc"].to_numpy(float)
    y_de = df_de["h_signed"].to_numpy(float)
    if float(np.corrcoef(x_de, y_de)[0, 1]) < 0.0:
        y_de = -y_de
    pd.DataFrame({
        "gene": df_de["gene"],
        "logfc": x_de,
        "h_signed": y_de,
        "is_canonical": df_de["is_canonical_ifngr_target"].astype(int),
    }).to_csv(CACHE_DIR / "fig4_papalexi_de_scatter.csv", index=False)

    df_hm = pd.read_csv(res_path("biology_enrichment_hallmark_rank.csv"))
    prog_specs = [
        ("Kang_Lymphoid_CoreISG", "Activated (+)", "PBMC lymph."),
        ("Kang_Myeloid_Chemokine", "Activated (+)", "PBMC myel."),
        ("Papalexi_IFNGR_KO", "Repressed (-)", "CRISPR KO"),
    ]
    sel_pathways = [
        ("Interferon Alpha Response", "Interferon alpha"),
        ("Interferon Gamma Response", "Interferon gamma"),
        ("TNF-alpha Signaling via NF-kB", "TNF-α / NF-κB"),
        ("Inflammatory Response", "Inflammatory resp."),
        ("heme Metabolism", "Heme metabolism"),
        ("Allograft Rejection", "Allograft rejection"),
        ("IL-6/JAK/STAT3 Signaling", "IL-6 / JAK / STAT3"),
    ]
    dot_hm = []
    for p_i, (pk, pdir, plbl) in enumerate(prog_specs):
        sub_p = df_hm[(df_hm["program"] == pk) & (df_hm["direction"] == pdir)]
        for pw_i, (pw_raw, pw_lbl) in enumerate(sel_pathways):
            row = sub_p[sub_p["pathway"].str.lower() == pw_raw.lower()]
            if len(row) > 0:
                fdr = max(float(row["fdr"].iloc[0]), 1e-30)
                auroc = float(row["rank_auroc"].iloc[0])
                dot_hm.append({
                    "prog_idx": p_i,
                    "prog_label": plbl,
                    "pw_idx": pw_i,
                    "pathway": pw_lbl,
                    "rank_auroc": auroc,
                    "fdr": fdr,
                    "neg_log10_fdr": float(-np.log10(fdr)),
                })
    pd.DataFrame(dot_hm).to_csv(CACHE_DIR / "fig4_hallmark_dotplot.csv", index=False)


def build_supp_caches() -> None:
    print("[5/5] Exporting supplementary caches (Theorems 1-3 + 800-null continuous calibration curve)...", flush=True)
    copies = [
        ("theory_prop1_leakage_paradox.csv", "figS1_prop1.csv"),
        ("theory_prop2a_centering_rank1.csv", "figS1_prop2a.csv"),
        ("theory_prop2b_3_anchor_phase.csv", "figS1_prop3.csv"),
        ("theory_real_anchor_energy.csv", "figS1_real_anchor.csv"),
    ]
    for src, dst in copies:
        shutil.copyfile(res_path(src), CACHE_DIR / dst)

    # Aggregate 800-null calibration curve across 4 atlases + pooled ScreeNOT
    df_cal = pd.read_csv(res_path("calibration_fpr_alpha_curve.csv"))
    alphas = [
        (0.005, "fp_0p005"),
        (0.010, "fp_0p010"),
        (0.020, "fp_0p020"),
        (0.050, "fp_0p050"),
        (0.100, "fp_0p100"),
        (0.200, "fp_0p200"),
        (0.300, "fp_0p300"),
        (0.500, "fp_0p500"),
    ]
    rows = []
    for ds_name, gdf in df_cal.groupby("dataset"):
        n_tot = int(len(gdf))
        scr_valid = gdf["screenot_fp"].dropna()
        scr_fpr = float(scr_valid.mean()) if len(scr_valid) > 0 else np.nan
        for a_val, col in alphas:
            k_fp = int(gdf[col].sum())
            lo, hi = _clopper_pearson_ci(k_fp, n_tot)
            rows.append({
                "dataset": str(ds_name),
                "alpha": a_val,
                "n": n_tot,
                "k_fp": k_fp,
                "fpr": k_fp / n_tot,
                "ci_lo": lo,
                "ci_hi": hi,
                "screenot_fpr": scr_fpr,
            })
    # Also add pooled 800-null curve
    n_all = int(len(df_cal))
    scr_all = float(df_cal["screenot_fp"].dropna().mean())
    for a_val, col in alphas:
        k_fp = int(df_cal[col].sum())
        lo, hi = _clopper_pearson_ci(k_fp, n_all)
        rows.append({
            "dataset": "Pooled_800",
            "alpha": a_val,
            "n": n_all,
            "k_fp": k_fp,
            "fpr": k_fp / n_all,
            "ci_lo": lo,
            "ci_hi": hi,
            "screenot_fpr": scr_all,
        })
    pd.DataFrame(rows).to_csv(CACHE_DIR / "figS2_fpr_curve.csv", index=False)
    print(f"  FigS2d 800-null calibration aggregated: {len(df_cal)} rows, ScreeNOT pooled FPR={scr_all:.3f}", flush=True)

    # Export exact seed-0 blind-OPA synthetic concentration parity matching fig1_spectra_resolved.csv
    from benchmarks.chemometrics_spectra_audit import make_spectral_dictionary, simulate_spectral_cohort
    from calgep.solver import _run_anchored_cone_hals

    H_b, Wt_b, _ = make_spectral_dictionary(g=512, anchor_mode="exact_compact", overlap_level=0.55)
    sim = simulate_spectral_cohort(
        H_b, Wt_b, n_ref=400, n_q=300, l_true=1,
        amp=1.6, frac_active=0.50, coupled_precursor=True,
        noise_sigma=0.045, ar_phi=0.55, seed=6000,
    )
    X_s, C_tr, U_tr = sim["X"], sim["C_q_true"], sim["U_true"]
    act_s = U_tr[:, 0] > 0.0
    C0_s = fit_nnls_batch(X_s, H_b)
    mu0_s = np.zeros(X_s.shape[1], dtype=np.float64)
    row_i = int(np.argsort(-np.linalg.norm(X_s - C0_s @ H_b, axis=1))[0])
    w0_s = np.maximum(X_s[row_i], 0.0).copy()
    w0_s /= max(float(np.linalg.norm(w0_s)), 1e-12)
    u0_s = np.maximum(X_s @ w0_s, 1e-6)[:, None]
    H_mcr_s = w0_s[None, :].copy()
    for _ in range(45):
        C_all_s = fit_nnls_batch(X_s, np.vstack([H_b, H_mcr_s]))
        Cr_ms, Cn_ms = C_all_s[:, :3], C_all_s[:, 3:]
        den_s = max(float(np.dot(Cn_ms[:, 0], Cn_ms[:, 0])), 1e-12)
        H_mcr_s = np.maximum((Cn_ms[:, 0] @ (X_s - Cr_ms @ H_b)) / den_s, 0.0)[None, :]
        nrm_s = float(np.linalg.norm(H_mcr_s[0]))
        if nrm_s > 1e-12:
            H_mcr_s[0] /= nrm_s
            Cn_ms[:, 0] *= nrm_s
    Us_s = u0_s / max(float(np.linalg.norm(u0_s)), 1e-12)
    Ss_s = np.array([float(np.linalg.norm(u0_s))], dtype=np.float64)
    Cr_b1_s, _, _, _, _ = _run_anchored_cone_hals(X_s, H_b, C0_s, mu0_s, Us_s, Ss_s, w0_s[None, :], 1, ortho_beta=1.0, n_iter=60, tol=1e-6)
    Cr_b025_s, _, _, _, _ = _run_anchored_cone_hals(X_s, H_b, C0_s, mu0_s, Us_s, Ss_s, w0_s[None, :], 1, ortho_beta=0.25, n_iter=60, tol=1e-6)
    pd.DataFrame({
        "sample_idx": np.arange(X_s.shape[0]),
        "is_active": act_s.astype(int),
        "C1_true": C_tr[:, 0],
        "C1_nnls": C0_s[:, 0],
        "C1_mcr": Cr_ms[:, 0],
        "C1_calgep_b1": Cr_b1_s[:, 0],
        "C1_calgep_b025": Cr_b025_s[:, 0],
    }).to_csv(CACHE_DIR / "fig1_spectra_c_parity.csv", index=False)


def build_fig3_and_fig4_discovery_caches() -> None:
    """Build donor-aware lineage usage, tissue-specific expression+W heatmaps (Fig. 3),
    and full-cohort per-target single-cell novelty + W_pm target strip caches (Fig. 4).
    """
    from benchmarks.lib.datasets import (
        DATA_RAW_DIR,
        build_reference_atlas,
        load_baron_donors,
        load_h5ad_filtered,
        load_kang_with_donors,
        ref_gene_mask,
        slice_genes,
    )

    print("[discovery] Building Fig. 3 (Baron 6-lineage + Kang 7-lineage donor usage + tissue W/expr heatmaps)...", flush=True)
    # --- A. Baron pancreas 6-lineage usage (with 4 real human donors) + learned W_acinar strip ---
    # Align Baron donors to the 2,448-gene main pancreas panel so all metrics match Section 3.3 exactly.
    ad_p = ad.read_h5ad(DATA_RAW_DIR / "pancreas.h5ad")
    panel_2448 = set(ad_p.var_names.astype(str))
    del ad_p
    Xb_all, genes_b_all, obs_b = load_baron_donors(min_frac=None, sparse_csr=True)
    keep_panel = np.array([g in panel_2448 for g in genes_b_all], dtype=bool)
    Xb_pan = slice_genes(Xb_all, keep_panel, to_dense_f64=False)
    genes_b = genes_b_all[keep_panel]
    ct_b = obs_b["cell_type"].astype(str).values
    don_b = obs_b["donor"].astype(str).values
    six_cts = ["acinar", "ductal", "alpha", "beta", "delta", "gamma"]
    mb = np.isin(ct_b, six_cts)
    Xb_6 = Xb_pan[mb].toarray().astype(np.float64)
    ct_b6, don_b6 = ct_b[mb], don_b[mb]
    rng_b = np.random.default_rng(42)
    seen_b = np.where(ct_b6 != "acinar")[0]
    uns_b = np.where(ct_b6 == "acinar")[0]
    pb = rng_b.permutation(seen_b)
    ref_b, held_b = pb[:3000], pb[3000:]
    Cr_b, Hr_b, _ = build_reference_atlas(Xb_6[ref_b], k_ref=10, seed=42)
    sk_b = build_reference_sketch(Xb_6[ref_b], Hr_b, C_ref=Cr_b, seed=42)
    qb_idx = np.concatenate([rng_b.choice(held_b, size=1275, replace=False), rng_b.choice(uns_b, size=225, replace=False)])
    Xqb = Xb_6[qb_idx]
    res_b = fit_calgep(Xqb, Hr_b, ref_sketch=sk_b, seed=42)
    W_ac = res_b["H_new"][0] / max(float(np.linalg.norm(res_b["H_new"][0])), 1e-12)
    u_ac = res_b["novelty_score"]
    pd.DataFrame({
        "donor": don_b6[qb_idx],
        "cell_type": ct_b6[qb_idx],
        "is_unseen": (ct_b6[qb_idx] == "acinar").astype(int),
        "calgep_u": u_ac,
    }).to_csv(CACHE_DIR / "fig3_baron_lineage_usage.csv", index=False)

    # Select 4 acinar markers + 4 clean seen pancreas markers (ductal & endocrine) present in panel
    gmap_b = {g: i for i, g in enumerate(genes_b)}
    ac_genes = [g for g in ["CELA3B", "PLA2G1B", "CELA2A", "CPB1"] if g in gmap_b]
    seen_cands = ["KRT19", "CFTR", "GAD2", "PCSK1", "SPP1", "SOX9", "CDKN1C", "PEG10"]
    seen_genes = [g for g in seen_cands if g in gmap_b][:4]
    pan_genes = ac_genes + seen_genes
    pan_mods = (["Unseen acinar"] * len(ac_genes)) + (["Seen pancreas"] * len(seen_genes))
    pan_rows = []
    pan_groups = [
        ("Acinar (unseen)", ct_b6[qb_idx] == "acinar"),
        ("Ductal (seen)", ct_b6[qb_idx] == "ductal"),
        ("Endocrine (seen)", np.isin(ct_b6[qb_idx], ["alpha", "beta", "delta", "gamma"])),
    ]
    for g_idx, (g_nm, mod_nm) in enumerate(zip(pan_genes, pan_mods)):
        ci = gmap_b[g_nm]
        for grp_i, (grp_lbl, gmask) in enumerate(pan_groups):
            pan_rows.append({
                "group_idx": grp_i,
                "group": grp_lbl,
                "gene_idx": g_idx,
                "gene": g_nm,
                "module": mod_nm,
                "mean_expr": float(Xqb[gmask, ci].mean()),
                "w_loading": float(W_ac[ci]),
            })
    pd.DataFrame(pan_rows).to_csv(CACHE_DIR / "fig3_pancreas_heatmap.csv", index=False)

    # --- B. Kang PBMC 7-lineage donor-paired Control vs IFN-beta (U1, U2) + PBMC W/expr heatmap ---
    Xk_all, genes_k_all, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    y_k = (obs_k["condition"].astype(str).values == "stimulated").astype(int)
    ct_k = obs_k["cell_type"].astype(str).values
    don_k = obs_k["donor"].astype(str).values
    rng_k = np.random.default_rng(42)
    ctrl_k, stim_k = np.where(y_k == 0)[0], np.where(y_k == 1)[0]
    perm_ck = rng_k.permutation(ctrl_k)
    ref_k, held_ck = perm_ck[:3000], perm_ck[3000:]
    gk = ref_gene_mask(Xk_all[ref_k], min_frac=0.01)
    genes_k = genes_k_all[gk]
    gmap_k = {g: i for i, g in enumerate(genes_k)}
    Xr_k = slice_genes(Xk_all[ref_k], gk, to_dense_f64=True)
    Cr_k, Hr_k, _ = build_reference_atlas(Xr_k, k_ref=10, seed=42)
    sk_k = build_reference_sketch(Xr_k, Hr_k, C_ref=Cr_k, seed=42)
    qk_idx = np.concatenate([rng_k.choice(held_ck, size=1500, replace=False), rng_k.choice(stim_k, size=1500, replace=False)])
    Xqk = slice_genes(Xk_all[qk_idx], gk, to_dense_f64=True)
    res_k = fit_calgep(Xqk, Hr_k, ref_sketch=sk_k, seed=42)
    C_new_k, H_new_k = res_k["C_new"], res_k["H_new"]
    mye_m = np.isin(ct_k[qk_idx], ["CD14+Mono", "FCGR3A+Mono", "Dendritic"]) & (y_k[qk_idx] == 1)
    idx_mye = int(np.argmax([C_new_k[mye_m, j].mean() for j in range(C_new_k.shape[1])]))
    idx_lym = 1 - idx_mye if C_new_k.shape[1] >= 2 else 0
    W1_k = H_new_k[idx_mye] / max(float(np.linalg.norm(H_new_k[idx_mye])), 1e-12)
    W2_k = H_new_k[idx_lym] / max(float(np.linalg.norm(H_new_k[idx_lym])), 1e-12)

    pd.DataFrame({
        "donor": don_k[qk_idx],
        "condition": np.where(y_k[qk_idx] == 1, "IFN-beta", "Control"),
        "cell_type": ct_k[qk_idx],
        "u1_myeloid": C_new_k[:, idx_mye],
        "u2_core_isg": C_new_k[:, idx_lym],
    }).to_csv(CACHE_DIR / "fig3_kang_lineage_usage.csv", index=False)

    pbmc_mye_g = [g for g in ["CXCL10", "APOBEC3A", "IDO1", "RSAD2"] if g in gmap_k]
    pbmc_isg_g = [g for g in ["ISG15", "IFI6", "IFIT3", "IFIT1"] if g in gmap_k]
    pbmc_genes = pbmc_mye_g + pbmc_isg_g
    pbmc_mods = (["Myeloid IFN"] * len(pbmc_mye_g)) + (["Core ISG"] * len(pbmc_isg_g))
    k_mye_set = {"CD14+Mono", "FCGR3A+Mono", "Dendritic"}
    pbmc_groups = [
        ("PBMC unstim.", y_k[qk_idx] == 0),
        ("PBMC myeloid IFN", (y_k[qk_idx] == 1) & np.isin(ct_k[qk_idx], list(k_mye_set))),
        ("PBMC lymphoid IFN", (y_k[qk_idx] == 1) & (~np.isin(ct_k[qk_idx], list(k_mye_set)))),
    ]
    pbmc_rows = []
    for g_idx, (g_nm, mod_nm) in enumerate(zip(pbmc_genes, pbmc_mods)):
        ci = gmap_k[g_nm]
        for grp_i, (grp_lbl, gmask) in enumerate(pbmc_groups):
            pbmc_rows.append({
                "group_idx": grp_i,
                "group": grp_lbl,
                "gene_idx": g_idx,
                "gene": g_nm,
                "module": mod_nm,
                "mean_expr": float(Xqk[gmask, ci].mean()),
                "w1_loading": float(W1_k[ci]),
                "w2_loading": float(W2_k[ci]),
            })
    pd.DataFrame(pbmc_rows).to_csv(CACHE_DIR / "fig3_pbmc_heatmap.csv", index=False)

    # --- C. Papalexi ECCITE-seq full-cohort per-target single-cell novelty & W_pm target strip (Fig. 4) ---
    print("[discovery] Building Fig. 4 (Papalexi full-cohort per-target novelty distributions + W_pm target strip)...", flush=True)
    Xp_all, genes_p_all, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    rep_p = obs_p["replicate"].astype(str).values
    rng_p = np.random.default_rng(42)
    nt_p = np.where(tgt_p == "NT")[0]
    perm_cp = rng_p.permutation(nt_p)
    ref_p = perm_cp[:1000]
    gp = ref_gene_mask(Xp_all[ref_p], min_frac=0.01)
    genes_p = genes_p_all[gp]
    Xr_p = slice_genes(Xp_all[ref_p], gp, to_dense_f64=True)
    Cr_p, Hr_p, _ = build_reference_atlas(Xr_p, k_ref=6, seed=42)
    sk_p = build_reference_sketch(Xr_p, Hr_p, C_ref=Cr_p, seed=42)

    eval_all_idx = np.where(~np.isin(np.arange(Xp_all.shape[0]), ref_p))[0]
    X_all25 = slice_genes(Xp_all[eval_all_idx], gp)
    res_all25 = fit_calgep(X_all25, Hr_p, ref_sketch=sk_p, seed=42)
    sc_all25 = res_all25["novelty_score"]
    tgt_ev = tgt_p[eval_all_idx]
    rep_ev = rep_p[eval_all_idx]
    key_targets = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "STAT2", "MYC", "NT"]
    km = np.isin(tgt_ev, key_targets)
    pd.DataFrame({
        "gene_target": tgt_ev[km],
        "replicate": rep_ev[km],
        "novelty_norm": sc_all25[km],
    }).to_csv(CACHE_DIR / "fig4_papalexi_cell_novelty.csv", index=False)

    # W_pm signed loading on the 10 canonical IFNGR target genes (oriented so negative = repression)
    df_de_p = pd.read_csv(res_path("papalexi_independent_de_genes.csv"))
    wpm_map = dict(zip(df_de_p["gene"].astype(str), df_de_p["h_signed"].to_numpy(float)))
    if float(np.corrcoef(df_de_p["ind_rep_logfc"].to_numpy(float), df_de_p["h_signed"].to_numpy(float))[0, 1]) < 0.0:
        wpm_map = {k: -v for k, v in wpm_map.items()}
    cand_targets = ["CD74", "HLA-DRA", "TAP1", "GBP1", "GBP5", "WARS", "CXCL10", "IRF1", "STAT1", "PSMB9"]
    wpm_rows = [
        {"gene_idx": idx, "gene": g, "w_pm": float(wpm_map.get(g, 0.0))}
        for idx, g in enumerate(cand_targets)
    ]
    pd.DataFrame(wpm_rows).to_csv(CACHE_DIR / "fig4_papalexi_wpm_targets.csv", index=False)
    print(f"  Saved Fig. 3 (Baron {len(qb_idx)} cells, Kang {len(qk_idx)} cells, {len(pan_genes)}/{len(pbmc_genes)} genes) & Fig. 4 ({int(km.sum())} cells)", flush=True)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if "--results-only" in sys.argv:
        sync_result_caches()
        return
    if "--fig1-only" in sys.argv:
        build_fig1_and_s1_caches()
        return
    if "--discovery-caches" in sys.argv:
        build_fig3_and_fig4_discovery_caches()
        sync_result_caches()
        print("[DONE] Discovery & result caches refreshed in", CACHE_DIR, flush=True)
        return
    if "--fast-caches" in sys.argv:
        build_fig3_dictionary_caches()
        build_fig4_biology_caches()
        build_fig3_and_fig4_discovery_caches()
        build_supp_caches()
        sync_result_caches()
        print("[DONE] Fast visual caches refreshed in", CACHE_DIR, flush=True)
        return
    build_fig1_and_s1_caches()
    build_fig2_multicohort_caches()
    build_fig3_dictionary_caches()
    build_fig4_biology_caches()
    build_fig3_and_fig4_discovery_caches()
    build_supp_caches()
    sync_result_caches()
    print("[DONE] All visual caches written to", CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
