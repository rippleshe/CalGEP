"""Benchmark module: Semi-synthetic Spike-In ground-truth C_ref* recovery, real-data leakage healing, and Harmony contrast."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_rel, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, compute_novelty_score, fit_calgep, fit_nnls_batch
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    res_path,
    build_reference_atlas,
    corr_abs,
    corr_signed,
    fit_2step_resnmf,
    fit_joint_seminmf,
    has_optional_package,
    load_h5ad_filtered,
    load_kang_with_donors,
    ref_gene_mask,
    row_cosine_to_centroid,
    run_mu_custom,
    slice_genes,
)


def run_spikein_suite(out_dir: Path) -> None:
    """Evaluate exact known ground-truth C_ref* recovery via semi-synthetic perturbation spike-ins on real PBMCs."""
    t0 = time.perf_counter()
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = obs_k["condition"].astype(str).values
    ctrl_idx = np.where(cond == "control")[0]
    stim_idx = np.where(cond == "stimulated")[0]

    rows: list[dict] = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(700 + seed)
        perm_c = rng.permutation(ctrl_idx)
        perm_s = rng.permutation(stim_idx)
        # Disjoint splits: DE template (500 ctrl + 500 stim), Ref atlas (3000 ctrl), Held-out Spike-In base (1500 ctrl)
        tpl_c, ref_idx, base_idx = perm_c[:500], perm_c[500:3500], perm_c[3500:5000]
        tpl_s = perm_s[:500]

        g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
        X_ref_m = slice_genes(X_k[ref_idx], g_mask, to_dense_f64=True)
        delta_raw = np.asarray(
            slice_genes(X_k[tpl_s], g_mask).mean(axis=0) - slice_genes(X_k[tpl_c], g_mask).mean(axis=0),
            dtype=np.float64,
        ).ravel()
        C_rr, H_ref, _ = build_reference_atlas(X_ref_m, k_ref=10, seed=seed)
        sketch = build_reference_sketch(X_ref_m, H_ref, C_ref=C_rr, seed=seed)

        X_clean = slice_genes(X_k[base_idx], g_mask, to_dense_f64=True)
        C_ref_true = fit_nnls_batch(X_clean, H_ref)
        ref_l2_scale = float(np.mean(np.linalg.norm(C_ref_true, axis=1)) + 1e-12)

        for frac in (0.20, 0.50, 1.00):
            for strength in (0.75, 1.00, 1.50):
                n_sp = int(round(len(X_clean) * frac))
                act = np.zeros(len(X_clean), dtype=bool)
                act[:n_sp] = True
                w_s = rng.uniform(0.6, 1.4, size=n_sp) * strength
                X_sp = X_clean.copy()
                X_sp[act] = np.maximum(X_sp[act] + w_s[:, None] * delta_raw[None, :], 0.0)
                y_sp = act.astype(int)

                C0 = fit_nnls_batch(X_sp, H_ref)
                res_cg = fit_calgep(X_sp, H_ref, ref_sketch=sketch, seed=seed)
                k_eval = max(int(res_cg["k_new"]), 1)
                res_2s = fit_2step_resnmf(X_sp, H_ref, k_new=k_eval, seed=seed, mu_ref=res_cg["mu_ref"])
                res_js = fit_joint_seminmf(X_sp, H_ref, k_new=k_eval, n_iter=120, seed=seed, mu_ref=res_cg["mu_ref"])
                Cr_mu, Cn_mu, Hn_mu, Hs_mu, _, _ = run_mu_custom(
                    X_sp, H_ref, k_eval, C0, init_mode="nndsvd", n_iter=120, tol=1e-4, seed=seed, mu_ref=res_cg["mu_ref"]
                )
                res_unreg = fit_calgep(X_sp, H_ref, ref_sketch=sketch, ortho_beta=0.0, seed=seed)

                err_c0 = float(np.mean(np.linalg.norm(C0[act] - C_ref_true[act], axis=1)))
                inf_c0 = float(np.mean(np.maximum(C0[act] - C_ref_true[act], 0.0).sum(axis=1)))

                candidates = [
                    ("Closed-NNLS", C0, np.zeros((len(X_sp), 0)), np.zeros((0, X_sp.shape[1])), np.zeros((0, X_sp.shape[1])), 0),
                    ("2Step-ResNMF", res_2s["C_ref"], res_2s["C_new"], res_2s["H_raw"], res_2s["H_ols"], k_eval),
                    ("Joint-MU-NMF", res_js["C_ref"], res_js["C_new"], res_js["H_raw"], res_js["H_ols"], k_eval),
                    ("CalGEP_Legacy_MU", Cr_mu, Cn_mu, Hn_mu, Hs_mu, k_eval),
                    ("CalGEP_Unreg_HALS", res_unreg["C_ref"], res_unreg["C_new"], res_unreg["H_new"], res_unreg["H_signed"], int(res_unreg["k_new"])),
                    ("CalGEP_Ortho_HALS", res_cg["C_ref"], res_cg["C_new"], res_cg["H_new"], res_cg["H_signed"], int(res_cg["k_new"])),
                ]
                for mname, C_hat, C_new_hat, H_new_hat, H_sig_hat, k_hat in candidates:
                    diff = C_hat[act] - C_ref_true[act]
                    err_l2 = float(np.mean(np.linalg.norm(diff, axis=1)))
                    inf_pos = float(np.mean(np.maximum(diff, 0.0).sum(axis=1)))
                    neg_shrink = float(np.mean(np.maximum(-diff, 0.0).sum(axis=1)))
                    net_bias = float(np.mean(diff.sum(axis=1)))
                    c_r = float(np.corrcoef(C_hat[act].ravel(), C_ref_true[act].ravel())[0, 1])
                    sc_inv = compute_novelty_score(C_new_hat, H_new_hat) if C_new_hat.shape[1] > 0 else np.zeros(len(X_sp))
                    ap = (
                        float(average_precision_score(y_sp, sc_inv))
                        if (frac < 1.0 and C_new_hat.shape[1] > 0)
                        else (0.0 if frac < 1.0 else float("nan"))
                    )
                    sr = (
                        corr_signed(C_new_hat.mean(axis=0) @ H_sig_hat, delta_raw)
                        if C_new_hat.shape[1] > 0
                        else 0.0
                    )
                    rows.append({
                        "seed": seed,
                        "frac": frac,
                        "strength": strength,
                        "method": mname,
                        "k_used": k_hat,
                        "truth_l2_err": err_l2,
                        "truth_rel_l2": err_l2 / ref_l2_scale,
                        "l2_reduction_vs_nnls_pct": 100.0 * (err_c0 - err_l2) / max(err_c0, 1e-12),
                        "pos_inflation": inf_pos,
                        "neg_shrinkage": neg_shrink,
                        "net_bias": net_bias,
                        "pos_inf_reduction_pct": 100.0 * (inf_c0 - inf_pos) / max(inf_c0, 1e-12),
                        "truth_corr_r": c_r,
                        "pert_prauc": ap,
                        "signed_gene_r": sr,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(res_path("spikein_ground_truth_recovery.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[spikein] Saved {len(df)} rows to {out_dir / 'spikein_ground_truth_recovery.csv'} in {time.perf_counter() - t0:.1f}s")


def _eval_leakage_dataset(
    dataset: str,
    X_all: np.ndarray,
    y_pos_all: np.ndarray,
    ct_all: np.ndarray,
    k_ref: int,
    n_ref: int,
    n_q: int,
    seed_offset: int,
    include_pure100: bool,
) -> list[dict]:
    ctrl_idx = np.where(y_pos_all == 0)[0]
    pos_idx = np.where(y_pos_all == 1)[0]
    rows: list[dict] = []

    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed_offset + seed)
        perm_c = rng.permutation(ctrl_idx)
        ref_idx = perm_c[:n_ref]
        rest_c = perm_c[n_ref:]
        # Strictly separate held-out classifier training cells from held-out centroid/query control pool
        n_clf = min(800, len(rest_c) // 3)
        clf_idx, held_c = rest_c[:n_clf], rest_c[n_clf:]
        g_mask = ref_gene_mask(X_all[ref_idx], min_frac=0.01)
        X_ref_m = slice_genes(X_all[ref_idx], g_mask, to_dense_f64=True)
        C_ref_ref, H_ref, _ = build_reference_atlas(X_ref_m, k_ref=k_ref, seed=seed)
        sketch = build_reference_sketch(X_ref_m, H_ref, C_ref=C_ref_ref, seed=seed)

        C_clf_ctrl = fit_nnls_batch(slice_genes(X_all[clf_idx], g_mask, to_dense_f64=True), H_ref)
        C_held_ctrl = fit_nnls_batch(slice_genes(X_all[held_c], g_mask, to_dense_f64=True), H_ref)
        ct_held_ctrl = ct_all[held_c]

        C_clf_norm = C_clf_ctrl / (C_clf_ctrl.sum(axis=1, keepdims=True) + 1e-8)
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(C_clf_norm, ct_all[clf_idx])

        scenarios = [
            (
                "Mixed50",
                np.concatenate([
                    rng.choice(held_c, size=n_q // 2, replace=False),
                    rng.choice(pos_idx, size=n_q // 2, replace=False),
                ]),
            )
        ]
        if include_pure100:
            scenarios.append(("Pure100", rng.choice(pos_idx, size=n_q, replace=False)))

        for sc_name, q_idx in scenarios:
            Xq = slice_genes(X_all[q_idx], g_mask, to_dense_f64=True)
            y_q = y_pos_all[q_idx]
            ct_q = ct_all[q_idx]

            C_nnls = fit_nnls_batch(Xq, H_ref)
            res_cg = fit_calgep(Xq, H_ref, ref_sketch=sketch, seed=seed)
            C_cg = res_cg["C_ref"]

            pos_mask = y_q == 1
            acc_nnls = float(
                accuracy_score(
                    ct_q[pos_mask],
                    clf.predict(C_nnls[pos_mask] / (C_nnls[pos_mask].sum(1, keepdims=True) + 1e-8)),
                )
            )
            acc_cg = float(
                accuracy_score(
                    ct_q[pos_mask],
                    clf.predict(C_cg[pos_mask] / (C_cg[pos_mask].sum(1, keepdims=True) + 1e-8)),
                )
            )

            for ct in sorted(np.unique(ct_q[pos_mask])):
                m_pos = pos_mask & (ct_q == ct)
                m_ctrl = ct_held_ctrl == ct
                if m_pos.sum() < 20 or m_ctrl.sum() < 20:
                    continue
                ref_centroid = C_held_ctrl[m_ctrl].mean(axis=0)
                ref_norm = float(np.linalg.norm(ref_centroid) + 1e-12)

                mu_nnls = C_nnls[m_pos].mean(axis=0)
                mu_cg = C_cg[m_pos].mean(axis=0)

                l2_nnls = float(np.linalg.norm(mu_nnls - ref_centroid))
                l2_cg = float(np.linalg.norm(mu_cg - ref_centroid))
                pos_inf_nnls = float(np.maximum(mu_nnls - ref_centroid, 0.0).sum())
                pos_inf_cg = float(np.maximum(mu_cg - ref_centroid, 0.0).sum())

                rows.append({
                    "dataset": dataset,
                    "scenario": sc_name,
                    "seed": seed,
                    "cell_type": str(ct),
                    "n_pos": int(m_pos.sum()),
                    "k_new": int(res_cg["k_new"]),
                    "l2_dist_nnls": l2_nnls,
                    "l2_dist_calgep": l2_cg,
                    "rel_dist_nnls": l2_nnls / ref_norm,
                    "rel_dist_calgep": l2_cg / ref_norm,
                    "l2_reduction_pct": 100.0 * (l2_nnls - l2_cg) / max(l2_nnls, 1e-12),
                    "pos_inflation_nnls": pos_inf_nnls,
                    "pos_inflation_calgep": pos_inf_cg,
                    "pos_inf_reduction_pct": 100.0 * (pos_inf_nnls - pos_inf_cg) / max(pos_inf_nnls, 1e-12),
                    "max_prog_inf_nnls": float(np.max(np.maximum(mu_nnls - ref_centroid, 0.0))),
                    "max_prog_inf_calgep": float(np.max(np.maximum(mu_cg - ref_centroid, 0.0))),
                    "cell_cos_nnls": float(row_cosine_to_centroid(C_nnls[m_pos], ref_centroid).mean()),
                    "cell_cos_calgep": float(row_cosine_to_centroid(C_cg[m_pos], ref_centroid).mean()),
                    "pert_ctype_acc_nnls": acc_nnls,
                    "pert_ctype_acc_calgep": acc_cg,
                })
        del H_ref, C_ref_ref, sketch
        gc.collect()
    return rows


def run_leakage_suite(out_dir: Path) -> None:
    t0 = time.time()
    all_rows: list[dict] = []

    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    all_rows.extend(
        _eval_leakage_dataset(
            "Kang_PBMC",
            X_k,
            (np.asarray(obs_k["condition"]) == "stimulated").astype(int),
            np.asarray(obs_k["cell_type"]),
            k_ref=12,
            n_ref=4000,
            n_q=2000,
            seed_offset=100,
            include_pure100=True,
        )
    )
    del X_k
    gc.collect()

    X_s, _, obs_s = load_h5ad_filtered(DATA_RAW_DIR / "haber_salmonella.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    all_rows.extend(
        _eval_leakage_dataset(
            "Haber_Salm",
            X_s,
            (np.asarray(obs_s["condition"]) == "Salmonella").astype(int),
            np.asarray(obs_s["cell_label"]),
            k_ref=10,
            n_ref=1700,
            n_q=1000,
            seed_offset=200,
            include_pure100=False,
        )
    )
    del X_s
    gc.collect()

    df = pd.DataFrame(all_rows)
    df.to_csv(res_path("real_leakage_healing.csv", base_dir=out_dir, mkdir=True), index=False)

    summary_rows = []
    for (ds, sc), grp in df.groupby(["dataset", "scenario"]):
        ct_avg = grp.groupby("cell_type")[
            ["l2_dist_nnls", "l2_dist_calgep", "pos_inflation_nnls", "pos_inflation_calgep"]
        ].mean()
        n_ct = len(ct_avg)
        _, p_l2_ct = wilcoxon(ct_avg["l2_dist_nnls"], ct_avg["l2_dist_calgep"], alternative="two-sided")
        _, p_inf_ct = wilcoxon(ct_avg["pos_inflation_nnls"], ct_avg["pos_inflation_calgep"], alternative="two-sided")
        _, p_l2_t = ttest_rel(ct_avg["l2_dist_nnls"], ct_avg["l2_dist_calgep"])
        summary_rows.append({
            "dataset": ds,
            "scenario": sc,
            "n_cell_types": n_ct,
            "n_ct_seed_pairs": len(grp),
            "ct_l2_wins": f"{int((ct_avg['l2_dist_calgep'] < ct_avg['l2_dist_nnls']).sum())}/{n_ct}",
            "seed_l2_wins": f"{int((grp['l2_dist_calgep'] < grp['l2_dist_nnls']).sum())}/{len(grp)}",
            "seed_inf_wins": f"{int((grp['pos_inflation_calgep'] < grp['pos_inflation_nnls']).sum())}/{len(grp)}",
            "l2_nnls": grp["l2_dist_nnls"].mean(),
            "l2_calgep": grp["l2_dist_calgep"].mean(),
            "l2_reduction_pct": 100.0 * (grp["l2_dist_nnls"].mean() - grp["l2_dist_calgep"].mean()) / grp["l2_dist_nnls"].mean(),
            "pos_inf_nnls": grp["pos_inflation_nnls"].mean(),
            "pos_inf_calgep": grp["pos_inflation_calgep"].mean(),
            "pos_inf_reduction_pct": 100.0 * (grp["pos_inflation_nnls"].mean() - grp["pos_inflation_calgep"].mean()) / grp["pos_inflation_nnls"].mean(),
            "cos_nnls": grp["cell_cos_nnls"].mean(),
            "cos_calgep": grp["cell_cos_calgep"].mean(),
            "acc_nnls": grp["pert_ctype_acc_nnls"].mean(),
            "acc_calgep": grp["pert_ctype_acc_calgep"].mean(),
            "wilcoxon_p_l2_ct": float(p_l2_ct),
            "wilcoxon_p_pos_inf_ct": float(p_inf_ct),
            "ttest_p_l2_ct": float(p_l2_t),
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(res_path("real_leakage_summary.csv", base_dir=out_dir, mkdir=True), index=False)

    # Independent biological-unit evaluation: 8-donor leave-one-donor-out paired centroid shift reduction on Kang PBMC
    X_kd, _, obs_kd = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond_kd = obs_kd["condition"].astype(str).values
    ct_kd = obs_kd["cell_type"].astype(str).values
    don_kd = obs_kd["donor"].astype(str).values
    uniq_donors = sorted(np.unique(don_kd))
    donor_detail_rows: list[dict] = []
    for d_id in uniq_donors:
        ref_d = np.where((cond_kd == "control") & (don_kd != d_id))[0]
        ctrl_d = np.where((cond_kd == "control") & (don_kd == d_id))[0]
        stim_d = np.where((cond_kd == "stimulated") & (don_kd == d_id))[0]
        if len(ctrl_d) < 100 or len(stim_d) < 100:
            continue
        rng_d = np.random.default_rng(900 + uniq_donors.index(d_id))
        ref_sub = rng_d.choice(ref_d, size=min(3500, len(ref_d)), replace=False)
        gm_d = ref_gene_mask(X_kd[ref_sub], min_frac=0.01)
        Xr_d = slice_genes(X_kd[ref_sub], gm_d, to_dense_f64=True)
        C_rr_d, H_r_d, _ = build_reference_atlas(Xr_d, k_ref=12, seed=42)
        sk_d = build_reference_sketch(Xr_d, H_r_d, C_ref=C_rr_d, ref_donors=don_kd[ref_sub], seed=42)

        X_cd = slice_genes(X_kd[ctrl_d], gm_d, to_dense_f64=True)
        X_sd = slice_genes(X_kd[stim_d], gm_d, to_dense_f64=True)
        C_ctrl_d = fit_nnls_batch(X_cd, H_r_d)

        for sc_name, Xq_d, yq_d, ctq_d in [
            ("Mixed50", np.vstack([X_cd, X_sd]), np.concatenate([np.zeros(len(ctrl_d), int), np.ones(len(stim_d), int)]), np.concatenate([ct_kd[ctrl_d], ct_kd[stim_d]])),
            ("Pure100", X_sd, np.ones(len(stim_d), int), ct_kd[stim_d]),
        ]:
            C0_d = fit_nnls_batch(Xq_d, H_r_d)
            res_d = fit_calgep(Xq_d, H_r_d, ref_sketch=sk_d, seed=42)
            Ccg_d = res_d["C_ref"]
            pm = yq_d == 1
            l2_n_list, l2_c_list, inf_n_list, inf_c_list = [], [], [], []
            for ct_u in sorted(np.unique(ctq_d[pm])):
                m_p = pm & (ctq_d == ct_u)
                m_c = ct_kd[ctrl_d] == ct_u
                if m_p.sum() < 10 or m_c.sum() < 10:
                    continue
                cen = C_ctrl_d[m_c].mean(axis=0)
                mn = C0_d[m_p].mean(axis=0)
                mc = Ccg_d[m_p].mean(axis=0)
                l2_n_list.append(float(np.linalg.norm(mn - cen)))
                l2_c_list.append(float(np.linalg.norm(mc - cen)))
                inf_n_list.append(float(np.maximum(mn - cen, 0.0).sum()))
                inf_c_list.append(float(np.maximum(mc - cen, 0.0).sum()))
            if l2_n_list:
                l2n = float(np.mean(l2_n_list))
                l2c = float(np.mean(l2_c_list))
                infn = float(np.mean(inf_n_list))
                infc = float(np.mean(inf_c_list))
                donor_detail_rows.append({
                    "dataset": "Kang_PBMC_LODO_Donor",
                    "scenario": sc_name,
                    "donor": d_id,
                    "k_new": int(res_d["k_new"]),
                    "n_cts_eval": len(l2_n_list),
                    "l2_nnls": l2n,
                    "l2_calgep": l2c,
                    "l2_reduction_pct": 100.0 * (l2n - l2c) / max(l2n, 1e-12),
                    "pos_inf_nnls": infn,
                    "pos_inf_calgep": infc,
                    "pos_inf_reduction_pct": 100.0 * (infn - infc) / max(infn, 1e-12),
                })
    df_don = pd.DataFrame(donor_detail_rows)
    for sc_name, g_d in df_don.groupby("scenario"):
        _, pw_l2 = wilcoxon(g_d["l2_nnls"], g_d["l2_calgep"], alternative="two-sided")
        _, pw_inf = wilcoxon(g_d["pos_inf_nnls"], g_d["pos_inf_calgep"], alternative="two-sided")
        df_don.loc[g_d.index, "wilcoxon_two_sided_p_l2"] = float(pw_l2)
        df_don.loc[g_d.index, "wilcoxon_two_sided_p_inf"] = float(pw_inf)
        df_don.loc[g_d.index, "donor_wins"] = f"{int((g_d['l2_calgep'] < g_d['l2_nnls']).sum())}/{len(g_d)}"
    df_don.to_csv(res_path("real_leakage_donor_stats.csv", base_dir=out_dir, mkdir=True), index=False)
    del X_kd
    gc.collect()
    print(f"[leakage] Saved {len(df)} detail rows, {len(df_sum)} summary rows, and {len(df_don)} donor-level rows in {time.time() - t0:.1f}s")


def _eval_embedding_pert_signal(Z: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[float, float, float]:
    """Out-of-fold 5-fold stratified CV perturbation separability (zero in-sample leakage)."""
    if y.min() == y.max():
        return float("nan"), float("nan"), float("nan")
    n_min = int(min(np.sum(y == 0), np.sum(y == 1)))
    n_splits = min(5, max(2, n_min))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=500, random_state=seed)
    probs = cross_val_predict(clf, Z, y, cv=cv, method="predict_proba")[:, 1]
    return (
        float(average_precision_score(y, probs)),
        float(roc_auc_score(y, probs)),
        float(silhouette_score(Z, y)),
    )


def run_harmony_suite(out_dir: Path, skip_missing_optional: bool = False) -> None:
    if not has_optional_package("harmonypy"):
        msg = "Optional package 'harmonypy' is not installed."
        if skip_missing_optional:
            print(f"[harmony] SKIP: {msg}")
            return
        raise ImportError(f"{msg} Install with: pip install -e .[bench]")

    import harmonypy as hm

    X_log, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    y_all = (obs["condition"].astype(str).values == "stimulated").astype(int)
    ctrl_idx = np.where(y_all == 0)[0]
    pos_idx = np.where(y_all == 1)[0]

    seed = 42
    rng = np.random.default_rng(seed)
    perm_c = rng.permutation(ctrl_idx)
    n_ref, n_q = 3000, 1500
    ref_idx, held_c = perm_c[:n_ref], perm_c[n_ref:]
    g_mask = ref_gene_mask(X_log[ref_idx], min_frac=0.01)
    X_ref_mat = slice_genes(X_log[ref_idx], g_mask, to_dense_f64=True)
    C_ref, H_ref, _ = build_reference_atlas(X_ref_mat, k_ref=7, seed=seed)
    sketch = build_reference_sketch(X_ref_mat, H_ref, C_ref=C_ref, seed=seed)

    rows = []
    for sc_name, frac in [("Null_Matched", 0.0), ("Rare_5pct", 0.05), ("Mixed_50pct", 0.50), ("Pure_100pct", 1.00)]:
        n_pos_q = int(round(n_q * frac))
        n_ctrl_q = n_q - n_pos_q
        idx_c = rng.choice(held_c, size=n_ctrl_q, replace=False) if n_ctrl_q > 0 else np.array([], dtype=int)
        idx_p = rng.choice(pos_idx, size=n_pos_q, replace=False) if n_pos_q > 0 else np.array([], dtype=int)
        q_idx = np.concatenate([idx_c, idx_p])

        X_q_mat = slice_genes(X_log[q_idx], g_mask, to_dense_f64=True)
        y_q = y_all[q_idx]

        t0 = time.perf_counter()
        Z_pca = PCA(n_components=20, random_state=seed).fit_transform(np.vstack([X_ref_mat, X_q_mat]))
        meta = pd.DataFrame({"role": ["ref"] * n_ref + ["query"] * n_q})
        ho = hm.run_harmony(Z_pca, meta, "role", random_state=seed, verbose=False)
        Z_hm = ho.Z_corr.T if ho.Z_corr.shape[0] == 20 else ho.Z_corr
        t_hm = time.perf_counter() - t0

        # Evaluate strictly on identical query cells X_q (and joint [X_ref; X_q] for Pure 100% where y_q has 1 class)
        if y_q.min() < y_q.max():
            ap_pca, _, sil_pca = _eval_embedding_pert_signal(Z_pca[n_ref:], y_q, seed)
            ap_hm, _, sil_hm = _eval_embedding_pert_signal(Z_hm[n_ref:], y_q, seed)
        else:
            y_joint = np.concatenate([np.zeros(n_ref, dtype=int), y_q])
            ap_pca, _, sil_pca = _eval_embedding_pert_signal(Z_pca, y_joint, seed)
            ap_hm, _, sil_hm = _eval_embedding_pert_signal(Z_hm, y_joint, seed)

        if n_pos_q > 0:
            shift_pca = float(np.linalg.norm(Z_pca[n_ref:][y_q == 1].mean(axis=0) - Z_pca[:n_ref].mean(axis=0)))
            shift_hm = float(np.linalg.norm(Z_hm[n_ref:][y_q == 1].mean(axis=0) - Z_hm[:n_ref].mean(axis=0)))
            erasure_pct = 100.0 * (1.0 - shift_hm / max(shift_pca, 1e-12))
        else:
            shift_pca = float(np.linalg.norm(Z_pca[n_ref:].mean(axis=0) - Z_pca[:n_ref].mean(axis=0)))
            shift_hm = float(np.linalg.norm(Z_hm[n_ref:].mean(axis=0) - Z_hm[:n_ref].mean(axis=0)))
            erasure_pct = 0.0

        t0 = time.perf_counter()
        res_cg = fit_calgep(X_q_mat, H_ref, ref_sketch=sketch, seed=seed)
        t_cg = time.perf_counter() - t0
        k_cg = int(res_cg["k_new"])
        ap_cg = (
            float(average_precision_score(y_q, res_cg["novelty_score"]))
            if (k_cg > 0 and y_q.min() != y_q.max())
            else (0.0 if frac == 0.0 else float("nan"))
        )
        rows.append({
            "scenario": sc_name,
            "frac_pos": frac,
            "pca_joint_prauc": ap_pca,
            "harmony_joint_prauc": ap_hm,
            "pca_joint_sil": sil_pca,
            "harmony_joint_sil": sil_hm,
            "pca_stim_shift_l2": shift_pca,
            "harmony_stim_shift_l2": shift_hm,
            "harmony_shift_erasure_pct": erasure_pct,
            "harmony_time_sec": t_hm,
            "calgep_k_new": k_cg,
            "calgep_prauc": ap_cg,
            "calgep_time_sec": t_cg,
        })

    pd.DataFrame(rows).to_csv(res_path("harmony_distortion_contrast.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[harmony] Saved {len(rows)} rows to {out_dir / 'harmony_distortion_contrast.csv'}")


def _overlap_seed_worker(seed: int) -> list[dict]:
    """Controlled novel-vs-reference cosine overlap boundary sweep (rho in {0.1, 0.3, 0.5, 0.7, 0.9}) for one seed."""
    os.environ["OMP_NUM_THREADS"] = "2"
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond = obs_k["condition"].astype(str).values
    ctrl_idx = np.where(cond == "control")[0]

    rng = np.random.default_rng(1700 + seed)
    perm_c = rng.permutation(ctrl_idx)
    ref_idx, base_idx = perm_c[:3000], perm_c[3000:4500]
    g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
    X_ref_m = slice_genes(X_k[ref_idx], g_mask, to_dense_f64=True)
    X_clean = slice_genes(X_k[base_idx], g_mask, to_dense_f64=True)

    C_rr, H_ref, _ = build_reference_atlas(X_ref_m, k_ref=10, seed=seed)
    sketch = build_reference_sketch(X_ref_m, H_ref, C_ref=C_rr, seed=seed)
    C_ref_true = fit_nnls_batch(X_clean, H_ref)

    # Pick the dominant reference program k* (highest mean usage on clean cells)
    k_star = int(np.argmax(C_ref_true.mean(axis=0)))
    h_star = H_ref[k_star] / max(float(np.linalg.norm(H_ref[k_star])), 1e-12)

    # Build a genuinely reference-near-orthogonal non-negative program v_perp (120 genes with minimal total H_ref weight)
    gene_ref_load = np.linalg.norm(H_ref, axis=0)
    orth_genes = np.argsort(gene_ref_load)[:120]
    v_perp = np.zeros(H_ref.shape[1], dtype=np.float64)
    v_perp[orth_genes] = rng.uniform(0.5, 1.5, size=len(orth_genes))
    v_perp /= float(np.linalg.norm(v_perp))
    c0 = float(np.dot(v_perp, h_star))

    n_clean = X_clean.shape[0]
    n_sp = n_clean // 2
    act = np.zeros(n_clean, dtype=bool)
    act[:n_sp] = True
    y_sp = act.astype(int)
    amp_vec = rng.uniform(5.0, 8.0, size=n_sp)

    rows: list[dict] = []
    for rho_target in (0.1, 0.3, 0.5, 0.7, 0.9):
        # Closed-form mixing weight a > 0 achieving exact cos(h_true, h_star) = rho_target
        if rho_target <= c0 + 1e-6:
            h_true = v_perp.copy()
        else:
            a = -c0 + rho_target * np.sqrt(max(1.0 - c0 * c0, 1e-12)) / np.sqrt(max(1.0 - rho_target * rho_target, 1e-12))
            h_true = v_perp + a * h_star
            h_true /= float(np.linalg.norm(h_true))
        actual_cos_kstar = float(np.dot(h_true, h_star))
        actual_max_cos = float((H_ref @ h_true).max())

        X_sp = X_clean.copy()
        X_sp[act] = X_sp[act] + amp_vec[:, None] * h_true[None, :]
        C0 = fit_nnls_batch(X_sp, H_ref)
        err_c0 = float(np.mean(np.linalg.norm(C0[act] - C_ref_true[act], axis=1)))
        inf_c0 = float(np.mean(np.maximum(C0[act] - C_ref_true[act], 0.0).sum(axis=1)))

        for beta in (0.0, 0.25, 0.50, 1.00, 2.00):
            res = fit_calgep(X_sp, H_ref, ref_sketch=sketch, ortho_beta=beta, seed=seed)
            kn = int(res["k_new"])
            diff = res["C_ref"][act] - C_ref_true[act]
            err_l2 = float(np.mean(np.linalg.norm(diff, axis=1)))
            inf_pos = float(np.mean(np.maximum(diff, 0.0).sum(axis=1)))
            neg_sh = float(np.mean(np.maximum(-diff, 0.0).sum(axis=1)))
            net_b = float(np.mean(diff.sum(axis=1)))
            l2_red = 100.0 * (err_c0 - err_l2) / max(err_c0, 1e-12)
            inf_red = 100.0 * (inf_c0 - inf_pos) / max(inf_c0, 1e-12)
            ap = float(average_precision_score(y_sp, res["novelty_score"])) if kn > 0 else 0.5
            if kn > 0:
                hn_u = res["H_new"] / np.maximum(np.linalg.norm(res["H_new"], axis=1, keepdims=True), 1e-12)
                hs_u = res["H_signed"] / np.maximum(np.linalg.norm(res["H_signed"], axis=1, keepdims=True), 1e-12)
                cos_hnew_true = float(np.max(hn_u @ h_true))
                cos_hsig_true = float(np.max(np.abs(hs_u @ h_true)))
                max_cos_ref = float(np.max(hn_u @ H_ref.T))
            else:
                cos_hnew_true = cos_hsig_true = max_cos_ref = 0.0
            rows.append({
                "seed": seed,
                "rho_target": rho_target,
                "actual_cos_kstar": actual_cos_kstar,
                "actual_max_cos_ref": actual_max_cos,
                "ortho_beta": beta,
                "k_new": kn,
                "detected": int(kn > 0),
                "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                "pert_prauc": ap,
                "nnls_l2_err": err_c0,
                "truth_l2_err": err_l2,
                "l2_reduction_vs_nnls_pct": l2_red,
                "pos_inf_reduction_pct": inf_red,
                "neg_shrinkage": neg_sh,
                "net_bias": net_b,
                "h_new_cos_true": cos_hnew_true,
                "h_signed_cos_true": cos_hsig_true,
                "h_new_max_cos_ref": max_cos_ref,
            })
    return rows


def run_overlap_boundary_suite(out_dir: Path) -> None:
    """Evaluate controlled novel-vs-reference cosine overlap boundary across 5 seeds in parallel."""
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as pool:
        for res_rows in pool.map(_overlap_seed_worker, range(5)):
            rows.extend(res_rows)
    df = pd.DataFrame(rows)
    df.to_csv(res_path("overlap_boundary_sweep.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[overlap_boundary] Saved {len(df)} rows to {out_dir / 'overlap_boundary_sweep.csv'} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Spike-in ground-truth, leakage healing, overlap boundary & Harmony contrast.")
    parser.add_argument("--suite", choices=["all", "spikein", "leakage", "harmony", "overlap"], default="all")
    parser.add_argument("--skip-missing-optional", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "spikein"):
        run_spikein_suite(args.out_dir)
    if args.suite in ("all", "leakage"):
        run_leakage_suite(args.out_dir)
    if args.suite in ("all", "harmony"):
        run_harmony_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional)
    if args.suite in ("all", "overlap"):
        run_overlap_boundary_suite(args.out_dir)


if __name__ == "__main__":
    main()
