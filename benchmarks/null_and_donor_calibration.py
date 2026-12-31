"""Benchmark module: Spectral null calibration, Donor-Block LODO (PBMC/Pancreas/COVID-19), rank confusion & sensitivity."""

from __future__ import annotations

import argparse
import gc
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.extmath import randomized_svd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, fit_calgep, fit_nnls_batch, spectral_novelty_gate
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    res_path,
    build_reference_atlas,
    exact_singular_values_fast,
    fit_symphony_gated,
    fit_symphony_ref,
    gavish_donoho_k,
    has_optional_package,
    hungarian_prog_prauc,
    load_baron_donors,
    load_h5ad_filtered,
    load_kang_with_donors,
    load_lee2020_with_donors,
    marchenko_pastur_k,
    ref_gene_mask,
    screenot_k,
    slice_genes,
)
from calgep.core import (
    _compute_usage_match_weights,
    _make_residual_operator,
    _multinomial_null_s1,
    sketch_mean_vector,
)


def _eval_gates_against_sketch(
    dataset: str,
    scenario: str,
    is_null: bool,
    seed: int,
    Xq: Any,
    H_ref: np.ndarray,
    ref_sketch: dict[str, Any],
    alpha: float = 0.01,
    n_draws: int = 200,
) -> list[dict]:
    Xq_dense = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
    C0 = fit_nnls_batch(Xq, H_ref)
    w = _compute_usage_match_weights(C0, ref_sketch["match_features"], append_l1=True)
    if int(np.sum(w > 0.0)) < 2:
        w = np.full(ref_sketch["n_ref"], 1.0 / ref_sketch["n_ref"], dtype=np.float64)
    mu_w = sketch_mean_vector(ref_sketch, w)

    op_q = _make_residual_operator(Xq, C0, H_ref, mu_w)
    k_cap = min(20, H_ref.shape[0])
    k_rc, S_rc, tau_rc, _ = spectral_novelty_gate(
        op_q, ref_sketch=ref_sketch, ref_weights=w, k_max=k_cap, n_draws=n_draws, alpha=alpha, seed=seed
    )

    R_c = (Xq_dense - C0 @ H_ref) - mu_w[None, :]
    k_pg, S_pg, tau_pg, _ = spectral_novelty_gate(
        R_c, ref_sketch=None, allow_perm_fallback=True, k_max=k_cap, n_draws=100, alpha=alpha, seed=seed
    )
    s_full = exact_singular_values_fast(R_c)
    k_gd, rat_gd, tau_gd, k_gd_raw = gavish_donoho_k(R_c, k_cap=k_cap, s=s_full)
    k_mp, rat_mp, tau_mp, k_mp_raw = marchenko_pastur_k(R_c, k_cap=k_cap, s=s_full, use_std=False)
    k_sn, rat_sn, tau_sn, k_sn_raw = screenot_k(R_c, k_cap=k_cap, s=s_full)

    return [
        {
            "dataset": dataset, "scenario": scenario, "is_null": is_null, "seed": seed,
            "gate": "RefCal-Gate", "k_pred": k_rc, "k_pred_raw": k_rc,
            "tau": tau_rc, "s1_over_tau": float(S_rc[0] / max(tau_rc, 1e-12)),
            "false_positive": int(is_null and k_rc > 0), "missed_signal": int((not is_null) and k_rc == 0),
        },
        {
            "dataset": dataset, "scenario": scenario, "is_null": is_null, "seed": seed,
            "gate": "ScreeNOT (2023)", "k_pred": k_sn, "k_pred_raw": k_sn_raw,
            "tau": tau_sn, "s1_over_tau": rat_sn,
            "false_positive": int(is_null and k_sn_raw > 0), "missed_signal": int((not is_null) and k_sn_raw == 0),
        },
        {
            "dataset": dataset, "scenario": scenario, "is_null": is_null, "seed": seed,
            "gate": "PermGate (Horn PA)", "k_pred": k_pg, "k_pred_raw": k_pg,
            "tau": tau_pg, "s1_over_tau": float(S_pg[0] / max(tau_pg, 1e-12)),
            "false_positive": int(is_null and k_pg > 0), "missed_signal": int((not is_null) and k_pg == 0),
        },
        {
            "dataset": dataset, "scenario": scenario, "is_null": is_null, "seed": seed,
            "gate": "Gavish-Donoho SVHT", "k_pred": k_gd, "k_pred_raw": k_gd_raw,
            "tau": tau_gd, "s1_over_tau": rat_gd,
            "false_positive": int(is_null and k_gd_raw > 0), "missed_signal": int((not is_null) and k_gd_raw == 0),
        },
        {
            "dataset": dataset, "scenario": scenario, "is_null": is_null, "seed": seed,
            "gate": "Marchenko-Pastur", "k_pred": k_mp, "k_pred_raw": k_mp_raw,
            "tau": tau_mp, "s1_over_tau": rat_mp,
            "false_positive": int(is_null and k_mp_raw > 0), "missed_signal": int((not is_null) and k_mp_raw == 0),
        },
    ]


def run_rmt_null_suite(out_dir: Path) -> None:
    t0 = time.time()
    rows: list[dict] = []

    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond_k = np.asarray(obs_k["condition"])
    ct_k = np.asarray(obs_k["cell_type"])
    ctrl_idx, stim_idx = np.where(cond_k == "control")[0], np.where(cond_k == "stimulated")[0]

    for seed in (0, 1, 2):
        rng = np.random.default_rng(100 + seed)
        perm_ctrl = rng.permutation(ctrl_idx)
        ref_idx, held_ctrl = perm_ctrl[:4000], perm_ctrl[4000:]
        g_mask = ref_gene_mask(X_k[ref_idx], min_frac=0.01)
        X_ref_k = slice_genes(X_k[ref_idx], g_mask)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_k, k_ref=12, seed=seed)
        sketch = build_reference_sketch(X_ref_k, H_ref, C_ref=C_ref, seed=seed)
        rows.extend(_eval_gates_against_sketch("Kang_PBMC", "Null_Control", True, seed, slice_genes(X_k[rng.choice(held_ctrl, 2000, replace=False)], g_mask), H_ref, sketch))
        rows.extend(_eval_gates_against_sketch("Kang_PBMC", "Mixed50_IFNb", False, seed, slice_genes(X_k[np.concatenate([rng.choice(held_ctrl, 1000, replace=False), rng.choice(stim_idx, 1000, replace=False)])], g_mask), H_ref, sketch))
        rows.extend(_eval_gates_against_sketch("Kang_PBMC", "Rare5pct_IFNb", False, seed, slice_genes(X_k[np.concatenate([rng.choice(held_ctrl, 1900, replace=False), rng.choice(stim_idx, 100, replace=False)])], g_mask), H_ref, sketch))

    X_ctrl, ct_ctrl = X_k[ctrl_idx], ct_k[ctrl_idx]
    del X_k
    gc.collect()
    for holdout in ("B", "NK", "Dendritic"):
        in_idx = np.where(ct_ctrl != holdout)[0]
        for seed in (0, 1, 2):
            rng = np.random.default_rng(300 + seed)
            perm_in = rng.permutation(in_idx)
            n_ref = min(3500, len(perm_in) - 1500)
            g_mask = ref_gene_mask(X_ctrl[perm_in[:n_ref]], min_frac=0.01)
            X_ref_c = slice_genes(X_ctrl[perm_in[:n_ref]], g_mask)
            C_ref, H_ref, _ = build_reference_atlas(X_ref_c, k_ref=10, seed=seed)
            sketch = build_reference_sketch(X_ref_c, H_ref, C_ref=C_ref, seed=seed)
            rows.extend(_eval_gates_against_sketch(f"Kang_UnseenCT_{holdout}", "Null_Control", True, seed, slice_genes(X_ctrl[rng.choice(perm_in[n_ref:], 1500, replace=False)], g_mask), H_ref, sketch))
    del X_ctrl
    gc.collect()

    for ds, fn, pos_c, sc_mix, soff in [
        ("Haber_Salm", "haber_salmonella.h5ad", "Salmonella", "Mixed50_Salm", 200),
        ("Haber_Hpoly", "haber_hpoly.h5ad", "Hpoly.Day10", "Mixed50_Hpoly", 500),
    ]:
        Xh, _, obsh = load_h5ad_filtered(DATA_RAW_DIR / fn, min_frac=0.0, sparse_csr=True, return_linear=False)
        ch = np.asarray(obsh["condition"])
        ci, pi = np.where(ch == "Control")[0], np.where(ch == pos_c)[0]
        for seed in (0, 1, 2):
            rng = np.random.default_rng(soff + seed)
            pc = rng.permutation(ci)
            g_mask = ref_gene_mask(Xh[pc[:1700]], min_frac=0.01)
            X_ref_h = slice_genes(Xh[pc[:1700]], g_mask)
            C_ref, H_ref, _ = build_reference_atlas(X_ref_h, k_ref=10, seed=seed)
            sketch = build_reference_sketch(X_ref_h, H_ref, C_ref=C_ref, seed=seed)
            rows.extend(_eval_gates_against_sketch(ds, "Null_Control", True, seed, slice_genes(Xh[rng.choice(pc[1700:], 1000, replace=False)], g_mask), H_ref, sketch))
            rows.extend(_eval_gates_against_sketch(ds, sc_mix, False, seed, slice_genes(Xh[np.concatenate([rng.choice(pc[1700:], 500, replace=False), rng.choice(pi, 500, replace=False)])], g_mask), H_ref, sketch))
        del Xh
        gc.collect()

    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
    mask_b = np.isin(np.asarray(obsp["celltype"]), ["alpha", "beta", "ductal", "acinar", "delta", "gamma"]) & (np.asarray(obsp["sample"]) == "Baron")
    Xb, ctb = Xp[mask_b], np.asarray(obsp["celltype"])[mask_b]
    del Xp
    gc.collect()
    no_ac = np.where(ctb != "acinar")[0]
    for seed in (0, 1, 2):
        rng = np.random.default_rng(400 + seed)
        p = rng.permutation(no_ac)
        C_ref, H_ref, _ = build_reference_atlas(Xb[p[:4000]], k_ref=10, seed=seed)
        sketch = build_reference_sketch(Xb[p[:4000]], H_ref, C_ref=C_ref, seed=seed)
        rows.extend(_eval_gates_against_sketch("Baron_Pancreas", "Null_Control", True, seed, Xb[rng.choice(p[4000:], 1500, replace=False)], H_ref, sketch))

    df = pd.DataFrame(rows)
    df.to_csv(res_path("null_calibration_rmt.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[rmt_null] Saved {len(df)} rows to {out_dir / 'null_calibration_rmt.csv'} in {time.time() - t0:.1f}s")


def run_covariate_suite(out_dir: Path) -> None:
    t0 = time.time()

    def _run_pair(Xq, H_ref, X_ref, C_ref, y_true, gt_diff, seed, sk_matched, sk_unif):
        def _metrics(res):
            k_p = int(res["k_new"])
            s1, tau = float(res["singular_values"][0]), float(res["null_threshold"])
            if gt_diff is not None and y_true is not None:
                ap = float(average_precision_score(y_true, res["novelty_score"])) if k_p > 0 else 0.0
                r_sg = float(pearsonr(res["C_new"].mean(axis=0) @ res["H_signed"], gt_diff)[0]) if k_p > 0 else 0.0
            else:
                ap, r_sg = float("nan"), float("nan")
            return k_p, s1, tau, s1 / max(tau, 1e-12), ap, r_sg

        res_m = fit_calgep(Xq, H_ref, ref_sketch=sk_matched, seed=seed)
        res_u = fit_calgep(Xq, H_ref, ref_sketch=sk_unif, seed=seed)
        Xq_d = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
        R_c_sn = (Xq_d - fit_nnls_batch(Xq_d, H_ref) @ H_ref) - res_m["mu_ref"][None, :]
        k_sn, rat_sn, tau_sn, k_sn_raw = screenot_k(R_c_sn, k_cap=min(20, H_ref.shape[0]))
        return _metrics(res_u), _metrics(res_m), (k_sn, k_sn_raw, tau_sn, rat_sn)

    X_k_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond, ct = obs_k["condition"].astype(str).values, obs_k["cell_type"].astype(str).values
    n_cnt = np.asarray(obs_k["n_counts"], dtype=np.float64)
    ctrl_i, stim_i = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]

    rng = np.random.default_rng(700)
    perm = rng.permutation(ctrl_i)
    ref_i, pool_i = perm[:4000], perm[4000:]
    gk_mask = ref_gene_mask(X_k_all[ref_i], min_frac=0.01)
    X_k = slice_genes(X_k_all, gk_mask)
    del X_k_all
    gt_k = np.asarray(X_k[stim_i].mean(axis=0) - X_k[ctrl_i].mean(axis=0)).ravel()
    C_k, H_k, _ = build_reference_atlas(X_k[ref_i], k_ref=12, seed=0, recompute_nnls=True)
    sk_k_m = build_reference_sketch(X_k[ref_i], H_k, C_ref=C_k, seed=0)
    sk_k_u = build_reference_sketch(X_k[ref_i], H_k, C_ref=C_k, enable_usage_matching=False, seed=0)
    pool_ct, pool_nc = ct[pool_i], n_cnt[pool_i]
    is_mono = np.isin(pool_ct, ["CD14+Mono", "FCGR3A+Mono"])
    is_lymph = np.isin(pool_ct, ["CD4T", "CD8T", "B", "NK"])
    is_cd4 = pool_ct == "CD4T"
    med_nc = float(np.median(pool_nc))
    n_mono_q = min(1125, int(is_mono.sum()))
    n_lymph_q = min(1500, int(is_lymph.sum()))
    n_cd4_q = min(1200, int(is_cd4.sum()))

    rows = []
    knn_rows = []
    kang_scenarios = [
        ("Null_Matched", True, rng.choice(pool_i, 1500, replace=False), None),
        ("Null_Mono75", True, np.concatenate([rng.choice(pool_i[is_mono], n_mono_q, replace=False), rng.choice(pool_i[~is_mono], 375, replace=False)]), None),
        ("Null_Lymph100", True, rng.choice(pool_i[is_lymph], n_lymph_q, replace=False), None),
        ("Null_CD4_100", True, rng.choice(pool_i[is_cd4], n_cd4_q, replace=False), None),
        ("Null_HighUMI", True, rng.choice(pool_i[pool_nc >= med_nc], 1500, replace=False), None),
        ("Null_LowUMI", True, rng.choice(pool_i[pool_nc < med_nc], 1500, replace=False), None),
        ("Null_SmallSub200", True, rng.choice(pool_i[is_mono], 200, replace=False), None),
        ("Pert_IFNb50", False, np.concatenate([rng.choice(pool_i, 750, replace=False), rng.choice(stim_i, 750, replace=False)]), np.concatenate([np.zeros(750), np.ones(750)])),
        ("Pert_Mono25", False, np.concatenate([rng.choice(pool_i[is_mono], n_mono_q, replace=False), rng.choice(stim_i, 375, replace=False)]), np.concatenate([np.zeros(n_mono_q), np.ones(375)])),
    ]
    for name, is_null, q_idx, yq in kang_scenarios:
        u_m, m_m, sn_m = _run_pair(X_k[q_idx], H_k, X_k[ref_i], C_k, yq, gt_k, 0, sk_k_m, sk_k_u)
        rows.append({
            "dataset": "Kang_PBMC", "scenario": name, "is_null": is_null, "n_q": len(q_idx),
            "unif_k": u_m[0], "unif_s1": u_m[1], "unif_tau": u_m[2], "unif_s1_over_tau": u_m[3],
            "matched_k": m_m[0], "matched_s1": m_m[1], "matched_tau": m_m[2], "matched_s1_over_tau": m_m[3],
            "screenot_k": sn_m[0], "screenot_k_raw": sn_m[1], "screenot_tau": sn_m[2], "screenot_s1_over_tau": sn_m[3],
            "matched_prauc": m_m[4], "matched_signed_r": m_m[5],
        })
        if name in ("Null_Mono75", "Null_Lymph100", "Null_HighUMI", "Pert_IFNb50", "Pert_Mono25"):
            for knn in (5, 10, 15, 30, 50):
                rk_n = fit_calgep(X_k[q_idx], H_k, ref_sketch=sk_k_m, n_neighbors=knn, seed=0)
                kp_n = int(rk_n["k_new"])
                s1_n, tau_n = float(rk_n["singular_values"][0]), float(rk_n["null_threshold"])
                ap_n = float(average_precision_score(yq, rk_n["novelty_score"])) if (yq is not None and kp_n > 0) else float("nan")
                knn_rows.append({
                    "dataset": "Kang_PBMC", "scenario": name, "is_null": is_null, "n_neighbors": knn,
                    "k_new": kp_n, "s1_over_tau": s1_n / max(tau_n, 1e-12), "pert_prauc": ap_n,
                })
    del X_k
    gc.collect()

    X_p_all, _, obs_p = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    tgt_p = obs_p["gene_target"].astype(str).values
    phase_p = obs_p["phase"].astype(str).values
    nc_p = np.asarray(obs_p["n_counts"], dtype=np.float64)
    nt_i = np.where(tgt_p == "NT")[0]
    ifn_i = np.where(np.isin(tgt_p, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
    rng_p = np.random.default_rng(701)
    perm_p = rng_p.permutation(nt_i)
    ref_p, pool_p = perm_p[:1200], perm_p[1200:]
    gp_mask = ref_gene_mask(X_p_all[ref_p], min_frac=0.01)
    X_p = slice_genes(X_p_all, gp_mask)
    del X_p_all
    gt_p = np.asarray(X_p[ifn_i].mean(axis=0) - X_p[nt_i].mean(axis=0)).ravel()
    C_pp, H_pp, _ = build_reference_atlas(X_p[ref_p], k_ref=12, seed=0, recompute_nnls=True)
    sk_p_m = build_reference_sketch(X_p[ref_p], H_pp, C_ref=C_pp, seed=0)
    sk_p_u = build_reference_sketch(X_p[ref_p], H_pp, C_ref=C_pp, enable_usage_matching=False, seed=0)
    p_ph, p_nc = phase_p[pool_p], nc_p[pool_p]
    med_np = float(np.median(p_nc))
    for name, is_null, q_idx, yq in [
        ("Null_Matched", True, rng_p.choice(pool_p, min(800, len(pool_p)), replace=False), None),
        ("Null_G1_Only", True, rng_p.choice(pool_p[p_ph == "G1"], min(450, int(np.sum(p_ph == "G1"))), replace=False), None),
        ("Null_S_Only", True, rng_p.choice(pool_p[p_ph == "S"], min(450, int(np.sum(p_ph == "S"))), replace=False), None),
        ("Null_G2M_Only", True, rng_p.choice(pool_p[p_ph == "G2M"], min(450, int(np.sum(p_ph == "G2M"))), replace=False), None),
        ("Null_HighUMI", True, rng_p.choice(pool_p[p_nc >= med_np], min(500, int(np.sum(p_nc >= med_np))), replace=False), None),
        ("Null_LowUMI", True, rng_p.choice(pool_p[p_nc < med_np], min(500, int(np.sum(p_nc < med_np))), replace=False), None),
        ("Pert_IFNGR50", False, np.concatenate([rng_p.choice(pool_p, 400, replace=False), rng_p.choice(ifn_i, min(400, len(ifn_i)), replace=False)]), np.concatenate([np.zeros(400), np.ones(min(400, len(ifn_i)))])),
    ]:
        u_m, m_m, sn_m = _run_pair(X_p[q_idx], H_pp, X_p[ref_p], C_pp, yq, gt_p, 0, sk_p_m, sk_p_u)
        rows.append({
            "dataset": "Papalexi_ECCITE", "scenario": name, "is_null": is_null, "n_q": len(q_idx),
            "unif_k": u_m[0], "unif_s1": u_m[1], "unif_tau": u_m[2], "unif_s1_over_tau": u_m[3],
            "matched_k": m_m[0], "matched_s1": m_m[1], "matched_tau": m_m[2], "matched_s1_over_tau": m_m[3],
            "screenot_k": sn_m[0], "screenot_k_raw": sn_m[1], "screenot_tau": sn_m[2], "screenot_s1_over_tau": sn_m[3],
            "matched_prauc": m_m[4], "matched_signed_r": m_m[5],
        })
    del X_p
    gc.collect()

    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
    mask_b = np.isin(np.asarray(obsp["celltype"]), ["alpha", "beta", "ductal", "acinar", "delta", "gamma"]) & (np.asarray(obsp["sample"]) == "Baron")
    Xb, ctb = Xp[mask_b], np.asarray(obsp["celltype"])[mask_b]
    del Xp
    gc.collect()
    no_ac, ac_i = np.where(ctb != "acinar")[0], np.where(ctb == "acinar")[0]
    rng_b = np.random.default_rng(702)
    perm_b = rng_b.permutation(no_ac)
    ref_b, pool_b = perm_b[:3000], perm_b[3000:]
    C_bb, H_bb, _ = build_reference_atlas(Xb[ref_b], k_ref=10, seed=0, recompute_nnls=True)
    sk_b_m = build_reference_sketch(Xb[ref_b], H_bb, C_ref=C_bb, seed=0)
    sk_b_u = build_reference_sketch(Xb[ref_b], H_bb, C_ref=C_bb, enable_usage_matching=False, seed=0)
    p_ctb = ctb[pool_b]
    b_alpha = pool_b[p_ctb == "alpha"]
    b_beta = pool_b[p_ctb == "beta"]
    b_duct = pool_b[p_ctb == "ductal"]
    b_endo = pool_b[np.isin(p_ctb, ["alpha", "beta", "delta", "gamma"])]
    n_al = min(800, len(b_alpha))
    n_be = min(800, len(b_beta))
    n_du = min(400, len(b_duct))
    for name, is_null, q_idx in [
        ("Null_Matched", True, rng_b.choice(pool_b, min(1500, len(pool_b)), replace=False)),
        ("Null_Alpha80", True, np.concatenate([rng_b.choice(b_alpha, n_al, replace=False), rng_b.choice(pool_b[p_ctb != "alpha"], max(100, n_al // 4), replace=False)])),
        ("Null_Beta80", True, np.concatenate([rng_b.choice(b_beta, n_be, replace=False), rng_b.choice(pool_b[p_ctb != "beta"], max(100, n_be // 4), replace=False)])),
        ("Null_EndocrineOnly", True, rng_b.choice(b_endo, min(1500, len(b_endo)), replace=False)),
        ("Null_Ductal80", True, np.concatenate([rng_b.choice(b_duct, n_du, replace=False), rng_b.choice(pool_b[p_ctb != "ductal"], max(50, n_du // 4), replace=False)])),
        ("Null_Sub200_Alpha", True, rng_b.choice(b_alpha, min(200, len(b_alpha)), replace=False)),
    ]:
        u_m, m_m, sn_m = _run_pair(Xb[q_idx], H_bb, Xb[ref_b], C_bb, None, None, 0, sk_b_m, sk_b_u)
        rows.append({
            "dataset": "Baron_Pancreas", "scenario": name, "is_null": is_null, "n_q": len(q_idx),
            "unif_k": u_m[0], "unif_s1": u_m[1], "unif_tau": u_m[2], "unif_s1_over_tau": u_m[3],
            "matched_k": m_m[0], "matched_s1": m_m[1], "matched_tau": m_m[2], "matched_s1_over_tau": m_m[3],
            "screenot_k": sn_m[0], "screenot_k_raw": sn_m[1], "screenot_tau": sn_m[2], "screenot_s1_over_tau": sn_m[3],
            "matched_prauc": float("nan"), "matched_signed_r": float("nan"),
        })
        if name == "Null_Ductal80":
            for knn in (5, 10, 15, 30, 50):
                rb_n = fit_calgep(Xb[q_idx], H_bb, ref_sketch=sk_b_m, n_neighbors=knn, seed=0)
                knn_rows.append({
                    "dataset": "Baron_Pancreas", "scenario": name, "is_null": True, "n_neighbors": knn,
                    "k_new": int(rb_n["k_new"]),
                    "s1_over_tau": float(rb_n["singular_values"][0] / max(rb_n["null_threshold"], 1e-12)),
                    "pert_prauc": float("nan"),
                })

    df = pd.DataFrame(rows)
    df.to_csv(res_path("null_covariate_stress.csv", base_dir=out_dir, mkdir=True), index=False)
    pd.DataFrame(knn_rows).to_csv(res_path("knn_sensitivity.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[covariate] Saved {len(df)} covariate rows and {len(knn_rows)} knn sensitivity rows in {time.time() - t0:.1f}s")


def _eval_lodo_gates(
    tier: str,
    dataset: str,
    held_out: str,
    X_ref: Any,
    X_q: Any,
    genes: np.ndarray,
    k_ref: int,
    seed: int,
    ref_donors: np.ndarray | None = None,
    query_donors: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    is_null: bool = True,
    filter_on_ref: bool = True,
) -> list[dict]:
    if filter_on_ref:
        g_mask = ref_gene_mask(X_ref, min_frac=0.01)
        X_ref = slice_genes(X_ref, g_mask)
        X_q = slice_genes(X_q, g_mask)
        genes = genes[g_mask]
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=k_ref, seed=seed)
    sk_cell = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=None, seed=seed)
    sk_unif = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=None, enable_usage_matching=False, seed=seed)
    sk_db = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, ref_donors=ref_donors, seed=seed) if ref_donors is not None else None

    Xq_dense = X_q.toarray().astype(np.float64) if sparse.issparse(X_q) else np.asarray(X_q, dtype=np.float64)
    res_cell = fit_calgep(X_q, H_ref, ref_sketch=sk_cell, seed=seed)
    res_unif = fit_calgep(X_q, H_ref, ref_sketch=sk_unif, seed=seed)
    mu_w = res_cell["mu_ref"]
    R_q_c = (Xq_dense - fit_nnls_batch(Xq_dense, H_ref) @ H_ref) - mu_w[None, :]
    s_lodo = exact_singular_values_fast(R_q_c)
    k_pa, S_pa, tau_pa, _ = spectral_novelty_gate(
        R_q_c, allow_perm_fallback=True, k_max=min(20, k_ref), n_draws=100, alpha=0.01, seed=seed
    )
    k_gd, rat_gd, _, k_gd_raw = gavish_donoho_k(R_q_c, k_cap=min(20, k_ref), s=s_lodo)
    k_mp, rat_mp, _, k_mp_raw = marchenko_pastur_k(R_q_c, k_cap=min(20, k_ref), s=s_lodo, use_std=False)
    k_sn, rat_sn, _, k_sn_raw = screenot_k(R_q_c, k_cap=min(20, k_ref), s=s_lodo)

    def _row(gate_name: str, res_obj: dict | None, k_p: int, k_r: int, rat: float, hs_tag: str = "") -> dict:
        ap = (
            float(average_precision_score(y_eval, res_obj["novelty_score"]))
            if (res_obj is not None and y_eval is not None and y_eval.min() != y_eval.max() and k_p > 0)
            else (0.0 if (y_eval is not None and y_eval.min() != y_eval.max()) else float("nan"))
        )
        return {
            "tier": tier, "dataset": dataset, "held_out": held_out, "is_null": is_null,
            "n_ref": int(X_ref.shape[0]), "n_q": int(X_q.shape[0]), "gate": gate_name,
            "k_pred": int(k_p), "k_raw": int(k_r),
            "is_fp": int(is_null and int(k_p) > 0),
            "missed_signal": int((not is_null) and int(k_p) == 0),
            "s1_over_tau": float(rat), "pert_prauc": ap, "top_genes": hs_tag,
        }

    def _top_tags(res: dict) -> str:
        if int(res["k_new"]) == 0:
            return ""
        return ",".join(list(genes[np.argsort(res["H_signed"][0])[::-1][:4]]))

    rows = [
        _row("ScreeNOT (2023)", None, k_sn, k_sn_raw, rat_sn),
        _row("PermGate (Horn PA)", None, k_pa, k_pa, float(S_pa[0] / max(tau_pa, 1e-12))),
        _row("Gavish-Donoho SVHT", None, k_gd, k_gd_raw, rat_gd),
        _row("Marchenko-Pastur", None, k_mp, k_mp_raw, rat_mp),
        _row("CalGEP_UniformRefCal", res_unif, res_unif["k_new"], res_unif["k_new"], res_unif["singular_values"][0] / max(res_unif["null_threshold"], 1e-12), _top_tags(res_unif)),
        _row("CalGEP_CellLevel", res_cell, res_cell["k_new"], res_cell["k_new"], res_cell["singular_values"][0] / max(res_cell["null_threshold"], 1e-12), _top_tags(res_cell)),
    ]
    if sk_db is not None:
        res_db = fit_calgep(X_q, H_ref, ref_sketch=sk_db, query_donors=query_donors, seed=seed)
        lbl = "CalGEP_DonorBlock_Multi" if (query_donors is not None and len(np.unique(query_donors)) > 1) else "CalGEP_DonorBlock"
        rows.append(_row(lbl, res_db, res_db["k_new"], res_db["k_new"], res_db["singular_values"][0] / max(res_db["null_threshold"], 1e-12), _top_tags(res_db)))
    return rows


def run_lodo_suite(out_dir: Path) -> None:
    t0 = time.time()
    all_rows: list[dict] = []
    rng = np.random.default_rng(42)

    X_k, genes_k, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond_k = obs_k["condition"].astype(str).values
    donors_all = obs_k["donor"].astype(str).values
    ctrl_idx = np.where(cond_k == "control")[0]
    stim_idx = np.where(cond_k == "stimulated")[0]
    donors_c = donors_all[ctrl_idx]
    uniq_d = sorted(np.unique(donors_c), key=lambda d: -int(np.sum(donors_c == d)))

    for d in uniq_d:
        qm = donors_c == d
        ri = np.where(~qm)[0]
        if len(ri) > 4000:
            ri = rng.choice(ri, 4000, replace=False)
        all_rows.extend(_eval_lodo_gates("Tier1A_LODO_KangPBMC", "Kang2018_PBMC", f"Donor_{d}", X_k[ctrl_idx[ri]], X_k[ctrl_idx[qm]], genes_k, 7, 42, ref_donors=donors_c[ri]))

    # Multi-donor Kang holdout (D_q = 2: compare D_q=1 worst-case vs explicit query_donors)
    qm2 = np.isin(donors_c, uniq_d[:2])
    ri2 = np.where(~qm2)[0]
    if len(ri2) > 4000:
        ri2 = rng.choice(ri2, 4000, replace=False)
    all_rows.extend(_eval_lodo_gates("Tier1A_LODO_KangPBMC", "Kang2018_PBMC", "TwoDonors_Holdout", X_k[ctrl_idx[ri2]], X_k[ctrl_idx[qm2]], genes_k, 7, 42, ref_donors=donors_c[ri2], query_donors=donors_c[qm2]))

    # Tier1C_RefDonorPooling: effect of pooling 1, 2, 4, 7 healthy reference donors on held-out donor null gap (drives Fig. S8B)
    for test_d in uniq_d[:3]:
        other_ds = [od for od in uniq_d if od != test_d]
        qm = donors_c == test_d
        for n_pool_d in (1, 2, 4, 7):
            pool_ds = other_ds[:n_pool_d]
            ri_p = np.where(np.isin(donors_c, pool_ds))[0]
            if len(ri_p) > 3500:
                ri_p = rng.choice(ri_p, 3500, replace=False)
            g_mp = ref_gene_mask(X_k[ctrl_idx[ri_p]], min_frac=0.01)
            X_ref_p = slice_genes(X_k[ctrl_idx[ri_p]], g_mp)
            C_p, H_p, _ = build_reference_atlas(X_ref_p, k_ref=7, seed=42)
            sk_p = build_reference_sketch(X_ref_p, H_p, C_ref=C_p, ref_donors=None, seed=42)
            res_p = fit_calgep(slice_genes(X_k[ctrl_idx[qm]], g_mp), H_p, ref_sketch=sk_p, seed=42)
            all_rows.append({
                "tier": "Tier1C_RefDonorPooling", "dataset": "Kang2018_PBMC",
                "held_out": f"Donor_{test_d}_Ref{n_pool_d}donors", "is_null": True,
                "n_ref": int(len(ri_p)), "n_q": int(np.sum(qm)), "gate": "CalGEP_CellLevel",
                "k_pred": int(res_p["k_new"]), "k_raw": int(res_p["k_new"]),
                "is_fp": int(int(res_p["k_new"]) > 0), "missed_signal": 0,
                "s1_over_tau": float(res_p["singular_values"][0] / max(res_p["null_threshold"], 1e-12)),
                "pert_prauc": float("nan"), "top_genes": "",
            })

    # Tier1D Rare 5%, Mixed 50%, Pure 100% strictly holding out Donor held_d for BOTH control and stim!
    held_d = uniq_d[0]
    ri_d = ctrl_idx[donors_c != held_d]
    if len(ri_d) > 4000:
        ri_d = rng.choice(ri_d, 4000, replace=False)
    q_ctrl_d = ctrl_idx[donors_c == held_d]
    q_stim_d = stim_idx[donors_all[stim_idx] == held_d]
    for name, frac in [("Rare_5pct", 0.05), ("Mixed_50pct", 0.50), ("Pure_100pct", 1.00)]:
        n_q = min(1500, len(q_ctrl_d) + len(q_stim_d))
        n_s = min(int(round(n_q * frac)), len(q_stim_d))
        n_c = n_q - n_s
        idx_q = np.concatenate([
            rng.choice(q_ctrl_d, n_c, replace=(n_c > len(q_ctrl_d))) if n_c > 0 else np.array([], int),
            rng.choice(q_stim_d, n_s, replace=False) if n_s > 0 else np.array([], int),
        ])
        y_q = np.concatenate([np.zeros(n_c, int), np.ones(n_s, int)])
        all_rows.extend(_eval_lodo_gates("Tier1D_LODO_Pert", "Kang2018_PBMC", f"Donor_{held_d}_{name}", X_k[ri_d], X_k[idx_q], genes_k, 7, 42, ref_donors=donors_all[ri_d], y_eval=y_q, is_null=False))
    del X_k
    gc.collect()

    # Tier1B Baron 4-donor LODO (strict ref-only gene filter inside _eval_lodo_gates)
    Xb, genes_b, obs_b = load_baron_donors(min_frac=0.0, sparse_csr=True)
    donors_b = obs_b["donor"].astype(str).values
    for d in ("human1", "human2", "human3", "human4"):
        qm = donors_b == d
        ri = np.where(~qm)[0]
        if len(ri) > 4000:
            ri = rng.choice(ri, 4000, replace=False)
        all_rows.extend(_eval_lodo_gates("Tier1B_LODO_Pancreas", "Baron2016_Pancreas", f"Donor_{d}", Xb[ri], Xb[qm], genes_b, 7, 42, ref_donors=donors_b[ri]))
    del Xb
    gc.collect()

    # Tier1C Clinical Lee2020 COVID-19 / Flu 20-donor cohort (if preprocessed)
    lee_path = DATA_RAW_DIR / "lee2020_covid_pbmc.h5ad"
    if lee_path.exists():
        Xl, genes_l, obs_l = load_lee2020_with_donors(min_frac=0.0, sparse_csr=True)
        cond_l = obs_l["condition"].astype(str).values
        donors_l = obs_l["donor"].astype(str).values
        h_mask = cond_l == "Healthy"
        h_donors = sorted(np.unique(donors_l[h_mask]))
        for d in h_donors:
            qm = h_mask & (donors_l == d)
            rm = h_mask & (donors_l != d)
            ri = np.where(rm)[0]
            if len(ri) > 4000:
                ri = rng.choice(ri, 4000, replace=False)
            qi = np.where(qm)[0]
            if len(qi) > 2000:
                qi = rng.choice(qi, 2000, replace=False)
            all_rows.extend(_eval_lodo_gates("Tier1C_LODO_COVID_Cohort", "Lee2020_COVID19", f"Healthy_LODO_{d}", Xl[ri], Xl[qi], genes_l, 12, 42, ref_donors=donors_l[ri]))

        # All Healthy reference -> Multi-donor Flu & COVID-19 queries
        h_idx = np.where(h_mask)[0]
        if len(h_idx) > 4000:
            h_idx = rng.choice(h_idx, 4000, replace=False)
        for pcond in ("Influenza", "COVID-19"):
            p_idx = np.where(cond_l == pcond)[0]
            qi = rng.choice(p_idx, min(2500, len(p_idx)), replace=False)
            all_rows.extend(_eval_lodo_gates("Tier1C_Clinical_MultiDonor", "Lee2020_COVID19", f"Pure_{pcond}_MultiDonor", Xl[h_idx], Xl[qi], genes_l, 12, 42, ref_donors=donors_l[h_idx], query_donors=donors_l[qi], is_null=False))
        del Xl
        gc.collect()
    else:
        print("[lodo] Note: lee2020_covid_pbmc.h5ad not yet present; skipped Tier1C Lee2020 COVID-19 block.")

    # Tier2 Cross-Protocol Boundary (CRITICAL: pancreas.h5ad .X is z-scored; always read non-negative log1p .raw.X)
    Xp, genes_p, obsp = load_h5ad_filtered(
        DATA_RAW_DIR / "pancreas.h5ad", min_frac=0.0, use_raw_if_present=True, sparse_csr=True, return_linear=False
    )
    sample = obsp["sample"].astype(str).values
    for r_lbl, r_val, q_lbl, q_val in [
        ("Baron_inDrop", "Baron", "Muraro_CELSeq2", "Muraro"),
        ("Baron_inDrop", "Baron", "Segerstolpe_SmartSeq2", "Segerstolpe"),
        ("Muraro_CELSeq2", "Muraro", "Segerstolpe_SmartSeq2", "Segerstolpe"),
    ]:
        ri, qi = np.where(sample == r_val)[0], np.where(sample == q_val)[0]
        if len(ri) > 3000:
            ri = rng.choice(ri, 3000, replace=False)
        if len(qi) > 1500:
            qi = rng.choice(qi, 1500, replace=False)
        all_rows.extend(_eval_lodo_gates("Tier2_CrossProtocol", "Pancreas_4Tech", f"{r_lbl}_to_{q_lbl}", Xp[ri], Xp[qi], genes_p, 7, 42, filter_on_ref=False))

    pd.DataFrame(all_rows).to_csv(res_path("donor_lodo_null_and_rare.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[lodo] Saved {len(all_rows)} rows to {out_dir / 'donor_lodo_null_and_rare.csv'} in {time.time() - t0:.1f}s")


def run_multiprog_suite(out_dir: Path) -> None:
    t0 = time.time()

    def _run_track(track_name, X_bg, novel_pools, k_ref, n_ref, n_q, n_per_prog, n_reps=5, filter_on_ref=True):
        prog_names = list(novel_pools.keys())
        rows = []
        for rep in range(n_reps):
            seed = 100 + rep
            rng = np.random.default_rng(seed)
            perm_bg = rng.permutation(X_bg.shape[0])
            ref_idx, held_bg = perm_bg[:n_ref], perm_bg[n_ref:]
            if filter_on_ref:
                g_mask = ref_gene_mask(X_bg[ref_idx], min_frac=0.01)
                X_ref_tr = slice_genes(X_bg[ref_idx], g_mask, to_dense_f64=True)
            else:
                g_mask = None
                X_ref_tr = X_bg[ref_idx].toarray().astype(np.float64) if sparse.issparse(X_bg) else np.asarray(X_bg[ref_idx], dtype=np.float64)
            C_ref, H_ref, _ = build_reference_atlas(X_ref_tr, k_ref=k_ref, seed=seed)
            sketch = build_reference_sketch(X_ref_tr, H_ref, C_ref=C_ref, seed=seed)
            for k_true in range(len(prog_names) + 1):
                combos = list(itertools.combinations(prog_names, k_true))
                active = list(combos[rep % len(combos)]) if k_true > 0 else []
                n_bg_q = n_q - k_true * n_per_prog
                bg_part = X_bg[rng.choice(held_bg, size=n_bg_q, replace=(n_bg_q > len(held_bg)))]
                parts = [slice_genes(bg_part, g_mask, to_dense_f64=True) if g_mask is not None else (bg_part.toarray().astype(np.float64) if sparse.issparse(bg_part) else np.asarray(bg_part, dtype=np.float64))]
                labels = ["bg"] * n_bg_q
                for nm in active:
                    pool = novel_pools[nm]
                    p_sub = pool[rng.choice(pool.shape[0], size=n_per_prog, replace=(n_per_prog > pool.shape[0]))]
                    parts.append(slice_genes(p_sub, g_mask, to_dense_f64=True) if g_mask is not None else (p_sub.toarray().astype(np.float64) if sparse.issparse(p_sub) else np.asarray(p_sub, dtype=np.float64)))
                    labels.extend([nm] * n_per_prog)
                Xq = np.vstack(parts).astype(np.float64)
                prog_labels = np.asarray(labels)
                C_q0 = fit_nnls_batch(Xq, H_ref)
                res_og = fit_calgep(Xq, H_ref, ref_sketch=sketch, seed=seed)
                k_og = int(res_og["k_new"])
                R_q_c = (Xq - C_q0 @ H_ref) - res_og["mu_ref"][None, :]
                k_pa, _, _, _ = spectral_novelty_gate(R_q_c, allow_perm_fallback=True, k_max=k_ref, n_draws=100, alpha=0.01, seed=seed)
                k_gd, _, _, k_gd_raw = gavish_donoho_k(R_q_c, k_cap=k_ref)
                k_mp, _, _, k_mp_raw = marchenko_pastur_k(R_q_c, k_cap=k_ref)
                rows.extend([
                    {"track": track_name, "rep": rep, "k_true": k_true, "active_progs": "+".join(active) if active else "Null", "gate": "CalGEP_RefCal", "k_pred": k_og, "k_raw": k_og, "exact_match": int(k_og == k_true), "within_1": int(abs(k_og - k_true) <= 1), "abs_err": abs(k_og - k_true), "mean_prog_prauc": hungarian_prog_prauc(res_og["C_new"], prog_labels, active)},
                    {"track": track_name, "rep": rep, "k_true": k_true, "active_progs": "+".join(active) if active else "Null", "gate": "Horn_PA", "k_pred": int(k_pa), "k_raw": int(k_pa), "exact_match": int(k_pa == k_true), "within_1": int(abs(k_pa - k_true) <= 1), "abs_err": abs(k_pa - k_true), "mean_prog_prauc": float("nan")},
                    {"track": track_name, "rep": rep, "k_true": k_true, "active_progs": "+".join(active) if active else "Null", "gate": "Gavish_Donoho", "k_pred": k_gd, "k_raw": k_gd_raw, "exact_match": int(k_gd == k_true), "within_1": int(abs(k_gd - k_true) <= 1), "abs_err": abs(k_gd - k_true), "mean_prog_prauc": float("nan")},
                    {"track": track_name, "rep": rep, "k_true": k_true, "active_progs": "+".join(active) if active else "Null", "gate": "Marchenko_Pastur", "k_pred": k_mp, "k_raw": k_mp_raw, "exact_match": int(k_mp == k_true), "within_1": int(abs(k_mp - k_true) <= 1), "abs_err": abs(k_mp - k_true), "mean_prog_prauc": float("nan")},
                ])
        return rows

    all_rows = []
    X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond, ct = obs_k["condition"].astype(str).values, obs_k["cell_type"].astype(str).values
    bg_mask = (cond == "control") & np.isin(ct, ["CD4T", "CD14+Mono", "FCGR3A+Mono"])
    novel_k = {
        "B": X_k[(cond == "control") & (ct == "B")],
        "NK": X_k[(cond == "control") & (ct == "NK")],
        "Dendritic": X_k[(cond == "control") & (ct == "Dendritic")],
        "IFNb_CD4T": X_k[(cond == "stimulated") & (ct == "CD4T")],
    }
    all_rows.extend(_run_track("Kang2018_PBMC_MultiState", X_k[bg_mask], novel_k, k_ref=8, n_ref=3000, n_q=2000, n_per_prog=200, n_reps=5, filter_on_ref=True))
    del X_k, novel_k
    gc.collect()

    Xp_mp, _, obsp_mp = load_h5ad_filtered(
        DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=False, return_linear=False
    )
    m_baron = obsp_mp["sample"].astype(str).values == "Baron"
    X_b = Xp_mp[m_baron]
    ct_b = obsp_mp["celltype"].astype(str).values[m_baron]
    del Xp_mp, obsp_mp
    gc.collect()
    bg_b = np.isin(ct_b, ["alpha", "beta", "delta", "gamma"])
    novel_b = {k: X_b[ct_b == k] for k in ("acinar", "ductal", "endothelial", "activated_stellate")}
    all_rows.extend(_run_track("Baron2016_Pancreas_MultiLineage", X_b[bg_b], novel_b, k_ref=8, n_ref=3000, n_q=1500, n_per_prog=150, n_reps=5, filter_on_ref=False))

    pd.DataFrame(all_rows).to_csv(res_path("multiprog_rank_confusion.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[multiprog] Saved {len(all_rows)} rows in {time.time() - t0:.1f}s")


def run_alpha_sketch_kref_suite(out_dir: Path, skip_missing_optional: bool = False) -> None:
    t0 = time.time()
    rows: list[dict] = []

    X_k_all, genes_k_all, obs_k = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond, ct, donors = obs_k["condition"].astype(str).values, obs_k["cell_type"].astype(str).values, obs_k["donor"].astype(str).values
    ctrl_i, stim_i = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
    rng = np.random.default_rng(42)
    donors_c = donors[ctrl_i]
    held_d = sorted(np.unique(donors_c), key=lambda d: -int(np.sum(donors_c == d)))[0]
    ref_l = np.where(donors_c != held_d)[0][:3500]
    g_mask_a = ref_gene_mask(X_k_all[ctrl_i[ref_l]], min_frac=0.01)
    genes_k = genes_k_all[g_mask_a]
    X_k = slice_genes(X_k_all, g_mask_a)
    del X_k_all
    gt_k = np.asarray(X_k[stim_i].mean(axis=0) - X_k[ctrl_i].mean(axis=0)).ravel()
    q_null_d = ctrl_i[donors_c == held_d]
    q_stim_d = stim_i[donors[stim_i] == held_d]

    C_ref, H_ref, _ = build_reference_atlas(X_k[ctrl_i[ref_l]], k_ref=10, seed=42)
    sk_r64 = build_reference_sketch(X_k[ctrl_i[ref_l]], H_ref, C_ref=C_ref, ref_donors=donors_c[ref_l], seed=42)

    q_cases = [
        ("Null_LODO_Donor1015", True, X_k[q_null_d], None),
        ("Null_LymphOnly", True, X_k[ctrl_i[np.isin(ct[ctrl_i], ["CD4T", "B", "NK"]) & (donors_c == held_d)]], None),
        ("Pert_LODO_Rare5pct", False, sparse.vstack([X_k[rng.choice(q_null_d, min(1425, len(q_null_d)), replace=False)], X_k[rng.choice(q_stim_d, 75, replace=False)]]), np.concatenate([np.zeros(min(1425, len(q_null_d))), np.ones(75)])),
        ("Pert_LODO_Mixed50", False, sparse.vstack([X_k[rng.choice(q_null_d, 750, replace=False)], X_k[rng.choice(q_stim_d, 750, replace=False)]]), np.concatenate([np.zeros(750), np.ones(750)])),
    ]

    for alpha in (0.001, 0.01, 0.05):
        for sc_name, is_null, Xq_sub, yq in q_cases:
            t_q0 = time.perf_counter()
            res = fit_calgep(Xq_sub, H_ref, ref_sketch=sk_r64, alpha=alpha, n_draws=200, seed=42)
            rows.append({
                "sweep": "alpha_sensitivity", "param_name": "alpha", "param_val": str(alpha),
                "scenario": sc_name, "is_null": is_null, "k_new": int(res["k_new"]),
                "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                "tau": float(res["null_threshold"]),
                "pert_prauc": float(average_precision_score(yq, res["novelty_score"])) if (yq is not None and res["k_new"] > 0) else (0.0 if yq is not None else float("nan")),
                "signed_r": float(pearsonr(res["C_new"].mean(0) @ res["H_signed"], gt_k)[0]) if res["k_new"] > 0 else 0.0,
                "runtime_sec": time.perf_counter() - t_q0,
            })

    for rk, nd in ((32, 200), (64, 50), (64, 100), (64, 200), (64, 500), (128, 200)):
        t_b0 = time.perf_counter()
        sk_t = build_reference_sketch(X_k[ctrl_i[ref_l]], H_ref, C_ref=C_ref, ref_donors=donors_c[ref_l], rank=rk, seed=42)
        t_build = time.perf_counter() - t_b0
        for sc_name, is_null, Xq_sub, yq in (q_cases[0], q_cases[2]):
            t_q0 = time.perf_counter()
            res = fit_calgep(Xq_sub, H_ref, ref_sketch=sk_t, alpha=0.01, n_draws=nd, seed=42)
            rows.append({
                "sweep": "sketch_rank_draws", "param_name": f"r={rk}_B={nd}", "param_val": f"{rk}/{nd}",
                "scenario": sc_name, "is_null": is_null, "k_new": int(res["k_new"]),
                "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                "tau": float(res["null_threshold"]), "pert_prauc": t_build, "signed_r": float("nan"),
                "runtime_sec": time.perf_counter() - t_q0,
            })

    for kr in (6, 8, 12, 16, 20):
        Ck_r, Hk_r, _ = build_reference_atlas(X_k[ctrl_i[ref_l]], k_ref=kr, seed=42)
        sk_kr = build_reference_sketch(X_k[ctrl_i[ref_l]], Hk_r, C_ref=Ck_r, ref_donors=donors_c[ref_l], seed=42)
        for sc_name, is_null, Xq_sub, yq in (q_cases[0], q_cases[3]):
            res = fit_calgep(Xq_sub, Hk_r, ref_sketch=sk_kr, alpha=0.01, n_draws=200, seed=42)
            rows.append({
                "sweep": "kref_sensitivity", "param_name": "k_ref", "param_val": str(kr),
                "scenario": sc_name, "is_null": is_null, "k_new": int(res["k_new"]),
                "s1_over_tau": float(res["singular_values"][0] / max(res["null_threshold"], 1e-12)),
                "tau": float(res["null_threshold"]),
                "pert_prauc": float(average_precision_score(yq, res["novelty_score"])) if (yq is not None and res["k_new"] > 0) else float("nan"),
                "signed_r": float(pearsonr(res["C_new"].mean(0) @ res["H_signed"], gt_k)[0]) if res["k_new"] > 0 else 0.0,
                "runtime_sec": float("nan"),
            })

    if has_optional_package("symphonypy") and has_optional_package("scanpy"):
        Xd = X_k.toarray()
        X_ref_d = Xd[ctrl_i[ref_l]]
        X_q_d = Xd[q_null_d]
        rs_ungated = fit_symphony_ref(X_ref_d, ct[ctrl_i[ref_l]], X_ref_d[:400], X_q_d, genes_k, k_extra=2, seed=42)
        rs_gated = fit_symphony_gated(X_ref_d, ct[ctrl_i[ref_l]], X_ref_d[:400], X_q_d, genes_k, ref_donors=donors_c[ref_l], seed=42)
        rows.extend([
            {"sweep": "symphony_null_gate", "param_name": "method", "param_val": "Symphony_Ungated", "scenario": "Null_LODO_Donor1015", "is_null": True, "k_new": 2, "s1_over_tau": float("nan"), "tau": float("nan"), "pert_prauc": float("nan"), "signed_r": float("nan"), "runtime_sec": rs_ungated["runtime"]},
            {"sweep": "symphony_null_gate", "param_name": "method", "param_val": "Symphony+RefCal-Gate", "scenario": "Null_LODO_Donor1015", "is_null": True, "k_new": int(rs_gated["k_new"]), "s1_over_tau": float(rs_gated["singular_values"][0] / max(rs_gated["null_threshold"], 1e-12)), "tau": float(rs_gated["null_threshold"]), "pert_prauc": float("nan"), "signed_r": float("nan"), "runtime_sec": rs_gated["runtime"]},
        ])

    pd.DataFrame(rows).to_csv(res_path("alpha_and_sketch_sensitivity.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[alpha_sketch] Saved {len(rows)} rows to {out_dir / 'alpha_and_sketch_sensitivity.csv'} in {time.time() - t0:.1f}s")


def run_calibration_diagnostics_suite(out_dir: Path) -> None:
    """Reproducibly generate N_q scaling (Fig S1 / Table S2), K_ref robustness (Fig S2 / Table S3),
    draw convergence & NNDSVD vs Random init (Fig S5), and ortho_beta sensitivity CSVs."""
    t0 = time.time()
    from benchmarks.lib import corr_abs, run_mu_custom

    # 1. Direct Multinomial-Gram N_q calibration parity across 3 real atlases (strict ref-only gene filter)
    nq_rows: list[dict] = []
    X_k_all, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    cond_k = obs_k["condition"].astype(str).values
    ct_k = obs_k["cell_type"].astype(str).values
    ctrl_k, stim_k = np.where(cond_k == "control")[0], np.where(cond_k == "stimulated")[0]

    rng_k = np.random.default_rng(110)
    pk = rng_k.permutation(ctrl_k)
    gk_nq = ref_gene_mask(X_k_all[pk[:3500]], min_frac=0.01)
    X_k = slice_genes(X_k_all, gk_nq)
    gt_k = np.asarray(X_k[stim_k].mean(axis=0) - X_k[ctrl_k].mean(axis=0)).ravel()
    C_rk, H_rk, _ = build_reference_atlas(X_k[pk[:3500]], k_ref=12, seed=0)
    sk_k = build_reference_sketch(X_k[pk[:3500]], H_rk, C_ref=C_rk, seed=0)
    held_k = pk[3500:]
    for n_q in (200, 500, 1000, 2000, 3500):
        qi = rng_k.choice(held_k, size=min(n_q, len(held_k)), replace=(n_q > len(held_k)))
        res = fit_calgep(X_k[qi], H_rk, ref_sketch=sk_k, alpha=0.01, n_draws=200, seed=0)
        s1, tau = float(res["singular_values"][0]), float(res["null_threshold"])
        nq_rows.append({"dataset": "Kang_PBMC", "n_q": int(len(qi)), "emp_s1": s1, "tau_alpha01": tau, "ratio_s1_tau": s1 / max(tau, 1e-12), "k_pred": int(res["k_new"])})

    Xh_all, _, obsh = load_h5ad_filtered(DATA_RAW_DIR / "haber_salmonella.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ci_h = np.where(obsh["condition"].astype(str).values == "Control")[0]
    rng_h = np.random.default_rng(111)
    ph = rng_h.permutation(ci_h)
    gh_nq = ref_gene_mask(Xh_all[ph[:1500]], min_frac=0.01)
    Xh = slice_genes(Xh_all, gh_nq)
    del Xh_all
    C_rh, H_rh, _ = build_reference_atlas(Xh[ph[:1500]], k_ref=10, seed=0)
    sk_h = build_reference_sketch(Xh[ph[:1500]], H_rh, C_ref=C_rh, seed=0)
    held_h = ph[1500:]
    for n_q in (200, 500, 1000):
        qi = rng_h.choice(held_h, size=min(n_q, len(held_h)), replace=False)
        res = fit_calgep(Xh[qi], H_rh, ref_sketch=sk_h, alpha=0.01, n_draws=200, seed=0)
        s1, tau = float(res["singular_values"][0]), float(res["null_threshold"])
        nq_rows.append({"dataset": "Haber_Intestine", "n_q": int(len(qi)), "emp_s1": s1, "tau_alpha01": tau, "ratio_s1_tau": s1 / max(tau, 1e-12), "k_pred": int(res["k_new"])})
    del Xh
    gc.collect()

    Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
    mb = (obsp["sample"].astype(str).values == "Baron") & (obsp["celltype"].astype(str).values != "acinar")
    Xb = Xp[mb]
    m_b6 = (obsp["sample"].astype(str).values == "Baron") & np.isin(obsp["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
    Xb_all_b = Xp[m_b6]
    ctb_all_b = obsp["celltype"].astype(str).values[m_b6]
    del Xp
    gc.collect()
    rng_b = np.random.default_rng(112)
    pb = rng_b.permutation(Xb.shape[0])
    C_rb, H_rb, _ = build_reference_atlas(Xb[pb[:3500]], k_ref=10, seed=0)
    sk_b = build_reference_sketch(Xb[pb[:3500]], H_rb, C_ref=C_rb, seed=0)
    held_b = pb[3500:]
    for n_q in (200, 500, 1000, 2000, 3500):
        qi = rng_b.choice(held_b, size=min(n_q, len(held_b)), replace=(n_q > len(held_b)))
        res = fit_calgep(Xb[qi], H_rb, ref_sketch=sk_b, alpha=0.01, n_draws=200, seed=0)
        s1, tau = float(res["singular_values"][0]), float(res["null_threshold"])
        nq_rows.append({"dataset": "Pancreas_Baron", "n_q": int(len(qi)), "emp_s1": s1, "tau_alpha01": tau, "ratio_s1_tau": s1 / max(tau, 1e-12), "k_pred": int(res["k_new"])})
    del Xb
    gc.collect()
    pd.DataFrame(nq_rows).to_csv(res_path("calibration_nq_scaling.csv", base_dir=out_dir, mkdir=True), index=False)

    # 2. K_ref sensitivity: CalGEP vs PermGate (valid n_draws=100) across K_ref in {6, 8, 12, 16, 20} x 2 seeds
    kr_rows: list[dict] = []
    for kr in (6, 8, 12, 16, 20):
        for seed in (0, 1):
            rng_s = np.random.default_rng(120 + seed)
            p_s = rng_s.permutation(ctrl_k)
            ri_s, hc_s = p_s[:3500], p_s[3500:]
            gk_s = ref_gene_mask(X_k_all[ri_s], min_frac=0.01)
            X_rs = slice_genes(X_k_all[ri_s], gk_s)
            C_rs, H_rs, _ = build_reference_atlas(X_rs, k_ref=kr, seed=seed)
            sk_s = build_reference_sketch(X_rs, H_rs, C_ref=C_rs, seed=seed)
            sc_defs = [
                ("1_RealNull", rng_s.choice(hc_s, 1500, replace=False), None),
                ("2_Mixed50", np.concatenate([rng_s.choice(hc_s, 750, replace=False), rng_s.choice(stim_k, 750, replace=False)]), np.concatenate([np.zeros(750, int), np.ones(750, int)])),
                ("3_Rare5pct", np.concatenate([rng_s.choice(hc_s, 1425, replace=False), rng_s.choice(stim_k, 75, replace=False)]), np.concatenate([np.zeros(1425, int), np.ones(75, int)])),
            ]
            for sc_lbl, q_i, y_q in sc_defs:
                Xq_s = slice_genes(X_k_all[q_i], gk_s, to_dense_f64=True)
                res_cg = fit_calgep(Xq_s, H_rs, ref_sketch=sk_s, seed=seed)
                ap_cg = float(average_precision_score(y_q, res_cg["novelty_score"])) if (y_q is not None and res_cg["k_new"] > 0) else (float(y_q.mean()) if y_q is not None else float("nan"))
                auc_cg = float(roc_auc_score(y_q, res_cg["novelty_score"])) if (y_q is not None and res_cg["k_new"] > 0) else (0.5 if y_q is not None else float("nan"))
                kr_rows.append({"k_ref": kr, "seed": seed, "scenario": sc_lbl, "method": "CalGEP(RefCal)", "k_pred": int(res_cg["k_new"]), "auroc": auc_cg, "prauc": ap_cg})

                C0_s = fit_nnls_batch(Xq_s, H_rs)
                Rc_s = (Xq_s - C0_s @ H_rs) - res_cg["mu_ref"][None, :]
                k_pg, _, _, (U_pg, S_pg, _) = spectral_novelty_gate(
                    Rc_s, ref_sketch=None, allow_perm_fallback=True, k_max=min(20, kr), n_draws=100, alpha=0.01, seed=seed
                )
                if y_q is not None and k_pg > 0:
                    C_pg = np.abs(U_pg[:, :k_pg] * S_pg[:k_pg][None, :])
                    ap_pg = float(average_precision_score(y_q, C_pg.sum(1)))
                    auc_pg = float(roc_auc_score(y_q, C_pg.sum(1)))
                else:
                    ap_pg = float(y_q.mean()) if y_q is not None else float("nan")
                    auc_pg = 0.5 if y_q is not None else float("nan")
                kr_rows.append({"k_ref": kr, "seed": seed, "scenario": sc_lbl, "method": "PermGate", "k_pred": int(k_pg), "auroc": auc_pg, "prauc": ap_pg})
    pd.DataFrame(kr_rows).to_csv(res_path("kref_robustness.csv", base_dir=out_dir, mkdir=True), index=False)

    # 3. Draw convergence B in {50, 100, 200, 500} + NNDSVD vs Random init 10-seed stability (replaces legacy v5_draw & exp18_init)
    draw_rows: list[dict] = []
    lymph_hc = held_k[np.isin(ct_k[held_k], ["CD4T", "CD8T", "B", "NK"])]
    q_draw_cases = [
        ("Null_Matched", X_k[rng_k.choice(held_k, 1500, replace=False)]),
        ("Null_LymphOnly", X_k[rng_k.choice(lymph_hc, min(1500, len(lymph_hc)), replace=False)]),
        ("Rare_5pct", X_k[np.concatenate([rng_k.choice(held_k, 1425, replace=False), rng_k.choice(stim_k, 75, replace=False)])]),
        ("Mixed_50pct", X_k[np.concatenate([rng_k.choice(held_k, 750, replace=False), rng_k.choice(stim_k, 750, replace=False)])]),
    ]
    for sc_lbl, Xq_d in q_draw_cases:
        for B in (50, 100, 200, 500):
            s1s, taus, ks = [], [], []
            for sd in (0, 1, 2):
                r_b = fit_calgep(Xq_d, H_rk, ref_sketch=sk_k, n_draws=B, alpha=0.01, seed=sd)
                s1s.append(float(r_b["singular_values"][0]))
                taus.append(float(r_b["null_threshold"]))
                ks.append(int(r_b["k_new"]))
            tau_m, tau_sd = float(np.mean(taus)), float(np.std(taus))
            draw_rows.append({
                "scenario": sc_lbl, "B": B, "s1_mean": float(np.mean(s1s)),
                "tau_mean": tau_m, "tau_sd": tau_sd, "tau_cv_pct": 100.0 * tau_sd / max(tau_m, 1e-12),
                "ratio_s1_tau": float(np.mean(s1s)) / max(tau_m, 1e-12), "k_pred_mean": float(np.mean(ks)),
            })
    pd.DataFrame(draw_rows).to_csv(res_path("draw_convergence.csv", base_dir=out_dir, mkdir=True), index=False)

    init_rows: list[dict] = []
    for sc_lbl, frac in [("Mixed50", 0.50), ("Rare5pct", 0.05)]:
        n_q = 1500
        n_p = int(round(n_q * frac))
        q_i = np.concatenate([rng_k.choice(held_k, n_q - n_p, replace=False), rng_k.choice(stim_k, n_p, replace=False)])
        Xq_in = X_k[q_i].toarray().astype(np.float64)
        yq_in = np.concatenate([np.zeros(n_q - n_p, int), np.ones(n_p, int)])
        C0_in = fit_nnls_batch(Xq_in, H_rk)
        base_r = fit_calgep(Xq_in, H_rk, ref_sketch=sk_k, seed=0)
        k_in = max(int(base_r["k_new"]), 1)
        for sd in range(10):
            r_nnd = fit_calgep(Xq_in, H_rk, ref_sketch=sk_k, seed=sd)
            sr_nnd = corr_abs(r_nnd["C_new"].mean(0) @ r_nnd["H_signed"], gt_k) if r_nnd["k_new"] > 0 else 0.0
            ap_nnd = float(average_precision_score(yq_in, r_nnd["C_new"].sum(1))) if r_nnd["k_new"] > 0 else 0.0
            init_rows.append({"scenario": sc_lbl, "init": "NNDSVD", "seed": sd, "prauc": ap_nnd, "signed_r": sr_nnd, "n_iter": int(r_nnd["n_iter_used"])})

            _, Cn_r, _, Hs_r, _, it_r = run_mu_custom(Xq_in, H_rk, k_in, C0_in, init_mode="random", n_iter=35, tol=1e-4, seed=sd, mu_ref=base_r["mu_ref"])
            sr_rnd = corr_abs(Cn_r.mean(0) @ Hs_r, gt_k)
            ap_rnd = float(average_precision_score(yq_in, Cn_r.sum(1)))
            init_rows.append({"scenario": sc_lbl, "init": "Random", "seed": sd, "prauc": ap_rnd, "signed_r": sr_rnd, "n_iter": int(it_r)})
    pd.DataFrame(init_rows).to_csv(res_path("init_stability.csv", base_dir=out_dir, mkdir=True), index=False)

    # 4. Multi-cohort 3-seed ortho_beta sensitivity across beta in {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}
    from benchmarks.lib import corr_signed, eval_ct_transfer

    betas = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    beta_mc_rows: list[dict] = []
    # Cohort A: Kang PBMC Mixed 50% (3 seeds) + Cohort B: Kang Spike-In 50% (3 seeds)
    for sd in (0, 1, 2):
        rng_m = np.random.default_rng(130 + sd)
        pm = rng_m.permutation(ctrl_k)
        tpl_cm, ref_m, clf_m, he_m = pm[:400], pm[400:3400], pm[3400:4200], pm[4200:]
        tpl_sm = rng_m.permutation(stim_k)[:400]
        gm = ref_gene_mask(X_k_all[ref_m], min_frac=0.01)
        X_ref_m = slice_genes(X_k_all[ref_m], gm, to_dense_f64=True)
        C_rm, H_rm, _ = build_reference_atlas(X_ref_m, k_ref=10, seed=sd)
        sk_m = build_reference_sketch(X_ref_m, H_rm, C_ref=C_rm, seed=sd)
        C_tr_m = fit_nnls_batch(slice_genes(X_k_all[clf_m], gm, to_dense_f64=True), H_rm)
        ct_tr_m = ct_k[clf_m]
        gt_m = np.asarray(slice_genes(X_k_all[stim_k], gm).mean(axis=0) - slice_genes(X_k_all[ctrl_k], gm).mean(axis=0)).ravel()

        q_m50 = np.concatenate([rng_m.choice(he_m, 750, replace=False), rng_m.choice(stim_k, 750, replace=False)])
        Xq_m50 = slice_genes(X_k_all[q_m50], gm, to_dense_f64=True)
        yq_m50 = np.concatenate([np.zeros(750, int), np.ones(750, int)])
        ctq_m50 = ct_k[q_m50]

        delta_m = np.asarray(slice_genes(X_k_all[tpl_sm], gm).mean(axis=0) - slice_genes(X_k_all[tpl_cm], gm).mean(axis=0)).ravel()
        X_sp_c = slice_genes(X_k_all[rng_m.choice(he_m, 1000, replace=False)], gm, to_dense_f64=True)
        C_sp_true = fit_nnls_batch(X_sp_c, H_rm)
        act_sp = np.zeros(1000, dtype=bool)
        act_sp[:500] = True
        X_sp_m = X_sp_c.copy()
        X_sp_m[act_sp] = np.maximum(X_sp_m[act_sp] + rng_m.uniform(0.7, 1.3, size=500)[:, None] * delta_m[None, :], 0.0)
        C0_sp = fit_nnls_batch(X_sp_m, H_rm)
        err_c0_sp = float(np.mean(np.linalg.norm(C0_sp[act_sp] - C_sp_true[act_sp], axis=1)))

        for beta in betas:
            rb = fit_calgep(Xq_m50, H_rm, ref_sketch=sk_m, ortho_beta=beta, seed=sd)
            acc_b, f1_b = eval_ct_transfer(C_tr_m, ct_tr_m, rb["C_ref"][yq_m50 == 1], ctq_m50[yq_m50 == 1], sd)
            mc_b = float((rb["H_new"] @ H_rm.T).max()) if rb["k_new"] > 0 else 0.0
            ap_b = float(average_precision_score(yq_m50, rb["novelty_score"])) if rb["k_new"] > 0 else 0.5
            sr_b = corr_signed(rb["C_new"].mean(0) @ rb["H_signed"], gt_m) if rb["k_new"] > 0 else 0.0
            beta_mc_rows.append({
                "cohort": "Kang_PBMC_Mixed50", "seed": sd, "ortho_beta": beta, "k_new": int(rb["k_new"]),
                "macro_f1": f1_b, "micro_acc": acc_b, "prauc": ap_b, "signed_r": sr_b,
                "max_cos_h_ref": mc_b, "l2_red_pct": float("nan"), "n_iter": int(rb["n_iter_used"]),
            })

            rsp = fit_calgep(X_sp_m, H_rm, ref_sketch=sk_m, ortho_beta=beta, seed=sd)
            err_sp = float(np.mean(np.linalg.norm(rsp["C_ref"][act_sp] - C_sp_true[act_sp], axis=1)))
            mc_sp = float((rsp["H_new"] @ H_rm.T).max()) if rsp["k_new"] > 0 else 0.0
            ap_sp = float(average_precision_score(act_sp.astype(int), rsp["novelty_score"])) if rsp["k_new"] > 0 else 0.5
            sr_sp = corr_signed(rsp["C_new"].mean(0) @ rsp["H_signed"], delta_m) if rsp["k_new"] > 0 else 0.0
            beta_mc_rows.append({
                "cohort": "Kang_SpikeIn_50pct", "seed": sd, "ortho_beta": beta, "k_new": int(rsp["k_new"]),
                "macro_f1": float("nan"), "micro_acc": float("nan"), "prauc": ap_sp, "signed_r": sr_sp,
                "max_cos_h_ref": mc_sp, "l2_red_pct": 100.0 * (err_c0_sp - err_sp) / max(err_c0_sp, 1e-12),
                "n_iter": int(rsp["n_iter_used"]),
            })

    # Cohort C: Baron Pancreas Unseen Acinar 15% (3 seeds)
    seen_bi = np.where(ctb_all_b != "acinar")[0]
    uns_bi = np.where(ctb_all_b == "acinar")[0]
    gt_ac = np.asarray(Xb_all_b[uns_bi].mean(axis=0) - Xb_all_b[seen_bi].mean(axis=0)).ravel()
    for sd in (0, 1, 2):
        rng_bm = np.random.default_rng(140 + sd)
        pb_m = rng_bm.permutation(seen_bi)
        ref_bm, clf_bm, he_bm = pb_m[:3000], pb_m[3000:3800], pb_m[3800:]
        X_ref_bm = Xb_all_b[ref_bm].toarray().astype(np.float64)
        C_rbm, H_rbm, _ = build_reference_atlas(X_ref_bm, k_ref=10, seed=sd)
        sk_bm = build_reference_sketch(X_ref_bm, H_rbm, C_ref=C_rbm, seed=sd)
        C_tr_bm = fit_nnls_batch(Xb_all_b[clf_bm].toarray().astype(np.float64), H_rbm)
        ct_tr_bm = ctb_all_b[clf_bm]
        q_bm = np.concatenate([rng_bm.choice(he_bm, 1020, replace=False), rng_bm.choice(uns_bi, 180, replace=False)])
        Xq_bm = Xb_all_b[q_bm].toarray().astype(np.float64)
        yq_bm = (ctb_all_b[q_bm] == "acinar").astype(int)
        ctq_bm = ctb_all_b[q_bm]
        for beta in betas:
            rbm = fit_calgep(Xq_bm, H_rbm, ref_sketch=sk_bm, ortho_beta=beta, seed=sd)
            acc_bm, f1_bm = eval_ct_transfer(C_tr_bm, ct_tr_bm, rbm["C_ref"][yq_bm == 0], ctq_bm[yq_bm == 0], sd)
            mc_bm = float((rbm["H_new"] @ H_rbm.T).max()) if rbm["k_new"] > 0 else 0.0
            ap_bm = float(average_precision_score(yq_bm, rbm["novelty_score"])) if rbm["k_new"] > 0 else 0.15
            sr_bm = corr_signed(rbm["C_new"].mean(0) @ rbm["H_signed"], gt_ac) if rbm["k_new"] > 0 else 0.0
            beta_mc_rows.append({
                "cohort": "Baron_UnseenAcinar_15pct", "seed": sd, "ortho_beta": beta, "k_new": int(rbm["k_new"]),
                "macro_f1": f1_bm, "micro_acc": acc_bm, "prauc": ap_bm, "signed_r": sr_bm,
                "max_cos_h_ref": mc_bm, "l2_red_pct": float("nan"), "n_iter": int(rbm["n_iter_used"]),
            })

    df_bmc = pd.DataFrame(beta_mc_rows)
    df_bmc.to_csv(res_path("ortho_beta_multicohort_sensitivity.csv", base_dir=out_dir, mkdir=True), index=False)
    # Keep backward-compatible Kang 3-seed aggregated ortho_beta_sensitivity.csv for Fig S3C
    kang_b = df_bmc[df_bmc["cohort"] == "Kang_PBMC_Mixed50"].groupby("ortho_beta", as_index=False).agg(
        k_new=("k_new", "mean"),
        mixed50_macro_f1=("macro_f1", "mean"),
        mixed50_macro_f1_sd=("macro_f1", "std"),
        mixed50_micro_acc=("micro_acc", "mean"),
        mixed50_micro_acc_sd=("micro_acc", "std"),
        mixed50_prauc=("prauc", "mean"),
        mixed50_signed_r=("signed_r", "mean"),
        max_cos_h_ref=("max_cos_h_ref", "mean"),
        n_iter=("n_iter", "mean"),
    )
    kang_b.to_csv(res_path("ortho_beta_sensitivity.csv", base_dir=out_dir, mkdir=True), index=False)

    # 5. Small-D Donor-Block Operating Boundary Power Curve (D in {3, 4, 6, 8, 12}, 5 seeds)
    dp_rows: list[dict] = []
    for n_d in (3, 4, 6, 8, 12):
        for sd in range(5):
            rng_d = np.random.default_rng(800 + n_d * 20 + sd)
            g_d, k_d, per_d = 300, 5, 80
            H_d = rng_d.uniform(0.05, 0.35, size=(k_d, g_d))
            H_d /= np.linalg.norm(H_d, axis=1, keepdims=True)
            d_eff = rng_d.normal(0.0, 0.14, size=(n_d + 1, g_d))
            Xr_l, dr_l = [], []
            for di in range(n_d):
                Cd = rng_d.uniform(0.4, 1.8, size=(per_d, k_d))
                Xr_l.append(np.maximum(Cd @ H_d + d_eff[di][None, :] + rng_d.normal(0.0, 0.08, size=(per_d, g_d)), 0.0))
                dr_l.extend([f"d{di}"] * per_d)
            Xr_d = np.vstack(Xr_l)
            sk_d = build_reference_sketch(Xr_d, H_d, ref_donors=np.array(dr_l), min_donor_cells=50, seed=sd)
            Cq_d = rng_d.uniform(0.4, 1.8, size=(160, k_d))
            Xq_null = np.maximum(Cq_d @ H_d + d_eff[n_d][None, :] + rng_d.normal(0.0, 0.08, size=(160, g_d)), 0.0)
            v_p = np.zeros((1, g_d))
            v_p[0, :25] = 1.0 / np.sqrt(25.0)
            for reg_lbl, amp in [("Null_LODO", 0.0), ("Moderate_Shift", 2.0), ("Strong_Shift", 3.5)]:
                Xq_cur = Xq_null if amp == 0.0 else np.maximum(Xq_null + rng_d.uniform(0.7, 1.3, size=(160, 1)) * amp * v_p, 0.0)
                r_d = fit_calgep(Xq_cur, H_d, ref_sketch=sk_d, n_draws=200, alpha=0.01, seed=sd)
                dp_rows.append({
                    "n_ref_donors": n_d, "seed": sd, "regime": reg_lbl,
                    "k_new": int(r_d["k_new"]),
                    "detected": int(r_d["k_new"] > 0),
                    "s1_over_tau": float(r_d["singular_values"][0] / max(r_d["null_threshold"], 1e-12)),
                })
    pd.DataFrame(dp_rows).to_csv(res_path("donor_count_power.csv", base_dir=out_dir, mkdir=True), index=False)
    del X_k_all, X_k, Xb_all_b
    gc.collect()
    print(f"[diag] Saved nq_scaling, kref_robustness, draw_convergence, init_stability, multi-cohort ortho_beta & donor_count_power in {time.time() - t0:.1f}s")


def _fpr_split_worker(args: tuple[str, int, int]) -> list[dict]:
    """Run strictly non-overlapping cell-disjoint matched-null blocks on one (dataset, split_id)."""
    ds_name, split_id, n_queries = args
    os.environ["OMP_NUM_THREADS"] = "1"
    alphas = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)

    if ds_name == "Kang_PBMC":
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        pool_all = np.where(obs["condition"].astype(str).values == "control")[0]
        n_ref, n_q, k_ref, filter_ref = 3000, 1000, 10, True
    elif ds_name == "Baron_Pancreas":
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
        pool_all = np.where((obs["sample"].astype(str).values == "Baron") & np.isin(obs["celltype"].astype(str).values, ["alpha", "beta", "ductal", "delta", "gamma"]))[0]
        n_ref, n_q, k_ref, filter_ref = 3000, 700, 10, False
    elif ds_name == "Papalexi_ECCITE":
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        pool_all = np.where(obs["gene_target"].astype(str).values == "NT")[0]
        n_ref, n_q, k_ref, filter_ref = 1000, 600, 6, True
        is_ext = False
    elif ds_name == "Zheng_68k_PBMC":
        # External untouched healthy human PBMC atlas (never used during calibration development)
        X_all, _, _ = load_h5ad_filtered(DATA_RAW_DIR / "zheng_68k_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        pool_all = np.arange(X_all.shape[0], dtype=int)
        n_ref, n_q, k_ref, filter_ref = 3000, 1200, 10, True
        is_ext = True
    else:
        raise ValueError(ds_name)
    if ds_name in ("Kang_PBMC", "Baron_Pancreas"):
        is_ext = False

    rng = np.random.default_rng(1000 + split_id * 37)
    perm = rng.permutation(pool_all)
    ref_i, held_i = perm[:n_ref], perm[n_ref:]
    if filter_ref:
        g_mask = ref_gene_mask(X_all[ref_i], min_frac=0.01)
        X_ref = slice_genes(X_all[ref_i], g_mask)
        X_held = slice_genes(X_all[held_i], g_mask)
    else:
        X_ref = X_all[ref_i]
        X_held = X_all[held_i]

    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=k_ref, seed=split_id)
    sketch = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, seed=split_id)
    Z_boot = sketch["Z_boot"]
    cell_perp = sketch["cell_perp_boot"]
    g_minus_r = max(int(sketch["n_genes"]) - int(sketch["rank"]), 1)
    n_draws = 200
    out_rows: list[dict] = []

    # Strictly non-overlapping disjoint blocks inside held_i (zero shared cells between any two queries in a split)
    max_disjoint = X_held.shape[0] // n_q
    n_blocks = min(int(n_queries), int(max_disjoint))
    for q_rep in range(n_blocks):
        q_sub = np.arange(q_rep * n_q, (q_rep + 1) * n_q)
        Xq = X_held[q_sub]
        C0 = fit_nnls_batch(Xq, H_ref)
        w = _compute_usage_match_weights(C0, sketch["match_features"], append_l1=True, knn_cache=sketch.get("knn_cache"))
        if int(np.sum(w > 0.0)) < 2:
            w = np.full(sketch["n_ref"], 1.0 / sketch["n_ref"], dtype=np.float64)
        mu_w = sketch_mean_vector(sketch, w)
        op_q = _make_residual_operator(Xq, C0, H_ref, mu_w)
        from calgep.core import _rsvd_operator
        _, S_q, _ = _rsvd_operator(op_q, n_components=min(5, k_ref), n_iter=4, seed=split_id * 100 + q_rep)
        s1 = float(S_q[0])

        n_eff = max(int(np.floor(1.0 / max(float(np.sum(w * w)), 1e-12))), 2)
        z_mu_w = w @ Z_boot
        Z_c = Z_boot - z_mu_w[None, :]
        e_perp_w = float(np.sum(w * cell_perp))
        rng_b = np.random.default_rng(split_id * 100 + q_rep + 100)
        s_null = _multinomial_null_s1(Z_c, w, int(Xq.shape[0]), n_eff, e_perp_w, n_draws, rng_b, g_minus_r=g_minus_r)

        # Evaluate exact empirical bootstrap p-value (Phipson-Smyth) and every nominal alpha simultaneously
        p_emp = float((1 + np.sum(s_null >= s1)) / (n_draws + 1))

        # Run official ScreeNOT on every non-overlapping null block (400/400 matched denominator)
        Xq_d = Xq.toarray().astype(np.float64) if sparse.issparse(Xq) else np.asarray(Xq, dtype=np.float64)
        R_c = (Xq_d - C0 @ H_ref) - mu_w[None, :]
        _, _, _, k_sn_raw = screenot_k(R_c, k_cap=min(20, k_ref))
        k_sn = float(k_sn_raw)
        sn_fp = float(k_sn_raw > 0)

        row: dict[str, Any] = {
            "dataset": ds_name,
            "is_external": bool(is_ext),
            "split_id": split_id,
            "query_rep": q_rep,
            "n_ref": int(X_ref.shape[0]),
            "n_q": int(Xq.shape[0]),
            "s1": s1,
            "p_boot": p_emp,
            "screenot_k_raw": k_sn,
            "screenot_fp": sn_fp,
        }
        for a in alphas:
            q_lvl = min(1.0, float(np.ceil((1.0 - a) * (n_draws + 1.0)) / n_draws))
            tau_a = float(np.quantile(s_null, q_lvl))
            a_tag = f"{a:.3f}".replace(".", "p")
            row[f"tau_{a_tag}"] = tau_a
            row[f"fp_{a_tag}"] = int(s1 > tau_a)
            if a == 0.01:
                row["s1_over_tau_0p01"] = s1 / max(tau_a, 1e-12)
        out_rows.append(row)
    return out_rows


def _fullgene_gap_worker(args: tuple[str, int]) -> list[dict]:
    """Compare same-R_ref gates (Exact Full-Gene Bootstrap, Raw Un-deflated Sketch, BBP-Shrunk Sketch) on null + perturbation power."""
    ds_name, seed = args
    os.environ["OMP_NUM_THREADS"] = "2"
    if ds_name == "Kang_PBMC":
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        cond = obs["condition"].astype(str).values
        pool = np.where(cond == "control")[0]
        pos_pool = np.where(cond == "stimulated")[0]
        n_ref, n_q, k_ref, filter_ref = 2000, 1000, 10, True
        pert_specs = [("Null_Matched", 0.0), ("Pert_Rare5pct", 0.05), ("Pert_Mixed50pct", 0.50)]
    else:
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
        samp = obs["sample"].astype(str).values
        ct = obs["celltype"].astype(str).values
        pool = np.where((samp == "Baron") & np.isin(ct, ["alpha", "beta", "ductal", "delta", "gamma"]))[0]
        pos_pool = np.where((samp == "Baron") & (ct == "acinar"))[0]
        n_ref, n_q, k_ref, filter_ref = 2000, 1000, 10, False
        pert_specs = [("Null_Matched", 0.0), ("Pert_Acinar15pct", 0.15), ("Pert_Acinar25pct", 0.25)]

    rng = np.random.default_rng(2027 + seed * 17)
    perm = rng.permutation(pool)
    ref_i, held_ctrl = perm[:n_ref], perm[n_ref:]
    if filter_ref:
        gm = ref_gene_mask(X_all[ref_i], min_frac=0.01)
        X_ref = slice_genes(X_all[ref_i], gm, to_dense_f64=True)
        X_held = slice_genes(X_all[held_ctrl], gm, to_dense_f64=True)
        X_pos = slice_genes(X_all[pos_pool], gm, to_dense_f64=True)
    else:
        X_ref = X_all[ref_i].toarray().astype(np.float64)
        X_held = X_all[held_ctrl].toarray().astype(np.float64)
        X_pos = X_all[pos_pool].toarray().astype(np.float64)

    C_ref, H_ref, R_ref = build_reference_atlas(X_ref, k_ref=k_ref, seed=seed)
    n_draws = 200
    q99 = min(1.0, float(np.ceil(0.99 * (n_draws + 1.0)) / n_draws))
    q95 = min(1.0, float(np.ceil(0.95 * (n_draws + 1.0)) / n_draws))

    sketches = {r_sk: build_reference_sketch(X_ref, H_ref, C_ref=C_ref, rank=r_sk, seed=seed) for r_sk in (32, 64, 128)}
    rows: list[dict] = []

    for sc_name, fp in pert_specs:
        n_pos = int(round(n_q * fp))
        n_c = n_q - n_pos
        qc = rng.choice(X_held.shape[0], size=n_c, replace=(n_c > X_held.shape[0]))
        if n_pos > 0:
            qp = rng.choice(X_pos.shape[0], size=n_pos, replace=(n_pos > X_pos.shape[0]))
            Xq = np.vstack([X_held[qc], X_pos[qp]])
        else:
            Xq = X_held[qc]

        C0 = fit_nnls_batch(Xq, H_ref)
        w = _compute_usage_match_weights(C0, C_ref, append_l1=True)
        n_eff = max(int(np.floor(1.0 / max(float(np.sum(w * w)), 1e-12))), 2)
        mu_exact_w = w @ R_ref
        R_ref_c = R_ref - mu_exact_w[None, :]
        R_q_c = (Xq - C0 @ H_ref) - mu_exact_w[None, :]
        _, S_emp, _ = randomized_svd(R_q_c, n_components=1, n_iter=5, random_state=seed)
        s1_emp = float(S_emp[0])

        # 1. Exact un-sketched full-gene reference bootstrap (same R_ref information, zero sketch approximation)
        rng_ex = np.random.default_rng(seed + 500)
        s_exact = np.empty(n_draws, dtype=np.float64)
        for b in range(n_draws):
            iq = rng_ex.choice(n_ref, size=n_q, replace=True, p=w)
            ir = rng_ex.choice(n_ref, size=n_eff, replace=True, p=w)
            R_b = R_ref_c[iq] - R_ref_c[ir].mean(axis=0, keepdims=True)
            _, sb, _ = randomized_svd(R_b, n_components=1, n_iter=4, random_state=seed + b)
            s_exact[b] = float(sb[0])
        tau_exact_01 = float(np.quantile(s_exact, q99))
        tau_exact_05 = float(np.quantile(s_exact, q95))

        ranks_eval = (32, 64, 128) if fp == 0.0 else (64,)
        for r_sk in ranks_eval:
            sk = sketches[r_sk]
            g_minus_r = max(int(sk["n_genes"]) - int(sk["rank"]), 1)

            # 2. BBP-shrunk sketch (CalGEP RefCal-Gate)
            Z_boot = sk["Z_boot"]
            Z_c = Z_boot - (w @ Z_boot)[None, :]
            e_perp_w = float(np.sum(w * sk["cell_perp_boot"]))
            s_sk = _multinomial_null_s1(Z_c, w, n_q, n_eff, e_perp_w, n_draws, np.random.default_rng(seed + 500), g_minus_r=g_minus_r)
            tau_sk_01 = float(np.quantile(s_sk, q99))
            tau_sk_05 = float(np.quantile(s_sk, q95))

            # 3. Raw un-deflated sketch (eta == 1, no BBP shrinkage, legacy quadrature)
            Z_raw = sk["Z_global"]
            Z_raw_c = Z_raw - (w @ Z_raw)[None, :]
            e_perp_raw = float(np.sum(w * sk["cell_perp_sq"]))
            s_raw = _multinomial_null_s1(Z_raw_c, w, n_q, n_eff, e_perp_raw, n_draws, np.random.default_rng(seed + 500), g_minus_r=None)
            tau_raw_01 = float(np.quantile(s_raw, q99))
            tau_raw_05 = float(np.quantile(s_raw, q95))

            aspect = float(n_q) / float(g_minus_r)
            perp_var_frac = (e_perp_w * (1.0 + aspect + float(n_q) / float(n_eff))) / max(tau_sk_01 ** 2, 1e-12)
            rows.append({
                "dataset": ds_name,
                "scenario": sc_name,
                "frac_pos": fp,
                "seed": seed,
                "sketch_rank": r_sk,
                "s1_emp": s1_emp,
                "tau_exact_01": tau_exact_01,
                "tau_sketch_01": tau_sk_01,
                "tau_raw_sketch_01": tau_raw_01,
                "ratio_sketch_over_exact_01": tau_sk_01 / max(tau_exact_01, 1e-12),
                "ratio_raw_over_exact_01": tau_raw_01 / max(tau_exact_01, 1e-12),
                "tau_exact_05": tau_exact_05,
                "tau_sketch_05": tau_sk_05,
                "tau_raw_sketch_05": tau_raw_05,
                "ratio_sketch_over_exact_05": tau_sk_05 / max(tau_exact_05, 1e-12),
                "perp_quadrature_var_frac": perp_var_frac,
                "emp_over_exact_01": s1_emp / max(tau_exact_01, 1e-12),
                "emp_over_sketch_01": s1_emp / max(tau_sk_01, 1e-12),
                "emp_over_raw_sketch_01": s1_emp / max(tau_raw_01, 1e-12),
                "det_exact_01": int(s1_emp > tau_exact_01),
                "det_sketch_01": int(s1_emp > tau_sk_01),
                "det_raw_sketch_01": int(s1_emp > tau_raw_01),
            })
    return rows


def _matching_leakage_worker(seed: int) -> list[dict]:
    """Stress-test whether matching on leaked C_r^(0) absorbs true perturbations as overlap rho rises (fixed composition)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
    ctrl_i = np.where(obs["condition"].astype(str).values == "control")[0]
    rng = np.random.default_rng(3500 + seed)
    perm = rng.permutation(ctrl_i)
    ref_i, q_i = perm[:3000], perm[3000:4200]
    gm = ref_gene_mask(X_all[ref_i], min_frac=0.01)
    X_ref = slice_genes(X_all[ref_i], gm, to_dense_f64=True)
    X_base = slice_genes(X_all[q_i], gm, to_dense_f64=True)
    C_ref, H_ref, _ = build_reference_atlas(X_ref, k_ref=10, seed=seed)
    sk_match = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, enable_usage_matching=True, seed=seed)
    sk_unif = build_reference_sketch(X_ref, H_ref, C_ref=C_ref, enable_usage_matching=False, seed=seed)

    G_r = H_ref @ H_ref.T
    G_r_inv = np.linalg.inv(G_r)
    k_star = int(np.argmax(C_ref.mean(axis=0)))
    h_star = H_ref[k_star] / max(float(np.linalg.norm(H_ref[k_star])), 1e-12)
    gene_load = np.linalg.norm(H_ref, axis=0)
    orth_genes = np.argsort(gene_load)[:120]
    v_perp = np.zeros(H_ref.shape[1], dtype=np.float64)
    v_perp[orth_genes] = rng.uniform(0.5, 1.5, size=len(orth_genes))
    v_perp /= float(np.linalg.norm(v_perp))
    c0_sub = float(np.dot(v_perp, h_star))

    rows: list[dict] = []
    n_q = X_base.shape[0]
    for amp in (2.5, 4.0):
        for rho_target in (0.0, 0.3, 0.5, 0.7, 0.9):
            if rho_target <= c0_sub + 1e-6:
                h_n = v_perp.copy()
            else:
                a = -c0_sub + rho_target * np.sqrt(max(1.0 - c0_sub * c0_sub, 1e-12)) / np.sqrt(max(1.0 - rho_target * rho_target, 1e-12))
                h_n = v_perp + a * h_star
                h_n /= float(np.linalg.norm(h_n))
            rho_actual = float(np.linalg.norm((G_r_inv @ (H_ref @ h_n)) @ H_ref))
            Xq = X_base.copy()
            # Perturb 50% of cells at fixed exact cell composition (zero composition shift)
            n_pos = n_q // 2
            Xq[:n_pos] = np.maximum(Xq[:n_pos] + amp * h_n[None, :], 0.0)

            res_u = fit_calgep(Xq, H_ref, ref_sketch=sk_unif, alpha=0.01, n_draws=200, seed=seed)
            res_m = fit_calgep(Xq, H_ref, ref_sketch=sk_match, alpha=0.01, n_draws=200, seed=seed)
            C0 = fit_nnls_batch(Xq, H_ref)
            w_m = _compute_usage_match_weights(C0, sk_match["match_features"], append_l1=True)
            n_eff = int(np.floor(1.0 / max(float(np.sum(w_m * w_m)), 1e-12)))
            rows.append({
                "seed": seed,
                "amplitude": amp,
                "rho_target": rho_target,
                "rho_actual": rho_actual,
                "s1_unif": float(res_u["singular_values"][0]),
                "tau_unif": float(res_u["null_threshold"]),
                "s1_over_tau_unif": float(res_u["singular_values"][0] / max(res_u["null_threshold"], 1e-12)),
                "det_unif": int(res_u["k_new"] > 0),
                "s1_match": float(res_m["singular_values"][0]),
                "tau_match": float(res_m["null_threshold"]),
                "s1_over_tau_match": float(res_m["singular_values"][0] / max(res_m["null_threshold"], 1e-12)),
                "det_match": int(res_m["k_new"] > 0),
                "tau_ratio_match_over_unif": float(res_m["null_threshold"] / max(res_u["null_threshold"], 1e-12)),
                "s1_ratio_match_over_unif": float(res_m["singular_values"][0] / max(res_u["singular_values"][0], 1e-12)),
                "n_eff_frac": float(n_eff / X_ref.shape[0]),
            })
    return rows


def run_matching_leakage_stress_suite(out_dir: Path) -> None:
    """Measure how C_r^(0) coordinate leakage affects usage-matching weights, threshold tau, and detection power."""
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 3)) as pool:
        for res_r in pool.map(_matching_leakage_worker, (0, 1, 2)):
            rows.extend(res_r)
    pd.DataFrame(rows).to_csv(res_path("matching_leakage_stress.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[match_stress] Saved {len(rows)} rows to matching_leakage_stress.csv in {time.perf_counter() - t0:.1f}s", flush=True)


def run_fpr_alpha_and_sketch_audit_suite(out_dir: Path) -> None:
    """Run strictly non-overlapping cell-disjoint nulls (200 internal + 200 external Zheng-68k), same-R_ref audit & C_r^(0) match stress."""
    t0 = time.perf_counter()
    # Strictly non-overlapping blocks per split: Kang 20x4=80, Baron 20x4=80, Papalexi 20x2=40, Zheng-68k 10x20=200 (400 total)
    split_specs: list[tuple[str, int, int]] = [
        ("Kang_PBMC", 20, 4),
        ("Baron_Pancreas", 20, 4),
        ("Papalexi_ECCITE", 20, 2),
    ]
    if (DATA_RAW_DIR / "zheng_68k_pbmc.h5ad").exists():
        split_specs.append(("Zheng_68k_PBMC", 10, 20))
    jobs = [(ds, sid, n_blk) for ds, n_sp, n_blk in split_specs for sid in range(n_sp)]
    n_workers = max(1, min(10, os.cpu_count() or 4))
    tot_expected = sum(n_sp * n_blk for _, n_sp, n_blk in split_specs)
    print(f"[fpr_curve] Running {tot_expected} strictly non-overlapping cell-disjoint nulls across {n_workers} CPU workers...", flush=True)
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res_rows in pool.map(_fpr_split_worker, jobs):
            all_rows.extend(res_rows)
    df_fpr = pd.DataFrame(all_rows)
    df_fpr.to_csv(res_path("calibration_fpr_alpha_curve.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[fpr_curve] Saved {len(df_fpr)} nulls in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    gap_jobs = [(ds, sd) for ds in ("Kang_PBMC", "Baron_Pancreas") for sd in (0, 1, 2)]
    gap_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(6, n_workers)) as pool:
        for r_g in pool.map(_fullgene_gap_worker, gap_jobs):
            gap_rows.extend(r_g)
    df_gap = pd.DataFrame(gap_rows)
    df_gap.to_csv(res_path("sketch_vs_fullgene_audit.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[sketch_gap] Saved {len(df_gap)} exact-vs-sketch rows in {time.perf_counter() - t1:.1f}s", flush=True)

    run_matching_leakage_stress_suite(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="CalGEP null calibration, Donor-Block LODO, rank confusion & sensitivity.")
    parser.add_argument("--suite", choices=["all", "rmt", "cov", "lodo", "multiprog", "alpha_sketch", "diag", "fpr_curve", "match_stress"], default="all")
    parser.add_argument("--skip-missing-optional", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "rmt"):
        run_rmt_null_suite(args.out_dir)
    if args.suite in ("all", "cov"):
        run_covariate_suite(args.out_dir)
    if args.suite in ("all", "lodo"):
        run_lodo_suite(args.out_dir)
    if args.suite in ("all", "multiprog"):
        run_multiprog_suite(args.out_dir)
    if args.suite in ("all", "alpha_sketch"):
        run_alpha_sketch_kref_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional)
    if args.suite in ("all", "diag"):
        run_calibration_diagnostics_suite(args.out_dir)
    if args.suite in ("all", "fpr_curve"):
        run_fpr_alpha_and_sketch_audit_suite(args.out_dir)
    if args.suite == "match_stress":
        run_matching_leakage_stress_suite(args.out_dir)


if __name__ == "__main__":
    main()
