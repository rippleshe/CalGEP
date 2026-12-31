"""Benchmark module: 5 failure-targeted mechanism ablations and BBP prevalence phase transitions."""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, compute_novelty_score, fit_calgep, fit_nnls_batch, spectral_novelty_gate
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    res_path,
    build_reference_atlas,
    corr_abs,
    corr_signed,
    eval_ct_transfer,
    global_prauc_against_heldout_ctrl,
    load_h5ad_filtered,
    load_kang_with_donors,
    ref_gene_mask,
    run_calgep_ablation_variant,
    slice_genes,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _five_ablation_seed_worker(seed: int) -> list[dict]:
    """Run all 7 ablation variants for a single seed in an isolated CPU worker."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_log, _, obs = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
    cond = (obs["condition"].astype(str).values == "stimulated").astype(int)
    ct = obs["cell_type"].astype(str).values
    donors = obs["donor"].astype(str).values
    ctrl_idx, stim_idx = np.where(cond == 0)[0], np.where(cond == 1)[0]
    de_global_full = np.asarray(X_log[stim_idx].mean(axis=0) - X_log[ctrl_idx].mean(axis=0)).ravel()

    variants = [
        "CalGEP_Full",
        "Abl1_QueryMeanCenter",
        "Abl2_UniformRefCal",
        "Abl3_CellLevelNoDonorBlock",
        "Abl4_TwoStepNoJointHALS",
        "Abl5_UnregularizedHALS",
        "Abl6_MU_Legacy",
    ]

    rng = np.random.default_rng(100 + seed)
    donors_c = donors[ctrl_idx]
    uniq_d = sorted(np.unique(donors_c), key=lambda d: -int(np.sum(donors_c == d)))
    held_d = uniq_d[seed % len(uniq_d)]

    # Full 7-donor reference without unshuffled sequential truncation (eliminates donor-dropping slice artifact)
    ref_lodo = ctrl_idx[donors_c != held_d]
    d_ref_lodo = donors[ref_lodo]
    g_lodo = ref_gene_mask(X_log[ref_lodo], min_frac=0.01)
    X_ref_lodo = slice_genes(X_log[ref_lodo], g_lodo, to_dense_f64=True)
    C_lodo, H_lodo, _ = build_reference_atlas(X_ref_lodo, k_ref=10, seed=seed)
    sk_lodo = build_reference_sketch(X_ref_lodo, H_lodo, C_ref=C_lodo, ref_donors=d_ref_lodo, seed=seed)
    sk_lodo_unif = build_reference_sketch(X_ref_lodo, H_lodo, C_ref=C_lodo, ref_donors=d_ref_lodo, enable_usage_matching=False, seed=seed)
    sk_lodo_cell = build_reference_sketch(X_ref_lodo, H_lodo, C_ref=C_lodo, ref_donors=None, seed=seed)

    Xq_lodo_null = slice_genes(X_log[ctrl_idx[donors_c == held_d]], g_lodo, to_dense_f64=True)

    perm = rng.permutation(ctrl_idx)
    tpl_c, ref_idx, held_c = perm[:400], perm[400:3400], perm[3400:]
    tpl_s = rng.permutation(stim_idx)[:400]
    g_full = ref_gene_mask(X_log[ref_idx], min_frac=0.01)
    de_global = de_global_full[g_full]
    X_ref_full = slice_genes(X_log[ref_idx], g_full, to_dense_f64=True)
    delta_spike = np.asarray(
        slice_genes(X_log[tpl_s], g_full).mean(axis=0) - slice_genes(X_log[tpl_c], g_full).mean(axis=0),
        dtype=np.float64,
    ).ravel()

    C_ref, H_ref, _ = build_reference_atlas(X_ref_full, k_ref=10, seed=seed)
    sk_full = build_reference_sketch(X_ref_full, H_ref, C_ref=C_ref, ref_donors=donors[ref_idx], seed=seed)
    sk_full_unif = build_reference_sketch(X_ref_full, H_ref, C_ref=C_ref, ref_donors=donors[ref_idx], enable_usage_matching=False, seed=seed)
    sk_full_cell = build_reference_sketch(X_ref_full, H_ref, C_ref=C_ref, ref_donors=None, seed=seed)
    C_held = fit_nnls_batch(slice_genes(X_log[held_c[:800]], g_full, to_dense_f64=True), H_ref)
    ct_held = ct[held_c[:800]]

    held_eval = held_c[800:]
    lymph_pool = held_eval[np.isin(ct[held_eval], ["CD4T", "B", "NK"])]
    Xq_lymph = slice_genes(X_log[rng.choice(lymph_pool, size=min(1200, len(lymph_pool)), replace=False)], g_full, to_dense_f64=True)

    # Cell-level covariate-shift stress null (Mono 75% composition shift without donor blocking) to isolate usage-matching
    mono_pool = held_eval[np.isin(ct[held_eval], ["CD14+Mono", "FCGR3A+Mono"])]
    nonmono_pool = held_eval[~np.isin(ct[held_eval], ["CD14+Mono", "FCGR3A+Mono"])]
    n_m75 = min(900, len(mono_pool))
    q_cov = np.concatenate([
        rng.choice(mono_pool, size=n_m75, replace=False),
        rng.choice(nonmono_pool, size=max(100, n_m75 // 3), replace=False),
    ])
    Xq_cov_null = slice_genes(X_log[q_cov], g_full, to_dense_f64=True)
    sk_cov_matched = build_reference_sketch(X_ref_full, H_ref, C_ref=C_ref, ref_donors=None, enable_usage_matching=True, seed=seed)
    sk_cov_unif = build_reference_sketch(X_ref_full, H_ref, C_ref=C_ref, ref_donors=None, enable_usage_matching=False, seed=seed)

    # Known K_true=1 Pure-100% uniform rank-1 shift to isolate reference-mean vs query-mean centering (Theorem 2A)
    gene_load_f = np.linalg.norm(H_ref, axis=0)
    orth_f = np.argsort(gene_load_f)[:100]
    h_r1 = np.zeros(H_ref.shape[1], dtype=np.float64)
    h_r1[orth_f] = 1.0 / np.sqrt(len(orth_f))
    Xq_pure100_k1 = slice_genes(X_log[rng.choice(held_eval, size=1000, replace=False)], g_full, to_dense_f64=True) + 4.0 * h_r1[None, :]

    q50 = np.concatenate([rng.choice(held_eval, 1000, replace=False), rng.choice(stim_idx, 1000, replace=False)])
    Xq50, y50, ct50 = slice_genes(X_log[q50], g_full, to_dense_f64=True), cond[q50], ct[q50]

    q100 = rng.choice(stim_idx, size=1500, replace=False)
    Xq100 = slice_genes(X_log[q100], g_full, to_dense_f64=True)
    X_ctrl_glob = slice_genes(X_log[held_c[:400]], g_full, to_dense_f64=True)

    X_sp_clean = slice_genes(X_log[rng.choice(held_eval, 1000, replace=False)], g_full, to_dense_f64=True)
    C_sp_true = fit_nnls_batch(X_sp_clean, H_ref)
    act_sp = np.zeros(1000, dtype=bool)
    act_sp[:500] = True
    w_s = rng.uniform(0.7, 1.3, size=500)
    X_sp = X_sp_clean.copy()
    X_sp[act_sp] = np.maximum(X_sp[act_sp] + w_s[:, None] * delta_spike[None, :], 0.0)
    C0_sp = fit_nnls_batch(X_sp, H_ref)
    err_sp_nnls = float(np.mean(np.linalg.norm(C0_sp[act_sp] - C_sp_true[act_sp], axis=1)))

    sk_map_lodo = {
        "CalGEP_Full": sk_lodo,
        "Abl1_QueryMeanCenter": sk_lodo,
        "Abl2_UniformRefCal": sk_lodo_unif,
        "Abl3_CellLevelNoDonorBlock": sk_lodo_cell,
        "Abl4_TwoStepNoJointHALS": sk_lodo,
        "Abl5_UnregularizedHALS": sk_lodo,
        "Abl6_MU_Legacy": sk_lodo,
    }
    sk_map_full = {
        "CalGEP_Full": sk_full,
        "Abl1_QueryMeanCenter": sk_full,
        "Abl2_UniformRefCal": sk_full_unif,
        "Abl3_CellLevelNoDonorBlock": sk_full_cell,
        "Abl4_TwoStepNoJointHALS": sk_full,
        "Abl5_UnregularizedHALS": sk_full,
        "Abl6_MU_Legacy": sk_full,
    }

    rows: list[dict] = []
    for v_name in variants:
        res_lodo = run_calgep_ablation_variant(v_name, Xq_lodo_null, H_lodo, X_ref_lodo, C_lodo, ref_sketch=sk_map_lodo[v_name], ref_donors=d_ref_lodo, seed=seed)
        res_lym = run_calgep_ablation_variant(v_name, Xq_lymph, H_ref, X_ref_full, C_ref, ref_sketch=sk_map_full[v_name], ref_donors=donors[ref_idx], seed=seed)
        sk_cov_use = sk_cov_unif if v_name == "Abl2_UniformRefCal" else sk_cov_matched
        res_cov = run_calgep_ablation_variant(v_name, Xq_cov_null, H_ref, X_ref_full, C_ref, ref_sketch=sk_cov_use, ref_donors=None, seed=seed)
        res_k1 = run_calgep_ablation_variant(v_name, Xq_pure100_k1, H_ref, X_ref_full, C_ref, ref_sketch=sk_cov_use, ref_donors=None, seed=seed)
        res_50 = run_calgep_ablation_variant(v_name, Xq50, H_ref, X_ref_full, C_ref, ref_sketch=sk_map_full[v_name], ref_donors=donors[ref_idx], seed=seed)
        res_100 = run_calgep_ablation_variant(v_name, Xq100, H_ref, X_ref_full, C_ref, ref_sketch=sk_map_full[v_name], ref_donors=donors[ref_idx], seed=seed)
        res_sp = run_calgep_ablation_variant(v_name, X_sp, H_ref, X_ref_full, C_ref, ref_sketch=sk_map_full[v_name], ref_donors=donors[ref_idx], seed=seed)

        k100 = int(res_100["k_new"])
        if k100 > 0:
            g_mode = "seminmf_joint" if np.any(res_100["H_new"] < 0) else "nnls_joint"
            ap100 = global_prauc_against_heldout_ctrl(
                X_ctrl_glob, np.ones(len(Xq100), dtype=int), H_ref, res_100["H_new"], res_100["C_new"], mode=g_mode, mu_ref=res_100["mu_ref"],
            )
        else:
            ap100 = float(len(Xq100) / (len(Xq100) + 400.0))

        k50 = int(res_50["k_new"])
        sc_50 = compute_novelty_score(res_50["C_new"], res_50["H_new"]) if k50 > 0 else np.zeros(len(y50))
        ap50 = float(average_precision_score(y50, sc_50)) if k50 > 0 else 0.5
        r50 = corr_signed(res_50["C_new"].mean(axis=0) @ res_50["H_signed"], de_global) if k50 > 0 else 0.0
        acc_50, f1_50 = eval_ct_transfer(C_held, ct_held, res_50["C_ref"][y50 == 1], ct50[y50 == 1], seed)
        if k50 > 0:
            hn50 = res_50["H_new"]
            hn50_u = hn50 / np.maximum(np.linalg.norm(hn50, axis=1, keepdims=True), 1e-12)
            max_cos_h = float(np.abs(hn50_u @ H_ref.T).max())
        else:
            max_cos_h = 0.0

        err_sp = float(np.mean(np.linalg.norm(res_sp["C_ref"][act_sp] - C_sp_true[act_sp], axis=1)))
        leak_red = 100.0 * (err_sp_nnls - err_sp) / max(err_sp_nnls, 1e-12)

        rows.append({
            "seed": seed,
            "variant": v_name,
            "lodo_null_fp": int(res_lodo["k_new"] > 0),
            "lodo_null_s1_ratio": float(res_lodo["singular_values"][0] / max(res_lodo["null_threshold"], 1e-12)),
            "cov_null_fp": int(res_cov["k_new"] > 0),
            "cov_null_s1_ratio": float(res_cov["singular_values"][0] / max(res_cov["null_threshold"], 1e-12)),
            "lymph_null_fp": int(res_lym["k_new"] > 0),
            "lymph_null_s1_ratio": float(res_lym["singular_values"][0] / max(res_lym["null_threshold"], 1e-12)),
            "pure100_k1_pred": int(res_k1["k_new"]),
            "pure100_k": k100,
            "pure100_global_prauc": ap100,
            "mixed50_k": k50,
            "mixed50_prauc": ap50,
            "mixed50_signed_r": r50,
            "mixed50_macro_f1": f1_50,
            "mixed50_micro_acc": acc_50,
            "mixed50_max_cos_h_ref": max_cos_h,
            "spikein_l2_err": err_sp,
            "spikein_err_reduction_pct": leak_red,
            "mixed50_runtime_sec": float(res_50["runtime"]),
            "mixed50_iters": int(res_50["n_iter_used"]),
        })
    print(f"  [ablation] seed={seed} complete", flush=True)
    return rows


def run_five_ablations_suite(out_dir: Path) -> None:
    """Test all 6 targeted design components on failure regimes + ground-truth Spike-In recovery (10 seeds in parallel)."""
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as pool:
        for res_rows in pool.map(_five_ablation_seed_worker, tuple(range(10))):
            rows.extend(res_rows)
    df = pd.DataFrame(rows)
    df.to_csv(res_path("ablations_five_mechanisms.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[five_ablations] Saved {len(rows)} rows to {out_dir / 'ablations_five_mechanisms.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)
    compute_paired_hals_ablation_stats(out_dir)


def compute_paired_hals_ablation_stats(out_dir: Path) -> None:
    """Compute exact paired differences (mean +/- SE, 95% t-CI, two-sided Wilcoxon P) under identical HALS/rank/budget."""
    from scipy.stats import t as student_t, wilcoxon

    rows_p: list[dict] = []

    def _add_pair(scope: str, metric: str, comp: str, vals_a: np.ndarray, vals_b: np.ndarray) -> None:
        diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
        n = int(len(diff))
        mean_d = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        se_d = sd_d / np.sqrt(max(n, 1))
        t_crit = float(student_t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 0.0
        try:
            _, p_w = wilcoxon(diff, alternative="two-sided") if np.any(np.abs(diff) > 1e-12) else (0.0, 1.0)
        except Exception:
            p_w = float("nan")
        rows_p.append({
            "scope": scope,
            "metric": metric,
            "comparison": comp,
            "n_pairs": n,
            "mean_calgep": float(np.mean(vals_a)),
            "mean_comparator": float(np.mean(vals_b)),
            "delta_mean": mean_d,
            "delta_se": se_d,
            "ci95_low": mean_d - t_crit * se_d,
            "ci95_high": mean_d + t_crit * se_d,
            "wilcoxon_two_sided_p": float(p_w),
        })

    p_abl = res_path("ablations_five_mechanisms.csv", base_dir=out_dir)
    if p_abl.exists():
        df_a = pd.read_csv(p_abl)
        base = df_a[df_a["variant"] == "CalGEP_Full"].sort_values("seed")
        scope_lbl = f"Kang_{len(base)}Seed_SameHALS"
        for comp_var, comp_lbl in [
            ("Abl4_TwoStepNoJointHALS", "CalGEP_Full_vs_TwoStepFrozen"),
            ("Abl5_UnregularizedHALS", "CalGEP_Full_vs_UnregBeta0"),
            ("Abl6_MU_Legacy", "CalGEP_Full_vs_LegacyMU"),
        ]:
            sub = df_a[df_a["variant"] == comp_var].sort_values("seed")
            for mcol in ("mixed50_macro_f1", "mixed50_micro_acc", "mixed50_max_cos_h_ref", "spikein_err_reduction_pct"):
                _add_pair(scope_lbl, mcol, comp_lbl, base[mcol].values, sub[mcol].values)

    p_sp = res_path("spikein_ground_truth_recovery.csv", base_dir=out_dir)
    if p_sp.exists():
        df_s = pd.read_csv(p_sp)
        keys = ["seed", "frac", "strength"]
        base_s = df_s[df_s["method"] == "CalGEP_Ortho_HALS"].sort_values(keys)
        for comp_m, comp_lbl in [
            ("2Step-ResNMF", "OrthoHALS_vs_2StepResNMF"),
            ("CalGEP_Unreg_HALS", "OrthoHALS_vs_UnregHALS_Beta0"),
            ("Joint-MU-NMF", "OrthoHALS_vs_JointMUNMF"),
            ("CalGEP_Legacy_MU", "OrthoHALS_vs_LegacyMU"),
        ]:
            sub_s = df_s[df_s["method"] == comp_m].sort_values(keys)
            if len(sub_s) == len(base_s):
                for mcol in ("l2_reduction_vs_nnls_pct", "truth_l2_err", "net_bias"):
                    _add_pair("SpikeIn_27Cond_Paired", mcol, comp_lbl, base_s[mcol].values, sub_s[mcol].values)

    df_out = pd.DataFrame(rows_p)
    df_out.to_csv(res_path("paired_hals_ablation_stats.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[paired_hals] Saved {len(df_out)} paired ablation rows to paired_hals_ablation_stats.csv", flush=True)


def _dict_robust_worker(args: tuple[str, int]) -> list[dict]:
    """Evaluate CalGEP across 3 distinct frozen reference dictionary construction methods (Standard NMF, Consensus NMF, Cell-Type Centroids)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.decomposition import NMF

    ds_name, seed = args
    os.environ["OMP_NUM_THREADS"] = "2"
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    if ds_name == "Kang_PBMC":
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        cond = obs["condition"].astype(str).values
        ct_all = obs["cell_type"].astype(str).values
        ctrl_i, pos_i = np.where(cond == "control")[0], np.where(cond == "stimulated")[0]
        rng = np.random.default_rng(1400 + seed)
        perm = rng.permutation(ctrl_i)
        ref_i, clf_i, held_i = perm[:3000], perm[3000:3800], perm[3800:]
        gm = ref_gene_mask(X_all[ref_i], min_frac=0.01)
        X_ref = slice_genes(X_all[ref_i], gm, to_dense_f64=True)
        X_clf = slice_genes(X_all[clf_i], gm, to_dense_f64=True)
        q_null = rng.choice(held_i, 1500, replace=False)
        q_pert = np.concatenate([rng.choice(held_i, 750, replace=False), rng.choice(pos_i, 750, replace=False)])
        Xq_null = slice_genes(X_all[q_null], gm, to_dense_f64=True)
        Xq_pert = slice_genes(X_all[q_pert], gm, to_dense_f64=True)
        y_pert = np.concatenate([np.zeros(750, int), np.ones(750, int)])
        ct_ref, ct_clf, ct_pert = ct_all[ref_i], ct_all[clf_i], ct_all[q_pert]
        gt_de = np.asarray(slice_genes(X_all[pos_i], gm).mean(axis=0) - slice_genes(X_all[ctrl_i], gm).mean(axis=0)).ravel()
        k_nmf = 10
        eval_mask_ct = y_pert == 1
    else:
        X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, sparse_csr=True, return_linear=False)
        mb = (obs["sample"].astype(str).values == "Baron") & np.isin(obs["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
        Xb, ctb = X_all[mb], obs["celltype"].astype(str).values[mb]
        seen_i, uns_i = np.where(ctb != "acinar")[0], np.where(ctb == "acinar")[0]
        rng = np.random.default_rng(1500 + seed)
        perm = rng.permutation(seen_i)
        ref_i, clf_i, held_i = perm[:3000], perm[3000:3800], perm[3800:]
        X_ref = Xb[ref_i].toarray().astype(np.float64)
        X_clf = Xb[clf_i].toarray().astype(np.float64)
        q_null = rng.choice(held_i, 1200, replace=False)
        q_pert = np.concatenate([rng.choice(held_i, 1020, replace=False), rng.choice(uns_i, 180, replace=False)])
        Xq_null = Xb[q_null].toarray().astype(np.float64)
        Xq_pert = Xb[q_pert].toarray().astype(np.float64)
        y_pert = (ctb[q_pert] == "acinar").astype(int)
        ct_ref, ct_clf, ct_pert = ctb[ref_i], ctb[clf_i], ctb[q_pert]
        gt_de = np.asarray(Xb[uns_i].mean(axis=0) - Xb[seen_i].mean(axis=0)).ravel()
        k_nmf = 10
        eval_mask_ct = y_pert == 0

    # 1. Standard NMF dictionary
    C_std, H_std, _ = build_reference_atlas(X_ref, k_ref=k_nmf, seed=seed)

    # 2. Multi-restart Consensus NMF (median aligned across 8 independent random NMF restarts)
    H_runs = []
    for r_idx in range(8):
        nmf_r = NMF(n_components=k_nmf, init="random", max_iter=150, random_state=seed * 50 + r_idx)
        nmf_r.fit(X_ref)
        hr = nmf_r.components_.astype(np.float64)
        hr /= np.maximum(np.linalg.norm(hr, axis=1, keepdims=True), 1e-12)
        H_runs.append(hr)
    H_anchor = H_runs[0]
    aligned = [H_anchor]
    for hr in H_runs[1:]:
        sim = H_anchor @ hr.T
        _, col_ind = linear_sum_assignment(-sim)
        aligned.append(hr[col_ind])
    H_cons = np.median(np.stack(aligned, axis=0), axis=0)
    H_cons /= np.maximum(np.linalg.norm(H_cons, axis=1, keepdims=True), 1e-12)
    C_cons = fit_nnls_batch(X_ref, H_cons)

    # 3. Supervised Cell-Type Pseudobulk Centroid Dictionary
    uniq_cts = sorted(np.unique(ct_ref))
    H_ct = np.vstack([X_ref[ct_ref == c].mean(axis=0) for c in uniq_cts]).astype(np.float64)
    H_ct /= np.maximum(np.linalg.norm(H_ct, axis=1, keepdims=True), 1e-12)
    C_ct = fit_nnls_batch(X_ref, H_ct)

    rows: list[dict] = []
    for d_lbl, C_r, H_r in [
        ("Standard_NMF", C_std, H_std),
        ("Consensus_NMF", C_cons, H_cons),
        ("CellType_Centroids", C_ct, H_ct),
    ]:
        sk = build_reference_sketch(X_ref, H_r, C_ref=C_r, seed=seed)
        res_null = fit_calgep(Xq_null, H_r, ref_sketch=sk, seed=seed)
        res_pert = fit_calgep(Xq_pert, H_r, ref_sketch=sk, seed=seed)
        C_clf_r = fit_nnls_batch(X_clf, H_r)
        C_nnls_p = fit_nnls_batch(Xq_pert, H_r)
        _, f1_nnls = eval_ct_transfer(C_clf_r, ct_clf, C_nnls_p[eval_mask_ct], ct_pert[eval_mask_ct], seed)
        _, f1_cg = eval_ct_transfer(C_clf_r, ct_clf, res_pert["C_ref"][eval_mask_ct], ct_pert[eval_mask_ct], seed)
        kn = int(res_pert["k_new"])
        ap = float(average_precision_score(y_pert, res_pert["novelty_score"])) if kn > 0 else float(y_pert.mean())
        sr = corr_signed(res_pert["C_new"].mean(axis=0) @ res_pert["H_signed"], gt_de) if kn > 0 else 0.0
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "dictionary_type": d_lbl,
            "k_ref": int(H_r.shape[0]),
            "null_fp": int(res_null["k_new"] > 0),
            "null_s1_over_tau": float(res_null["singular_values"][0] / max(res_null["null_threshold"], 1e-12)),
            "pert_k_new": kn,
            "pert_prauc": ap,
            "signed_r": sr,
            "nnls_ct_f1": f1_nnls,
            "calgep_ct_f1": f1_cg,
            "delta_ct_f1": f1_cg - f1_nnls,
            "ref_cos": 1.0,
        })
    return rows


def run_dictionary_robustness_suite(out_dir: Path) -> None:
    """Validate CalGEP across Standard NMF, Consensus NMF, and Cell-Type Centroid dictionaries (3 seeds x 2 tissues)."""
    t0 = time.perf_counter()
    jobs = [(ds, sd) for ds in ("Kang_PBMC", "Baron_Pancreas") for sd in (0, 1, 2)]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as pool:
        for res_rows in pool.map(_dict_robust_worker, jobs):
            rows.extend(res_rows)
    df = pd.DataFrame(rows)
    df.to_csv(res_path("dictionary_robustness.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[dict_robust] Saved {len(df)} rows to {out_dir / 'dictionary_robustness.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


def _bbp_worker(args: tuple[str, int]) -> list[dict]:
    """Run BBP prevalence sweep for one (dataset, seed) in an isolated CPU worker."""
    ds_name, seed = args
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    os.environ["OMP_NUM_THREADS"] = "2"  # 6 processes x 2 threads = 12 threads cleanly saturating 10C/16T
    rows: list[dict] = []

    if ds_name == "Kang_PBMC":
        X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        cond_k = obs_k["condition"].astype(str).values
        ctrl_k, stim_k = np.where(cond_k == "control")[0], np.where(cond_k == "stimulated")[0]
        gt_de_k_full = np.asarray(X_k[stim_k].mean(axis=0) - X_k[ctrl_k].mean(axis=0)).ravel()
        rng = np.random.default_rng(100 + seed)
        perm = rng.permutation(ctrl_k)
        g_mask = ref_gene_mask(X_k[perm[:3500]], min_frac=0.01)
        gt_de_k = gt_de_k_full[g_mask]
        X_ref_k = slice_genes(X_k[perm[:3500]], g_mask)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_k, k_ref=12, seed=seed)
        sk = build_reference_sketch(X_ref_k, H_ref, C_ref=C_ref, seed=seed)
        held = perm[3500:]
        for pct in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 80.0, 100.0):
            n_q = 2000
            n_pos = int(round(n_q * pct / 100.0))
            n_c = n_q - n_pos
            q_idx = np.concatenate([
                rng.choice(held, n_c, replace=False) if n_c > 0 else np.array([], int),
                rng.choice(stim_k, n_pos, replace=False) if n_pos > 0 else np.array([], int),
            ])
            y_q = np.concatenate([np.zeros(n_c, int), np.ones(n_pos, int)])
            Xq_sub = slice_genes(X_k[q_idx], g_mask)
            res = fit_calgep(Xq_sub, H_ref, ref_sketch=sk, seed=seed)
            kp = int(res["k_new"])
            s1_r = float(res["singular_values"][0] / max(res["null_threshold"], 1e-12))
            pr = float(average_precision_score(y_q, res["novelty_score"])) if (0 < n_pos < n_q and kp > 0) else (float(y_q.mean()) if (0 < n_pos < n_q) else float("nan"))
            sr = corr_signed(res["C_new"].mean(0) @ res["H_signed"], gt_de_k) if (n_pos > 0 and kp > 0) else (0.0 if n_pos > 0 else float("nan"))

            Xq_dense = Xq_sub.toarray().astype(np.float64)
            C0_q = fit_nnls_batch(Xq_dense, H_ref)
            mu_q = Xq_dense.mean(axis=0) - C0_q.mean(axis=0) @ H_ref
            res_qm = fit_calgep(Xq_dense, H_ref, ref_sketch=sk, ref_mean=mu_q, seed=seed)
            kp_qm = int(res_qm["k_new"])
            s1_r_qm = float(res_qm["singular_values"][0] / max(res_qm["null_threshold"], 1e-12))

            if pct <= 5.0:
                R_c_q = (Xq_dense - C0_q @ H_ref) - res["mu_ref"][None, :]
                kp_pg, _, _, (U_pg, S_pg, _) = spectral_novelty_gate(
                    R_c_q, ref_sketch=None, allow_perm_fallback=True, k_max=10, n_draws=100, alpha=0.01, seed=seed
                )
                if 0 < n_pos < n_q and kp_pg > 0:
                    C_pg = np.abs(U_pg[:, :kp_pg] * S_pg[:kp_pg][None, :])
                    pr_pg = float(average_precision_score(y_q, C_pg.sum(axis=1)))
                else:
                    pr_pg = float("nan")
            else:
                kp_pg, pr_pg = np.nan, float("nan")

            rows.append({
                "dataset": "Kang_PBMC", "pct": pct, "n_pos": n_pos, "seed": seed,
                "k_pred": kp, "s1_over_tau": s1_r, "prauc": pr, "signed_r": sr,
                "k_pred_querycenter": kp_qm, "s1_over_tau_querycenter": s1_r_qm,
                "k_pred_permgate": kp_pg, "prauc_permgate": pr_pg,
            })

    elif ds_name == "Kang_UnseenB":
        X_k, _, obs_k = load_h5ad_filtered(DATA_RAW_DIR / "kang_pbmc.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        cond_k, ct_k = obs_k["condition"].astype(str).values, obs_k["cell_type"].astype(str).values
        ctrl_k = np.where(cond_k == "control")[0]
        X_ctrl_only = X_k[ctrl_k]
        ct_c = ct_k[ctrl_k]
        seen_i, unseen_i = np.where(ct_c != "B")[0], np.where(ct_c == "B")[0]
        gt_b_full = np.asarray(X_ctrl_only[unseen_i].mean(axis=0) - X_ctrl_only[seen_i].mean(axis=0)).ravel()
        rng = np.random.default_rng(200 + seed)
        ps = rng.permutation(seen_i)
        g_mask_b = ref_gene_mask(X_ctrl_only[ps[:3000]], min_frac=0.01)
        gt_b = gt_b_full[g_mask_b]
        X_ref_b = slice_genes(X_ctrl_only[ps[:3000]], g_mask_b)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_b, k_ref=10, seed=seed)
        sk = build_reference_sketch(X_ref_b, H_ref, C_ref=C_ref, seed=seed)
        hs = ps[3000:]
        for pct in (0.0, 2.0, 5.0, 10.0, 15.0, 25.0):
            n_q = 1500
            n_pos = int(round(n_q * pct / 100.0))
            n_c = n_q - n_pos
            q_idx = np.concatenate([
                rng.choice(hs, n_c, replace=False) if n_c > 0 else np.array([], int),
                rng.choice(unseen_i, n_pos, replace=False) if n_pos > 0 else np.array([], int),
            ])
            y_q = np.concatenate([np.zeros(n_c, int), np.ones(n_pos, int)])
            res = fit_calgep(slice_genes(X_ctrl_only[q_idx], g_mask_b), H_ref, ref_sketch=sk, seed=seed)
            kp = int(res["k_new"])
            s1_r = float(res["singular_values"][0] / max(res["null_threshold"], 1e-12))
            pr = float(average_precision_score(y_q, res["novelty_score"])) if (0 < n_pos < n_q and kp > 0) else (float(y_q.mean()) if (0 < n_pos < n_q) else float("nan"))
            sr = corr_signed(res["C_new"].mean(0) @ res["H_signed"], gt_b) if (n_pos > 0 and kp > 0) else (0.0 if n_pos > 0 else float("nan"))
            rows.append({"dataset": "Kang_UnseenB", "pct": pct, "n_pos": n_pos, "seed": seed, "k_pred": kp, "s1_over_tau": s1_r, "prauc": pr, "signed_r": sr})

    elif ds_name == "Papalexi_ECCITE":
        Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        tgt = obsp["gene_target"].astype(str).values
        nt_i = np.where(tgt == "NT")[0]
        ko_i = np.where(np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]))[0]
        gt_p_full = np.asarray(Xp[ko_i].mean(axis=0) - Xp[nt_i].mean(axis=0)).ravel()
        rng = np.random.default_rng(900 + seed)
        pn = rng.permutation(nt_i)
        g_mask_p = ref_gene_mask(Xp[pn[:1000]], min_frac=0.01)
        gt_p = gt_p_full[g_mask_p]
        X_ref_p = slice_genes(Xp[pn[:1000]], g_mask_p)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_p, k_ref=6, seed=seed)
        sk = build_reference_sketch(X_ref_p, H_ref, C_ref=C_ref, seed=seed)
        hn = pn[1000:]
        for pct in (0.0, 5.0, 10.0, 15.0, 20.0, 50.0, 100.0):
            n_q = 1200
            n_pos = int(round(n_q * pct / 100.0))
            n_c = n_q - n_pos
            q_idx = np.concatenate([
                rng.choice(hn, n_c, replace=(n_c > len(hn))) if n_c > 0 else np.array([], int),
                rng.choice(ko_i, n_pos, replace=(n_pos > len(ko_i))) if n_pos > 0 else np.array([], int),
            ])
            y_q = np.concatenate([np.zeros(n_c, int), np.ones(n_pos, int)])
            res = fit_calgep(slice_genes(Xp[q_idx], g_mask_p), H_ref, ref_sketch=sk, seed=seed)
            kp = int(res["k_new"])
            s1_r = float(res["singular_values"][0] / max(res["null_threshold"], 1e-12))
            pr = float(average_precision_score(y_q, res["novelty_score"])) if (0 < n_pos < n_q and kp > 0) else (float(y_q.mean()) if (0 < n_pos < n_q) else float("nan"))
            sr = corr_signed(res["C_new"].mean(0) @ res["H_signed"], gt_p) if (n_pos > 0 and kp > 0) else (0.0 if n_pos > 0 else float("nan"))
            rows.append({"dataset": "Papalexi_ECCITE", "pct": pct, "n_pos": n_pos, "seed": seed, "k_pred": kp, "s1_over_tau": s1_r, "prauc": pr, "signed_r": sr})

    elif ds_name == "Haber_Hpoly_Supp":
        Xh, _, obsh = load_h5ad_filtered(DATA_RAW_DIR / "haber_hpoly.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        cond_h = obsh["condition"].astype(str).values
        ctrl_h, hp_i = np.where(cond_h == "Control")[0], np.where(cond_h == "Hpoly.Day10")[0]
        gt_h_full = np.asarray(Xh[hp_i].mean(axis=0) - Xh[ctrl_h].mean(axis=0)).ravel()
        rng = np.random.default_rng(600 + seed)
        ph = rng.permutation(ctrl_h)
        g_mask_h = ref_gene_mask(Xh[ph[:1400]], min_frac=0.01)
        gt_h = gt_h_full[g_mask_h]
        X_ref_h = slice_genes(Xh[ph[:1400]], g_mask_h)
        C_ref, H_ref, _ = build_reference_atlas(X_ref_h, k_ref=10, seed=seed)
        sk = build_reference_sketch(X_ref_h, H_ref, C_ref=C_ref, seed=seed)
        hh = ph[1400:]
        for pct in (0.0, 2.0, 5.0, 10.0, 20.0, 50.0):
            n_q = 1000
            n_pos = int(round(n_q * pct / 100.0))
            n_c = n_q - n_pos
            q_idx = np.concatenate([
                rng.choice(hh, n_c, replace=False) if n_c > 0 else np.array([], int),
                rng.choice(hp_i, n_pos, replace=False) if n_pos > 0 else np.array([], int),
            ])
            y_q = np.concatenate([np.zeros(n_c, int), np.ones(n_pos, int)])
            res = fit_calgep(slice_genes(Xh[q_idx], g_mask_h), H_ref, ref_sketch=sk, seed=seed)
            kp = int(res["k_new"])
            s1_r = float(res["singular_values"][0] / max(res["null_threshold"], 1e-12))
            pr = float(average_precision_score(y_q, res["novelty_score"])) if (0 < n_pos < n_q and kp > 0) else (float(y_q.mean()) if (0 < n_pos < n_q) else float("nan"))
            sr = corr_signed(res["C_new"].mean(0) @ res["H_signed"], gt_h) if (n_pos > 0 and kp > 0) else (0.0 if n_pos > 0 else float("nan"))
            rows.append({"dataset": "Haber_Hpoly_Supp", "pct": pct, "n_pos": n_pos, "seed": seed, "k_pred": kp, "s1_over_tau": s1_r, "prauc": pr, "signed_r": sr})

    print(f"  [bbp] done {ds_name} seed={seed}", flush=True)
    return rows


def run_prevalence_bbp_frontier(out_dir: Path) -> None:
    """Measure the spectral BBP phase transition across 4 cohorts in parallel across CPU workers."""
    t0 = time.perf_counter()
    jobs = [
        (ds, sd)
        for ds in ("Kang_PBMC", "Kang_UnseenB", "Papalexi_ECCITE", "Haber_Hpoly_Supp")
        for sd in (0, 1, 2)
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as pool:
        for res_rows in pool.map(_bbp_worker, jobs):
            rows.extend(res_rows)
    pd.DataFrame(rows).to_csv(res_path("prevalence_bbp_frontier.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[bbp_frontier] Saved {len(rows)} rows to {out_dir / 'prevalence_bbp_frontier.csv'} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-mechanism ablations, dictionary robustness & prevalence boundary.")
    parser.add_argument("--suite", choices=["all", "five_ablations", "paired_hals", "prevalence", "dict_robust"], default="all")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("all", "five_ablations"):
        run_five_ablations_suite(args.out_dir)
    if args.suite == "paired_hals":
        compute_paired_hals_ablation_stats(args.out_dir)
    if args.suite in ("all", "prevalence"):
        run_prevalence_bbp_frontier(args.out_dir)
    if args.suite in ("all", "dict_robust"):
        run_dictionary_robustness_suite(args.out_dir)


if __name__ == "__main__":
    main()
