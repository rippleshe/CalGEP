"""Benchmark module: Three-track fair comparison (GEP, Plug-in RefCal-Gate, Neural/PCA), Official Packages & Supp Haber."""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calgep import build_reference_sketch, compute_novelty_score, fit_calgep, fit_nnls_batch
from benchmarks.lib import (
    DATA_RAW_DIR,
    RESULTS_DIR,
    res_path,
    build_reference_atlas,
    corr_signed,
    eval_ct_macro_f1,
    eval_knn_anomaly_scores,
    eval_positive_gene_metrics,
    eval_prauc,
    eval_signed_r,
    eval_unsupervised_anomaly_prauc,
    eval_weighted_abs_r,
    eval_weighted_signed_r,
    fit_2step_resnmf,
    fit_calgep_fixed_k,
    fit_inmf_liger,
    fit_joint_mu_nmf,
    fit_ldvae_scvi,
    fit_residual_svd,
    fit_residual_svd_gated,
    fit_scarches_scvi,
    fit_scpnmf,
    fit_scpnmf_basis,
    fit_symphony_gated,
    fit_symphony_ref,
    global_prauc_against_heldout_ctrl,
    global_unsup_scores_against_heldout_ctrl,
    has_optional_package,
    load_baron_donors_raw_umi,
    load_h5ad_filtered,
    load_kang_with_donors,
    load_lee2020_with_donors,
    mean_matched_cosine,
    ref_gene_mask,
    run_official_cnmf,
    screenot_k,
    slice_genes,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _default_workers(cap: int = 8) -> int:
    return max(1, min(cap, os.cpu_count() or 4))


def _split_4way(ctrl_idx: np.ndarray, n_ref: int, n_tr: int, n_ev: int, rng: np.random.Generator):
    perm = rng.permutation(ctrl_idx)
    ref_i = perm[:n_ref]
    tr_i = perm[n_ref : n_ref + n_tr]
    ev_i = perm[n_ref + n_tr : n_ref + n_tr + n_ev]
    pool_i = perm[n_ref + n_tr + n_ev :]
    return ref_i, tr_i, ev_i, pool_i


def _score_row(
    *,
    track: str,
    dataset: str,
    scenario: str,
    frac_pos: float,
    seed: int,
    method: str,
    k_ref: int,
    k_used: int,
    y_q: np.ndarray,
    y_glob: np.ndarray,
    C_new: np.ndarray,
    H_raw: np.ndarray,
    H_ols: np.ndarray,
    true_de: np.ndarray,
    glob_prauc: float,
    unsup_glob_prauc: float,
    pert_ct_f1: float,
    ctrl_ceiling_f1: float,
    method_ceiling_f1: float,
    runtime_sec: float,
    allow_flip: bool,
    include_sum: bool = True,
    unsup_q_scores: np.ndarray | None = None,
    shift_vec: np.ndarray | None = None,
) -> dict:
    chance_q = float(y_q.mean()) if y_q.min() < y_q.max() else float("nan")
    chance_g = float(y_glob.mean()) if y_glob.min() < y_glob.max() else float("nan")
    null_fp = int(frac_pos == 0.0 and k_used > 0)

    if y_q.min() < y_q.max():
        pert_pr = eval_prauc(C_new, y_q, allow_flip=allow_flip, include_sum=include_sum) if k_used > 0 else chance_q
        if unsup_q_scores is not None:
            unsup_pr = eval_unsupervised_anomaly_prauc(unsup_q_scores, y_q) if k_used > 0 else chance_q
        elif k_used > 0 and H_raw.shape[0] == C_new.shape[1] and C_new.shape[1] > 0:
            sc_vec = compute_novelty_score(C_new, H_raw)
            unsup_pr = eval_unsupervised_anomaly_prauc(sc_vec, y_q)
        else:
            sc_vec = (np.linalg.norm(C_new, axis=1) if allow_flip else C_new.sum(axis=1)) if k_used > 0 else np.zeros(len(y_q))
            unsup_pr = eval_unsupervised_anomaly_prauc(sc_vec, y_q) if k_used > 0 else chance_q
    else:
        pert_pr = float("nan")
        unsup_pr = float("nan")

    if y_glob.min() < y_glob.max():
        g_pr = glob_prauc if k_used > 0 else chance_g
        ug_pr = unsup_glob_prauc if k_used > 0 else chance_g
    else:
        g_pr = float("nan")
        ug_pr = float("nan")

    if k_used > 0 and H_raw.shape[0] > 0:
        cos_p, j50, j100 = eval_positive_gene_metrics(H_raw, true_de, allow_flip=allow_flip)
        sr_raw = eval_signed_r(H_raw, true_de)
        sr_ols = eval_signed_r(H_ols, true_de)
        k_match = min(C_new.shape[1], H_ols.shape[0])
        sr_comb = eval_weighted_signed_r(C_new[:, :k_match], H_ols[:k_match], true_de, shift_vec=shift_vec)
        sr_comb_abs = eval_weighted_abs_r(C_new[:, :k_match], H_ols[:k_match], true_de, shift_vec=shift_vec)
    else:
        cos_p = j50 = j100 = sr_raw = sr_ols = sr_comb = sr_comb_abs = 0.0

    return {
        "track": track,
        "dataset": dataset,
        "scenario": scenario,
        "frac_pos": frac_pos,
        "seed": seed,
        "method": method,
        "k_ref": k_ref,
        "k_used": k_used,
        "null_fp": null_fp,
        "base_rate_q": chance_q,
        "base_rate_glob": chance_g,
        "pert_prauc": pert_pr,
        "unsup_pert_prauc": unsup_pr,
        "delta_unsup_pert_pr": (unsup_pr - chance_q) if (np.isfinite(unsup_pr) and np.isfinite(chance_q)) else float("nan"),
        "global_prauc_with_ctrl": g_pr,
        "unsup_global_prauc": ug_pr,
        "delta_unsup_glob_pr": (ug_pr - chance_g) if (np.isfinite(ug_pr) and np.isfinite(chance_g)) else float("nan"),
        "signed_r_raw": sr_raw,
        "signed_r_fair_ols": sr_ols,
        "signed_r_combined": sr_comb,
        "abs_r_combined": sr_comb_abs,
        "pos_de_cosine": cos_p,
        "top50_pos_jaccard": j50,
        "top100_pos_jaccard": j100,
        "pert_ct_f1": pert_ct_f1,
        "ctrl_ceiling_f1": ctrl_ceiling_f1,
        "method_ctrl_ceiling_f1": method_ceiling_f1,
        "f1_retention": (pert_ct_f1 / max(method_ceiling_f1, 1e-12)) if np.isfinite(pert_ct_f1) and np.isfinite(method_ceiling_f1) else float("nan"),
        "runtime_sec": runtime_sec,
    }


def _load_track12_dataset(ds_name: str):
    """Load dataset specification for Track 1 & Track 2 worker."""
    if ds_name == "Kang2018_PBMC":
        Xk, _, obsk = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
        yk = (obsk["condition"].astype(str).values == "stimulated").astype(int)
        ctk = obsk["cell_type"].astype(str).values
        return Xk, yk, ctk, None, 7, 3000, 1200, 600, 400, 2500, [
            ("Null_Matched", 0.0, 0), ("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 2), ("Pure_100pct", 1.00, 2)
        ], True, False, True, None

    if ds_name.startswith("UnseenCT_Kang_"):
        h_ct = ds_name.replace("UnseenCT_Kang_", "")
        Xk, _, obsk = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
        yk = (obsk["condition"].astype(str).values == "stimulated").astype(int)
        ctk = obsk["cell_type"].astype(str).values
        X_c = Xk[yk == 0]
        ct_c = ctk[yk == 0]
        yu = (ct_c == h_ct).astype(int)
        return X_c, yu, ct_c, None, 10, 3000, 1000, 500, 350, 1200, [
            ("Null_Matched", 0.0, 0), ("Unseen_15pct", 0.15, 1), ("Pure_100pct", 1.00, 1)
        ], True, True, True, None

    if ds_name == "Papalexi_ECCITE":
        Xp, _, obsp = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        tgt = obsp["gene_target"].astype(str).values
        keep_p = (tgt == "NT") | np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"])
        Xp, obsp = Xp[keep_p], obsp.iloc[keep_p]
        yp = np.isin(obsp["gene_target"].astype(str).values, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]).astype(int)
        ctp = obsp["phase"].astype(str).values
        return Xp, yp, ctp, None, 6, 750, 300, 300, 300, 1000, [
            ("Null_Matched", 0.0, 0), ("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 1), ("Pure_100pct", 1.00, 1)
        ], True, False, True, None

    if ds_name == "UnseenCT_Baron_Acinar":
        Xpan, _, obspan = load_h5ad_filtered(DATA_RAW_DIR / "pancreas.h5ad", min_frac=None, use_raw_if_present=True, return_linear=False)
        mb = (obspan["sample"].astype(str).values == "Baron") & np.isin(obspan["celltype"].astype(str).values, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
        Xb, ctb = Xpan[mb], obspan["celltype"].astype(str).values[mb]
        y_ac = (ctb == "acinar").astype(int)
        return Xb, y_ac, ctb, None, 10, 3000, 1000, 500, 350, 1200, [
            ("Null_Matched", 0.0, 0), ("Unseen_15pct", 0.15, 1), ("Pure_100pct", 1.00, 1)
        ], True, True, False, None

    if ds_name in ("Lee2020_COVID-19", "Lee2020_Influenza"):
        target_cond = ds_name.replace("Lee2020_", "")
        Xl, _, obsl = load_lee2020_with_donors(min_frac=0.0, sparse_csr=True)
        cond_l = obsl["condition"].astype(str).values
        donors_l = obsl["donor"].astype(str).values
        h_mask = cond_l == "Healthy"
        h_donors = sorted(np.unique(donors_l[h_mask]))
        yl = (cond_l == target_cond).astype(int)
        keep_cl = h_mask | (cond_l == target_cond)
        X_sub, y_sub, d_sub = Xl[keep_cl], yl[keep_cl], donors_l[keep_cl]

        def _lee_splits(rng_s, sd, y_s=y_sub, d_s=d_sub, hd=h_donors):
            held_h_donor = hd[sd % len(hd)]
            h_ref_pool = np.where((y_s == 0) & (d_s != held_h_donor))[0]
            h_lodo_q = np.where((y_s == 0) & (d_s == held_h_donor))[0]
            pos_pool = np.where(y_s == 1)[0]
            perm_h = rng_s.permutation(h_ref_pool)
            ref_i = perm_h[: min(3000, len(perm_h) - 600)]
            rest_h = perm_h[len(ref_i) :]
            tr_i = rest_h[: len(rest_h) // 2]
            ev_all = rest_h[len(rest_h) // 2 :]
            ev_i = ev_all[:300]
            pool_h = ev_all[300:]
            q_null = rng_s.choice(h_lodo_q, min(1200, len(h_lodo_q)), replace=False)
            q_mix = np.concatenate([rng_s.choice(pool_h, min(800, len(pool_h)), replace=False), rng_s.choice(pos_pool, 800, replace=False)])
            q_pure = rng_s.choice(pos_pool, min(1600, len(pos_pool)), replace=False)
            return ref_i, tr_i, ev_i, [
                ("Null_Healthy_LODO", 0.0, 0, q_null),
                ("Mixed50_Query", 0.50, 2, q_mix),
                ("Pure100_Cohort", 1.00, 2, q_pure),
            ]

        return X_sub, y_sub, None, d_sub, 12, 3000, 300, 300, 300, 1600, [], False, False, True, _lee_splits

    raise ValueError(f"Unknown dataset {ds_name}")


def _run_track12_worker(args: tuple[str, int, bool, bool, bool]) -> tuple[str, int, list[dict], list[dict]]:
    """Isolated worker executing Track 1 and/or Track 2 for one (dataset, seed) without duplicate reference/CalGEP fits."""
    ds_name, seed, run_t1, run_t2, calgep_only = args
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t_job0 = time.perf_counter()

    (
        X_log, y_all, ct_all, donors_all, k_ref, n_ref, n_tr, n_ev, n_glob, n_q,
        scenarios, has_celltypes, mask_f1_on_ctrl, filter_on_ref, custom_splits_fn,
    ) = _load_track12_dataset(ds_name)

    ctrl_idx, pos_idx = np.where(y_all == 0)[0], np.where(y_all == 1)[0]
    true_de_full = np.asarray(X_log[pos_idx].mean(axis=0) - X_log[ctrl_idx].mean(axis=0), dtype=np.float64).ravel()

    rng = np.random.default_rng(seed)
    if custom_splits_fn is not None:
        ref_idx, held_tr, held_ev, sc_list = custom_splits_fn(rng, seed)
    else:
        ref_idx, held_tr, held_ev, pool_i = _split_4way(ctrl_idx, n_ref, n_tr, n_ev, rng)
        sc_list = []
        for sc_name, fp, ok_x in scenarios:
            np_q = int(round(n_q * fp))
            nc_q = n_q - np_q
            q_i = np.concatenate([
                rng.choice(pool_i, nc_q, replace=(nc_q > len(pool_i))) if nc_q > 0 else np.array([], int),
                rng.choice(pos_idx, np_q, replace=(np_q > len(pos_idx))) if np_q > 0 else np.array([], int),
            ])
            sc_list.append((sc_name, fp, ok_x, q_i))

    if filter_on_ref:
        g_mask = ref_gene_mask(X_log[ref_idx], min_frac=0.01)
        X_ref_log = slice_genes(X_log[ref_idx], g_mask, to_dense_f64=True)
        X_tr = slice_genes(X_log[held_tr], g_mask, to_dense_f64=True)
        X_ev = slice_genes(X_log[held_ev], g_mask, to_dense_f64=True)
        true_de = true_de_full[g_mask]
    else:
        g_mask = None
        X_ref_log = X_log[ref_idx].toarray().astype(np.float64) if sparse.issparse(X_log) else np.asarray(X_log[ref_idx], dtype=np.float64)
        X_tr = X_log[held_tr].toarray().astype(np.float64) if sparse.issparse(X_log) else np.asarray(X_log[held_tr], dtype=np.float64)
        X_ev = X_log[held_ev].toarray().astype(np.float64) if sparse.issparse(X_log) else np.asarray(X_log[held_ev], dtype=np.float64)
        true_de = true_de_full

    C_ref_og, H_ref_og, _ = build_reference_atlas(X_ref_log, k_ref=k_ref, seed=seed)
    d_ref = donors_all[ref_idx] if donors_all is not None else None
    sketch = build_reference_sketch(X_ref_log, H_ref_og, C_ref=C_ref_og, ref_donors=d_ref, seed=seed)
    mu_glob = sketch["mu_global"]

    X_ctrl_glob = X_ev[: min(n_glob, len(X_ev))]
    C_tr_og = fit_nnls_batch(X_tr, H_ref_og)
    ctrl_ceil_f1 = (
        eval_ct_macro_f1(C_tr_og, ct_all[held_tr], fit_nnls_batch(X_ev, H_ref_og), ct_all[held_ev], seed)
        if (has_celltypes and ct_all is not None)
        else float("nan")
    )

    # Precompute scPNMF reference basis W once per (dataset, seed) -> bit-for-bit identical, 3.5x faster
    W_scpnmf = None
    p_ceil = float("nan")
    if run_t1 and not calgep_only:
        W_scpnmf = fit_scpnmf_basis(X_ref_log, k_ref=k_ref, n_iter=100, seed=seed)
        if has_celltypes and ct_all is not None:
            p_ceil = eval_ct_macro_f1(X_tr @ W_scpnmf, ct_all[held_tr], X_ev @ W_scpnmf, ct_all[held_ev], seed)

    rows_t1: list[dict] = []
    rows_t2: list[dict] = []

    from calgep.core import _compute_usage_match_weights, _make_residual_operator, sketch_mean_vector, spectral_novelty_gate as _sng

    for sc_name, fp, oracle_extra, q_idx in sc_list:
        if g_mask is not None:
            Xq_log = slice_genes(X_log[q_idx], g_mask, to_dense_f64=True)
        else:
            Xq_log = X_log[q_idx].toarray().astype(np.float64) if sparse.issparse(X_log) else np.asarray(X_log[q_idx], dtype=np.float64)
        y_q = y_all[q_idx]
        y_glob = np.concatenate([np.zeros(len(X_ctrl_glob), dtype=int), y_q])
        ct_q = ct_all[q_idx] if (has_celltypes and ct_all is not None) else None
        dq = donors_all[q_idx] if donors_all is not None else None
        eval_mask = (y_q == 0) if mask_f1_on_ctrl else (y_q == 1 if np.any(y_q == 1) else np.ones(len(y_q), dtype=bool))

        def _f1(C_lat):
            if not (has_celltypes and ct_q is not None and np.any(eval_mask)):
                return float("nan")
            return eval_ct_macro_f1(C_tr_og, ct_all[held_tr], C_lat[eval_mask], ct_q[eval_mask], seed)

        # Shared CalGEP v5 run (used identically in Track 1 & Track 2)
        t0 = time.perf_counter()
        res_cg = fit_calgep(Xq_log, H_ref_og, ref_sketch=sketch, query_donors=dq, seed=seed)
        t_cg = time.perf_counter() - t0
        k_cg = int(res_cg["k_new"])
        mu_cg = res_cg["mu_ref"]
        g_mode_cg = "seminmf_joint" if (k_cg > 0 and np.any(res_cg["H_new"] < 0)) else "nnls_joint"
        g_pr_cg = global_prauc_against_heldout_ctrl(X_ctrl_glob, y_q, H_ref_og, res_cg["H_new"], res_cg["C_new"], g_mode_cg, mu_ref=mu_cg)
        ug_pr_cg = eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_ctrl_glob, H_ref_og, res_cg["H_new"], res_cg["C_new"], g_mode_cg, mu_ref=mu_cg), y_glob) if k_cg > 0 else float(y_glob.mean())
        f1_cg = _f1(res_cg["C_ref"])

        # Shared Stage-1 Closed NNLS
        t0 = time.perf_counter()
        C_nnls0 = fit_nnls_batch(Xq_log, H_ref_og)
        t_nnls = time.perf_counter() - t0
        f1_nnls = _f1(C_nnls0)

        if run_t1:
            rows_t1.append(_score_row(
                track="Track1_GEP", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="Closed_NNLS", k_ref=k_ref, k_used=0, y_q=y_q, y_glob=y_glob,
                C_new=np.zeros((len(q_idx), 0)), H_raw=np.zeros((0, Xq_log.shape[1])), H_ols=np.zeros((0, Xq_log.shape[1])),
                true_de=true_de, glob_prauc=float("nan"), unsup_glob_prauc=float("nan"),
                pert_ct_f1=f1_nnls, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                runtime_sec=t_nnls, allow_flip=False,
            ))

            rows_t1.append(_score_row(
                track="Track1_GEP", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="CalGEP_v5", k_ref=k_ref, k_used=k_cg, y_q=y_q, y_glob=y_glob,
                C_new=res_cg["C_new"], H_raw=res_cg["H_new"], H_ols=res_cg["H_signed"],
                true_de=true_de, glob_prauc=g_pr_cg, unsup_glob_prauc=ug_pr_cg,
                pert_ct_f1=f1_cg, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                runtime_sec=t_cg, allow_flip=False,
            ))

            if not calgep_only:
                k_fixed = max(oracle_extra, 1)
                for m_name, fn, k_u, flip, gl_mode, mu_b in [
                    ("Residual_SVD", lambda: fit_residual_svd(Xq_log, H_ref_og, k_new=k_fixed, seed=seed, mu_ref=mu_glob), k_fixed, True, "svd_proj", mu_glob),
                    ("2Step_ResNMF", lambda: fit_2step_resnmf(Xq_log, H_ref_og, k_new=k_fixed, seed=seed, mu_ref=mu_glob, C_ref0=C_nnls0), k_fixed, False, "nnls_joint", mu_glob),
                    ("Joint_MU_NMF", lambda: fit_joint_mu_nmf(Xq_log, H_ref_og, k_new=k_fixed, n_iter=120, seed=seed, mu_ref=mu_glob, C_ref0=C_nnls0), k_fixed, False, "nnls_joint", None),
                ]:
                    out_b = fn()
                    gpr_b = global_prauc_against_heldout_ctrl(X_ctrl_glob, y_q, H_ref_og, out_b["H_raw"], out_b["C_new"], gl_mode, mu_ref=mu_b)
                    ugpr_b = eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_ctrl_glob, H_ref_og, out_b["H_raw"], out_b["C_new"], gl_mode, mu_ref=mu_b), y_glob) if k_u > 0 else float(y_glob.mean())
                    rows_t1.append(_score_row(
                        track="Track1_GEP", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=m_name, k_ref=k_ref, k_used=k_u, y_q=y_q, y_glob=y_glob,
                        C_new=out_b["C_new"], H_raw=out_b["H_raw"], H_ols=out_b["H_ols"],
                        true_de=true_de, glob_prauc=gpr_b, unsup_glob_prauc=ugpr_b,
                        pert_ct_f1=_f1(out_b["C_ref"]), ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                        runtime_sec=out_b["runtime"], allow_flip=flip,
                    ))

                res_p = fit_scpnmf(X_ref_log, X_tr, Xq_log, k_ref=k_ref, X_ctrl_eval_log=X_ctrl_glob, k_extra=k_fixed, seed=seed, W_precomputed=W_scpnmf)
                p_f1 = eval_ct_macro_f1(res_p["C_tr"], ct_all[held_tr], res_p["C_ref"][eval_mask], ct_q[eval_mask], seed) if (has_celltypes and ct_q is not None and np.any(eval_mask)) else float("nan")
                rows_t1.append(_score_row(
                    track="Track1_GEP", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                    method="scPNMF_Projective", k_ref=k_ref, k_used=k_ref + k_fixed, y_q=y_q, y_glob=y_glob,
                    C_new=res_p["C_new"], H_raw=res_p["H_raw"], H_ols=res_p["H_ols"],
                    true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([res_p["C_new_ev"], res_p["C_new"]]), y_glob, allow_flip=True, include_sum=True),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([res_p["C_new_ev"], res_p["C_new"]]), axis=1), y_glob) if y_glob.min() < y_glob.max() else float("nan"),
                    pert_ct_f1=p_f1, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=p_ceil,
                    runtime_sec=res_p["runtime"], allow_flip=True,
                ))

                res_i = fit_inmf_liger(X_ref_log, Xq_log, H_ref_og, k_extra=k_fixed, lam=5.0, n_iter=80, seed=seed)
                i_basis = res_i["W"] + res_i["V_r"]
                C_tr_i = fit_nnls_batch(X_tr, i_basis)
                C_glob_i = fit_nnls_batch(X_ctrl_glob, i_basis)
                i_ceil = eval_ct_macro_f1(C_tr_i, ct_all[held_tr], fit_nnls_batch(X_ev, i_basis), ct_all[held_ev], seed) if (has_celltypes and ct_all is not None) else float("nan")
                i_f1 = eval_ct_macro_f1(C_tr_i, ct_all[held_tr], res_i["C_ref"][eval_mask], ct_q[eval_mask], seed) if (has_celltypes and ct_q is not None and np.any(eval_mask)) else float("nan")
                rows_t1.append(_score_row(
                    track="Track1_GEP", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                    method="iNMF_LIGER_oracle", k_ref=k_ref, k_used=k_ref + k_fixed, y_q=y_q, y_glob=y_glob,
                    C_new=res_i["C_new"], H_raw=res_i["H_raw"], H_ols=res_i["H_ols"],
                    true_de=true_de,
                    glob_prauc=global_prauc_against_heldout_ctrl(X_ctrl_glob, y_q, H_ref_og, res_i["H_raw"], res_i["C_q_nnls"], "nnls_full"),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(C_tr_i, np.vstack([C_glob_i, res_i["C_ref"]]), n_neighbors=15, normalize_rows=True), y_glob) if y_glob.min() < y_glob.max() else float("nan"),
                    pert_ct_f1=i_f1, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=i_ceil,
                    runtime_sec=res_i["runtime"], allow_flip=False, include_sum=False,
                    unsup_q_scores=eval_knn_anomaly_scores(C_tr_i, res_i["C_ref"], n_neighbors=15, normalize_rows=True),
                ))

        if run_t2:
            t_g0 = time.perf_counter()
            w_g = _compute_usage_match_weights(
                C_nnls0,
                sketch["match_features"],
                append_l1=bool(sketch.get("match_append_l1", True)),
                knn_cache=sketch.get("knn_cache"),
            )
            if int(np.sum(w_g > 0.0)) < 2:
                w_g = np.full(sketch["n_ref"], 1.0 / sketch["n_ref"], dtype=np.float64)
            mu_g = sketch_mean_vector(sketch, w_g)
            op_g = _make_residual_operator(Xq_log, C_nnls0, H_ref_og, mu_g)
            k_g, _, _, (U_g, S_g, Vt_g) = _sng(
                op_g, ref_sketch=sketch, ref_weights=w_g, query_donors=dq,
                k_max=min(20, len(q_idx) - 1, Xq_log.shape[1] - 1), seed=seed,
            )
            t_gate = t_nnls + (time.perf_counter() - t_g0)

            for m_name, solver_kind, flip, gl_mode in [
                ("Residual_SVD+RefCalGate", "rsvd", True, "svd_proj"),
                ("Joint_MU_NMF+RefCalGate", "joint", False, "nnls_joint"),
                ("2Step_ResNMF+RefCalGate", "2step", False, "nnls_joint"),
            ]:
                if k_g == 0:
                    rows_t2.append(_score_row(
                        track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=m_name, k_ref=k_ref, k_used=0, y_q=y_q, y_glob=y_glob,
                        C_new=np.zeros((len(q_idx), 0)), H_raw=np.zeros((0, Xq_log.shape[1])), H_ols=np.zeros((0, Xq_log.shape[1])),
                        true_de=true_de, glob_prauc=float("nan"), unsup_glob_prauc=float("nan"),
                        pert_ct_f1=f1_nnls, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                        runtime_sec=t_gate, allow_flip=flip,
                    ))
                else:
                    if solver_kind == "rsvd":
                        t_r0 = time.perf_counter()
                        C_new_r = U_g[:, :k_g] * S_g[:k_g][None, :]
                        H_raw_r = Vt_g[:k_g, :]
                        CtC = C_new_r.T @ C_new_r + 1e-8 * np.eye(k_g, dtype=np.float64)
                        CtR = (
                            np.asarray((Xq_log.T @ C_new_r).T, dtype=np.float64)
                            - C_new_r.sum(axis=0)[:, None] * mu_g[None, :]
                            - (C_new_r.T @ C_nnls0) @ H_ref_og
                        )
                        H_ols_r = np.linalg.solve(CtC, CtR)
                        out_b = {
                            "C_ref": C_nnls0,
                            "C_new": C_new_r,
                            "H_raw": H_raw_r,
                            "H_ols": H_ols_r,
                            "runtime": time.perf_counter() - t_r0,
                        }
                        mu_b = mu_g
                    elif solver_kind == "2step":
                        out_b = fit_2step_resnmf(Xq_log, H_ref_og, k_new=k_g, seed=seed, mu_ref=mu_g, C_ref0=C_nnls0)
                        mu_b = mu_g
                    else:
                        out_b = fit_joint_mu_nmf(Xq_log, H_ref_og, k_new=k_g, n_iter=120, seed=seed, mu_ref=mu_g, C_ref0=C_nnls0)
                        mu_b = None
                    gpr_b = global_prauc_against_heldout_ctrl(X_ctrl_glob, y_q, H_ref_og, out_b["H_raw"], out_b["C_new"], gl_mode, mu_ref=mu_b)
                    ugpr_b = eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_ctrl_glob, H_ref_og, out_b["H_raw"], out_b["C_new"], gl_mode, mu_ref=mu_b), y_glob)
                    rows_t2.append(_score_row(
                        track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=m_name, k_ref=k_ref, k_used=k_g, y_q=y_q, y_glob=y_glob,
                        C_new=out_b["C_new"], H_raw=out_b["H_raw"], H_ols=out_b["H_ols"],
                        true_de=true_de, glob_prauc=gpr_b, unsup_glob_prauc=ugpr_b,
                        pert_ct_f1=_f1(out_b["C_ref"]), ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                        runtime_sec=t_gate + out_b["runtime"], allow_flip=flip,
                    ))

            rows_t2.append(_score_row(
                track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="CalGEP_v5", k_ref=k_ref, k_used=k_cg, y_q=y_q, y_glob=y_glob,
                C_new=res_cg["C_new"], H_raw=res_cg["H_new"], H_ols=res_cg["H_signed"],
                true_de=true_de, glob_prauc=g_pr_cg, unsup_glob_prauc=ug_pr_cg,
                pert_ct_f1=f1_cg, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                runtime_sec=t_cg, allow_flip=False,
            ))

            # Independent correlated-noise RMT rejection baseline: official ScreeNOT (Donoho et al. 2023)
            t_sn0 = time.perf_counter()
            R_c_sn = (Xq_log - C_nnls0 @ H_ref_og) - mu_g[None, :]
            k_sn, _, _, _ = screenot_k(R_c_sn, k_cap=min(20, k_ref, len(q_idx) - 1, Xq_log.shape[1] - 1))
            t_sn_gate = t_nnls + (time.perf_counter() - t_sn0)

            for m_sn_name, kind_sn, flip_sn, gl_sn in [
                ("Residual_SVD+ScreeNOT", "rsvd", True, "svd_proj"),
                ("CalGEP_HALS+ScreeNOT", "hals", False, "nnls_joint"),
            ]:
                if k_sn == 0:
                    rows_t2.append(_score_row(
                        track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=m_sn_name, k_ref=k_ref, k_used=0, y_q=y_q, y_glob=y_glob,
                        C_new=np.zeros((len(q_idx), 0)), H_raw=np.zeros((0, Xq_log.shape[1])), H_ols=np.zeros((0, Xq_log.shape[1])),
                        true_de=true_de, glob_prauc=float("nan"), unsup_glob_prauc=float("nan"),
                        pert_ct_f1=f1_nnls, ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                        runtime_sec=t_sn_gate, allow_flip=flip_sn,
                    ))
                else:
                    if kind_sn == "rsvd":
                        out_sn = fit_residual_svd(Xq_log, H_ref_og, k_new=k_sn, seed=seed, mu_ref=mu_g)
                        mu_sn = mu_g
                    else:
                        out_sn = fit_calgep_fixed_k(Xq_log, H_ref_og, k_new=k_sn, C_ref0=C_nnls0, mu_ref=mu_g, seed=seed)
                        mu_sn = mu_g
                    gpr_sn = global_prauc_against_heldout_ctrl(X_ctrl_glob, y_q, H_ref_og, out_sn["H_raw"], out_sn["C_new"], gl_sn, mu_ref=mu_sn)
                    ugpr_sn = eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_ctrl_glob, H_ref_og, out_sn["H_raw"], out_sn["C_new"], gl_sn, mu_ref=mu_sn), y_glob)
                    rows_t2.append(_score_row(
                        track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=m_sn_name, k_ref=k_ref, k_used=k_sn, y_q=y_q, y_glob=y_glob,
                        C_new=out_sn["C_new"], H_raw=out_sn["H_raw"], H_ols=out_sn["H_ols"],
                        true_de=true_de, glob_prauc=gpr_sn, unsup_glob_prauc=ugpr_sn,
                        pert_ct_f1=_f1(out_sn["C_ref"]), ctrl_ceiling_f1=ctrl_ceil_f1, method_ceiling_f1=ctrl_ceil_f1,
                        runtime_sec=t_sn_gate + out_sn["runtime"], allow_flip=flip_sn,
                    ))

    print(f"  [t12] done {ds_name} seed={seed} in {time.perf_counter() - t_job0:.1f}s", flush=True)
    return ds_name, seed, rows_t1, rows_t2


def run_track12_unified_suite(out_dir: Path, run_t1: bool = True, run_t2: bool = True, calgep_only: bool = False) -> None:
    """Run Track 1 & Track 2 across all 8 cohorts in parallel across CPU cores."""
    t0_all = time.perf_counter()
    ds_seeds: list[tuple[str, int]] = [
        ("Kang2018_PBMC", 41), ("Kang2018_PBMC", 42), ("Kang2018_PBMC", 43),
        ("UnseenCT_Kang_B", 41), ("UnseenCT_Kang_B", 42), ("UnseenCT_Kang_B", 43),
        ("UnseenCT_Kang_NK", 41), ("UnseenCT_Kang_NK", 42), ("UnseenCT_Kang_NK", 43),
        ("UnseenCT_Kang_Dendritic", 41), ("UnseenCT_Kang_Dendritic", 42), ("UnseenCT_Kang_Dendritic", 43),
        ("Papalexi_ECCITE", 41), ("Papalexi_ECCITE", 42), ("Papalexi_ECCITE", 43),
        ("UnseenCT_Baron_Acinar", 41), ("UnseenCT_Baron_Acinar", 42), ("UnseenCT_Baron_Acinar", 43),
    ]
    if (DATA_RAW_DIR / "lee2020_covid_pbmc.h5ad").exists():
        ds_seeds.extend([
            ("Lee2020_COVID-19", 41), ("Lee2020_COVID-19", 42),
            ("Lee2020_Influenza", 41), ("Lee2020_Influenza", 42),
        ])
    else:
        print("[track12] Note: lee2020_covid_pbmc.h5ad not present; skipped Lee2020 clinical cohort.")

    order_map = {pair: idx for idx, pair in enumerate(ds_seeds)}
    jobs = [(ds, sd, run_t1, run_t2, calgep_only) for ds, sd in ds_seeds]
    n_workers = _default_workers(cap=10)
    print(f"[track12] Launching {len(jobs)} (dataset, seed) jobs across {n_workers} CPU workers (calgep_only={calgep_only})...", flush=True)

    results_by_order: dict[int, tuple[list[dict], list[dict]]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_track12_worker, job) for job in jobs]
        for fut in as_completed(futs):
            ds, sd, r1, r2 = fut.result()
            results_by_order[order_map[(ds, sd)]] = (r1, r2)

    rows_t1: list[dict] = []
    rows_t2: list[dict] = []
    for idx in range(len(ds_seeds)):
        r1, r2 = results_by_order[idx]
        rows_t1.extend(r1)
        rows_t2.extend(r2)

    if run_t1:
        p1 = res_path("benchmark_track1_gep.csv", base_dir=out_dir, mkdir=True)
        df1 = pd.DataFrame(rows_t1)
        if calgep_only and p1.exists():
            old1 = pd.read_csv(p1)
            old1 = old1[~old1["method"].isin(df1["method"].unique())]
            df1 = pd.concat([old1, df1], ignore_index=True)
        df1.to_csv(p1, index=False)
        print(f"[track1] Saved {len(df1)} rows to benchmark_track1_gep.csv", flush=True)
    if run_t2:
        df2 = pd.DataFrame(rows_t2)
        df2.to_csv(res_path("benchmark_track2_plugin_gate.csv", base_dir=out_dir, mkdir=True), index=False)
        print(f"[track2] Saved {len(df2)} rows to benchmark_track2_plugin_gate.csv", flush=True)
    print(f"[track12] Completed in {time.perf_counter() - t0_all:.1f}s", flush=True)


def run_track1_gep_suite(out_dir: Path) -> None:
    run_track12_unified_suite(out_dir, run_t1=True, run_t2=False)


def run_track2_plugin_gate_suite(out_dir: Path) -> None:
    run_track12_unified_suite(out_dir, run_t1=False, run_t2=True)


def _run_symphony_gate_worker(args: tuple[str, int, bool]) -> list[dict]:
    """Parallel CPU worker for Track 2/3 Symphony + Residual-SVD plug-in gate evaluation."""
    ds_name, seed, has_sym = args
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    rows_t2: list[dict] = []

    if ds_name == "Kang2018_PBMC":
        X_d, genes_d_full, obsd = load_kang_with_donors(min_frac=0.0, sparse_csr=True)
        y_d = (obsd["condition"].astype(str).values == "stimulated").astype(int)
        ct_d = obsd["cell_type"].astype(str).values
        d_d = obsd["donor"].astype(str).values
        kr, nr, nq = 7, 3000, 1500
    else:
        X_d, genes_d_full, obsd = load_h5ad_filtered(DATA_RAW_DIR / "papalexi_eccite.h5ad", min_frac=0.0, sparse_csr=True, return_linear=False)
        tgt_p = obsd["gene_target"].astype(str).values
        kp = (tgt_p == "NT") | np.isin(tgt_p, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"])
        X_d, obsd = X_d[kp], obsd.iloc[kp]
        y_d = np.isin(obsd["gene_target"].astype(str).values, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]).astype(int)
        ct_d = obsd["phase"].astype(str).values
        d_d = None
        kr, nr, nq = 6, 750, 900

    ctrl_i, pos_i = np.where(y_d == 0)[0], np.where(y_d == 1)[0]
    true_de_full = np.asarray(X_d[pos_i].mean(axis=0) - X_d[ctrl_i].mean(axis=0), dtype=np.float64).ravel()

    rng = np.random.default_rng(seed)
    ref_i, tr_i, ev_i, pool_i = _split_4way(ctrl_i, nr, min(800, len(ctrl_i) // 6), min(500, len(ctrl_i) // 8), rng)
    g_mask = ref_gene_mask(X_d[ref_i], min_frac=0.01)
    genes_d = genes_d_full[g_mask]
    true_de = true_de_full[g_mask]
    X_ref_l = slice_genes(X_d[ref_i], g_mask, to_dense_f64=True)
    C_rr, H_r, _ = build_reference_atlas(X_ref_l, k_ref=kr, seed=seed)
    sk_cell = build_reference_sketch(X_ref_l, H_r, C_ref=C_rr, ref_donors=None, seed=seed)

    X_tr_l = slice_genes(X_d[tr_i], g_mask, to_dense_f64=True)
    X_ev_l = slice_genes(X_d[ev_i], g_mask, to_dense_f64=True)
    X_glob_l = X_ev_l[: min(300, len(X_ev_l))]
    C_tr_l = fit_nnls_batch(X_tr_l, H_r)
    ceil_f1 = eval_ct_macro_f1(C_tr_l, ct_d[tr_i], fit_nnls_batch(X_ev_l, H_r), ct_d[ev_i], seed)

    sc_specs = [
        ("Null_Matched", 0.0, rng.choice(pool_i, nq, replace=(nq > len(pool_i))), sk_cell, None, None),
        ("Rare_5pct", 0.05, np.concatenate([rng.choice(pool_i, nq - int(round(0.05 * nq)), replace=(nq > len(pool_i))), rng.choice(pos_i, int(round(0.05 * nq)), replace=False)]), sk_cell, None, None),
        ("Mixed_50pct", 0.50, np.concatenate([rng.choice(pool_i, nq // 2, replace=(nq // 2 > len(pool_i))), rng.choice(pos_i, nq // 2, replace=(nq // 2 > len(pos_i)))]), sk_cell, None, None),
        ("Pure_100pct", 1.00, rng.choice(pos_i, nq, replace=(nq > len(pos_i))), sk_cell, None, None),
    ]
    if d_d is not None:
        held_d = sorted(np.unique(d_d[ctrl_i]), key=lambda x: -int(np.sum(d_d[ctrl_i] == x)))[seed % 8]
        other_ctrl = ctrl_i[d_d[ctrl_i] != held_d]
        ri_l = rng.choice(other_ctrl, size=min(nr, len(other_ctrl)), replace=False)
        qi_l = ctrl_i[d_d[ctrl_i] == held_d]
        sc_specs.append(("Null_LODO", 0.0, qi_l, None, ri_l, d_d[ri_l]))

    for sc_name, fp, q_idx, sk_use, alt_ri, alt_dr in sc_specs:
        if alt_ri is not None:
            # Strict donor-disjoint LODO: refit gene filter, reference dictionary H, and sketch exclusively on remaining donors
            g_use = ref_gene_mask(X_d[alt_ri], min_frac=0.01)
            genes_use = genes_d_full[g_use]
            true_de_use = true_de_full[g_use]
            X_ref_curr = slice_genes(X_d[alt_ri], g_use, to_dense_f64=True)
            ct_ref_curr = ct_d[alt_ri]
            C_rr_l, H_use, _ = build_reference_atlas(X_ref_curr, k_ref=kr, seed=seed)
            sk_use = build_reference_sketch(X_ref_curr, H_use, C_ref=C_rr_l, ref_donors=alt_dr, seed=seed)
            other_tr_pool = np.setdiff1d(ctrl_i[d_d[ctrl_i] != held_d], alt_ri, assume_unique=False)
            tr_use_idx = other_tr_pool[: min(800, len(other_tr_pool))] if len(other_tr_pool) >= 200 else alt_ri[: min(800, len(alt_ri))]
            ev_use_idx = other_tr_pool[-min(500, len(other_tr_pool)) :] if len(other_tr_pool) >= 200 else alt_ri[-min(500, len(alt_ri)) :]
            X_tr_use = slice_genes(X_d[tr_use_idx], g_use, to_dense_f64=True)
            X_ev_use = slice_genes(X_d[ev_use_idx], g_use, to_dense_f64=True)
            X_glob_use = X_ev_use[: min(300, len(X_ev_use))]
            C_tr_use = fit_nnls_batch(X_tr_use, H_use)
            ct_tr_use, ct_ev_use = ct_d[tr_use_idx], ct_d[ev_use_idx]
            ceil_use = eval_ct_macro_f1(C_tr_use, ct_tr_use, fit_nnls_batch(X_ev_use, H_use), ct_ev_use, seed)
            Xq_l = slice_genes(X_d[q_idx], g_use, to_dense_f64=True)
        else:
            genes_use, true_de_use, H_use = genes_d, true_de, H_r
            X_ref_curr, ct_ref_curr = X_ref_l, ct_d[ref_i]
            X_tr_use, X_ev_use, X_glob_use = X_tr_l, X_ev_l, X_glob_l
            C_tr_use, ct_tr_use, ct_ev_use, ceil_use = C_tr_l, ct_d[tr_i], ct_d[ev_i], ceil_f1
            Xq_l = slice_genes(X_d[q_idx], g_mask, to_dense_f64=True)
        yq = y_d[q_idx]
        y_gl = np.concatenate([np.zeros(len(X_glob_use), dtype=int), yq])
        ct_q = ct_d[q_idx]
        mp = yq == 1 if np.any(yq == 1) else np.ones(len(yq), dtype=bool)

        r_ug = fit_residual_svd(Xq_l, H_use, k_new=2, seed=seed, mu_ref=sk_use["mu_global"])
        rows_t2.append(_score_row(
            track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
            method="Residual_SVD_Ungated", k_ref=kr, k_used=2, y_q=yq, y_glob=y_gl,
            C_new=r_ug["C_new"], H_raw=r_ug["H_raw"], H_ols=r_ug["H_ols"], true_de=true_de_use,
            glob_prauc=global_prauc_against_heldout_ctrl(X_glob_use, yq, H_use, r_ug["H_raw"], r_ug["C_new"], "svd_proj", mu_ref=sk_use["mu_global"]),
            unsup_glob_prauc=eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_glob_use, H_use, r_ug["H_raw"], r_ug["C_new"], "svd_proj", mu_ref=sk_use["mu_global"]), y_gl) if y_gl.min() < y_gl.max() else float("nan"),
            pert_ct_f1=eval_ct_macro_f1(C_tr_use, ct_tr_use, r_ug["C_ref"][mp], ct_q[mp], seed),
            ctrl_ceiling_f1=ceil_use, method_ceiling_f1=ceil_use, runtime_sec=r_ug["runtime"], allow_flip=True,
        ))

        r_g = fit_residual_svd_gated(Xq_l, H_use, ref_sketch=sk_use, X_ctrl_eval=X_glob_use, seed=seed)
        kg_r = int(r_g["k_new"])
        rows_t2.append(_score_row(
            track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
            method="Residual_SVD+RefCalGate", k_ref=kr, k_used=kg_r, y_q=yq, y_glob=y_gl,
            C_new=r_g["C_new"], H_raw=r_g["H_raw"], H_ols=r_g["H_ols"], true_de=true_de_use,
            glob_prauc=eval_prauc(np.vstack([r_g["C_new_ev"], r_g["C_new"]]), y_gl, allow_flip=True, include_sum=True) if kg_r > 0 else float("nan"),
            unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([r_g["C_new_ev"], r_g["C_new"]]), axis=1), y_gl) if (kg_r > 0 and y_gl.min() < y_gl.max()) else float("nan"),
            pert_ct_f1=eval_ct_macro_f1(C_tr_use, ct_tr_use, r_g["C_ref"][mp], ct_q[mp], seed),
            ctrl_ceiling_f1=ceil_use, method_ceiling_f1=ceil_use, runtime_sec=r_g["runtime"], allow_flip=True,
        ))

        if has_sym:
            sym_u = fit_symphony_ref(X_ref_curr, ct_ref_curr, X_tr_use, Xq_l, genes_use, y_q=yq, X_ctrl_eval_log=X_glob_use, X_held_ev_log=X_ev_use, n_comps=20, k_extra=2, seed=seed)
            sym_ceil = eval_ct_macro_f1(sym_u["C_tr"], ct_tr_use, sym_u["C_ev"], ct_ev_use, seed)
            rows_t2.append(_score_row(
                track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="Symphony_20PC_Ungated", k_ref=20, k_used=2, y_q=yq, y_glob=y_gl,
                C_new=sym_u["C_new"], H_raw=sym_u["H_raw"], H_ols=sym_u["H_ols"], true_de=true_de_use,
                glob_prauc=eval_prauc(np.vstack([sym_u["C_new_ev"], sym_u["C_new"]]), y_gl, allow_flip=True, include_sum=True),
                unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([sym_u["C_new_ev"], sym_u["C_new"]]), axis=1), y_gl) if y_gl.min() < y_gl.max() else float("nan"),
                pert_ct_f1=eval_ct_macro_f1(sym_u["C_tr"], ct_tr_use, sym_u["C_ref"][mp], ct_q[mp], seed),
                ctrl_ceiling_f1=ceil_use, method_ceiling_f1=sym_ceil, runtime_sec=sym_u["runtime"], allow_flip=True,
            ))

            sym_g = fit_symphony_gated(X_ref_curr, ct_ref_curr, X_tr_use, Xq_l, genes_use, ref_donors=alt_dr, y_q=yq, X_ctrl_eval_log=X_glob_use, X_held_ev_log=X_ev_use, n_comps=20, seed=seed)
            kg_s = int(sym_g["k_new"])
            rows_t2.append(_score_row(
                track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="Symphony_20PC+RefCalGate", k_ref=20, k_used=kg_s, y_q=yq, y_glob=y_gl,
                C_new=sym_g["C_new"], H_raw=sym_g["H_raw"], H_ols=sym_g["H_ols"], true_de=true_de_use,
                glob_prauc=eval_prauc(np.vstack([sym_g["C_new_ev"], sym_g["C_new"]]), y_gl, allow_flip=True, include_sum=True) if kg_s > 0 else float("nan"),
                unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([sym_g["C_new_ev"], sym_g["C_new"]]), axis=1), y_gl) if (kg_s > 0 and y_gl.min() < y_gl.max()) else float("nan"),
                pert_ct_f1=eval_ct_macro_f1(sym_g["C_tr"], ct_tr_use, sym_g["C_ref"][mp], ct_q[mp], seed),
                ctrl_ceiling_f1=ceil_use, method_ceiling_f1=sym_ceil, runtime_sec=sym_g["runtime"], allow_flip=True,
            ))

        t0 = time.perf_counter()
        res_cg = fit_calgep(Xq_l, H_use, ref_sketch=sk_use, seed=seed)
        t_cg = time.perf_counter() - t0
        k_cg = int(res_cg["k_new"])
        gm = "seminmf_joint" if (k_cg > 0 and np.any(res_cg["H_new"] < 0)) else "nnls_joint"
        rows_t2.append(_score_row(
            track="Track2_PluginGate", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
            method="CalGEP_v5", k_ref=kr, k_used=k_cg, y_q=yq, y_glob=y_gl,
            C_new=res_cg["C_new"], H_raw=res_cg["H_new"], H_ols=res_cg["H_signed"], true_de=true_de_use,
            glob_prauc=global_prauc_against_heldout_ctrl(X_glob_use, yq, H_use, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]),
            unsup_glob_prauc=eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_glob_use, H_use, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]), y_gl) if (k_cg > 0 and y_gl.min() < y_gl.max()) else float("nan"),
            pert_ct_f1=eval_ct_macro_f1(C_tr_use, ct_tr_use, res_cg["C_ref"][mp], ct_q[mp], seed),
            ctrl_ceiling_f1=ceil_use, method_ceiling_f1=ceil_use, runtime_sec=t_cg, allow_flip=False,
        ))
    return rows_t2


def run_track3_neural_suite(out_dir: Path, skip_missing_optional: bool = False, calgep_only: bool = False) -> None:
    """Track 3 (Cross-Paradigm Symphony/scVI & Symphony Plug-in RefCal-Gate) benchmarks using CPU pool + GPU."""
    t0_all = time.perf_counter()
    has_sym = has_optional_package("symphonypy") and has_optional_package("scanpy")
    has_scvi = has_optional_package("scvi")
    if not (has_sym or has_scvi) and not calgep_only:
        msg = "Optional packages 'symphonypy'/'scanpy' and 'scvi' are not installed."
        if skip_missing_optional:
            print(f"[track3] SKIP: {msg}")
            return
        raise ImportError(msg)

    rows_t2: list[dict] = []
    sym_jobs = [
        ("Kang2018_PBMC", 41, has_sym),
        ("Kang2018_PBMC", 42, has_sym),
        ("Papalexi_ECCITE", 41, has_sym),
        ("Papalexi_ECCITE", 42, has_sym),
    ]
    with ProcessPoolExecutor(max_workers=min(4, _default_workers(4))) as pool:
        for res_rows in pool.map(_run_symphony_gate_worker, sym_jobs):
            rows_t2.extend(res_rows)

    rows_t3: list[dict] = []
    t3_specs = [
        ("Kang2018_PBMC", DATA_RAW_DIR / "kang_pbmc.h5ad", "condition", "stimulated", "cell_type", 7, 3000, 1000, 500, 300, 2000, [("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 2), ("Pure_100pct", 1.00, 2)], False),
        ("UnseenCT_Kang_B", DATA_RAW_DIR / "kang_pbmc.h5ad", "cell_type", "B", "cell_type", 10, 3000, 1000, 500, 300, 1200, [("Unseen_15pct", 0.15, 1), ("Pure_100pct", 1.00, 1)], True),
        ("Papalexi_ECCITE", DATA_RAW_DIR / "papalexi_eccite.h5ad", "gene_target", "IFNGR", "phase", 6, 750, 300, 300, 300, 1000, [("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 1), ("Pure_100pct", 1.00, 1)], False),
    ]
    for ds_name, path, cond_col, pos_val, ct_col, kr, nr, ntr, nev, nglob, nq, scs, ctrl_only_unseen in t3_specs:
        X_log, X_lin, genes_d_full, obsd = load_h5ad_filtered(path, min_frac=0.0, sparse_csr=True, return_linear=True)
        if ctrl_only_unseen:
            keep_c = (obsd["condition"].astype(str).values == "control")
            X_log, X_lin, obsd = X_log[keep_c], X_lin[keep_c], obsd.iloc[keep_c]
            y_all = (obsd[cond_col].astype(str).values == pos_val).astype(int)
        elif ds_name == "Papalexi_ECCITE":
            tgt = obsd[cond_col].astype(str).values
            keep_r = (tgt == "NT") | np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"])
            X_log, X_lin, obsd = X_log[keep_r], X_lin[keep_r], obsd.iloc[keep_r]
            y_all = np.isin(obsd[cond_col].astype(str).values, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]).astype(int)
        else:
            y_all = (obsd[cond_col].astype(str).values == pos_val).astype(int)
        ct_all = obsd[ct_col].astype(str).values
        ctrl_i, pos_i = np.where(y_all == 0)[0], np.where(y_all == 1)[0]
        true_de_full = np.asarray(X_log[pos_i].mean(axis=0) - X_log[ctrl_i].mean(axis=0), dtype=np.float64).ravel()

        seed = 42
        rng = np.random.default_rng(seed)
        ref_i, tr_i, ev_i, pool_i = _split_4way(ctrl_i, nr, ntr, nev, rng)
        g_mask = ref_gene_mask(X_log[ref_i], min_frac=0.01)
        genes_d = genes_d_full[g_mask]
        true_de = true_de_full[g_mask]
        X_log_m = slice_genes(X_log, g_mask)
        X_lin_m = slice_genes(X_lin, g_mask)
        X_ref_l = X_log_m[ref_i].toarray().astype(np.float64)
        C_rr, H_r, _ = build_reference_atlas(X_ref_l, k_ref=kr, seed=seed)
        sk = build_reference_sketch(X_ref_l, H_r, C_ref=C_rr, seed=seed)
        X_tr_l, X_ev_l = X_log_m[tr_i].toarray().astype(np.float64), X_log_m[ev_i].toarray().astype(np.float64)
        X_glob_l, X_glob_lin = X_ev_l[:nglob], X_lin_m[ev_i[:nglob]]
        C_tr_og = fit_nnls_batch(X_tr_l, H_r)
        ceil_f1 = eval_ct_macro_f1(C_tr_og, ct_all[tr_i], fit_nnls_batch(X_ev_l, H_r), ct_all[ev_i], seed)

        for sc_name, fp, ok_x in scs:
            np_q = int(round(nq * fp))
            nc_q = nq - np_q
            q_idx = np.concatenate([
                rng.choice(pool_i, nc_q, replace=(nc_q > len(pool_i))) if nc_q > 0 else np.array([], int),
                rng.choice(pos_i, np_q, replace=(np_q > len(pos_i))) if np_q > 0 else np.array([], int),
            ])
            Xq_l, Xq_lin = X_log_m[q_idx].toarray().astype(np.float64), X_lin_m[q_idx]
            y_q, ct_q = y_all[q_idx], ct_all[q_idx]
            y_glob = np.concatenate([np.zeros(len(X_glob_l), dtype=int), y_q])
            mp = (y_q == 0) if ctrl_only_unseen else (y_q == 1)

            t0 = time.perf_counter()
            res_cg = fit_calgep(Xq_l, H_r, ref_sketch=sk, seed=seed)
            t_cg = time.perf_counter() - t0
            k_cg = int(res_cg["k_new"])
            gm = "seminmf_joint" if (k_cg > 0 and np.any(res_cg["H_new"] < 0)) else "nnls_joint"
            rows_t3.append(_score_row(
                track="Track3_NeuralPCA", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                method="CalGEP_v5", k_ref=kr, k_used=k_cg, y_q=y_q, y_glob=y_glob,
                C_new=res_cg["C_new"], H_raw=res_cg["H_new"], H_ols=res_cg["H_signed"], true_de=true_de,
                glob_prauc=global_prauc_against_heldout_ctrl(X_glob_l, y_q, H_r, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]),
                unsup_glob_prauc=eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_glob_l, H_r, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]), y_glob) if k_cg > 0 else float(y_glob.mean()),
                pert_ct_f1=eval_ct_macro_f1(C_tr_og, ct_all[tr_i], res_cg["C_ref"][mp], ct_q[mp], seed),
                ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=ceil_f1, runtime_sec=t_cg, allow_flip=False,
            ))

            if has_sym and not calgep_only:
                for sym_lbl, sym_c in [("Symphony_20PC", 20), ("Symphony_SameRank", kr)]:
                    rs = fit_symphony_ref(X_ref_l, ct_all[ref_i], X_tr_l, Xq_l, genes_d, y_q=y_q, X_ctrl_eval_log=X_glob_l, X_held_ev_log=X_ev_l, n_comps=sym_c, k_extra=max(ok_x, 1), seed=seed)
                    sc_ceil = eval_ct_macro_f1(rs["C_tr"], ct_all[tr_i], rs["C_ev"], ct_all[ev_i], seed)
                    rows_t3.append(_score_row(
                        track="Track3_NeuralPCA", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                        method=sym_lbl, k_ref=sym_c, k_used=max(ok_x, 1), y_q=y_q, y_glob=y_glob,
                        C_new=rs["C_new"], H_raw=rs["H_raw"], H_ols=rs["H_ols"], true_de=true_de,
                        glob_prauc=eval_prauc(np.vstack([rs["C_new_ev"], rs["C_new"]]), y_glob, allow_flip=True, include_sum=True),
                        unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([rs["C_new_ev"], rs["C_new"]]), axis=1), y_glob),
                        pert_ct_f1=eval_ct_macro_f1(rs["C_tr"], ct_all[tr_i], rs["C_ref"][mp], ct_q[mp], seed),
                        ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=sc_ceil, runtime_sec=rs["runtime"], allow_flip=True,
                    ))

            if has_scvi and not calgep_only:
                rl = fit_ldvae_scvi(X_lin_m[ref_i], X_lin_m[tr_i], Xq_lin, Xq_l, genes_d, X_ctrl_eval_lin=X_glob_lin, X_held_ev_lin=X_lin_m[ev_i], n_latent=kr + ok_x, max_epochs=80, seed=seed)
                l_ceil = eval_ct_macro_f1(rl["C_tr"], ct_all[tr_i], rl["C_ev"], ct_all[ev_i], seed)
                rows_t3.append(_score_row(
                    track="Track3_NeuralPCA", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                    method="LDVAE_LinearSCVI", k_ref=kr + ok_x, k_used=kr + ok_x, y_q=y_q, y_glob=y_glob,
                    C_new=rl["C_new"], H_raw=rl["H_raw"], H_ols=rl["H_ols"], true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([rl["C_new_ev"], rl["C_new"]]), y_glob, allow_flip=True, include_sum=False),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(rl["C_tr"], np.vstack([rl["C_new_ev"], rl["C_new"]]), n_neighbors=15, normalize_rows=False), y_glob),
                    pert_ct_f1=eval_ct_macro_f1(rl["C_tr"], ct_all[tr_i], rl["C_ref"][mp], ct_q[mp], seed),
                    ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=l_ceil, runtime_sec=rl["runtime"], allow_flip=True, include_sum=False,
                    unsup_q_scores=eval_knn_anomaly_scores(rl["C_tr"], rl["C_new"], n_neighbors=15, normalize_rows=False),
                    shift_vec=rl["shift_vec"],
                ))

                rsa = fit_scarches_scvi(X_lin_m[ref_i], X_lin_m[tr_i], Xq_lin, Xq_l, genes_d, X_ctrl_eval_lin=X_glob_lin, X_held_ev_lin=X_lin_m[ev_i], n_latent=10, max_epochs_ref=80, max_epochs_q=60, seed=seed)
                sa_ceil = eval_ct_macro_f1(rsa["C_tr"], ct_all[tr_i], rsa["C_ev"], ct_all[ev_i], seed)
                rows_t3.append(_score_row(
                    track="Track3_NeuralPCA", dataset=ds_name, scenario=sc_name, frac_pos=fp, seed=seed,
                    method="scArches_SCVI", k_ref=10, k_used=10, y_q=y_q, y_glob=y_glob,
                    C_new=rsa["C_new"], H_raw=rsa["H_raw"], H_ols=rsa["H_ols"], true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([rsa["C_new_ev"], rsa["C_new"]]), y_glob, allow_flip=True, include_sum=False),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(rsa["C_tr"], np.vstack([rsa["C_new_ev"], rsa["C_new"]]), n_neighbors=15, normalize_rows=False), y_glob),
                    pert_ct_f1=eval_ct_macro_f1(rsa["C_tr"], ct_all[tr_i], rsa["C_ref"][mp], ct_q[mp], seed),
                    ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=sa_ceil, runtime_sec=rsa["runtime"], allow_flip=True, include_sum=False,
                    unsup_q_scores=eval_knn_anomaly_scores(rsa["C_tr"], rsa["C_new"], n_neighbors=15, normalize_rows=False),
                    shift_vec=rsa["shift_vec"],
                ))

    if rows_t2:
        pd.DataFrame(rows_t2).to_csv(res_path("benchmark_track3_symphony_gate.csv", base_dir=out_dir, mkdir=True), index=False)
    if rows_t3:
        p3 = res_path("benchmark_track3_neural_embed.csv", base_dir=out_dir, mkdir=True)
        df3 = pd.DataFrame(rows_t3)
        if calgep_only and p3.exists():
            old3 = pd.read_csv(p3)
            old3 = old3[~old3["method"].isin(df3["method"].unique())]
            df3 = pd.concat([old3, df3], ignore_index=True)
        df3.to_csv(p3, index=False)

    # M4: Genuine 3-seed RAW INTEGER UMI Baron Pancreas benchmark for scVI (LDVAE / scArches) vs CalGEP / Symphony
    run_baron_raw_umi_scvi_suite(out_dir, skip_missing_optional=skip_missing_optional, calgep_only=calgep_only)
    print(f"[track3] Saved SymphonyGate={len(rows_t2)}, NeuralEmbed={len(rows_t3)} rows in {time.perf_counter() - t0_all:.1f}s", flush=True)


def run_baron_raw_umi_scvi_suite(out_dir: Path, skip_missing_optional: bool = False, calgep_only: bool = False) -> None:
    """3-seed raw integer UMI benchmark on Baron human1-4 pancreas (zero pseudo-count rounding for scVI models)."""
    has_sym = has_optional_package("symphonypy") and has_optional_package("scanpy")
    has_scvi = has_optional_package("scvi")
    if not (has_sym or has_scvi) and not calgep_only:
        if skip_missing_optional:
            print("[baron_raw_umi] SKIP: optional symphonypy/scvi unavailable")
            return
        raise ImportError("Optional packages 'symphonypy' or 'scvi' required for Baron raw-UMI suite.")

    t0_all = time.perf_counter()
    X_umi_all, X_log_all, genes_all, obs_b = load_baron_donors_raw_umi(min_frac=0.0, sparse_csr=True)
    ct_all_raw = obs_b["cell_type"].astype(str).values
    keep_ct = np.isin(ct_all_raw, ["alpha", "beta", "ductal", "acinar", "delta", "gamma"])
    X_umi = X_umi_all[keep_ct]
    X_log = X_log_all[keep_ct]
    ct_all = ct_all_raw[keep_ct]
    y_all = (ct_all == "acinar").astype(int)
    ctrl_i, pos_i = np.where(y_all == 0)[0], np.where(y_all == 1)[0]
    true_de_full = np.asarray(X_log[pos_i].mean(axis=0) - X_log[ctrl_i].mean(axis=0), dtype=np.float64).ravel()

    kr, nr, ntr, nev, nglob, nq = 10, 3000, 1000, 500, 350, 1200
    rows_b: list[dict] = []
    for seed in (41, 42, 43):
        rng = np.random.default_rng(seed)
        ref_i, tr_i, ev_i, pool_i = _split_4way(ctrl_i, nr, ntr, nev, rng)
        g_mask = ref_gene_mask(X_umi[ref_i], min_frac=0.01)
        genes_d = genes_all[g_mask]
        true_de = true_de_full[g_mask]
        X_umi_m = slice_genes(X_umi, g_mask)
        X_log_m = slice_genes(X_log, g_mask)

        X_ref_l = X_log_m[ref_i].toarray().astype(np.float64)
        C_rr, H_r, _ = build_reference_atlas(X_ref_l, k_ref=kr, seed=seed)
        sk = build_reference_sketch(X_ref_l, H_r, C_ref=C_rr, seed=seed)
        X_tr_l = X_log_m[tr_i].toarray().astype(np.float64)
        X_ev_l = X_log_m[ev_i].toarray().astype(np.float64)
        X_glob_l = X_ev_l[:nglob]
        X_glob_umi = X_umi_m[ev_i[:nglob]]
        C_tr_og = fit_nnls_batch(X_tr_l, H_r)
        ceil_f1 = eval_ct_macro_f1(C_tr_og, ct_all[tr_i], fit_nnls_batch(X_ev_l, H_r), ct_all[ev_i], seed)

        for sc_name, fp, ok_x in [("Unseen_15pct", 0.15, 1), ("Pure_100pct", 1.00, 1)]:
            np_q = int(round(nq * fp))
            nc_q = nq - np_q
            q_idx = np.concatenate([
                rng.choice(pool_i, nc_q, replace=(nc_q > len(pool_i))) if nc_q > 0 else np.array([], int),
                rng.choice(pos_i, np_q, replace=(np_q > len(pos_i))) if np_q > 0 else np.array([], int),
            ])
            Xq_l = X_log_m[q_idx].toarray().astype(np.float64)
            Xq_umi = X_umi_m[q_idx]
            y_q, ct_q = y_all[q_idx], ct_all[q_idx]
            y_glob = np.concatenate([np.zeros(len(X_glob_l), dtype=int), y_q])
            mp = y_q == 0

            t0 = time.perf_counter()
            res_cg = fit_calgep(Xq_l, H_r, ref_sketch=sk, seed=seed)
            t_cg = time.perf_counter() - t0
            k_cg = int(res_cg["k_new"])
            gm = "seminmf_joint" if (k_cg > 0 and np.any(res_cg["H_new"] < 0)) else "nnls_joint"
            rows_b.append(_score_row(
                track="Track3_RawUMI_Baron", dataset="Baron_RawUMI_Acinar", scenario=sc_name, frac_pos=fp, seed=seed,
                method="CalGEP_v5", k_ref=kr, k_used=k_cg, y_q=y_q, y_glob=y_glob,
                C_new=res_cg["C_new"], H_raw=res_cg["H_new"], H_ols=res_cg["H_signed"], true_de=true_de,
                glob_prauc=global_prauc_against_heldout_ctrl(X_glob_l, y_q, H_r, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]),
                unsup_glob_prauc=eval_unsupervised_anomaly_prauc(global_unsup_scores_against_heldout_ctrl(X_glob_l, H_r, res_cg["H_new"], res_cg["C_new"], gm, mu_ref=res_cg["mu_ref"]), y_glob) if k_cg > 0 else float(y_glob.mean()),
                pert_ct_f1=eval_ct_macro_f1(C_tr_og, ct_all[tr_i], res_cg["C_ref"][mp], ct_q[mp], seed) if np.any(mp) else float("nan"),
                ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=ceil_f1, runtime_sec=t_cg, allow_flip=False,
            ))

            if has_sym and not calgep_only:
                rs = fit_symphony_ref(X_ref_l, ct_all[ref_i], X_tr_l, Xq_l, genes_d, y_q=y_q, X_ctrl_eval_log=X_glob_l, X_held_ev_log=X_ev_l, n_comps=20, k_extra=ok_x, seed=seed)
                sc_ceil = eval_ct_macro_f1(rs["C_tr"], ct_all[tr_i], rs["C_ev"], ct_all[ev_i], seed)
                rows_b.append(_score_row(
                    track="Track3_RawUMI_Baron", dataset="Baron_RawUMI_Acinar", scenario=sc_name, frac_pos=fp, seed=seed,
                    method="Symphony_20PC", k_ref=20, k_used=ok_x, y_q=y_q, y_glob=y_glob,
                    C_new=rs["C_new"], H_raw=rs["H_raw"], H_ols=rs["H_ols"], true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([rs["C_new_ev"], rs["C_new"]]), y_glob, allow_flip=True, include_sum=True),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(np.linalg.norm(np.vstack([rs["C_new_ev"], rs["C_new"]]), axis=1), y_glob),
                    pert_ct_f1=eval_ct_macro_f1(rs["C_tr"], ct_all[tr_i], rs["C_ref"][mp], ct_q[mp], seed) if np.any(mp) else float("nan"),
                    ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=sc_ceil, runtime_sec=rs["runtime"], allow_flip=True,
                ))

            if has_scvi and not calgep_only:
                # Genuine raw integer UMI counts directly fed into LinearSCVI and scArches-SCVI (sequential on single GPU)
                rl = fit_ldvae_scvi(X_umi_m[ref_i], X_umi_m[tr_i], Xq_umi, Xq_l, genes_d, X_ctrl_eval_lin=X_glob_umi, X_held_ev_lin=X_umi_m[ev_i], n_latent=kr + ok_x, max_epochs=120, seed=seed)
                l_ceil = eval_ct_macro_f1(rl["C_tr"], ct_all[tr_i], rl["C_ev"], ct_all[ev_i], seed)
                rows_b.append(_score_row(
                    track="Track3_RawUMI_Baron", dataset="Baron_RawUMI_Acinar", scenario=sc_name, frac_pos=fp, seed=seed,
                    method="LDVAE_LinearSCVI_RawUMI", k_ref=kr + ok_x, k_used=kr + ok_x, y_q=y_q, y_glob=y_glob,
                    C_new=rl["C_new"], H_raw=rl["H_raw"], H_ols=rl["H_ols"], true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([rl["C_new_ev"], rl["C_new"]]), y_glob, allow_flip=True, include_sum=False),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(rl["C_tr"], np.vstack([rl["C_new_ev"], rl["C_new"]]), n_neighbors=15, normalize_rows=False), y_glob),
                    pert_ct_f1=eval_ct_macro_f1(rl["C_tr"], ct_all[tr_i], rl["C_ref"][mp], ct_q[mp], seed) if np.any(mp) else float("nan"),
                    ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=l_ceil, runtime_sec=rl["runtime"], allow_flip=True, include_sum=False,
                    unsup_q_scores=eval_knn_anomaly_scores(rl["C_tr"], rl["C_new"], n_neighbors=15, normalize_rows=False),
                    shift_vec=rl["shift_vec"],
                ))

                rsa = fit_scarches_scvi(X_umi_m[ref_i], X_umi_m[tr_i], Xq_umi, Xq_l, genes_d, X_ctrl_eval_lin=X_glob_umi, X_held_ev_lin=X_umi_m[ev_i], n_latent=10, max_epochs_ref=120, max_epochs_q=80, seed=seed)
                sa_ceil = eval_ct_macro_f1(rsa["C_tr"], ct_all[tr_i], rsa["C_ev"], ct_all[ev_i], seed)
                rows_b.append(_score_row(
                    track="Track3_RawUMI_Baron", dataset="Baron_RawUMI_Acinar", scenario=sc_name, frac_pos=fp, seed=seed,
                    method="scArches_SCVI_RawUMI", k_ref=10, k_used=10, y_q=y_q, y_glob=y_glob,
                    C_new=rsa["C_new"], H_raw=rsa["H_raw"], H_ols=rsa["H_ols"], true_de=true_de,
                    glob_prauc=eval_prauc(np.vstack([rsa["C_new_ev"], rsa["C_new"]]), y_glob, allow_flip=True, include_sum=False),
                    unsup_glob_prauc=eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(rsa["C_tr"], np.vstack([rsa["C_new_ev"], rsa["C_new"]]), n_neighbors=15, normalize_rows=False), y_glob),
                    pert_ct_f1=eval_ct_macro_f1(rsa["C_tr"], ct_all[tr_i], rsa["C_ref"][mp], ct_q[mp], seed) if np.any(mp) else float("nan"),
                    ctrl_ceiling_f1=ceil_f1, method_ceiling_f1=sa_ceil, runtime_sec=rsa["runtime"], allow_flip=True, include_sum=False,
                    unsup_q_scores=eval_knn_anomaly_scores(rsa["C_tr"], rsa["C_new"], n_neighbors=15, normalize_rows=False),
                    shift_vec=rsa["shift_vec"],
                ))
        print(f"  [baron_raw_umi] seed={seed} complete", flush=True)

    p_b = res_path("baron_raw_umi_scvi_benchmark.csv", base_dir=out_dir, mkdir=True)
    pd.DataFrame(rows_b).to_csv(p_b, index=False)
    print(f"[baron_raw_umi] Saved {len(rows_b)} rows in {time.perf_counter() - t0_all:.1f}s", flush=True)


def run_official_packages_suite(out_dir: Path, skip_missing_optional: bool = False, calgep_only: bool = False) -> None:
    if not calgep_only and not (has_optional_package("cnmf") and has_optional_package("starcat")):
        msg = "Optional packages 'cnmf' and 'starcat' are not both installed."
        if skip_missing_optional:
            print(f"[official] SKIP: {msg}")
            return
        raise ImportError(f"{msg} Install with: pip install -e .[bench]")

    if not calgep_only:
        import starcat

    t0_all = time.perf_counter()
    cnmf_workers = _default_workers(cap=8)

    def _bench_ds(dataset_name, path, cond_col, pos_val, ct_col, k_ref, n_ref, n_held, n_q, scenarios, seed=42):
        X_log_all, X_lin_all, genes_all, obs = load_h5ad_filtered(path, min_frac=0.0, sparse_csr=True)
        if dataset_name == "Papalexi_ECCITE":
            tgt = obs[cond_col].astype(str).values
            keep = (tgt == "NT") | np.isin(tgt, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"])
            X_log_all, X_lin_all, obs = X_log_all[keep], X_lin_all[keep], obs.iloc[keep].copy()
            y_all = np.isin(obs[cond_col].astype(str).values, ["IFNGR1", "IFNGR2", "JAK2", "STAT1", "IRF1"]).astype(int)
        else:
            y_all = (obs[cond_col].astype(str).values == pos_val).astype(int)
        ct_all = obs[ct_col].astype(str).values
        ctrl_i, pos_i = np.where(y_all == 0)[0], np.where(y_all == 1)[0]

        rng = np.random.default_rng(seed)
        perm_c = rng.permutation(ctrl_i)
        ref_i, held_i, pool_i = perm_c[:n_ref], perm_c[n_ref : n_ref + n_held], perm_c[n_ref + n_held :]

        g_mask = ref_gene_mask(X_log_all[ref_i], min_frac=0.01)
        genes = genes_all[g_mask]
        X_log = slice_genes(X_log_all, g_mask)
        X_lin = slice_genes(X_lin_all, g_mask)
        true_de = np.asarray(X_log[pos_i].mean(axis=0) - X_log[ctrl_i].mean(axis=0)).ravel()

        _, H_ref_og, _ = build_reference_atlas(X_log[ref_i].toarray().astype(np.float64), k_ref=k_ref, seed=seed)
        sk = build_reference_sketch(X_log[ref_i], H_ref_og, seed=seed)
        C_held_og = fit_nnls_batch(X_log[held_i].toarray().astype(np.float64), H_ref_og)
        ct_held = ct_all[held_i]

        rows = []
        tmpdir_sc = tempfile.mkdtemp(prefix="calgep_starcat_")
        try:
            sc_model, C_held_sc, H_ref_cnmf_tpm = None, None, None
            if not calgep_only:
                _, _, H_ref_cnmf_tpm, _ = run_official_cnmf(X_lin[ref_i], genes, k_ref, n_iter=20, density_threshold=0.2, seed=seed, n_workers=cnmf_workers)
                ref_df = pd.DataFrame(H_ref_cnmf_tpm, index=[f"GEP_{i+1}" for i in range(k_ref)], columns=genes)
                ref_tsv = str(Path(tmpdir_sc) / "ref_spectra.tsv")
                ref_df.to_csv(ref_tsv, sep="\t")
                sc_model = starcat.starCAT(reference=ref_tsv, cachedir=tmpdir_sc)
                C_held_sc_df, _ = sc_model.fit_transform(
                    ad.AnnData(X=sparse.csr_matrix(X_lin[held_i]), obs=pd.DataFrame(index=[f"h_{i}" for i in range(n_held)]), var=pd.DataFrame(index=genes)),
                    return_unnormalized=True,
                )
                C_held_sc = C_held_sc_df.values.astype(np.float64)

            for sc_name, frac_pos, oracle_extra in scenarios:
                n_pos_q = int(round(n_q * frac_pos))
                n_ctrl_q = n_q - n_pos_q
                q_i = np.concatenate([
                    rng.choice(pool_i, size=n_ctrl_q, replace=(n_ctrl_q > len(pool_i))) if n_ctrl_q > 0 else np.array([], int),
                    rng.choice(pos_i, size=n_pos_q, replace=(n_pos_q > len(pos_i))) if n_pos_q > 0 else np.array([], int),
                ])
                Xq_log, Xq_lin, y_q, ct_q = X_log[q_i].toarray().astype(np.float64), X_lin[q_i], y_all[q_i], ct_all[q_i]
                mask_eval = (y_q == 1) if n_pos_q > 0 else (y_q == 0)

                t0 = time.perf_counter()
                res_cg = fit_calgep(Xq_log, H_ref_og, ref_sketch=sk, seed=seed)
                t_cg = time.perf_counter() - t0
                k_cg = int(res_cg["k_new"])
                f1_cg = eval_ct_macro_f1(C_held_og, ct_held, res_cg["C_ref"][mask_eval], ct_q[mask_eval], seed)
                rows.append({
                    "dataset": dataset_name, "scenario": sc_name, "frac_pos": frac_pos, "method": "CalGEP_v5",
                    "k_ref": k_ref, "k_detected": k_cg, "null_fp": int(frac_pos == 0.0 and k_cg > 0),
                    "pert_prauc": eval_prauc(res_cg["C_new"], y_q, include_sum=True) if k_cg > 0 else (0.0 if n_pos_q > 0 else float("nan")),
                    "unsup_pert_prauc": eval_unsupervised_anomaly_prauc(res_cg["novelty_score"], y_q) if (k_cg > 0 and y_q.min() < y_q.max()) else (float(y_q.mean()) if y_q.min() < y_q.max() else float("nan")),
                    "signed_gene_r": eval_weighted_signed_r(res_cg["C_new"], res_cg["H_signed"], true_de) if k_cg > 0 else 0.0,
                    "abs_gene_r": eval_signed_r(res_cg["H_signed"], true_de), "ref_coord_cos": 1.0,
                    "pert_ct_f1": f1_cg, "runtime_sec": t_cg,
                })

                if not calgep_only:
                    t0 = time.perf_counter()
                    C_sc_df, _ = sc_model.fit_transform(
                        ad.AnnData(X=sparse.csr_matrix(Xq_lin), obs=pd.DataFrame(index=[f"q_{i}" for i in range(n_q)]), var=pd.DataFrame(index=genes)),
                        return_unnormalized=True,
                    )
                    t_sc = time.perf_counter() - t0
                    f1_sc = eval_ct_macro_f1(C_held_sc, ct_held, C_sc_df.values.astype(np.float64)[mask_eval], ct_q[mask_eval], seed)
                    rows.append({
                        "dataset": dataset_name, "scenario": sc_name, "frac_pos": frac_pos, "method": "starCAT_official",
                        "k_ref": k_ref, "k_detected": 0, "null_fp": 0,
                        "pert_prauc": float(y_q.mean()) if (n_pos_q > 0 and n_q - n_pos_q > 0) else float("nan"),
                        "unsup_pert_prauc": float(y_q.mean()) if (n_pos_q > 0 and n_q - n_pos_q > 0) else float("nan"),
                        "signed_gene_r": 0.0, "ref_coord_cos": 1.0, "pert_ct_f1": f1_sc, "runtime_sec": t_sc,
                    })

                    cnmf_res, k_best, _, t_cnmf = run_official_cnmf(Xq_lin, genes, [k_ref, k_ref + 1, k_ref + 2], n_iter=20, density_threshold=0.2, seed=seed, n_workers=cnmf_workers)
                    for lbl, kk, k_ext in [("cNMF_official_auto", k_best, max(0, k_best - k_ref)), ("cNMF_official_oracle", k_ref + oracle_extra, oracle_extra)]:
                        U_c, H_sc_c, H_tpm_c = cnmf_res[kk]
                        U_c_use = U_c if np.linalg.norm(U_c) > 1e-8 else fit_nnls_batch(Xq_lin.astype(np.float64), H_tpm_c)
                        U_held_c = fit_nnls_batch(X_lin[held_i].toarray().astype(np.float64) if sparse.issparse(X_lin) else np.asarray(X_lin[held_i], dtype=np.float64), H_tpm_c)
                        unsup_cnmf = eval_unsupervised_anomaly_prauc(eval_knn_anomaly_scores(U_held_c, U_c_use, n_neighbors=15, normalize_rows=True), y_q) if y_q.min() < y_q.max() else float("nan")
                        rows.append({
                            "dataset": dataset_name, "scenario": sc_name, "frac_pos": frac_pos, "method": lbl,
                            "k_ref": k_ref, "k_detected": k_ext, "null_fp": int(frac_pos == 0.0 and k_ext > 0 and "auto" in lbl),
                            "pert_prauc": eval_prauc(U_c_use, y_q, include_sum=False), "unsup_pert_prauc": unsup_cnmf, "signed_gene_r": eval_signed_r(H_sc_c, true_de),
                            "ref_coord_cos": mean_matched_cosine(H_ref_cnmf_tpm, H_tpm_c), "pert_ct_f1": float("nan"), "runtime_sec": t_cnmf,
                        })
        finally:
            shutil.rmtree(tmpdir_sc, ignore_errors=True)
        return rows

    all_rows = []
    all_rows.extend(_bench_ds("Kang_PBMC", DATA_RAW_DIR / "kang_pbmc.h5ad", "condition", "stimulated", "cell_type", 7, 3000, 1500, 1500, [("Null_Matched", 0.0, 0), ("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 2), ("Pure_100pct", 1.0, 2)]))
    all_rows.extend(_bench_ds("Papalexi_ECCITE", DATA_RAW_DIR / "papalexi_eccite.h5ad", "gene_target", "IFNGR_KO", "phase", 6, 1000, 550, 800, [("Null_Matched", 0.0, 0), ("Rare_5pct", 0.05, 1), ("Mixed_50pct", 0.50, 1), ("Pure_100pct", 1.0, 1)]))
    p_off = res_path("benchmark_official_packages.csv", base_dir=out_dir, mkdir=True)
    df_off = pd.DataFrame(all_rows)
    if calgep_only and p_off.exists():
        old_off = pd.read_csv(p_off)
        old_off = old_off[~old_off["method"].isin(df_off["method"].unique())]
        df_off = pd.concat([old_off, df_off], ignore_index=True)
    df_off.to_csv(p_off, index=False)
    print(f"[official] Saved {len(df_off)} rows in {time.perf_counter() - t0_all:.1f}s", flush=True)


def _haber_worker(args: tuple[str, str, str, tuple[str, float], int, int, int, int]) -> list[dict]:
    ds_lbl, fn, pos_c, sc_20, n_ref, n_q, soff, seed = args
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    X_all, _, obs = load_h5ad_filtered(DATA_RAW_DIR / fn, min_frac=0.0, sparse_csr=True, return_linear=False, dtype=np.float64)
    cond = obs["condition"].astype(str).values
    gt_diff_full = np.asarray(X_all[cond == pos_c].mean(axis=0) - X_all[cond == "Control"].mean(axis=0)).ravel()
    ctrl_i, pos_i = np.where(cond == "Control")[0], np.where(cond == pos_c)[0]
    rng = np.random.default_rng(soff + seed)
    perm_c = rng.permutation(ctrl_i)
    g_mask = ref_gene_mask(X_all[perm_c[:n_ref]], min_frac=0.01)
    gt_diff = gt_diff_full[g_mask]
    X_ref_h = slice_genes(X_all[perm_c[:n_ref]], g_mask, to_dense_f64=True)
    C_rr, H_r, _ = build_reference_atlas(X_ref_h, k_ref=10, seed=seed)
    sk = build_reference_sketch(X_ref_h, H_r, C_ref=C_rr, seed=seed)
    held_c = perm_c[n_ref:]
    rows = []
    for sc_name, fp in [("Null_Control", 0.0), sc_20, ("Mixed_50pct", 0.50), ("Pure_100pct", 1.00)]:
        np_q = int(round(n_q * fp))
        nc_q = n_q - np_q
        q_i = np.concatenate([
            rng.choice(held_c, nc_q, replace=False) if nc_q > 0 else np.array([], int),
            rng.choice(pos_i, np_q, replace=False) if np_q > 0 else np.array([], int),
        ])
        Xq, yq = slice_genes(X_all[q_i], g_mask, to_dense_f64=True), (cond[q_i] == pos_c).astype(int)
        for m_name, fn_m in [
            ("Closed-NNLS", lambda: {"k_new": 0, "C_ref": fit_nnls_batch(Xq, H_r), "C_new": np.zeros((len(q_i), 0)), "H_new": np.zeros((0, Xq.shape[1])), "H_signed": np.zeros((0, Xq.shape[1]))}),
            ("2Step-ResNMF(k=2)", lambda: (lambda d: {"k_new": 2, "C_ref": d["C_ref"], "C_new": d["C_new"], "H_new": d["H_raw"], "H_signed": d["H_ols"]})(fit_2step_resnmf(Xq, H_r, 2, seed=seed))),
            ("Joint-MU-NMF(k=4)", lambda: (lambda d: {"k_new": 4, "C_ref": d["C_ref"], "C_new": d["C_new"], "H_new": d["H_raw"], "H_signed": d["H_ols"]})(fit_joint_mu_nmf(Xq, H_r, 4, 120, seed=seed))),
            ("CalGEP_v5", lambda: fit_calgep(Xq, H_r, ref_sketch=sk, seed=seed)),
        ]:
            res = fn_m()
            kp, Cn, Hn = int(res["k_new"]), res["C_new"], res["H_new"]
            if yq.min() < yq.max():
                sc_inv = compute_novelty_score(Cn, Hn) if kp > 0 else np.zeros(len(yq))
                ta = float(roc_auc_score(yq, sc_inv)) if kp > 0 else 0.5
                tp = float(average_precision_score(yq, sc_inv)) if kp > 0 else float(yq.mean())
            else:
                ta = tp = float("nan")
            sr = corr_signed(Cn.mean(0) @ res["H_signed"], gt_diff) if (kp > 0 and fp > 0 and np.std(res["H_signed"]) > 1e-12) else (0.0 if fp > 0 else float("nan"))
            rows.append({
                "dataset": ds_lbl, "scenario": sc_name, "frac_pos": fp, "seed": seed, "method": m_name,
                "k_pred": kp, "null_fp": int(fp == 0.0 and kp > 0), "tot_auroc": ta, "tot_prauc": tp, "signed_r": sr,
                "batch_collinearity_warning": True,
            })
    return rows


def run_haber_supp_suite(out_dir: Path) -> None:
    """Supplementary blind validation on Haber 2017 Salmonella / H.poly (parallelized across 6 workers)."""
    t0 = time.perf_counter()
    jobs = [
        (ds_lbl, fn, pos_c, sc_20, n_ref, n_q, soff, seed)
        for ds_lbl, fn, pos_c, sc_20, n_ref, n_q, soff in [
            ("Haber2017_Salmonella", "haber_salmonella.h5ad", "Salmonella", ("Rare_5pct", 0.05), 1700, 1000, 200),
            ("Haber2017_Hpoly_Blind", "haber_hpoly.h5ad", "Hpoly.Day10", ("Mixed_20pct", 0.20), 1700, 1000, 600),
        ]
        for seed in (0, 1, 2)
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(6, _default_workers(6))) as pool:
        for res_rows in pool.map(_haber_worker, jobs):
            rows.extend(res_rows)
    pd.DataFrame(rows).to_csv(res_path("supplementary_haber_blind.csv", base_dir=out_dir, mkdir=True), index=False)
    print(f"[haber_supp] Saved {len(rows)} rows in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-track fair baseline suite, official packages, and Haber blind validation.")
    parser.add_argument("--suite", choices=["all", "track1", "track2", "track3", "symphony_only", "track23", "official", "haber_supp"], default="all")
    parser.add_argument("--skip-missing-optional", action="store_true")
    parser.add_argument("--calgep-only", action="store_true", help="Refresh only CalGEP and RefCal-Gate plug-in rows, reusing existing external baseline CSV rows.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "all":
        run_track12_unified_suite(args.out_dir, run_t1=True, run_t2=True, calgep_only=args.calgep_only)
        run_track3_neural_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional, calgep_only=args.calgep_only)
        run_official_packages_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional, calgep_only=args.calgep_only)
        run_haber_supp_suite(args.out_dir)
    elif args.suite == "track1":
        run_track12_unified_suite(args.out_dir, run_t1=True, run_t2=False, calgep_only=args.calgep_only)
    elif args.suite == "track2":
        run_track12_unified_suite(args.out_dir, run_t1=False, run_t2=True, calgep_only=args.calgep_only)
    elif args.suite == "track3":
        run_track3_neural_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional, calgep_only=args.calgep_only)
    elif args.suite == "symphony_only":
        has_sym = has_optional_package("symphonypy") and has_optional_package("scanpy")
        rows_sym: list[dict] = []
        sym_jobs = [
            ("Kang2018_PBMC", 41, has_sym),
            ("Kang2018_PBMC", 42, has_sym),
            ("Papalexi_ECCITE", 41, has_sym),
            ("Papalexi_ECCITE", 42, has_sym),
        ]
        with ProcessPoolExecutor(max_workers=min(4, _default_workers(4))) as pool:
            for res_rows in pool.map(_run_symphony_gate_worker, sym_jobs):
                rows_sym.extend(res_rows)
        pd.DataFrame(rows_sym).to_csv(res_path("benchmark_track3_symphony_gate.csv", base_dir=args.out_dir, mkdir=True), index=False)
        print(f"[symphony_only] Saved {len(rows_sym)} rows cleanly.", flush=True)
    elif args.suite == "track23":
        run_track12_unified_suite(args.out_dir, run_t1=False, run_t2=True, calgep_only=args.calgep_only)
        run_track3_neural_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional, calgep_only=args.calgep_only)
    elif args.suite == "official":
        run_official_packages_suite(args.out_dir, skip_missing_optional=args.skip_missing_optional, calgep_only=args.calgep_only)
    elif args.suite == "haber_supp":
        run_haber_supp_suite(args.out_dir)


if __name__ == "__main__":
    main()
