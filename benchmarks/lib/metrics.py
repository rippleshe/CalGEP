"""Unified evaluation metrics, OLS readouts, cell-type transfer, and pathway enrichment utilities."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from scipy.stats import hypergeom, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from calgep import compute_novelty_score, fit_nnls_batch


def safe_ols(C: np.ndarray, Y: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Compute ordinary least-squares coefficients with automatic ridge fallback."""
    C_clean = np.nan_to_num(np.asarray(C, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Y_clean = np.nan_to_num(np.asarray(Y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if C_clean.shape[1] == 0:
        return np.zeros((0, Y_clean.shape[1]), dtype=np.float64)
    try:
        return np.linalg.lstsq(C_clean, Y_clean, rcond=None)[0]
    except np.linalg.LinAlgError:
        gram = C_clean.T @ C_clean + ridge * np.eye(C_clean.shape[1])
        return np.linalg.solve(gram, C_clean.T @ Y_clean)


def corr_signed(a: np.ndarray, b: np.ndarray) -> float:
    """Compute true signed Pearson correlation in [-1, 1] with degeneracy guard (no abs)."""
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    if a_arr.size < 2 or np.std(a_arr) < 1e-12 or np.std(b_arr) < 1e-12:
        return 0.0
    val = float(np.corrcoef(a_arr, b_arr)[0, 1])
    return val if np.isfinite(val) else 0.0


def corr_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Compute absolute Pearson correlation with degeneracy guard (kept for legacy traceability)."""
    return abs(corr_signed(a, b))


def novelty_norm_scores(U: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Mixing-invariant per-cell novel signal norm ||(U W)_{i,:}||_2 (canonical M1 score)."""
    return compute_novelty_score(U, W)


def count_marker_hits(top_genes: Any, markers: set[str] | None) -> float:
    """Count overlap with canonical marker genes case-insensitively."""
    if markers is None:
        return float("nan")
    markers_up = {str(g).upper() for g in markers}
    return float(sum(1 for g in top_genes if str(g).upper() in markers_up))


def eval_positive_gene_metrics(
    H_mat: np.ndarray,
    true_de: np.ndarray,
    allow_flip: bool = False,
) -> tuple[float, float, float]:
    """Compute (Pos-DE Cosine, Top-50 Jaccard, Top-100 Jaccard) on non-negative activation weights."""
    if H_mat.shape[0] == 0:
        return 0.0, 0.0, 0.0
    pos_gt = np.maximum(true_de, 0.0)
    pos_gt_norm = np.linalg.norm(pos_gt) + 1e-12
    top50_gt = set(np.argsort(-true_de)[:50])
    top100_gt = set(np.argsort(-true_de)[:100])

    best_cos, best_j50, best_j100 = 0.0, 0.0, 0.0
    signs = [1.0, -1.0] if allow_flip else [1.0]
    for j in range(H_mat.shape[0]):
        for sgn in signs:
            v = np.maximum(sgn * H_mat[j], 0.0)
            vn = np.linalg.norm(v)
            if vn > 1e-12:
                cos = float((v @ pos_gt) / (vn * pos_gt_norm))
                best_cos = max(best_cos, cos)
                t50 = set(np.argsort(-v)[:50])
                t100 = set(np.argsort(-v)[:100])
                best_j50 = max(best_j50, len(t50 & top50_gt) / len(t50 | top50_gt))
                best_j100 = max(best_j100, len(t100 & top100_gt) / len(t100 | top100_gt))
    return best_cos, best_j50, best_j100


def eval_signed_r(H_mat: np.ndarray, true_de: np.ndarray) -> float:
    """Compute maximum absolute Pearson correlation across individual components (legacy diagnostic)."""
    if H_mat.shape[0] == 0:
        return 0.0
    return max((corr_abs(H_mat[j], true_de) for j in range(H_mat.shape[0])), default=0.0)


def eval_weighted_signed_r(
    C_mat: np.ndarray,
    H_mat: np.ndarray,
    true_de: np.ndarray,
    *,
    shift_vec: np.ndarray | None = None,
) -> float:
    """Compute TRUE signed Pearson correlation r(bar{u}^T W_pm, true_de) without abs() or test-label flipping.

    Because (u B^{-1}) (B W_pm) = u W_pm, the aggregate mean readout bar{u}^T W_pm = (1/N) 1^T (U W_pm)
    is strictly invariant to component sign flips and arbitrary invertible basis mixings while preserving
    true biological direction (positive r only when predicted direction matches true_de).
    """
    if H_mat.shape[0] == 0:
        return 0.0
    if shift_vec is not None:
        sv = np.asarray(shift_vec, dtype=np.float64).ravel()
        if sv.shape[0] != H_mat.shape[0]:
            return 0.0
        agg = sv @ H_mat
    else:
        if C_mat.shape[1] != H_mat.shape[0]:
            return 0.0
        agg = C_mat.mean(axis=0) @ H_mat
    return corr_signed(agg, true_de)


def eval_weighted_abs_r(
    C_mat: np.ndarray,
    H_mat: np.ndarray,
    true_de: np.ndarray,
    *,
    shift_vec: np.ndarray | None = None,
) -> float:
    """Absolute value of aggregate Pearson correlation (traceability companion to eval_weighted_signed_r)."""
    return abs(eval_weighted_signed_r(C_mat, H_mat, true_de, shift_vec=shift_vec))


def eval_centered_ols_with_shift(
    Z_tr: np.ndarray,
    Z_q: np.ndarray,
    Xq_log: np.ndarray,
    ridge: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit within-query centered OLS (explicit intercept removed) paired with unsupervised reference-to-query shift."""
    Z_tr_arr = np.asarray(Z_tr, dtype=np.float64)
    Z_q_arr = np.asarray(Z_q, dtype=np.float64)
    X_arr = np.asarray(Xq_log, dtype=np.float64)
    Z_c = Z_q_arr - Z_q_arr.mean(axis=0, keepdims=True)
    X_c = X_arr - X_arr.mean(axis=0, keepdims=True)
    H_ols_centered = safe_ols(Z_c, X_c, ridge=ridge)
    shift_vec = (Z_q_arr.mean(axis=0) - Z_tr_arr.mean(axis=0))[None, :]
    return H_ols_centered, shift_vec


def eval_knn_anomaly_scores(
    Z_ref_ctrl: np.ndarray,
    Z_eval: np.ndarray,
    n_neighbors: int = 15,
    normalize_rows: bool = False,
) -> np.ndarray:
    """Compute unsupervised cell anomaly scores as mean Euclidean distance to k nearest healthy reference cells."""
    R = np.asarray(Z_ref_ctrl, dtype=np.float64)
    Q = np.asarray(Z_eval, dtype=np.float64)
    if R.shape[0] == 0 or Q.shape[0] == 0 or R.shape[1] == 0:
        return np.zeros(Q.shape[0], dtype=np.float64)
    if normalize_rows:
        if np.any(R < 0.0) or np.any(Q < 0.0):
            R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
            Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
        else:
            R = R / (R.sum(axis=1, keepdims=True) + 1e-12)
            Q = Q / (Q.sum(axis=1, keepdims=True) + 1e-12)
    k = max(1, min(int(n_neighbors), R.shape[0]))
    q_sq = np.sum(Q * Q, axis=1, keepdims=True)
    r_sq = np.sum(R * R, axis=1, keepdims=True).T
    d2 = np.maximum(q_sq + r_sq - 2.0 * (Q @ R.T), 0.0)
    part = np.partition(d2, kth=k - 1, axis=1)[:, :k]
    return np.sqrt(part).mean(axis=1)


def eval_unsupervised_anomaly_prauc(scores: np.ndarray, y: np.ndarray) -> float:
    """Compute PR-AUC directly from a pre-computed 1D unsupervised score (no label-guided column selection)."""
    if y.min() == y.max():
        return float("nan")
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if s.size == 0 or np.allclose(s, s[0]):
        return float(y.mean())
    return float(average_precision_score(y, s))


def eval_prauc(
    U: np.ndarray,
    y: np.ndarray,
    allow_flip: bool = False,
    include_sum: bool = True,
) -> float:
    """Compute best per-component (or total energy sum) PR-AUC against binary perturbation labels."""
    if y.min() == y.max():
        return float("nan")
    if U.shape[1] == 0:
        return float(y.mean())
    best_ap = 0.0
    for j in range(U.shape[1]):
        best_ap = max(best_ap, float(average_precision_score(y, U[:, j])))
        if allow_flip:
            best_ap = max(best_ap, float(average_precision_score(y, -U[:, j])))
    if include_sum:
        agg = np.linalg.norm(U, axis=1) if allow_flip else U.sum(axis=1)
        best_ap = max(best_ap, float(average_precision_score(y, agg)))
    return best_ap


def eval_ct_transfer(
    C_tr: np.ndarray,
    ct_tr: np.ndarray,
    C_te: np.ndarray,
    ct_te: np.ndarray,
    seed: int = 42,
) -> tuple[float, float]:
    """Fit normalized logistic regression on reference usages/embeddings and evaluate (accuracy, macro_f1)."""
    if C_te.shape[0] == 0 or C_tr.shape[1] == 0:
        return float("nan"), float("nan")
    if np.any(C_tr < 0.0) or np.any(C_te < 0.0):
        X_tr = C_tr / (np.linalg.norm(C_tr, axis=1, keepdims=True) + 1e-12)
        X_te = C_te / (np.linalg.norm(C_te, axis=1, keepdims=True) + 1e-12)
    else:
        X_tr = C_tr / (C_tr.sum(axis=1, keepdims=True) + 1e-12)
        X_te = C_te / (C_te.sum(axis=1, keepdims=True) + 1e-12)
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(X_tr, ct_tr)
    pred = clf.predict(X_te)
    acc = float((pred == ct_te).mean())
    f1 = float(f1_score(ct_te, pred, average="macro"))
    return acc, f1


def eval_ct_macro_f1(
    C_tr: np.ndarray,
    ct_tr: np.ndarray,
    C_te: np.ndarray,
    ct_te: np.ndarray,
    seed: int = 42,
) -> float:
    """Return reference cell-type macro-F1 transferred from healthy reference coordinates."""
    _, f1 = eval_ct_transfer(C_tr, ct_tr, C_te, ct_te, seed=seed)
    return f1


def _project_semi_nnls_ctrl(
    X_ctrl_eval: np.ndarray,
    H_ref: np.ndarray,
    H_new_basis: np.ndarray,
    mu_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Project held-out controls onto joint [H_ref; H_new] with C >= 0 via exact QR/SVD reduction (zero jitter)."""
    H_all = np.vstack([H_ref, H_new_basis]).astype(np.float64)
    X_arr = np.asarray(X_ctrl_eval, dtype=np.float64)
    if mu_ref is not None:
        mu = np.asarray(mu_ref, dtype=np.float64).ravel()
        X_use = X_arr - mu[None, :]
    else:
        X_use = X_arr
    n, g = X_use.shape
    k = H_all.shape[0]
    C_ctrl = np.zeros((n, k), dtype=np.float64)
    use_svd = k > g
    if not use_svd:
        Q, R = np.linalg.qr(H_all.T, mode="reduced")
        diag_abs = np.abs(np.diag(R))
        max_diag = float(np.max(diag_abs)) if diag_abs.size > 0 else 0.0
        if max_diag <= 1e-15:
            return C_ctrl[:, H_ref.shape[0]:]
        if float(np.min(diag_abs)) <= 1e-12 * max_diag:
            use_svd = True
    if not use_svd:
        Z = X_use @ Q
        for i in range(n):
            C_ctrl[i], _ = nnls(R, Z[i])
        return C_ctrl[:, H_ref.shape[0]:]
    V_s, s_vals, Ut_s = np.linalg.svd(H_all.T, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if s_max <= 1e-15:
        return C_ctrl[:, H_ref.shape[0]:]
    keep = s_vals > 1e-12 * s_max
    Z = X_use @ V_s[:, keep]
    A_r = s_vals[keep, None] * Ut_s[keep, :]
    for i in range(n):
        C_ctrl[i], _ = nnls(A_r, Z[i])
    return C_ctrl[:, H_ref.shape[0]:]


def global_prauc_against_heldout_ctrl(
    X_ctrl_eval: np.ndarray,
    y_q: np.ndarray,
    H_ref: np.ndarray,
    H_new_basis: np.ndarray,
    U_q: np.ndarray,
    mode: str = "nnls_joint",
    mu_ref: np.ndarray | None = None,
) -> float:
    """Concatenate held-out healthy control cells (y=0) with query cells for Pure-100% PR-AUC."""
    if U_q.shape[1] == 0 or H_new_basis.shape[0] == 0:
        return float("nan")
    y_comb = np.concatenate([np.zeros(X_ctrl_eval.shape[0], dtype=int), y_q])
    if mode == "seminmf_joint":
        U_ctrl = _project_semi_nnls_ctrl(X_ctrl_eval, H_ref, H_new_basis, mu_ref=mu_ref)
        return eval_prauc(np.vstack([U_ctrl, U_q]), y_comb, allow_flip=False, include_sum=True)
    if mode == "nnls_joint":
        H_all = np.vstack([H_ref, H_new_basis])
        U_ctrl = fit_nnls_batch(X_ctrl_eval, H_all)[:, H_ref.shape[0]:]
        return eval_prauc(np.vstack([U_ctrl, U_q]), y_comb, allow_flip=False, include_sum=True)
    if mode == "svd_proj":
        C_c0 = fit_nnls_batch(X_ctrl_eval, H_ref)
        R_c = X_ctrl_eval - C_c0 @ H_ref
        if mu_ref is not None:
            R_c = R_c - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
        U_ctrl = R_c @ H_new_basis.T
        return eval_prauc(np.vstack([U_ctrl, U_q]), y_comb, allow_flip=True, include_sum=True)
    if mode == "nnls_full":
        U_ctrl = fit_nnls_batch(X_ctrl_eval, H_new_basis)
        return eval_prauc(np.vstack([U_ctrl, U_q]), y_comb, allow_flip=False, include_sum=False)
    return float("nan")


def global_unsup_scores_against_heldout_ctrl(
    X_ctrl_eval: np.ndarray,
    H_ref: np.ndarray,
    H_new_basis: np.ndarray,
    U_q: np.ndarray,
    mode: str = "nnls_joint",
    mu_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Return concatenated 1D mixing-invariant unsupervised cell anomaly scores ||(U W)_{i,:}||_2 across [X_ctrl_eval; Xq]."""
    n_total = X_ctrl_eval.shape[0] + U_q.shape[0]
    if U_q.shape[1] == 0 or H_new_basis.shape[0] == 0:
        return np.zeros(n_total, dtype=np.float64)
    if mode == "seminmf_joint":
        U_ctrl = _project_semi_nnls_ctrl(X_ctrl_eval, H_ref, H_new_basis, mu_ref=mu_ref)
        return np.concatenate([
            compute_novelty_score(U_ctrl, H_new_basis),
            compute_novelty_score(U_q, H_new_basis),
        ])
    if mode == "nnls_joint":
        H_all = np.vstack([H_ref, H_new_basis])
        U_ctrl = fit_nnls_batch(X_ctrl_eval, H_all)[:, H_ref.shape[0]:]
        return np.concatenate([
            compute_novelty_score(U_ctrl, H_new_basis),
            compute_novelty_score(U_q, H_new_basis),
        ])
    if mode == "svd_proj":
        C_c0 = fit_nnls_batch(X_ctrl_eval, H_ref)
        R_c = X_ctrl_eval - C_c0 @ H_ref
        if mu_ref is not None:
            R_c = R_c - np.asarray(mu_ref, dtype=np.float64).ravel()[None, :]
        U_ctrl = R_c @ H_new_basis.T
        return np.concatenate([
            compute_novelty_score(U_ctrl, H_new_basis),
            compute_novelty_score(U_q, H_new_basis),
        ])
    return np.zeros(n_total, dtype=np.float64)


def hungarian_prog_prauc(
    C_new: np.ndarray,
    prog_labels: np.ndarray,
    active_names: list[str],
) -> float:
    """Compute mean Hungarian-matched per-program PR-AUC across multi-program perturbations."""
    k_true = len(active_names)
    if k_true == 0:
        return float("nan")
    k_pred = C_new.shape[1]
    if k_pred == 0:
        return float(np.mean([(prog_labels == nm).mean() for nm in active_names]))

    ap_mat = np.zeros((k_true, k_pred), dtype=np.float64)
    for i, nm in enumerate(active_names):
        y = (prog_labels == nm).astype(int)
        for j in range(k_pred):
            ap_mat[i, j] = float(average_precision_score(y, C_new[:, j]))

    row_ind, col_ind = linear_sum_assignment(-ap_mat)
    matched_scores = list(ap_mat[row_ind, col_ind])
    matched_set = set(row_ind.tolist())
    for i, nm in enumerate(active_names):
        if i not in matched_set:
            matched_scores.append(float((prog_labels == nm).mean()))
    return float(np.mean(matched_scores))


def mean_matched_cosine(H_a: np.ndarray, H_b: np.ndarray) -> float:
    """Match rows of H_a against H_b via Hungarian linear sum assignment on cosine similarity."""
    if H_a.shape[0] == 0 or H_b.shape[0] == 0:
        return 0.0
    a_n = H_a / (np.linalg.norm(H_a, axis=1, keepdims=True) + 1e-12)
    b_n = H_b / (np.linalg.norm(H_b, axis=1, keepdims=True) + 1e-12)
    sim = np.clip(a_n @ b_n.T, 0.0, 1.0)
    ri, ci = linear_sum_assignment(-sim)
    return float(sim[ri, ci].mean())


def row_cosine_to_centroid(C_sub: np.ndarray, C_ctrl: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between each row in C_sub and a control centroid (1D or 2D)."""
    ctrl_arr = np.asarray(C_ctrl, dtype=np.float64)
    mu = ctrl_arr if ctrl_arr.ndim == 1 else ctrl_arr.mean(axis=0)
    mu_n = mu / (np.linalg.norm(mu) + 1e-12)
    sub_arr = np.asarray(C_sub, dtype=np.float64)
    sub_n = sub_arr / (np.linalg.norm(sub_arr, axis=1, keepdims=True) + 1e-12)
    return sub_n @ mu_n


def bh_fdr(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Apply Benjamini-Hochberg false discovery rate correction."""
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return arr
    order = np.argsort(arr)
    ranked = arr[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out


def run_hypergeom_enrichment(
    dataset: str,
    program_name: str,
    h_signed: np.ndarray,
    genes: np.ndarray,
    gene_sets: dict[str, set[str]],
    top_n: int = 50,
    min_size: int = 10,
    max_size: int = 500,
) -> list[dict[str, Any]]:
    """Run directional top-N hypergeometric ORA on a signed GEP vector with assay-matched universe & size bounds."""
    genes_up = np.array([g.upper() for g in genes])
    score_by_gene: dict[str, float] = {}
    for g_nm, val in zip(genes_up, h_signed):
        if g_nm not in score_by_gene or abs(float(val)) > abs(score_by_gene[g_nm]):
            score_by_gene[g_nm] = float(val)
    univ = set(genes_up)
    m_bg = len(univ)
    rows: list[dict[str, Any]] = []

    for direction, idxs, desc in [
        ("Activated (+)", np.argsort(h_signed)[::-1][:top_n], True),
        ("Repressed (-)", np.argsort(h_signed)[:top_n], False),
    ]:
        sel = set(genes_up[idxs])
        n_sel = len(sel)
        for gs_name, gs_raw in gene_sets.items():
            gs = {g.upper() for g in gs_raw}.intersection(univ)
            k_set = len(gs)
            if k_set < min_size or k_set > max_size:
                continue
            ov = sel.intersection(gs)
            k_hit = len(ov)
            pval = float(hypergeom.sf(k_hit - 1, m_bg, k_set, n_sel)) if k_hit > 0 else 1.0
            fe = (k_hit / n_sel) / (k_set / m_bg) if (k_set > 0 and n_sel > 0) else 0.0
            ov_ranked = sorted(ov, key=lambda nm: score_by_gene.get(nm, 0.0), reverse=desc)
            rows.append({
                "dataset": dataset,
                "program": program_name,
                "direction": direction,
                "pathway": gs_name,
                "overlap": k_hit,
                "set_size_in_bg": k_set,
                "bg_size": m_bg,
                "top_n": n_sel,
                "fold_enrichment": fe,
                "pval": pval,
                "genes": ",".join(ov_ranked[:10]),
            })
    return rows


def run_rank_enrichment(
    dataset: str,
    program_name: str,
    h_signed: np.ndarray,
    genes: np.ndarray,
    gene_sets: dict[str, set[str]],
    min_size: int = 10,
    max_size: int = 500,
) -> list[dict[str, Any]]:
    """Threshold-free continuous-rank enrichment via directional Mann-Whitney U (AUROC / rank-biserial) on full H_signed."""
    genes_up = np.array([g.upper() for g in genes])
    best_idx: dict[str, int] = {}
    for idx, g_nm in enumerate(genes_up):
        if g_nm not in best_idx or abs(float(h_signed[idx])) > abs(float(h_signed[best_idx[g_nm]])):
            best_idx[g_nm] = idx
    dedup_genes = np.array(list(best_idx.keys()), dtype=str)
    dedup_scores = np.array([float(h_signed[best_idx[g_nm]]) for g_nm in dedup_genes], dtype=np.float64)
    univ = set(dedup_genes)
    m_bg = len(univ)
    rows: list[dict[str, Any]] = []

    for gs_name, gs_raw in gene_sets.items():
        gs = {g.upper() for g in gs_raw}.intersection(univ)
        k_set = len(gs)
        if k_set < min_size or k_set > max_size or k_set >= m_bg:
            continue
        in_mask = np.isin(dedup_genes, list(gs))
        in_scores = dedup_scores[in_mask]
        out_scores = dedup_scores[~in_mask]
        in_names = dedup_genes[in_mask]

        for direction, alt, desc in [
            ("Activated (+)", "greater", True),
            ("Repressed (-)", "less", False),
        ]:
            res_u = mannwhitneyu(in_scores, out_scores, alternative=alt)
            n1, n2 = float(in_scores.size), float(out_scores.size)
            auroc = float(res_u.statistic / (n1 * n2))
            if not desc:
                auroc = 1.0 - auroc
            r_biserial = 2.0 * auroc - 1.0
            lead_ord = np.argsort(in_scores)[::-1] if desc else np.argsort(in_scores)
            lead_genes = ",".join(str(in_names[i]) for i in lead_ord[:10])
            rows.append({
                "dataset": dataset,
                "program": program_name,
                "direction": direction,
                "pathway": gs_name,
                "set_size_in_bg": k_set,
                "bg_size": m_bg,
                "rank_auroc": auroc,
                "rank_biserial": r_biserial,
                "pval": float(res_u.pvalue),
                "leading_genes": lead_genes,
            })
    return rows
