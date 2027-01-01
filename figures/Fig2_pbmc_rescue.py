"""Fig. 2 (CILS & CBC): Real human PBMC coordinate rescue and reference-marker de-theft (K = 10).

Unified 2-tier editorial architecture matching Figs. 3-4 (190 mm double-column, pure-black Arial):
  Top tier (a-c, three aligned single-cell UMAPs of the identical 1,500 IFN-beta-stimulated PBMCs):
    a. Closed-NNLS: CD14+ monocytes collapse into FCGR3A+ monocyte territory (91/93 misclassified).
    b. Unreg. (beta = 0): CD14+ recovers, but reference marker theft erodes FCGR3A+ monocytes (235/430 errors).
    c. CalGEP (beta = 1): Both monocyte states remain intact simultaneously (highest overall accuracy).
  Bottom tier (d, full-width mechanistic anchor):
    d. Novel dictionary W loading heatmap across five frozen-H solvers exposing 5-7x reference-backbone
       marker theft in unregularized and multiplicative-update solvers vs. clean isolation in CalGEP.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CBC_FULL_IN,
    CMAP_SEQ,
    INK,
    OI_AMBER,
    OI_VERMILION,
    QUIET_CELL,
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    style_colorbar,
    style_matrix_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig2_pbmc_rescue.pdf"

C_OTHER_ERR = "#7D93A9"


def _draw_cluster_outline(ax, x: np.ndarray, y: np.ndarray, mask: np.ndarray, pct: float = 86.0) -> tuple[float, float, float, float]:
    xm, ym = x[mask], y[mask]
    cx, cy = float(np.median(xm)), float(np.median(ym))
    d = np.hypot(xm - cx, ym - cy)
    core = d <= float(np.percentile(d, pct))
    xc, yc = xm[core], ym[core]
    ex = 0.5 * (float(np.min(xc)) + float(np.max(xc)))
    ey = 0.5 * (float(np.min(yc)) + float(np.max(yc)))
    ew = max((float(np.max(xc)) - float(np.min(xc))) * 1.15, 1.4)
    eh = max((float(np.max(yc)) - float(np.min(yc))) * 1.15, 1.4)
    ax.add_patch(Ellipse((ex, ey), width=ew, height=eh, fill=False, edgecolor=INK, ls="--", lw=0.65, alpha=0.80, zorder=6))
    return ex, ey, ew, eh


def _plot_error_umap(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    true_ct: np.ndarray,
    pred_ct: np.ndarray,
    show_axes_L: bool = False,
) -> None:
    is_err = pred_ct != true_ct
    err_cd14 = is_err & (true_ct == "CD14+Mono")
    err_fcg = is_err & (true_ct == "FCGR3A+Mono")
    err_other = is_err & (~err_cd14) & (~err_fcg)
    ok = ~is_err

    ax.scatter(x[ok], y[ok], c=QUIET_CELL, s=4.4, alpha=0.82, linewidths=0, zorder=1)
    if np.any(err_other):
        ax.scatter(x[err_other], y[err_other], c=C_OTHER_ERR, s=5.0, alpha=0.85, linewidths=0, zorder=2)
    if np.any(err_fcg):
        ax.scatter(x[err_fcg], y[err_fcg], c=OI_AMBER, s=5.6, alpha=0.90, linewidths=0, zorder=3)
    if np.any(err_cd14):
        ax.scatter(x[err_cd14], y[err_cd14], c=OI_VERMILION, s=6.2, alpha=0.94, linewidths=0, zorder=4)

    style_umap_frameless(ax, x, y, show_axes_L=show_axes_L, pad_frac=0.07)


def main() -> None:
    apply_cbc_style()

    pred_rows = load_csv("fig1_kang_pred_umap.csv")
    hn_rows = load_csv("fig3_4method_hn.csv")

    ux = col_float(pred_rows, "umap1")
    uy = col_float(pred_rows, "umap2")
    true_ct = np.array([r["true_ct"] for r in pred_rows])
    pred_nnls = np.array([r["pred_nnls"] for r in pred_rows])
    pred_unreg = np.array([r["pred_unreg"] for r in pred_rows])
    pred_cal = np.array([r["pred_calgep"] for r in pred_rows])

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.65))

    # Tier 1: Three aligned PBMC UMAPs sharing identical coordinates & single clean legend
    gs_u = gridspec.GridSpec(1, 3, left=0.045, right=0.985, top=0.875, bottom=0.525, wspace=0.14)

    # Tier 2: Full-width five-method novel dictionary W heatmap
    gs_d = gridspec.GridSpec(1, 1, left=0.185, right=0.905, top=0.405, bottom=0.115)

    myeloid_mask = np.isin(true_ct, ["CD14+Mono", "FCGR3A+Mono"])

    ax_a = fig.add_subplot(gs_u[0, 0])
    _plot_error_umap(ax_a, ux, uy, true_ct, pred_nnls, show_axes_L=True)
    ex, ey, ew, eh = _draw_cluster_outline(ax_a, ux, uy, myeloid_mask, pct=92.0)
    ax_a.text(ex, ey + 0.55 * eh + 0.4, "Monocytes", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax_a.set_title("Closed-NNLS")
    panel_tag(ax_a, "a", dx=-0.06, dy=1.05)

    ax_b = fig.add_subplot(gs_u[0, 1])
    _plot_error_umap(ax_b, ux, uy, true_ct, pred_unreg, show_axes_L=False)
    _draw_cluster_outline(ax_b, ux, uy, myeloid_mask, pct=92.0)
    ax_b.set_title(r"Unreg. ($\beta = 0$)")
    panel_tag(ax_b, "b", dx=-0.06, dy=1.05)

    ax_c = fig.add_subplot(gs_u[0, 2])
    _plot_error_umap(ax_c, ux, uy, true_ct, pred_cal, show_axes_L=False)
    _draw_cluster_outline(ax_c, ux, uy, myeloid_mask, pct=92.0)
    ax_c.set_title(r"CalGEP ($\beta = 1$)")
    panel_tag(ax_c, "c", dx=-0.06, dy=1.05)

    # Single-row legend neatly centered above Tier 1 (aligned with panel titles, not colliding with tags)
    leg_handles = [
        Line2D([0], [0], marker="o", ls="none", mfc=QUIET_CELL, mec="none", ms=5.2, label="Correct lineage"),
        Line2D([0], [0], marker="o", ls="none", mfc=OI_VERMILION, mec="none", ms=5.2, label="CD14+ Mono error"),
        Line2D([0], [0], marker="o", ls="none", mfc=OI_AMBER, mec="none", ms=5.2, label="FCGR3A+ Mono error"),
        Line2D([0], [0], marker="o", ls="none", mfc=C_OTHER_ERR, mec="none", ms=5.2, label="Other lineage error"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.515, 0.990),
        ncol=4, frameon=False, fontsize=7.8, columnspacing=1.15, handletextpad=0.28,
    )

    # ------------------------------------------------------------------
    # Panel d (Full-width bottom anchor): Five-method novel dictionary W
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_d[0, 0])

    methods = [
        ("CalGEP", r"CalGEP ($\beta=1$)"),
        ("FixedHMCR", r"Fixed-$H$ MCR-ALS"),
        ("Unreg", r"Unreg. ($\beta=0$)"),
        ("JointMU", "Joint-MU"),
        ("ResNMF2Step", "2Step-ResNMF"),
    ]
    sub_cal = sorted([r for r in hn_rows if r["method"] == "CalGEP"], key=lambda r: int(r["gene_idx"]))
    genes = [r["gene"] for r in sub_cal]
    groups = [r["gene_group"] for r in sub_cal]
    n_ifn = sum(1 for g in groups if g.startswith("IFN"))

    mat = np.zeros((2 * len(methods), len(genes)), dtype=np.float64)
    row_lbls = []
    for mi, (mkey, mlbl) in enumerate(methods):
        sub_m = sorted([r for r in hn_rows if r["method"] == mkey], key=lambda r: int(r["gene_idx"]))
        mat[2 * mi, :] = [float(r["n1_myeloid"]) for r in sub_m]
        mat[2 * mi + 1, :] = [float(r["n2_lymphoid"]) for r in sub_m]
        row_lbls.append(f"{mlbl}  $W_1$")
        row_lbls.append(f"{mlbl}  $W_2$")

    im = ax_d.imshow(mat, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=0.30, interpolation="nearest")
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_d.axhline(sep, color="white", lw=1.6)
    ax_d.axvline(n_ifn - 0.5, color="white", lw=2.2)
    ax_d.axvline(n_ifn - 0.5, color=INK, ls="--", lw=0.95)
    ax_d.axvline(3.5, color="white", lw=1.6)

    ax_d.set_yticks(np.arange(2 * len(methods)))
    ax_d.set_yticklabels(row_lbls, fontsize=7.6)
    ax_d.set_xticks(np.arange(len(genes)))
    ax_d.set_xticklabels(genes, rotation=38, ha="right", fontsize=7.8, style="italic")

    ax_d.text(1.5, -0.78, "Myeloid IFN", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax_d.text(5.5, -0.78, "Core ISG", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax_d.text(n_ifn + (len(genes) - n_ifn - 1) / 2, -0.78, "Reference backbone (marker theft)",
              ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax_d.set_title("Novel dictionary $W$ loadings across five frozen-$H$ solvers", pad=17.5)
    style_matrix_axes(ax_d)

    cax = fig.add_axes([0.920, 0.115, 0.012, 0.290])
    cb = fig.colorbar(im, cax=cax, extend="max")
    style_colorbar(cb, "Loading $W$", ticks=[0.0, 0.15, 0.30])
    panel_tag(ax_d, "d", dx=-0.22, dy=1.18)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig2")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig2")


if __name__ == "__main__":
    main()
