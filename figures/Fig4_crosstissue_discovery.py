"""Fig. 4 (CILS & CBC): Prior-free cross-tissue discovery — 3 compact UMAPs and raw-expression marker DotPlot.

Compressed from 6 redundant UMAPs to 3 high-signal unsupervised UMAPs + honest unified-scale DotPlot (190 mm):
  - Row 1 (a-c): Unsupervised CalGEP novel usage U across Baron pancreas (acinar island outlined, 64x, PR-AUC 0.991)
    and Kang PBMC autonomous split into myeloid chemokine (U1) and pan-lineage core ISG (U2), normalized by 98.5th pct.
  - Row 2 (d): Full-width cross-tissue marker DotPlot colored on ONE unified raw mean log(1 + CP10K) scale [0, 4.5]
    (eliminating 2-row per-gene min-max distortion on pancreatic acinar markers).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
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
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    scatter_activity,
    style_colorbar,
    style_matrix_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig4_crosstissue_discovery.pdf"


def _norm_q(v: np.ndarray, q: float = 98.5) -> np.ndarray:
    return np.clip(v / max(float(np.percentile(v, q)), 1e-6), 0.0, 1.0)


def _draw_cluster_ellipse(ax, x: np.ndarray, y: np.ndarray, mask: np.ndarray, pct: float = 92.0) -> tuple[float, float]:
    xm, ym = x[mask], y[mask]
    cx, cy = float(np.median(xm)), float(np.median(ym))
    d = np.hypot(xm - cx, ym - cy)
    core = d <= float(np.percentile(d, pct))
    xc, yc = xm[core], ym[core]
    ex, ey = 0.5 * (float(np.min(xc)) + float(np.max(xc))), 0.5 * (float(np.min(yc)) + float(np.max(yc)))
    ew = max((float(np.max(xc)) - float(np.min(xc))) * 1.18, 0.8)
    eh = max((float(np.max(yc)) - float(np.min(yc))) * 1.18, 0.8)
    ax.add_patch(Ellipse((ex, ey), width=ew, height=eh, fill=False, edgecolor=INK, ls="--", lw=0.75, alpha=0.80, zorder=6))
    return ex, ey - 0.5 * eh


def main() -> None:
    apply_cbc_style()
    baron = load_csv("fig2_baron_acinar_umap.csv")
    kang = load_csv("fig1_kang_dual_umap.csv")
    dot_rows = load_csv("fig3_multitissue_dotplot.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 4.95))

    # ---- Row 1 (a-c): Three compact unsupervised UMAPs with dashed ground-truth outlines ----
    gs_u = gridspec.GridSpec(1, 3, left=0.055, right=0.878, top=0.920, bottom=0.535, wspace=0.16)

    bx = col_float(baron, "expr_u1")
    by = col_float(baron, "expr_u2")
    bct = np.array([r["cell_type"] for r in baron])
    b_unseen = bct == "acinar"
    b_u = col_float(baron, "calgep_c_new")

    ax_a = fig.add_subplot(gs_u[0, 0])
    sc_u = scatter_activity(ax_a, bx, by, _norm_q(b_u), vmax=1.0, s=4.5)
    _draw_cluster_ellipse(ax_a, bx, by, b_unseen, pct=92.0)
    style_umap_frameless(ax_a, bx, by, show_axes_L=True, pad_frac=0.08)
    ax_a.text(0.98, 0.03, "Dashed: true acinar\n64× · PR-AUC 0.991", transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=7.2, color=INK)
    ax_a.set_title(r"Pancreas: unsupervised $U$")
    panel_tag(ax_a, "a", dx=-0.12, dy=1.04)

    kx = col_float(kang, "umap1")
    ky = col_float(kang, "umap2")
    kcond = np.array([r["condition"] for r in kang])
    kct = np.array([r["cell_type"] for r in kang])
    k_mye_s = (kcond != "Control") & np.isin(kct, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"])
    k_lym_s = (kcond != "Control") & (~np.isin(kct, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"]))
    u1_mye = col_float(kang, "prog_myeloid")
    u2_lym = col_float(kang, "prog_lymphoid")

    ax_b = fig.add_subplot(gs_u[0, 1])
    scatter_activity(ax_b, kx, ky, _norm_q(u1_mye), vmax=1.0, s=4.0)
    _draw_cluster_ellipse(ax_b, kx, ky, k_mye_s, pct=90.0)
    style_umap_frameless(ax_b, kx, ky, show_axes_L=False, pad_frac=0.08)
    ax_b.text(0.98, 0.03, "Dashed: stim. myeloid", transform=ax_b.transAxes,
              ha="right", va="bottom", fontsize=7.2, color=INK)
    ax_b.set_title(r"PBMC IFN-$\beta$: $U_1$ (myeloid)")
    panel_tag(ax_b, "b", dx=-0.06, dy=1.04)

    ax_c = fig.add_subplot(gs_u[0, 2])
    scatter_activity(ax_c, kx, ky, _norm_q(u2_lym), vmax=1.0, s=4.0)
    _draw_cluster_ellipse(ax_c, kx, ky, k_lym_s, pct=90.0)
    style_umap_frameless(ax_c, kx, ky, show_axes_L=False, pad_frac=0.08)
    ax_c.text(0.98, 0.03, "Dashed: stim. lymphoid", transform=ax_c.transAxes,
              ha="right", va="bottom", fontsize=7.2, color=INK)
    ax_c.set_title(r"PBMC IFN-$\beta$: $U_2$ (core ISG)")
    panel_tag(ax_c, "c", dx=-0.06, dy=1.04)

    cax_u = fig.add_axes([0.896, 0.560, 0.012, 0.335])
    cb_u = fig.colorbar(sc_u, cax=cax_u)
    style_colorbar(cb_u, r"$U / P_{98.5}$ (rel. usage)", ticks=[0.0, 0.5, 1.0])

    # ---- Row 2 (d): Cross-Tissue Marker DotPlot on UNIFIED raw log(1+CP10K) scale ----
    gs_dot = gridspec.GridSpec(1, 1, left=0.195, right=0.775, top=0.395, bottom=0.145)
    ax_d = fig.add_subplot(gs_dot[0, 0])

    core_rows = [r for r in dot_rows if int(r["group_idx"]) < 5 and int(r["gene_idx"]) < 12]
    groups = sorted({(int(r["group_idx"]), r["group"]) for r in core_rows})
    genes = sorted({(int(r["gene_idx"]), r["gene"], r["module"]) for r in core_rows})
    n_grp, n_gene = len(groups), len(genes)

    xs, ys, sizes, cols = [], [], [], []
    na_x, na_y = [], []
    for r in core_rows:
        gi = int(r["gene_idx"])
        yi = int(r["group_idx"])
        if int(r["present"]) != 1:
            na_x.append(gi)
            na_y.append(yi)
            continue
        pct = float(r["pct_expr"])
        if pct < 0.015:
            continue
        xs.append(gi)
        ys.append(yi)
        sizes.append(12.0 + 140.0 * pct)
        cols.append(float(r["mean_expr"]))

    if na_x:
        ax_d.scatter(na_x, na_y, marker="x", s=18.0, color="#94A3B8", linewidths=0.85, zorder=2)

    sc_dot = ax_d.scatter(xs, ys, s=sizes, c=cols, cmap=CMAP_SEQ, vmin=0.0, vmax=4.5,
                          edgecolor=INK, linewidth=0.50, zorder=4)

    ax_d.axhline(2.5, color="#CBD5E1", lw=0.80, zorder=1)
    for vsep in (3.5, 7.5):
        ax_d.axvline(vsep, color="#CBD5E1", lw=0.80, zorder=1)

    ax_d.set_xlim(-0.6, n_gene - 0.4)
    ax_d.set_ylim(n_grp - 0.45, -0.55)
    ax_d.set_xticks(np.arange(n_gene))
    ax_d.set_xticklabels([g[1] for g in genes], rotation=38, ha="right", fontsize=8.0, style="italic")
    ax_d.set_yticks(np.arange(n_grp))
    ax_d.set_yticklabels([g[1] for g in groups], fontsize=8.1)
    style_matrix_axes(ax_d)

    for mlbl, mx in [("Myeloid IFN", 1.5), ("Core ISG", 5.5), ("Unseen acinar", 9.5)]:
        ax_d.text(mx, -0.78, mlbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    panel_tag(ax_d, "d", dx=-0.275, dy=1.14)

    cax_d = fig.add_axes([0.796, 0.148, 0.011, 0.244])
    cb_d = fig.colorbar(sc_dot, cax=cax_d, extend="max")
    style_colorbar(cb_d, r"Mean $\log(1+\mathrm{CP10K})$", ticks=[0.0, 1.5, 3.0, 4.5])

    ax_sz = fig.add_axes([0.885, 0.125, 0.112, 0.285])
    ax_sz.axis("off")
    ax_sz.text(0.45, 0.99, "Expressing", ha="center", va="top", fontsize=7.9, fontweight="bold", color=INK)
    for y_s, pct_v, lbl_s in [(0.77, 0.25, "25%"), (0.54, 0.60, "60%"), (0.31, 1.00, "100%")]:
        ax_sz.scatter([0.16], [y_s], s=12.0 + 140.0 * pct_v, color="#94A3B8", edgecolor=INK, lw=0.50)
        ax_sz.text(0.44, y_s, lbl_s, ha="left", va="center", fontsize=7.5, color=INK)
    ax_sz.scatter([0.16], [0.11], marker="x", s=18.0, color="#94A3B8", linewidths=0.85)
    ax_sz.text(0.44, 0.11, "Unprofiled", ha="left", va="center", fontsize=7.3, color=INK)
    ax_sz.text(0.05, -0.05, "Blank: <1.5%", ha="left", va="center", fontsize=7.2, color=INK)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(-0.14, 1.04)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig4")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig4")


if __name__ == "__main__":
    main()
