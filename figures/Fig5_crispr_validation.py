"""Fig. 5 (CILS & CBC): Prior-free CRISPR guide-associated transcriptional recovery on Papalexi ECCITE-seq.

190 mm double-column figure with unified physical ||UW||_2 scale, equal-slope diverging colorbar, & zero double encoding:
  - Row 1 (a-c): IFNGR guides vs. NT UMAP (N = 1,200), CalGEP raw ||UW||_2 UMAP [0, 10], and 26-group ranking cliff
    (with exact P = 1.52e-5 annotation and transparent rank-6 STAT2 label).
  - Row 2 (d): Canonical IFNGR target repression DotPlot across 8 groups x 10 targets:
    dot area = expressing-cell fraction (% expressing), dot color = strictly equal-slope signed Delta expr. vs. NT
    mapped linearly from symmetric [-1.8, +1.8] and cropped to [-1.8, +0.6] (eliminating 3:1 color-slope distortion).
"""

from __future__ import annotations

from pathlib import Path
import sys

from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CBC_FULL_IN,
    INK,
    OI_VERMILION,
    QUIET_CELL,
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    scatter_activity,
    style_colorbar,
    style_matrix_axes,
    style_open_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig5_crispr_validation.pdf"


def _equal_slope_cropped_diverging(vmin: float = -1.8, vmax: float = 0.6) -> ListedColormap:
    """Build strictly equal-slope diverging blue-white-vermilion ramp centered at 0 over [-M, +M], cropped to [vmin, vmax]."""
    m = max(abs(vmin), abs(vmax))
    sym_cols = ["#08306B", "#1D619B", "#6BAED6", "#CFE3F2", "#FFFFFF", "#F8CFC4", "#EA8C6B", "#D55E00", "#7F2704"]
    sym_cmap = LinearSegmentedColormap.from_list("sym_repress", sym_cols, N=512)
    t_lo = (vmin + m) / (2.0 * m)
    t_hi = (vmax + m) / (2.0 * m)
    return ListedColormap(sym_cmap(np.linspace(t_lo, t_hi, 256)), name="cropped_equal_slope_repress")


def main() -> None:
    apply_cbc_style()
    pap = load_csv("fig2_papalexi_ko_umap.csv")
    guide_rows = load_csv("fig5_papalexi_25guide.csv")
    hm_rows = load_csv("fig4_papalexi_guide_heatmap.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.10))

    # ---- Row 1 (a-b): Two frameless CRISPR UMAPs on unified physical ||UW||_2 scale ----
    px = col_float(pap, "expr_u1")
    py = col_float(pap, "expr_u2")
    p_ko = np.array([int(r["is_ko"]) == 1 for r in pap])
    p_u = col_float(pap, "calgep_c_new")

    gs_u = gridspec.GridSpec(1, 2, left=0.055, right=0.495, top=0.880, bottom=0.545, wspace=0.25)
    ax_a = fig.add_subplot(gs_u[0, 0])
    ax_a.scatter(px[~p_ko], py[~p_ko], c=QUIET_CELL, s=4.0, alpha=0.82, linewidths=0, zorder=1)
    ax_a.scatter(px[p_ko], py[p_ko], c=OI_VERMILION, s=3.6, alpha=0.68, linewidths=0, zorder=2)
    style_umap_frameless(ax_a, px, py, show_axes_L=True, pad_frac=0.07)
    ax_a.set_title(r"IFNGR guides ($N = 1{,}200$)")
    panel_tag(ax_a, "a", dx=-0.14, dy=1.04)

    h_u = [
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="none", ms=5.0, label="IFNGR guides (600)"),
        Line2D([0], [0], marker="o", color="none", mfc=QUIET_CELL, mec="none", ms=5.0, label="NT (600)"),
    ]
    fig.legend(handles=h_u, loc="upper center", bbox_to_anchor=(0.175, 0.968), ncol=2,
               fontsize=7.5, handletextpad=0.22, columnspacing=0.65, frameon=False)

    ax_b = fig.add_subplot(gs_u[0, 1])
    sc_u = scatter_activity(ax_b, px, py, p_u, vmax=10.0, s=4.4, zero_eps=0.08)
    style_umap_frameless(ax_b, px, py, show_axes_L=False, pad_frac=0.07)
    ax_b.set_title(r"CalGEP novelty $\|UW\|_2$")
    panel_tag(ax_b, "b", dx=-0.10, dy=1.04)

    cax_u = fig.add_axes([0.506, 0.560, 0.010, 0.300])
    cb_u = fig.colorbar(sc_u, cax=cax_u, extend="max")
    style_colorbar(cb_u, r"$\|UW\|_2$", ticks=[0.0, 5.0, 10.0])

    # ---- Row 1 (c): 26-target-group unsupervised ranking cliff ----
    gs_c = gridspec.GridSpec(1, 1, left=0.635, right=0.980, top=0.880, bottom=0.545)
    ax_c = fig.add_subplot(gs_c[0, 0])
    style_open_axes(ax_c, grid_axis="y")

    score_col = "mean_novelty_norm" if "mean_novelty_norm" in guide_rows[0] else "mean_c_new"
    guide_rows.sort(key=lambda r: float(r[score_col]), reverse=True)
    ranks = np.arange(1, len(guide_rows) + 1)
    vals = np.array([float(r[score_col]) for r in guide_rows])
    is_ifngr = np.array([int(r["is_ifngr_pathway"]) == 1 for r in guide_rows])
    targets = [r["gene_target"] for r in guide_rows]

    nt_val = float(next(r[score_col] for r in guide_rows if r["gene_target"] == "NT"))
    ax_c.axhline(nt_val, color=INK, ls="--", lw=0.85, zorder=2)
    ax_c.text(26.2, nt_val + 0.18, "NT", ha="right", va="bottom", fontsize=7.6, color=INK)

    for rk, v, tgt, flag in zip(ranks, vals, targets, is_ifngr):
        is_nt = tgt == "NT"
        col = OI_VERMILION if flag else (INK if is_nt else "#94A3B8")
        lw_v = 1.6 if flag else (1.35 if is_nt else 0.90)
        sz_v = 26 if flag else (20 if is_nt else 12)
        ax_c.vlines(rk, 0.0, v, color=col, lw=lw_v, zorder=4 if is_nt else 3)
        ax_c.scatter([rk], [v], s=sz_v, color=col, edgecolor="white", lw=0.45,
                     zorder=5 if (flag or is_nt) else 4)

    offsets = {
        "STAT1": (1.8, 5.90, "left", "center", INK),
        "JAK2": (2.9, 5.40, "left", "center", INK),
        "IFNGR2": (4.0, 4.92, "left", "center", INK),
        "IFNGR1": (5.0, 4.46, "left", "center", INK),
        "IRF1": (5.0, 1.85, "left", "bottom", INK),
        "STAT2": (6.4, 1.32, "left", "bottom", "#475569"),
    }
    for rk, v, tgt in zip(ranks, vals, targets):
        if tgt in offsets:
            tx, ty, ha_s, va_s, tcol = offsets[tgt]
            ax_c.text(tx, ty, tgt, ha=ha_s, va=va_s, fontsize=7.5, style="italic", color=tcol)

    ax_c.text(
        26.1, 6.18,
        "Top 5/26 targets\n" + r"$P = 1.52\times 10^{-5}$",
        ha="right", va="top", fontsize=7.4, fontweight="bold", color=INK,
    )

    ax_c.set_xlim(0.2, 26.8)
    ax_c.set_ylim(0.0, 6.45)
    ax_c.set_xticks([1, 5, 10, 15, 20, 26])
    ax_c.set_yticks([0, 2, 4, 6])
    ax_c.set_xlabel("Unsupervised target-group rank")
    ax_c.set_ylabel(r"Mean novelty $\|UW\|_2$")
    ax_c.set_title("26-group ranking cliff")
    panel_tag(ax_c, "c", dx=-0.22, dy=1.04)

    # ---- Row 2 (d): Target Repression DotPlot (equal-slope diverging color + % expressing area) ----
    gs_d = gridspec.GridSpec(1, 1, left=0.130, right=0.785, top=0.425, bottom=0.105)
    ax_d = fig.add_subplot(gs_d[0, 0])

    sel_guides = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "NT", "STAT2", "MYC"]
    genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in hm_rows})
    gene_names = [g[1] for g in genes]
    lookup_delta = {(r["gene_target"], r["gene"]): float(r["delta_vs_nt"]) for r in hm_rows}
    lookup_pct = {(r["gene_target"], r["gene"]): float(r["pct_expr"]) for r in hm_rows}

    xs, ys, sizes, cols = [], [], [], []
    for yi, gd in enumerate(sel_guides):
        for xi, gn in enumerate(gene_names):
            dv = lookup_delta.get((gd, gn), 0.0)
            pct = lookup_pct.get((gd, gn), 0.0)
            xs.append(xi)
            ys.append(yi)
            sizes.append(16.0 + 165.0 * pct)
            cols.append(dv)

    cmap_eq = _equal_slope_cropped_diverging(vmin=-1.8, vmax=0.6)
    norm_eq = Normalize(vmin=-1.8, vmax=0.6)
    sc_rep = ax_d.scatter(xs, ys, s=sizes, c=cols, cmap=cmap_eq, norm=norm_eq,
                          edgecolor=INK, linewidth=0.50, zorder=4)
    ax_d.axhline(4.5, color=INK, ls="--", lw=0.85, zorder=2)

    ax_d.set_xlim(-0.6, len(gene_names) - 0.4)
    ax_d.set_ylim(len(sel_guides) - 0.45, -0.55)
    ax_d.set_xticks(np.arange(len(gene_names)))
    ax_d.set_xticklabels(gene_names, rotation=38, ha="right", fontsize=8.2, style="italic")
    ax_d.set_yticks(np.arange(len(sel_guides)))
    ax_d.set_yticklabels(sel_guides, fontsize=8.2)
    for i, lbl in enumerate(ax_d.get_yticklabels()):
        if sel_guides[i] != "NT":
            lbl.set_style("italic")
        if i < 5:
            lbl.set_fontweight("bold")
    ax_d.set_ylabel("Target group")
    ax_d.set_title("Canonical IFNGR target repression")
    style_matrix_axes(ax_d)
    panel_tag(ax_d, "d", dx=-0.16, dy=1.06)

    cax_d = fig.add_axes([0.802, 0.110, 0.011, 0.310])
    cb_d = fig.colorbar(sc_rep, cax=cax_d, extend="both")
    style_colorbar(cb_d, r"$\Delta$ expr. vs. NT", ticks=[-1.8, -1.2, -0.6, 0.0, 0.6], labelpad=7.0)

    ax_sz = fig.add_axes([0.905, 0.140, 0.092, 0.255])
    ax_sz.axis("off")
    ax_sz.text(0.48, 0.96, "Expressing", ha="center", va="top", fontsize=7.8, fontweight="bold", color=INK)
    for y_s, pct_s, lbl_s in [(0.70, 0.25, "25%"), (0.42, 0.60, "60%"), (0.12, 1.00, "100%")]:
        ax_sz.scatter([0.18], [y_s], s=16.0 + 165.0 * pct_s, color="#94A3B8", edgecolor=INK, lw=0.50)
        ax_sz.text(0.54, y_s, lbl_s, ha="left", va="center", fontsize=7.6, color=INK)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig5")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig5")


if __name__ == "__main__":
    main()
