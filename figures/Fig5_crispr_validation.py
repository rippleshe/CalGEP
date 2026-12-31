"""Fig. 4: Prior-free CRISPR guide-associated transcriptional recovery on Papalexi ECCITE-seq.

Clean 3-part Elsevier CBC 190 mm figure (zero dark-blue brick, zero jargon scatter, zero gray subtitles):
  - Row 1 (a-c): IFNGR pathway guides UMAP, unsupervised CalGEP ||UW||_2 UMAP, and 26-group ranking cliff.
  - Row 2 (d): Full-width Scanpy-style canonical IFNGR target repression DotPlot across 8 representative
    target groups x 10 target genes (dot area = |delta expr vs NT|, color = delta expr vs NT centered at 0).
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.colors import TwoSlopeNorm
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from _calgep_style import (
    CBC_FULL_IN,
    CMAP_REPRESS,
    INK,
    OI_SLATE,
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

OUT = Path(__file__).resolve().parent


def _norm_q(v: np.ndarray, q: float = 98.5) -> np.ndarray:
    return np.clip(v / max(float(np.percentile(v, q)), 1e-6), 0.0, 1.0)


def main() -> None:
    apply_cbc_style()
    pap = load_csv("fig2_papalexi_ko_umap.csv")
    guide_rows = load_csv("fig5_papalexi_25guide.csv")
    hm_rows = load_csv("fig4_papalexi_guide_heatmap.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.10))

    # ---- Row 1 (a-b): Two frameless CRISPR UMAPs ----
    px = col_float(pap, "expr_u1")
    py = col_float(pap, "expr_u2")
    p_ko = np.array([int(r["is_ko"]) == 1 for r in pap])
    p_u = col_float(pap, "calgep_c_new")

    gs_u = gridspec.GridSpec(1, 2, left=0.055, right=0.495, top=0.880, bottom=0.545, wspace=0.25)
    ax_a = fig.add_subplot(gs_u[0, 0])
    ax_a.scatter(px[~p_ko], py[~p_ko], c=QUIET_CELL, s=4.4, alpha=0.82, linewidths=0)
    ax_a.scatter(px[p_ko], py[p_ko], c=OI_VERMILION, s=5.0, alpha=0.90, linewidths=0)
    style_umap_frameless(ax_a, px, py, show_axes_L=True, pad_frac=0.07)
    ax_a.set_title("IFNGR guides")
    panel_tag(ax_a, "a", dx=-0.14, dy=1.04)

    h_u = [
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="none", ms=5.2, label="IFNGR guides"),
        Line2D([0], [0], marker="o", color="none", mfc=QUIET_CELL, mec="none", ms=5.2, label="NT"),
    ]
    fig.legend(handles=h_u, loc="upper center", bbox_to_anchor=(0.165, 0.985), ncol=2,
               fontsize=7.8, handletextpad=0.25, columnspacing=0.85, frameon=False)

    ax_b = fig.add_subplot(gs_u[0, 1])
    sc_u = scatter_activity(ax_b, px, py, _norm_q(p_u), vmax=1.0, s=4.8)
    style_umap_frameless(ax_b, px, py, show_axes_L=False, pad_frac=0.07)
    ax_b.set_title(r"CalGEP novelty $\mathbf{\|UW\|_2}$")
    panel_tag(ax_b, "b", dx=-0.16, dy=1.04)

    cax_u = fig.add_axes([0.506, 0.560, 0.010, 0.300])
    cb_u = fig.colorbar(sc_u, cax=cax_u)
    style_colorbar(cb_u, r"Rel. $\|UW\|_2$", ticks=[0.0, 0.5, 1.0])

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
    ax_c.text(26.2, nt_val + 0.18, "NT", ha="right", va="bottom", fontsize=7.8, color=INK)

    for rk, v, tgt, flag in zip(ranks, vals, targets, is_ifngr):
        is_nt = tgt == "NT"
        col = OI_VERMILION if flag else (INK if is_nt else "#9AA3AD")
        lw_v = 1.6 if flag else (1.35 if is_nt else 0.90)
        sz_v = 26 if flag else (20 if is_nt else 12)
        ax_c.vlines(rk, 0.0, v, color=col, lw=lw_v, zorder=4 if is_nt else 3)
        ax_c.scatter([rk], [v], s=sz_v, color=col, edgecolor="white", lw=0.45,
                     zorder=5 if (flag or is_nt) else 4)

    offsets = {
        "STAT1": (1.7, 5.92, "left", "center"),
        "JAK2": (2.9, 5.42, "left", "center"),
        "IFNGR2": (4.0, 4.96, "left", "center"),
        "IFNGR1": (5.0, 4.50, "left", "center"),
        "IRF1": (4.85, 1.62, "left", "bottom"),
    }
    for rk, v, tgt, flag in zip(ranks, vals, targets, is_ifngr):
        if flag and tgt in offsets:
            tx, ty, ha_s, va_s = offsets[tgt]
            ax_c.text(tx, ty, tgt, ha=ha_s, va=va_s, fontsize=7.6, style="italic",
                      fontweight="normal", color=INK)

    ax_c.set_xlim(0.2, 26.8)
    ax_c.set_ylim(0.0, 6.45)
    ax_c.set_xticks([1, 5, 10, 15, 20, 26])
    ax_c.set_yticks([0, 2, 4, 6])
    ax_c.set_xlabel("Unsupervised target-group rank")
    ax_c.set_ylabel(r"Mean novelty $\|UW\|_2$")
    ax_c.set_title("26-group ranking cliff")
    panel_tag(ax_c, "c", dx=-0.22, dy=1.04)

    # ---- Row 2 (d): Full-width Scanpy-style Target Repression DotPlot ----
    gs_d = gridspec.GridSpec(1, 1, left=0.130, right=0.785, top=0.425, bottom=0.105)
    ax_d = fig.add_subplot(gs_d[0, 0])

    sel_guides = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "NT", "STAT2", "MYC"]
    genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in hm_rows})
    gene_names = [g[1] for g in genes]
    lookup = {(r["gene_target"], r["gene"]): float(r["delta_vs_nt"]) for r in hm_rows}

    xs, ys, sizes, cols = [], [], [], []
    for yi, gd in enumerate(sel_guides):
        for xi, gn in enumerate(gene_names):
            dv = lookup.get((gd, gn), 0.0)
            xs.append(xi)
            ys.append(yi)
            # Area proportional to absolute log-expression change vs NT (clear visual shrink for NT/off-target)
            mag = min(abs(dv), 1.9) / 1.9
            sizes.append(12.0 + 180.0 * mag)
            cols.append(dv)

    norm_rep = TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=0.6)
    sc_rep = ax_d.scatter(xs, ys, s=sizes, c=cols, cmap=CMAP_REPRESS, norm=norm_rep,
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
    style_colorbar(cb_d, "Δ expr. vs. NT", ticks=[-1.8, -0.9, 0.0, 0.6], labelpad=7.0)

    ax_sz = fig.add_axes([0.910, 0.145, 0.085, 0.245])
    ax_sz.axis("off")
    ax_sz.text(0.45, 0.96, "|Δ expr.|", ha="center", va="top", fontsize=8.0, fontweight="bold", color=INK)
    for y_s, dv_s, lbl_s in [(0.70, 0.4, "0.4"), (0.42, 1.0, "1.0"), (0.12, 1.8, "1.8")]:
        mag = min(dv_s, 1.9) / 1.9
        ax_sz.scatter([0.20], [y_s], s=12.0 + 180.0 * mag, color="#B0B8C1", edgecolor=INK, lw=0.50)
        ax_sz.text(0.56, y_s, lbl_s, ha="left", va="center", fontsize=7.8, color=INK)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)

    fig.savefig(OUT / "Fig5_crispr_validation.pdf")
    sync_manuscript_copy(fig, OUT / "Fig5_crispr_validation.pdf", "Fig5")
    plt.close(fig)


if __name__ == "__main__":
    main()
