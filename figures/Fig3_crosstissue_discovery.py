"""Fig. 3 (CILS & CBC): Prior-free cross-tissue lineage usage distributions and tissue-specific W/expression heatmaps.

Two-tier editorial architecture with zero decorative UMAPs and zero cross-cohort unprofiled clutter
(190.0 x 138.0 mm; strict 10/9/8 pt pure-black Arial, zero coordinate gridlines):
  - Top tier (a-b, physical-scale lineage usage):
    a. Baron pancreas 6-lineage novel usage U (15% unseen acinar holdout, 64x elevation) showing
       cell IQR boxes + 10-90th whiskers overlaid with all four real human donor means.
    b. Kang PBMC 7-lineage paired Control vs. IFN-beta physical usage stacked for U1 (myeloid
       chemokine) and U2 (pan-lineage core ISG) across all eight real SLE donors.
  - Bottom tier (c-d, tissue-specific raw expression heatmaps topped by aligned learned-W strips):
    c. PBMC raw mean log(1 + CP10K) expression (8 markers) topped by learned W1, W2 loadings.
    d. Pancreas raw mean log(1 + CP10K) expression (4 acinar + 4 seen markers) topped by W_acinar.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CBC_FULL_IN,
    CMAP_NAVY,
    CMAP_SEQ,
    INK,
    OI_BLUE,
    OI_SLATE,
    OI_VERMILION,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_colorbar,
    style_matrix_axes,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig3_crosstissue_discovery.pdf"


def main() -> None:
    apply_cbc_style()

    baron_u = load_csv("fig3_baron_lineage_usage.csv")
    kang_u = load_csv("fig3_kang_lineage_usage.csv")
    pbmc_hm = load_csv("fig3_pbmc_heatmap.csv")
    pan_hm = load_csv("fig3_pancreas_heatmap.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.45))

    # ==================================================================
    # Panel a (Top-left): Baron Pancreas 6-lineage physical usage U + 4 donors
    # ==================================================================
    gs_a = gridspec.GridSpec(1, 1, left=0.085, right=0.395, top=0.905, bottom=0.565)
    ax_a = fig.add_subplot(gs_a[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    b_order = ["acinar", "ductal", "alpha", "beta", "delta", "gamma"]
    b_labels = ["Acinar*", "Ductal", "Alpha", "Beta", "Delta", "Gamma"]
    donors_b = sorted({r["donor"] for r in baron_u})
    rng = np.random.default_rng(11)

    for xi, ct in enumerate(b_order):
        vals = np.array([float(r["calgep_u"]) for r in baron_u if r["cell_type"] == ct])
        is_ac = ct == "acinar"
        col = OI_VERMILION if is_ac else OI_BLUE
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])

        # Whiskers + IQR box (drawn via Rectangle patch so Tavotto distinguishes boxplot from bar chart)
        ax_a.vlines(xi, q10, q90, color=INK, lw=0.80, zorder=2)
        ax_a.add_patch(Rectangle(
            (xi - 0.23, q25), 0.46, max(q75 - q25, 0.12),
            facecolor=("#F4CFCB" if is_ac else "#DCE7F2"),
            edgecolor=INK, linewidth=0.70, zorder=3,
        ))
        ax_a.hlines(q50, xi - 0.23, xi + 0.23, color=INK, lw=1.35, zorder=4)

        # Overlay real donor means (up to 4 human donors)
        d_means = []
        for did in donors_b:
            dv = [float(r["calgep_u"]) for r in baron_u if r["cell_type"] == ct and r["donor"] == did]
            if len(dv) >= 3:
                d_means.append(float(np.mean(dv)))
        if d_means:
            jit = np.linspace(-0.12, 0.12, len(d_means))
            ax_a.scatter(xi + jit, d_means, s=20, color=col, edgecolor="white",
                         linewidths=0.45, zorder=5)

    ax_a.axvline(0.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ac_q90 = float(np.percentile([float(r["calgep_u"]) for r in baron_u if r["cell_type"] == "acinar"], 90))
    ax_a.text(0.0, ac_q90 + 0.45, "64x", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_a.set_xlim(-0.55, len(b_order) - 0.45)
    ax_a.set_ylim(-0.4, 15.6)
    ax_a.set_xticks(np.arange(len(b_order)))
    ax_a.set_xticklabels(b_labels, rotation=32, ha="right", fontsize=8.0)
    ax_a.set_yticks([0, 4, 8, 12])
    ax_a.set_ylabel(r"Novel usage $\|UW\|_2$")
    ax_a.set_title("Pancreas: unseen acinar (15%)")
    panel_tag(ax_a, "a", dx=-0.24, dy=1.05)

    # ==================================================================
    # Panel b (Top-right): Kang PBMC 7-lineage paired Control vs. IFN-beta (U1 & U2)
    # ==================================================================
    gs_b = gridspec.GridSpec(2, 1, left=0.495, right=0.985, top=0.905, bottom=0.565, hspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    k_order = ["CD14+Mono", "FCGR3A+Mono", "Dendritic", "CD4T", "CD8T", "B", "NK"]
    k_labels = ["CD14+", "FCGR3A+", "DC", "CD4+ T", "CD8+ T", "B", "NK"]
    donors_k = sorted({r["donor"] for r in kang_u})

    for ax_p, col_key, stim_col, ylab, ymax, yticks, show_x in [
        (ax_b1, "u1_myeloid", OI_VERMILION, r"$U_1$ (myel.)", 10.5, [0, 5, 10], False),
        (ax_b2, "u2_core_isg", OI_BLUE, r"$U_2$ (ISG)", 6.2, [0, 3, 6], True),
    ]:
        style_open_axes(ax_p, grid_axis=None)
        ax_p.axvline(2.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
        for xi, ct in enumerate(k_order):
            c_don, s_don = [], []
            for did in donors_k:
                vc = [float(r[col_key]) for r in kang_u if r["cell_type"] == ct and r["donor"] == did and r["condition"] == "Control"]
                vs = [float(r[col_key]) for r in kang_u if r["cell_type"] == ct and r["donor"] == did and r["condition"] == "IFN-beta"]
                if len(vc) >= 2 and len(vs) >= 2:
                    mc, ms = float(np.mean(vc)), float(np.mean(vs))
                    c_don.append(mc)
                    s_don.append(ms)
                    ax_p.plot([xi - 0.14, xi + 0.14], [mc, ms], color="#CBD5E1", lw=0.70, zorder=2)
            if c_don:
                ax_p.scatter(np.full(len(c_don), xi - 0.14), c_don, s=11, facecolors="white",
                             edgecolors=OI_SLATE, linewidths=0.75, zorder=3)
                ax_p.scatter(np.full(len(s_don), xi + 0.14), s_don, s=11, color=stim_col,
                             alpha=0.55, linewidths=0, zorder=3)
                # Bold cross-donor mean markers
                mc_all, ms_all = float(np.mean(c_don)), float(np.mean(s_don))
                ax_p.plot([xi - 0.14, xi + 0.14], [mc_all, ms_all], color=INK, lw=1.05, zorder=4)
                ax_p.scatter([xi - 0.14], [mc_all], s=26, facecolors="white", edgecolors=INK, linewidths=1.0, zorder=5)
                ax_p.scatter([xi + 0.14], [ms_all], s=28, color=stim_col, edgecolor="white", linewidths=0.50, zorder=5)

        ax_p.set_xlim(-0.55, len(k_order) - 0.45)
        ax_p.set_ylim(-0.35, ymax)
        ax_p.set_yticks(yticks)
        ax_p.set_ylabel(ylab)
        ax_p.set_xticks(np.arange(len(k_order)))
        if show_x:
            ax_p.set_xticklabels(k_labels, rotation=28, ha="right", fontsize=8.0)
        else:
            ax_p.set_xticklabels([])
            ax_p.tick_params(axis="x", length=0)

    ax_b1.set_title(r"PBMC IFN-$\beta$: donor-paired $U_1$ (myeloid) and $U_2$ (core ISG)")
    h_b = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK, mew=1.0, ms=4.5, label="Control"),
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="white", ms=5.0, label=r"IFN ($U_1$)"),
        Line2D([0], [0], marker="o", color="none", mfc=OI_BLUE, mec="white", ms=5.0, label=r"IFN ($U_2$)"),
    ]
    ax_b1.legend(handles=h_b, loc="upper right", ncol=3, frameon=False, fontsize=8.0,
                 handletextpad=0.22, columnspacing=0.65, borderpad=0.1)
    panel_tag(ax_b1, "b", dx=-0.16, dy=1.10)

    # ==================================================================
    # Bottom Tier (c & d): Tissue-specific heatmaps topped by aligned learned-W strips
    # ==================================================================
    # Panel c: PBMC (left)
    gs_c = gridspec.GridSpec(2, 1, left=0.165, right=0.505, top=0.395, bottom=0.125,
                             height_ratios=[1.15, 2.0], hspace=0.08)
    ax_cw = fig.add_subplot(gs_c[0, 0])
    ax_ce = fig.add_subplot(gs_c[1, 0])

    p_genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in pbmc_hm})
    p_grps = sorted({(int(r["group_idx"]), r["group"]) for r in pbmc_hm})
    mat_pw = np.zeros((2, len(p_genes)), dtype=float)
    mat_pe = np.zeros((len(p_grps), len(p_genes)), dtype=float)
    for r in pbmc_hm:
        gi, yi = int(r["gene_idx"]), int(r["group_idx"])
        mat_pw[0, gi] = float(r["w1_loading"])
        mat_pw[1, gi] = float(r["w2_loading"])
        mat_pe[yi, gi] = float(r["mean_expr"])

    im_w = ax_cw.imshow(mat_pw, aspect="auto", cmap=CMAP_NAVY, vmin=0.0, vmax=0.30, interpolation="nearest")
    ax_cw.axvline(3.5, color="white", lw=1.8)
    ax_cw.axhline(0.5, color="white", lw=1.0)
    ax_cw.set_yticks([0, 1])
    ax_cw.set_yticklabels([r"Learned $W_1$", r"Learned $W_2$"], fontsize=8.0)
    ax_cw.set_xticks([])
    ax_cw.text(1.5, -0.68, "Myeloid IFN", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_cw.text(5.5, -0.68, "Core ISG", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_cw.set_title("PBMC: learned $W$ & expression", pad=16.0)
    style_matrix_axes(ax_cw)
    panel_tag(ax_cw, "c", dx=-0.43, dy=1.24)

    im_e = ax_ce.imshow(mat_pe, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=4.5, interpolation="nearest")
    ax_ce.axvline(3.5, color="white", lw=1.8)
    for k in (0.5, 1.5):
        ax_ce.axhline(k, color="white", lw=1.0)
    ax_ce.set_yticks(np.arange(len(p_grps)))
    ax_ce.set_yticklabels([g[1] for g in p_grps], fontsize=8.0)
    ax_ce.set_xticks(np.arange(len(p_genes)))
    ax_ce.set_xticklabels([g[1] for g in p_genes], rotation=38, ha="right", fontsize=8.0, style="italic")
    style_matrix_axes(ax_ce)

    # Panel d: Pancreas (right)
    gs_d = gridspec.GridSpec(2, 1, left=0.635, right=0.880, top=0.395, bottom=0.125,
                             height_ratios=[0.65, 2.0], hspace=0.10)
    ax_dw = fig.add_subplot(gs_d[0, 0])
    ax_de = fig.add_subplot(gs_d[1, 0])

    b_genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in pan_hm})
    b_grps = sorted({(int(r["group_idx"]), r["group"]) for r in pan_hm})
    mat_bw = np.zeros((1, len(b_genes)), dtype=float)
    mat_be = np.zeros((len(b_grps), len(b_genes)), dtype=float)
    for r in pan_hm:
        gi, yi = int(r["gene_idx"]), int(r["group_idx"])
        mat_bw[0, gi] = float(r["w_loading"])
        mat_be[yi, gi] = float(r["mean_expr"])

    ax_dw.imshow(mat_bw, aspect="auto", cmap=CMAP_NAVY, vmin=0.0, vmax=0.30, interpolation="nearest")
    ax_dw.axvline(3.5, color="white", lw=1.8)
    ax_dw.set_yticks([0])
    ax_dw.set_yticklabels([r"Learned $W$"], fontsize=8.0)
    ax_dw.set_xticks([])
    ax_dw.text(1.5, -0.72, "Unseen acinar", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_dw.text(5.5, -0.72, "Seen pancreas", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_dw.set_title("Pancreas: learned $W$ & expr.", pad=16.0)
    style_matrix_axes(ax_dw)
    panel_tag(ax_dw, "d", dx=-0.46, dy=1.42)

    ax_de.imshow(mat_be, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=4.5, interpolation="nearest")
    ax_de.axvline(3.5, color="white", lw=1.8)
    for k in (0.5, 1.5):
        ax_de.axhline(k, color="white", lw=1.0)
    ax_de.set_yticks(np.arange(len(b_grps)))
    ax_de.set_yticklabels([g[1] for g in b_grps], fontsize=8.0)
    ax_de.set_xticks(np.arange(len(b_genes)))
    ax_de.set_xticklabels([g[1] for g in b_genes], rotation=38, ha="right", fontsize=8.0, style="italic")
    style_matrix_axes(ax_de)

    # Clean stacked dual colorbars on right margin (top: Learned W, bottom: Mean expr.)
    cax_w = fig.add_axes([0.902, 0.328, 0.012, 0.068])
    cb_w = fig.colorbar(im_w, cax=cax_w, extend="max")
    style_colorbar(cb_w, r"$W$", ticks=[0.0, 0.30], labelpad=4.0)

    cax_e = fig.add_axes([0.902, 0.125, 0.012, 0.145])
    cb_e = fig.colorbar(im_e, cax=cax_e, extend="max")
    style_colorbar(cb_e, r"Mean $\log(1+\mathrm{CP10K})$", ticks=[0.0, 2.0, 4.5], labelpad=4.0)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig3")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig3")


if __name__ == "__main__":
    main()
