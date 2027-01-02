"""Fig. 3 (CILS & CBC): Cross-tissue lineage usage separation and pancreas learned-W vs. raw expression.

Clean asymmetric two-column figure with zero decorative UMAPs and zero duplication of Fig. 2d's
PBMC W1/W2 block (190.0 x 114.0 mm; strict 10/9/8 pt pure-black Arial, zero gridlines):
  - Left column (Pancreas unseen acinar holdout, 15%):
    a. Six-lineage physical novel usage ||UW||_2 (subsampled single cells + IQR box + 10-90th
       whiskers + individual donor means for donors with >=3 cells in each lineage).
    b. Pancreas raw mean log(1+CP10K) expression (Acinar, Ductal, Endocrine across 4 unseen acinar
       + 2 seen ductal + 2 seen endocrine markers) topped by aligned learned W loadings (0 on seen).
  - Right column (PBMC IFN-beta 8-donor split):
    c. Seven-lineage donor-paired Control vs. IFN-beta physical usages stacked cleanly for U_1
       (myeloid chemokine) and U_2 (pan-lineage core ISG), complementing the W loadings in Fig. 2d.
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
    pan_hm = load_csv("fig3_pancreas_heatmap.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 4.50))

    # ==================================================================
    # Panel a (Top-left): Baron Pancreas 6-lineage physical usage ||UW||_2
    # ==================================================================
    gs_a = gridspec.GridSpec(1, 1, left=0.088, right=0.455, top=0.915, bottom=0.565)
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

        # Subsampled single cells behind IQR box so separation & density stay crisp in print
        sub = rng.choice(vals, size=min(90, len(vals)), replace=False)
        ax_a.scatter(xi + rng.uniform(-0.20, 0.20, size=len(sub)), np.clip(sub, 0.0, 14.8),
                     s=3.2, color=col, alpha=0.28, linewidths=0, zorder=1)

        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_a.vlines(xi, q10, q90, color=INK, lw=0.80, zorder=2)
        ax_a.add_patch(Rectangle(
            (xi - 0.23, q25), 0.46, max(q75 - q25, 0.14),
            facecolor=("#FBEBE9" if is_ac else "#EDF3F8"),
            edgecolor=INK, linewidth=0.70, zorder=3,
        ))
        ax_a.hlines(q50, xi - 0.23, xi + 0.23, color=INK, lw=1.35, zorder=4)

        # Overlay donor means for donors contributing >=3 cells to this lineage
        d_means = []
        for did in donors_b:
            dv = [float(r["calgep_u"]) for r in baron_u if r["cell_type"] == ct and r["donor"] == did]
            if len(dv) >= 3:
                d_means.append(float(np.mean(dv)))
        if d_means:
            jit = np.linspace(-0.11, 0.11, len(d_means)) if len(d_means) > 1 else np.array([0.0])
            ax_a.scatter(xi + jit, d_means, s=22, color=col, edgecolor="white",
                         linewidths=0.50, zorder=5)

    ax_a.axvline(0.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ac_vals = np.array([float(r["calgep_u"]) for r in baron_u if r["cell_type"] == "acinar"])
    non_ac_vals = np.array([float(r["calgep_u"]) for r in baron_u if r["cell_type"] != "acinar"])
    ac_q90 = float(np.percentile(ac_vals, 90))
    fold_ratio = int(round(float(ac_vals.mean()) / max(float(non_ac_vals.mean()), 1e-12)))
    ax_a.text(0.0, ac_q90 + 0.55, f"{fold_ratio}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_a.set_xlim(-0.55, len(b_order) - 0.45)
    ax_a.set_ylim(-0.4, 15.6)
    ax_a.set_xticks(np.arange(len(b_order)))
    ax_a.set_xticklabels(b_labels, rotation=30, ha="right", fontsize=8.0)
    ax_a.set_yticks([0, 4, 8, 12])
    ax_a.set_ylabel(r"Novel usage $\|UW\|_2$")
    ax_a.set_title("Pancreas: unseen acinar (15%)")
    panel_tag(ax_a, "a", dx=-0.21, dy=1.05)

    # ==================================================================
    # Panel b (Bottom-left): Pancreas learned W strip + raw expression
    # ==================================================================
    gs_b = gridspec.GridSpec(2, 1, left=0.145, right=0.438, top=0.385, bottom=0.135,
                             height_ratios=[0.65, 2.0], hspace=0.11)
    ax_bw = fig.add_subplot(gs_b[0, 0])
    ax_be = fig.add_subplot(gs_b[1, 0])

    b_genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in pan_hm})
    b_grps = sorted({(int(r["group_idx"]), r["group"]) for r in pan_hm})
    mat_bw = np.zeros((1, len(b_genes)), dtype=float)
    mat_be = np.zeros((len(b_grps), len(b_genes)), dtype=float)
    for r in pan_hm:
        gi, yi = int(r["gene_idx"]), int(r["group_idx"])
        mat_bw[0, gi] = float(r["w_loading"])
        mat_be[yi, gi] = float(r["mean_expr"])

    im_w = ax_bw.imshow(mat_bw, aspect="auto", cmap=CMAP_NAVY, vmin=0.0, vmax=0.35, interpolation="nearest")
    ax_bw.axvline(3.5, color="white", lw=1.8)
    ax_bw.set_yticks([0])
    ax_bw.set_yticklabels([r"Learned $W$"], fontsize=8.0)
    ax_bw.set_xticks([])
    ax_bw.text(1.5, -0.72, "Unseen acinar", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_bw.text(5.5, -0.72, "Seen pancreas", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_bw.set_title("Pancreas: learned $W$ & expr.", pad=15.0)
    style_matrix_axes(ax_bw)
    panel_tag(ax_bw, "b", dx=-0.42, dy=1.42)

    im_e = ax_be.imshow(mat_be, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=4.0, interpolation="nearest")
    ax_be.axvline(3.5, color="white", lw=1.8)
    for k in (0.5, 1.5):
        ax_be.axhline(k, color="white", lw=1.0)
    ax_be.set_yticks(np.arange(len(b_grps)))
    ax_be.set_yticklabels(["Acinar*", "Ductal", "Endocrine"], fontsize=8.0)
    ax_be.set_xticks(np.arange(len(b_genes)))
    ax_be.set_xticklabels([g[1] for g in b_genes], rotation=38, ha="right", fontsize=8.0, style="italic")
    style_matrix_axes(ax_be)

    # Stacked compact colorbars tucked neatly between left and right columns
    cax_w = fig.add_axes([0.450, 0.322, 0.011, 0.063])
    cb_w = fig.colorbar(im_w, cax=cax_w)
    style_colorbar(cb_w, r"$W$", ticks=[0.0, 0.35], labelpad=3.5)

    cax_e = fig.add_axes([0.450, 0.135, 0.011, 0.145])
    cb_e = fig.colorbar(im_e, cax=cax_e, extend="max")
    style_colorbar(cb_e, r"Mean expr.", ticks=[0.0, 2.0, 4.0], labelpad=3.5)

    # ==================================================================
    # Panel c (Right column, full height): Kang PBMC 8-donor paired U1 & U2
    # ==================================================================
    gs_c = gridspec.GridSpec(2, 1, left=0.610, right=0.985, top=0.915, bottom=0.135, hspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    k_order = ["CD14+Mono", "FCGR3A+Mono", "Dendritic", "CD4T", "CD8T", "B", "NK"]
    k_labels = ["CD14+", "FCGR3A+", "DC", "CD4+ T", "CD8+ T", "B", "NK"]
    donors_k = sorted({r["donor"] for r in kang_u})

    for ax_p, col_key, stim_col, ylab, ymax, yticks, show_x in [
        (ax_c1, "u1_myeloid", OI_VERMILION, r"$U_1$ (myeloid)", 10.5, [0, 5, 10], False),
        (ax_c2, "u2_core_isg", OI_BLUE, r"$U_2$ (core ISG)", 6.2, [0, 3, 6], True),
    ]:
        style_open_axes(ax_p, grid_axis=None)
        ax_p.axvline(2.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
        for xi, ct in enumerate(k_order):
            c_don, s_don = [], []
            for did in donors_k:
                vc = [float(r[col_key]) for r in kang_u
                      if r["cell_type"] == ct and r["donor"] == did and r["condition"] == "Control"]
                vs = [float(r[col_key]) for r in kang_u
                      if r["cell_type"] == ct and r["donor"] == did and r["condition"] == "IFN-beta"]
                if len(vc) >= 2 and len(vs) >= 2:
                    mc, ms = float(np.mean(vc)), float(np.mean(vs))
                    c_don.append(mc)
                    s_don.append(ms)
                    ax_p.plot([xi - 0.15, xi + 0.15], [mc, ms], color="#CBD5E1", lw=0.75, zorder=2)
            if c_don:
                ax_p.scatter(np.full(len(c_don), xi - 0.15), c_don, s=13, facecolors="white",
                             edgecolors=OI_SLATE, linewidths=0.75, zorder=3)
                ax_p.scatter(np.full(len(s_don), xi + 0.15), s_don, s=13, color=stim_col,
                             alpha=0.55, linewidths=0, zorder=3)
                mc_all, ms_all = float(np.mean(c_don)), float(np.mean(s_don))
                ax_p.plot([xi - 0.15, xi + 0.15], [mc_all, ms_all], color=INK, lw=1.10, zorder=4)
                ax_p.scatter([xi - 0.15], [mc_all], s=28, facecolors="white", edgecolors=INK, linewidths=1.05, zorder=5)
                ax_p.scatter([xi + 0.15], [ms_all], s=30, color=stim_col, edgecolor="white", linewidths=0.50, zorder=5)

        ax_p.set_xlim(-0.55, len(k_order) - 0.45)
        ax_p.set_ylim(-0.35, ymax)
        ax_p.set_yticks(yticks)
        ax_p.set_ylabel(ylab)
        ax_p.set_xticks(np.arange(len(k_order)))
        if show_x:
            ax_p.set_xticklabels(k_labels, rotation=30, ha="right", fontsize=8.0)
        else:
            ax_p.set_xticklabels([])
            ax_p.tick_params(axis="x", length=0)

    ax_c1.set_title(r"PBMC IFN-$\beta$: 8-donor paired $U_1$ and $U_2$")
    h_c = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK, mew=1.0, ms=4.8, label="Control"),
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="white", ms=5.2, label=r"IFN ($U_1$)"),
        Line2D([0], [0], marker="o", color="none", mfc=OI_BLUE, mec="white", ms=5.2, label=r"IFN ($U_2$)"),
    ]
    ax_c1.legend(handles=h_c, loc="upper right", ncol=1, frameon=False, fontsize=8.0,
                 handletextpad=0.25, borderpad=0.1, labelspacing=0.25)
    panel_tag(ax_c1, "c", dx=-0.18, dy=1.05)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig3")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig3")


if __name__ == "__main__":
    main()
