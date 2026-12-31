"""Fig. 3: Prior-free cross-tissue discovery — symmetric 2x3 UMAPs and cross-tissue marker DotPlot.

Elsevier CBC 190 mm double-column, pure black Arial typography, zero pale-gray subtitles:
  - Row 1 (a-c): Held-out ground truth (Pancreas acinar, PBMC myeloid IFN, PBMC lymphoid IFN).
  - Row 2 (d-f): Identical UMAP coordinates colored solely by unsupervised CalGEP novel usage U.
  - Row 3 (g): Full-width Scanpy-style marker DotPlot matched 1-to-1 to the three modules (PBMC + Pancreas).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from _calgep_style import (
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
    scatter_activity,
    style_colorbar,
    style_matrix_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

OUT = Path(__file__).resolve().parent


def _norm_q(v: np.ndarray, q: float = 98.5) -> np.ndarray:
    return np.clip(v / max(float(np.percentile(v, q)), 1e-6), 0.0, 1.0)


def main() -> None:
    apply_cbc_style()
    baron = load_csv("fig2_baron_acinar_umap.csv")
    kang = load_csv("fig1_kang_dual_umap.csv")
    dot_rows = load_csv("fig3_multitissue_dotplot.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.70))

    # ---- Rows 1 & 2: Strictly symmetric 2 x 3 frameless UMAPs ----
    gs_u = gridspec.GridSpec(2, 3, left=0.084, right=0.892, top=0.900, bottom=0.425, wspace=0.14, hspace=0.24)

    bx = col_float(baron, "expr_u1")
    by = col_float(baron, "expr_u2")
    bct = np.array([r["cell_type"] for r in baron])
    b_unseen = bct == "acinar"
    b_duct = bct == "ductal"
    b_seen = (~b_unseen) & (~b_duct)
    b_u = col_float(baron, "calgep_c_new")

    ax_a = fig.add_subplot(gs_u[0, 0])
    ax_a.scatter(bx[b_seen], by[b_seen], c=QUIET_CELL, s=4.2, alpha=0.84, linewidths=0)
    ax_a.scatter(bx[b_duct], by[b_duct], c=OI_AMBER, s=4.8, alpha=0.90, linewidths=0)
    ax_a.scatter(bx[b_unseen], by[b_unseen], c=OI_VERMILION, s=5.4, alpha=0.92, linewidths=0)
    style_umap_frameless(ax_a, bx, by, show_axes_L=True, pad_frac=0.07)
    ax_a.set_title("Pancreas acinar")
    panel_tag(ax_a, "a", dx=-0.12, dy=1.04)

    ax_d = fig.add_subplot(gs_u[1, 0])
    sc_u = scatter_activity(ax_d, bx, by, _norm_q(b_u), vmax=1.0, s=4.8)
    style_umap_frameless(ax_d, bx, by, show_axes_L=True, pad_frac=0.07)
    ax_d.set_title(r"CalGEP $\mathbf{U}$ (acinar)")
    panel_tag(ax_d, "d", dx=-0.12, dy=1.04)

    kx = col_float(kang, "umap1")
    ky = col_float(kang, "umap2")
    kcond = np.array([r["condition"] for r in kang])
    kct = np.array([r["cell_type"] for r in kang])
    k_mye_s = (kcond != "Control") & np.isin(kct, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"])
    k_lym_s = (kcond != "Control") & (~np.isin(kct, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"]))
    u1_mye = col_float(kang, "prog_myeloid")
    u2_lym = col_float(kang, "prog_lymphoid")

    ax_b = fig.add_subplot(gs_u[0, 1])
    ax_b.scatter(kx[~k_mye_s], ky[~k_mye_s], c=QUIET_CELL, s=3.6, alpha=0.82, linewidths=0)
    ax_b.scatter(kx[k_mye_s], ky[k_mye_s], c=OI_VERMILION, s=4.6, alpha=0.90, linewidths=0)
    style_umap_frameless(ax_b, kx, ky, show_axes_L=False, pad_frac=0.07)
    ax_b.set_title("PBMC IFN-β (myeloid)")
    panel_tag(ax_b, "b", dx=-0.04, dy=1.04)

    ax_e = fig.add_subplot(gs_u[1, 1])
    scatter_activity(ax_e, kx, ky, _norm_q(u1_mye), vmax=1.0, s=4.2)
    style_umap_frameless(ax_e, kx, ky, show_axes_L=False, pad_frac=0.07)
    ax_e.set_title(r"CalGEP $\mathbf{U_1}$ (myeloid)")
    panel_tag(ax_e, "e", dx=-0.04, dy=1.04)

    ax_c = fig.add_subplot(gs_u[0, 2])
    ax_c.scatter(kx[~k_lym_s], ky[~k_lym_s], c=QUIET_CELL, s=3.6, alpha=0.82, linewidths=0)
    ax_c.scatter(kx[k_lym_s], ky[k_lym_s], c=OI_VERMILION, s=4.4, alpha=0.90, linewidths=0)
    style_umap_frameless(ax_c, kx, ky, show_axes_L=False, pad_frac=0.07)
    ax_c.set_title("PBMC IFN-β (lymphoid)")
    panel_tag(ax_c, "c", dx=-0.04, dy=1.04)

    ax_f = fig.add_subplot(gs_u[1, 2])
    scatter_activity(ax_f, kx, ky, _norm_q(u2_lym), vmax=1.0, s=4.2)
    style_umap_frameless(ax_f, kx, ky, show_axes_L=False, pad_frac=0.07)
    ax_f.set_title(r"CalGEP $\mathbf{U_2}$ (core ISG)")
    panel_tag(ax_f, "f", dx=-0.04, dy=1.04)

    fig.text(0.028, 0.788, "Held-out\nground truth", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)
    fig.text(0.028, 0.540, "Unsupervised\nCalGEP U", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)

    leg_h = [
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="none", ms=5.8, label="Target population"),
        Line2D([0], [0], marker="o", color="none", mfc=OI_AMBER, mec="none", ms=5.8, label="Adjacent ductal"),
        Line2D([0], [0], marker="o", color="none", mfc=QUIET_CELL, mec="none", ms=5.8, label="Unperturbed / seen"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.48, 0.985), ncol=3, frameon=False)

    cax_u = fig.add_axes([0.908, 0.435, 0.011, 0.210])
    cb_u = fig.colorbar(sc_u, cax=cax_u)
    style_colorbar(cb_u, "Rel. usage $U$", ticks=[0.0, 0.5, 1.0])

    # ---- Row 3 (g): Full-width Scanpy-style Cross-Tissue Marker DotPlot (PBMC + Pancreas) ----
    gs_dot = gridspec.GridSpec(1, 1, left=0.205, right=0.790, top=0.315, bottom=0.115)
    ax_g = fig.add_subplot(gs_dot[0, 0])

    core_rows = [r for r in dot_rows if int(r["group_idx"]) < 5 and int(r["gene_idx"]) < 12]
    groups = sorted({(int(r["group_idx"]), r["group"]) for r in core_rows})
    genes = sorted({(int(r["gene_idx"]), r["gene"], r["module"]) for r in core_rows})
    n_grp, n_gene = len(groups), len(genes)

    # Re-compute exact per-gene min-max scaled expression across the 5 displayed PBMC & Pancreas groups
    gene_means: dict[int, list[float]] = {}
    for r in core_rows:
        if int(r["present"]) == 1:
            gene_means.setdefault(int(r["gene_idx"]), []).append(float(r["mean_expr"]))
    gene_bounds = {
        gi: (min(vals), max(vals)) for gi, vals in gene_means.items()
    }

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
        lo, hi = gene_bounds[gi]
        sc_val = (float(r["mean_expr"]) - lo) / max(hi - lo, 1e-9) if hi > lo else 1.0
        xs.append(gi)
        ys.append(yi)
        sizes.append(12.0 + 145.0 * pct)
        cols.append(sc_val)

    if na_x:
        ax_g.scatter(na_x, na_y, marker="x", s=18.0, color="#B8C0C8", linewidths=0.80, zorder=2)

    sc_dot = ax_g.scatter(xs, ys, s=sizes, c=cols, cmap=CMAP_SEQ, vmin=0.0, vmax=1.0,
                          edgecolor=INK, linewidth=0.50, zorder=4)

    ax_g.axhline(2.5, color="#D1D5DB", lw=0.75, zorder=1)
    for vsep in (3.5, 7.5):
        ax_g.axvline(vsep, color="#D1D5DB", lw=0.75, zorder=1)

    ax_g.set_xlim(-0.6, n_gene - 0.4)
    ax_g.set_ylim(n_grp - 0.45, -0.55)
    ax_g.set_xticks(np.arange(n_gene))
    ax_g.set_xticklabels([g[1] for g in genes], rotation=38, ha="right", fontsize=8.0, style="italic")
    ax_g.set_yticks(np.arange(n_grp))
    ax_g.set_yticklabels([g[1] for g in groups], fontsize=8.2)
    style_matrix_axes(ax_g)

    for mlbl, mx in [("Myeloid IFN", 1.5), ("Core ISG", 5.5), ("Unseen acinar", 9.5)]:
        ax_g.text(mx, -0.78, mlbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    panel_tag(ax_g, "g", dx=-0.257, dy=1.12)

    cax_d = fig.add_axes([0.812, 0.118, 0.011, 0.195])
    cb_d = fig.colorbar(sc_dot, cax=cax_d)
    style_colorbar(cb_d, "Scaled expr.", ticks=[0.0, 0.5, 1.0])

    ax_sz = fig.add_axes([0.880, 0.098, 0.116, 0.228])
    ax_sz.axis("off")
    ax_sz.text(0.45, 0.99, "Expressing", ha="center", va="top", fontsize=8.0, fontweight="bold", color=INK)
    for y_s, pct_v, lbl_s in [(0.77, 0.25, "25%"), (0.54, 0.60, "60%"), (0.31, 1.00, "100%")]:
        ax_sz.scatter([0.16], [y_s], s=12.0 + 145.0 * pct_v, color="#B0B8C1", edgecolor=INK, lw=0.50)
        ax_sz.text(0.42, y_s, lbl_s, ha="left", va="center", fontsize=7.6, color=INK)
    ax_sz.scatter([0.16], [0.11], marker="x", s=18.0, color="#B8C0C8", linewidths=0.80)
    ax_sz.text(0.42, 0.11, "Unprofiled", ha="left", va="center", fontsize=7.3, color=INK)
    ax_sz.text(0.06, -0.05, "Blank: <1.5%", ha="left", va="center", fontsize=7.2, color=INK)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(-0.14, 1.04)

    fig.savefig(OUT / "Fig4_crosstissue_discovery.pdf")
    sync_manuscript_copy(fig, OUT / "Fig4_crosstissue_discovery.pdf", "Fig4")
    plt.close(fig)


if __name__ == "__main__":
    main()
