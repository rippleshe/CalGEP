"""Fig. S2 (CILS & CBC Supplementary): Three-scenario NB single-cell assumption-breaking stress tests.

Single-row three-panel breaking-point figure (190.0 x 84.0 mm; strict 10/9/8 pt pure-black Arial,
zero background gridlines, zero spaghetti line clutter):
  - a (Nonlinear Michaelis-Menten saturation): Grouped point-interval active-cell C* NRMSE
    (mean +/- SD, 5 seeds) across 0%-80% reference-marker rate compression for Closed-NNLS,
    Unreg. (beta = 0), Fixed-H MCR-ALS, and CalGEP (beta = 1); matched-protocol nulls stay 0/25
    and rank stays exact 1.0 across all 25 perturbed runs.
  - b (Extreme sparsity & ultra-low UMI depth): 4 x 3 deep-navy phase diagram across median UMI
    depth {4000, 1000, 500, 200} and NB dispersion {0.35, 0.80, 1.50}, coloring single-cell
    novelty PR-AUC with exact detection count (k/5) and PR-AUC in every cell (breaking cliff
    framed at 200 UMI, disp = 1.50; null FP = 0/60 across all 12 cells).
  - c (Collinear donor batch x affected-donor sparsity): 4 x 4 deep-navy phase diagram across
    affected query donors m/8 in {8/8, 4/8, 2/8, 1/8} and batch-W* cosine rho in {0.0, 0.3,
    0.6, 0.9}, coloring detection rate (%) with exact k/5 and mean cos(W, W*) in every cell
    (pure donor-batch null m = 0 stays 0/20 for Donor-Block CalGEP vs. 8/20 cell-level and
    20/20 ScreeNOT).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CBC_FULL_IN,
    CMAP_NAVY,
    INK,
    OI_AMBER,
    OI_BLUE,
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
OUT_LOCAL_PDF = FIG_DIR / "FigS2_breaking_points.pdf"


def main() -> None:
    apply_cbc_style()

    sat_rows = load_csv("figs2_stress_saturation.csv")
    spa_rows = load_csv("figs2_stress_sparsity.csv")
    col_rows = load_csv("figs2_stress_collinear_batch.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.30))

    # ==================================================================
    # Panel a (Left): Nonlinear saturation C* NRMSE point-interval across 0%-80%
    # ==================================================================
    gs_a = gridspec.GridSpec(1, 1, left=0.075, right=0.325, top=0.845, bottom=0.205)
    ax_a = fig.add_subplot(gs_a[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    comp_levels = [0.0, 0.2, 0.5, 0.7, 0.8]
    x_idx = np.arange(len(comp_levels), dtype=float)
    sat_pos = [r for r in sat_rows if r["mode"] == "matched_protocol" and int(r["k_new_true"]) == 1]

    solver_specs = [
        ("nnls_c_nrmse", "Closed-NNLS", INK, "o", -0.24, True),
        ("beta0_c_nrmse", r"Unreg. ($\beta=0$)", OI_AMBER, "^", -0.08, False),
        ("mcr_c_nrmse", "MCR-ALS", OI_VERMILION, "D", +0.08, False),
        ("calgep_c_nrmse", r"CalGEP ($\beta=1$)", OI_BLUE, "o", +0.24, False),
    ]

    for col_key, lbl, col, mk, dx, hollow in solver_specs:
        means, sds = [], []
        for cv in comp_levels:
            vals = np.array([float(r[col_key]) for r in sat_pos if abs(float(r["comp_frac"]) - cv) < 1e-6])
            means.append(float(vals.mean()))
            sds.append(float(vals.std(ddof=1)))
        if hollow:
            ax_a.errorbar(
                x_idx + dx, means, yerr=sds, fmt=mk, color=col,
                mfc="white", mec=col, mew=1.0, ms=4.5, elinewidth=0.85, capsize=1.8,
                zorder=3, label=lbl,
            )
        else:
            is_cg = col_key == "calgep_c_nrmse"
            ax_a.errorbar(
                x_idx + dx, means, yerr=sds, fmt=mk, color=col,
                mfc=col, mec="white", mew=0.45, ms=5.2 if is_cg else 4.4,
                elinewidth=0.95 if is_cg else 0.85, capsize=1.8,
                zorder=5 if is_cg else 4, label=lbl,
            )

    ax_a.set_xlim(-0.55, len(comp_levels) - 0.45)
    ax_a.set_ylim(0.12, 0.43)
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels(["0%", "20%", "50%", "70%", "80%"], fontsize=8.0)
    ax_a.set_yticks([0.15, 0.25, 0.35])
    ax_a.set_xlabel("Marker rate compression")
    ax_a.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax_a.set_title("Nonlinear saturation")
    ax_a.legend(
        loc="upper right", ncol=2, frameon=False, fontsize=8.0,
        handletextpad=0.20, columnspacing=0.45, borderpad=0.1, labelspacing=0.20,
    )
    panel_tag(ax_a, "a", dx=-0.26, dy=1.06)

    # ==================================================================
    # Panel b (Center): Extreme sparsity 4 x 3 phase diagram (UMI x dispersion)
    # ==================================================================
    gs_b = gridspec.GridSpec(1, 1, left=0.412, right=0.566, top=0.845, bottom=0.205)
    ax_b = fig.add_subplot(gs_b[0, 0])

    umi_order = [4000, 1000, 500, 200]
    disp_order = [0.35, 0.80, 1.50]
    spa_pos = [r for r in spa_rows if r["knn_setting"] == "knn_15" and int(r["k_new_true"]) == 1]

    mat_pr = np.zeros((len(umi_order), len(disp_order)), dtype=float)
    mat_det_b = np.zeros((len(umi_order), len(disp_order)), dtype=int)
    for yi, umi in enumerate(umi_order):
        for xi, disp in enumerate(disp_order):
            sub = [r for r in spa_pos if int(r["median_umi"]) == umi and abs(float(r["dispersion"]) - disp) < 1e-6]
            mat_pr[yi, xi] = float(np.mean([float(r["calgep_prauc"]) for r in sub]))
            mat_det_b[yi, xi] = int(sum(int(r["calgep_trig"]) for r in sub))

    im_b = ax_b.imshow(mat_pr, cmap=CMAP_NAVY, vmin=0.20, vmax=1.00, aspect="auto", interpolation="nearest")
    for k in range(len(umi_order) - 1):
        ax_b.axhline(k + 0.5, color="white", lw=1.2)
    for k in range(len(disp_order) - 1):
        ax_b.axvline(k + 0.5, color="white", lw=1.2)

    # Frame the breaking cell (200 UMI, disp=1.50) crisply
    ax_b.add_patch(Rectangle(
        (2 - 0.46, 3 - 0.46), 0.92, 0.92,
        fill=False, edgecolor=OI_VERMILION, linewidth=1.25, zorder=5,
    ))

    for yi in range(len(umi_order)):
        for xi in range(len(disp_order)):
            pr_v = mat_pr[yi, xi]
            det_v = mat_det_b[yi, xi]
            tcol = "white" if pr_v >= 0.65 else INK
            ax_b.text(
                xi, yi, f"{det_v}/5\n{pr_v:.2f}", ha="center", va="center",
                fontsize=8.0, fontweight=("bold" if det_v < 5 else "normal"),
                color=tcol, linespacing=1.02, zorder=6,
            )

    ax_b.set_xticks(np.arange(len(disp_order)))
    ax_b.set_xticklabels(["0.35", "0.80", "1.50"], fontsize=8.0)
    ax_b.set_yticks(np.arange(len(umi_order)))
    ax_b.set_yticklabels(["4,000", "1,000", "500", "200"], fontsize=8.0)
    ax_b.set_xlabel("NB dispersion")
    ax_b.set_ylabel("Median UMI / cell")
    ax_b.set_title("Depth vs. dispersion")
    style_matrix_axes(ax_b)
    panel_tag(ax_b, "b", dx=-0.42, dy=1.06)

    cax_b = fig.add_axes([0.576, 0.205, 0.010, 0.640])
    cb_b = fig.colorbar(im_b, cax=cax_b)
    style_colorbar(cb_b, "PR-AUC", ticks=[0.2, 0.6, 1.0], labelpad=2.5)

    # ==================================================================
    # Panel c (Right): Collinear donor batch x affected donors (4 x 4 phase diagram)
    # ==================================================================
    gs_c = gridspec.GridSpec(1, 1, left=0.735, right=0.916, top=0.845, bottom=0.205)
    ax_c = fig.add_subplot(gs_c[0, 0])

    m_order = [8, 4, 2, 1]
    rho_order = [0.0, 0.3, 0.6, 0.9]
    mat_det_pct = np.zeros((len(m_order), len(rho_order)), dtype=float)
    mat_det_c = np.zeros((len(m_order), len(rho_order)), dtype=int)
    mat_cos_c = np.zeros((len(m_order), len(rho_order)), dtype=float)

    for yi, m_aff in enumerate(m_order):
        for xi, rho in enumerate(rho_order):
            sub = [r for r in col_rows if int(r["m_affected"]) == m_aff and abs(float(r["rho_batch"]) - rho) < 1e-6]
            n_det = int(sum(int(r["calgep_trig"]) for r in sub))
            mat_det_c[yi, xi] = n_det
            mat_det_pct[yi, xi] = 100.0 * n_det / max(len(sub), 1)
            mat_cos_c[yi, xi] = float(np.mean([float(r["calgep_w_cos"]) for r in sub]))

    im_c = ax_c.imshow(mat_det_pct, cmap=CMAP_NAVY, vmin=0.0, vmax=100.0, aspect="auto", interpolation="nearest")
    for k in range(len(m_order) - 1):
        ax_c.axhline(k + 0.5, color="white", lw=1.2)
    for k in range(len(rho_order) - 1):
        ax_c.axvline(k + 0.5, color="white", lw=1.2)

    for yi in range(len(m_order)):
        for xi in range(len(rho_order)):
            det_v = mat_det_c[yi, xi]
            pct_v = mat_det_pct[yi, xi]
            cos_v = mat_cos_c[yi, xi]
            tcol = "white" if pct_v >= 55.0 else INK
            cell_txt = f"{det_v}/5\n{cos_v:.2f}" if det_v > 0 else "0/5\n—"
            ax_c.text(
                xi, yi, cell_txt, ha="center", va="center",
                fontsize=8.0, fontweight=("bold" if det_v >= 4 else "normal"),
                color=tcol, linespacing=1.02, zorder=6,
            )

    ax_c.set_xticks(np.arange(len(rho_order)))
    ax_c.set_xticklabels(["0.0", "0.3", "0.6", "0.9"], fontsize=8.0)
    ax_c.set_yticks(np.arange(len(m_order)))
    ax_c.set_yticklabels(["8/8", "4/8", "2/8", "1/8"], fontsize=8.0)
    ax_c.set_xlabel(r"Batch–$W^*$ cosine $\rho_{\mathrm{batch}}$")
    ax_c.set_ylabel(r"Affected donors $D_{\mathrm{aff}}$")
    ax_c.set_title("Collinear donor batch")
    style_matrix_axes(ax_c)
    panel_tag(ax_c, "c", dx=-0.31, dy=1.06)

    cax_c = fig.add_axes([0.926, 0.205, 0.010, 0.640])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    style_colorbar(cb_c, "Detection (%)", ticks=[0, 50, 100], labelpad=2.5)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "FigS2")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC FigS2")


if __name__ == "__main__":
    main()
