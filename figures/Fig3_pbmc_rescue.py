"""Fig. 3 (CILS & CBC): Kang PBMC within-lineage coordinate mitigation, factorial separation, donor drift & de-theft.

All four panels operate at unified reference rank K = 10 (190 mm double-column, zero UMAP spam):
  a. Five-seed pure-stimulated PBMC monocyte precision-recall & F1 trade-off across five frozen-H solvers.
  b. Five-seed 2x2 factorial coexisting shift + leakage Pareto scatter (shift magnitude retained vs. C* error cut).
  c. Paired 8-donor LODO centroid drift mitigation (Mixed 50%) vs. training-fitted Centroid Shrinkage & Fixed-H MCR-ALS.
  d. Five-method novel dictionary W loading heatmap (including Fixed-H MCR-ALS) showing reference-marker de-theft.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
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
    OI_BLUE,
    OI_SLATE,
    OI_TEAL,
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
OUT_LOCAL_PDF = FIG_DIR / "Fig3_pbmc_rescue.pdf"


def main() -> None:
    apply_cbc_style()

    pr_rows = load_csv("fig3_monocyte_pr_audit.csv")
    fac_rows = load_csv("fig3_factorial_2x2.csv")
    lodo_rows = [r for r in load_csv("fig3_lodo_repair_vs_shrinkage.csv") if r["scenario"] == "Mixed50"]
    hn_rows = load_csv("fig3_4method_hn.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.80))

    # ------------------------------------------------------------------
    # Panel a: Five-seed myeloid lineage F1 & overall accuracy trade-off
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpec(1, 1, left=0.140, right=0.495, top=0.925, bottom=0.585)
    ax_a = fig.add_subplot(gs_a[0, 0])
    style_open_axes(ax_a, grid_axis="x")

    metrics = [
        ("cd14_f1", "CD14+ Mono F1"),
        ("fcgr3a_f1", "FCGR3A+ Mono F1"),
        ("macro_f1", "7-lineage Macro-F1"),
        ("micro_f1", "Micro-Accuracy"),
    ]
    method_specs = [
        ("CalGEP_Beta1", r"CalGEP ($\beta=1$)", OI_BLUE, "o", +0.26),
        ("Joint_MU_Gated", "Joint-MU (gated)", OI_TEAL, "D", +0.13),
        ("Fixed_H_MCR_ALS_Gated", "Fixed-$H$ MCR-ALS", OI_VERMILION, "s", 0.00),
        ("CalGEP_Beta0", r"Unreg. ($\beta=0$)", OI_AMBER, "^", -0.13),
        ("Closed_NNLS", "Closed-NNLS", OI_SLATE, "X", -0.26),
    ]

    y_base = np.arange(len(metrics), dtype=np.float64)[::-1]
    for sep in (0.5, 1.5, 2.5):
        ax_a.plot([0.46, 0.93], [sep, sep], color="#E2E8F0", lw=0.65, zorder=1)

    for m_key, m_lbl, col, mk, dy in method_specs:
        sub = [r for r in pr_rows if r["method"] == m_key]
        means, ses = [], []
        for col_k, _ in metrics:
            v = np.array([float(r[col_k]) for r in sub], dtype=np.float64)
            means.append(float(np.mean(v)))
            ses.append(float(np.std(v, ddof=1) / np.sqrt(len(v))))
        ys = y_base + dy
        mfc = "white" if m_key == "Fixed_H_MCR_ALS_Gated" else col
        ax_a.errorbar(
            means, ys, xerr=ses, fmt=mk, color=col, mfc=mfc, mec=col, mew=1.15 if mfc == "white" else 0.5,
            ms=4.8 if m_key == "CalGEP_Beta1" else 4.2, elinewidth=1.0, capsize=1.8, linestyle="none",
            label=m_lbl, zorder=6 if m_key == "CalGEP_Beta1" else 4,
        )

    ax_a.set_yticks(y_base)
    ax_a.set_yticklabels([m[1] for m in metrics], fontsize=7.8)
    ax_a.set_xlim(0.0, 0.93)
    ax_a.set_ylim(-0.55, 3.55)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel("Score (5-seed mean ± SE, $K = 10$)")
    ax_a.set_title("Myeloid rescue vs. marker-theft trade-off")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, facecolor="white",
        edgecolor="#E2E8F0", framealpha=0.95, fontsize=7.2, labelspacing=0.22, handletextpad=0.25,
    )
    panel_tag(ax_a, "a", dx=-0.34, dy=1.05)

    # ------------------------------------------------------------------
    # Panel b: 2x2 factorial coexisting shift + leakage Pareto scatter
    # ------------------------------------------------------------------
    gs_b = gridspec.GridSpec(1, 1, left=0.595, right=0.980, top=0.925, bottom=0.585)
    ax_b = fig.add_subplot(gs_b[0, 0])
    style_open_axes(ax_b, grid_axis="both")

    coex = [r for r in fac_rows if r["regime"] == "Coexisting_Shift_Leakage"]
    ax_b.axhline(0.0, color="#64748B", lw=0.75, ls="--", zorder=1)

    fac_specs = [
        ("CalGEP_Beta1", r"CalGEP ($\beta=1$)", OI_BLUE, "o", (0.0, 3.2), "center", "bottom"),
        ("Fixed_H_MCR_ALS_Gated", "Fixed-$H$\nMCR-ALS", OI_VERMILION, "s", (-1.8, 1.5), "right", "bottom"),
        ("Joint_MU_Gated", "Joint-MU", OI_TEAL, "D", (0.4, 2.4), "left", "bottom"),
        ("CalGEP_Beta0", r"Unreg. ($\beta=0$)", OI_AMBER, "^", (1.6, -0.5), "left", "center"),
        ("Centroid_Shrink_Control", "Centroid shrink", OI_SLATE, "v", (-1.2, 2.8), "right", "bottom"),
        ("Closed_NNLS", "Closed-NNLS", INK, "X", (0.0, -3.0), "center", "top"),
    ]
    for m_key, m_lbl, col, mk, (dx, dy), ha_s, va_s in fac_specs:
        sub = [r for r in coex if r["method"] == m_key]
        xv = np.array([float(r["shift_retained_pct"]) for r in sub], dtype=np.float64)
        yv = np.array([float(r["l2_red_vs_nnls_pct"]) for r in sub], dtype=np.float64)
        xm, xs = float(np.mean(xv)), float(np.std(xv, ddof=1) / np.sqrt(len(xv)))
        ym, ys = float(np.mean(yv)), float(np.std(yv, ddof=1) / np.sqrt(len(yv)))
        mfc = "white" if m_key == "Fixed_H_MCR_ALS_Gated" else col
        ax_b.errorbar(
            xm, ym, xerr=xs, yerr=ys, fmt=mk, color=col, mfc=mfc, mec=col,
            mew=1.25 if mfc == "white" else 0.5, ms=5.8 if m_key == "CalGEP_Beta1" else 4.8,
            elinewidth=1.0, capsize=2.0, zorder=6 if m_key == "CalGEP_Beta1" else 4,
        )
        ax_b.text(
            xm + dx, ym + dy, m_lbl, ha=ha_s, va=va_s, fontsize=7.4,
            fontweight="bold" if m_key == "CalGEP_Beta1" else "normal", color=INK,
        )

    ax_b.set_xlim(27.0, 69.0)
    ax_b.set_ylim(-8.5, 48.5)
    ax_b.set_xticks([30, 40, 50, 60])
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_xlabel("Genuine reference shift retained (%)")
    ax_b.set_ylabel(r"Active-cell $C^*$ error cut (%)")
    ax_b.set_title("Coexisting shift & leakage (2×2 factorial)")
    panel_tag(ax_b, "b", dx=-0.18, dy=1.05)

    # ------------------------------------------------------------------
    # Panel c: Paired 8-donor LODO drift repair vs. controls (K = 10)
    # ------------------------------------------------------------------
    gs_c = gridspec.GridSpec(1, 1, left=0.088, right=0.388, top=0.405, bottom=0.115)
    ax_c = fig.add_subplot(gs_c[0, 0])
    style_open_axes(ax_c, grid_axis="x")

    donors = sorted({r["donor"] for r in lodo_rows})
    piv: dict[str, dict[str, float]] = {d: {} for d in donors}
    for r in lodo_rows:
        piv[r["donor"]][r["method"]] = float(r["paired_drift_l2"])
    donors.sort(key=lambda d: piv[d]["Closed_NNLS"])

    y_pos = np.arange(len(donors))
    nnls_v = np.array([piv[d]["Closed_NNLS"] for d in donors])
    cal_v = np.array([piv[d]["CalGEP_Beta1"] for d in donors])
    shr_v = np.array([piv[d]["Centroid_Shrink_Control"] for d in donors])
    mcr_v = np.array([piv[d]["Fixed_H_MCR_ALS_Gated"] for d in donors])
    d_lbls = [f"D{d}" for d in donors]

    for yi, x0, x1 in zip(y_pos, nnls_v, cal_v):
        ax_c.annotate(
            "", xy=(x1, yi), xytext=(x0, yi),
            arrowprops=dict(arrowstyle="-|>", color="#5A6B7C", lw=0.95, mutation_scale=6.5, shrinkA=4.5, shrinkB=4.5),
            zorder=3,
        )
    ax_c.scatter(shr_v, y_pos, s=22, marker="v", facecolors="white", edgecolors=OI_SLATE, lw=0.95, label="Shrink (−5%)", zorder=4)
    ax_c.scatter(mcr_v, y_pos, s=23, marker="s", facecolors="white", edgecolors=OI_VERMILION, lw=1.05, label="MCR-ALS (−23%)", zorder=5)
    ax_c.scatter(nnls_v, y_pos, s=26, marker="X", color=INK, edgecolors="white", lw=0.35, label="Closed-NNLS", zorder=6)
    ax_c.scatter(cal_v, y_pos, s=30, marker="o", color=OI_BLUE, edgecolors="white", lw=0.45, label="CalGEP (−33%)", zorder=7)

    ax_c.text(1.62, 6.75, "8/8 donors\nP = 0.0078", ha="left", va="top", fontsize=7.3, fontweight="bold", color=INK)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(d_lbls, fontsize=7.8)
    ax_c.set_xlim(1.55, 4.10)
    ax_c.set_ylim(-0.6, 8.2)
    ax_c.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c.set_xlabel(r"Held-out donor centroid drift ($L_2$)")
    ax_c.set_title("Paired LODO donor drift ($K = 10$)", pad=28.0)
    ax_c.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=2, frameon=False,
        fontsize=7.2, handletextpad=0.22, columnspacing=0.55, labelspacing=0.18,
    )
    panel_tag(ax_c, "c", dx=-0.24, dy=1.22)

    # ------------------------------------------------------------------
    # Panel d: Five-method novel dictionary W & reference-marker theft
    # ------------------------------------------------------------------
    gs_d = gridspec.GridSpec(1, 1, left=0.548, right=0.910, top=0.405, bottom=0.115)
    ax_d = fig.add_subplot(gs_d[0, 0])

    methods = [
        ("CalGEP", r"CalGEP ($\beta=1$)"),
        ("FixedHMCR", "Fixed-$H$ MCR-ALS"),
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
        row_lbls.append(f"{mlbl} $W_1$")
        row_lbls.append(f"{mlbl} $W_2$")

    im = ax_d.imshow(mat, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=0.30, interpolation="nearest")
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_d.axhline(sep, color="white", lw=1.6)
    ax_d.axvline(n_ifn - 0.5, color="white", lw=2.0)
    ax_d.axvline(n_ifn - 0.5, color=INK, ls="--", lw=0.90)
    ax_d.axvline(3.5, color="white", lw=1.6)

    ax_d.set_yticks(np.arange(2 * len(methods)))
    ax_d.set_yticklabels(row_lbls, fontsize=7.0)
    ax_d.set_xticks(np.arange(len(genes)))
    ax_d.set_xticklabels(genes, rotation=48, ha="right", fontsize=7.2, style="italic")

    ax_d.text(1.5, -0.78, "Myeloid", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax_d.text(5.5, -0.78, "Core ISG", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax_d.text(n_ifn + (len(genes) - n_ifn - 1) / 2, -0.78, "Reference backbone",
              ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    ax_d.set_title("Novel dictionary $W$ & marker theft", pad=17.5)
    style_matrix_axes(ax_d)

    cax = fig.add_axes([0.922, 0.115, 0.011, 0.290])
    cb = fig.colorbar(im, cax=cax, extend="max")
    style_colorbar(cb, "Loading $W$", ticks=[0.0, 0.15, 0.30])
    panel_tag(ax_d, "d", dx=-0.38, dy=1.22)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig3")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig3")


if __name__ == "__main__":
    main()
