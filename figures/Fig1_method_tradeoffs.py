"""Fig. 1 (CILS & CBC): Regularization stability-vs-bias trade-off and 2x2 factorial shift separation.

Clean two-panel methodological figure (190.0 x 82.0 mm; strict 10/9/8 pt pure-black Arial,
zero background gridlines, zero synthetic waveforms):
  - a (Initialization stability vs. bias): Synthetic overlapping-spectra active-cell C* NRMSE
    across 50 blind OPA measured-spectrum starts vs. NNDSVD start for Fixed-H MCR-ALS,
    unregularized HALS (beta = 0), and CalGEP across beta in {0.1, 0.25, 0.5, 1, 2}.
  - b (Coexisting shift & leakage separation): Human PBMC 2x2 factorial coexisting-shift regime
    (5 seeds; Supplementary Table S5C) plotting genuine shift retention (%) against active-cell C* L2 error
    reduction (%), isolating CalGEP (beta = 1) alone in the upper-right quadrant with clean
    non-overlapping labels and explicit pointers for bottom-baseline methods.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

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
    OI_AMBER,
    OI_BLUE,
    OI_SLATE,
    OI_TEAL,
    OI_VERMILION,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig1_method_tradeoffs.pdf"


def main() -> None:
    apply_cbc_style()

    opa_rows = load_csv("fig1_spectra_blind_opa.csv")
    beta_rows = load_csv("fig1_spectra_beta.csv")
    fact_rows = load_csv("fig3_factorial_2x2.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.22))
    gs = gridspec.GridSpec(1, 2, left=0.080, right=0.985, top=0.865, bottom=0.205, wspace=0.28)

    # ==================================================================
    # Panel a: Initialization stability vs. bias on synthetic spectra
    # ==================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    opa_ex = [r for r in opa_rows if r["anchor_mode"] == "exact_compact"]
    beta_ex = [r for r in beta_rows if r["regime"] == "exact_coupled"]

    rng = np.random.default_rng(7)
    x_pos = np.array([0.0, 1.35, 2.70, 3.65, 4.60, 5.55, 6.50], dtype=float)
    x_lbls = ["MCR\n(0)", "HALS\n(0)", "0.1", "0.25", "0.5", "1", "2"]

    # Closed-NNLS reference line (exact 5-seed mean on the blind-OPA cohort = 0.481)
    band_path = REPO_ROOT / "results" / "theory" / "chemometrics_spectra_band.csv"
    with band_path.open("r", encoding="utf-8", newline="") as f:
        nnls_vals = [float(r["closed_nnls_nrmse"]) for r in csv.DictReader(f) if r["anchor_mode"] == "exact_compact"]
    nnls_ref = float(np.mean(nnls_vals))
    ax_a.axhline(nnls_ref, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_a.text(6.95, nnls_ref + 0.019, f"Closed-NNLS ({nnls_ref:.3f})", ha="right", va="bottom", fontsize=8.0, color=INK)

    # x=0.0: Fixed-H MCR-ALS (50 blind OPA starts + favorable NNDSVD 0.101)
    mcr_opa = np.array([float(r["c_nrmse_act"]) for r in opa_ex if r["solver"] == "Fixed_H_MCR_ALS"])
    mcr_nnd = float(np.mean([float(r["c_nrmse_act"]) for r in beta_ex if abs(float(r["beta"]) - 0.0) < 1e-9]))
    ax_a.vlines(x_pos[0], mcr_nnd, float(mcr_opa.max()), color=OI_VERMILION, lw=0.95, alpha=0.55, zorder=2)
    ax_a.scatter(x_pos[0] + rng.uniform(-0.18, 0.18, size=len(mcr_opa)), mcr_opa, s=12,
                 color=OI_VERMILION, alpha=0.68, linewidths=0, zorder=3)
    ax_a.scatter([x_pos[0]], [mcr_nnd], s=36, marker="D", facecolors="white",
                 edgecolors=OI_VERMILION, linewidths=1.10, zorder=5)

    # x=1.35: Unregularized HALS (beta=0)
    h0_opa = np.array([float(r["c_nrmse_act"]) for r in opa_ex
                       if r["solver"] == "CalGEP_HALS" and abs(float(r["beta"])) < 1e-9])
    ax_a.vlines(x_pos[1], mcr_nnd, float(h0_opa.max()), color=OI_SLATE, lw=0.95, alpha=0.50, zorder=2)
    ax_a.scatter(x_pos[1] + rng.uniform(-0.18, 0.18, size=len(h0_opa)), h0_opa, s=12,
                 color=OI_SLATE, alpha=0.65, linewidths=0, zorder=3)
    ax_a.scatter([x_pos[1]], [mcr_nnd], s=36, marker="D", facecolors="white",
                 edgecolors=OI_SLATE, linewidths=1.10, zorder=5)

    # x=2.70..6.50: CalGEP across beta = 0.1, 0.25, 0.5, 1.0, 2.0 (all 50 starts collapse < 2e-4)
    cal_betas = [0.1, 0.25, 0.5, 1.0, 2.0]
    cal_means, cal_sds = [], []
    for bv in cal_betas:
        vals = np.array([float(r["c_nrmse_act"]) for r in opa_ex
                         if r["solver"] == "CalGEP_HALS" and abs(float(r["beta"]) - bv) < 1e-9])
        cal_means.append(float(vals.mean()))
        cal_sds.append(float(vals.std(ddof=1)))
    ax_a.plot(x_pos[2:], cal_means, color=OI_BLUE, lw=1.20, zorder=3)
    ax_a.errorbar(x_pos[2:], cal_means, yerr=cal_sds, fmt="o", color=OI_BLUE,
                  markersize=5.2, markeredgecolor="white", markeredgewidth=0.50,
                  elinewidth=0.9, capsize=2.0, zorder=4)

    ax_a.axvline(2.02, color="#CBD5E1", ls=":", lw=0.85, zorder=1)

    h_a = [
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="none", ms=4.8, label="Measured-spectrum starts (50)"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=OI_VERMILION, mew=1.05, ms=5.0, label="NNDSVD start"),
        Line2D([0], [0], marker="o", color=OI_BLUE, mfc=OI_BLUE, mec="white", lw=1.15, ms=5.2, label="CalGEP (all starts)"),
    ]
    ax_a.legend(handles=h_a, loc="upper right", frameon=False, fontsize=8.0,
                handletextpad=0.30, borderpad=0.1, labelspacing=0.24)

    ax_a.set_xlim(-0.65, 7.05)
    ax_a.set_ylim(0.0, 0.85)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_lbls, fontsize=8.0)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel(r"Unreg. ($\beta=0$) vs. CalGEP penalty $\beta$")
    ax_a.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax_a.set_title("Initialization stability vs. bias (synthetic spectra)")
    panel_tag(ax_a, "a", dx=-0.16, dy=1.05)

    # ==================================================================
    # Panel b: Coexisting shift + leakage (PBMC 2x2 factorial, 5 seeds)
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, grid_axis=None)

    coex = [r for r in fact_rows if r["regime"] == "Coexisting_Shift_Leakage"]
    ax_b.axhline(0.0, color=OI_SLATE, ls="--", lw=0.75, zorder=1)

    m_specs = [
        ("CalGEP_Beta1", r"CalGEP ($\beta=1$)", OI_BLUE, "o"),
        ("Fixed_H_MCR_ALS_Gated", "MCR-ALS", OI_VERMILION, "D"),
        ("Joint_MU_Gated", "Joint-MU", OI_TEAL, "s"),
        ("CalGEP_Beta0", r"Unreg. ($\beta=0$)", OI_AMBER, "^"),
        ("Centroid_Shrink_Control", "Shrinkage", OI_SLATE, "v"),
        ("Closed_NNLS", "Closed-NNLS", INK, "o"),
    ]

    means_xy: dict[str, tuple[float, float]] = {}
    for mkey, _mlbl, mcol, mmark in m_specs:
        sub = [r for r in coex if r["method"] == mkey]
        xs = np.array([float(r["shift_retained_pct"]) for r in sub])
        ys = np.array([float(r["l2_red_vs_nnls_pct"]) for r in sub])
        xm, xs_sd = float(xs.mean()), float(xs.std(ddof=1))
        ym, ys_sd = float(ys.mean()), float(ys.std(ddof=1))
        means_xy[mkey] = (xm, ym)

        if mkey == "Closed_NNLS":
            ax_b.scatter(xs, ys, s=14, facecolors="white", edgecolors=INK, alpha=0.45, linewidths=0.75, zorder=2)
            ax_b.errorbar([xm], [ym], xerr=[xs_sd], yerr=[ys_sd], fmt=mmark, color=INK,
                          mfc="white", mec=INK, mew=1.15, ms=5.6, elinewidth=0.95, capsize=2.0, zorder=4)
        else:
            ax_b.scatter(xs, ys, s=14, color=mcol, alpha=0.35, linewidths=0, zorder=2)
            ax_b.errorbar([xm], [ym], xerr=[xs_sd], yerr=[ys_sd], fmt=mmark, color=mcol,
                          mfc=mcol, mec="white", mew=0.55, ms=6.2 if mkey == "CalGEP_Beta1" else 5.2,
                          elinewidth=1.0, capsize=2.0, zorder=5 if mkey == "CalGEP_Beta1" else 4)

    # Clean, non-colliding direct labels (and crisp thin leaders for the two y~0 baselines)
    xm, ym = means_xy["CalGEP_Beta1"]
    ax_b.text(xm - 1.5, ym + 4.8, r"CalGEP ($\beta=1$)", ha="center", va="bottom",
              fontsize=8.0, fontweight="bold", color=INK)

    xm, ym = means_xy["Fixed_H_MCR_ALS_Gated"]
    ax_b.text(xm - 2.6, ym + 3.2, "MCR-ALS", ha="right", va="bottom", fontsize=8.0, color=INK)

    xm, ym = means_xy["Joint_MU_Gated"]
    ax_b.text(xm + 2.8, ym - 3.6, "Joint-MU", ha="left", va="top", fontsize=8.0, color=INK)

    xm, ym = means_xy["CalGEP_Beta0"]
    ax_b.text(xm, ym + 5.0, r"Unreg. ($\beta=0$)", ha="center", va="bottom", fontsize=8.0, color=INK)

    xm, ym = means_xy["Centroid_Shrink_Control"]
    ax_b.annotate(
        "Shrinkage",
        xy=(xm, ym),
        xytext=(34.5, 8.8),
        ha="center", va="bottom", fontsize=8.0, color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.65, shrinkA=1.5, shrinkB=4.2),
    )

    xm, ym = means_xy["Closed_NNLS"]
    ax_b.annotate(
        "Closed-NNLS",
        xy=(xm, ym),
        xytext=(64.0, 8.8),
        ha="center", va="bottom", fontsize=8.0, color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.65, shrinkA=1.5, shrinkB=4.2),
    )

    ax_b.set_xlim(22, 74)
    ax_b.set_ylim(-6, 51)
    ax_b.set_xticks([30, 40, 50, 60, 70])
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_xlabel("Prescribed reference shift retained (%)")
    ax_b.set_ylabel(r"Active-cell $C^*$ $\ell_2$ error reduction (%)")
    ax_b.set_title("Coexisting shift & leakage (human PBMC)")
    panel_tag(ax_b, "b", dx=-0.16, dy=1.05)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
