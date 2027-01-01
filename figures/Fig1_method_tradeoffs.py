"""Fig. 1 (CILS & CBC): Empirical calibration parity, regularization stability-vs-bias, and 2x2 factorial separation.

Clean single-row triptych of three matched square statistical panels (190.0 x 78.0 mm;
strict 10/9/8 pt pure-black Arial, zero background gridlines, zero synthetic waveforms):
  - a (Stage 2 calibration): Exact full-gene vs. compact-sketch sigma_1/tau across all 34
    Table S14C trials (dual =1 thresholds exposing 23/23 quiet nulls, 4 agreed detections,
    and 4 boundary sketch flips verified at N_b = 1,000).
  - b (Stage 3 stability vs. bias): Synthetic overlapping-spectra active-cell C* NRMSE across
    50 blind OPA measured-spectrum starts vs. NNDSVD start for Fixed-H MCR-ALS, unregularized
    HALS (beta = 0), and CalGEP across beta in {0.1, 0.25, 0.5, 1, 2}.
  - c (Stage 3 biological separation): Human PBMC 2x2 factorial coexisting shift + leakage
    (5 seeds; Table 4) plotting genuine shift retention (%) against active-cell C* L2 error
    reduction (%), isolating CalGEP (beta = 1) alone in the upper-right quadrant.
"""

from __future__ import annotations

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

    fg_rows = load_csv("fig1_fullgene_parity.csv")
    opa_rows = load_csv("fig1_spectra_blind_opa.csv")
    beta_rows = load_csv("fig1_spectra_beta.csv")
    fact_rows = load_csv("fig3_factorial_2x2.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.08))
    gs = gridspec.GridSpec(1, 3, left=0.075, right=0.985, top=0.835, bottom=0.225, wspace=0.33)

    # ==================================================================
    # Panel a: Full-gene vs. compact-sketch sigma_1 / tau parity (34 trials)
    # ==================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    fg_ratio = np.array([float(r["s1_obs_fg"]) / max(float(r["tau_s1_fg"]), 1e-12) for r in fg_rows])
    sk_ratio = np.array([float(r["s1_obs_fg"]) / max(float(r["tau_s1_sk"]), 1e-12) for r in fg_rows])
    is_null = np.array([int(r["is_null"]) == 1 for r in fg_rows])
    t_fg = np.array([int(r["trig_s1_fg"]) == 1 for r in fg_rows])
    t_sk = np.array([int(r["trig_s1_sk"]) == 1 for r in fg_rows])

    m_null = is_null
    m_agree_det = (~is_null) & t_fg & t_sk
    m_flip = (~is_null) & (~t_fg) & t_sk
    m_miss = (~is_null) & (~t_fg) & (~t_sk)

    ax_a.plot([0.52, 1.34], [0.52, 1.34], color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax_a.axvline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_a.axhline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)

    ax_a.scatter(fg_ratio[m_null], sk_ratio[m_null], s=22, facecolors="white",
                 edgecolors=OI_BLUE, linewidths=0.95, zorder=3, label="Null (23/23)")
    ax_a.scatter(fg_ratio[m_miss], sk_ratio[m_miss], s=22, marker="^", facecolors="white",
                 edgecolors=OI_SLATE, linewidths=0.90, zorder=3, label="Sub-gate (3)")
    ax_a.scatter(fg_ratio[m_agree_det], sk_ratio[m_agree_det], s=26, marker="o",
                 color=OI_BLUE, edgecolor="white", linewidths=0.45, zorder=4, label="Agreed det. (4)")
    ax_a.scatter(fg_ratio[m_flip], sk_ratio[m_flip], s=30, marker="D",
                 color=OI_VERMILION, edgecolor="white", linewidths=0.45, zorder=5, label="Sketch flip (4)")

    # Crisp minimal annotation of the Papalexi 20% flip cluster (clear of top-left legend)
    ax_a.text(0.74, 1.11, "Papalexi 20%\n(3/3 flip)", ha="center", va="bottom",
              fontsize=8.0, color=INK)

    ax_a.set_xlim(0.55, 1.32)
    ax_a.set_ylim(0.55, 1.68)
    ax_a.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_a.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    ax_a.set_xlabel(r"Full-gene $\sigma_1 / \tau_{0.01}$")
    ax_a.set_ylabel(r"Sketch $\sigma_1 / \tau_{0.01}$")
    ax_a.set_title("Sketch vs. full-gene gate")
    ax_a.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.22,
                borderpad=0.1, labelspacing=0.20)
    panel_tag(ax_a, "a", dx=-0.25, dy=1.06)

    # ==================================================================
    # Panel b: Initialization stability vs. bias on synthetic spectra
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, grid_axis=None)

    opa_ex = [r for r in opa_rows if r["anchor_mode"] == "exact_compact"]
    beta_ex = [r for r in beta_rows if r["regime"] == "exact_coupled"]

    rng = np.random.default_rng(7)
    x_pos = np.array([0.0, 1.25, 2.50, 3.45, 4.40, 5.35, 6.30], dtype=float)
    x_lbls = ["MCR\n(0)", "HALS\n(0)", "0.1", "0.25", "0.5", "1", "2"]

    # Closed-NNLS reference line (0.483)
    ax_b.axhline(0.483, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_b.text(6.68, 0.505, "Closed-NNLS", ha="right", va="bottom", fontsize=8.0, color=INK)

    # x=0.0: Fixed-H MCR-ALS (50 blind OPA starts + lucky NNDSVD 0.101)
    mcr_opa = np.array([float(r["c_nrmse_act"]) for r in opa_ex if r["solver"] == "Fixed_H_MCR_ALS"])
    mcr_nnd = float(np.mean([float(r["c_nrmse_act"]) for r in beta_ex if abs(float(r["beta"]) - 0.0) < 1e-9]))
    ax_b.vlines(x_pos[0], mcr_nnd, float(mcr_opa.max()), color=OI_VERMILION, lw=0.95, alpha=0.55, zorder=2)
    ax_b.scatter(x_pos[0] + rng.uniform(-0.16, 0.16, size=len(mcr_opa)), mcr_opa, s=11,
                 color=OI_VERMILION, alpha=0.68, linewidths=0, zorder=3)
    ax_b.scatter([x_pos[0]], [mcr_nnd], s=32, marker="D", facecolors="white",
                 edgecolors=OI_VERMILION, linewidths=1.05, zorder=5)

    # x=1.25: Unregularized HALS (beta=0)
    h0_opa = np.array([float(r["c_nrmse_act"]) for r in opa_ex if r["solver"] == "CalGEP_HALS" and abs(float(r["beta"])) < 1e-9])
    ax_b.vlines(x_pos[1], mcr_nnd, float(h0_opa.max()), color=OI_SLATE, lw=0.95, alpha=0.50, zorder=2)
    ax_b.scatter(x_pos[1] + rng.uniform(-0.16, 0.16, size=len(h0_opa)), h0_opa, s=11,
                 color=OI_SLATE, alpha=0.65, linewidths=0, zorder=3)
    ax_b.scatter([x_pos[1]], [mcr_nnd], s=32, marker="D", facecolors="white",
                 edgecolors=OI_SLATE, linewidths=1.05, zorder=5)

    # x=2.50..6.30: CalGEP across beta = 0.1, 0.25, 0.5, 1.0, 2.0 (all 50 OPA starts collapse < 2e-4)
    cal_betas = [0.1, 0.25, 0.5, 1.0, 2.0]
    cal_means = []
    cal_sds = []
    for bv in cal_betas:
        vals = np.array([float(r["c_nrmse_act"]) for r in opa_ex
                         if r["solver"] == "CalGEP_HALS" and abs(float(r["beta"]) - bv) < 1e-9])
        cal_means.append(float(vals.mean()))
        cal_sds.append(float(vals.std(ddof=1)))
    ax_b.plot(x_pos[2:], cal_means, color=OI_BLUE, lw=1.15, zorder=3)
    ax_b.errorbar(x_pos[2:], cal_means, yerr=cal_sds, fmt="o", color=OI_BLUE,
                  markersize=4.8, markeredgecolor="white", markeredgewidth=0.45,
                  elinewidth=0.9, capsize=2.0, zorder=4)

    # Subtle vertical separator between beta=0 unregularized and beta>0 regularized
    ax_b.axvline(1.88, color="#CBD5E1", ls=":", lw=0.80, zorder=1)

    h_b = [
        Line2D([0], [0], marker="o", color="none", mfc=OI_VERMILION, mec="none", ms=4.5, label="Blind OPA (50)"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=OI_VERMILION, mew=1.0, ms=4.8, label="NNDSVD start"),
        Line2D([0], [0], marker="o", color=OI_BLUE, mfc=OI_BLUE, mec="white", lw=1.1, ms=5.0, label="CalGEP (all starts)"),
    ]
    ax_b.legend(handles=h_b, loc="upper right", frameon=False, fontsize=8.0,
                handletextpad=0.30, borderpad=0.1, labelspacing=0.22)

    ax_b.set_xlim(-0.62, 6.85)
    ax_b.set_ylim(0.0, 0.85)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_lbls, fontsize=8.0)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xlabel(r"Unreg. ($\beta=0$) vs. CalGEP $\beta$")
    ax_b.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax_b.set_title("Init. stability vs. bias")
    panel_tag(ax_b, "b", dx=-0.24, dy=1.06)

    # ==================================================================
    # Panel c: Coexisting shift + leakage (PBMC 2x2 factorial, 5 seeds)
    # ==================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    style_open_axes(ax_c, grid_axis=None)

    coex = [r for r in fact_rows if r["regime"] == "Coexisting_Shift_Leakage"]
    ax_c.axhline(0.0, color=OI_SLATE, ls="--", lw=0.75, zorder=1)

    m_specs = [
        ("CalGEP_Beta1", r"CalGEP ($\beta=1$)", OI_BLUE, "o", (-2.0, 4.6), "center", "bottom"),
        ("Fixed_H_MCR_ALS_Gated", "MCR-ALS", OI_VERMILION, "D", (-1.5, 3.6), "right", "bottom"),
        ("Joint_MU_Gated", "Joint-MU", OI_TEAL, "s", (0.5, -4.2), "center", "top"),
        ("CalGEP_Beta0", r"Unreg. ($\beta=0$)", OI_AMBER, "^", (-1.0, -4.6), "left", "top"),
        ("Centroid_Shrink_Control", "Shrinkage", OI_SLATE, "v", (-2.0, 3.4), "right", "bottom"),
        ("Closed_NNLS", "NNLS", INK, "o", (2.6, 2.2), "left", "bottom"),
    ]

    for mkey, mlbl, mcol, mmark, (dx_l, dy_l), ha_l, va_l in m_specs:
        sub = [r for r in coex if r["method"] == mkey]
        xs = np.array([float(r["shift_retained_pct"]) for r in sub])
        ys = np.array([float(r["l2_red_vs_nnls_pct"]) for r in sub])
        xm, xs_sd = float(xs.mean()), float(xs.std(ddof=1))
        ym, ys_sd = float(ys.mean()), float(ys.std(ddof=1))

        if mkey == "Closed_NNLS":
            ax_c.scatter(xs, ys, s=12, facecolors="white", edgecolors=INK, alpha=0.45, linewidths=0.7, zorder=2)
            ax_c.errorbar([xm], [ym], xerr=[xs_sd], yerr=[ys_sd], fmt=mmark, color=INK,
                          mfc="white", mec=INK, mew=1.1, ms=5.4, elinewidth=0.95, capsize=2.0, zorder=4)
        else:
            ax_c.scatter(xs, ys, s=12, color=mcol, alpha=0.35, linewidths=0, zorder=2)
            ax_c.errorbar([xm], [ym], xerr=[xs_sd], yerr=[ys_sd], fmt=mmark, color=mcol,
                          mfc=mcol, mec="white", mew=0.55, ms=5.8 if mkey == "CalGEP_Beta1" else 5.0,
                          elinewidth=1.0, capsize=2.0, zorder=5 if mkey == "CalGEP_Beta1" else 4)

        ax_c.text(xm + dx_l, ym + dy_l, mlbl, ha=ha_l, va=va_l,
                  fontsize=8.0, fontweight=("bold" if mkey == "CalGEP_Beta1" else "normal"),
                  color=INK)

    ax_c.set_xlim(22, 74)
    ax_c.set_ylim(-6, 51)
    ax_c.set_xticks([30, 40, 50, 60, 70])
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_xlabel("Genuine shift retained (%)")
    ax_c.set_ylabel(r"$C^*$ $L_2$ error reduction (%)")
    ax_c.set_title("Coexisting shift & leakage")
    panel_tag(ax_c, "c", dx=-0.24, dy=1.06)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
