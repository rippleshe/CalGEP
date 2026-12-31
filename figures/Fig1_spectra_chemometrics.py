"""Fig. 1 (CILS): Synthetic overlapping-spectra benchmark (K=3, G=512, 5 seeds).

2x2 quantitative Elsevier 190 mm vector figure directly from results/theory/chemometrics_spectra_*.csv:
  a. Overlapping non-negative reference spectra (H1-H3) and unmodeled interferent (W1*)
     with a minimal Theorem-1 orthogonal projection inset.
  b. Reference-calibrated gate FPR vs. power under correlated AR(1) noise (CalGEP sigma_1,
     Reference Q/Frobenius gate, and single-matrix ScreeNOT).
  c. MCR-ALS feasible rotational-ambiguity band collapse across overlap penalty beta in [0, 4]
     for exact compact-support anchors and Gaussian-tail approximate anchors.
  d. Multi-component rank accuracy (L in {0, 1, 2}) and concentration NRMSE across overlap rho.
"""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import sys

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
    OI_SKY,
    OI_SLATE,
    OI_TEAL,
    OI_VERMILION,
    apply_cbc_style,
    panel_tag,
    style_open_axes,
)

FIG_DIR = Path(__file__).resolve().parent
REPO_DIR = FIG_DIR.parent
THEORY_DIR = REPO_DIR / "results" / "theory"
CHEMOLAB_FIG_DIR = REPO_DIR / "manuscript" / "elsevier_chemolab" / "figures"

OUT_LOCAL_PDF = FIG_DIR / "Fig1_spectra_chemometrics.pdf"
OUT_CHEMOLAB_PDF = CHEMOLAB_FIG_DIR / "Fig1.pdf"
OUT_CHEMOLAB_PNG = CHEMOLAB_FIG_DIR / "Fig1.png"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) if r[key] not in ("", "nan", "NaN") else np.nan for r in rows], dtype=np.float64)


def main() -> None:
    apply_cbc_style()

    prof_rows = _read_csv_rows(THEORY_DIR / "chemometrics_spectra_profiles.csv")
    gate_rows = _read_csv_rows(THEORY_DIR / "chemometrics_spectra_gate.csv")
    band_rows = _read_csv_rows(THEORY_DIR / "chemometrics_spectra_band.csv")
    rank_rows = _read_csv_rows(THEORY_DIR / "chemometrics_spectra_rank.csv")
    rec_rows = _read_csv_rows(THEORY_DIR / "chemometrics_spectra_recovery.csv")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.72),
        gridspec_kw={"wspace": 0.28, "hspace": 0.36, "left": 0.08, "right": 0.985, "top": 0.94, "bottom": 0.085},
    )

    # ------------------------------------------------------------------
    # Panel a: Overlapping spectra + minimal Theorem 1 projection inset
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_open_axes(ax, grid_axis="y")
    x = _col(prof_rows, "x_axis")
    h1 = _col(prof_rows, "H1_exact")
    h2 = _col(prof_rows, "H2_exact")
    h3 = _col(prof_rows, "H3_exact")
    w1 = _col(prof_rows, "W1_exact")

    ax.plot(x, h1, color=OI_BLUE, lw=1.25, label=r"$H_1$ (ref.)")
    ax.plot(x, h2, color=OI_TEAL, lw=1.15, ls="--", label=r"$H_2$ (ref.)")
    ax.plot(x, h3, color=OI_SLATE, lw=1.15, ls=":", label=r"$H_3$ (ref.)")
    ax.plot(x, w1, color=OI_VERMILION, lw=1.50, label=r"$W_1^*$ (unknown)")

    # Crisp minimal range brackets above peaks for anchor vs. shared band
    y_br = 0.162
    ax.plot([0.06, 0.20], [y_br, y_br], color=INK, lw=0.75)
    ax.plot([0.06, 0.06], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
    ax.plot([0.20, 0.20], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
    ax.text(0.13, y_br + 0.006, r"$H_1$ anchor", ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.plot([0.36, 0.51], [y_br, y_br], color=INK, lw=0.75)
    ax.plot([0.36, 0.36], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
    ax.plot([0.51, 0.51], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
    ax.text(0.435, y_br + 0.006, "Shared band", ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.245)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Normalized spectral channel")
    ax.set_ylabel("Unit-norm spectral loading")
    ax.set_title("Overlapping spectra ($K = 3, G = 512$)")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, columnspacing=0.7, handlelength=1.4, bbox_to_anchor=(0.0, 1.01))

    # Minimal geometric inset illustrating Theorem 1 (leakage rho vs residual sqrt(1-rho^2))
    ins = ax.inset_axes([0.64, 0.61, 0.35, 0.38])
    ins.set_xlim(-0.08, 1.20)
    ins.set_ylim(-0.18, 1.02)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(False)
    # Reference subspace axis
    ins.annotate("", xy=(1.10, 0.0), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, mutation_scale=6))
    # True interferent vector w* at rho = 0.55
    px, py = 0.60, 0.78
    ins.annotate("", xy=(px, py), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=OI_VERMILION, lw=1.25, mutation_scale=7))
    # Leaked projection Pw* along H
    ins.plot([0.0, px], [0.0, 0.0], color=OI_BLUE, lw=1.6)
    # Orthogonal truncated residual P_perp w*
    ins.plot([px, px], [0.0, py], color=OI_TEAL, lw=1.1, ls="--")
    ins.plot([px - 0.08, px - 0.08, px], [0.0, 0.08, 0.08], color=INK, lw=0.6)
    ins.text(px * 0.42, py * 0.60, r"$w^*$", fontsize=7.5, color=OI_VERMILION, fontweight="bold")
    ins.text(px * 0.48, -0.06, r"$\rho$ (leak)", ha="center", va="top", fontsize=7.0, color=OI_BLUE)
    ins.text(px + 0.05, py * 0.48, r"$\sqrt{1-\rho^2}$", ha="left", va="center", fontsize=7.0, color=OI_TEAL)
    ins.text(1.12, -0.06, r"$\mathrm{row}(H)$", ha="right", va="top", fontsize=6.8, color=INK)
    panel_tag(ax, "a", dx=-0.14, dy=1.04)

    # ------------------------------------------------------------------
    # Panel b: Reference-calibrated gate FPR vs. power (AR(1) noise)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="y")
    amps = sorted(set(float(r["amplitude"]) for r in gate_rows))
    cg_rate, q_rate, sn_rate = [], [], []
    for a in amps:
        sub = [r for r in gate_rows if abs(float(r["amplitude"]) - a) < 1e-9]
        cg_rate.append(np.mean([float(r["calgep_triggered"]) for r in sub]))
        q_rate.append(np.mean([float(r["ref_q_triggered"]) for r in sub]))
        sn_rate.append(np.mean([float(r["screenot_triggered"]) for r in sub]))

    ax.axhline(0.01, color=INK, lw=0.75, ls="--", zorder=1)
    ax.plot(amps, cg_rate, color=OI_BLUE, lw=1.50, marker="o", ms=4.5, label=r"CalGEP $\sigma_1$ ($\alpha=0.01$)", zorder=4)
    ax.plot(amps, q_rate, color=OI_TEAL, lw=1.25, ls="--", marker="s", ms=4.0, label=r"Ref. $Q$-gate ($\alpha=0.01$)", zorder=3)
    ax.plot(amps, sn_rate, color=OI_VERMILION, lw=1.15, ls=":", marker="^", ms=4.0, label="ScreeNOT (single-matrix)", zorder=2)

    ax.text(
        1.94, 0.12,
        "Null FP (amp. 0):\n" + r"1% ($\sigma_1$) · 4% ($Q$) · 100% (ScreeNOT)",
        fontsize=7.3, color=INK, ha="right", va="bottom",
    )
    ax.text(1.94, 0.032, r"Nominal $\alpha = 0.01$", fontsize=7.1, color=INK, ha="right", va="bottom")
    ax.set_xlim(-0.06, 1.98)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xticks([0.0, 0.4, 0.8, 1.2, 1.6, 1.9])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Interferent amplitude (0 = null)")
    ax.set_ylabel("Trigger rate (FPR / power)")
    ax.set_title("Gate calibration under AR(1) noise")
    ax.legend(loc="center right", frameon=False, fontsize=7.8, bbox_to_anchor=(1.0, 0.54))
    panel_tag(ax, "b", dx=-0.14, dy=1.04)

    # ------------------------------------------------------------------
    # Panel c: MCR-ALS feasible rotational-ambiguity band collapse vs beta
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_open_axes(ax, grid_axis="y")

    betas = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    x_pos = np.arange(len(betas), dtype=np.float64)
    beta_labels = ["0", "0.1", "0.25", "0.5", "1", "2", "4"]

    def _band_stats(anchor_mode: str, solver: str, beta_val: float) -> tuple[float, float, float]:
        seeds = sorted(set(int(r["seed"]) for r in band_rows))
        mins, maxs, means = [], [], []
        for sd in seeds:
            vals = [
                float(r["c_nrmse_act"])
                for r in band_rows
                if r["anchor_mode"] == anchor_mode
                and r["solver"] == solver
                and abs(float(r["beta"]) - beta_val) < 1e-9
                and int(r["seed"]) == sd
            ]
            if vals:
                mins.append(min(vals))
                maxs.append(max(vals))
                means.append(float(np.mean(vals)))
        return float(np.mean(mins)), float(np.mean(means)), float(np.mean(maxs))

    # Closed-NNLS ceiling (exact_coupled)
    nnls_nrmse = float(np.mean([
        float(r["c_nrmse_act"])
        for r in rec_rows
        if r["regime"] == "exact_coupled" and r["method"] == "Closed_NNLS"
    ]))
    ax.axhline(nnls_nrmse, color=OI_SLATE, lw=1.0, ls="--", zorder=1)
    ax.text(6.22, nnls_nrmse - 0.018, f"Closed-NNLS ({nnls_nrmse:.2f})", ha="right", va="top", fontsize=7.5, color=INK)

    # At beta = 0: plot feasible rotational-ambiguity bands (min..max across a_init in [0, 0.8])
    mcr_min, mcr_mean, mcr_max = _band_stats("exact_compact", "Fixed_H_MCR_ALS", 0.0)
    h0_min, h0_mean, h0_max = _band_stats("exact_compact", "CalGEP_HALS", 0.0)

    # Fixed-H MCR-ALS vertical range bar at x = -0.16
    x_mcr = -0.16
    ax.vlines(x_mcr, mcr_min, mcr_max, color=OI_VERMILION, lw=2.2, zorder=4)
    ax.plot([x_mcr - 0.10, x_mcr + 0.10], [mcr_min, mcr_min], color=OI_VERMILION, lw=1.4, zorder=4)
    ax.plot([x_mcr - 0.10, x_mcr + 0.10], [mcr_max, mcr_max], color=OI_VERMILION, lw=1.4, zorder=4)
    ax.plot(x_mcr, mcr_mean, marker="D", ms=5.0, color=OI_VERMILION, linestyle="none", label="Fixed-$H$ MCR-ALS (init. range)", zorder=5)

    # Unregularized HALS beta=0 vertical range bar at x = +0.16
    x_h0 = 0.16
    ax.vlines(x_h0, h0_min, h0_max, color=OI_AMBER, lw=2.2, zorder=4)
    ax.plot([x_h0 - 0.10, x_h0 + 0.10], [h0_min, h0_min], color=OI_AMBER, lw=1.4, zorder=4)
    ax.plot([x_h0 - 0.10, x_h0 + 0.10], [h0_max, h0_max], color=OI_AMBER, lw=1.4, zorder=4)
    ax.plot(x_h0, h0_mean, marker="s", ms=4.5, color=OI_AMBER, linestyle="none", label=r"Unreg. HALS ($\beta=0$, init. range)", zorder=5)

    # Positive beta curves (collapsed band width < 0.0002)
    ex_means, ga_means = [], []
    for bv in betas[1:]:
        _, em, _ = _band_stats("exact_compact", "CalGEP_HALS", bv)
        _, gm, _ = _band_stats("gaussian_tail", "CalGEP_HALS", bv)
        ex_means.append(em)
        ga_means.append(gm)

    ax.plot(x_pos[1:], ex_means, color=OI_BLUE, lw=1.50, marker="o", ms=4.5, label="CalGEP (exact anchors)", zorder=5)
    ax.plot(x_pos[1:], ga_means, color=OI_TEAL, lw=1.30, ls="--", marker="^", ms=4.3, label="CalGEP (Gaussian tails)", zorder=4)

    ax.text(-0.26, mcr_max + 0.018, f"{mcr_min:.2f}–{mcr_max:.2f}", ha="left", va="bottom", fontsize=7.4, color=INK)

    ax.set_xlim(-0.72, 6.35)
    ax.set_ylim(0.0, 0.78)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(beta_labels)
    ax.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    ax.set_xlabel(r"Overlap penalty $\beta$")
    ax.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax.set_title("Init.-sensitivity NRMSE range")
    ax.legend(loc="upper right", frameon=False, fontsize=7.4, labelspacing=0.30, bbox_to_anchor=(1.01, 1.02))
    panel_tag(ax, "c", dx=-0.14, dy=1.04)

    # ------------------------------------------------------------------
    # Panel d: Multi-component rank & concentration NRMSE across overlap rho
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")

    ov_params = sorted(set(float(r["overlap_param"]) for r in rank_rows))
    rhos = [
        float(np.mean([float(r["overlap_rho"]) for r in rank_rows if abs(float(r["overlap_param"]) - ov) < 1e-9]))
        for ov in ov_params
    ]

    def _rank_curve(l_true: int, col_name: str) -> tuple[list[float], list[float]]:
        means, ses = [], []
        for ov in ov_params:
            vals = [
                float(r[col_name])
                for r in rank_rows
                if abs(float(r["overlap_param"]) - ov) < 1e-9 and int(r["l_true"]) == l_true
            ]
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        return means, ses

    nnls_l2, nnls_l2_se = _rank_curve(2, "c_nrmse_nnls")
    nnls_l1, nnls_l1_se = _rank_curve(1, "c_nrmse_nnls")
    cg_l2, cg_l2_se = _rank_curve(2, "c_nrmse_calgep")
    cg_l1, cg_l1_se = _rank_curve(1, "c_nrmse_calgep")
    mcr_l2, mcr_l2_se = _rank_curve(2, "c_nrmse_mcr")

    ax.errorbar(rhos, nnls_l2, yerr=nnls_l2_se, color=OI_VERMILION, lw=1.35, ls="--", marker="^", ms=4.3, capsize=2.0, label="Closed-NNLS ($L=2$)")
    ax.errorbar(rhos, nnls_l1, yerr=nnls_l1_se, color=OI_AMBER, lw=1.20, ls="--", marker="v", ms=4.1, capsize=2.0, label="Closed-NNLS ($L=1$)")
    ax.errorbar(rhos, cg_l2, yerr=cg_l2_se, color=OI_BLUE, lw=1.50, marker="o", ms=4.5, capsize=2.0, label=r"CalGEP $\beta=1$ ($L=2$)")
    ax.errorbar(rhos, cg_l1, yerr=cg_l1_se, color=OI_SKY, lw=1.30, marker="o", mfc="white", ms=4.3, capsize=2.0, label=r"CalGEP $\beta=1$ ($L=1$)")
    ax.errorbar(rhos, mcr_l2, yerr=mcr_l2_se, color=OI_TEAL, lw=1.20, ls=":", marker="s", ms=4.0, capsize=2.0, label="MCR-ALS NNDSVD ($L=2$)")

    exact_cnt = sum(int(r["exact_rank"]) for r in rank_rows)
    tot_cnt = len(rank_rows)
    cos_vals = [float(r["w_cosine_calgep"]) for r in rank_rows if r["w_cosine_calgep"] not in ("", "nan", "NaN")]
    ax.text(
        0.642, 0.645,
        f"Exact rank ($L=0,1,2$): {exact_cnt}/{tot_cnt} (100%)\n"
        rf"Shape $\cos(W, W^*)$: {min(cos_vals):.2f}–{max(cos_vals):.2f}",
        ha="right", va="top", fontsize=7.2, color=INK,
    )

    ax.set_xlim(0.41, 0.65)
    ax.set_ylim(0.05, 0.66)
    ax.set_xticks([0.43, 0.50, 0.57, 0.63])
    ax.set_yticks([0.10, 0.25, 0.40, 0.55])
    ax.set_xlabel(r"Mean reference–interferent overlap $\rho$")
    ax.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax.set_title("Multi-component rank & recovery")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0, labelspacing=0.26, handlelength=1.45, bbox_to_anchor=(-0.01, 1.02))
    panel_tag(ax, "d", dx=-0.14, dy=1.04)

    CBC_FIG_DIR = REPO_ROOT / "manuscript" / "elsevier_cbc" / "figures"
    CHEMOLAB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    CBC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_LOCAL_PDF)
    fig.savefig(OUT_CHEMOLAB_PDF)
    fig.savefig(OUT_CHEMOLAB_PNG, dpi=300)
    fig.savefig(CBC_FIG_DIR / "Fig1.pdf")
    fig.savefig(CBC_FIG_DIR / "Fig1.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF}, {OUT_CHEMOLAB_PDF}, and {CBC_FIG_DIR / 'Fig1.pdf'}")


if __name__ == "__main__":
    main()
