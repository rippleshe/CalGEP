"""Fig. 1 (CILS & CBC): Synthetic overlapping-spectra benchmark & chemometric contrast (K=3, G=512).

2x2 quantitative Elsevier 190 mm vector figure from figures/cache/fig1_*.csv:
  a. Overlapping non-negative reference spectra (H1-H3) and unknown interferent (W1*)
     with a high-contrast Theorem 1 orthogonal projection inset (>=7.5 pt, zero color collision).
  b. Paired dumbbell comparison of CalGEP spectral sigma_1 vs. matched Reference Q-gate
     (nominal alpha = 0.01) across Null/LODO FPR and low-prevalence perturbation power.
  c. Initialization-ambiguity collapse across overlap penalty beta (categorical beta = 0
     showing blind measured-spectrum OPA starts + structured range vs. true log2-spaced beta > 0).
  d. Blind OPA resolved interferent spectrum overlay comparing true W1*, Fixed-H MCR-ALS
     (stealing H1's selective anchor peak), and CalGEP (beta = 0.25 and canonical beta = 1).
"""

from __future__ import annotations

import csv
from pathlib import Path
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
OUT_LOCAL_PDF = FIG_DIR / "Fig1_spectra_chemometrics.pdf"


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array(
        [float(r[key]) if r.get(key, "") not in ("", "nan", "NaN", "None") else np.nan for r in rows],
        dtype=np.float64,
    )


def main() -> None:
    apply_cbc_style()

    prof_rows = load_csv("fig1_spectra_profiles.csv")
    gate_rows = load_csv("fig1_spectra_gate.csv")
    rq_rows = load_csv("fig1_ref_q_comparison.csv")
    band_rows = load_csv("fig1_spectra_band.csv")
    opa_rows = load_csv("fig1_spectra_blind_opa.csv")
    rec_rows = load_csv("fig1_spectra_recovery.csv")
    res_rows = load_csv("fig1_spectra_resolved.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.75))
    gs_l = fig.add_gridspec(2, 1, left=0.075, right=0.435, top=0.938, bottom=0.085, hspace=0.39)
    gs_r = fig.add_gridspec(2, 1, left=0.612, right=0.985, top=0.938, bottom=0.085, hspace=0.39)
    axes = np.array([[fig.add_subplot(gs_l[0, 0]), fig.add_subplot(gs_r[0, 0])],
                     [fig.add_subplot(gs_l[1, 0]), fig.add_subplot(gs_r[1, 0])]])

    # ------------------------------------------------------------------
    # Panel a: Overlapping spectra + clean >=7.5 pt Theorem 1 inset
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
    ax.plot(x, h3, color=OI_SLATE, lw=1.10, ls=":", label=r"$H_3$ (ref.)")
    ax.plot(x, w1, color=OI_VERMILION, lw=1.55, label=r"$W_1^*$ (unknown)")

    # Crisp brackets for H1 selective anchor vs. shared overlap band
    y_br = 0.162
    for x0, x1, txt in [(0.06, 0.21, r"$H_1$ anchor"), (0.36, 0.51, "Shared band")]:
        ax.plot([x0, x1], [y_br, y_br], color=INK, lw=0.75)
        ax.plot([x0, x0], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
        ax.plot([x1, x1], [y_br - 0.005, y_br + 0.005], color=INK, lw=0.75)
        ax.text(0.5 * (x0 + x1), y_br + 0.006, txt, ha="center", va="bottom", fontsize=7.6, color=INK)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.255)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Normalized spectral channel")
    ax.set_ylabel("Unit-norm spectral loading")
    ax.set_title("Overlapping spectra ($K = 3, G = 512$)")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.6, columnspacing=0.65, handlelength=1.4, bbox_to_anchor=(-0.01, 1.01))

    # Theorem 1 inset: neutral black/charcoal geometry + vermilion w* only (zero color collision)
    ins = ax.inset_axes([0.55, 0.56, 0.43, 0.42])
    ins.set_xlim(-0.08, 1.32)
    ins.set_ylim(-0.26, 1.06)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.60)
    ins.set_facecolor("white")

    ins.annotate("", xy=(1.22, 0.0), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.80, mutation_scale=6))
    px, py = 0.56, 0.78
    ins.annotate("", xy=(px, py), xytext=(0.0, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color=OI_VERMILION, lw=1.40, mutation_scale=7))
    ins.plot([0.0, px], [0.0, 0.0], color=INK, lw=2.0)
    ins.plot([px, px], [0.0, py], color="#475569", lw=1.20, ls="--")
    ins.plot([px - 0.08, px - 0.08, px], [0.0, 0.08, 0.08], color=INK, lw=0.65)
    ins.text(px * 0.34, py * 0.62, r"$w^*$", fontsize=8.0, color=OI_VERMILION, fontweight="bold")
    ins.text(px * 0.44, -0.07, r"$\rho$ (leak)", ha="center", va="top", fontsize=7.5, color=INK)
    ins.text(px + 0.05, py * 0.50, r"$\sqrt{1-\rho^2}$", ha="left", va="center", fontsize=7.5, color=INK)
    ins.text(1.26, -0.07, r"$\mathrm{row}(H)$", ha="right", va="top", fontsize=7.3, color=INK)
    panel_tag(ax, "a", dx=-0.18, dy=1.04)

    # ------------------------------------------------------------------
    # Panel b: Paired dumbbell comparison of CalGEP sigma_1 vs Ref Q-gate
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="x")

    # Compute exact nominal alpha=0.01 rates from CSVs
    null_g = [r for r in gate_rows if int(r["is_null"]) == 1]
    synth_cg = 100.0 * float(np.mean([float(r["calgep_triggered"]) for r in null_g]))
    synth_q = 100.0 * float(np.mean([float(r["ref_q_triggered"]) for r in null_g]))

    def _rq_rate(cohorts: set[str], cat: str) -> tuple[float, float, int]:
        sub = [r for r in rq_rows if r["cohort"] in cohorts and r["category"] == cat]
        return (
            100.0 * float(np.mean([float(r["calgep_triggered"]) for r in sub])),
            100.0 * float(np.mean([float(r["ref_q_triggered"]) for r in sub])),
            len(sub),
        )

    zh_cg, zh_q, zh_n = _rq_rate({"Zheng_68k"}, "Matched_Null")
    lodo_cg, lodo_q, lodo_n = _rq_rate({"Kang_PBMC", "Baron_Pancreas"}, "LODO_Null")
    bar_cg, bar_q, bar_n = _rq_rate({"Baron_Pancreas"}, "LowPrev_Power")
    kng_cg, kng_q, kng_n = _rq_rate({"Kang_PBMC"}, "LowPrev_Power")
    pap_cg, pap_q, pap_n = _rq_rate({"Papalexi_ECCITE"}, "LowPrev_Power")

    items = [
        (f"Papalexi KO ({pap_n})", pap_cg, pap_q),
        (f"Kang IFN-β ({kng_n})", kng_cg, kng_q),
        (f"Baron acinar ({bar_n})", bar_cg, bar_q),
        (f"LODO nulls ({lodo_n})", lodo_cg, lodo_q),
        (f"Zheng-68k ({zh_n})", zh_cg, zh_q),
        (f"Synth. nulls ({len(null_g)})", synth_cg, synth_q),
    ]
    y_coords = np.array([0.0, 1.0, 2.0, 3.45, 4.45, 5.45], dtype=np.float64)

    ax.plot([1.0, 1.0], [-0.65, 5.65], color="#64748B", lw=0.75, ls=":", zorder=1)
    ax.axhline(2.72, color=INK, lw=0.70, ls="--", zorder=1)

    for yi, (_, v_cg, v_q) in zip(y_coords, items):
        ax.plot([v_cg, v_q], [yi, yi], color="#475569", lw=1.35, zorder=2)

    ax.scatter(
        [it[2] for it in items], y_coords,
        s=34, marker="s", facecolors="white", edgecolors=OI_VERMILION, linewidths=1.35,
        label=r"Ref. $Q$-gate ($\alpha=0.01$)", zorder=4,
    )
    ax.scatter(
        [it[1] for it in items], y_coords,
        s=38, marker="o", color=OI_BLUE, edgecolors="white", linewidths=0.45,
        label=r"CalGEP $\sigma_1$ ($\alpha=0.01$)", zorder=5,
    )

    # Crisp direct numeric labels (avoiding overlap cleanly)
    for idx_i, (yi, (_, v_cg, v_q)) in enumerate(zip(y_coords, items)):
        if idx_i >= 3:  # Null / LODO FPR block (CalGEP on left, Q on right)
            if abs(v_q - v_cg) < 6.0:
                ax.text(max(v_cg, v_q) + 3.2, yi, f"{v_cg:.0f}% vs. {v_q:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
            else:
                ax.text(v_q + 3.2, yi, f"{v_cg:.0f}% vs. {v_q:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
        else:  # Low-prevalence power block (Q on left, CalGEP on right)
            if v_cg >= 98.0:
                ax.text(v_q - 3.2, yi, f"{v_q:.0f}%", ha="right", va="center", fontsize=7.5, color=INK)
                ax.text(v_cg + 2.8, yi, f"{v_cg:.0f}%", ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")
            else:
                ax.text(v_cg + 3.2, yi, f"{v_cg:.0f}% vs. {v_q:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)

    ax.text(115.0, 5.45, "Null / LODO FPR ↓", ha="right", va="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.text(115.0, 2.40, "Low-prev. power ↑", ha="right", va="center", fontsize=7.5, fontweight="bold", color=INK)

    ax.set_yticks(y_coords)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.7)
    ax.set_xlim(-6.0, 118.0)
    ax.set_ylim(-0.65, 6.28)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Trigger rate at nominal α = 0.01 (%)")
    ax.set_title(r"Spectral $\sigma_1$ vs. Frobenius $Q$-gate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.04), ncol=2, frameon=False, fontsize=7.4, columnspacing=0.65, handletextpad=0.28)
    panel_tag(ax, "b", dx=-0.28, dy=1.04)

    # ------------------------------------------------------------------
    # Panel c: Blind OPA & structured init. ambiguity vs. true log beta
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_open_axes(ax, grid_axis="y")

    pos_betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    # True log2 spacing mapped cleanly onto x in [1.2, 6.2]
    b_min_l, b_max_l = np.log2(0.1), np.log2(4.0)

    def _x_beta(bv: float) -> float:
        return 1.25 + 5.05 * (np.log2(bv) - b_min_l) / (b_max_l - b_min_l)

    x_pos_b = [_x_beta(bv) for bv in pos_betas]

    # Vertical dashed divider between categorical beta = 0 and log-spaced beta > 0
    ax.axvline(0.68, color="#64748B", lw=0.80, ls="--", zorder=1)

    nnls_nrmse = float(np.mean([
        float(r["c_nrmse_act"])
        for r in rec_rows
        if r["regime"] == "exact_coupled" and r["method"] == "Closed_NNLS"
    ]))
    ax.axhline(nnls_nrmse, color=OI_SLATE, lw=0.95, ls=":", zorder=1)
    ax.text(6.42, nnls_nrmse + 0.018, f"Closed-NNLS ({nnls_nrmse:.2f})", ha="right", va="bottom", fontsize=7.4, color=INK)

    # At beta = 0: show BOTH 10 blind measured-spectrum (OPA) starts (seed 0) AND structured range
    opa_mcr_s0 = [
        float(r["c_nrmse_act"]) for r in opa_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "Fixed_H_MCR_ALS" and int(r["seed"]) == 0
    ]
    opa_mcr_all = [
        float(r["c_nrmse_act"]) for r in opa_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "Fixed_H_MCR_ALS"
    ]
    band_mcr_all = [
        float(r["c_nrmse_act"]) for r in band_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "Fixed_H_MCR_ALS" and abs(float(r["beta"])) < 1e-9
    ]
    opa_h0_s0 = [
        float(r["c_nrmse_act"]) for r in opa_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "CalGEP_HALS" and abs(float(r["beta"])) < 1e-9 and int(r["seed"]) == 0
    ]
    band_h0_all = [
        float(r["c_nrmse_act"]) for r in band_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "CalGEP_HALS" and abs(float(r["beta"])) < 1e-9
    ]

    rng_jit = np.random.default_rng(7)
    x_mcr = -0.22
    # Structured transfer range (thin vertical line)
    ax.vlines(x_mcr, min(band_mcr_all), max(band_mcr_all), color=OI_VERMILION, lw=1.2, alpha=0.65, zorder=3)
    ax.plot([x_mcr - 0.10, x_mcr + 0.10], [min(band_mcr_all), min(band_mcr_all)], color=OI_VERMILION, lw=1.0, zorder=3)
    ax.plot([x_mcr - 0.10, x_mcr + 0.10], [max(band_mcr_all), max(band_mcr_all)], color=OI_VERMILION, lw=1.0, zorder=3)
    # 10 blind OPA starts (jittered filled markers)
    ax.scatter(
        x_mcr + rng_jit.uniform(-0.09, 0.09, size=len(opa_mcr_s0)),
        opa_mcr_s0,
        s=22, color=OI_VERMILION, alpha=0.80, edgecolors="white", linewidths=0.35,
        label=r"Fixed-$H$ MCR-ALS ($\beta=0$)", zorder=5,
    )

    x_h0 = 0.24
    ax.vlines(x_h0, min(band_h0_all), max(opa_h0_s0), color=OI_AMBER, lw=1.2, alpha=0.65, zorder=3)
    ax.plot([x_h0 - 0.10, x_h0 + 0.10], [min(band_h0_all), min(band_h0_all)], color=OI_AMBER, lw=1.0, zorder=3)
    ax.plot([x_h0 - 0.10, x_h0 + 0.10], [max(opa_h0_s0), max(opa_h0_s0)], color=OI_AMBER, lw=1.0, zorder=3)
    ax.scatter(
        x_h0 + rng_jit.uniform(-0.08, 0.08, size=len(opa_h0_s0)),
        opa_h0_s0,
        s=20, marker="s", color=OI_AMBER, alpha=0.85, edgecolors="white", linewidths=0.35,
        label=r"Unreg. HALS ($\beta=0$)", zorder=5,
    )

    # Positive beta curves (mean over 5 seeds x 10 blind OPA starts; identical to structured starts within <2e-4)
    ex_means, ga_means = [], []
    for bv in pos_betas:
        ex_v = [
            float(r["c_nrmse_act"]) for r in opa_rows
            if r["anchor_mode"] == "exact_compact" and r["solver"] == "CalGEP_HALS" and abs(float(r["beta"]) - bv) < 1e-9
        ]
        ga_v = [
            float(r["c_nrmse_act"]) for r in opa_rows
            if r["anchor_mode"] == "gaussian_tail" and r["solver"] == "CalGEP_HALS" and abs(float(r["beta"]) - bv) < 1e-9
        ]
        ex_means.append(float(np.mean(ex_v)))
        ga_means.append(float(np.mean(ga_v)))

    ax.plot(x_pos_b, ex_means, color=OI_BLUE, lw=1.55, marker="o", ms=4.5, label="CalGEP (exact anchors)", zorder=6)
    ax.plot(x_pos_b, ga_means, color=OI_TEAL, lw=1.35, ls="--", marker="^", ms=4.3, label="CalGEP (Gaussian tails)", zorder=5)

    ax.text(6.42, 0.028, "All blind OPA & structured\n" + r"starts collapse ($\mathrm{span} < 2\times 10^{-4}$)",
            ha="right", va="bottom", fontsize=7.2, color=INK)
    ax.text(-0.02, 0.885, f"OPA:\n{min(opa_mcr_all):.2f}–{max(opa_mcr_all):.2f}", ha="center", va="top", fontsize=7.0, color=INK)

    ax.set_xlim(-0.65, 6.55)
    ax.set_ylim(0.0, 0.92)
    ax.set_xticks([0.0] + x_pos_b)
    ax.set_xticklabels(["0", "0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(r"Overlap penalty $\beta$ (log scale for $\beta > 0$)")
    ax.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax.set_title("Blind OPA & structured init. ambiguity")
    ax.legend(loc="upper right", frameon=False, fontsize=7.1, labelspacing=0.22, bbox_to_anchor=(1.02, 1.02))
    panel_tag(ax, "c", dx=-0.18, dy=1.04)

    # ------------------------------------------------------------------
    # Panel d: Blind OPA resolved interferent spectrum overlay
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")
    xr = _col(res_rows, "x_axis")
    w_true = _col(res_rows, "W1_true")
    w_mcr = _col(res_rows, "W1_mcr_blind_opa")
    w_b025 = _col(res_rows, "W1_calgep_b025_opa")
    w_b1 = _col(res_rows, "W1_calgep_b1_opa")

    cos_mcr = float(np.dot(w_mcr, w_true))
    cos_b025 = float(np.dot(w_b025, w_true))
    cos_b1 = float(np.dot(w_b1, w_true))

    ax.plot(xr, w_true, color=INK, lw=1.60, label=r"True interferent $W_1^*$", zorder=5)
    ax.plot(xr, w_mcr, color=OI_VERMILION, lw=1.35, ls="--", label=rf"Fixed-$H$ MCR-ALS ($\cos = {cos_mcr:.2f}$)", zorder=4)
    ax.plot(xr, w_b025, color=OI_TEAL, lw=1.30, ls="-.", label=rf"CalGEP $\beta = 0.25$ ($\cos = {cos_b025:.2f}$)", zorder=6)
    ax.plot(xr, w_b1, color=OI_BLUE, lw=1.30, ls="-", label=rf"CalGEP $\beta = 1$ ($\cos = {cos_b1:.2f}$)", zorder=3)

    # Crisp bracket marking the stolen H1 anchor peak
    y_st = 0.128
    ax.plot([0.06, 0.21], [y_st, y_st], color=OI_VERMILION, lw=0.85)
    ax.plot([0.06, 0.06], [y_st - 0.004, y_st + 0.004], color=OI_VERMILION, lw=0.85)
    ax.plot([0.21, 0.21], [y_st - 0.004, y_st + 0.004], color=OI_VERMILION, lw=0.85)
    ax.text(0.135, y_st + 0.006, r"$H_1$ anchor theft" + "\n(MCR-ALS)", ha="center", va="bottom", fontsize=7.4, color=INK)

    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.0, 0.300)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xlabel("Normalized spectral channel")
    ax.set_ylabel("Unit-norm resolved loading")
    ax.set_title("Blind OPA resolved spectrum")
    ax.legend(loc="upper right", frameon=False, fontsize=7.2, labelspacing=0.24, handlelength=1.45, bbox_to_anchor=(1.01, 1.01))
    panel_tag(ax, "d", dx=-0.18, dy=1.04)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
