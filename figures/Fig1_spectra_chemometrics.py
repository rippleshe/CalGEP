"""Fig. 1 (CILS & CBC): Synthetic overlapping-spectra unmixing & rotational ambiguity control (K=3, G=512).

Clean 2-tier editorial architecture (190 mm double-column, pure-black Arial typography):
  Top tier (a-c, three aligned spectral panels sharing identical axes [0, 1] x [0, 0.21]):
    a. Frozen reference spectra (H1-H3 shaded slate bands) and unknown interferent W1* (charcoal).
    b. Fixed-H MCR-ALS resolved spectrum from blind OPA start (crimson, stealing H1's anchor peak).
    c. CalGEP resolved spectra from the same blind OPA start (navy beta=0.25, teal beta=1).
  Bottom tier (d, full-width quantitative anchor):
    d. Active-cell C* NRMSE across Closed-NNLS, unregularized beta=0 solvers (blind OPA starts +
       structured transfer ranges), and CalGEP across beta in [0.1, 4] (exact anchors & Gaussian tails).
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

C_CRIMSON_LT = "#E79484"
C_OCHRE_LT = "#F2D29B"
C_SLATE_LT = "#B8C4D0"
C_CHARCOAL = "#1A202C"
C_REF1 = "#5A6B7C"
C_REF2 = "#8494A5"
C_REF3 = "#9EABB8"
C_SILH = "#DDE3EA"


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array(
        [float(r[key]) if r.get(key, "") not in ("", "nan", "NaN", "None") else np.nan for r in rows],
        dtype=np.float64,
    )


def main() -> None:
    apply_cbc_style()

    prof_rows = load_csv("fig1_spectra_profiles.csv")
    band_rows = load_csv("fig1_spectra_band.csv")
    opa_rows = load_csv("fig1_spectra_blind_opa.csv")
    rec_rows = load_csv("fig1_spectra_recovery.csv")
    res_rows = load_csv("fig1_spectra_resolved.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.69))

    # Tier 1: Three aligned spectral panels (identical x & y scales)
    gs_top = gridspec.GridSpec(
        1, 3, left=0.075, right=0.985, top=0.915, bottom=0.570, wspace=0.26,
    )
    # Tier 2: Full-width initialization-ambiguity collapse anchor panel
    gs_bot = gridspec.GridSpec(
        1, 1, left=0.075, right=0.985, top=0.415, bottom=0.105,
    )

    x = _col(prof_rows, "x_axis")
    h1 = _col(prof_rows, "H1_exact")
    h2 = _col(prof_rows, "H2_exact")
    h3 = _col(prof_rows, "H3_exact")
    w1 = _col(prof_rows, "W1_exact")

    xr = _col(res_rows, "x_axis")
    w_true = _col(res_rows, "W1_true")
    w_mcr = _col(res_rows, "W1_mcr_blind_opa")
    w_b025 = _col(res_rows, "W1_calgep_b025_opa")
    w_b1 = _col(res_rows, "W1_calgep_b1_opa")

    cos_mcr = float(np.dot(w_mcr, w_true))
    cos_b025 = float(np.dot(w_b025, w_true))
    cos_b1 = float(np.dot(w_b1, w_true))

    # ------------------------------------------------------------------
    # Panel a: Frozen reference H1-H3 & unknown interferent W1*
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_open_axes(ax_a, grid_axis="y")
    ax_a.fill_between(x, 0.0, h1, color=C_REF1, alpha=0.17, zorder=1)
    ax_a.fill_between(x, 0.0, h2, color=C_REF2, alpha=0.13, zorder=1)
    ax_a.fill_between(x, 0.0, h3, color=C_REF3, alpha=0.10, zorder=1)
    ax_a.plot(x, h1, color=C_REF1, lw=1.10, ls="-", zorder=2)
    ax_a.plot(x, h2, color=C_REF2, lw=1.00, ls="--", zorder=2)
    ax_a.plot(x, h3, color=C_REF3, lw=1.00, ls=":", zorder=2)

    ax_a.fill_between(x, 0.0, np.minimum(h1, w1), color=OI_VERMILION, alpha=0.18, zorder=3)
    ax_a.plot(x, w1, color=C_CHARCOAL, lw=1.65, zorder=4)

    ax_a.text(0.135, 0.136, r"$H_1$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax_a.text(0.135, 0.158, "(anchor)", ha="center", va="bottom", fontsize=7.0, color=INK)
    ax_a.text(0.285, 0.140, r"$H_2$", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax_a.text(0.505, 0.160, r"$W_1^*$", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=INK)
    ax_a.text(0.865, 0.140, r"$H_3$", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax_a.text(0.435, 0.018, "Overlap", ha="center", va="bottom", fontsize=7.0, color=INK)

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 0.245)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax_a.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_a.set_xlabel("Spectral channel")
    ax_a.set_ylabel("Unit-norm loading")
    ax_a.set_title("True overlap ($K=3, G=512$)")
    panel_tag(ax_a, "a", dx=-0.24, dy=1.06)

    # ------------------------------------------------------------------
    # Panel b: Fixed-H MCR-ALS blind OPA resolved spectrum (steals H1)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_open_axes(ax_b, grid_axis="y")
    ax_b.fill_between(xr, 0.0, w_true, color=C_SILH, alpha=0.88, zorder=1, label=r"True $W_1^*$")
    ax_b.plot(xr, w_true, color=C_CHARCOAL, lw=0.95, zorder=2)
    ax_b.fill_between(xr, 0.0, w_mcr, where=(xr < 0.24), color=OI_VERMILION, alpha=0.22, zorder=3)
    ax_b.plot(xr, w_mcr, color=OI_VERMILION, lw=1.45, ls="--", zorder=4, label=rf"MCR-ALS ($\cos={cos_mcr:.2f}$)")

    ax_b.text(0.145, 0.078, r"Stolen $H_1$" + "\nanchor", ha="center", va="bottom", fontsize=7.1, color=INK)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 0.245)
    ax_b.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_b.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax_b.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_b.set_xlabel("Spectral channel")
    ax_b.set_ylabel("Unit-norm loading")
    ax_b.set_title(r"Fixed-$H$ MCR-ALS (blind OPA)")
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.25, labelspacing=0.18, bbox_to_anchor=(1.02, 1.03))
    panel_tag(ax_b, "b", dx=-0.24, dy=1.06)

    # ------------------------------------------------------------------
    # Panel c: CalGEP blind OPA resolved spectra (clean unmixing)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_top[0, 2])
    style_open_axes(ax_c, grid_axis="y")
    ax_c.fill_between(xr, 0.0, w_true, color=C_SILH, alpha=0.88, zorder=1)
    ax_c.plot(xr, w_true, color=C_CHARCOAL, lw=0.95, zorder=2)
    ax_c.plot(xr, w_b025, color=OI_BLUE, lw=1.45, ls="-", zorder=4, label=rf"$\beta=0.25$ ($\cos={cos_b025:.2f}$)")
    ax_c.plot(xr, w_b1, color=OI_TEAL, lw=1.20, ls="-.", zorder=3, label=rf"$\beta=1$ ($\cos={cos_b1:.2f}$)")

    ax_c.text(0.145, 0.022, "Zero anchor\nbleed", ha="center", va="bottom", fontsize=7.0, color=INK)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 0.245)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax_c.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_c.set_xlabel("Spectral channel")
    ax_c.set_ylabel("Unit-norm loading")
    ax_c.set_title("CalGEP (blind OPA)")
    ax_c.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.25, labelspacing=0.18, bbox_to_anchor=(1.02, 1.03))
    panel_tag(ax_c, "c", dx=-0.24, dy=1.06)

    # ------------------------------------------------------------------
    # Panel d (Full-width bottom anchor): Multi-start concentration NRMSE
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_d, grid_axis="y")

    pos_betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    nnls_vals = np.array([
        float(r["c_nrmse_act"])
        for r in rec_rows
        if r["regime"] == "exact_coupled" and r["method"] == "Closed_NNLS"
    ], dtype=np.float64)
    nnls_mean = float(np.mean(nnls_vals))
    nnls_sd = float(np.std(nnls_vals, ddof=1))

    opa_mcr_s0 = [
        float(r["c_nrmse_act"]) for r in opa_rows
        if r["anchor_mode"] == "exact_compact" and r["solver"] == "Fixed_H_MCR_ALS" and int(r["seed"]) == 0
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

    ex_means, ex_sds, ga_means = [], [], []
    for bv in pos_betas:
        ex_seed_means = [
            float(np.mean([
                float(r["c_nrmse_act"]) for r in opa_rows
                if r["anchor_mode"] == "exact_compact" and r["solver"] == "CalGEP_HALS"
                and abs(float(r["beta"]) - bv) < 1e-9 and int(r["seed"]) == sd
            ]))
            for sd in range(5)
        ]
        ga_seed_means = [
            float(np.mean([
                float(r["c_nrmse_act"]) for r in opa_rows
                if r["anchor_mode"] == "gaussian_tail" and r["solver"] == "CalGEP_HALS"
                and abs(float(r["beta"]) - bv) < 1e-9 and int(r["seed"]) == sd
            ]))
            for sd in range(5)
        ]
        ex_means.append(float(np.mean(ex_seed_means)))
        ex_sds.append(float(np.std(ex_seed_means, ddof=1)))
        ga_means.append(float(np.mean(ga_seed_means)))

    # 9 crisp categorical slots across full 190 mm width
    x_nnls = 0.0
    x_mcr = 1.1
    x_h0 = 2.1
    x_cal = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
    bar_w = 0.54

    ax_d.axvline(2.80, color="#94A3B8", lw=0.80, ls="--", zorder=1)
    ax_d.axhline(nnls_mean, color=INK, lw=0.80, ls=":", zorder=1)
    ax_d.text(8.92, nnls_mean + 0.018, f"Closed-NNLS baseline ({nnls_mean:.2f})", ha="right", va="bottom", fontsize=7.4, color=INK)

    # Slot 0: Closed-NNLS baseline bar (mean +/- SD)
    ax_d.bar(
        x_nnls, nnls_mean, yerr=nnls_sd, width=bar_w,
        color=C_SLATE_LT, edgecolor=OI_SLATE, lw=0.80,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0, capthick=0.75),
        zorder=3,
    )

    # Slots 1-2: Unregularized beta = 0 structured range + 10 blind OPA starts
    rng_jit = np.random.default_rng(7)
    ax_d.bar(
        x_mcr, max(band_mcr_all) - min(band_mcr_all), bottom=min(band_mcr_all),
        width=bar_w, color=C_CRIMSON_LT, alpha=0.35, edgecolor=OI_VERMILION, lw=0.85, zorder=2,
        label=r"$\beta = 0$ structured range",
    )
    ax_d.scatter(
        x_mcr + rng_jit.uniform(-0.14, 0.14, size=len(opa_mcr_s0)),
        opa_mcr_s0,
        s=22, color=OI_VERMILION, edgecolors="white", linewidths=0.35, zorder=5,
        label="Blind OPA starts (n = 10)",
    )

    ax_d.bar(
        x_h0, max(opa_h0_s0) - min(band_h0_all), bottom=min(band_h0_all),
        width=bar_w, color=C_OCHRE_LT, alpha=0.45, edgecolor=OI_AMBER, lw=0.85, zorder=2,
    )
    ax_d.scatter(
        x_h0 + rng_jit.uniform(-0.14, 0.14, size=len(opa_h0_s0)),
        opa_h0_s0,
        s=20, marker="s", color=OI_AMBER, edgecolors="white", linewidths=0.35, zorder=5,
    )

    # Slots 3-8: CalGEP across beta > 0 (exact anchors bars + Gaussian-tail diamonds)
    ax_d.bar(
        x_cal, ex_means, yerr=ex_sds, width=bar_w,
        color=OI_BLUE, alpha=0.90, edgecolor="none",
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0, capthick=0.75),
        zorder=3, label="CalGEP (exact anchors, mean ± SD)",
    )
    ax_d.scatter(
        x_cal, ga_means, s=30, marker="D",
        facecolors="white", edgecolors=OI_TEAL, linewidths=1.30, zorder=6,
        label="CalGEP (Gaussian tails)",
    )

    ax_d.text(
        5.55, 0.395,
        r"All blind OPA & structured starts collapse ($\mathrm{span} < 2\times 10^{-4}$)",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK,
    )

    ax_d.set_xlim(-0.58, 9.05)
    ax_d.set_ylim(0.0, 0.88)
    ax_d.set_xticks([x_nnls, x_mcr, x_h0] + x_cal)
    ax_d.set_xticklabels(
        ["Closed-\nNNLS", "MCR-ALS\n(β = 0)", "HALS\n(β = 0)", "0.1", "0.25", "0.5", "1", "2", "4"],
        fontsize=7.6,
    )
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_d.set_xlabel(r"Solver / CalGEP overlap penalty $\beta$")
    ax_d.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax_d.set_title("Multi-start concentration error and initialization-ambiguity collapse", pad=22.0)
    ax_d.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.005),
        ncol=4, frameon=False, fontsize=7.2,
        columnspacing=0.95, handlelength=1.15, handletextpad=0.35,
    )
    panel_tag(ax_d, "d", dx=-0.075, dy=1.16)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
