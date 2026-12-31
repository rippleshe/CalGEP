"""Fig. 1 (CILS & CBC): Synthetic overlapping-spectra benchmark & chemometric contrast (K=3, G=512).

2x2 quantitative Elsevier 190 mm vector figure from figures/cache/fig1_*.csv:
  a. Overlapping non-negative reference spectra (H1-H3 shaded slate bands) and unknown
     interferent W1* (charcoal curve) with direct black peak labels and shared-overlap tint.
  b. Horizontal paired-bar comparison of CalGEP spectral sigma_1 vs. matched Reference Q-gate
     (nominal alpha = 0.01) across Null/LODO FPR (top) and low-prevalence power (bottom).
  c. Categorical initialization-ambiguity comparison: blind OPA raw starts & structured range
     at beta = 0 (Fixed-H MCR-ALS & unregularized HALS) vs. collapsed CalGEP bars across beta > 0.
  d. Vertically aligned 2-track resolved spectra (small multiples) from the same blind OPA start:
     Fixed-H MCR-ALS (top, stealing H1's selective anchor peak) vs. CalGEP (bottom) overlaid on
     the filled silhouette of ground-truth W1*.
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
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig1_spectra_chemometrics.pdf"

# ---- Editorial Scientific Palette (data marks only; ALL typography is pure black INK) ----
C_NAVY = "#1F4E79"       # CalGEP (primary across b, c, d)
C_TEAL = "#2A8C82"       # CalGEP secondary (beta = 0.25 / Gaussian tails)
C_CRIMSON = "#C0392B"    # Rival / failure mode (Ref Q-gate, Fixed-H MCR-ALS)
C_CRIMSON_LT = "#E79484" # Soft crimson bar/fill tint
C_OCHRE = "#C67D24"      # Unregularized HALS (beta = 0)
C_OCHRE_LT = "#F2D29B"   # Soft ochre range fill
C_CHARCOAL = "#1A202C"   # Ground-truth unknown W1* (consistent in a & d)
C_REF1 = "#5A6B7C"       # Frozen reference H1 (slate)
C_REF2 = "#8494A5"       # Frozen reference H2 (light slate)
C_REF3 = "#9EABB8"       # Frozen reference H3 (muted slate)
C_SILH = "#DDE3EA"       # Filled silhouette of true W1* in panel d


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

    # Independent left/right column grids so Panel b's y-labels have clean breathing room
    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.75))
    gs_l = gridspec.GridSpec(
        2, 1, left=0.078, right=0.445, top=0.935, bottom=0.105, hspace=0.42,
        height_ratios=[1.0, 1.04],
    )
    gs_r = gridspec.GridSpec(
        2, 1, left=0.610, right=0.985, top=0.935, bottom=0.105, hspace=0.42,
        height_ratios=[1.0, 1.04],
    )

    # ------------------------------------------------------------------
    # Panel a: Overlapping spectra — shaded slate ref bands + bold W1*
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs_l[0, 0])
    style_open_axes(ax, grid_axis="y")
    x = _col(prof_rows, "x_axis")
    h1 = _col(prof_rows, "H1_exact")
    h2 = _col(prof_rows, "H2_exact")
    h3 = _col(prof_rows, "H3_exact")
    w1 = _col(prof_rows, "W1_exact")

    ax.fill_between(x, 0.0, h1, color=C_REF1, alpha=0.17, zorder=1)
    ax.fill_between(x, 0.0, h2, color=C_REF2, alpha=0.13, zorder=1)
    ax.fill_between(x, 0.0, h3, color=C_REF3, alpha=0.10, zorder=1)
    ax.plot(x, h1, color=C_REF1, lw=1.15, ls="-", zorder=2)
    ax.plot(x, h2, color=C_REF2, lw=1.05, ls="--", zorder=2)
    ax.plot(x, h3, color=C_REF3, lw=1.05, ls=":", zorder=2)

    overlap_h1_w1 = np.minimum(h1, w1)
    ax.fill_between(x, 0.0, overlap_h1_w1, color=C_CRIMSON, alpha=0.18, zorder=3)
    ax.plot(x, w1, color=C_CHARCOAL, lw=1.75, zorder=4)

    # Direct pure-black peak labels (no bloated legend, no colored text)
    ax.text(0.135, 0.136, r"$H_1$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(0.135, 0.156, "(anchor)", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax.text(0.280, 0.139, r"$H_2$", ha="center", va="bottom", fontsize=8.0, color=INK)
    ax.text(0.500, 0.158, r"$W_1^*$ (unknown)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(0.432, 0.022, "Overlap", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax.text(0.865, 0.140, r"$H_3$", ha="center", va="bottom", fontsize=8.0, color=INK)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.192)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.05, 0.10, 0.15])
    ax.set_xlabel("Normalized spectral channel")
    ax.set_ylabel("Unit-norm spectral loading")
    ax.set_title("Frozen reference & unknown interferent")
    panel_tag(ax, "a", dx=-0.18, dy=1.05)

    # ------------------------------------------------------------------
    # Panel b: Clean horizontal paired bars — CalGEP sigma_1 vs Ref Q-gate
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs_r[0, 0])
    style_open_axes(ax, grid_axis="x")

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
    y_coords = np.array([0.0, 1.0, 2.0, 3.35, 4.35, 5.35], dtype=np.float64)
    bh = 0.34

    ax.axhline(2.67, color="#94A3B8", lw=0.75, ls="--", zorder=1)

    cg_vals = [it[1] for it in items]
    q_vals = [it[2] for it in items]

    # Paired horizontal bars starting cleanly at 0 (G-002)
    ax.barh(
        y_coords + bh * 0.52, cg_vals, height=bh,
        color=C_NAVY, edgecolor="none", label=r"CalGEP $\sigma_1$", zorder=3,
    )
    ax.barh(
        y_coords - bh * 0.52, q_vals, height=bh,
        color=C_CRIMSON_LT, edgecolor=C_CRIMSON, linewidth=0.70, label=r"Ref. $Q$-gate", zorder=3,
    )

    # Pure-black right-tip exact counts/rates (uniform alignment, zero overlap)
    for yi, v_cg, v_q in zip(y_coords, cg_vals, q_vals):
        ax.text(v_cg + 2.2, yi + bh * 0.52, f"{v_cg:.0f}%", ha="left", va="center", fontsize=7.3, fontweight="bold", color=INK)
        ax.text(v_q + 2.2, yi - bh * 0.52, f"{v_q:.0f}%", ha="left", va="center", fontsize=7.3, color=INK)

    # Section labels tucked cleanly into open right space (zero overlap with 100% bar)
    ax.text(118.0, 5.35, "Null / LODO FPR", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax.text(118.0, 0.00, "Low-prev. power", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)

    ax.set_yticks(y_coords)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.6)
    ax.set_xlim(0.0, 120.0)
    ax.set_ylim(-0.62, 6.32)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Trigger rate at α = 0.01 (%)")
    ax.set_title(r"Spectral $\sigma_1$ vs. Frobenius $Q$-gate")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.48, 1.04),
        ncol=2, frameon=False, fontsize=7.6, columnspacing=1.0, handlelength=1.1,
    )
    panel_tag(ax, "b", dx=-0.34, dy=1.05)

    # ------------------------------------------------------------------
    # Panel c: Categorical ambiguity & bias-variance trade-off (NO line chart)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs_l[1, 0])
    style_open_axes(ax, grid_axis="y")

    pos_betas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    nnls_nrmse = float(np.mean([
        float(r["c_nrmse_act"])
        for r in rec_rows
        if r["regime"] == "exact_coupled" and r["method"] == "Closed_NNLS"
    ]))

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
        # Compute per-seed means first so SD reflects the 5 independent simulation seeds cleanly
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

    x_unreg = [0.0, 1.0]
    x_cal = [2.25, 3.25, 4.25, 5.25, 6.25, 7.25]

    ax.axvline(1.62, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    ax.axhline(nnls_nrmse, color=INK, lw=0.80, ls=":", zorder=1)
    ax.text(7.70, nnls_nrmse + 0.018, f"Closed-NNLS ({nnls_nrmse:.2f})", ha="right", va="bottom", fontsize=7.2, color=INK)

    rng_jit = np.random.default_rng(7)
    bar_w = 0.52

    # Slot 0: Fixed-H MCR-ALS structured range + 10 blind OPA starts
    ax.bar(
        x_unreg[0], max(band_mcr_all) - min(band_mcr_all), bottom=min(band_mcr_all),
        width=bar_w, color=C_CRIMSON_LT, alpha=0.35, edgecolor=C_CRIMSON, lw=0.85, zorder=2,
        label=r"$\beta=0$ range",
    )
    ax.scatter(
        x_unreg[0] + rng_jit.uniform(-0.14, 0.14, size=len(opa_mcr_s0)),
        opa_mcr_s0,
        s=20, color=C_CRIMSON, edgecolors="white", linewidths=0.35, zorder=5,
        label="Blind OPA starts",
    )

    # Slot 1: Unreg. HALS structured range + 10 blind OPA starts
    ax.bar(
        x_unreg[1], max(opa_h0_s0) - min(band_h0_all), bottom=min(band_h0_all),
        width=bar_w, color=C_OCHRE_LT, alpha=0.45, edgecolor=C_OCHRE, lw=0.85, zorder=2,
    )
    ax.scatter(
        x_unreg[1] + rng_jit.uniform(-0.14, 0.14, size=len(opa_h0_s0)),
        opa_h0_s0,
        s=19, marker="s", color=C_OCHRE, edgecolors="white", linewidths=0.35, zorder=5,
    )

    # Slots 2..7: CalGEP bars (exact anchors, 5-seed mean +/- SD) + sea-teal diamonds (Gaussian tails)
    ax.bar(
        x_cal, ex_means, yerr=ex_sds, width=bar_w,
        color=C_NAVY, alpha=0.90, edgecolor="none",
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0, capthick=0.75),
        zorder=3, label="CalGEP (exact)",
    )
    ax.scatter(
        x_cal, ga_means, s=26, marker="D",
        facecolors="white", edgecolors=C_TEAL, linewidths=1.25, zorder=6,
        label="CalGEP (Gauss.)",
    )

    # Clean direct span label centered over the low beta=0.1..1 bars (well clear of beta=4)
    ax.text(
        4.10, 0.405, r"Init. span $< 2\times 10^{-4}$",
        ha="center", va="bottom", fontsize=7.3, color=INK,
    )

    ax.set_xlim(-0.55, 7.82)
    ax.set_ylim(0.0, 0.90)
    ax.set_xticks(x_unreg + x_cal)
    ax.set_xticklabels(["MCR\n(0)", "HALS\n(0)", "0.1", "0.25", "0.5", "1", "2", "4"], fontsize=7.5)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(r"Solver / overlap penalty $\beta$")
    ax.set_ylabel(r"Active-cell $C^*$ NRMSE")
    ax.set_title("Initialization ambiguity vs. penalty")
    ax.legend(
        loc="upper right", ncol=2, frameon=False, fontsize=7.0,
        columnspacing=0.60, handlelength=1.05, handletextpad=0.32,
        bbox_to_anchor=(1.02, 1.02),
    )
    panel_tag(ax, "c", dx=-0.18, dy=1.05)

    # ------------------------------------------------------------------
    # Panel d: Vertically aligned 2-track resolved spectra (small multiples)
    # ------------------------------------------------------------------
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_r[1, 0], hspace=0.18)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    xr = _col(res_rows, "x_axis")
    w_true = _col(res_rows, "W1_true")
    w_mcr = _col(res_rows, "W1_mcr_blind_opa")
    w_b025 = _col(res_rows, "W1_calgep_b025_opa")
    w_b1 = _col(res_rows, "W1_calgep_b1_opa")

    cos_mcr = float(np.dot(w_mcr, w_true))
    cos_b025 = float(np.dot(w_b025, w_true))
    cos_b1 = float(np.dot(w_b1, w_true))

    # Top track: Fixed-H MCR-ALS vs. grey filled silhouette of true W1*
    style_open_axes(ax_d1, grid_axis="y")
    ax_d1.fill_between(xr, 0.0, w_true, color=C_SILH, alpha=0.85, zorder=1, label=r"True $W_1^*$")
    ax_d1.plot(xr, w_true, color=C_CHARCOAL, lw=0.95, zorder=2)
    ax_d1.fill_between(xr, 0.0, w_mcr, where=(xr < 0.24), color=C_CRIMSON, alpha=0.22, zorder=3)
    ax_d1.plot(xr, w_mcr, color=C_CRIMSON, lw=1.45, ls="--", zorder=4, label=rf"MCR-ALS ($\cos={cos_mcr:.2f}$)")
    ax_d1.text(0.135, 0.082, r"Stolen $H_1$" + "\nanchor", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax_d1.set_xlim(0.0, 0.96)
    ax_d1.set_ylim(0.0, 0.235)
    ax_d1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_d1.set_xticklabels([])
    ax_d1.set_yticks([0.0, 0.10, 0.20])
    ax_d1.set_ylabel("Loading", fontsize=8.2)
    ax_d1.set_title("Blind OPA resolved spectrum")
    ax_d1.legend(
        loc="upper right", frameon=False, fontsize=7.1,
        handlelength=1.25, labelspacing=0.16, bbox_to_anchor=(1.02, 1.05),
    )
    panel_tag(ax_d1, "d", dx=-0.20, dy=1.10)

    # Bottom track: CalGEP (beta=0.25 & beta=1) vs. identical true W1* silhouette
    style_open_axes(ax_d2, grid_axis="y")
    ax_d2.fill_between(xr, 0.0, w_true, color=C_SILH, alpha=0.85, zorder=1)
    ax_d2.plot(xr, w_true, color=C_CHARCOAL, lw=0.95, zorder=2)
    ax_d2.plot(xr, w_b025, color=C_NAVY, lw=1.45, ls="-", zorder=4, label=rf"CalGEP $\beta=0.25$ ({cos_b025:.2f})")
    ax_d2.plot(xr, w_b1, color=C_TEAL, lw=1.20, ls="-.", zorder=3, label=rf"CalGEP $\beta=1$ ({cos_b1:.2f})")
    ax_d2.set_xlim(0.0, 0.96)
    ax_d2.set_ylim(0.0, 0.235)
    ax_d2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_d2.set_yticks([0.0, 0.10, 0.20])
    ax_d2.set_ylabel("Loading", fontsize=8.2)
    ax_d2.set_xlabel("Normalized spectral channel")
    ax_d2.legend(
        loc="upper right", frameon=False, fontsize=7.1,
        handlelength=1.25, labelspacing=0.16, bbox_to_anchor=(1.02, 1.05),
    )

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
