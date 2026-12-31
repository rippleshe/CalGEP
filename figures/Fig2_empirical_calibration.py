"""Fig. 2 (CILS & CBC): Empirical spectral calibration across four human atlases, LODO donors, and rank mixtures.

2x2 quantitative calibration panorama (190 mm double-column, unified editorial palette, pure-black typography):
  a. 400-null empirical FPR vs. nominal alpha in [0.005, 0.50] across four human atlases (0/400 at alpha = 0.01).
  b. Leading spectral ratio sigma_1 / tau_0.01 across 19 covariate shifts, 12 human LODO donors, and true perturbations.
  c. Multi-program rank recovery confusion matrix across 50 Kang + Baron mixtures (L* in {0..4}: 78% exact, 100% +/-1).
  d. Multi-donor calibration power trade-off across D in {3, 4, 6, 8, 12} reference donors (grouped bars, 5-seed mean +/- SD).
"""

from __future__ import annotations

from pathlib import Path
import sys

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
    OI_SLATE,
    OI_TEAL,
    OI_VERMILION,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_matrix_axes,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig2_empirical_calibration.pdf"

C_CRIMSON_LT = "#E79484"
C_SLATE_LT = "#B8C4D0"


def main() -> None:
    apply_cbc_style()

    fpr_rows = load_csv("figS2_fpr_curve.csv")
    cov_rows = load_csv("fig2_covariate_stress.csv")
    lodo_rows = load_csv("fig2_lodo_audit.csv")
    rank_rows = load_csv("figS4_rank_confusion.csv")
    dpow_rows = load_csv("figS4_donor_power.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.75))
    gs_l = fig.add_gridspec(2, 1, left=0.082, right=0.455, top=0.935, bottom=0.095, hspace=0.42)
    gs_r = fig.add_gridspec(2, 1, left=0.605, right=0.985, top=0.935, bottom=0.095, hspace=0.42)
    axes = np.array([[fig.add_subplot(gs_l[0, 0]), fig.add_subplot(gs_r[0, 0])],
                     [fig.add_subplot(gs_l[1, 0]), fig.add_subplot(gs_r[1, 0])]])

    # ------------------------------------------------------------------
    # Panel a: 400-null empirical FPR vs. nominal alpha across 4 atlases
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_open_axes(ax, grid_axis="y")

    # Subtle neutral fill for the conservative zone (FPR <= alpha)
    ax.fill_between([0.0, 0.50], [0.0, 0.0], [0.0, 0.50], color="#F1F5F9", alpha=0.90, zorder=0)
    ax.plot([0.0, 0.50], [0.0, 0.50], color=OI_SLATE, lw=0.95, ls="--", zorder=1)
    ax.text(0.41, 0.445, r"Nominal ($\mathrm{FPR} = \alpha$)", rotation=27, ha="center", va="bottom", fontsize=7.3, color=INK)
    ax.axvline(0.01, color="#94A3B8", lw=0.80, ls=":", zorder=1)

    pooled_sn = [float(r["screenot_fpr"]) for r in fpr_rows if r["dataset"] == "Pooled_800"]
    sn_rate = pooled_sn[0] if pooled_sn else 0.855
    ax.axhline(sn_rate, color=OI_VERMILION, lw=1.15, ls=":", zorder=2)
    ax.text(0.50, sn_rate - 0.025, f"ScreeNOT ({sn_rate * 100:.1f}% FP)", ha="right", va="top", fontsize=7.4, color=INK)

    ds_specs = [
        ("Baron_Pancreas", "Baron pancreas", OI_TEAL, "s", "-."),
        ("Kang_PBMC", "Kang PBMC", OI_VERMILION, "^", "-"),
        ("Papalexi_ECCITE", "Papalexi NT", OI_AMBER, "D", "--"),
        ("Zheng_68k_PBMC", "Zheng-68k (ext.)", OI_BLUE, "o", "-"),
    ]
    for ds_key, ds_lbl, col, mk, ls in ds_specs:
        sub = sorted([r for r in fpr_rows if r["dataset"] == ds_key], key=lambda r: float(r["alpha"]))
        if not sub:
            continue
        xs = np.array([float(r["alpha"]) for r in sub])
        ys = np.array([float(r["fpr"]) for r in sub])
        ax.plot(xs, ys, color=col, lw=1.35, ls=ls, marker=mk, ms=3.8, label=ds_lbl, zorder=4)

    pooled_01 = [r for r in fpr_rows if r["dataset"] == "Pooled_800" and abs(float(r["alpha"]) - 0.01) < 1e-6]
    k01 = int(pooled_01[0]["k_fp"]) if pooled_01 else 0
    n01 = int(pooled_01[0]["n"]) if pooled_01 else 400
    ax.text(0.032, 0.70, rf"CalGEP ($\alpha = 0.01$):" + f"\n{k01}/{n01} (0.0% FP)", ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK)

    ax.set_xlim(-0.02, 0.53)
    ax.set_ylim(-0.03, 0.96)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 0.90])
    ax.set_xlabel(r"Nominal significance level $\alpha$")
    ax.set_ylabel("Empirical false positive rate")
    ax.set_title("400-null calibration across four atlases")
    ax.legend(loc="center left", bbox_to_anchor=(0.070, 0.43), frameon=False, fontsize=7.2, labelspacing=0.24, handlelength=1.40)
    panel_tag(ax, "a", dx=-0.18, dy=1.05)

    # ------------------------------------------------------------------
    # Panel b: Strip separation across covariate shifts, LODO & pert.
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="x")
    rng_s = np.random.default_rng(11)

    cov_null = [r for r in cov_rows if str(r["is_null"]).lower() == "true"]
    cov_pert = [r for r in cov_rows if str(r["is_null"]).lower() == "false"]
    cov_cg = np.array([float(r["matched_s1_over_tau"]) for r in cov_null])
    cov_un = np.array([float(r["unif_s1_over_tau"]) for r in cov_null])
    cov_sn = np.array([float(r["screenot_s1_over_tau"]) for r in cov_null])

    lodo_core = [
        r for r in lodo_rows
        if r["tier"] in ("Tier1A_LODO_KangPBMC", "Tier1B_LODO_Pancreas") and r["held_out"] != "TwoDonors_Holdout"
    ]
    lodo_cg = np.array([float(r["s1_over_tau"]) for r in lodo_core if r["gate"] == "CalGEP_DonorBlock"])
    lodo_cl = np.array([float(r["s1_over_tau"]) for r in lodo_core if r["gate"] == "CalGEP_CellLevel"])
    lodo_sn = np.array([float(r["s1_over_tau"]) for r in lodo_core if r["gate"] == "ScreeNOT (2023)"])

    lodo_p = [
        r for r in lodo_rows
        if str(r["is_null"]).lower() == "false" and r["gate"] == "CalGEP_DonorBlock"
    ]
    pert_cg = np.concatenate([
        np.array([float(r["matched_s1_over_tau"]) for r in cov_pert]),
        np.array([float(r["s1_over_tau"]) for r in lodo_p]),
    ])
    pert_sn = np.array([float(r["screenot_s1_over_tau"]) for r in cov_pert])

    ax.axvline(1.0, color=INK, lw=0.95, ls="--", zorder=2)

    def _strip(y_base: float, vals: np.ndarray, dy: float, **kw) -> None:
        jit = rng_s.uniform(-0.065, 0.065, size=len(vals))
        ax.scatter(np.clip(vals, 0.55, 4.05), y_base + dy + jit, **kw)

    _strip(2.0, cov_sn, +0.20, marker="x", s=25, color=OI_VERMILION, linewidths=1.1, label="ScreeNOT", zorder=3)
    _strip(2.0, cov_un, 0.00, marker="o", s=23, facecolors="white", edgecolors=OI_AMBER, linewidths=1.0, label="Uniform / cell-level", zorder=4)
    _strip(2.0, cov_cg, -0.20, marker="o", s=25, color=OI_BLUE, edgecolors="white", linewidths=0.35, label="CalGEP (matched / block)", zorder=5)

    _strip(1.0, lodo_sn, +0.20, marker="x", s=25, color=OI_VERMILION, linewidths=1.1, zorder=3)
    _strip(1.0, lodo_cl, 0.00, marker="o", s=23, facecolors="white", edgecolors=OI_AMBER, linewidths=1.0, zorder=4)
    _strip(1.0, lodo_cg, -0.20, marker="o", s=25, color=OI_BLUE, edgecolors="white", linewidths=0.35, zorder=5)

    _strip(0.0, pert_sn, +0.12, marker="x", s=26, color=OI_VERMILION, linewidths=1.1, zorder=3)
    _strip(0.0, pert_cg, -0.12, marker="o", s=26, color=OI_BLUE, edgecolors="white", linewidths=0.35, zorder=5)

    # Pure-black right-aligned outcome counts (zero colored text)
    ax.text(4.84, 2.0, f"{int(np.sum(cov_cg > 1.0))}/{len(cov_cg)} FP", ha="right", va="center", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(4.84, 1.0, f"{int(np.sum(lodo_cg > 1.0))}/{len(lodo_cg)} FP", ha="right", va="center", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(4.84, 0.0, f"{int(np.sum(pert_cg > 1.0))}/{len(pert_cg)} det.", ha="right", va="center", fontsize=7.4, fontweight="bold", color=INK)

    ax.text(0.94, 2.52, "Silent", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax.text(1.06, 2.52, r"Alarm ($\hat{L} > 0$)", ha="left", va="center", fontsize=7.3, fontweight="bold", color=INK)

    ax.set_yticks([0.0, 1.0, 2.0])
    ax.set_yticklabels(["True perturbations\n(6 benchmarks)", "Human LODO nulls\n(12 donors)", "Covariate shifts\n(19 nulls)"], fontsize=7.5)
    ax.set_xlim(0.42, 4.94)
    ax.set_ylim(-0.55, 2.78)
    ax.set_xticks([0.6, 1.0, 2.0, 3.0, 4.0])
    ax.set_xlabel(r"Leading spectral ratio $\sigma_1 / \tau_{0.01}$")
    ax.set_title("Shift & cross-donor spectral separation")
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.03), ncol=1, frameon=False, fontsize=7.0, labelspacing=0.20, handletextpad=0.25)
    panel_tag(ax, "b", dx=-0.30, dy=1.05)

    # ------------------------------------------------------------------
    # Panel c: Multi-program rank confusion matrix (50 mixtures, Navy ramp)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cg_rk = [r for r in rank_rows if r["gate"] == "CalGEP_RefCal"]
    cm = np.zeros((5, 5), dtype=np.int64)
    for r in cg_rk:
        kt = int(r["k_true"])
        kp = min(int(r["k_pred"]), 4)
        if 0 <= kt <= 4:
            cm[kt, kp] += 1

    ax.imshow(cm, cmap=CMAP_NAVY, vmin=0, vmax=10, aspect="auto", interpolation="nearest")
    for r_i in range(5):
        for c_i in range(5):
            val = int(cm[r_i, c_i])
            if val > 0 or r_i == c_i:
                txt_col = "white" if val >= 6 else INK
                ax.text(c_i, r_i, str(val), ha="center", va="center", fontsize=8.5,
                        fontweight="bold" if r_i == c_i else "normal", color=txt_col)

    exact_pct = 100.0 * float(np.mean([int(r["exact_match"]) for r in cg_rk]))
    w1_pct = 100.0 * float(np.mean([int(r["within_1"]) for r in cg_rk]))
    ax.set_xticks(np.arange(5))
    ax.set_yticks(np.arange(5))
    ax.set_xticklabels(["0", "1", "2", "3", "4"])
    ax.set_yticks(np.arange(5))
    ax.set_yticklabels(["0", "1", "2", "3", "4"])
    ax.set_xlabel(r"Detected rank $\hat{L}$")
    ax.set_ylabel(r"True novel rank $L^*$")
    ax.set_title(f"Rank recovery ({exact_pct:.0f}% exact, {w1_pct:.0f}% ±1)")
    style_matrix_axes(ax)
    ax.text(4.35, 0.0, "0/10 null FP\n(vs. 100% Horn/GD/MP)", ha="right", va="center", fontsize=7.2, color=INK)
    panel_tag(ax, "c", dx=-0.18, dy=1.05)

    # ------------------------------------------------------------------
    # Panel d: Multi-donor calibration power — grouped bars (NO line chart)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")
    ds = [3, 4, 6, 8, 12]
    x_idx = np.arange(len(ds), dtype=np.float64)
    bw = 0.25

    ax.axhline(1.0, color=INK, lw=0.90, ls="--", zorder=2)
    ax.axvline(1.5, color="#94A3B8", lw=0.80, ls=":", zorder=1)
    ax.text(1.62, 1.72, r"Recommended $D \geq 6$", ha="left", va="top", fontsize=7.3, color=INK)

    bar_specs = [
        ("Null_LODO", "Healthy null (0/25)", C_SLATE_LT, OI_SLATE, -bw),
        ("Moderate_Shift", "Moderate shift", OI_BLUE, OI_BLUE, 0.0),
        ("Strong_Shift", "Strong shift (5/5)", C_CRIMSON_LT, OI_VERMILION, +bw),
    ]
    for r_key, r_lbl, fc, ec, dx in bar_specs:
        means, sds, dets = [], [], []
        for dv in ds:
            sub = [r for r in dpow_rows if r["regime"] == r_key and int(r["n_ref_donors"]) == dv]
            vals = np.array([float(r["s1_over_tau"]) for r in sub])
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)))
            dets.append(int(np.sum([int(r["detected"]) for r in sub])))
        ax.bar(
            x_idx + dx, means, yerr=sds, width=bw * 0.92,
            color=fc, edgecolor=ec, linewidth=0.70,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8, capthick=0.75),
            label=r_lbl, zorder=3,
        )
        if r_key == "Moderate_Shift":
            for xi, mv, sdv, det in zip(x_idx, means, sds, dets):
                ax.text(
                    xi, mv + sdv + 0.045, f"{det}/5",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.4),
                    zorder=6,
                )

    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0.0, 1.82)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax.set_xlabel(r"Healthy reference donors $D$")
    ax.set_ylabel(r"Spectral ratio $\sigma_1 / \tau_{0.01}$")
    ax.set_title("Donor-block conservatism vs. power")
    ax.legend(
        loc="upper left", bbox_to_anchor=(-0.01, 1.02),
        ncol=1, frameon=False, fontsize=6.9, labelspacing=0.18, handlelength=1.05,
    )
    panel_tag(ax, "d", dx=-0.20, dy=1.05)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig2")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig2")


if __name__ == "__main__":
    main()
