"""Fig. 2 (CILS & CBC): Empirical spectral calibration across human atlases, distribution shifts & LODO donors.

Clean 2-tier editorial architecture (190 mm double-column, zero line charts, pure-black Arial typography):
  Top tier (a-b, two aligned horizontal cohort-level gate comparisons at nominal alpha = 0.01):
    a. Leading spectral ratio sigma_1 / tau_0.01 across 19 covariate shifts, 12 human LODO donors, and 6 perturbations.
    b. Horizontal paired-bar contrast of CalGEP spectral sigma_1 vs. matched Reference Q-gate (FPR top, power bottom).
  Bottom tier (c-d, two matched annotated calibration matrices of identical height & typography):
    c. 400-null empirical FPR matrix across 4 human atlases (+ pooled) x 6 nominal alpha levels vs. ScreeNOT.
    d. 50-mixture multi-program rank recovery confusion matrix (L* vs. detected rank L_hat: 78% exact, 100% +/-1).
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
    CMAP_NAVY,
    CMAP_SEQ,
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
OUT_LOCAL_PDF = FIG_DIR / "Fig2_empirical_calibration.pdf"

C_CRIMSON_LT = "#E79484"


def main() -> None:
    apply_cbc_style()

    gate_rows = load_csv("fig1_spectra_gate.csv")
    rq_rows = load_csv("fig1_ref_q_comparison.csv")
    fpr_rows = load_csv("figS2_fpr_curve.csv")
    cov_rows = load_csv("fig2_covariate_stress.csv")
    lodo_rows = load_csv("fig2_lodo_audit.csv")
    rank_rows = load_csv("figS4_rank_confusion.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.74))

    # Tier 1: Two aligned horizontal cohort gate-comparison panels
    gs_a = gridspec.GridSpec(1, 1, left=0.145, right=0.495, top=0.895, bottom=0.565)
    gs_b = gridspec.GridSpec(1, 1, left=0.635, right=0.985, top=0.895, bottom=0.565)

    # Tier 2: Two matched annotated matrices (same top/bottom height)
    gs_c = gridspec.GridSpec(1, 1, left=0.145, right=0.520, top=0.400, bottom=0.100)
    gs_d = gridspec.GridSpec(1, 1, left=0.665, right=0.915, top=0.400, bottom=0.100)

    # ------------------------------------------------------------------
    # Panel a: Horizontal spectral separation across shifts, LODO & pert.
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_a[0, 0])
    style_open_axes(ax_a, grid_axis="x")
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

    ax_a.axvline(1.0, color=INK, lw=0.95, ls="--", zorder=2)

    def _strip(y_base: float, vals: np.ndarray, dy: float, **kw) -> None:
        jit = rng_s.uniform(-0.06, 0.06, size=len(vals))
        ax_a.scatter(np.clip(vals, 0.55, 4.05), y_base + dy + jit, **kw)

    _strip(2.0, cov_sn, +0.20, marker="x", s=24, color=OI_VERMILION, linewidths=1.05, label="ScreeNOT", zorder=3)
    _strip(2.0, cov_un, 0.00, marker="o", s=22, facecolors="white", edgecolors=OI_AMBER, linewidths=0.95, label="Uniform / cell", zorder=4)
    _strip(2.0, cov_cg, -0.20, marker="o", s=24, color=OI_BLUE, edgecolors="white", linewidths=0.35, label="CalGEP", zorder=5)

    _strip(1.0, lodo_sn, +0.20, marker="x", s=24, color=OI_VERMILION, linewidths=1.05, zorder=3)
    _strip(1.0, lodo_cl, 0.00, marker="o", s=22, facecolors="white", edgecolors=OI_AMBER, linewidths=0.95, zorder=4)
    _strip(1.0, lodo_cg, -0.20, marker="o", s=24, color=OI_BLUE, edgecolors="white", linewidths=0.35, zorder=5)

    _strip(0.0, pert_sn, +0.12, marker="x", s=25, color=OI_VERMILION, linewidths=1.05, zorder=3)
    _strip(0.0, pert_cg, -0.12, marker="o", s=25, color=OI_BLUE, edgecolors="white", linewidths=0.35, zorder=5)

    ax_a.text(4.86, 2.0, f"{int(np.sum(cov_cg > 1.0))}/{len(cov_cg)} FP", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax_a.text(4.86, 1.0, f"{int(np.sum(lodo_cg > 1.0))}/{len(lodo_cg)} FP", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax_a.text(4.86, 0.0, f"{int(np.sum(pert_cg > 1.0))}/{len(pert_cg)} det.", ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)

    ax_a.text(0.93, 2.50, "Silent", ha="right", va="center", fontsize=7.2, fontweight="bold", color=INK)
    ax_a.text(1.07, 2.50, r"Alarm ($\hat{L} > 0$)", ha="left", va="center", fontsize=7.2, fontweight="bold", color=INK)

    ax_a.set_yticks([0.0, 1.0, 2.0])
    ax_a.set_yticklabels(["Perturbations\n(6 benchmarks)", "LODO nulls\n(12 donors)", "Covariate shifts\n(19 nulls)"], fontsize=7.5)
    ax_a.set_xlim(0.38, 4.96)
    ax_a.set_ylim(-0.52, 2.74)
    ax_a.set_xticks([0.6, 1.0, 2.0, 3.0, 4.0])
    ax_a.set_xlabel(r"Leading spectral ratio $\sigma_1 / \tau_{0.01}$")
    ax_a.set_title("Shift & cross-donor spectral separation", pad=20.0)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.005),
        ncol=3, frameon=False, fontsize=7.0, columnspacing=0.65, handletextpad=0.22,
    )
    panel_tag(ax_a, "a", dx=-0.36, dy=1.14)

    # ------------------------------------------------------------------
    # Panel b: Horizontal paired-bar contrast (CalGEP sigma_1 vs Ref Q-gate)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_b[0, 0])
    style_open_axes(ax_b, grid_axis="x")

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
    lodo_cg_q, lodo_q_q, lodo_n_q = _rq_rate({"Kang_PBMC", "Baron_Pancreas"}, "LODO_Null")
    bar_cg, bar_q, bar_n = _rq_rate({"Baron_Pancreas"}, "LowPrev_Power")
    kng_cg, kng_q, kng_n = _rq_rate({"Kang_PBMC"}, "LowPrev_Power")
    pap_cg, pap_q, pap_n = _rq_rate({"Papalexi_ECCITE"}, "LowPrev_Power")

    items = [
        (f"Papalexi KO ({pap_n})", pap_cg, pap_q),
        (f"Kang IFN-β ({kng_n})", kng_cg, kng_q),
        (f"Baron acinar ({bar_n})", bar_cg, bar_q),
        (f"LODO nulls ({lodo_n_q})", lodo_cg_q, lodo_q_q),
        (f"Zheng-68k ({zh_n})", zh_cg, zh_q),
        (f"Synth. nulls ({len(null_g)})", synth_cg, synth_q),
    ]
    y_coords = np.array([0.0, 1.0, 2.0, 3.30, 4.30, 5.30], dtype=np.float64)
    bh = 0.35

    ax_b.axhline(2.65, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    cg_vals = [it[1] for it in items]
    q_vals = [it[2] for it in items]

    ax_b.barh(
        y_coords + bh * 0.52, cg_vals, height=bh,
        color=OI_BLUE, edgecolor="none", label=r"CalGEP $\sigma_1$", zorder=3,
    )
    ax_b.barh(
        y_coords - bh * 0.52, q_vals, height=bh,
        color=C_CRIMSON_LT, edgecolor=OI_VERMILION, linewidth=0.68, label=r"Ref. $Q$-gate", zorder=3,
    )

    for yi, v_cg, v_q in zip(y_coords, cg_vals, q_vals):
        ax_b.text(v_cg + 2.2, yi + bh * 0.52, f"{v_cg:.0f}%", ha="left", va="center", fontsize=7.1, fontweight="bold", color=INK)
        ax_b.text(v_q + 2.2, yi - bh * 0.52, f"{v_q:.0f}%", ha="left", va="center", fontsize=7.1, color=INK)

    ax_b.text(119.0, 5.30, "Null / LODO FPR", ha="right", va="center", fontsize=7.1, fontweight="bold", color=INK)
    ax_b.text(119.0, 0.00, "Low-prev. power", ha="right", va="center", fontsize=7.1, fontweight="bold", color=INK)

    ax_b.set_yticks(y_coords)
    ax_b.set_yticklabels([it[0] for it in items], fontsize=7.4)
    ax_b.set_xlim(0.0, 121.0)
    ax_b.set_ylim(-0.60, 5.95)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Trigger rate at α = 0.01 (%)")
    ax_b.set_title(r"Spectral $\sigma_1$ vs. Frobenius $Q$-gate", pad=20.0)
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.005),
        ncol=2, frameon=False, fontsize=7.2, columnspacing=0.95, handlelength=1.1,
    )
    panel_tag(ax_b, "b", dx=-0.34, dy=1.14)

    # ------------------------------------------------------------------
    # Panel c: 400-null empirical FPR calibration matrix (5 rows x 7 cols)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_c[0, 0])
    ds_order = [
        ("Baron_Pancreas", "Baron (80)"),
        ("Kang_PBMC", "Kang (80)"),
        ("Papalexi_ECCITE", "Papalexi (40)"),
        ("Zheng_68k_PBMC", "Zheng-68k (200)"),
        ("Pooled_800", "Pooled (400)"),
    ]
    alpha_cols = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]

    mat_fpr = np.zeros((len(ds_order), len(alpha_cols) + 1), dtype=np.float64)
    for ri, (ds_k, _) in enumerate(ds_order):
        sub = [r for r in fpr_rows if r["dataset"] == ds_k]
        for ci, av in enumerate(alpha_cols):
            m = [r for r in sub if abs(float(r["alpha"]) - av) < 1e-6]
            mat_fpr[ri, ci] = 100.0 * float(m[0]["fpr"]) if m else 0.0
        mat_fpr[ri, -1] = 100.0 * float(sub[0]["screenot_fpr"]) if sub else 0.0

    im_c = ax_c.imshow(mat_fpr, cmap=CMAP_SEQ, vmin=0.0, vmax=100.0, aspect="auto", interpolation="nearest")
    ax_c.axhline(3.5, color="white", lw=2.0)
    ax_c.axhline(3.5, color=INK, lw=0.75)
    ax_c.axvline(5.5, color="white", lw=2.0)
    ax_c.axvline(5.5, color=INK, lw=0.85, ls="--")

    for ri in range(mat_fpr.shape[0]):
        for ci in range(mat_fpr.shape[1]):
            val = mat_fpr[ri, ci]
            txt = "0%" if val < 0.05 else f"{val:.1f}%"
            if val >= 99.95:
                txt = "100%"
            tcol = "white" if val >= 55.0 else INK
            fw = "bold" if (ri == 4 or ci == 0 or ci == 6) else "normal"
            ax_c.text(ci, ri, txt, ha="center", va="center", fontsize=7.0, fontweight=fw, color=tcol)

    ax_c.set_xticks(np.arange(len(alpha_cols) + 1))
    ax_c.set_xticklabels(["0.01", "0.05", "0.10", "0.20", "0.30", "0.50", "Scree-\nNOT"], fontsize=7.3)
    ax_c.set_yticks(np.arange(len(ds_order)))
    ax_c.set_yticklabels([d[1] for d in ds_order], fontsize=7.5)
    ax_c.set_xlabel(r"CalGEP nominal level $\alpha$  |  comparator")
    ax_c.set_title("400-null empirical FPR calibration (%)")
    style_matrix_axes(ax_c)

    cax_c = fig.add_axes([0.532, 0.100, 0.011, 0.300])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    style_colorbar(cb_c, "FPR (%)", ticks=[0, 50, 100])
    panel_tag(ax_c, "c", dx=-0.34, dy=1.06)

    # ------------------------------------------------------------------
    # Panel d: 50-mixture rank recovery confusion matrix (5 x 5, Navy)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_d[0, 0])
    cg_rk = [r for r in rank_rows if r["gate"] == "CalGEP_RefCal"]
    cm = np.zeros((5, 5), dtype=np.int64)
    for r in cg_rk:
        kt = int(r["k_true"])
        kp = min(int(r["k_pred"]), 4)
        if 0 <= kt <= 4:
            cm[kt, kp] += 1

    im_d = ax_d.imshow(cm, cmap=CMAP_NAVY, vmin=0, vmax=10, aspect="auto", interpolation="nearest")
    for r_i in range(5):
        for c_i in range(5):
            val = int(cm[r_i, c_i])
            if val > 0 or r_i == c_i:
                txt_col = "white" if val >= 6 else INK
                ax_d.text(c_i, r_i, str(val), ha="center", va="center", fontsize=8.0,
                          fontweight="bold" if r_i == c_i else "normal", color=txt_col)

    exact_pct = 100.0 * float(np.mean([int(r["exact_match"]) for r in cg_rk]))
    w1_pct = 100.0 * float(np.mean([int(r["within_1"]) for r in cg_rk]))
    ax_d.set_xticks(np.arange(5))
    ax_d.set_yticks(np.arange(5))
    ax_d.set_xticklabels(["0", "1", "2", "3", "4"])
    ax_d.set_yticklabels(["0", "1", "2", "3", "4"])
    ax_d.set_xlabel(r"Detected rank $\hat{L}$")
    ax_d.set_ylabel(r"True novel rank $L^*$")
    ax_d.set_title(f"Rank recovery ({exact_pct:.0f}% exact, {w1_pct:.0f}% ±1)")
    style_matrix_axes(ax_d)
    ax_d.text(4.35, 0.0, "0/10 null FP", ha="right", va="center", fontsize=7.0, color=INK)

    cax_d = fig.add_axes([0.927, 0.100, 0.011, 0.300])
    cb_d = fig.colorbar(im_d, cax=cax_d)
    style_colorbar(cb_d, "Mixtures", ticks=[0, 5, 10])
    panel_tag(ax_d, "d", dx=-0.22, dy=1.06)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig2")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig2")


if __name__ == "__main__":
    main()
