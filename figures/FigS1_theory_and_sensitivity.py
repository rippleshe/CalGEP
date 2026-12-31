"""Fig. S1 (CILS & CBC): Numerical verification of Theorems 1-3 and single-threaded sparse CPU scaling.

Replaces the redundant 7-lineage UMAP with a quantitative 2x2 chemometrics verification figure (190 mm):
  a. Theorem 1 leakage-truncation conservation across overlap rho (rel. err. < 3e-14).
  b. Theorem 2A prevalence centering law: reference-mean (sqrt(p)) vs. query-mean (sqrt(p(1-p))).
  c. Theorem 3 anchor-overlap law across shared reference energy s and beta in {0.25, 1, 4} (R^2 = 0.979).
  d. Single-threaded sparse CSR CPU scaling across Zheng-68k queries (1k to 64.6k cells, stacked stages).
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
    INK,
    OI_AMBER,
    OI_BLUE,
    OI_SKY,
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
OUT_LOCAL_PDF = FIG_DIR / "FigS1_theory_and_sensitivity.pdf"


def main() -> None:
    apply_cbc_style()

    p1_rows = [r for r in load_csv("figS1_prop1.csv") if r["regime"] == "Kang_RealAtlas"]
    p2_rows = load_csv("figS1_prop2a.csv")
    p3_rows = [r for r in load_csv("figS1_prop3.csv") if r["regime"] == "Kang_RealNoisy"]
    cpu_rows = [
        r for r in load_csv("figS1_cpu_sparse_scaling.csv")
        if r["regime"] == "perturbed_k1" and int(r["n_ref"]) == 4000
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(CBC_FULL_IN, CBC_FULL_IN * 0.74),
        gridspec_kw={"wspace": 0.30, "hspace": 0.38, "left": 0.088, "right": 0.985, "top": 0.938, "bottom": 0.088},
    )

    # ------------------------------------------------------------------
    # Panel a: Theorem 1 leakage-truncation conservation
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_open_axes(ax, grid_axis="y")
    rho_grid = np.linspace(0.0, 0.995, 200)
    ax.plot(rho_grid, np.sqrt(1.0 - rho_grid ** 2), color=OI_BLUE, lw=1.40, ls="--", label=r"Residual $\sqrt{1-\rho^2}$")
    ax.plot(rho_grid, rho_grid, color=OI_VERMILION, lw=1.40, ls=":", label=r"Leakage $\rho$")

    rhos_u = sorted({round(float(r["rho_target"]), 3) for r in p1_rows})
    rx, r_leak, r_res = [], [], []
    for rv in rhos_u:
        sub = [r for r in p1_rows if abs(float(r["rho_target"]) - rv) < 0.01]
        rx.append(float(np.mean([float(r["rho_subspace"]) for r in sub])))
        r_leak.append(float(np.mean([float(r["rel_leakage_noiseless"]) for r in sub])))
        r_res.append(float(np.mean([float(r["rel_residual_noiseless"]) for r in sub])))
    ax.scatter(rx, r_res, s=26, marker="s", color=OI_BLUE, edgecolors="white", lw=0.4, zorder=5)
    ax.scatter(rx, r_leak, s=26, marker="o", color=OI_VERMILION, edgecolors="white", lw=0.4, zorder=5)
    ax.text(0.50, 0.06, r"Rel. energy err. $< 3\times 10^{-14}$", ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.07)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel(r"Reference–novel overlap $\rho$")
    ax.set_ylabel("Normalized magnitude")
    ax.set_title("Thm. 1: Leakage–truncation conservation")
    ax.legend(loc="center left", frameon=False, fontsize=7.5, handlelength=1.5)
    panel_tag(ax, "a", dx=-0.16, dy=1.04)

    # ------------------------------------------------------------------
    # Panel b: Theorem 2A prevalence centering law
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="y")
    prevs = sorted({float(r["prevalence"]) for r in p2_rows})
    ref_m, ref_se, qry_m, qry_se = [], [], [], []
    for pv in prevs:
        sub = [r for r in p2_rows if abs(float(r["prevalence"]) - pv) < 1e-6]
        vr = np.array([float(r["s1_over_tau_refcenter"]) for r in sub])
        vq = np.array([float(r["s1_over_tau_querycenter"]) for r in sub])
        ref_m.append(float(np.mean(vr)))
        ref_se.append(float(np.std(vr, ddof=1) / np.sqrt(len(vr))))
        qry_m.append(float(np.mean(vq)))
        qry_se.append(float(np.std(vq, ddof=1) / np.sqrt(len(vq))))
    px_pct = [p * 100.0 for p in prevs]

    ax.axhline(1.0, color=INK, lw=0.90, ls="--", zorder=1)
    ax.errorbar(px_pct, ref_m, yerr=ref_se, color=OI_BLUE, lw=1.45, marker="o", ms=4.3, capsize=2.2, label=r"Ref.-mean ($\propto \sqrt{p}$)", zorder=5)
    ax.errorbar(px_pct, qry_m, yerr=qry_se, color=OI_VERMILION, lw=1.35, ls="--", marker="s", ms=4.0, capsize=2.2, label=r"Query-mean ($\propto \sqrt{p(1-p)}$)", zorder=4)
    ax.text(80.0, 3.85, "3/3 at 100%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=OI_BLUE)
    ax.text(98.0, 0.63, "0/3 at 100%", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=OI_VERMILION)

    ax.set_xlim(-3.0, 105.0)
    ax.set_ylim(0.55, 4.45)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax.set_xlabel("Perturbed query prevalence (%)")
    ax.set_ylabel(r"Spectral ratio $\sigma_1 / \tau_{0.01}$")
    ax.set_title("Thm. 2A: Reference vs. query centering")
    ax.legend(loc="upper left", frameon=False, fontsize=7.4, handlelength=1.45)
    panel_tag(ax, "b", dx=-0.16, dy=1.04)

    # ------------------------------------------------------------------
    # Panel c: Theorem 3 anchor-overlap law
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_open_axes(ax, grid_axis="y")
    s_grid = np.linspace(0.0, 1.0, 200)
    b_specs = [
        (0.25, OI_TEAL, "s", "--", r"$\beta = 0.25$"),
        (1.0, OI_BLUE, "o", "-", r"$\beta = 1$"),
        (4.0, OI_VERMILION, "^", "-.", r"$\beta = 4$"),
    ]
    for bv, col, mk, ls, blbl in b_specs:
        th = (bv * s_grid) / ((1.0 - s_grid) + bv * s_grid)
        ax.plot(s_grid, th, color=col, lw=1.35, ls=ls, zorder=3)
        sub_b = [r for r in p3_rows if abs(float(r["ortho_beta"]) - bv) < 1e-6]
        s_targs = sorted({round(float(r["s_target"]), 3) for r in sub_b})
        sx, sy, sy_se = [], [], []
        for st in s_targs:
            sb = [r for r in sub_b if abs(float(r["s_target"]) - st) < 0.01]
            sx.append(float(np.mean([float(r["s_actual"]) for r in sb])))
            vals = np.array([float(r["leakage_ratio"]) for r in sb])
            sy.append(float(np.mean(vals)))
            sy_se.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        ax.errorbar(sx, sy, yerr=sy_se, fmt=mk, color=col, ms=4.2, capsize=2.0, linestyle="none", label=blbl, zorder=5)

    ax.text(0.04, 0.94, r"1D law $R^2 = 0.979$" + "\n(noisy PBMC, 5 seeds)", ha="left", va="top", fontsize=7.4, color=INK)
    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.03, 1.12)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Shared reference energy $s$")
    ax.set_ylabel(r"Residual leakage $\delta_\beta / \delta_{\mathrm{closed}}$")
    ax.set_title("Thm. 3: Anchor–overlap leakage law")
    ax.legend(loc="lower right", frameon=False, fontsize=7.4, handletextpad=0.30)
    panel_tag(ax, "c", dx=-0.16, dy=1.04)

    # ------------------------------------------------------------------
    # Panel d: Single-threaded sparse CSR CPU scaling (stacked bars)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")
    cpu_rows.sort(key=lambda r: int(r["n_query"]))
    x_idx = np.arange(len(cpu_rows))
    q_lbls = [f"{int(r['n_query']) // 1000}k" if int(r["n_query"]) < 60000 else "64.6k" for r in cpu_rows]
    s1 = np.array([float(r["stage1_nnls_sec"]) for r in cpu_rows])
    s2k = np.array([float(r["stage2_knn_sec"]) for r in cpu_rows])
    s2g = np.array([float(r["stage2_gate_rsvd_sec"]) for r in cpu_rows])
    s3 = np.array([float(r["stage3_hals_sec"]) for r in cpu_rows])
    tot = np.array([float(r["fit_calgep_sec"]) for r in cpu_rows])
    iqr_lo = np.maximum(tot - np.array([float(r["fit_iqr_low_sec"]) for r in cpu_rows]), 0.0)
    iqr_hi = np.maximum(np.array([float(r["fit_iqr_high_sec"]) for r in cpu_rows]) - tot, 0.0)
    rss = np.array([float(r["peak_rss_mib"]) / 1024.0 for r in cpu_rows])

    w = 0.58
    ax.bar(x_idx, s1, width=w, color=OI_SLATE, label="Stage 1 NNLS", zorder=3)
    ax.bar(x_idx, s2k, width=w, bottom=s1, color=OI_SKY, label=r"Stage 2 $k$-NN", zorder=3)
    ax.bar(x_idx, s2g, width=w, bottom=s1 + s2k, color=OI_BLUE, label="Stage 2 Gate rSVD", zorder=3)
    ax.bar(
        x_idx, s3, width=w, bottom=s1 + s2k + s2g, color=OI_VERMILION,
        yerr=np.vstack([iqr_lo, iqr_hi]), capsize=2.2, error_kw={"ecolor": INK, "elinewidth": 0.85},
        label="Stage 3 HALS (IQR)", zorder=3,
    )

    for xi, tv, hi_e in zip(x_idx, tot, iqr_hi):
        ax.text(xi, tv + hi_e + 0.35, f"{tv:.1f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(0.03, 0.96, f"Peak RAM: {rss[0]:.2f}–{rss[-1]:.2f} GiB\n1 CPU thread (Zheng-68k)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.3, color=INK)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(q_lbls, fontsize=7.8)
    ax.set_ylim(0.0, 16.8)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel("Sparse query size $N$ (cells)")
    ax.set_ylabel("Wall-clock runtime (s)")
    ax.set_title("Single-threaded sparse CSR scaling")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), frameon=False, fontsize=7.1, labelspacing=0.22, handlelength=1.15)
    panel_tag(ax, "d", dx=-0.16, dy=1.04)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "FigS1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC FigS1")


if __name__ == "__main__":
    main()
