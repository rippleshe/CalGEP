"""Fig. S1 (CILS & CBC Supplementary): Full-gene vs. compact-sketch gate parity and Nb=1,000 stability.

Two-panel supplementary diagnostic (165.0 x 76.0 mm; strict 10/9/8 pt pure-black Arial,
zero background gridlines):
  - a: Exact full-gene vs. compact-sketch sigma_1 / tau_0.01 across all 34 Table S14C trials
    at default N_b = 200 (23/23 quiet nulls, 4 agreed detections, 3 sub-gate weak perturbations,
    and 4 boundary sketch flips explicitly annotated: 3/3 Papalexi 20% + 1/5 synthetic weak).
  - b: Paired N_b = 200 -> N_b = 1,000 boundary check across all 11 boundary trials (5 synthetic
    weak + 6 Papalexi 20%/50%), confirming Papalexi 20% (0/3 full-gene vs. 3/3 sketch) reflects
    the structural 0.82-0.91x BBP-sketch threshold margin rather than Monte Carlo quantile noise.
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
    INK,
    OI_BLUE,
    OI_SLATE,
    OI_VERMILION,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "FigS1_calibration_boundary.pdf"


def main() -> None:
    apply_cbc_style()

    fg_rows = load_csv("fig1_fullgene_parity.csv")
    nb_rows = load_csv("fig1_fullgene_nb1000.csv")

    fig = plt.figure(figsize=(165.0 / 25.4, 3.05))
    gs = gridspec.GridSpec(1, 2, left=0.090, right=0.975, top=0.855, bottom=0.205, wspace=0.29)

    # ==================================================================
    # Panel a: All 34 Table S14C trials at default N_b = 200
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

    ax_a.plot([0.55, 1.32], [0.55, 1.32], color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax_a.axvline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_a.axhline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)

    ax_a.scatter(fg_ratio[m_null], sk_ratio[m_null], s=22, facecolors="white",
                 edgecolors=OI_BLUE, linewidths=0.95, zorder=3, label="Null (23/23 quiet)")
    ax_a.scatter(fg_ratio[m_miss], sk_ratio[m_miss], s=22, marker="^", facecolors="white",
                 edgecolors=OI_SLATE, linewidths=0.90, zorder=3, label="Weak sub-gate (3)")
    ax_a.scatter(fg_ratio[m_agree_det], sk_ratio[m_agree_det], s=26, marker="o",
                 color=OI_BLUE, edgecolor="white", linewidths=0.45, zorder=4, label="Agreed det. (4)")
    ax_a.scatter(fg_ratio[m_flip], sk_ratio[m_flip], s=30, marker="D",
                 color=OI_VERMILION, edgecolor="white", linewidths=0.45, zorder=5, label="Sketch flip (4)")

    # Label both flip clusters explicitly: 3 Papalexi 20% + 1 synthetic weak
    ax_a.annotate(
        "Papalexi 20%\n(3/3 flip)",
        xy=(0.849, 1.081),
        xytext=(0.73, 1.18),
        ha="center", va="bottom", fontsize=8.0, color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.65, shrinkA=1.5, shrinkB=4.0),
    )
    ax_a.annotate(
        "Synth. weak\n(1/5 flip)",
        xy=(0.990, 1.049),
        xytext=(1.16, 1.17),
        ha="center", va="bottom", fontsize=8.0, color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.65, shrinkA=1.5, shrinkB=3.5),
    )

    ax_a.set_xlim(0.55, 1.32)
    ax_a.set_ylim(0.55, 1.68)
    ax_a.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_a.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    ax_a.set_xlabel(r"Full-gene $\sigma_1 / \tau_{0.01}$")
    ax_a.set_ylabel(r"Sketch $\sigma_1 / \tau_{0.01}$")
    ax_a.set_title(r"All 34 cross-cohort trials ($N_b = 200$)")
    ax_a.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.25,
                borderpad=0.1, labelspacing=0.20)
    panel_tag(ax_a, "a", dx=-0.18, dy=1.05)

    # ==================================================================
    # Panel b: 11 boundary trials re-evaluated at N_b = 1,000
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, grid_axis=None)

    fg_lookup = {
        (r["cohort"], r["scenario"]): (
            float(r["s1_obs_fg"]) / max(float(r["tau_s1_fg"]), 1e-12),
            float(r["s1_obs_fg"]) / max(float(r["tau_s1_sk"]), 1e-12),
        )
        for r in fg_rows
    }

    ax_b.plot([0.82, 1.32], [0.82, 1.32], color="#CBD5E1", ls=":", lw=0.85, zorder=1)
    ax_b.axvline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_b.axhline(1.0, color=OI_SLATE, ls="--", lw=0.80, zorder=1)

    pap20_xy, pap50_xy, syn_xy = [], [], []
    for r in nb_rows:
        xf = float(r["s1_obs_fg"]) / max(float(r["tau_s1_fg"]), 1e-12)
        xs = float(r["s1_obs_fg"]) / max(float(r["tau_s1_sk"]), 1e-12)
        old = fg_lookup.get((r["cohort"], r["scenario"]))
        if old is not None:
            ax_b.plot([old[0], xf], [old[1], xs], color="#94A3B8", lw=0.75, zorder=2)
            ax_b.scatter([old[0]], [old[1]], s=14, facecolors="white", edgecolors="#94A3B8",
                         linewidths=0.75, zorder=2)
        if r["cohort"] == "Papalexi_ECCITE" and "prev20" in r["scenario"]:
            pap20_xy.append((xf, xs))
        elif r["cohort"] == "Papalexi_ECCITE" and "prev50" in r["scenario"]:
            pap50_xy.append((xf, xs))
        else:
            syn_xy.append((xf, xs))

    if syn_xy:
        arr = np.array(syn_xy)
        ax_b.scatter(arr[:, 0], arr[:, 1], s=28, marker="^", color=OI_SLATE,
                     edgecolor="white", linewidths=0.45, zorder=4, label="Synth. weak")
    if pap50_xy:
        arr = np.array(pap50_xy)
        ax_b.scatter(arr[:, 0], arr[:, 1], s=32, marker="o", color=OI_BLUE,
                     edgecolor="white", linewidths=0.45, zorder=4, label="Papalexi 50%")
    if pap20_xy:
        arr = np.array(pap20_xy)
        ax_b.scatter(arr[:, 0], arr[:, 1], s=34, marker="D", color=OI_VERMILION,
                     edgecolor="white", linewidths=0.45, zorder=5, label="Papalexi 20%")

    ax_b.text(0.822, 1.15, "0/3 FG vs. 3/3 sketch\n(unchanged at 1,000)",
              ha="left", va="bottom", fontsize=8.0, color=INK)
    ax_b.text(1.16, 1.33, "3/3 agreed", ha="center", va="top", fontsize=8.0, color=INK)

    ax_b.set_xlim(0.80, 1.32)
    ax_b.set_ylim(0.85, 1.68)
    ax_b.set_xticks([0.85, 1.0, 1.15, 1.30])
    ax_b.set_yticks([0.9, 1.1, 1.3, 1.5])
    ax_b.set_xlabel(r"Full-gene $\sigma_1 / \tau_{0.01}$")
    ax_b.set_ylabel(r"Sketch $\sigma_1 / \tau_{0.01}$")
    ax_b.set_title(r"11 boundary trials ($N_b = 200 \rightarrow 1{,}000$)")
    ax_b.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.25,
                borderpad=0.1, labelspacing=0.20)
    panel_tag(ax_b, "b", dx=-0.18, dy=1.05)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "FigS1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC FigS1")


if __name__ == "__main__":
    main()
