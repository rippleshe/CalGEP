"""Fig. 2 (CILS & CBC): Kang PBMC coordinate leakage rescue and reference-backbone loading (unified 5-seed K = 10, N = 2,000).

Pure dual-matrix + aligned quantitative strip editorial architecture (190.0 x 148.0 mm;
strict 10/9/8 pt pure-black Arial, zero background gridlines):
  - Top tier (a-c): Three aligned 4x4 row-normalized lineage confusion matrices from the
    exact unified 5-seed K = 10, N = 2,000 protocol (10,000 stimulated cells pooled; matching
    Section 3.2 and Supplementary Table S6B verbatim), with per-lineage cell counts (n),
    monocyte diagonal accent frames, and one shared centered x-axis label.
  - Bottom tier (d): Grouped five-solver novel dictionary W loading heatmap (each method
    labeled once with paired W1/W2 sub-rows and neutral observable header 'Reference-backbone
    genes') directly flanked on the right by an aligned quantitative dot strip reporting both
    Reference-backbone loading sum and IFN marker loading sum per solver.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CACHE_DIR,
    CBC_FULL_IN,
    CMAP_NAVY,
    CMAP_SEQ,
    INK,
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
OUT_LOCAL_PDF = FIG_DIR / "Fig2_pbmc_rescue.pdf"

GROUP_MAP = {
    "CD14+Mono": 0,
    "FCGR3A+Mono": 1,
    "Dendritic": 2,
    "CD4T": 3,
    "CD8T": 3,
    "B": 3,
    "NK": 3,
}
GROUP_SHORT = ["CD14+", "FCGR3A+", "DC", "Lymphoid"]


def _agg_4x4(rows: list[dict[str, str]], method_key: str) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((4, 4), dtype=np.float64)
    for r in rows:
        if r["method"] != method_key:
            continue
        i = GROUP_MAP[r["true_ct"]]
        j = GROUP_MAP[r["pred_ct"]]
        counts[i, j] += float(r["count_5seed"])
    totals = counts.sum(axis=1)
    pct = 100.0 * counts / np.maximum(totals[:, None], 1.0)
    return pct, totals.astype(int)


def _draw_conf_matrix(
    ax,
    mat: np.ndarray,
    totals: np.ndarray,
    title: str,
    subtitle: str,
    show_ylabel: bool = False,
) -> object:
    im = ax.imshow(mat, cmap=CMAP_NAVY, vmin=0.0, vmax=100.0, aspect="equal", interpolation="nearest")
    for k in (0.5, 1.5, 2.5):
        ax.axhline(k, color="white", lw=1.0, zorder=2)
        ax.axvline(k, color="white", lw=1.0, zorder=2)

    # Highlight the two monocyte diagonal cells (CD14+ and FCGR3A+) with crisp matching thin frames
    for idx in (0, 1):
        ax.add_patch(Rectangle(
            (idx - 0.47, idx - 0.47), 0.94, 0.94,
            fill=False, edgecolor=OI_VERMILION, linewidth=1.15, zorder=5,
        ))

    for i in range(4):
        for j in range(4):
            val = float(mat[i, j])
            if val < 0.5:
                continue
            txt_col = "white" if val >= 52.0 else INK
            weight = "bold" if (i == j or val >= 35.0) else "normal"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=8.0, fontweight=weight, color=txt_col, zorder=6)

    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(GROUP_SHORT, rotation=32, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(4))
    if show_ylabel:
        ylbls = [f"{lbl} ({n:,})" for lbl, n in zip(GROUP_SHORT, totals)]
        ax.set_yticklabels(ylbls, fontsize=8.0)
        ax.set_ylabel("True lineage (5-seed n)")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    # Bold main title + crisp pure-black 8 pt recall summary directly underneath
    ax.text(0.5, 1.13, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.0, fontweight="bold", color=INK)
    ax.text(0.5, 1.03, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.0, color=INK)
    style_matrix_axes(ax)
    return im


def main() -> None:
    apply_cbc_style()

    conf_rows = load_csv("fig3_kang_confusion_5seed.csv")
    hn_rows = load_csv("fig3_4method_hn.csv")
    meta = json.loads((CACHE_DIR / "fig3_4method_meta.json").read_text(encoding="utf-8"))

    cm_nnls, tot_n = _agg_4x4(conf_rows, "Closed_NNLS")
    cm_unreg, _ = _agg_4x4(conf_rows, "CalGEP_Beta0")
    cm_cal, _ = _agg_4x4(conf_rows, "CalGEP_Beta1")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.88))

    # Tier 1 (a-c): Three aligned 4x4 confusion matrices + shared colorbar
    gs_top = gridspec.GridSpec(1, 3, left=0.178, right=0.878, top=0.900, bottom=0.608, wspace=0.16)

    ax_a = fig.add_subplot(gs_top[0, 0])
    im_cm = _draw_conf_matrix(
        ax_a, cm_nnls, tot_n, "Closed-NNLS",
        f"CD14+ {cm_nnls[0,0]:.1f}% · FCGR3A+ {cm_nnls[1,1]:.1f}%", show_ylabel=True,
    )
    panel_tag(ax_a, "a", dx=-0.46, dy=1.15)

    ax_b = fig.add_subplot(gs_top[0, 1])
    _draw_conf_matrix(
        ax_b, cm_unreg, tot_n, r"Unreg. ($\beta = 0$)",
        f"CD14+ {cm_unreg[0,0]:.1f}% · FCGR3A+ {cm_unreg[1,1]:.1f}%", show_ylabel=False,
    )
    panel_tag(ax_b, "b", dx=-0.06, dy=1.15)

    ax_c = fig.add_subplot(gs_top[0, 2])
    _draw_conf_matrix(
        ax_c, cm_cal, tot_n, r"CalGEP ($\beta = 1$)",
        f"CD14+ {cm_cal[0,0]:.1f}% · FCGR3A+ {cm_cal[1,1]:.1f}%", show_ylabel=False,
    )
    panel_tag(ax_c, "c", dx=-0.06, dy=1.15)

    # Single shared centered x-axis label across a-c
    fig.text(0.527, 0.528, "Predicted lineage", ha="center", va="top", fontsize=9.0, color=INK)

    cax_cm = fig.add_axes([0.898, 0.620, 0.013, 0.275])
    cb_cm = fig.colorbar(im_cm, cax=cax_cm)
    style_colorbar(cb_cm, "Row assignment (%)", ticks=[0, 50, 100])
    fig.text(0.915, 0.592, "Blank: <0.5%", ha="center", va="top", fontsize=8.0, color=INK)

    # ==================================================================
    # Tier 2 (d): Grouped 5-solver W heatmap + right-hand quantitative strip
    # ==================================================================
    gs_w = gridspec.GridSpec(1, 1, left=0.195, right=0.695, top=0.410, bottom=0.115)
    ax_d = fig.add_subplot(gs_w[0, 0])

    methods = [
        ("CalGEP", r"CalGEP ($\beta=1$)"),
        ("FixedHMCR", r"Fixed-$H$ MCR-ALS"),
        ("Unreg", r"Unreg. ($\beta=0$)"),
        ("JointMU", "Joint-MU"),
        ("ResNMF2Step", "2Step-ResNMF"),
    ]
    sub_cal = sorted([r for r in hn_rows if r["method"] == "CalGEP"], key=lambda r: int(r["gene_idx"]))
    genes = [r["gene"] for r in sub_cal]
    groups = [r["gene_group"] for r in sub_cal]
    n_ifn = sum(1 for g in groups if g.startswith("IFN"))

    mat = np.zeros((2 * len(methods), len(genes)), dtype=np.float64)
    sub_lbls = []
    for mi, (mkey, _mlbl) in enumerate(methods):
        sub_m = sorted([r for r in hn_rows if r["method"] == mkey], key=lambda r: int(r["gene_idx"]))
        mat[2 * mi, :] = [float(r["n1_myeloid"]) for r in sub_m]
        mat[2 * mi + 1, :] = [float(r["n2_lymphoid"]) for r in sub_m]
        sub_lbls.extend([r"$W_1$", r"$W_2$"])

    im_w = ax_d.imshow(mat, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=0.30, interpolation="nearest")
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_d.axhline(sep, color="white", lw=1.8)
    ax_d.axvline(n_ifn - 0.5, color="white", lw=2.2)
    ax_d.axvline(n_ifn - 0.5, color=INK, ls="--", lw=0.95)
    ax_d.axvline(3.5, color="white", lw=1.6)

    ax_d.set_yticks(np.arange(2 * len(methods)))
    ax_d.set_yticklabels(sub_lbls, fontsize=8.0)
    ax_d.set_xticks(np.arange(len(genes)))
    ax_d.set_xticklabels(genes, rotation=40, ha="right", fontsize=8.0, style="italic")

    # Grouped method labels printed ONCE per (W1, W2) pair on the left margin
    for mi, (_mkey, mlbl) in enumerate(methods):
        ymid = 2 * mi + 0.5
        ax_d.text(-0.085, ymid, mlbl, transform=ax_d.get_yaxis_transform(),
                  ha="right", va="center", fontsize=8.0,
                  fontweight=("bold" if mi == 0 else "normal"), color=INK, clip_on=False)

    ax_d.text(1.5, -0.78, "Myeloid IFN", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.text(5.5, -0.78, "Core ISG", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.text(n_ifn + (len(genes) - n_ifn - 1) / 2, -0.78, "Reference-backbone genes",
              ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.set_title(r"Novel dictionary $W$ loadings across five frozen-$H$ solvers", pad=18.0)
    style_matrix_axes(ax_d)

    cax_w = fig.add_axes([0.708, 0.115, 0.011, 0.295])
    cb_w = fig.colorbar(im_w, cax=cax_w, extend="max")
    style_colorbar(cb_w, "Loading $W$", ticks=[0.0, 0.15, 0.30], labelpad=3.5)

    # Aligned quantitative dot strip on right (Backbone sum vs. IFN sum)
    gs_q = gridspec.GridSpec(1, 1, left=0.810, right=0.985, top=0.410, bottom=0.115)
    ax_q = fig.add_subplot(gs_q[0, 0])
    style_open_axes(ax_q, grid_axis=None)

    y_cent = np.arange(len(methods), dtype=float)
    bb_vals = [float(meta[mkey]["backbone_sum"]) for mkey, _ in methods]
    ifn_vals = [float(meta[mkey]["ifn_sum"]) for mkey, _ in methods]

    for yi, (bv, iv) in enumerate(zip(bb_vals, ifn_vals)):
        ax_q.hlines(yi - 0.16, 0.0, bv, color=OI_VERMILION, lw=1.25, alpha=0.55, zorder=2)
        ax_q.scatter([bv], [yi - 0.16], s=28, marker="s", color=OI_VERMILION,
                     edgecolor="white", linewidths=0.45, zorder=4)
        ax_q.text(bv + 0.14, yi - 0.16, f"{bv:.2f}", ha="left", va="center", fontsize=8.0,
                  fontweight=("bold" if yi == 0 else "normal"), color=INK)

        ax_q.hlines(yi + 0.16, 0.0, iv, color=OI_BLUE, lw=1.25, alpha=0.55, zorder=2)
        ax_q.scatter([iv], [yi + 0.16], s=28, marker="o", color=OI_BLUE,
                     edgecolor="white", linewidths=0.45, zorder=4)
        ax_q.text(iv + 0.14, yi + 0.16, f"{iv:.2f}", ha="left", va="center", fontsize=8.0,
                  fontweight=("bold" if yi == 0 else "normal"), color=INK)

    ax_q.set_ylim(len(methods) - 0.5, -0.5)
    ax_q.set_yticks([])
    ax_q.spines["left"].set_visible(True)
    ax_q.set_xlim(0.0, 4.60)
    ax_q.set_xticks([0, 1, 2, 3, 4])
    ax_q.set_xlabel("Loading sum")
    ax_q.set_title("Backbone vs. IFN sum", pad=20.0)

    # Compact two-item legend centered directly above ax_q under its title
    ax_q.scatter([0.18], [-0.78], s=22, marker="s", color=OI_VERMILION, clip_on=False)
    ax_q.text(0.44, -0.78, "Backbone", ha="left", va="center", fontsize=8.0, color=INK, clip_on=False)
    ax_q.scatter([2.65], [-0.78], s=22, marker="o", color=OI_BLUE, clip_on=False)
    ax_q.text(2.91, -0.78, "IFN", ha="left", va="center", fontsize=8.0, color=INK, clip_on=False)

    panel_tag(ax_d, "d", dx=-0.36, dy=1.18)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig2")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig2")


if __name__ == "__main__":
    main()
