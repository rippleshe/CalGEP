"""Fig. 1 (CILS & CBC): Kang PBMC coordinate leakage rescue and reference-marker de-theft (K = 10).

Pure dual-matrix editorial architecture (190 mm, strict 10/9/8 pt pure-black Arial):
  Top tier (a-c, three aligned 4x4 row-normalized lineage confusion matrices across all 1,500
  IFN-beta-stimulated human PBMCs sharing one 0-100% Deep Navy scale):
    a. Closed-NNLS: CD14+ Mono diagonal collapses to 2.2% (97.8% leaked into FCGR3A+ Mono).
    b. Unreg. (beta = 0): CD14+ recovers (93.5%), while FCGR3A+ Mono collapses to 45.3% via theft.
    c. CalGEP (beta = 1): Solid diagonal preserved simultaneously across all four lineages.
  Bottom tier (d, full-width mechanistic anchor):
    d. Novel dictionary W loading heatmap across five frozen-H solvers exposing 5-7x reference-backbone
       marker theft in unregularized and multiplicative-update solvers vs. clean isolation in CalGEP.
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
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_colorbar,
    style_matrix_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig1_pbmc_rescue.pdf"

GROUP_MAP = {
    "CD14+Mono": 0,
    "FCGR3A+Mono": 1,
    "Dendritic": 2,
    "CD4T": 3,
    "CD8T": 3,
    "B": 3,
    "NK": 3,
}
GROUP_LABELS = ["CD14+", "FCGR3A+", "DC", "Lymphoid"]


def _confusion_pct(rows: list[dict[str, str]], pred_col: str) -> np.ndarray:
    mat = np.zeros((4, 4), dtype=np.float64)
    for r in rows:
        i = GROUP_MAP[r["true_ct"]]
        j = GROUP_MAP[r[pred_col]]
        mat[i, j] += 1.0
    row_sum = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
    return 100.0 * mat / row_sum


def _draw_conf_matrix(ax, mat: np.ndarray, title: str, show_ylabel: bool = False) -> object:
    im = ax.imshow(mat, cmap=CMAP_NAVY, vmin=0.0, vmax=100.0, aspect="equal", interpolation="nearest")
    # Crisp thin white cell dividers
    for k in (0.5, 1.5, 2.5):
        ax.axhline(k, color="white", lw=1.0, zorder=2)
        ax.axvline(k, color="white", lw=1.0, zorder=2)

    for i in range(4):
        for j in range(4):
            val = float(mat[i, j])
            if val < 0.5:
                continue
            txt_col = "white" if val >= 52.0 else INK
            weight = "bold" if (i == j or val >= 35.0) else "normal"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=8.0, fontweight=weight, color=txt_col, zorder=4)

    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(GROUP_LABELS, rotation=32, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(4))
    if show_ylabel:
        ax.set_yticklabels(GROUP_LABELS, fontsize=8.0)
        ax.set_ylabel("True lineage")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Predicted lineage")
    ax.set_title(title)
    style_matrix_axes(ax)
    return im


def main() -> None:
    apply_cbc_style()

    pred_rows = load_csv("fig1_kang_pred_umap.csv")
    hn_rows = load_csv("fig3_4method_hn.csv")

    cm_nnls = _confusion_pct(pred_rows, "pred_nnls")
    cm_unreg = _confusion_pct(pred_rows, "pred_unreg")
    cm_cal = _confusion_pct(pred_rows, "pred_calgep")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.75))

    # Tier 1: Three aligned 4x4 lineage confusion matrices sharing one Deep Navy colorbar
    gs_top = gridspec.GridSpec(1, 3, left=0.145, right=0.880, top=0.920, bottom=0.615, wspace=0.14)

    # Tier 2: Full-width five-method novel dictionary W heatmap
    gs_bot = gridspec.GridSpec(1, 1, left=0.195, right=0.880, top=0.415, bottom=0.115)

    ax_a = fig.add_subplot(gs_top[0, 0])
    im_cm = _draw_conf_matrix(ax_a, cm_nnls, "Closed-NNLS", show_ylabel=True)
    panel_tag(ax_a, "a", dx=-0.32, dy=1.06)

    ax_b = fig.add_subplot(gs_top[0, 1])
    _draw_conf_matrix(ax_b, cm_unreg, r"Unreg. ($\beta = 0$)", show_ylabel=False)
    panel_tag(ax_b, "b", dx=-0.10, dy=1.06)

    ax_c = fig.add_subplot(gs_top[0, 2])
    _draw_conf_matrix(ax_c, cm_cal, r"CalGEP ($\beta = 1$)", show_ylabel=False)
    panel_tag(ax_c, "c", dx=-0.10, dy=1.06)

    cax_cm = fig.add_axes([0.900, 0.625, 0.013, 0.285])
    cb_cm = fig.colorbar(im_cm, cax=cax_cm)
    style_colorbar(cb_cm, "Row assignment (%)", ticks=[0, 50, 100])

    # ------------------------------------------------------------------
    # Panel d (Full-width bottom anchor): Five-method novel dictionary W
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0, 0])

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
    row_lbls = []
    for mi, (mkey, mlbl) in enumerate(methods):
        sub_m = sorted([r for r in hn_rows if r["method"] == mkey], key=lambda r: int(r["gene_idx"]))
        mat[2 * mi, :] = [float(r["n1_myeloid"]) for r in sub_m]
        mat[2 * mi + 1, :] = [float(r["n2_lymphoid"]) for r in sub_m]
        row_lbls.append(f"{mlbl}  $W_1$")
        row_lbls.append(f"{mlbl}  $W_2$")

    im_w = ax_d.imshow(mat, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=0.30, interpolation="nearest")
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_d.axhline(sep, color="white", lw=1.6)
    ax_d.axvline(n_ifn - 0.5, color="white", lw=2.2)
    ax_d.axvline(n_ifn - 0.5, color=INK, ls="--", lw=0.95)
    ax_d.axvline(3.5, color="white", lw=1.6)

    ax_d.set_yticks(np.arange(2 * len(methods)))
    ax_d.set_yticklabels(row_lbls, fontsize=8.0)
    ax_d.set_xticks(np.arange(len(genes)))
    ax_d.set_xticklabels(genes, rotation=38, ha="right", fontsize=8.0, style="italic")

    ax_d.text(1.5, -0.78, "Myeloid IFN", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.text(5.5, -0.78, "Core ISG", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.text(n_ifn + (len(genes) - n_ifn - 1) / 2, -0.78, "Reference backbone (marker theft)",
              ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax_d.set_title("Novel dictionary $W$ loadings across five frozen-$H$ solvers", pad=18.5)
    style_matrix_axes(ax_d)

    cax_w = fig.add_axes([0.900, 0.115, 0.013, 0.300])
    cb_w = fig.colorbar(im_w, cax=cax_w, extend="max")
    style_colorbar(cb_w, "Loading $W$", ticks=[0.0, 0.15, 0.30])
    panel_tag(ax_d, "d", dx=-0.25, dy=1.18)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
