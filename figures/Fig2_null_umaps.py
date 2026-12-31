"""Fig. 1: Dual-cohort matched null silence across external Zheng-68k and internal Kang PBMC.

Strictly symmetric 2 x 4 frameless UMAP grid (Elsevier CBC 190 mm double-column, pure black Arial):
  - Row 1 (a-d): External untouched Zheng-68k healthy PBMC (1,500 cells) across 4 methods.
  - Row 2 (e-h): Internal Kang unstimulated PBMC null (1,500 cells) across the same 4 methods.
All 8 panels share one exact basis-invariant physical scale:
  False novel signal (% expr. norm) = ||x_hat_new_i||_2 / ||x_i||_2 * 100.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from _calgep_style import (
    CBC_FULL_IN,
    INK,
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    scatter_activity,
    style_colorbar,
    style_umap_frameless,
    sync_manuscript_copy,
)

OUT = Path(__file__).resolve().parent


def main() -> None:
    apply_cbc_style()
    zh = load_csv("fig2_zheng68k_null_umap.csv")
    hn = load_csv("fig1_healthy_null_umap.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.25))

    zx, zy = col_float(zh, "umap1"), col_float(zh, "umap2")
    z_vals = [
        col_float(zh, "calgep_score"),
        col_float(zh, "screenot_score"),
        col_float(zh, "jointmu_score"),
        col_float(zh, "inmf_score"),
    ]

    hx, hy = col_float(hn, "umap1"), col_float(hn, "umap2")
    h_vals = [
        col_float(hn, "calgep_score"),
        col_float(hn, "screenot_score"),
        col_float(hn, "jointmu_score"),
        col_float(hn, "inmf_score"),
    ]

    # Single unified physical scale (% expression norm) across all 4 methods and both cohorts
    vmax = 20.0
    ticks = [0.0, 5.0, 10.0, 15.0, 20.0]

    col_titles = ["CalGEP", "ScreeNOT", "Joint-MU-NMF", "iNMF-MU"]
    gs = gridspec.GridSpec(2, 4, left=0.078, right=0.885, top=0.920, bottom=0.065, wspace=0.09, hspace=0.18)

    sc_ref = None
    # Row 1 (a-d): External Zheng-68k
    for i, (tag, ttl, vals) in enumerate(zip(("a", "b", "c", "d"), col_titles, z_vals)):
        ax = fig.add_subplot(gs[0, i])
        sc = scatter_activity(ax, zx, zy, vals, vmax=vmax, s=4.0)
        if sc is not None:
            sc_ref = sc
        style_umap_frameless(ax, zx, zy, show_axes_L=(i == 0), pad_frac=0.07)
        ax.set_title(ttl, pad=6.0)
        panel_tag(ax, tag, dx=-0.12 if i == 0 else -0.04, dy=1.04)

    # Row 2 (e-h): Internal Kang PBMC
    for i, (tag, vals) in enumerate(zip(("e", "f", "g", "h"), h_vals)):
        ax = fig.add_subplot(gs[1, i])
        sc = scatter_activity(ax, hx, hy, vals, vmax=vmax, s=4.0)
        if sc is not None:
            sc_ref = sc
        style_umap_frameless(ax, hx, hy, show_axes_L=(i == 0), pad_frac=0.07)
        panel_tag(ax, tag, dx=-0.12 if i == 0 else -0.04, dy=1.02)

    cax = fig.add_axes([0.902, 0.210, 0.012, 0.560])
    cb = fig.colorbar(sc_ref, cax=cax, extend="max")
    style_colorbar(cb, "False novel signal (% expr. norm)", ticks=ticks)
    cb.ax.set_yticklabels([f"{int(t)}%" for t in ticks])

    fig.text(0.022, 0.720, "Zheng-68k\n(external null)", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)
    fig.text(0.022, 0.260, "Kang PBMC\n(internal null)", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)

    fig.savefig(OUT / "Fig2_null_umaps.pdf")
    sync_manuscript_copy(fig, OUT / "Fig2_null_umaps.pdf", "Fig2")
    plt.close(fig)


if __name__ == "__main__":
    main()
