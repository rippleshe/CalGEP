"""Fig. S1: Four-method Kang PBMC embeddings colored by all seven ground-truth PBMC lineages.

Single crisp supplementary UMAP figure (Elsevier CBC 190 mm, pure black Arial, zero gray subtitles),
complementing Main Fig. 2a-d condition embeddings. All numerical theory, spike-in, rank, and donor
audits are presented cleanly in Supplementary Tables S1-S21.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from _calgep_style import (
    CBC_FULL_IN,
    PBMC_CT_COLORS,
    PBMC_CT_ORDER,
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    style_umap_frameless,
    sync_manuscript_copy,
)

OUT = Path(__file__).resolve().parent


def main() -> None:
    apply_cbc_style()
    mm = load_csv("fig1_kang_multimethod_umap.csv")
    cts = np.array([r["cell_type"] for r in mm])

    fig = plt.figure(figsize=(CBC_FULL_IN, 2.75))
    gs = gridspec.GridSpec(1, 4, left=0.048, right=0.985, top=0.865, bottom=0.195, wspace=0.10)

    specs = [
        ("a", "CalGEP", "calgep_open_u1", "calgep_open_u2"),
        ("b", "Closed-NNLS", "nnls_u1", "nnls_u2"),
        ("c", "Harmony", "harmony_u1", "harmony_u2"),
        ("d", "iNMF-MU", "inmf_all_u1", "inmf_all_u2"),
    ]
    for i, (tag, ttl, ux, uy) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        x = col_float(mm, ux)
        y = col_float(mm, uy)
        for ct_raw, _ in reversed(PBMC_CT_ORDER):
            m = cts == ct_raw
            if np.any(m):
                ax.scatter(x[m], y[m], c=PBMC_CT_COLORS[ct_raw], s=3.2, alpha=0.84, linewidths=0)
        style_umap_frameless(ax, x, y, show_axes_L=(i == 0), pad_frac=0.07)
        ax.set_title(ttl)
        panel_tag(ax, tag, dx=-0.10 if i == 0 else -0.04, dy=1.05)

    h_ct = [
        Line2D([0], [0], marker="o", color="none", mfc=PBMC_CT_COLORS[raw], mec="none", ms=5.5, label=disp)
        for raw, disp in PBMC_CT_ORDER
    ]
    fig.legend(handles=h_ct, loc="lower center", bbox_to_anchor=(0.515, 0.025), ncol=7,
               fontsize=8.0, handletextpad=0.25, columnspacing=0.80, frameon=False)

    fig.savefig(OUT / "FigS1_pbmc_lineages_umap.pdf")
    sync_manuscript_copy(fig, OUT / "FigS1_pbmc_lineages_umap.pdf", "FigS1")
    plt.close(fig)


if __name__ == "__main__":
    main()
