"""Fig. 2: Kang PBMC IFN-beta stimulation — 4-method UMAP geometry, myeloid rescue, donor repair, and marker de-theft.

Elsevier CBC 190 mm double-column, pure black Arial typography, zero pale-gray subtitles:
  - Row 1 (a-d): Four-method condition embeddings (CalGEP, Closed-NNLS, Harmony, iNMF / LIGER).
  - Row 2 (e-h): Fixed reference UMAP colored by predicted lineage (Ground truth, Closed-NNLS, CalGEP, Unreg.).
  - Row 3 (i-j): Paired 8-donor reference centroid drift repair and 4-method novel dictionary W loading heatmap.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np

from _calgep_style import (
    CBC_FULL_IN,
    CMAP_SEQ,
    COND_COLORS,
    INK,
    OI_BLUE,
    OI_TEAL,
    OI_VERMILION,
    PBMC_CT_COLORS,
    PBMC_CT_ORDER,
    apply_cbc_style,
    col_float,
    load_csv,
    panel_tag,
    style_colorbar,
    style_matrix_axes,
    style_open_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

OUT = Path(__file__).resolve().parent


def main() -> None:
    apply_cbc_style()
    mm = load_csv("fig1_kang_multimethod_umap.csv")
    pred = load_csv("fig1_kang_pred_umap.csv")
    d_rows = [r for r in load_csv("fig3_donor_repair.csv") if r["scenario"] == "Mixed50"]
    hn_rows = load_csv("fig3_4method_hn.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 7.65))

    # ---- Row 1 (a-d): 4-method condition embeddings ----
    conds = np.array([r["condition"] for r in mm])
    gs1 = gridspec.GridSpec(1, 4, left=0.082, right=0.985, top=0.955, bottom=0.742, wspace=0.10)
    r1_specs = [
        ("a", "CalGEP", "calgep_open_u1", "calgep_open_u2"),
        ("b", "Closed-NNLS", "nnls_u1", "nnls_u2"),
        ("c", "Harmony", "harmony_u1", "harmony_u2"),
        ("d", "iNMF-MU", "inmf_all_u1", "inmf_all_u2"),
    ]
    for i, (tag, ttl, ux, uy) in enumerate(r1_specs):
        ax = fig.add_subplot(gs1[0, i])
        x = col_float(mm, ux)
        y = col_float(mm, uy)
        for c_lbl in ("Control", "IFN-beta"):
            m = conds == c_lbl
            ax.scatter(x[m], y[m], c=COND_COLORS[c_lbl], s=3.0, alpha=0.75, linewidths=0)
        style_umap_frameless(ax, x, y, show_axes_L=(i == 0), pad_frac=0.07)
        ax.set_title(ttl)
        panel_tag(ax, tag, dx=-0.12 if i == 0 else -0.04, dy=1.04)

    fig.text(0.028, 0.848, "Condition\nembedding", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)

    h_cond = [
        Line2D([0], [0], marker="o", color="none", mfc=COND_COLORS["Control"], mec="none", ms=5.5, label="Control"),
        Line2D([0], [0], marker="o", color="none", mfc=COND_COLORS["IFN-beta"], mec="none", ms=5.5, label=r"IFN-$\beta$"),
    ]
    fig.legend(handles=h_cond, loc="center", bbox_to_anchor=(0.53, 0.712), ncol=2, frameon=False)

    # ---- Row 2 (e-h): Fixed reference UMAP colored by predicted lineage ----
    px = col_float(pred, "umap1")
    py = col_float(pred, "umap2")
    true_ct = np.array([r["true_ct"] for r in pred])
    mye_mask = np.isin(true_ct, ["CD14+Mono", "FCGR3A+Mono", "Dendritic"])
    # Trim isolated outlier cells so the dashed ellipse hugs the main myeloid lobe cleanly
    mx_med, my_med = float(np.median(px[mye_mask])), float(np.median(py[mye_mask]))
    d_mye = np.hypot(px[mye_mask] - mx_med, py[mye_mask] - my_med)
    core_mye = d_mye <= float(np.percentile(d_mye, 95.0))
    px_m, py_m = px[mye_mask][core_mye], py[mye_mask][core_mye]
    mx_lo, mx_hi = float(np.min(px_m)), float(np.max(px_m))
    my_lo, my_hi = float(np.min(py_m)), float(np.max(py_m))
    ex_c, ey_c = 0.5 * (mx_lo + mx_hi), 0.5 * (my_lo + my_hi)
    ew = (mx_hi - mx_lo) * 1.24
    eh = (my_hi - my_lo) * 1.16
    rx_p = max(float(np.ptp(px)), 1e-4)
    ry_p = max(float(np.ptp(py)), 1e-4)
    x_lim_r2 = (float(np.min(px)) - 0.21 * rx_p, float(np.max(px)) + 0.08 * rx_p)
    y_bot_r2 = min(float(np.min(py)) - 0.23 * ry_p, ey_c - 0.5 * eh - 0.14 * ry_p)
    y_lim_r2 = (y_bot_r2, float(np.max(py)) + 0.08 * ry_p)

    gs2 = gridspec.GridSpec(1, 4, left=0.082, right=0.985, top=0.655, bottom=0.440, wspace=0.10)
    r2_specs = [
        ("e", "Ground truth", "true_ct"),
        ("f", "Closed-NNLS", "pred_nnls"),
        ("g", "CalGEP (β = 1)", "pred_calgep"),
        ("h", "Unreg. (β = 0)", "pred_unreg"),
    ]
    for i, (tag, ttl, col_k) in enumerate(r2_specs):
        ax = fig.add_subplot(gs2[0, i])
        labels = np.array([r[col_k] for r in pred])
        for ct_raw, _ in reversed(PBMC_CT_ORDER):
            m = labels == ct_raw
            if np.any(m):
                ax.scatter(px[m], py[m], c=PBMC_CT_COLORS[ct_raw],
                           s=4.2 if ct_raw in ("CD14+Mono", "FCGR3A+Mono") else 3.0,
                           alpha=0.86, linewidths=0)
        ring = Ellipse((ex_c, ey_c), width=ew, height=eh, fill=False,
                       edgecolor=INK, ls="--", lw=0.72, alpha=0.70, zorder=6, clip_on=False)
        ax.add_patch(ring)
        style_umap_frameless(ax, px, py, show_axes_L=(i == 0), pad_frac=0.07)
        ax.set_xlim(*x_lim_r2)
        ax.set_ylim(*y_lim_r2)
        ax.set_title(ttl)
        panel_tag(ax, tag, dx=-0.12 if i == 0 else -0.04, dy=1.04)

    fig.text(0.028, 0.548, "Predicted\nlineage", rotation=90, ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=INK)

    h_ct = [
        Line2D([0], [0], marker="o", color="none", mfc=PBMC_CT_COLORS[raw], mec="none", ms=5.2, label=disp)
        for raw, disp in PBMC_CT_ORDER
    ]
    fig.legend(handles=h_ct, loc="center", bbox_to_anchor=(0.53, 0.405), ncol=7,
               fontsize=7.8, handletextpad=0.25, columnspacing=0.75, frameon=False)

    # ---- Row 3 (i-j): 8-donor paired drift repair + 4-method gene loading heatmap ----
    gs_i = gridspec.GridSpec(1, 1, left=0.088, right=0.370, top=0.328, bottom=0.095)
    ax_i = fig.add_subplot(gs_i[0, 0])
    style_open_axes(ax_i, grid_axis="x")

    d_rows.sort(key=lambda r: float(r["l2_nnls"]))
    y_pos = np.arange(len(d_rows))
    nnls_v = np.array([float(r["l2_nnls"]) for r in d_rows])
    cal_v = np.array([float(r["l2_calgep"]) for r in d_rows])
    d_lbls = [f"D{r['donor']}" for r in d_rows]

    for yi, x0, x1 in zip(y_pos, nnls_v, cal_v):
        ax_i.annotate(
            "", xy=(x1, yi), xytext=(x0, yi),
            arrowprops=dict(arrowstyle="-|>", color="#495057", lw=0.95, mutation_scale=6.8, shrinkA=4.8, shrinkB=4.8),
            zorder=3,
        )
    ax_i.scatter(nnls_v, y_pos, s=30, color=OI_VERMILION, edgecolor="white", lw=0.5, label="Closed-NNLS", zorder=5)
    ax_i.scatter(cal_v, y_pos, s=32, color=OI_BLUE, edgecolor="white", lw=0.5, label="CalGEP", zorder=6)

    ax_i.set_yticks(y_pos)
    ax_i.set_yticklabels(d_lbls, fontsize=8.0)
    ax_i.set_xlim(1.35, 4.15)
    ax_i.set_ylim(-0.6, 8.3)
    ax_i.set_xticks([1.5, 2.5, 3.5])
    ax_i.set_xlabel(r"Centroid drift ($L_2$)")
    ax_i.set_title("Paired donor drift", pad=22.0)
    ax_i.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2,
                fontsize=7.6, handletextpad=0.25, columnspacing=0.65)
    panel_tag(ax_i, "i", dx=-0.26, dy=1.13)

    gs_j = gridspec.GridSpec(1, 1, left=0.535, right=0.910, top=0.328, bottom=0.095)
    ax_j = fig.add_subplot(gs_j[0, 0])

    methods = [
        ("CalGEP", "CalGEP (β=1)"),
        ("Unreg", "Unreg. (β=0)"),
        ("JointMU", "Joint-MU"),
        ("ResNMF2Step", "2Step-ResNMF"),
    ]
    sub_cal = sorted([r for r in hn_rows if r["method"] == "CalGEP"], key=lambda r: int(r["gene_idx"]))
    genes = [r["gene"] for r in sub_cal]
    groups = [r["gene_group"] for r in sub_cal]
    n_ifn = sum(1 for g in groups if g.startswith("IFN"))

    mat = np.zeros((8, len(genes)), dtype=np.float64)
    row_lbls = []
    for mi, (mkey, mlbl) in enumerate(methods):
        sub_m = sorted([r for r in hn_rows if r["method"] == mkey], key=lambda r: int(r["gene_idx"]))
        mat[2 * mi, :] = [float(r["n1_myeloid"]) for r in sub_m]
        mat[2 * mi + 1, :] = [float(r["n2_lymphoid"]) for r in sub_m]
        row_lbls.append(f"{mlbl} $W_1$")
        row_lbls.append(f"{mlbl} $W_2$")

    im = ax_j.imshow(mat, aspect="auto", cmap=CMAP_SEQ, vmin=0.0, vmax=0.30, interpolation="nearest")
    for sep in (1.5, 3.5, 5.5):
        ax_j.axhline(sep, color="white", lw=1.6)
    ax_j.axvline(n_ifn - 0.5, color=INK, ls="--", lw=0.95)
    ax_j.axvline(3.5, color="#8C959F", ls=":", lw=0.80)

    ax_j.set_yticks(np.arange(8))
    ax_j.set_yticklabels(row_lbls, fontsize=7.2)
    ax_j.set_xticks(np.arange(len(genes)))
    ax_j.set_xticklabels(genes, rotation=48, ha="right", fontsize=7.2, style="italic")

    ax_j.text(1.40, -0.82, "Myeloid IFN", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    ax_j.text(5.60, -0.82, "Core ISG", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    ax_j.text(n_ifn + (len(genes) - n_ifn - 1) / 2, -0.82, "Reference backbone",
              ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=INK)
    style_matrix_axes(ax_j)

    cax = fig.add_axes([0.922, 0.095, 0.010, 0.233])
    cb = fig.colorbar(im, cax=cax, extend="max")
    style_colorbar(cb, "Loading $W$", ticks=[0.0, 0.15, 0.30])
    panel_tag(ax_j, "j", dx=-0.38, dy=1.13)

    fig.savefig(OUT / "Fig3_pbmc_rescue.pdf")
    sync_manuscript_copy(fig, OUT / "Fig3_pbmc_rescue.pdf", "Fig3")
    plt.close(fig)


if __name__ == "__main__":
    main()
