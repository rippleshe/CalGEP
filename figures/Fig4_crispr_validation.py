"""Fig. 4 (CILS & CBC): Prior-free CRISPR target distributions, 3-fold frozen-W LORO ranks, and target repression.

Two-tier editorial architecture with zero decorative UMAPs, zero trivial NT self-row, and zero
bubble-size clutter (190.0 x 146.0 mm; strict 10/9/8 pt pure-black Arial, zero gridlines):
  - Top tier (a-b):
    a. Full-cohort per-target single-cell novelty ||UW||_2 distributions across the five IFNGR
       pathway targets plus STAT2, MYC, and NT (IQR box + 10-90th whiskers + subsampled cells +
       NT median/IQR reference band), directly exposing responder vs. escaping cell heterogeneity.
    b. Clean 26-target ranked dot plot (no dense 26-stem forest; NT baseline dashed) paired directly
       beside a 3-column frozen-W_train LORO out-of-replicate rank grid (rep1, rep2, rep3; 14/15
       top-5 hits, transparently marking IRF1 at rank 7 in rep1).
  - Bottom tier (c):
    Zero-centered equal-slope diverging repression heatmap across 7 target groups (5 IFNGR targets |
    STAT2, MYC controls; trivial all-zero NT self-row omitted) x 10 canonical IFNGR target genes,
    topped by an aligned 1-row post-hoc signed readout strip (W_pm).
"""

from __future__ import annotations

from pathlib import Path
import sys

from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from figures._calgep_style import (
    CBC_FULL_IN,
    INK,
    OI_BLUE,
    OI_SLATE,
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
OUT_LOCAL_PDF = FIG_DIR / "Fig4_crispr_validation.pdf"


def _equal_slope_cropped_diverging(vmin: float = -1.8, vmax: float = 0.6) -> ListedColormap:
    """Strictly equal-slope diverging navy-white-crimson ramp centered at 0 over [-M, +M], cropped to [vmin, vmax]."""
    m = max(abs(vmin), abs(vmax))
    sym_cols = ["#08306B", "#1D619B", "#6BAED6", "#CFE3F2", "#FFFFFF", "#F8CFC4", "#EA8C6B", "#D55E00", "#7F2704"]
    sym_cmap = LinearSegmentedColormap.from_list("sym_repress", sym_cols, N=512)
    t_lo = (vmin + m) / (2.0 * m)
    t_hi = (vmax + m) / (2.0 * m)
    return ListedColormap(sym_cmap(np.linspace(t_lo, t_hi, 256)), name="cropped_equal_slope_repress")


def main() -> None:
    apply_cbc_style()

    cell_rows = load_csv("fig4_papalexi_cell_novelty.csv")
    guide_rows = load_csv("fig5_papalexi_25guide.csv")
    loro_rows = load_csv("fig5_papalexi_loro.csv")
    hm_rows = load_csv("fig4_papalexi_guide_heatmap.csv")
    wpm_rows = load_csv("fig4_papalexi_wpm_targets.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.75))

    # ==================================================================
    # Panel a (Top-left): Per-target single-cell novelty ||UW||_2 distributions
    # ==================================================================
    gs_a = gridspec.GridSpec(1, 1, left=0.088, right=0.458, top=0.905, bottom=0.565)
    ax_a = fig.add_subplot(gs_a[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    tgt_order = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "STAT2", "MYC", "NT"]
    by_tgt: dict[str, np.ndarray] = {}
    for t in tgt_order:
        by_tgt[t] = np.array([float(r["novelty_norm"]) for r in cell_rows if r["gene_target"] == t])

    nt_q25, nt_med, nt_q75 = np.percentile(by_tgt["NT"], [25, 50, 75])
    ax_a.axhspan(nt_q25, nt_q75, color="#E2E8F0", zorder=0)
    ax_a.axhline(nt_med, color=OI_SLATE, ls="--", lw=0.80, zorder=1)
    ax_a.axvline(4.5, color="#CBD5E1", ls=":", lw=0.85, zorder=1)

    rng = np.random.default_rng(17)
    for xi, tgt in enumerate(tgt_order):
        vals = by_tgt[tgt]
        is_path = xi < 5
        col = OI_VERMILION if is_path else (INK if tgt == "NT" else OI_SLATE)
        fill = "#F4CFCB" if is_path else "#DCE7F2"

        # Subsampled single-cell cloud behind box to show responder vs. escaping bimodality
        sub = rng.choice(vals, size=min(140, len(vals)), replace=False)
        ax_a.scatter(xi + rng.uniform(-0.22, 0.22, size=len(sub)), np.clip(sub, 0.0, 12.6),
                     s=4.0, color=col, alpha=0.22, linewidths=0, zorder=2)

        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_a.vlines(xi, q10, min(q90, 12.6), color=INK, lw=0.80, zorder=3)
        ax_a.add_patch(Rectangle(
            (xi - 0.23, q25), 0.46, max(q75 - q25, 0.14),
            facecolor=fill, edgecolor=INK, linewidth=0.70, zorder=4,
        ))
        ax_a.hlines(q50, xi - 0.23, xi + 0.23, color=INK, lw=1.35, zorder=5)

    ax_a.set_xlim(-0.6, len(tgt_order) - 0.4)
    ax_a.set_ylim(-0.3, 13.0)
    ax_a.set_xticks(np.arange(len(tgt_order)))
    ax_a.set_xticklabels(tgt_order, rotation=34, ha="right", fontsize=8.0)
    for i, lbl in enumerate(ax_a.get_xticklabels()):
        if tgt_order[i] != "NT":
            lbl.set_style("italic")
        if i < 5:
            lbl.set_fontweight("bold")
    ax_a.set_yticks([0, 3, 6, 9, 12])
    ax_a.set_ylabel(r"Single-cell novelty $\|UW\|_2$")
    ax_a.set_title("Per-target single-cell novelty")
    panel_tag(ax_a, "a", dx=-0.20, dy=1.05)

    # ==================================================================
    # Panel b (Top-right): 26-target ranked dot plot + 3-fold frozen-W LORO rank matrix
    # ==================================================================
    gs_b1 = gridspec.GridSpec(1, 1, left=0.545, right=0.790, top=0.905, bottom=0.565)
    ax_b1 = fig.add_subplot(gs_b1[0, 0])
    style_open_axes(ax_b1, grid_axis=None)

    score_col = "mean_novelty_norm" if "mean_novelty_norm" in guide_rows[0] else "mean_c_new"
    guide_rows.sort(key=lambda r: float(r[score_col]), reverse=True)
    ranks = np.arange(1, len(guide_rows) + 1)
    vals = np.array([float(r[score_col]) for r in guide_rows])
    is_ifngr = np.array([int(r["is_ifngr_pathway"]) == 1 for r in guide_rows])
    targets = [r["gene_target"] for r in guide_rows]
    nt_val = float(next(r[score_col] for r in guide_rows if r["gene_target"] == "NT"))

    ax_b1.axhline(nt_val, color=OI_SLATE, ls="--", lw=0.80, zorder=1)

    # Clean dot plot without dense 26-bar forest
    m_bg = (~is_ifngr) & (np.array(targets) != "NT")
    m_nt = np.array(targets) == "NT"
    ax_b1.scatter(ranks[m_bg], vals[m_bg], s=14, color="#94A3B8", edgecolor="none", zorder=3)
    ax_b1.scatter(ranks[m_nt], vals[m_nt], s=24, color=INK, edgecolor="white", linewidths=0.45, zorder=4)
    ax_b1.scatter(ranks[is_ifngr], vals[is_ifngr], s=30, color=OI_VERMILION, edgecolor="white", linewidths=0.45, zorder=5)

    lbl_pos = {
        "STAT1": (2.3, 5.74),
        "JAK2": (3.4, 5.26),
        "IFNGR2": (4.6, 4.82),
        "IFNGR1": (5.5, 4.30),
        "IRF1": (5.5, 2.08),
    }
    for tgt, (tx, ty) in lbl_pos.items():
        if tgt == "IRF1":
            ax_b1.annotate(
                tgt,
                xy=(5.0, float(vals[4])),
                xytext=(tx, ty),
                ha="left", va="center", fontsize=8.0, style="italic", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.60, shrinkA=1.5, shrinkB=3.8),
            )
        else:
            ax_b1.text(tx, ty, tgt, ha="left", va="center", fontsize=8.0, style="italic", color=INK)

    # Explicit unambiguous pointers for rank-6 STAT2 and rank-10 black NT baseline
    stat2_idx = targets.index("STAT2")
    nt_idx = targets.index("NT")
    ax_b1.annotate(
        "STAT2",
        xy=(float(ranks[stat2_idx]), float(vals[stat2_idx])),
        xytext=(10.5, 1.56),
        ha="left", va="center", fontsize=8.0, style="italic", color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.60, shrinkA=1.5, shrinkB=3.5),
    )
    ax_b1.annotate(
        "NT (#10)",
        xy=(float(ranks[nt_idx]), float(vals[nt_idx])),
        xytext=(13.5, 0.34),
        ha="left", va="center", fontsize=8.0, color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.60, shrinkA=1.5, shrinkB=3.8),
    )

    ax_b1.set_xlim(0.2, 26.8)
    ax_b1.set_ylim(0.0, 6.25)
    ax_b1.set_xticks([1, 5, 10, 15, 20, 26])
    ax_b1.set_yticks([0, 2, 4, 6])
    ax_b1.set_xlabel("Target-group rank")
    ax_b1.set_ylabel(r"Mean $\|UW\|_2$")
    ax_b1.set_title("26-target ranking")
    panel_tag(ax_b1, "b", dx=-0.30, dy=1.05)

    # Right sub-panel of b: 3-fold frozen-W_train LORO rank grid (rep1, rep2, rep3)
    gs_b2 = gridspec.GridSpec(1, 1, left=0.865, right=0.985, top=0.870, bottom=0.600)
    ax_b2 = fig.add_subplot(gs_b2[0, 0])

    loro_tgts = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "STAT2"]
    reps = ["rep1", "rep2", "rep3"]
    rk_lookup = {(r["gene_target"], r["held_out_rep"]): int(r["rank_frozen"]) for r in loro_rows}
    rk_mat = np.zeros((len(loro_tgts), len(reps)), dtype=float)
    for yi, tgt in enumerate(loro_tgts):
        for xi, rp in enumerate(reps):
            rk_mat[yi, xi] = rk_lookup.get((tgt, rp), 26)

    # Color encodes top-5 membership cleanly: 1..4 dark navy, 5 mid navy, >5 light slate/blush
    color_grid = np.zeros((len(loro_tgts), len(reps), 3), dtype=float)
    for yi in range(len(loro_tgts)):
        for xi in range(len(reps)):
            rk = int(rk_mat[yi, xi])
            if rk <= 4:
                color_grid[yi, xi] = (0.12, 0.31, 0.47)   # Deep Navy
            elif rk == 5:
                color_grid[yi, xi] = (0.36, 0.56, 0.74)   # Medium Navy
            elif yi < 5:
                color_grid[yi, xi] = (0.95, 0.80, 0.78)   # Soft crimson tint for IRF1 #7 miss
            else:
                color_grid[yi, xi] = (0.93, 0.95, 0.97)   # Light neutral for off-pathway

    ax_b2.imshow(color_grid, aspect="auto", interpolation="nearest")
    for k in range(len(loro_tgts) - 1):
        ax_b2.axhline(k + 0.5, color="white", lw=1.1)
    for k in range(len(reps) - 1):
        ax_b2.axvline(k + 0.5, color="white", lw=1.1)
    ax_b2.axhline(4.5, color=INK, ls="--", lw=0.85, zorder=4)

    for yi in range(len(loro_tgts)):
        for xi in range(len(reps)):
            rk = int(rk_mat[yi, xi])
            tcol = "white" if rk <= 5 else INK
            ax_b2.text(xi, yi, f"#{rk}", ha="center", va="center", fontsize=8.0,
                       fontweight=("bold" if rk <= 5 or (yi == 4 and xi == 0) else "normal"),
                       color=tcol, zorder=5)

    ax_b2.set_xticks(np.arange(len(reps)))
    ax_b2.set_xticklabels(["r1", "r2", "r3"], fontsize=8.0)
    ax_b2.set_yticks(np.arange(len(loro_tgts)))
    ax_b2.set_yticklabels(loro_tgts, fontsize=8.0, style="italic")
    for i, lbl in enumerate(ax_b2.get_yticklabels()):
        if i < 5:
            lbl.set_fontweight("bold")
    ax_b2.set_xlabel("Held-out rep.")
    ax_b2.set_title("Frozen-$W$ LORO\n(14/15 top-5)", pad=5.0)
    style_matrix_axes(ax_b2)

    # ==================================================================
    # Bottom Tier (c): Zero-centered diverging repression heatmap + top W_pm strip
    # ==================================================================
    gs_c = gridspec.GridSpec(2, 1, left=0.115, right=0.875, top=0.430, bottom=0.110,
                             height_ratios=[0.62, 3.8], hspace=0.10)
    ax_cw = fig.add_subplot(gs_c[0, 0])
    ax_ce = fig.add_subplot(gs_c[1, 0])

    # Remove trivial all-zero NT self-comparison row; retain STAT2 & MYC controls
    sel_guides = ["STAT1", "JAK2", "IFNGR2", "IFNGR1", "IRF1", "STAT2", "MYC"]
    genes = sorted({(int(r["gene_idx"]), r["gene"]) for r in hm_rows})
    gene_names = [g[1] for g in genes]
    lookup_delta = {(r["gene_target"], r["gene"]): float(r["delta_vs_nt"]) for r in hm_rows}
    wpm_lookup = {r["gene"]: float(r["w_pm"]) for r in wpm_rows}

    mat_wpm = np.array([[wpm_lookup.get(gn, 0.0) for gn in gene_names]], dtype=float)
    mat_del = np.zeros((len(sel_guides), len(gene_names)), dtype=float)
    for yi, gd in enumerate(sel_guides):
        for xi, gn in enumerate(gene_names):
            mat_del[yi, xi] = lookup_delta.get((gd, gn), 0.0)

    cmap_eq = _equal_slope_cropped_diverging(vmin=-1.95, vmax=0.65)
    norm_eq = Normalize(vmin=-1.95, vmax=0.65)
    # Match exact equal-slope 3:1 negative-to-positive ratio on W_pm strip too
    cmap_wpm = _equal_slope_cropped_diverging(vmin=-0.27, vmax=0.09)
    norm_wpm = Normalize(vmin=-0.27, vmax=0.09)

    im_wpm = ax_cw.imshow(mat_wpm, aspect="auto", cmap=cmap_wpm, norm=norm_wpm, interpolation="nearest")
    for xi in range(len(gene_names) - 1):
        ax_cw.axvline(xi + 0.5, color="white", lw=0.8)
    ax_cw.set_yticks([0])
    ax_cw.set_yticklabels([r"Post-hoc $W_\pm$"], fontsize=8.0)
    ax_cw.set_xticks([])
    ax_cw.set_title(r"Post-hoc $W_\pm$ readout and canonical IFNGR target repression ($\Delta$ vs. NT)", pad=6.0)
    style_matrix_axes(ax_cw)
    panel_tag(ax_cw, "c", dx=-0.145, dy=1.22)

    im_del = ax_ce.imshow(mat_del, aspect="auto", cmap=cmap_eq, norm=norm_eq, interpolation="nearest")
    for yi in range(len(sel_guides) - 1):
        ax_ce.axhline(yi + 0.5, color="white", lw=0.8)
    for xi in range(len(gene_names) - 1):
        ax_ce.axvline(xi + 0.5, color="white", lw=0.8)
    ax_ce.axhline(4.5, color=INK, ls="--", lw=1.0, zorder=4)

    ax_ce.set_yticks(np.arange(len(sel_guides)))
    ax_ce.set_yticklabels(sel_guides, fontsize=8.0, style="italic")
    for i, lbl in enumerate(ax_ce.get_yticklabels()):
        if i < 5:
            lbl.set_fontweight("bold")
    ax_ce.set_xticks(np.arange(len(gene_names)))
    ax_ce.set_xticklabels(gene_names, rotation=34, ha="right", fontsize=8.0, style="italic")
    ax_ce.set_ylabel("Target group")
    style_matrix_axes(ax_ce)

    # Stacked equal-slope colorbars on right margin (W_pm on top, Delta expr. below)
    cax_wpm = fig.add_axes([0.892, 0.390, 0.012, 0.044])
    cb_wpm = fig.colorbar(im_wpm, cax=cax_wpm, extend="both")
    style_colorbar(cb_wpm, r"$W_\pm$", ticks=[-0.27, 0.0], labelpad=4.0)

    cax_del = fig.add_axes([0.892, 0.110, 0.012, 0.222])
    cb_del = fig.colorbar(im_del, cax=cax_del, extend="both")
    style_colorbar(cb_del, r"$\Delta$ expr. vs. NT", ticks=[-1.8, -1.2, -0.6, 0.0, 0.6], labelpad=4.5)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig4")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig4")


if __name__ == "__main__":
    main()
