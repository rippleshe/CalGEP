"""Fig. 1 (CILS & CBC): Overlapping-spectra unmixing and reference concentration parity (K=3, G=512).

Locked Nature/Scanpy editorial design system (190 mm, strict 10/9/8 pt pure-black Arial, zero gridlines):
  a. Four tightly stacked independent spectral track panels sharing one x-axis [0, 1] and one
     physical loading scale [0, 0.245] (Nature / IGV track-browser style): subtle cool-gray column
     aligns H1's selective anchor zone across all four tracks; H1's dual peaks stand out in slate
     while H2-H3 recede; smooth solid curves with soft fills replace jagged dashes; all four track
     labels align flush-right in open whitespace.
  b. Strictly square (aspect=1) concentration parity plot (Estimated C1 vs. True C1*, dashed y=x)
     showing all 300 samples from the identical seed-0 run: 205 unperturbed samples anchored in
     quiet neutral gray on the lower-left diagonal, and 95 perturbed active samples separating
     Closed-NNLS (above y=x, leakage), MCR-ALS (below y=x, anchor theft), and CalGEP (beta=1).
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
    INK,
    OI_BLUE,
    OI_VERMILION,
    QUIET_CELL,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig1_spectra_chemometrics.pdf"

C_CHARCOAL = "#1A202C"
C_H1 = "#334E68"
C_H_BG = "#B8C4D0"
C_SILH_LINE = "#9AA6B4"
C_SILH_FILL = "#E6ECF2"
C_ANCHOR_COL = "#F1F5F9"
C_FRAME_LT = "#CBD5E1"
C_NNLS = "#6E7F91"


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array(
        [float(r[key]) if r.get(key, "") not in ("", "nan", "NaN", "None") else np.nan for r in rows],
        dtype=np.float64,
    )


def _style_track_axis(ax, is_bottom: bool = False) -> None:
    """Clean Nature/IGV architectural track slot with subtle light enclosure and crisp black floor."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor(C_FRAME_LT)
        ax.spines[side].set_linewidth(0.50)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_edgecolor(INK)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_edgecolor(INK if is_bottom else C_FRAME_LT)
    ax.spines["bottom"].set_linewidth(0.75 if is_bottom else 0.55)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.245)
    ax.set_yticks([0.0, 0.15])
    ax.set_yticklabels(["0", "0.15"], fontsize=8.0)
    ax.tick_params(axis="y", length=2.4, width=0.65, pad=3.0, color=INK, labelcolor=INK)

    if is_bottom:
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=8.0)
        ax.tick_params(axis="x", length=3.0, width=0.75, color=INK, labelcolor=INK)
    else:
        ax.set_xticks([])
        ax.tick_params(axis="x", length=0)

    # Consistent whisper-gray vertical alignment band for H1's selective anchor zone
    ax.axvspan(0.055, 0.225, color=C_ANCHOR_COL, alpha=1.0, zorder=0)
    ax.axvline(0.055, color="#DCE3EB", lw=0.50, zorder=1)
    ax.axvline(0.225, color="#DCE3EB", lw=0.50, zorder=1)


def main() -> None:
    apply_cbc_style()

    prof_rows = load_csv("fig1_spectra_profiles.csv")
    res_rows = load_csv("fig1_spectra_resolved.csv")
    par_rows = load_csv("fig1_spectra_c_parity.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.76))

    # Left: 4 tightly stacked architectural spectral tracks (generous 48% width)
    gs_a = gridspec.GridSpec(
        4, 1, left=0.090, right=0.555, top=0.845, bottom=0.150, hspace=0.16,
    )
    # Right: Square parity scatter (exact same top/bottom span as the 4-track stack)
    gs_b = gridspec.GridSpec(
        1, 1, left=0.635, right=0.985, top=0.845, bottom=0.150,
    )

    x = _col(prof_rows, "x_axis")
    h1 = _col(prof_rows, "H1_exact")
    h2 = _col(prof_rows, "H2_exact")
    h3 = _col(prof_rows, "H3_exact")

    xr = _col(res_rows, "x_axis")
    w_true = _col(res_rows, "W1_true")
    w_mcr = _col(res_rows, "W1_mcr_blind_opa")
    w_b1 = _col(res_rows, "W1_calgep_b1_opa")

    # ------------------------------------------------------------------
    # Panel a: 4-track Nature-style spectral strip
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs_a[0, 0])
    _style_track_axis(ax0, is_bottom=False)
    # Background H2 & H3 as clean fine neutral contours; H1 highlighted as unified dual-peak spectrum
    ax0.plot(x, h2, color=C_H_BG, lw=0.85, ls="-", zorder=2)
    ax0.plot(x, h3, color=C_H_BG, lw=0.85, ls="-", zorder=2)
    ax0.fill_between(x, 0.0, h1, color=C_H1, alpha=0.18, zorder=3)
    ax0.plot(x, h1, color=C_H1, lw=1.25, ls="-", zorder=4)
    ax0.text(0.140, 0.258, r"$H_1$ anchor", ha="center", va="bottom", fontsize=8.0, color=INK, clip_on=False)
    ax0.text(0.982, 0.88, r"Reference $H_1$ ($H_2, H_3$)", transform=ax0.transAxes,
             ha="right", va="top", fontsize=8.0, fontweight="bold", color=INK)
    ax0.set_title("Pure and blind-resolved spectra", pad=15.0)
    panel_tag(ax0, "a", dx=-0.16, dy=1.26)

    ax1 = fig.add_subplot(gs_a[1, 0])
    _style_track_axis(ax1, is_bottom=False)
    ax1.fill_between(xr, 0.0, w_true, color=C_SILH_FILL, alpha=0.95, zorder=2)
    ax1.plot(xr, w_true, color=C_CHARCOAL, lw=1.25, ls="-", zorder=3)
    ax1.text(0.982, 0.88, r"True unknown $W_1^*$", transform=ax1.transAxes,
             ha="right", va="top", fontsize=8.0, fontweight="bold", color=INK)

    ax2 = fig.add_subplot(gs_a[2, 0])
    _style_track_axis(ax2, is_bottom=False)
    ax2.fill_between(xr, 0.0, w_true, color=C_SILH_FILL, alpha=0.60, zorder=2)
    ax2.plot(xr, w_true, color=C_SILH_LINE, lw=0.80, ls="-", zorder=3)
    ax2.fill_between(xr, 0.0, w_mcr, color=OI_VERMILION, alpha=0.14, zorder=4)
    ax2.fill_between(
        xr, 0.0, w_mcr, where=(xr >= 0.055) & (xr <= 0.225),
        color=OI_VERMILION, alpha=0.28, zorder=5,
    )
    ax2.plot(xr, w_mcr, color=OI_VERMILION, lw=1.25, ls="-", zorder=6)
    ax2.text(0.982, 0.88, r"MCR-ALS ($\beta = 0$)", transform=ax2.transAxes,
             ha="right", va="top", fontsize=8.0, fontweight="bold", color=INK)

    ax3 = fig.add_subplot(gs_a[3, 0])
    _style_track_axis(ax3, is_bottom=True)
    ax3.fill_between(xr, 0.0, w_true, color=C_SILH_FILL, alpha=0.60, zorder=2)
    ax3.plot(xr, w_true, color=C_SILH_LINE, lw=0.80, ls="-", zorder=3)
    ax3.fill_between(xr, 0.0, w_b1, color=OI_BLUE, alpha=0.16, zorder=4)
    ax3.plot(xr, w_b1, color=OI_BLUE, lw=1.25, ls="-", zorder=5)
    ax3.text(0.982, 0.88, r"CalGEP ($\beta = 1$)", transform=ax3.transAxes,
             ha="right", va="top", fontsize=8.0, fontweight="bold", color=INK)
    ax3.set_xlabel("Spectral channel")

    # Single shared Y-axis title centered cleanly across the 4-track stack
    fig.text(0.024, 0.498, "Unit-norm spectral loading", rotation=90,
             ha="center", va="center", fontsize=9.0, color=INK)

    # ------------------------------------------------------------------
    # Panel b: Square concentration parity plot (all 300 samples, zero grid)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_b[0, 0])
    style_open_axes(ax_b, grid_axis=None)

    inact_rows = [r for r in par_rows if int(r["is_active"]) == 0]
    act_rows = [r for r in par_rows if int(r["is_active"]) == 1]

    c_in_true = _col(inact_rows, "C1_true")
    c_in_cal = _col(inact_rows, "C1_calgep_b1")

    c_true = _col(act_rows, "C1_true")
    c_nnls = _col(act_rows, "C1_nnls")
    c_mcr = _col(act_rows, "C1_mcr")
    c_cal = _col(act_rows, "C1_calgep_b1")

    lim = 4.30
    ax_b.plot([0.0, lim], [0.0, lim], color=INK, lw=0.85, ls="--", zorder=2)
    ax_b.text(1.18, 1.30, r"$y = x$", ha="center", va="bottom", fontsize=8.0, color=INK, rotation=45)

    ax_b.scatter(
        c_in_true, c_in_cal,
        s=13, marker="o", color=QUIET_CELL, alpha=0.82,
        edgecolors="#B8C2CE", linewidths=0.25, zorder=1,
        label="Unperturbed (n = 205)",
    )
    ax_b.scatter(
        c_true, c_nnls,
        s=18, marker="s", color=C_NNLS, alpha=0.76,
        edgecolors="white", linewidths=0.35, zorder=3,
        label="Closed-NNLS",
    )
    ax_b.scatter(
        c_true, c_mcr,
        s=22, marker="^", color=OI_VERMILION, alpha=0.80,
        edgecolors="white", linewidths=0.35, zorder=4,
        label=r"MCR-ALS ($\beta = 0$)",
    )
    ax_b.scatter(
        c_true, c_cal,
        s=22, marker="o", color=OI_BLUE, alpha=0.88,
        edgecolors="white", linewidths=0.35, zorder=5,
        label=r"CalGEP ($\beta = 1$)",
    )

    ax_b.set_xlim(0.0, lim)
    ax_b.set_ylim(0.0, lim)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xticks([0, 1, 2, 3, 4])
    ax_b.set_yticks([0, 1, 2, 3, 4])
    ax_b.set_xlabel(r"True reference concentration $C_1^*$")
    ax_b.set_ylabel(r"Estimated concentration $\hat{C}_1$")
    ax_b.set_title("Reference concentration parity", pad=15.0)
    ax_b.legend(
        loc="upper left", frameon=False, fontsize=8.0,
        handletextpad=0.30, labelspacing=0.30, borderaxespad=0.40,
    )
    panel_tag(ax_b, "b", dx=-0.22, dy=1.060)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
