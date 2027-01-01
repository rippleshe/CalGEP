"""Fig. 1 (CILS & CBC): Overlapping-spectra unmixing and reference concentration parity (K=3, G=512).

Clean 2-panel chemometric architecture (190 mm double-column, pure-black Arial typography):
  a. Four vertically stacked pure spectral tracks sharing ONE spectral-channel axis (zero repeated
     y-axes, zero in-peak text clutter): frozen reference library H1-H3, true interferent W1*,
     blind-OPA Fixed-H MCR-ALS (beta=0, stealing H1's selective anchor peak), and blind-OPA CalGEP
     (beta=1, zero anchor bleed).
  b. Strictly square (aspect=1) reference concentration parity plot (Estimated C1 vs. True C1*
     with y = x diagonal) across active perturbed samples (n = 95) from the identical seed-0 run:
     Closed-NNLS sits above y = x (coordinate leakage), Fixed-H MCR-ALS sinks below y = x
     (anchor theft), and CalGEP (beta=1) tracks the identity diagonal.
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
    OI_SLATE,
    OI_VERMILION,
    apply_cbc_style,
    load_csv,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)

FIG_DIR = Path(__file__).resolve().parent
OUT_LOCAL_PDF = FIG_DIR / "Fig1_spectra_chemometrics.pdf"

C_CHARCOAL = "#1A202C"
C_REF1 = "#4A5B6C"
C_REF2 = "#7D8E9F"
C_REF3 = "#A0AEBC"
C_GHOST = "#BCC7D4"
C_FILL_TRUE = "#E5EBF1"


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array(
        [float(r[key]) if r.get(key, "") not in ("", "nan", "NaN", "None") else np.nan for r in rows],
        dtype=np.float64,
    )


def main() -> None:
    apply_cbc_style()

    prof_rows = load_csv("fig1_spectra_profiles.csv")
    res_rows = load_csv("fig1_spectra_resolved.csv")
    par_rows = load_csv("fig1_spectra_c_parity.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.68))

    gs_a = gridspec.GridSpec(1, 1, left=0.165, right=0.560, top=0.870, bottom=0.155)
    gs_b = gridspec.GridSpec(1, 1, left=0.635, right=0.985, top=0.870, bottom=0.155)

    # ------------------------------------------------------------------
    # Panel a: Four vertically stacked spectral tracks on ONE shared axis
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_a[0, 0])
    x = _col(prof_rows, "x_axis")
    h1 = _col(prof_rows, "H1_exact")
    h2 = _col(prof_rows, "H2_exact")
    h3 = _col(prof_rows, "H3_exact")

    xr = _col(res_rows, "x_axis")
    w_true = _col(res_rows, "W1_true")
    w_mcr = _col(res_rows, "W1_mcr_blind_opa")
    w_b1 = _col(res_rows, "W1_calgep_b1_opa")

    # Normalize each track height cleanly onto [0, 0.78] so stacked tracks never touch
    scale = 0.78 / max(float(np.max(w_b1)), float(np.max(w_true)), 0.16)
    offsets = [3.0, 2.0, 1.0, 0.0]

    # Ultra-subtle vertical hairlines aligning H1's selective anchor zone across all 4 tracks
    for xv in (0.055, 0.225):
        ax_a.axvline(xv, color="#CBD5E1", lw=0.65, ls=":", zorder=0)
    ax_a.text(0.140, 3.88, r"$H_1$ anchor", ha="center", va="bottom", fontsize=7.6, color=INK)

    # Thin horizontal baseline for each track
    for y0 in offsets:
        ax_a.axhline(y0, color="#DCE3EB", lw=0.60, zorder=1)

    # Track 4 (top): Frozen reference spectra H1, H2, H3
    y_ref = offsets[0]
    ax_a.fill_between(x, y_ref, y_ref + scale * h1, color=C_REF1, alpha=0.14, zorder=2)
    ax_a.plot(x, y_ref + scale * h1, color=C_REF1, lw=1.15, ls="-", zorder=3)
    ax_a.plot(x, y_ref + scale * h2, color=C_REF2, lw=1.00, ls="--", zorder=3)
    ax_a.plot(x, y_ref + scale * h3, color=C_REF3, lw=1.00, ls=":", zorder=3)
    ax_a.text(0.140, y_ref + scale * float(np.max(h1)) + 0.05, r"$H_1$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax_a.text(0.280, y_ref + scale * float(np.max(h2)) + 0.05, r"$H_2$", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax_a.text(0.860, y_ref + scale * float(np.max(h3)) + 0.05, r"$H_3$", ha="center", va="bottom", fontsize=7.5, color=INK)

    # Track 3: True unknown interferent W1*
    y_tru = offsets[1]
    ax_a.fill_between(xr, y_tru, y_tru + scale * w_true, color=C_FILL_TRUE, alpha=0.95, zorder=2)
    ax_a.plot(xr, y_tru + scale * w_true, color=C_CHARCOAL, lw=1.35, ls="-", zorder=3)

    # Track 2: Fixed-H MCR-ALS (beta = 0, blind OPA) showing stolen H1 anchor peak
    y_mcr = offsets[2]
    ax_a.plot(xr, y_mcr + scale * w_true, color=C_GHOST, lw=0.90, ls="-", zorder=2)
    ax_a.fill_between(
        xr, y_mcr, y_mcr + scale * w_mcr,
        where=(xr >= 0.04) & (xr <= 0.24),
        color=OI_VERMILION, alpha=0.22, zorder=3,
    )
    ax_a.plot(xr, y_mcr + scale * w_mcr, color=OI_VERMILION, lw=1.35, ls="--", zorder=4)

    # Track 1 (bottom): CalGEP (beta = 1, blind OPA) showing zero anchor bleed
    y_cal = offsets[3]
    ax_a.plot(xr, y_cal + scale * w_true, color=C_GHOST, lw=0.90, ls="-", zorder=2)
    ax_a.plot(xr, y_cal + scale * w_b1, color=OI_BLUE, lw=1.40, ls="-", zorder=4)

    # Clean spines: bottom axis + minimal left spine without redundant numeric y-ticks
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_visible(False)
    ax_a.spines["bottom"].set_visible(True)
    ax_a.spines["bottom"].set_edgecolor(INK)
    ax_a.spines["bottom"].set_linewidth(0.75)

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.08, 4.02)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax_a.set_yticks([o + 0.30 for o in offsets])
    ax_a.set_yticklabels([
        r"Reference $H_1$–$H_3$",
        r"True $W_1^*$",
        r"MCR-ALS ($\beta = 0$)",
        r"CalGEP ($\beta = 1$)",
    ], fontsize=8.1)
    ax_a.tick_params(axis="y", length=0, pad=5.0)
    ax_a.set_xlabel("Spectral channel")
    ax_a.set_title("Stacked pure and resolved spectra")
    panel_tag(ax_a, "a", dx=-0.38, dy=1.055)

    # ------------------------------------------------------------------
    # Panel b: Square concentration parity plot (Estimated C1 vs. True C1*)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_b[0, 0])
    style_open_axes(ax_b, grid_axis="both")

    act_rows = [r for r in par_rows if int(r["is_active"]) == 1]
    c_true = _col(act_rows, "C1_true")
    c_nnls = _col(act_rows, "C1_nnls")
    c_mcr = _col(act_rows, "C1_mcr")
    c_cal = _col(act_rows, "C1_calgep_b1")

    lim = 4.30
    ax_b.plot([0.0, lim], [0.0, lim], color=INK, lw=0.85, ls="--", zorder=2)
    ax_b.text(0.88, 1.02, r"$y = x$", ha="center", va="bottom", fontsize=7.6, color=INK, rotation=45)

    ax_b.scatter(
        c_true, c_nnls,
        s=17, marker="s", color="#7B8B9C", alpha=0.72,
        edgecolors="white", linewidths=0.35, zorder=3,
        label="Closed-NNLS",
    )
    ax_b.scatter(
        c_true, c_mcr,
        s=22, marker="^", color=OI_VERMILION, alpha=0.78,
        edgecolors="white", linewidths=0.35, zorder=4,
        label=r"MCR-ALS ($\beta = 0$)",
    )
    ax_b.scatter(
        c_true, c_cal,
        s=22, marker="o", color=OI_BLUE, alpha=0.86,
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
    ax_b.set_title("Active-sample concentration parity")
    ax_b.legend(
        loc="upper left", frameon=False, fontsize=7.8,
        handletextpad=0.30, labelspacing=0.32, borderaxespad=0.45,
    )
    panel_tag(ax_b, "b", dx=-0.22, dy=1.055)

    fig.savefig(OUT_LOCAL_PDF)
    sync_manuscript_copy(fig, OUT_LOCAL_PDF, "Fig1")
    plt.close(fig)
    print(f"Saved {OUT_LOCAL_PDF} + synced CILS & CBC Fig1")


if __name__ == "__main__":
    main()
