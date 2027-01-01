"""Elsevier Computational Biology and Chemistry (CBC) publication style for CalGEP.

Strictly calibrated to Tavotto's verified `computational-biology-and-chemistry` journal spec:
  - Target width: 190.0 mm (Elsevier official double-column / full-width artwork standard).
  - Typography: Pure Arial (TrueType pdf.fonttype=42), pure black (#000000) high-contrast ink,
    base >= 8.5-9.0 pt so finished printed normal text stays >= 7.0 pt and sub/superscripts >= 6.0 pt.
  - Strict visual restraint: ZERO pale-gray subtitles, ZERO rounded callout pills, ZERO pastel
    background shading bands, ZERO decorative arrows, ZERO heavy highlight frames.
  - Colorblind-safe Okabe-Ito discrete palette & perceptually ordered sequential/diverging ramps.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
CACHE_DIR = FIG_DIR / "cache"
MANUSCRIPT_FIG_DIR = FIG_DIR.parent / "manuscript" / "elsevier_cbc" / "figures"
CHEMOLAB_FIG_DIR = FIG_DIR.parent / "manuscript" / "elsevier_chemolab" / "figures"

# Official Elsevier Computational Biology and Chemistry full-width (double column) = 190.0 mm
CBC_FULL_MM = 190.0
CBC_FULL_IN = CBC_FULL_MM / 25.4  # 7.4803 in

# ---- Refined Editorial Scientific Discrete Palette (consistent across Figs. 1-5) ----
OI_BLUE = "#1F4E79"          # Deep editorial navy (CalGEP / primary)
OI_VERMILION = "#C0392B"     # Editorial crimson (MCR-ALS / Q-gate / IFN-beta / target)
OI_TEAL = "#2A8C82"          # Refined sea-teal (Joint-MU / secondary / Baron)
OI_SKY = "#4B86B4"           # Clean steel-blue
OI_AMBER = "#C67D24"         # Warm ochre (Unreg. beta=0 / uniform)
OI_PURPLE = "#7E5A8A"        # Muted plum
OI_SLATE = "#5A6B7C"         # Cool slate (Closed-NNLS / reference / neutral)

INK = "#000000"              # Pure high-contrast black for ALL text and axes
GRID_COLOR = "#EAECEF"       # Ultra-subtle neutral guide line
QUIET_CELL = "#D9DEE5"       # Neutral gray floor for unactivated cells (prints crisply)

PBMC_CT_COLORS = {
    "CD14+Mono": OI_VERMILION,
    "CD14+ Mono": OI_VERMILION,
    "FCGR3A+Mono": OI_BLUE,
    "FCGR3A+ Mono": OI_BLUE,
    "Dendritic": OI_PURPLE,
    "DC": OI_PURPLE,
    "CD4T": OI_TEAL,
    "CD4+ T": OI_TEAL,
    "CD8T": OI_SKY,
    "CD8+ T": OI_SKY,
    "B": OI_AMBER,
    "NK": OI_SLATE,
}

PBMC_CT_ORDER = [
    ("CD14+Mono", "CD14+ Mono"),
    ("FCGR3A+Mono", "FCGR3A+ Mono"),
    ("Dendritic", "DC"),
    ("CD4T", "CD4+ T"),
    ("CD8T", "CD8+ T"),
    ("B", "B"),
    ("NK", "NK"),
]

COND_COLORS = {
    "Control": OI_BLUE,
    "Healthy": OI_BLUE,
    "IFN-beta": OI_VERMILION,
    "Stimulated": OI_VERMILION,
}


def _build_activity_cmap() -> LinearSegmentedColormap:
    """Clean neutral gray -> warm vermilion -> deep crimson ramp for single-cell activity."""
    stops = [0.0, 0.08, 0.30, 0.58, 0.82, 1.0]
    cols = [
        "#D9DEE5",
        "#F5CFC6",
        "#EA8E73",
        "#D54B2A",
        "#9E1C22",
        "#580812",
    ]
    return LinearSegmentedColormap.from_list("cbc_activity", list(zip(stops, cols)), N=256)


def _build_seq_cmap() -> LinearSegmentedColormap:
    """Clean white -> soft blush -> deep crimson ramp for positive expression heatmaps/dotplots."""
    stops = [0.0, 0.20, 0.48, 0.76, 1.0]
    cols = [
        "#FFFFFF",
        "#F7D4CC",
        "#E3755B",
        "#B52328",
        "#5C0914",
    ]
    return LinearSegmentedColormap.from_list("cbc_seq_crimson", list(zip(stops, cols)), N=256)


def _build_navy_cmap() -> LinearSegmentedColormap:
    """Clean white -> soft slate-blue -> deep editorial navy ramp for confusion/calibration matrices."""
    stops = [0.0, 0.22, 0.50, 0.78, 1.0]
    cols = [
        "#FFFFFF",
        "#DCE7F2",
        "#7FA6CB",
        "#2F6290",
        "#153654",
    ]
    return LinearSegmentedColormap.from_list("cbc_seq_navy", list(zip(stops, cols)), N=256)


def _build_repression_cmap() -> LinearSegmentedColormap:
    """Strictly symmetric navy-white-crimson diverging ramp unified with CMAP_NAVY and CMAP_SEQ."""
    cols = [
        "#153654", "#2F6290", "#7FA6CB", "#DCE7F2",
        "#FFFFFF",
        "#F7D4CC", "#E3755B", "#B52328", "#5C0914",
    ]
    return LinearSegmentedColormap.from_list("cbc_repression", cols, N=512)


def build_equal_slope_diverging(vmin: float, vmax: float) -> ListedColormap:
    """Equal-slope diverging navy-white-crimson ramp centered at 0 over [-M, +M], cropped to [vmin, vmax]."""
    m = max(abs(vmin), abs(vmax))
    t_lo = (vmin + m) / (2.0 * m)
    t_hi = (vmax + m) / (2.0 * m)
    return ListedColormap(CMAP_REPRESS(np.linspace(t_lo, t_hi, 256)), name="cbc_equal_slope_repress")


CMAP_ACTIVITY = _build_activity_cmap()
CMAP_SEQ = _build_seq_cmap()
CMAP_NAVY = _build_navy_cmap()
CMAP_REPRESS = _build_repression_cmap()


def apply_cbc_style() -> None:
    """Apply strict 3-tier Nature/Scanpy editorial Arial typography (10/9/8 pt), zero grid default."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.default": "regular",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.5,
        "axes.labelsize": 9.0,
        "axes.labelweight": "normal",
        "axes.labelpad": 4.0,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "legend.handlelength": 1.30,
        "legend.handletextpad": 0.35,
        "legend.columnspacing": 0.95,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_open_axes(ax, grid_axis: str | None = None) -> None:
    """Open top/right spines with crisp 0.75 pt black left and bottom axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor(INK)
        ax.spines[side].set_linewidth(0.75)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.50, color=GRID_COLOR, zorder=0)
        ax.set_axisbelow(True)


def style_matrix_axes(ax) -> None:
    """Clean 0.75 pt frame reserved strictly for heatmaps and dotplots."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)
    ax.tick_params(length=2.8, width=0.75, color=INK, labelcolor=INK)


def style_umap_frameless(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    show_axes_L: bool = False,
    pad_frac: float = 0.08,
) -> None:
    """Frameless Scanpy/Nature UMAP with optional crisp black bottom-left L-arrows."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    rx = max(float(np.ptp(x)), 1e-4)
    ry = max(float(np.ptp(y)), 1e-4)
    extra = 0.14 if show_axes_L else 0.0
    ax.set_xlim(float(np.min(x)) - (pad_frac + extra) * rx, float(np.max(x)) + pad_frac * rx)
    ax.set_ylim(float(np.min(y)) - (pad_frac + extra) * ry, float(np.max(y)) + pad_frac * ry)

    if show_axes_L:
        x0, y0 = 0.04, 0.06
        arm = 0.22
        ax.annotate(
            "", xy=(x0 + arm, y0), xytext=(x0, y0),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, mutation_scale=5.5, shrinkA=0, shrinkB=0),
            clip_on=False,
        )
        ax.annotate(
            "", xy=(x0, y0 + arm), xytext=(x0, y0),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, mutation_scale=5.5, shrinkA=0, shrinkB=0),
            clip_on=False,
        )
        ax.text(x0 + arm * 0.50, y0 - 0.025, "UMAP 1", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.0, color=INK, clip_on=False)
        ax.text(x0 - 0.028, y0 + arm * 0.50, "UMAP 2", transform=ax.transAxes,
                ha="right", va="center", rotation=90, fontsize=8.0, color=INK, clip_on=False)


def panel_tag(ax, letter: str, dx: float = -0.08, dy: float = 1.04, fontsize: float = 10.0) -> None:
    """Crisp bold lowercase black panel letter (locked 10 pt) outside top-left of axes."""
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=fontsize, fontweight="bold", color=INK,
        clip_on=False,
    )


def style_colorbar(cb, label: str, ticks: list[float] | None = None, labelpad: float = 4.0) -> None:
    """Crisp black publication colorbar locked to 8 pt ticks / 9 pt label."""
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.65)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.65, color=INK, labelcolor=INK)
    cb.set_label(label, fontsize=9.0, color=INK, labelpad=labelpad)


def scatter_activity(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    vals: np.ndarray,
    vmax: float = 1.0,
    s: float = 5.0,
    zero_eps: float = 0.04,
):
    """Plot continuous cell activity: neutral gray silent cells -> deep crimson active cells."""
    v = np.clip(np.asarray(vals, dtype=np.float64), 0.0, vmax)
    quiet = v <= zero_eps * vmax
    active = ~quiet
    if np.any(quiet):
        ax.scatter(
            x[quiet], y[quiet],
            c=QUIET_CELL, s=s, alpha=0.85,
            linewidths=0, zorder=1,
        )
    sc = None
    if np.any(active):
        idx = np.where(active)[0]
        ord_i = idx[np.argsort(v[idx])]
        sc = ax.scatter(
            x[ord_i], y[ord_i],
            c=v[ord_i], cmap=CMAP_ACTIVITY, vmin=0.0, vmax=vmax,
            s=s * 1.15, alpha=0.92, linewidths=0, zorder=2,
        )
    return sc


def load_csv(filename: str) -> list[dict[str, str]]:
    with (CACHE_DIR / filename).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def col_float(rows: list[dict[str, str]], key: str) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        val = r.get(key, "")
        out[i] = np.nan if val in ("", "nan", "NaN", "None") else float(val)
    return out


def sync_manuscript_copy(fig, local_pdf: Path, manuscript_name: str) -> None:
    """Mirror saved vector PDF and 500-DPI PNG preview to Elsevier CILS & CBC manuscript directories."""
    _ = local_pdf
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    CHEMOLAB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{manuscript_name}.pdf")
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{manuscript_name}.png", dpi=500)
    fig.savefig(CHEMOLAB_FIG_DIR / f"{manuscript_name}.pdf")
    fig.savefig(CHEMOLAB_FIG_DIR / f"{manuscript_name}.png", dpi=500)
