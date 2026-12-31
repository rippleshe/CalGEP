"""Generate the editable Nature-style Draw.io source (Fig1_architecture.drawio) and vector PDF/PNG.

Visual philosophy:
  - Ultra-minimal text: zero panel titles, zero 'Stage 1/2/3' headers, zero sentence boxes.
  - Pure visual storytelling via miniature patterned scRNA-seq heatmaps, organic cell-cluster
    dot clouds, exact 2D orthogonal vector geometry, smooth null density + singular-value
    spectrum, and diverging signed gene-program bars.
  - Harmonious low-saturation editorial palette (Steel Blue, Terracotta Coral, Mineral Sage,
    Graphite Slate) on pure white (#FFFFFF), matching 190.0 mm Elsevier CBC double-column print.
  - 100% natively editable Draw.io mxCell vector primitives.
"""

from __future__ import annotations

import html as html_lib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pymupdf
from playwright.sync_api import sync_playwright

FIG_DIR = Path(__file__).resolve().parent
DRAWIO_PATH = FIG_DIR / "Fig1_architecture.drawio"
LOCAL_PDF = FIG_DIR / "Fig1_architecture.pdf"
MANUSCRIPT_FIG_DIR = FIG_DIR.parent / "manuscript" / "elsevier_cbc" / "figures"
CHEMOLAB_FIG_DIR = FIG_DIR.parent / "manuscript" / "elsevier_chemolab" / "figures"

# Canvas: 1080 x 580 px -> 190.0 mm x 102.04 mm (crisp 1.86:1 editorial aspect)
CANVAS_W = 1080
CANVAS_H = 580
PRINT_W_MM = 190.0
PRINT_H_MM = PRINT_W_MM * CANVAS_H / CANVAS_W

# ---- Sophisticated Muted Editorial Palette (Nature Methods / Nordic) ----
WHITE = "#FFFFFF"
INK = "#1E293B"         # Rich editorial charcoal ink
SLATE = "#64748B"       # Secondary axis / muted stroke
HAIRLINE = "#CBD5E1"    # Subtle divider / delicate frame
MIST = "#F1F5F9"        # Soft null zone shading

# Steel Blue family (Reference Y, Frozen H, mu, negative loadings)
BLUE_DARK = "#2B547E"
BLUE_MID = "#4B7AA8"
BLUE_SOFT = "#89AECB"
BLUE_PALE = "#C8DCEF"
BLUE_WASH = "#EAF1F8"
BLUE_RAMP = [BLUE_WASH, BLUE_PALE, BLUE_SOFT, BLUE_MID, BLUE_DARK]

# Terracotta Coral family (Novel U, W, leakage rho, active spikes, positive loadings)
CORAL_DARK = "#B84B28"
CORAL_MID = "#D1633E"
CORAL_SOFT = "#E59578"
CORAL_PALE = "#F5CBB9"
CORAL_WASH = "#FBF0EB"
CORAL_RAMP = [CORAL_WASH, CORAL_PALE, CORAL_SOFT, CORAL_MID, CORAL_DARK]

# Mineral Sage Teal family (Repaired C, Silent Null L_hat = 0)
SAGE_DARK = "#237360"
SAGE_MID = "#37937E"
SAGE_SOFT = "#78BCA9"
SAGE_PALE = "#BEE2D7"
SAGE_WASH = "#EAF6F2"
SAGE_RAMP = [SAGE_WASH, SAGE_PALE, SAGE_SOFT, SAGE_MID, SAGE_DARK]

# Neutral Slate ramp (Query / Residual floor)
NEUT_RAMP = ["#F8FAFC", "#E2E8F0", "#CBD5E1", "#94A3B8", "#64748B"]

L_HAT = (
    '<span style="position:relative;display:inline-block;padding-top:2px;">'
    '<i>L</i><span style="position:absolute;top:-3px;left:1px;'
    'font-size:11px;font-weight:bold;line-height:1;">^</span></span>'
)


class DrawioBuilder:
    """Clean builder for 100% natively editable Draw.io XML artwork."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._cells: list[str] = [
            '        <mxCell id="0"/>',
            '        <mxCell id="1" parent="0"/>',
        ]
        self._next_id = 2

    def _alloc(self) -> str:
        cid = f"c{self._next_id}"
        self._next_id += 1
        return cid

    @staticmethod
    def _esc(text: str) -> str:
        return html_lib.escape(text, quote=True)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str = "",
        *,
        fill: str = WHITE,
        stroke: str = "none",
        stroke_w: float = 1.0,
        opacity: int = 100,
        rounded: bool = False,
        arc_size: int = 16,
        font_size: float = 15,
        font_color: str = INK,
        bold: bool = False,
        dashed: bool = False,
        dash_pattern: str = "4 3",
    ) -> str:
        cid = self._alloc()
        parts = [
            f"rounded={1 if rounded else 0}",
            "whiteSpace=wrap",
            "html=1",
            f"fillColor={fill}",
            f"strokeColor={stroke}",
            f"strokeWidth={stroke_w}",
            "fontFamily=Arial",
            f"fontSize={font_size}",
            f"fontColor={font_color}",
        ]
        if opacity < 100:
            parts.append(f"opacity={opacity}")
        if rounded:
            parts.append(f"arcSize={arc_size}")
        if bold:
            parts.append("fontStyle=1")
        if dashed:
            parts.append("dashed=1")
            parts.append(f"dashPattern={dash_pattern}")
        style = ";".join(parts) + ";"
        self._cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(label)}" '
            f'style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cid

    def text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        *,
        font_size: float = 15,
        font_color: str = INK,
        bold: bool = False,
        align: str = "center",
        valign: str = "middle",
        rotation: float = 0,
    ) -> str:
        cid = self._alloc()
        parts = [
            "text",
            "html=1",
            "strokeColor=none",
            "fillColor=none",
            "whiteSpace=wrap",
            "fontFamily=Arial",
            f"fontSize={font_size}",
            f"fontColor={font_color}",
            f"align={align}",
            f"verticalAlign={valign}",
            "spacing=0",
        ]
        if bold:
            parts.append("fontStyle=1")
        if rotation:
            parts.append(f"rotation={rotation}")
        style = ";".join(parts) + ";"
        self._cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(label)}" '
            f'style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cid

    def dot(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str = INK,
        stroke: str = "none",
        stroke_w: float = 0.0,
        opacity: int = 100,
    ) -> str:
        cid = self._alloc()
        parts = [
            "ellipse",
            "whiteSpace=wrap",
            "html=1",
            "aspect=fixed",
            f"fillColor={fill}",
            f"strokeColor={stroke}",
            f"strokeWidth={stroke_w}",
        ]
        if opacity < 100:
            parts.append(f"opacity={opacity}")
        style = ";".join(parts) + ";"
        self._cells.append(
            f'        <mxCell id="{cid}" value="" style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cid

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = INK,
        stroke_w: float = 1.4,
        end_arrow: str = "none",
        start_arrow: str = "none",
        end_size: float = 5.5,
        start_size: float = 5.5,
        dashed: bool = False,
        dash_pattern: str = "4 3",
        curved: bool = False,
        opacity: int = 100,
        waypoints: list[tuple[float, float]] | None = None,
    ) -> str:
        cid = self._alloc()
        parts = [
            f"endArrow={end_arrow}",
            f"startArrow={start_arrow}",
            "html=1",
            f"strokeColor={stroke}",
            f"strokeWidth={stroke_w}",
            f"endSize={end_size}",
            f"startSize={start_size}",
            "rounded=0",
        ]
        if end_arrow != "none":
            parts.append("endFill=1")
        if start_arrow != "none":
            parts.append("startFill=1")
        if dashed:
            parts.append("dashed=1")
            parts.append(f"dashPattern={dash_pattern}")
        if curved:
            parts.append("curved=1")
        if opacity < 100:
            parts.append(f"opacity={opacity}")
        style = ";".join(parts) + ";"
        pts_xml = ""
        if waypoints:
            pts = "".join(f'<mxPoint x="{px:.1f}" y="{py:.1f}"/>' for px, py in waypoints)
            pts_xml = f'\n            <Array as="points">{pts}</Array>'
        self._cells.append(
            f'        <mxCell id="{cid}" value="" style="{style}" edge="1" parent="1">\n'
            f'          <mxGeometry relative="1" as="geometry">\n'
            f'            <mxPoint x="{x1:.1f}" y="{y1:.1f}" as="sourcePoint"/>\n'
            f'            <mxPoint x="{x2:.1f}" y="{y2:.1f}" as="targetPoint"/>'
            f"{pts_xml}\n"
            f"          </mxGeometry>\n"
            f"        </mxCell>"
        )
        return cid

    def heatmap(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rows: int,
        cols: int,
        colors: list[list[str]],
        *,
        border: str = "#475569",
        border_w: float = 1.0,
        seam: str = WHITE,
    ) -> None:
        """Draw a crisp patterned scRNA-seq heatmap tile matrix."""
        cw = w / cols
        ch = h / rows
        for r in range(rows):
            for c in range(cols):
                self.rect(
                    x + c * cw, y + r * ch, cw, ch,
                    fill=colors[r][c], stroke=seam, stroke_w=0.65,
                )
        # Clean hairline outer frame
        self.rect(x, y, w, h, fill="none", stroke=border, stroke_w=border_w)

    def lock_badge(self, cx: float, cy: float, scale: float = 1.0) -> None:
        """Draw a sleek minimal padlock centered near (cx, cy)."""
        w = 13 * scale
        h = 10 * scale
        x = cx - w / 2
        y = cy - h / 2 + 2.5 * scale
        # Subtle white circular halo for clean contrast on heatmap corner
        self.dot(cx, cy, 10.5 * scale, fill=WHITE, stroke=BLUE_DARK, stroke_w=0.9)
        # Shackle
        self.line(
            x + 2.6 * scale, y + 0.5 * scale,
            x + w - 2.6 * scale, y + 0.5 * scale,
            stroke=BLUE_DARK, stroke_w=1.5 * scale, curved=True,
            waypoints=[(x + 2.6 * scale, y - 5.2 * scale), (x + w - 2.6 * scale, y - 5.2 * scale)],
        )
        # Body
        self.rect(x, y, w, h, fill=BLUE_DARK, stroke=BLUE_DARK, stroke_w=0.6, rounded=True, arc_size=18)
        # Keyhole dot
        self.dot(cx, y + h * 0.52, 1.5 * scale, fill=WHITE)

    def cell_cloud(
        self,
        cx: float,
        cy: float,
        n: int,
        rx: float,
        ry: float,
        palette: list[str],
        seed: int,
        dot_r: float = 2.6,
        opacity: int = 88,
    ) -> None:
        """Draw an organic single-cell cluster cloud using deterministic Gaussian points."""
        rng = np.random.default_rng(seed)
        angles = rng.uniform(0, 2 * math.pi, size=n)
        radii = np.sqrt(rng.uniform(0.02, 1.0, size=n)) * 0.92
        xs = cx + radii * rx * np.cos(angles)
        ys = cy + radii * ry * np.sin(angles)
        for i in range(n):
            col = palette[int(rng.integers(0, len(palette)))]
            self.dot(float(xs[i]), float(ys[i]), dot_r, fill=col, opacity=opacity)

    def bell_density(
        self,
        x0: float,
        y0: float,
        w: float,
        h: float,
        *,
        mu_frac: float = 0.44,
        sigma_frac: float = 0.16,
        cutoff_frac: float = 0.72,
    ) -> None:
        """Draw a smooth translucent ice-blue Gaussian null density curve with terracotta cutoff."""
        n_slices = 28
        dx = w / n_slices
        pts: list[tuple[float, float]] = []
        for i in range(n_slices + 1):
            t = i / n_slices
            val = math.exp(-0.5 * ((t - mu_frac) / sigma_frac) ** 2)
            px = x0 + t * w
            py = y0 + h - val * (h * 0.88)
            pts.append((px, py))
            if i < n_slices:
                t_mid = (i + 0.5) / n_slices
                v_mid = math.exp(-0.5 * ((t_mid - mu_frac) / sigma_frac) ** 2)
                sh = v_mid * (h * 0.88)
                if sh > 0.8:
                    fill_col = BLUE_WASH if t_mid < cutoff_frac else CORAL_WASH
                    self.rect(
                        x0 + i * dx, y0 + h - sh, dx + 0.4, sh,
                        fill=fill_col, stroke="none", stroke_w=0, opacity=92,
                    )
        # Smooth outline via curve segments
        self.line(
            pts[0][0], pts[0][1], pts[-1][0], pts[-1][1],
            stroke=BLUE_MID, stroke_w=1.8, curved=True,
            waypoints=pts[2:-2:3],
        )
        # Clean baseline axis
        self.line(x0 - 2, y0 + h, x0 + w + 4, y0 + h, stroke=SLATE, stroke_w=1.1)
        # Vertical dashed cutoff tau_alpha
        cx = x0 + cutoff_frac * w
        self.line(cx, y0 + 2, cx, y0 + h, stroke=CORAL_DARK, stroke_w=1.5, dashed=True, dash_pattern="3 2")
        self.text(cx + 3, y0 - 4, 26, 20, "<b>τ<sub>α</sub></b>",
                  font_size=14, font_color=CORAL_DARK, align="left")

    def to_xml(self) -> str:
        body = "\n".join(self._cells)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" agent="CalGEP-Builder" version="24.7.0">\n'
            '  <diagram id="calgep-fig1" name="CalGEP Figure 1">\n'
            f'    <mxGraphModel dx="{self.width}" dy="{self.height}" grid="1" gridSize="10" '
            f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
            f'pageWidth="{self.width}" pageHeight="{self.height}" background="{WHITE}">\n'
            "      <root>\n"
            f"{body}\n"
            "      </root>\n"
            "    </mxGraphModel>\n"
            "  </diagram>\n"
            "</mxfile>\n"
        )


def _sample_heatmap(rows: int, cols: int, ramp: list[str], seed: int, sparse_frac: float = 0.0) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    grid: list[list[str]] = []
    for r in range(rows):
        row_cols: list[str] = []
        for c in range(cols):
            if sparse_frac > 0 and rng.random() < sparse_frac:
                row_cols.append(WHITE)
            else:
                # Subtle structured block-like variation so heatmaps look like gene modules
                base = (math.sin(r * 1.1 + c * 0.7 + seed) + 1.0) * 0.5
                idx = int(np.clip(round((0.55 * base + 0.45 * rng.random()) * (len(ramp) - 1)), 0, len(ramp) - 1))
                row_cols.append(ramp[idx])
        grid.append(row_cols)
    return grid


def _sample_mixed_query(rows: int, cols: int, seed: int) -> list[list[str]]:
    """Mixed query expression matrix: mostly steel-blue reference baseline + coral novel entries."""
    rng = np.random.default_rng(seed)
    grid: list[list[str]] = []
    for r in range(rows):
        row_cols: list[str] = []
        for c in range(cols):
            u = rng.random()
            if u < 0.30:
                row_cols.append(CORAL_RAMP[int(rng.integers(1, 5))])
            elif u < 0.45:
                row_cols.append(NEUT_RAMP[int(rng.integers(0, 2))])
            else:
                row_cols.append(BLUE_RAMP[int(rng.integers(1, 5))])
        grid.append(row_cols)
    return grid


def _sample_sparse_residual(rows: int, cols: int, seed: int) -> list[list[str]]:
    """Sparse centered residual R: clean white/mist floor with crisp coral/blue residual blocks."""
    rng = np.random.default_rng(seed)
    grid: list[list[str]] = []
    for r in range(rows):
        row_cols: list[str] = []
        for c in range(cols):
            u = rng.random()
            if u < 0.62:
                row_cols.append("#F8FAFC")
            elif u < 0.86:
                row_cols.append(CORAL_RAMP[int(rng.integers(2, 5))])
            else:
                row_cols.append(BLUE_PALE)
        grid.append(row_cols)
    return grid


def build_drawio_xml(include_panel_tags: bool = True) -> str:
    d = DrawioBuilder(CANVAS_W, CANVAS_H)

    # Pure white anchor ensuring exact bounding box
    d.rect(0, 0, CANVAS_W, CANVAS_H, fill=WHITE, stroke="none", stroke_w=0)

    # Ultra-delicate vertical hairline separating Panel a (left 35%) and Panel b (right 65%)
    d.line(376, 24, 376, 556, stroke=HAIRLINE, stroke_w=1.1)

    # =========================================================================
    # PANEL a (Left 35%, NO title, NO boxes):
    #   Top: Exact 2D geometric vector decomposition (Theorem 1)
    #   Bottom: Direct visual Closed-NNLS vs. CalGEP single-cell UMAP contrast
    # =========================================================================
    if include_panel_tags:
        d.text(22, 18, 24, 26, "a", font_size=22, bold=True, align="left")

    # --- Top of Panel a: Crisp open 2D vector geometry ---
    ox, oy = 56.0, 266.0
    pc_x = 186.0             # true c*h_1 length = 130
    px, py = 276.0, 90.0     # x = c*h_1 + u*w* (dx_novel = 90, dy_novel = -176)

    # Delicate slate coordinate axes
    d.line(ox, oy, 344, oy, stroke="#94A3B8", stroke_w=1.3, end_arrow="block", end_size=5.0)
    d.line(ox, oy, ox, 54, stroke="#94A3B8", stroke_w=1.3, end_arrow="block", end_size=5.0)
    d.text(32, 50, 22, 22, "<b>⊥</b>", font_size=15, font_color=SLATE, align="right")
    d.text(286, 272, 68, 22, "span(<b>H</b>)", font_size=13.5, font_color=SLATE, align="right")

    # True reference vector c·h1 (steel blue)
    d.line(ox, oy, pc_x, oy, stroke=BLUE_DARK, stroke_w=3.2, end_arrow="block", end_size=6.0)
    d.text(ox, 274, pc_x - ox, 22, "<b>c*·h<sub>1</sub></b>",
           font_size=15, font_color=BLUE_DARK, align="center")

    # Novel shared-gene vector u·w* (terracotta) from tip of c·h1 to x
    d.line(pc_x, oy, px, py, stroke=CORAL_MID, stroke_w=2.8, end_arrow="block", end_size=6.0)
    d.text(146, 162, 68, 24, "<b>u*·w*</b>", font_size=15, font_color=CORAL_DARK, align="right")

    # Observed query cell vector x (editorial charcoal)
    d.line(ox, oy, px, py, stroke=INK, stroke_w=2.2, end_arrow="block", end_size=5.8)
    d.dot(px, py, 3.6, fill=INK)
    d.text(280, 74, 24, 22, "<b>x</b>", font_size=16, font_color=INK, align="left")

    # Perpendicular dashed residual drop
    d.line(px, py + 4, px, oy, stroke=SLATE, stroke_w=1.5, dashed=True, dash_pattern="4 3")
    # Crisp right-angle mark
    d.line(px - 10, oy - 10, px, oy - 10, stroke=SLATE, stroke_w=1.0)
    d.line(px - 10, oy - 10, px - 10, oy, stroke=SLATE, stroke_w=1.0)
    d.text(282, 166, 84, 26, "√(1 − ρ<sup>2</sup>)", font_size=14.5, font_color=INK, align="left")

    # Leaked coordinate highlight along span(H) + sleek bottom bracket
    d.line(pc_x + 2, oy, px, oy, stroke=CORAL_MID, stroke_w=3.2)
    d.line(pc_x + 3, oy + 9, pc_x + 3, oy + 16, stroke=CORAL_DARK, stroke_w=1.2)
    d.line(px, oy + 9, px, oy + 16, stroke=CORAL_DARK, stroke_w=1.2)
    d.line(pc_x + 3, oy + 16, px, oy + 16, stroke=CORAL_DARK, stroke_w=1.2)
    d.text(pc_x, oy + 18, px - pc_x, 22, "<b>ρ</b>", font_size=15.5, font_color=CORAL_DARK, align="center")

    # Subtle horizontal separator inside Panel a
    d.line(34, 322, 352, 322, stroke="#E2E8F0", stroke_w=1.0)

    # --- Bottom of Panel a: Side-by-side mini UMAP contrast (Closed-NNLS vs CalGEP) ---
    # Left mini-UMAP: Closed-NNLS (coral perturbed cells bleeding into blue lineage!)
    u1_x, u1_y, uw, uh = 50.0, 386.0, 128.0, 134.0
    d.text(u1_x, 352, uw, 22, "<b>Closed-NNLS</b>", font_size=14.5, font_color=INK, align="center")
    # Minimal L-axes
    d.line(u1_x, u1_y + uh, u1_x + uw, u1_y + uh, stroke="#94A3B8", stroke_w=1.1)
    d.line(u1_x, u1_y + uh, u1_x, u1_y, stroke="#94A3B8", stroke_w=1.1)
    # Soft pale lineage cluster (top-left)
    d.cell_cloud(u1_x + 44, u1_y + 46, 36, 26, 24, [BLUE_PALE, BLUE_SOFT], seed=11, dot_r=2.4, opacity=78)
    # Primary myeloid lineage cluster (bottom-right)
    d.cell_cloud(u1_x + 86, u1_y + 92, 42, 26, 24, [BLUE_MID, BLUE_DARK, BLUE_SOFT], seed=12, dot_r=2.5, opacity=88)
    # Translucent leakage haze + overlapping coral perturbed cells bleeding directly into blue cluster!
    d.dot(u1_x + 76, u1_y + 78, 22, fill=CORAL_PALE, opacity=45)
    d.cell_cloud(u1_x + 76, u1_y + 78, 30, 20, 18, [CORAL_MID, CORAL_DARK, CORAL_SOFT], seed=13, dot_r=2.5, opacity=82)
    # Tiny curved drift arrow inside Closed-NNLS indicating leakage shift
    d.line(
        u1_x + 56, u1_y + 62, u1_x + 80, u1_y + 84,
        stroke=CORAL_DARK, stroke_w=1.6, end_arrow="block", end_size=4.5, curved=True,
        waypoints=[(u1_x + 74, u1_y + 62)],
    )
    d.text(u1_x, u1_y + uh + 4, uw, 18, "UMAP 1", font_size=12, font_color=SLATE, align="center")
    d.text(u1_x - 30, u1_y + uh * 0.44, 46, 18, "UMAP 2", font_size=12, font_color=SLATE, align="center", rotation=-90)

    # Right mini-UMAP: CalGEP (3 crisp, cleanly separated clusters!)
    u2_x, u2_y = 216.0, 386.0
    d.text(u2_x, 352, uw, 22, "<b>CalGEP</b>", font_size=14.5, font_color=INK, align="center")
    d.line(u2_x, u2_y + uh, u2_x + uw, u2_y + uh, stroke="#94A3B8", stroke_w=1.1)
    d.line(u2_x, u2_y + uh, u2_x, u2_y, stroke="#94A3B8", stroke_w=1.1)
    # Clean blue lineage 1 (top-left)
    d.cell_cloud(u2_x + 36, u2_y + 38, 36, 20, 19, [BLUE_MID, BLUE_DARK, BLUE_SOFT], seed=21, dot_r=2.5, opacity=92)
    # Clean repaired sage lineage 2 (bottom-center)
    d.cell_cloud(u2_x + 58, u2_y + 100, 36, 20, 18, [SAGE_MID, SAGE_DARK, SAGE_SOFT], seed=22, dot_r=2.5, opacity=92)
    # Clean separated coral novel program cluster (mid-right)
    d.cell_cloud(u2_x + 102, u2_y + 64, 34, 19, 19, [CORAL_MID, CORAL_DARK, CORAL_SOFT], seed=23, dot_r=2.5, opacity=92)
    d.text(u2_x, u2_y + uh + 4, uw, 18, "UMAP 1", font_size=12, font_color=SLATE, align="center")

    # =========================================================================
    # PANEL b (Right 65%, FRAMELESS open white editorial canvas):
    #   Top strip: Offline calibration  Y -> H(lock), mu, tau_alpha
    #   Middle spine: Query X -> Residual R -> Spectrum -> L_hat = 0 / L_hat > 0
    #   Bottom-right: X ≈ C·H + U·W (patterned heatmaps + beta arc) -> C & W,W±
    # =========================================================================
    if include_panel_tags:
        d.text(400, 18, 24, 26, "b", font_size=22, bold=True, align="left")

    # --- Top Strip: Offline Reference Distillation (Y -> H, mu, tau_alpha) ---
    # Subtle soft backdrop ribbon behind offline reference sketch (no harsh border!)
    d.rect(496, 30, 444, 128, fill="#F8FAFC", stroke="none", stroke_w=0, rounded=True, arc_size=14)

    # Stacked multi-donor healthy reference sheets Y (3 offset patterned sheets)
    d.rect(534, 48, 72, 66, fill=BLUE_WASH, stroke=BLUE_MID, stroke_w=0.9)
    d.rect(526, 55, 72, 66, fill=BLUE_PALE, stroke=BLUE_MID, stroke_w=0.9)
    d.heatmap(518, 62, 72, 66, rows=5, cols=6, colors=_sample_heatmap(5, 6, BLUE_RAMP, seed=31),
              border=BLUE_DARK, border_w=1.0)
    d.text(518, 131, 72, 20, "<b>Y</b>", font_size=15.5, font_color=INK, align="center")

    # Arrow Y -> Sketch elements
    d.line(608, 94, 646, 94, stroke=SLATE, stroke_w=1.5, end_arrow="block", end_size=5.0)

    # Frozen Dictionary H (wide horizontal patterned steel-blue heatmap + delicate lock)
    d.heatmap(658, 70, 88, 44, rows=4, cols=8, colors=_sample_heatmap(4, 8, BLUE_RAMP, seed=32),
              border=BLUE_DARK, border_w=1.0)
    d.lock_badge(744, 72, scale=0.92)
    d.text(658, 44, 88, 22, "<b>H</b>", font_size=15.5, font_color=BLUE_DARK, align="center")

    # Reference Residual Mean mu (slim vertical shaded steel-blue vector bar)
    d.heatmap(774, 66, 14, 54, rows=5, cols=1, colors=_sample_heatmap(5, 1, BLUE_RAMP, seed=33),
              border=BLUE_DARK, border_w=1.0)
    d.text(768, 42, 26, 22, "<b>μ</b>", font_size=15.5, font_color=BLUE_DARK, align="center")

    # Donor-block null density curve + tau_alpha
    d.bell_density(816, 62, 102, 60, mu_frac=0.45, sigma_frac=0.17, cutoff_frac=0.72)

    # Delicate downward cue arrows linking offline sketch to online pipeline (zero text crossing)
    d.line(676, 120, 508, 266, stroke=BLUE_SOFT, stroke_w=1.15, dashed=True, dash_pattern="3 3",
           end_arrow="open", end_size=4.5, curved=True, waypoints=[(544, 166)])
    d.line(888, 126, 762, 255, stroke=CORAL_SOFT, stroke_w=1.15, dashed=True, dash_pattern="3 3",
           end_arrow="open", end_size=4.5, curved=True, waypoints=[(792, 174)])

    # --- Middle Online Spine: Query X -> Residual R -> Spectral Gate ---
    # Query Matrix X (patterned mixed heatmap)
    qx, qy = 414.0, 238.0
    d.heatmap(qx, qy, 72, 82, rows=6, cols=5, colors=_sample_mixed_query(6, 5, seed=41),
              border=INK, border_w=1.0)
    d.text(qx, qy - 26, 72, 22, "<b>X</b>", font_size=16, font_color=INK, align="center")
    # Tiny organic 2-color query dot cloud directly below X (echoes single-cell input!)
    d.cell_cloud(qx + 22, qy + 108, 18, 14, 13, [BLUE_MID, BLUE_SOFT], seed=42, dot_r=2.1, opacity=85)
    d.cell_cloud(qx + 52, qy + 114, 14, 12, 11, [CORAL_MID, CORAL_SOFT], seed=43, dot_r=2.1, opacity=88)

    # Arrow X -> R
    d.line(492, 279, 528, 279, stroke=SLATE, stroke_w=1.6, end_arrow="block", end_size=5.2)

    # Reference-centered residual R (sparse patterned heatmap + compact equation below)
    rx, ry = 536.0, 238.0
    d.heatmap(rx, ry, 72, 82, rows=6, cols=5, colors=_sample_sparse_residual(6, 5, seed=44),
              border=SLATE, border_w=1.0)
    d.text(rx, ry - 26, 72, 22, "<b>R</b>", font_size=16, font_color=INK, align="center")
    d.text(rx - 30, ry + 88, 132, 24, "<b>X − C<sub>0</sub>H − 1μ<sup>T</sup></b>",
           font_size=13.5, font_color=SLATE, align="center")

    # Arrow R -> Spectral Gate
    d.line(614, 279, 648, 279, stroke=SLATE, stroke_w=1.6, end_arrow="block", end_size=5.2)

    # Spectral Gate: sleek singular-value bar/lollipop spectrum
    sx0, sy0, sw, sh = 658.0, 228.0, 118.0, 96.0
    tau_y = sy0 + 54.0
    # Soft pale null floor below tau_alpha
    d.rect(sx0 + 1, tau_y, sw - 2, (sy0 + sh) - tau_y, fill=MIST, stroke="none", stroke_w=0)
    # 7 sleek singular value stems/bars (2 coral spikes above tau, 5 soft slate below)
    sv_heights = [84, 62, 34, 27, 21, 16, 12]
    for idx, bh in enumerate(sv_heights):
        bx = sx0 + 10 + idx * 15
        col = CORAL_MID if idx < 2 else "#B6C2CF"
        d.rect(bx, sy0 + sh - bh, 8.5, bh, fill=col, stroke="none", stroke_w=0, rounded=True, arc_size=14)
    # Crisp open L-axes
    d.line(sx0, sy0 + sh, sx0 + sw, sy0 + sh, stroke=INK, stroke_w=1.2)
    d.line(sx0, sy0 + sh, sx0, sy0 - 4, stroke=INK, stroke_w=1.2)
    # Dashed threshold tau_alpha
    d.line(sx0, tau_y, sx0 + sw, tau_y, stroke=CORAL_DARK, stroke_w=1.4, dashed=True, dash_pattern="4 3")
    d.text(sx0 + sw - 28, tau_y - 22, 28, 20, "<b>τ<sub>α</sub></b>",
           font_size=14, font_color=CORAL_DARK, align="right")
    d.text(sx0, sy0 - 24, sw, 20, "<b>σ<sub><i>j</i></sub>(R)</b>",
           font_size=14.5, font_color=INK, align="center")

    # --- Graceful Organic Fork Exiting Spectral Gate ---
    # Upper smooth sage curve (L_hat = 0 -> Silent Null Exit, cleanly clear of dashed line & label)
    d.line(
        782, 270, 868, 232,
        stroke=SAGE_MID, stroke_w=2.0, end_arrow="block", end_size=5.5, curved=True,
        waypoints=[(822, 268), (836, 236)],
    )
    d.text(808, 198, 56, 22, f'<span style="color:{SAGE_DARK};">{L_HAT} <b>= 0</b></span>',
           font_size=14.5, font_color=SAGE_DARK, align="center")

    # Silent Null visual readout: borderless calm sage-gray cell cloud + bold C = C_0 above
    d.text(892, 182, 92, 24, "<b>C = C<sub>0</sub></b>",
           font_size=15.5, font_color=SAGE_DARK, align="center")
    d.cell_cloud(916, 224, 28, 20, 15, [SAGE_PALE, "#CBD5E1", SAGE_SOFT], seed=51, dot_r=2.3, opacity=82)
    d.cell_cloud(958, 234, 26, 18, 14, ["#CBD5E1", BLUE_PALE, SAGE_PALE], seed=52, dot_r=2.3, opacity=80)
    d.cell_cloud(936, 254, 22, 17, 12, [SAGE_PALE, BLUE_PALE, "#CBD5E1"], seed=53, dot_r=2.2, opacity=76)

    # Lower smooth terracotta curve (L_hat > 0 -> Joint Overlap-Penalized Factorization)
    d.line(
        782, 290, 744, 388,
        stroke=CORAL_MID, stroke_w=2.0, end_arrow="block", end_size=5.5, curved=True,
        waypoints=[(808, 322), (766, 354)],
    )
    d.text(798, 324, 54, 22, f'<span style="color:{CORAL_DARK};">{L_HAT} <b>&gt; 0</b></span>',
           font_size=14.5, font_color=CORAL_DARK, align="center")

    # =========================================================================
    # BOTTOM-RIGHT: Visual Matrix Factorization X ≈ C·H + U·W & Visual Outputs
    # =========================================================================
    # Soft editorial wash behind factorization equation (no harsh frame!)
    d.rect(424, 396, 466, 162, fill="#FAFBFD", stroke="none", stroke_w=0, rounded=True, arc_size=14)

    fy = 428.0
    # X (N x G)
    d.heatmap(442, fy, 62, 74, rows=6, cols=5, colors=_sample_mixed_query(6, 5, seed=41),
              border=INK, border_w=1.0)
    d.text(442, fy - 24, 62, 20, "<b>X</b>", font_size=15.5, align="center")

    d.text(506, fy + 24, 22, 24, "<b>≈</b>", font_size=18, font_color=INK, align="center")

    # C (N x K, sage-teal heatmap)
    d.heatmap(530, fy, 46, 74, rows=6, cols=4, colors=_sample_heatmap(6, 4, SAGE_RAMP, seed=61),
              border=SAGE_DARK, border_w=1.0)
    d.text(530, fy - 24, 46, 20, "<b>C</b>", font_size=15.5, font_color=SAGE_DARK, align="center")

    d.text(578, fy + 24, 14, 24, "<b>·</b>", font_size=18, font_color=INK, align="center")

    # H (K x G, steel-blue locked heatmap)
    d.heatmap(594, fy, 86, 44, rows=4, cols=7, colors=_sample_heatmap(4, 7, BLUE_RAMP, seed=32),
              border=BLUE_DARK, border_w=1.0)
    d.lock_badge(678, fy + 2, scale=0.88)
    d.text(594, fy - 24, 86, 20, "<b>H</b>", font_size=15.5, font_color=BLUE_DARK, align="center")

    d.text(684, fy + 24, 22, 24, "<b>+</b>", font_size=18, font_color=INK, align="center")

    # U (N x L_hat, narrow terracotta heatmap)
    d.heatmap(708, fy, 28, 74, rows=6, cols=2, colors=_sample_heatmap(6, 2, CORAL_RAMP, seed=62),
              border=CORAL_DARK, border_w=1.0)
    d.text(708, fy - 24, 28, 20, "<b>U</b>", font_size=15.5, font_color=CORAL_DARK, align="center")

    d.text(738, fy + 24, 14, 24, "<b>·</b>", font_size=18, font_color=INK, align="center")

    # W (L_hat x G, wide horizontal terracotta heatmap)
    d.heatmap(754, fy, 114, 26, rows=2, cols=9, colors=_sample_heatmap(2, 9, CORAL_RAMP, seed=63),
              border=CORAL_DARK, border_w=1.0)
    d.text(754, fy - 24, 114, 20, "<b>W</b>", font_size=15.5, font_color=CORAL_DARK, align="center")

    # Graceful curved terracotta double-headed repulsion arc ducking completely below U
    d.line(
        637, fy + 48, 811, fy + 30,
        stroke=CORAL_DARK, stroke_w=1.8,
        start_arrow="block", end_arrow="block", start_size=4.8, end_size=4.8,
        curved=True, waypoints=[(646, fy + 94), (724, fy + 106), (802, fy + 86)],
    )
    d.text(704, fy + 104, 42, 22, "<b>β</b>", font_size=16, font_color=CORAL_DARK, align="center")

    # --- Graceful Output Curves to Twin Visual Biological Readouts ---
    # Upper curve -> Repaired cell-state scatter C
    d.line(
        894, 454, 944, 376,
        stroke=SAGE_MID, stroke_w=1.7, end_arrow="block", end_size=5.0, curved=True,
        waypoints=[(924, 434), (924, 386)],
    )
    # Lower curve -> Bidirectional signed gene-loading barplot W, W±
    d.line(
        894, 492, 944, 514,
        stroke=CORAL_MID, stroke_w=1.7, end_arrow="block", end_size=5.0, curved=True,
        waypoints=[(920, 508)],
    )

    # Output 1 (top-right): Crisp miniature repaired lineage scatter (ZERO boxes!)
    oc_x, oc_y = 954.0, 326.0
    d.text(oc_x, oc_y - 22, 104, 22, "<b>C</b>", font_size=16, font_color=SAGE_DARK, align="center")
    d.line(oc_x, oc_y + 84, oc_x + 100, oc_y + 84, stroke="#94A3B8", stroke_w=1.0)
    d.line(oc_x, oc_y + 84, oc_x, oc_y, stroke="#94A3B8", stroke_w=1.0)
    d.cell_cloud(oc_x + 28, oc_y + 26, 28, 15, 14, [BLUE_MID, BLUE_DARK, BLUE_SOFT], seed=71, dot_r=2.2, opacity=92)
    d.cell_cloud(oc_x + 74, oc_y + 28, 28, 15, 14, [SAGE_MID, SAGE_DARK, SAGE_SOFT], seed=72, dot_r=2.2, opacity=92)
    d.cell_cloud(oc_x + 52, oc_y + 62, 26, 16, 13, [BLUE_SOFT, SAGE_SOFT, BLUE_MID], seed=73, dot_r=2.2, opacity=92)

    # Output 2 (bottom-right): Diverging signed gene-program loading barplot W, W±
    bx, by = 954.0, 464.0
    b_zero = bx + 48.0
    d.text(bx, by - 24, 104, 22, "<b>W, W<sub>±</sub></b>", font_size=15.5, font_color=INK, align="center")
    # Positive terracotta bars (right of zero line)
    pos_lens = [48, 38, 28, 18]
    for i, bl in enumerate(pos_lens):
        d.rect(b_zero + 1, by + 4 + i * 11, bl, 7.5,
               fill=CORAL_DARK if i < 2 else CORAL_MID, stroke="none", stroke_w=0, rounded=True, arc_size=18)
    # Negative steel-blue bars (left of zero line)
    neg_lens = [18, 28, 38, 46]
    for i, bl in enumerate(neg_lens):
        d.rect(b_zero - 1 - bl, by + 48 + i * 11, bl, 7.5,
               fill=BLUE_MID if i < 2 else BLUE_DARK, stroke="none", stroke_w=0, rounded=True, arc_size=18)
    # Vertical zero axis
    d.line(b_zero, by, b_zero, by + 94, stroke=INK, stroke_w=1.3)

    return d.to_xml()


def render_drawio_to_pdf_and_png(
    drawio_path: Path,
    pdf_out: Path,
    png_out: Path | None = None,
) -> None:
    """Render .drawio XML directly via diagrams.net viewer in headless Edge to exact 190 mm PDF."""
    xml_str = drawio_path.read_text(encoding="utf-8")
    data_attr = html_lib.escape(
        json.dumps(
            {
                "highlight": "#0000ff",
                "nav": False,
                "resize": True,
                "lightbox": False,
                "toolbar": "",
                "xml": xml_str,
            }
        ),
        quote=True,
    )
    doc_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{ size: {PRINT_W_MM:.3f}mm {PRINT_H_MM:.3f}mm; margin: 0; }}
html, body {{
  margin: 0;
  padding: 0;
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  background: #ffffff;
  overflow: hidden;
}}
.mxgraph {{
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
}}
</style>
</head>
<body>
<div class="mxgraph" data-mxgraph="{data_attr}"></div>
<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>
</body>
</html>"""

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    exe_path = next((str(p) for p in edge_candidates if p.exists()), None)

    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / "render_drawio.html"
        html_file.write_text(doc_html, encoding="utf-8")

        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=exe_path, headless=True)
            page = browser.new_page(viewport={"width": CANVAS_W + 40, "height": CANVAS_H + 80})
            page.goto(html_file.as_uri(), wait_until="networkidle", timeout=30000)
            page.wait_for_selector(".mxgraph svg", timeout=20000)
            page.wait_for_timeout(900)

            info = page.evaluate(
                f"""() => {{
                    const d = document.querySelector('.mxgraph');
                    const svg = document.querySelector('.mxgraph svg');
                    if (!svg) throw new Error('Draw.io SVG not found');
                    const label = d ? d.getAttribute('aria-label') : '';
                    const rect = svg.getBoundingClientRect();
                    svg.setAttribute('viewBox', '0 0 {CANVAS_W} {CANVAS_H}');
                    svg.setAttribute('width', '{PRINT_W_MM:.3f}mm');
                    svg.setAttribute('height', '{PRINT_H_MM:.3f}mm');
                    svg.style.width = '{PRINT_W_MM:.3f}mm';
                    svg.style.height = '{PRINT_H_MM:.3f}mm';
                    svg.style.display = 'block';
                    svg.style.position = 'fixed';
                    svg.style.top = '0';
                    svg.style.left = '0';
                    document.body.innerHTML = '';
                    document.body.style.width = '{PRINT_W_MM:.3f}mm';
                    document.body.style.height = '{PRINT_H_MM:.3f}mm';
                    document.body.appendChild(svg);
                    return {{label, w: rect.width, h: rect.height}};
                }}"""
            )
            print("[DRAWIO]", info, flush=True)
            page.wait_for_timeout(200)
            pdf_out.parent.mkdir(parents=True, exist_ok=True)
            page.pdf(
                path=str(pdf_out),
                width=f"{PRINT_W_MM:.3f}mm",
                height=f"{PRINT_H_MM:.3f}mm",
                print_background=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            )
            browser.close()

    if png_out is not None:
        png_out.parent.mkdir(parents=True, exist_ok=True)
        doc = pymupdf.open(str(pdf_out))
        pix = doc[0].get_pixmap(dpi=300)
        pix.save(str(png_out))
        doc.close()


def main(sync_manuscript: bool = True) -> None:
    xml_str = build_drawio_xml()
    DRAWIO_PATH.write_text(xml_str, encoding="utf-8")
    manuscript_png = MANUSCRIPT_FIG_DIR / "Fig1.png" if sync_manuscript else None
    try:
        render_drawio_to_pdf_and_png(DRAWIO_PATH, LOCAL_PDF, manuscript_png)
        if sync_manuscript:
            MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(LOCAL_PDF, MANUSCRIPT_FIG_DIR / "Fig1.pdf")
            if CHEMOLAB_FIG_DIR.parent.exists():
                CHEMOLAB_FIG_DIR.mkdir(parents=True, exist_ok=True)
                ga_xml = build_drawio_xml(include_panel_tags=False)
                with tempfile.TemporaryDirectory() as td:
                    ga_drawio = Path(td) / "graphical_abstract.drawio"
                    ga_drawio.write_text(ga_xml, encoding="utf-8")
                    render_drawio_to_pdf_and_png(
                        ga_drawio,
                        CHEMOLAB_FIG_DIR / "graphical_abstract.pdf",
                        CHEMOLAB_FIG_DIR / "graphical_abstract.png",
                    )
        doc = pymupdf.open(str(LOCAL_PDF))
        print(
            f"[OK] Draw.io XML: {DRAWIO_PATH.name} | "
            f"PDF: {doc[0].rect.width:.1f} x {doc[0].rect.height:.1f} pt "
            f"({doc[0].rect.width * 25.4 / 72:.1f} x {doc[0].rect.height * 25.4 / 72:.1f} mm) | "
            f"Fonts: {sorted(set(f[3] for f in doc[0].get_fonts()))}"
        )
        doc.close()
    except Exception as exc:  # pragma: no cover - offline fallback
        if LOCAL_PDF.exists():
            print(f"[WARN] Draw.io online render skipped ({exc}); kept existing {LOCAL_PDF.name}.")
        else:
            raise


if __name__ == "__main__":
    main(sync_manuscript=True)
