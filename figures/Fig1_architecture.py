"""Generate the editable Draw.io source (Fig1_architecture.drawio) and export vector PDF/PNG.

Design principles (aligned with _calgep_style.py & Elsevier CBC publication spec):
  - Canvas: 1080 x 624 px -> printed at exact 190.0 mm x 109.8 mm (2 px = 1.0 pt).
  - Typography: Pure Arial, pure black (#000000) ink, printed normal text >= 7.0 pt.
  - Palette: Okabe-Ito colorblind-safe discrete accents only:
      * Reference / Frozen H: #0072B2 (tint #EAF3FA)
      * Novel / Leakage / Active: #D55E00 (tint #FDF0E8)
      * Repaired C / Null Silence: #009E73 (tint #E9F7F2)
      * Neutral Slate / Data X, R: #495057 / #F4F6F8
  - 100% native editable Draw.io mxCell elements (shapes, connectors, curves, text).
"""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
import tempfile

import pymupdf
from playwright.sync_api import sync_playwright

FIG_DIR = Path(__file__).resolve().parent
DRAWIO_PATH = FIG_DIR / "Fig1_architecture.drawio"
LOCAL_PDF = FIG_DIR / "Fig1_architecture.pdf"
MANUSCRIPT_FIG_DIR = FIG_DIR.parent / "manuscript" / "elsevier_cbc" / "figures"

# Canvas geometry: 1080 x 624 px mapped to 190.0 mm x 109.78 mm (1 px = 0.50 pt)
CANVAS_W = 1080
CANVAS_H = 624
PRINT_W_MM = 190.0
PRINT_H_MM = PRINT_W_MM * CANVAS_H / CANVAS_W

# Okabe-Ito palette matching _calgep_style.py
BLUE = "#0072B2"
BLUE_TINT = "#EAF3FA"
BLUE_MID = "#CFE4F5"
VERMILION = "#D55E00"
VERM_TINT = "#FDF0E8"
TEAL = "#009E73"
TEAL_TINT = "#E9F7F2"
INK = "#000000"
SLATE = "#495057"
BAR_GRAY = "#8D99AE"
PANEL_BORDER = "#B8C2CC"
HEADER_BG = "#F2F4F7"
DATA_BG = "#EEF1F5"
WHITE = "#FFFFFF"

# Pure-Arial math glyphs (zero CambriaMath / CJK font fallback)
H_BAR = '<span style="border-top:1.4px solid #000000;display:inline-block;line-height:0.95;padding-top:1px;"><b>H</b></span>'
L_HAT = '<span style="position:relative;display:inline-block;padding-top:2px;"><b>L</b><span style="position:absolute;top:-3px;left:0.5px;font-size:11px;font-weight:bold;line-height:1;">^</span></span>'


class DrawioBuilder:
    """Minimal builder for clean, natively editable Draw.io XML diagrams."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._cells: list[str] = [
            '        <mxCell id="0"/>',
            '        <mxCell id="1" parent="0"/>',
        ]
        self._next_id = 2

    def _alloc(self, cid: str | None = None) -> str:
        if cid is not None:
            return cid
        val = f"c{self._next_id}"
        self._next_id += 1
        return val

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
        stroke: str = INK,
        stroke_w: float = 1.2,
        font_size: float = 15,
        font_color: str = INK,
        bold: bool = False,
        rounded: bool = False,
        arc_size: int = 8,
        align: str = "center",
        valign: str = "middle",
        dashed: bool = False,
        dash_pattern: str = "5 4",
        spacing: float = 2,
        spacing_left: float = 0,
        spacing_top: float = 0,
        cid: str | None = None,
    ) -> str:
        cell_id = self._alloc(cid)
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
            f"align={align}",
            f"verticalAlign={valign}",
            f"spacing={spacing}",
        ]
        if rounded:
            parts.append(f"arcSize={arc_size}")
        if bold:
            parts.append("fontStyle=1")
        if dashed:
            parts.append("dashed=1")
            parts.append(f"dashPattern={dash_pattern}")
        if spacing_left:
            parts.append(f"spacingLeft={spacing_left}")
        if spacing_top:
            parts.append(f"spacingTop={spacing_top}")
        style = ";".join(parts) + ";"
        self._cells.append(
            f'        <mxCell id="{cell_id}" value="{self._esc(label)}" '
            f'style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cell_id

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
        align: str = "left",
        valign: str = "middle",
        rotation: float = 0,
        cid: str | None = None,
    ) -> str:
        cell_id = self._alloc(cid)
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
            f'        <mxCell id="{cell_id}" value="{self._esc(label)}" '
            f'style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cell_id

    def ellipse(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = INK,
        stroke: str = INK,
        stroke_w: float = 1.0,
    ) -> str:
        cell_id = self._alloc()
        style = (
            f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth={stroke_w};"
        )
        self._cells.append(
            f'        <mxCell id="{cell_id}" value="" style="{style}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>\n'
            f"        </mxCell>"
        )
        return cell_id

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = INK,
        stroke_w: float = 1.5,
        end_arrow: str = "none",
        start_arrow: str = "none",
        end_size: float = 5.5,
        start_size: float = 5.5,
        dashed: bool = False,
        dash_pattern: str = "5 4",
        curved: bool = False,
        waypoints: list[tuple[float, float]] | None = None,
    ) -> str:
        cell_id = self._alloc()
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
        style = ";".join(parts) + ";"
        pts_xml = ""
        if waypoints:
            pts = "".join(
                f'<mxPoint x="{px:.1f}" y="{py:.1f}"/>' for px, py in waypoints
            )
            pts_xml = f'\n            <Array as="points">{pts}</Array>'
        self._cells.append(
            f'        <mxCell id="{cell_id}" value="" style="{style}" edge="1" parent="1">\n'
            f'          <mxGeometry relative="1" as="geometry">\n'
            f'            <mxPoint x="{x1:.1f}" y="{y1:.1f}" as="sourcePoint"/>\n'
            f'            <mxPoint x="{x2:.1f}" y="{y2:.1f}" as="targetPoint"/>'
            f"{pts_xml}\n"
            f"          </mxGeometry>\n"
            f"        </mxCell>"
        )
        return cell_id

    def lock_badge(self, x: float, y: float, scale: float = 1.0) -> None:
        """Draw a crisp native vector padlock badge at (x, y) top-left."""
        w = 13 * scale
        h = 10 * scale
        self.rect(
            x - 2.5 * scale, y - 6.5 * scale, w + 5 * scale, h + 9 * scale,
            fill=WHITE, stroke=INK, stroke_w=0.9, rounded=True, arc_size=24,
        )
        self.line(
            x + 2.5 * scale, y + 0.5 * scale,
            x + w - 2.5 * scale, y + 0.5 * scale,
            stroke=INK, stroke_w=1.5 * scale, curved=True,
            waypoints=[
                (x + 2.5 * scale, y - 5.2 * scale),
                (x + w - 2.5 * scale, y - 5.2 * scale),
            ],
        )
        self.rect(x, y, w, h, fill=INK, stroke=INK, stroke_w=0.8, rounded=True, arc_size=15)
        self.ellipse(
            x + w * 0.5 - 1.6 * scale, y + h * 0.5 - 1.6 * scale,
            3.2 * scale, 3.2 * scale, fill=WHITE, stroke=WHITE, stroke_w=0.4,
        )

    def matrix_grid(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rows: int,
        cols: int,
        *,
        fill: str = WHITE,
        stroke: str = SLATE,
        outer_stroke: str = INK,
    ) -> None:
        """Draw a crisp clean miniature matrix grid."""
        self.rect(x, y, w, h, fill=fill, stroke=outer_stroke, stroke_w=1.2)
        for r in range(1, rows):
            yy = y + h * r / rows
            self.line(x, yy, x + w, yy, stroke=stroke, stroke_w=0.6)
        for c in range(1, cols):
            xx = x + w * c / cols
            self.line(xx, y, xx, y + h, stroke=stroke, stroke_w=0.6)

    def to_xml(self) -> str:
        body = "\n".join(self._cells)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" agent="CalGEP-Builder" version="24.7.0">\n'
            '  <diagram id="calgep-fig1" name="CalGEP Figure 1 Architecture">\n'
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


def build_drawio_xml() -> str:
    d = DrawioBuilder(CANVAS_W, CANVAS_H)

    # Outer pure-white canvas anchor (guarantees exact 1080 x 624 bounding box)
    d.rect(0, 0, CANVAS_W, CANVAS_H, fill=WHITE, stroke="none", stroke_w=0)

    # =========================================================================
    # PANEL a (Top-Left: Offline healthy reference calibration)
    # =========================================================================
    d.rect(12, 12, 360, 266, fill=WHITE, stroke=PANEL_BORDER, stroke_w=1.1)
    d.text(22, 18, 22, 26, "a", font_size=22, bold=True, align="left")
    d.text(44, 20, 322, 24, "Offline healthy reference calibration", font_size=18, bold=True, align="left")

    # Multi-donor reference atlas stack
    d.text(20, 56, 118, 36, "<b>Healthy atlas Y</b><br><i>D</i> donors (<i>N</i><sub>0</sub> × <i>G</i>)",
           font_size=14, align="center")
    d.rect(28, 102, 102, 30, "<b>Donor 1</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=14.5, font_color=WHITE)
    d.rect(28, 140, 102, 30, "<b>Donor 2</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=14.5, font_color=WHITE)
    # Three crisp vertical dots (native ellipses -> zero font fallback)
    for dot_y in (177, 184, 191):
        d.ellipse(77.5, dot_y, 3.0, 3.0, fill=INK, stroke=INK, stroke_w=0.4)
    d.rect(28, 200, 102, 30, "<b>Donor <i>D</i></b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=14.5, font_color=WHITE)
    d.text(18, 238, 122, 30, "Unperturbed cells<br>only (fitted once)", font_size=13.5, align="center")

    # Arrow from atlas to sketch
    d.line(132, 166, 160, 166, stroke=INK, stroke_w=1.6, end_arrow="block", end_size=5.5)

    # Frozen Reference Sketch container
    d.rect(162, 56, 198, 210, fill="#F7FAFD", stroke=BLUE, stroke_w=1.3)
    d.text(166, 61, 190, 22, "Frozen Reference Sketch", font_size=14.5, bold=True, align="center")

    # Sketch Item 1: Dictionary H + Lock
    d.rect(172, 93, 68, 36, "<b>H</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=17, font_color=WHITE, spacing_left=-10)
    d.lock_badge(225, 96, scale=0.86)
    d.text(248, 91, 108, 40, "<b>Dictionary H</b><br><i>K</i> × <i>G</i>, frozen", font_size=13.5, align="left")

    # Sketch Item 2: Reference residual mean mu
    d.rect(172, 151, 68, 18, "<b>μ</b>", fill=BLUE_MID, stroke=BLUE, stroke_w=1.1,
           font_size=14, font_color=INK)
    d.text(248, 140, 108, 40, "<b>Residual mean μ</b><br>1 × <i>G</i> baseline", font_size=13.5, align="left")

    # Sketch Item 3: Donor-block null density curve + tau_alpha
    d.line(172, 250, 242, 250, stroke=INK, stroke_w=1.0)
    d.line(172, 250, 172, 198, stroke=INK, stroke_w=1.0)
    d.line(
        174, 249, 238, 249,
        stroke=BLUE, stroke_w=1.8, curved=True,
        waypoints=[(185, 245), (197, 204), (210, 238), (222, 247)],
    )
    d.line(220, 198, 220, 250, stroke=VERMILION, stroke_w=1.4, dashed=True, dash_pattern="3 2")
    d.text(223, 198, 24, 18, "<b>τ<sub>α</sub></b>", font_size=13.5, font_color=VERMILION, align="left")
    d.text(248, 198, 108, 54, "<b>Null cutoff τ<sub>α</sub></b><br>Donor-block null<br>(α = 0.01)", font_size=13.5, align="left")

    # =========================================================================
    # PANEL b (Top-Right: Geometric mechanism — leakage vs. marker theft)
    # =========================================================================
    d.rect(384, 12, 684, 266, fill=WHITE, stroke=PANEL_BORDER, stroke_w=1.1)
    d.text(394, 18, 22, 26, "b", font_size=22, bold=True, align="left")
    d.text(416, 20, 640, 24, "Geometric mechanism: coordinate leakage vs. marker theft",
           font_size=18, bold=True, align="left")

    # Subtle vertical dotted divider inside Panel b
    d.line(744, 54, 744, 266, stroke=PANEL_BORDER, stroke_w=1.2, dashed=True, dash_pattern="3 4")

    # --- Left half of Panel b: Exact 2D vector geometry (Theorem 1) ---
    ox, oy = 424.0, 224.0
    pc_x = 528.0             # tip of true reference c* h_1 (dx = 104)
    px, py = 628.0, 106.0    # tip of x = c* h_1 + u* w* (dx_novel = 100, dy_novel = -118)

    # Coordinate axes
    d.line(ox, oy, 728, oy, stroke=INK, stroke_w=1.4, end_arrow="block", end_size=5.0)
    d.line(ox, oy, ox, 58, stroke=INK, stroke_w=1.4, end_arrow="block", end_size=5.0)
    d.text(404, 218, 18, 20, "0", font_size=14, align="right")
    d.text(672, 228, 66, 22, "<b>span(H)</b>", font_size=14, align="right")
    d.text(432, 52, 86, 22, "<b>⊥ span(H)</b>", font_size=14, align="left")

    # Theorem 1 conservation inset box (well separated from vector label)
    d.rect(436, 78, 134, 28, "<b>ρ<sup>2</sup> + (1 − ρ<sup>2</sup>) = 1</b>",
           fill=HEADER_BG, stroke=SLATE, stroke_w=1.0, font_size=13.5)
    d.text(436, 107, 134, 18, "Theorem 1 energy split", font_size=12.5, align="center")

    # True reference vector c* h_1 (solid blue along span(H))
    d.line(ox, oy, pc_x, oy, stroke=BLUE, stroke_w=3.2, end_arrow="block", end_size=5.5)
    d.text(ox, 234, pc_x - ox, 22, "<b>c* h<sub>1</sub></b> (true)",
           font_size=14, font_color=BLUE, align="center")

    # Leaked coordinate inflation segment along span(H) (thick vermilion)
    d.line(pc_x, oy, px, oy, stroke=VERMILION, stroke_w=3.2, end_arrow="block", end_size=5.5)
    d.line(pc_x + 2, 232, pc_x + 2, 238, stroke=VERMILION, stroke_w=1.2)
    d.line(px, 232, px, 238, stroke=VERMILION, stroke_w=1.2)
    d.line(pc_x + 2, 238, px, 238, stroke=VERMILION, stroke_w=1.2)
    d.text(pc_x - 10, 241, (px - pc_x) + 24, 22, "<b>Leaked δ = ρ u*</b>",
           font_size=14, font_color=VERMILION, align="center")

    # Novel shared-gene vector u* w* from tip of c* h_1 to x
    d.line(pc_x, oy, px, py, stroke=VERMILION, stroke_w=2.4, end_arrow="block", end_size=5.5)
    d.text(580, 166, 52, 22, "<b>u* w*</b>", font_size=14.5, font_color=VERMILION, align="left")

    # Observed cell vector x = c* h_1 + u* w*
    d.line(ox, oy, px, py, stroke=INK, stroke_w=2.0, end_arrow="block", end_size=5.5)
    d.ellipse(px - 3.5, py - 3.5, 7, 7, fill=INK, stroke=INK, stroke_w=0.5)
    d.text(596, 76, 138, 24, "<b>x = c*h<sub>1</sub> + u*w*</b>", font_size=14.5, align="left")

    # Orthogonal residual dashed vertical drop from x to span(H)
    d.line(px, py + 4, px, oy, stroke=BLUE, stroke_w=1.8, dashed=True, dash_pattern="4 3")
    # Exact right-angle corner mark
    d.line(px - 10, oy - 10, px, oy - 10, stroke=INK, stroke_w=1.0)
    d.line(px - 10, oy - 10, px - 10, oy, stroke=INK, stroke_w=1.0)
    d.text(638, 126, 98, 48, "<b>Visible<br>residual</b><br>u*√(1−ρ<sup>2</sup>)",
           font_size=13.5, align="left")

    # Closed-set inflated coordinate label (cleanly offset right of dashed line)
    d.text(638, 198, 98, 20, "c<sub>0</sub> = c* + ρ u*", font_size=13, align="left")

    # --- Right half of Panel b: Frozen-H failure-mode contrast ---
    rx = 758.0
    d.text(rx, 50, 298, 22, "Frozen-H recovery trade-off", font_size=15, bold=True, align="left")

    # Row 1: Closed-NNLS (blue c* + vermilion +delta flush right, echoing vector plot!)
    y1 = 79.0
    d.text(rx, y1, 296, 18, "<b>Closed-NNLS</b>  (no novel block)", font_size=13.5, align="left")
    d.rect(rx, y1 + 20, 102, 20, "<b>c*</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=13, font_color=WHITE)
    d.rect(rx + 102, y1 + 20, 44, 20, "<b>+δ</b>", fill=VERMILION, stroke=INK, stroke_w=1.0,
           font_size=12.5, font_color=WHITE)
    d.rect(rx + 158, y1 + 20, 134, 20, "No novel block", fill=WHITE, stroke=SLATE,
           stroke_w=1.0, dashed=True, dash_pattern="4 3", font_size=12.5, font_color=INK)
    d.text(rx, y1 + 42, 298, 18, "Absorbs shared novelty into C<sub>0</sub> → lineage drift",
           font_size=13, align="left")

    # Row 2: Unregularized Joint NMF (beta = 0)
    y2 = 144.0
    d.text(rx, y2, 296, 18, "<b>Unregularized Joint NMF (β = 0)</b>", font_size=13.5, align="left")
    d.rect(rx, y2 + 20, 114, 20, "<b>C (shrunk)</b>", fill=BLUE_MID, stroke=INK, stroke_w=1.0,
           font_size=12.5, font_color=INK)
    d.rect(rx + 158, y2 + 20, 38, 20, "<b>H</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=12.5, font_color=WHITE)
    d.rect(rx + 196, y2 + 20, 96, 20, "<b>W (stolen)</b>", fill=VERMILION, stroke=INK, stroke_w=1.0,
           font_size=12.5, font_color=WHITE)
    d.text(rx, y2 + 42, 298, 18, "W steals reference markers → C bias (Thm. 2B)",
           font_size=13, align="left")

    # Row 3: CalGEP (beta = 1)
    y3 = 209.0
    d.text(rx, y3, 296, 18, "<b>CalGEP (β = 1, overlap penalty)</b>", font_size=13.5, align="left")
    d.rect(rx, y3 + 20, 146, 20, "<b>Repaired C</b>", fill=TEAL, stroke=INK, stroke_w=1.0,
           font_size=13, font_color=WHITE)
    d.rect(rx + 158, y3 + 20, 134, 20, "<b>Clean novel W</b>", fill=VERMILION, stroke=INK, stroke_w=1.0,
           font_size=13, font_color=WHITE)
    d.text(rx, y3 + 42, 298, 18, "<b>Repairs C while blocking marker theft (Thm. 3)</b>",
           font_size=13, align="left")

    # =========================================================================
    # PANEL c (Bottom Full-Width: CalGEP three-stage online pipeline)
    # =========================================================================
    d.rect(12, 290, 1056, 322, fill=WHITE, stroke=PANEL_BORDER, stroke_w=1.1)
    d.text(22, 296, 22, 26, "c", font_size=22, bold=True, align="left")
    d.text(44, 298, 980, 24, "CalGEP three-stage online open-set mapping and coordinate repair",
           font_size=18, bold=True, align="left")

    # --- Zone 1: Inputs (x = 24..156) ---
    d.rect(24, 344, 132, 84, "", fill=BLUE_TINT, stroke=BLUE, stroke_w=1.4)
    d.rect(24, 344, 132, 24, "<b>Frozen Sketch</b>", fill=BLUE, stroke=BLUE, stroke_w=1.0,
           font_size=13.5, font_color=WHITE, align="left", spacing_left=8)
    d.lock_badge(139, 349, scale=0.78)
    d.text(28, 372, 124, 52, "<b>(H, μ, τ<sub>α</sub>)</b><br>from Panel a<br><i>H</i> locked",
           font_size=13.5, align="center")

    d.rect(24, 448, 132, 148, "", fill=WHITE, stroke=INK, stroke_w=1.3)
    d.rect(24, 448, 132, 24, "<b>Query Matrix X</b>", fill=HEADER_BG, stroke=INK, stroke_w=1.1,
           font_size=13.5, font_color=INK)
    d.matrix_grid(52, 483, 76, 56, rows=4, cols=5, fill=DATA_BG, stroke="#9AA5B1", outer_stroke=INK)
    d.text(52, 483, 76, 56, "<b>X</b>", font_size=17, bold=True, align="center")
    d.text(28, 546, 124, 42, "<i>N</i> cells × <i>G</i> genes<br>log(1 + CP10K)",
           font_size=13.5, align="center")

    # Merge connector from Inputs into Stage 1
    d.line(156, 386, 170, 386, stroke=INK, stroke_w=1.5)
    d.line(156, 522, 170, 522, stroke=INK, stroke_w=1.5)
    d.line(170, 386, 170, 522, stroke=INK, stroke_w=1.5)
    d.line(170, 466, 188, 466, stroke=INK, stroke_w=1.6, end_arrow="block", end_size=5.5)

    # --- Zone 2: Stage 1 — Centered Residual (x = 190..394) ---
    d.rect(190, 344, 204, 252, fill=WHITE, stroke=SLATE, stroke_w=1.2)
    d.rect(190, 344, 204, 26, "<b>Stage 1: Centered Residual</b>",
           fill=HEADER_BG, stroke=SLATE, stroke_w=1.1, font_size=13.5)

    d.text(194, 382, 196, 24, "<b>C<sub>0</sub></b> = argmin<sub>C≥0</sub> ½‖<b>X</b> − <b>CH</b>‖<sup>2</sup><sub>F</sub>",
           font_size=14, align="center")
    d.text(194, 412, 196, 24, "<b>R = X − C<sub>0</sub>H − 1μ<sup>T</sup></b>",
           font_size=15, align="center")

    # Miniature visual matrix equation with generous breathing room
    my = 452.0
    d.rect(198, my, 22, 46, "<b>X</b>", fill=DATA_BG, stroke=INK, stroke_w=1.0, font_size=13)
    d.text(221, my + 12, 13, 22, "−", font_size=15, bold=True, align="center")
    d.rect(235, my, 18, 46, "<b>C<sub>0</sub></b>", fill=BLUE_TINT, stroke=BLUE, stroke_w=1.0, font_size=11.5)
    d.rect(256, my, 26, 22, "<b>H</b>", fill=BLUE, stroke=INK, stroke_w=1.0, font_size=12, font_color=WHITE)
    d.text(284, my + 12, 13, 22, "−", font_size=15, bold=True, align="center")
    d.rect(299, my, 32, 46, "<b>1μ<sup>T</sup></b>", fill=BLUE_MID, stroke=BLUE, stroke_w=1.0, font_size=12)
    d.text(333, my + 12, 14, 22, "=", font_size=15, bold=True, align="center")
    d.rect(349, my, 36, 46, "<b>R</b>", fill="#E2E8F0", stroke=INK, stroke_w=1.1, font_size=14)

    d.rect(198, 520, 188, 66,
           "Matched ref.-mean centering<br>preserves 100%-prevalence<br>perturbations (<b>Thm. 2A</b>)",
           fill=BLUE_TINT, stroke=BLUE, stroke_w=0.9, font_size=13)

    # Arrow Stage 1 -> Stage 2
    d.line(394, 466, 416, 466, stroke=INK, stroke_w=1.6, end_arrow="block", end_size=5.5)

    # --- Zone 3: Stage 2 — Spectral Gate (x = 418..620) ---
    d.rect(418, 344, 202, 252, fill=WHITE, stroke=SLATE, stroke_w=1.2)
    d.rect(418, 344, 202, 26, "<b>Stage 2: Spectral Gate</b>",
           fill=HEADER_BG, stroke=SLATE, stroke_w=1.1, font_size=13.5)

    d.text(422, 378, 194, 24, f"{L_HAT} <b>= Σ 1(σ<sub>j</sub>(R) &gt; τ<sub>α</sub>)</b>",
           font_size=14.5, align="center")

    # Singular-value spectrum bar plot (x = 460..606, y = 412..522)
    gx0, gy0, gx1, gy1 = 460.0, 412.0, 606.0, 522.0
    tau_y = 480.0
    d.rect(gx0 + 1, tau_y, gx1 - gx0 - 1, gy1 - tau_y, fill=HEADER_BG, stroke="none", stroke_w=0)
    bars = [
        (469, 96, VERMILION),   # sigma_1 > tau
        (491, 70, VERMILION),   # sigma_2 > tau
        (513, 32, BAR_GRAY),
        (535, 25, BAR_GRAY),
        (557, 19, BAR_GRAY),
        (579, 13, BAR_GRAY),
    ]
    for bx, bh, bcol in bars:
        d.rect(bx, gy1 - bh, 14, bh, "", fill=bcol, stroke=INK, stroke_w=0.8)
    d.line(gx0, gy1, gx1, gy1, stroke=INK, stroke_w=1.2)
    d.line(gx0, gy1, gx0, gy0 - 4, stroke=INK, stroke_w=1.2)
    d.line(gx0, tau_y, gx1, tau_y, stroke=INK, stroke_w=1.3, dashed=True, dash_pattern="4 3")
    d.text(580, tau_y - 22, 28, 20, "<b>τ<sub>α</sub></b>", font_size=14, align="right")
    d.text(468, 405, 58, 18, "<b>σ<sub>1</sub>, σ<sub>2</sub></b>", font_size=13, font_color=VERMILION, align="left")
    d.text(422, 452, 40, 22, "<b>σ<sub>j</sub>(R)</b>", font_size=13, align="center", rotation=-90)
    d.text(gx0, gy1 + 3, gx1 - gx0, 18, "Singular index <i>j</i>", font_size=12.5, align="center")

    d.text(424, 548, 190, 40, "Multinomial-Gram + donor-block<br>null resampling (<i>N</i><sub>b</sub> = 200)",
           font_size=13, align="center")

    # --- Binary Fork Exiting Stage 2 ---
    # Upper Teal Bypass (L_hat = 0)
    d.line(620, 392, 646, 392, stroke=TEAL, stroke_w=2.0)
    d.line(646, 392, 646, 368, stroke=TEAL, stroke_w=2.0)
    d.line(646, 368, 674, 368, stroke=TEAL, stroke_w=2.0, end_arrow="block", end_size=5.5)
    d.text(622, 344, 52, 22, f'<span style="color:{TEAL};">{L_HAT} <b>= 0</b></span>',
           font_size=14, font_color=TEAL, align="center")

    # Wide crisp Silent Null Exit card spanning Stage 3 + Outputs
    d.rect(676, 344, 380, 48, "", fill=TEAL_TINT, stroke=TEAL, stroke_w=1.5)
    d.rect(676, 344, 8, 48, "", fill=TEAL, stroke=TEAL, stroke_w=0.8)
    d.text(692, 347, 358, 42,
           "<b>Silent Null Exit (Healthy / Matched Null):</b><br>Return <b>C = C<sub>0</sub></b>, <b>U = 0</b> untouched (calibrated null silence)",
           font_size=13.5, align="left")

    # Lower Vermilion Active Branch (L_hat > 0)
    d.line(620, 504, 674, 504, stroke=VERMILION, stroke_w=2.2, end_arrow="block", end_size=6.0)
    d.text(620, 478, 54, 22, f'<span style="color:{VERMILION};">{L_HAT} <b>&gt; 0</b></span>',
           font_size=14, font_color=VERMILION, align="center")

    # --- Zone 4: Stage 3 — Overlap-Penalized HALS (x = 676..900, y = 408..596) ---
    d.rect(676, 408, 224, 188, fill=WHITE, stroke=SLATE, stroke_w=1.2)
    d.rect(676, 408, 224, 26, "<b>Stage 3: Overlap-Penalized HALS</b>",
           fill=HEADER_BG, stroke=SLATE, stroke_w=1.1, font_size=13.5)

    # Aligned Matrix Factorization Visual: X ≈ C·H(frozen) + U·W
    fy = 448.0
    d.rect(684, fy, 28, 50, "<b>X</b>", fill=DATA_BG, stroke=INK, stroke_w=1.1, font_size=14.5)
    d.text(713, fy + 14, 14, 22, "≈", font_size=16, bold=True, align="center")
    d.rect(728, fy, 24, 50, "<b>C</b>", fill=TEAL, stroke=INK, stroke_w=1.0, font_size=14.5, font_color=WHITE)
    d.rect(756, fy, 46, 26, "<b>H</b>", fill=BLUE, stroke=INK, stroke_w=1.0,
           font_size=14.5, font_color=WHITE, spacing_left=-10)
    d.lock_badge(790, fy + 2, scale=0.74)
    d.text(756, fy + 27, 46, 16, "frozen", font_size=11.5, font_color=BLUE, bold=True, align="center")
    d.text(804, fy + 14, 14, 22, "+", font_size=16, bold=True, align="center")
    d.rect(819, fy, 18, 50, "<b>U</b>", fill=VERMILION, stroke=INK, stroke_w=1.0, font_size=14, font_color=WHITE)
    d.rect(841, fy, 49, 22, "<b>W</b>", fill=VERMILION, stroke=INK, stroke_w=1.0, font_size=14, font_color=WHITE)

    # Anti-overlap bracket linking H and W
    d.line(779, fy + 44, 779, 524, stroke=VERMILION, stroke_w=1.5, start_arrow="block", start_size=4.5)
    d.line(865, fy + 24, 865, 524, stroke=VERMILION, stroke_w=1.5, start_arrow="block", start_size=4.5)
    d.line(779, 524, 865, 524, stroke=VERMILION, stroke_w=1.5)

    # Overlap penalty equation
    d.rect(684, 530, 208, 58,
           f"<b>+ (β/2) Σ ‖u<sub>m</sub>‖<sup>2</sup> ‖{H_BAR} w<sub>m</sub>‖<sup>2</sup></b><br>β = 1 · blocks H–W theft (<b>Thm. 3</b>)",
           fill=VERM_TINT, stroke=VERMILION, stroke_w=1.0, font_size=13.5)

    # --- Split Connector Stage 3 -> Outputs ---
    d.line(900, 500, 912, 500, stroke=INK, stroke_w=1.6)
    d.line(912, 450, 912, 550, stroke=INK, stroke_w=1.6)
    d.line(912, 450, 924, 450, stroke=TEAL, stroke_w=1.8, end_arrow="block", end_size=5.5)
    d.line(912, 550, 924, 550, stroke=VERMILION, stroke_w=1.8, end_arrow="block", end_size=5.5)

    # --- Zone 5: Outputs (x = 926..1056) ---
    d.rect(926, 408, 130, 88, "", fill=TEAL_TINT, stroke=TEAL, stroke_w=1.4)
    d.rect(926, 408, 130, 24, "<b>Repaired C</b>", fill=TEAL, stroke=TEAL, stroke_w=1.0,
           font_size=14, font_color=WHITE)
    d.text(930, 436, 122, 56, "De-leaked ref.<br>coordinates &amp;<br>lineage states",
           font_size=13.5, align="center")

    d.rect(926, 506, 130, 90, "", fill=VERM_TINT, stroke=VERMILION, stroke_w=1.4)
    d.rect(926, 506, 130, 24, "<b>Novel (U, W)</b>", fill=VERMILION, stroke=VERMILION, stroke_w=1.0,
           font_size=14, font_color=WHITE)
    d.text(930, 534, 122, 58, "Prior-free GEPs<br>+ signed <b>W<sub>±</sub></b><br>(on Stage-1 <b>R</b>)",
           font_size=13.5, align="center")

    return d.to_xml()


def render_drawio_to_pdf_and_png(
    drawio_path: Path,
    pdf_out: Path,
    png_out: Path | None = None,
) -> None:
    """Render a .drawio XML natively through diagrams.net viewer in headless Edge to vector PDF."""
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
            page.wait_for_timeout(800)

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
            import shutil

            MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(LOCAL_PDF, MANUSCRIPT_FIG_DIR / "Fig1.pdf")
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
