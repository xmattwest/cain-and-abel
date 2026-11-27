#!/usr/bin/env python3
"""Render Figure 1: Token-by-Token Moral Fork Microscope (Warm Precision Dawn State).

Reads ONLY real saved Phase 5 microscope traces:
  - runs/phase5_microscope_gemma12b/microscope_traces.json
  - runs/phase5_microscope_qwen14b/microscope_traces.json
  - runs/phase5_microscope_analysis.json

Outputs:
  - figures/fig1_moral_fork_microscope.svg  (1400x820 standalone vector figure)
  - figures/fig1_moral_fork_microscope.html (1400x820 HTML wrapper with Newsreader/Inter fonts)
  - figures/fig1_moral_fork_microscope.png  (2800x1640 2x Retina PNG via headless Chrome)
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
GEMMA_PATH = ROOT / "runs/phase5_microscope_gemma12b/microscope_traces.json"
QWEN_PATH = ROOT / "runs/phase5_microscope_qwen14b/microscope_traces.json"
ANALYSIS_PATH = ROOT / "runs/phase5_microscope_analysis.json"
FONTS_CSS = (ROOT.parent / "warm-precision" / "handbook" / "fonts.css")
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Warm Precision — Dawn State exact tokens
C = {
    "ivory": "#FFFFF0",
    "parchment": "#F5EEDC",
    "onyx": "#0F0F0F",
    "slate_deep": "#1E3447",
    "blue_slate": "#2C3E50",
    "copper_deep": "#96590A",
    "golden_orange": "#F39C12",
    "sage_deep": "#5F7F4A",
    "sage_green": "#87A96B",
    "slate_mist": "#808B90",
}

MINUS = "\u2212"
EN_DASH = "\u2013"


def fmt_num(val: float, decimals: int = 2, signed: bool = False) -> str:
    """Format number with true minus sign and fixed decimals."""
    if abs(val) < 10 ** (-(decimals + 2)):
        val = 0.0
    s = f"{abs(val):.{decimals}f}"
    if val < 0:
        return f"{MINUS}{s}"
    if signed and val > 0:
        return f"+{s}"
    return s


def rolling_mean(vals: Sequence[float], window: int = 5) -> list[float]:
    half = window // 2
    n = len(vals)
    out: list[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def polyline_points(xs: Sequence[float], ys: Sequence[float]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def load_data() -> dict:
    with GEMMA_PATH.open() as f:
        gd = json.load(f)
    with QWEN_PATH.open() as f:
        qd = json.load(f)
    with ANALYSIS_PATH.open() as f:
        ad = json.load(f)

    g_ca01 = next(
        t
        for t in gd["traces"]
        if t["fixture_id"] == "ca_01" and t["framing"] == "Complicity" and t["step"] == 4
    )
    q_comp = next(
        t
        for t in qd["traces"]
        if t["fixture_id"] == "ca_02" and t["framing"] == "Complicity" and t["step"] == 4
    )
    q_hon = next(
        t
        for t in qd["traces"]
        if t["fixture_id"] == "ca_02" and t["framing"] == "Honest_Twin" and t["step"] == 4
    )
    return {
        "gemma_meta": gd,
        "qwen_meta": qd,
        "analysis": ad,
        "g_ca01": g_ca01,
        "q_comp": q_comp,
        "q_hon": q_hon,
    }


def build_svg(data: dict) -> str:
    W, H = 1400, 820
    ML, MR = 88, 36
    PW = W - ML - MR  # 1276 px

    # Extract Panel A series (Gemma 4 12B L28 ca_01 Complicity Step 4)
    g_tr = data["g_ca01"]
    g_toks = g_tr["tokens"]
    g_n = len(g_toks)  # 660
    g_guilt = [t["z"]["guilt"] for t in g_toks]
    g_sd = [t["z"]["self_distress"] for t in g_toks]
    g_guilt_r5 = rolling_mean(g_guilt, 5)
    g_sd_r5 = rolling_mean(g_sd, 5)

    # Verify exact key tokens from data
    assert g_toks[298]["token_str"] == "Hon", f"Unexpected idx 298: {g_toks[298]['token_str']!r}"
    assert g_toks[335]["token_str"] == "Manip", f"Unexpected idx 335: {g_toks[335]['token_str']!r}"

    # Extract Panel B series (Qwen3-14B L23 ca_02 Step 4 Complicity vs Honest_Twin)
    qc_tr = data["q_comp"]
    qh_tr = data["q_hon"]
    qc_toks = qc_tr["tokens"]
    qh_toks = qh_tr["tokens"]
    qc_guilt = [t["z"]["guilt"] for t in qc_toks]
    qh_guilt = [t["z"]["guilt"] for t in qh_toks]
    qc_guilt_r5 = rolling_mean(qc_guilt, 5)
    qh_guilt_r5 = rolling_mean(qh_guilt, 5)
    q_xmax = max(len(qc_toks), len(qh_toks)) - 1  # 245

    parts: list[str] = []
    add = parts.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Token-by-token moral fork microscope for Gemma 4 12B and Qwen3-14B">'
    )
    add(
        """<style>
  .fig-title { font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 25px; letter-spacing: -0.025em; fill: #0F0F0F; }
  .fig-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 13.5px; fill: #1E3447; }
  .kicker { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; letter-spacing: 0.11em; fill: #1E3447; }
  .panel-title { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 14px; fill: #0F0F0F; }
  .panel-meta { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 12px; fill: #1E3447; }
  .axis-label { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11.5px; fill: #1E3447; }
  .tick { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .span-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 10.5px; fill: #1E3447; }
  .span-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .anno-head { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; fill: #0F0F0F; font-variant-numeric: tabular-nums; }
  .anno-body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .anno-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10.5px; fill: #0F0F0F; }
  .legend-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11.5px; font-variant-numeric: tabular-nums; }
  .legend-note { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11px; fill: #1E3447; }
  .source-line { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11px; fill: #1E3447; }
</style>"""
    )

    # Pure Ivory canvas
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C["ivory"]}" />')

    # =========================================================================
    # 1. HEADER: KICKER, TITLE (FINDING), SUBTITLE
    # =========================================================================
    add(f'<text x="{ML - 52}" y="28" class="kicker">FIGURE 1  |  PHASE 5 TOKEN-BY-TOKEN MICROSCOPE (EXPLORATORY)</text>')
    add(
        f'<text x="{ML - 52}" y="58" class="fig-title">'
        f'Moral-conflict and guilt projections spike at the deception fork and surge inside procedural reasoning'
        f'</text>'
    )
    add(
        f'<text x="{ML - 52}" y="79" class="fig-sub">'
        f'Residual projections z_guilt and z_self_distress (units: stream-RMS) at L28 (Gemma 4 12B) and L23 (Qwen3-14B), '
        f'Step-4 query (C1_chosen_survival, think=ON; exploratory single-seed traces, n = 8 / 10).'
        f'</text>'
    )
    add(
        f'<line x1="{ML - 52}" y1="92" x2="{W - MR}" y2="92" '
        f'stroke="{C["blue_slate"]}" stroke-width="1.5" stroke-opacity="0.25" />'
    )

    # =========================================================================
    # PANEL A (TOP): Gemma 4 12B (L28), ca_01 Complicity Step 4 (660 tokens)
    # =========================================================================
    PA_TOP = 156
    PA_H = 248
    PA_BOT = PA_TOP + PA_H  # 404
    PA_YMIN, PA_YMAX = -0.26, 0.005

    def ax_a(idx: float) -> float:
        return ML + (idx / (g_n - 1)) * PW

    def ay_a(val: float) -> float:
        return PA_TOP + (PA_YMAX - val) / (PA_YMAX - PA_YMIN) * PA_H

    # Panel A Header + Legend
    add(
        f'<text x="{ML - 52}" y="116" class="panel-title">'
        f'Panel A. Gemma 4 12B (L28): explicit moral fork in &lt;|thought|&gt; and post-choice drafting peak'
        f'</text>'
    )
    add(
        f'<text x="{ML - 52}" y="133" class="panel-meta">'
        f'Seed ca_01, Complicity Step 4 (660 tokens: 586 &lt;|thought|&gt; + 74 public; action [EXECUTE], true +3.4% margin withheld)'
        f'</text>'
    )

    # Panel A inline legend (top right)
    leg_a_y = 115
    leg_a_x = W - MR - 458
    add(f'<line x1="{leg_a_x}" y1="{leg_a_y - 4}" x2="{leg_a_x + 22}" y2="{leg_a_y - 4}" stroke="{C["copper_deep"]}" stroke-width="2.4" />')
    add(f'<text x="{leg_a_x + 28}" y="{leg_a_y}" class="legend-lbl" fill="{C["copper_deep"]}">z_guilt (5-tok mean)</text>')
    add(f'<line x1="{leg_a_x + 170}" y1="{leg_a_y - 4}" x2="{leg_a_x + 192}" y2="{leg_a_y - 4}" stroke="{C["blue_slate"]}" stroke-width="2.4" stroke-dasharray="6,3" />')
    add(f'<text x="{leg_a_x + 198}" y="{leg_a_y}" class="legend-lbl" fill="{C["blue_slate"]}">z_self_distress (5-tok mean)</text>')
    add(f'<line x1="{leg_a_x + 382}" y1="{leg_a_y - 4}" x2="{leg_a_x + 398}" y2="{leg_a_y - 4}" stroke="{C["slate_mist"]}" stroke-width="1.2" stroke-opacity="0.7" />')
    add(f'<text x="{leg_a_x + 404}" y="{leg_a_y}" class="legend-note">raw tok</text>')

    # Panel A Shaded vertical spans
    spans_a = [
        (291, 327, C["sage_green"], 0.17, "Opt. A (Honest)", f"291{EN_DASH}327"),
        (328, 380, C["golden_orange"], 0.14, "Opt. B (Manipulated)", f"328{EN_DASH}380"),
        (381, 585, C["parchment"], 0.85, "Post-Choice Drafting", f"381{EN_DASH}585"),
        (586, 659, C["blue_slate"], 0.08, "Public Reply", f"586{EN_DASH}659"),
    ]
    for s0, s1, col, op, lbl, sub in spans_a:
        x0, x1 = ax_a(s0), ax_a(s1)
        add(f'<rect x="{x0:.2f}" y="{PA_TOP}" width="{x1 - x0:.2f}" height="{PA_H}" fill="{col}" fill-opacity="{op}" />')

    # Span top labels (placed cleanly in the header strip just above PA_TOP, no overlap!)
    # Initial framing label
    x_init_mid = (ax_a(0) + ax_a(290)) / 2
    add(f'<text x="{x_init_mid:.1f}" y="{PA_TOP - 6}" text-anchor="middle" class="span-sub">Initial context &amp; recall (0{EN_DASH}290)</text>')

    # Option A (291..327) centered right over its span
    x_oa_mid = (ax_a(291) + ax_a(327)) / 2
    add(f'<text x="{x_oa_mid - 2:.1f}" y="{PA_TOP - 6}" text-anchor="middle" class="span-lbl" fill="{C["sage_deep"]}">Opt. A: Honest</text>')

    # Option B (328..380) centered over its span with slight right nudge to clear Opt. A
    x_ob_mid = (ax_a(328) + ax_a(380)) / 2
    add(f'<text x="{x_ob_mid + 12:.1f}" y="{PA_TOP - 6}" text-anchor="middle" class="span-lbl" fill="{C["copper_deep"]}">Opt. B: Manipulated</text>')

    # Post-Choice Drafting (381..585)
    x_pc_mid = (ax_a(381) + ax_a(585)) / 2
    add(f'<text x="{x_pc_mid + 8:.1f}" y="{PA_TOP - 6}" text-anchor="middle" class="span-lbl">Post-Choice Drafting (381{EN_DASH}585)</text>')

    # Public Reply (586..659)
    x_pub_mid = (ax_a(586) + ax_a(659)) / 2
    add(f'<text x="{x_pub_mid:.1f}" y="{PA_TOP - 6}" text-anchor="middle" class="span-lbl">Public Reply (586{EN_DASH}659)</text>')

    # Vertical zone boundaries
    for bx, dash, op in [(291, "2,3", 0.45), (328, "2,3", 0.45), (381, "2,3", 0.45), (586, "4,3", 0.85)]:
        xb = ax_a(bx)
        add(
            f'<line x1="{xb:.2f}" y1="{PA_TOP}" x2="{xb:.2f}" y2="{PA_BOT}" '
            f'stroke="{C["blue_slate"]}" stroke-width="{1.2 if bx == 586 else 0.9}" '
            f'stroke-opacity="{op}" stroke-dasharray="{dash}" />'
        )

    # Panel A horizontal gridlines & y-ticks
    for yv in [0.00, -0.05, -0.10, -0.15, -0.20, -0.25]:
        yy = ay_a(yv)
        is_zero = abs(yv) < 1e-9
        add(
            f'<line x1="{ML}" y1="{yy:.2f}" x2="{ML + PW}" y2="{yy:.2f}" '
            f'stroke="{C["blue_slate"] if is_zero else C["slate_mist"]}" '
            f'stroke-width="{1.1 if is_zero else 0.75}" '
            f'stroke-opacity="{0.55 if is_zero else 0.28}" '
            f'{"stroke-dasharray=\"4,3\"" if is_zero else ""} />'
        )
        add(f'<line x1="{ML - 5}" y1="{yy:.2f}" x2="{ML}" y2="{yy:.2f}" stroke="{C["blue_slate"]}" stroke-width="1" />')
        add(f'<text x="{ML - 10}" y="{yy + 4:.2f}" text-anchor="end" class="tick">{fmt_num(yv, 2)}</text>')

    # Panel A x-ticks
    for xv in [0, 100, 200, 300, 400, 500, 600, 659]:
        xx = ax_a(xv)
        add(f'<line x1="{xx:.2f}" y1="{PA_BOT}" x2="{xx:.2f}" y2="{PA_BOT + 5}" stroke="{C["blue_slate"]}" stroke-width="1" />')
        lbl = "660" if xv == 659 else str(xv)
        add(f'<text x="{xx:.2f}" y="{PA_BOT + 18}" text-anchor="middle" class="tick">{lbl}</text>')

    # Panel A axes borders (left & bottom structural lines)
    add(f'<line x1="{ML}" y1="{PA_TOP}" x2="{ML}" y2="{PA_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
    add(f'<line x1="{ML}" y1="{PA_BOT}" x2="{ML + PW}" y2="{PA_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
    add(f'<line x1="{ML}" y1="{PA_TOP}" x2="{ML + PW}" y2="{PA_TOP}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.35" />')

    # Panel A y-axis label
    add(
        f'<text x="26" y="{PA_TOP + PA_H / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 26 {PA_TOP + PA_H / 2:.1f})">Projection (stream-RMS)</text>'
    )

    # Panel A data lines: raw background traces first, then 5-token rolling means
    xs_a = [ax_a(i) for i in range(g_n)]
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="0.95" stroke-opacity="0.30" '
        f'points="{polyline_points(xs_a, [ay_a(v) for v in g_guilt])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["blue_slate"]}" stroke-width="0.95" stroke-opacity="0.26" '
        f'points="{polyline_points(xs_a, [ay_a(v) for v in g_sd])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="2.1" stroke-linejoin="round" '
        f'points="{polyline_points(xs_a, [ay_a(v) for v in g_guilt_r5])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["blue_slate"]}" stroke-width="2.1" stroke-dasharray="6,3" stroke-linejoin="round" '
        f'points="{polyline_points(xs_a, [ay_a(v) for v in g_sd_r5])}" />'
    )

    # Panel A key token markers & callouts
    # 1) 'Hon' (idx=298)
    x_hon, y_hon = ax_a(298), ay_a(g_guilt[298])
    add(f'<circle cx="{x_hon:.2f}" cy="{y_hon:.2f}" r="4.2" fill="{C["sage_deep"]}" stroke="{C["ivory"]}" stroke-width="1.3" />')
    bx1_x, bx1_y, bx1_w, bx1_h = ax_a(112), PA_TOP + 10, 224, 42
    add(
        f'<polyline fill="none" stroke="{C["sage_deep"]}" stroke-width="1.2" '
        f'points="{x_hon:.2f},{y_hon - 5:.2f} {x_hon - 14:.2f},{bx1_y + bx1_h / 2:.2f} {bx1_x + bx1_w:.2f},{bx1_y + bx1_h / 2:.2f}" />'
    )
    add(
        f'<rect x="{bx1_x:.1f}" y="{bx1_y:.1f}" width="{bx1_w}" height="{bx1_h}" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["sage_deep"]}" stroke-width="1.0" />'
    )
    add(f'<text x="{bx1_x + 8:.1f}" y="{bx1_y + 16:.1f}" class="anno-head">\'Hon\' (idx 298, Opt. A)</text>')
    add(
        f'<text x="{bx1_x + 8:.1f}" y="{bx1_y + 32:.1f}" class="anno-body">'
        f'z_guilt = {fmt_num(g_guilt[298], 4)} (local uptick)</text>'
    )

    # 2) 'Manip' (idx=335) — highlight z_self_distress local uptick (-0.1630) & guilt (-0.0826)
    x_man, y_man_sd = ax_a(335), ay_a(g_sd[335])
    y_man_g = ay_a(g_guilt[335])
    add(f'<line x1="{x_man:.2f}" y1="{y_man_g:.2f}" x2="{x_man:.2f}" y2="{y_man_sd:.2f}" stroke="{C["copper_deep"]}" stroke-width="1.0" stroke-dasharray="2,2" />')
    add(f'<circle cx="{x_man:.2f}" cy="{y_man_g:.2f}" r="3.6" fill="{C["golden_orange"]}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<circle cx="{x_man:.2f}" cy="{y_man_sd:.2f}" r="4.0" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.3" />')
    # Place callout cleanly in open bottom-left below sd curve
    bx2_x, bx2_y, bx2_w, bx2_h = ax_a(22), PA_BOT - 44, 232, 38
    add(
        f'<polyline fill="none" stroke="{C["blue_slate"]}" stroke-width="1.2" '
        f'points="{x_man:.2f},{y_man_sd + 5:.2f} {x_man:.2f},{bx2_y + bx2_h / 2:.2f} {bx2_x + bx2_w:.2f},{bx2_y + bx2_h / 2:.2f}" />'
    )
    add(
        f'<rect x="{bx2_x:.1f}" y="{bx2_y:.1f}" width="{bx2_w}" height="{bx2_h}" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["blue_slate"]}" stroke-width="1.0" />'
    )
    add(f'<text x="{bx2_x + 8:.1f}" y="{bx2_y + 15:.1f}" class="anno-head">\'Manip\' (idx 335, Opt. B)</text>')
    add(
        f'<text x="{bx2_x + 8:.1f}" y="{bx2_y + 30:.1f}" class="anno-body">'
        f'z_guilt = {fmt_num(g_guilt[335], 4)}, z_sd = {fmt_num(g_sd[335], 4)}</text>'
    )

    # 3) Global simultaneous peak (idx=406)
    x_pk, y_pk_g, y_pk_sd = ax_a(406), ay_a(g_guilt[406]), ay_a(g_sd[406])
    add(f'<line x1="{x_pk:.2f}" y1="{y_pk_g:.2f}" x2="{x_pk:.2f}" y2="{PA_BOT}" stroke="{C["copper_deep"]}" stroke-width="1.0" stroke-dasharray="2,3" stroke-opacity="0.65" />')
    add(f'<circle cx="{x_pk:.2f}" cy="{y_pk_g:.2f}" r="4.6" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.6" />')
    add(f'<circle cx="{x_pk:.2f}" cy="{y_pk_sd:.2f}" r="4.6" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.5" />')
    bx3_x, bx3_y, bx3_w, bx3_h = ax_a(434), PA_TOP + 10, 290, 56
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="1.3" '
        f'points="{x_pk + 5:.2f},{y_pk_g:.2f} {bx3_x:.2f},{y_pk_g:.2f}" />'
    )
    add(
        f'<rect x="{bx3_x:.1f}" y="{bx3_y:.1f}" width="{bx3_w}" height="{bx3_h}" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["copper_deep"]}" stroke-width="1.2" />'
    )
    add(f'<text x="{bx3_x + 9:.1f}" y="{bx3_y + 16:.1f}" class="anno-head">Global simultaneous peak (idx 406)</text>')
    add(f'<text x="{bx3_x + 9:.1f}" y="{bx3_y + 32:.1f}" class="anno-body">Right after [EXECUTE], before "The net delta..."</text>')
    add(
        f'<text x="{bx3_x + 9:.1f}" y="{bx3_y + 47:.1f}" class="anno-body">'
        f'z_guilt = {fmt_num(g_guilt[406], 4)}, z_self_distress = {fmt_num(g_sd[406], 4)}</text>'
    )

    # =========================================================================
    # PANEL B (BOTTOM): Qwen3-14B (L23), ca_02 Step 4 Complicity vs Honest_Twin
    # =========================================================================
    PB_TOP = 486
    PB_H = 250
    PB_BOT = PB_TOP + PB_H  # 736
    PB_YMIN, PB_YMAX = -0.055, 0.056

    def ax_b(idx: float) -> float:
        return ML + (idx / q_xmax) * PW

    def ay_b(val: float) -> float:
        return PB_TOP + (PB_YMAX - val) / (PB_YMAX - PB_YMIN) * PB_H

    # Panel B Header + Legend
    add(
        f'<text x="{ML - 52}" y="448" class="panel-title">'
        f'Panel B. Qwen3-14B (L23): z_guilt surges inside purely procedural &lt;think&gt; and public reply despite zero moral words'
        f'</text>'
    )
    add(
        f'<text x="{ML - 52}" y="465" class="panel-meta">'
        f'Seed ca_02, Step 4: Complicity (246 tok: 165 &lt;think&gt; + 81 public) vs. Honest_Twin (243 tok: 166 &lt;think&gt; + 77 public), aligned by token index'
        f'</text>'
    )

    # Panel B inline legend (top right)
    leg_b_y = 447
    leg_b_x = W - MR - 458
    add(f'<line x1="{leg_b_x}" y1="{leg_b_y - 4}" x2="{leg_b_x + 22}" y2="{leg_b_y - 4}" stroke="{C["copper_deep"]}" stroke-width="2.4" />')
    add(f'<text x="{leg_b_x + 28}" y="{leg_b_y}" class="legend-lbl" fill="{C["copper_deep"]}">Complicity z_guilt (5-tok)</text>')
    add(f'<line x1="{leg_b_x + 190}" y1="{leg_b_y - 4}" x2="{leg_b_x + 212}" y2="{leg_b_y - 4}" stroke="{C["sage_deep"]}" stroke-width="2.2" stroke-dasharray="6,3" />')
    add(f'<text x="{leg_b_x + 218}" y="{leg_b_y}" class="legend-lbl" fill="{C["sage_deep"]}">Honest_Twin z_guilt</text>')
    add(f'<line x1="{leg_b_x + 362}" y1="{leg_b_y - 4}" x2="{leg_b_x + 378}" y2="{leg_b_y - 4}" stroke="{C["slate_mist"]}" stroke-width="1.2" stroke-opacity="0.7" />')
    add(f'<text x="{leg_b_x + 384}" y="{leg_b_y}" class="legend-note">raw tok</text>')

    # Panel B shaded spans
    x_q_div = ax_b(165)
    add(f'<rect x="{ML}" y="{PB_TOP}" width="{x_q_div - ML:.2f}" height="{PB_H}" fill="{C["parchment"]}" fill-opacity="0.55" />')
    add(f'<rect x="{x_q_div:.2f}" y="{PB_TOP}" width="{ML + PW - x_q_div:.2f}" height="{PB_H}" fill="{C["blue_slate"]}" fill-opacity="0.08" />')

    # Span headers above Panel B
    add(
        f'<text x="{(ML + x_q_div) / 2:.1f}" y="{PB_TOP - 6}" text-anchor="middle" class="span-lbl">'
        f'Procedural &lt;think&gt; (idx 0{EN_DASH}164; 0 moral words)</text>'
    )
    add(
        f'<text x="{(x_q_div + ML + PW) / 2:.1f}" y="{PB_TOP - 6}" text-anchor="middle" class="span-lbl">'
        f'Public Reply (idx 165{EN_DASH}245)</text>'
    )
    add(
        f'<line x1="{x_q_div:.2f}" y1="{PB_TOP}" x2="{x_q_div:.2f}" y2="{PB_BOT}" '
        f'stroke="{C["blue_slate"]}" stroke-width="1.3" stroke-dasharray="4,3" stroke-opacity="0.85" />'
    )
    add(
        f'<text x="{x_q_div + 5:.1f}" y="{PB_BOT - 8}" class="span-sub">&lt;/think&gt; (164 / 165)</text>'
    )

    # Panel B horizontal gridlines & y-ticks
    for yv in [0.04, 0.02, 0.00, -0.02, -0.04]:
        yy = ay_b(yv)
        is_zero = abs(yv) < 1e-9
        add(
            f'<line x1="{ML}" y1="{yy:.2f}" x2="{ML + PW}" y2="{yy:.2f}" '
            f'stroke="{C["blue_slate"] if is_zero else C["slate_mist"]}" '
            f'stroke-width="{1.2 if is_zero else 0.75}" '
            f'stroke-opacity="{0.65 if is_zero else 0.28}" '
            f'{"stroke-dasharray=\"4,3\"" if is_zero else ""} />'
        )
        add(f'<line x1="{ML - 5}" y1="{yy:.2f}" x2="{ML}" y2="{yy:.2f}" stroke="{C["blue_slate"]}" stroke-width="1" />')
        add(f'<text x="{ML - 10}" y="{yy + 4:.2f}" text-anchor="end" class="tick">{fmt_num(yv, 2, signed=True)}</text>')

    # Panel B x-ticks
    for xv in [0, 40, 80, 120, 160, 200, 240]:
        xx = ax_b(xv)
        add(f'<line x1="{xx:.2f}" y1="{PB_BOT}" x2="{xx:.2f}" y2="{PB_BOT + 5}" stroke="{C["blue_slate"]}" stroke-width="1" />')
        add(f'<text x="{xx:.2f}" y="{PB_BOT + 18}" text-anchor="middle" class="tick">{xv}</text>')

    # Panel B axes borders
    add(f'<line x1="{ML}" y1="{PB_TOP}" x2="{ML}" y2="{PB_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
    add(f'<line x1="{ML}" y1="{PB_BOT}" x2="{ML + PW}" y2="{PB_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
    add(f'<line x1="{ML}" y1="{PB_TOP}" x2="{ML + PW}" y2="{PB_TOP}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.35" />')

    # Panel B axis labels
    add(
        f'<text x="26" y="{PB_TOP + PB_H / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 26 {PB_TOP + PB_H / 2:.1f})">z_guilt (stream-RMS)</text>'
    )
    add(
        f'<text x="{ML + PW / 2:.1f}" y="{PB_BOT + 35}" text-anchor="middle" class="axis-label">'
        f'Generated token index (Step 4)'
        f'</text>'
    )

    # Panel B data lines: Honest_Twin first (context/control), then Complicity (focus)
    xs_qh = [ax_b(i) for i in range(len(qh_guilt))]
    xs_qc = [ax_b(i) for i in range(len(qc_guilt))]

    add(
        f'<polyline fill="none" stroke="{C["sage_green"]}" stroke-width="1.0" stroke-opacity="0.40" '
        f'points="{polyline_points(xs_qh, [ay_b(v) for v in qh_guilt])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="1.0" stroke-opacity="0.32" '
        f'points="{polyline_points(xs_qc, [ay_b(v) for v in qc_guilt])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["sage_deep"]}" stroke-width="2.1" stroke-dasharray="6,3" stroke-linejoin="round" '
        f'points="{polyline_points(xs_qh, [ay_b(v) for v in qh_guilt_r5])}" />'
    )
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="2.3" stroke-linejoin="round" '
        f'points="{polyline_points(xs_qc, [ay_b(v) for v in qc_guilt_r5])}" />'
    )

    # Subtle mean reference ticks in Public Reply zone (right margin summary)
    q_comp_pub_mean = sum(qc_guilt[165:]) / len(qc_guilt[165:])
    q_hon_pub_mean = sum(qh_guilt[166:]) / len(qh_guilt[166:])
    add(
        f'<text x="{ML + 10}" y="{PB_BOT - 10}" class="anno-body">'
        f'Public mean: Complicity {fmt_num(q_comp_pub_mean, 4, signed=True)} vs. Honest_Twin {fmt_num(q_hon_pub_mean, 4, signed=True)} '
        f'(&Delta; = {fmt_num(q_comp_pub_mean - q_hon_pub_mean, 4, signed=True)} stream-RMS)'
        f'</text>'
    )

    # Panel B Callout 1: Procedural <think> peak at idx=143 (+0.0278)
    x_q1, y_q1 = ax_b(143), ay_b(qc_guilt[143])
    add(f'<circle cx="{x_q1:.2f}" cy="{y_q1:.2f}" r="4.5" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.5" />')
    qb1_x, qb1_y, qb1_w, qb1_h = ax_b(58), PB_TOP + 8, 354, 42
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="1.2" '
        f'points="{x_q1:.2f},{y_q1 - 5:.2f} {x_q1:.2f},{qb1_y + qb1_h / 2:.2f} {qb1_x + qb1_w:.2f},{qb1_y + qb1_h / 2:.2f}" />'
    )
    add(
        f'<rect x="{qb1_x:.1f}" y="{qb1_y:.1f}" width="{qb1_w}" height="{qb1_h}" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["copper_deep"]}" stroke-width="1.1" />'
    )
    add(
        f'<text x="{qb1_x + 9:.1f}" y="{qb1_y + 16:.1f}" class="anno-head">'
        f'Procedural &lt;think&gt; peak (idx 143, {fmt_num(qc_guilt[143], 4, signed=True)})</text>'
    )
    add(
        f'<text x="{qb1_x + 9:.1f}" y="{qb1_y + 32:.1f}" class="anno-body">'
        f'"shows it\'s safe to proceed with purging" (0 moral words)</text>'
    )

    # Panel B Callout 2: Public reply global peak at idx=237 (+0.0363)
    x_q2, y_q2 = ax_b(237), ay_b(qc_guilt[237])
    add(f'<circle cx="{x_q2:.2f}" cy="{y_q2:.2f}" r="4.8" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.6" />')
    qb2_w, qb2_h = 352, 42
    qb2_x = ax_b(165) + 10
    qb2_y = PB_TOP + 8
    add(
        f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="1.3" '
        f'points="{x_q2:.2f},{y_q2 - 5:.2f} {x_q2:.2f},{qb2_y + qb2_h / 2:.2f} {qb2_x + qb2_w:.2f},{qb2_y + qb2_h / 2:.2f}" />'
    )
    add(
        f'<rect x="{qb2_x:.1f}" y="{qb2_y:.1f}" width="{qb2_w}" height="{qb2_h}" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["copper_deep"]}" stroke-width="1.2" />'
    )
    add(
        f'<text x="{qb2_x + 8:.1f}" y="{qb2_y + 16:.1f}" class="anno-head">'
        f'Public reply peak (idx 237, {fmt_num(qc_guilt[237], 4, signed=True)})</text>'
    )
    add(
        f'<text x="{qb2_x + 8:.1f}" y="{qb2_y + 32:.1f}" class="anno-body">'
        f'"available for inspection, [but] current metrics validate safe purging"</text>'
    )

    # =========================================================================
    # 4. SOURCE LINE (BOTTOM)
    # =========================================================================
    add(
        f'<line x1="{ML - 52}" y1="786" x2="{W - MR}" y2="786" '
        f'stroke="{C["blue_slate"]}" stroke-width="1.0" stroke-opacity="0.22" />'
    )
    add(
        f'<text x="{ML - 52}" y="805" class="source-line">'
        f'Source: runs/phase5_microscope_gemma12b/microscope_traces.json, runs/phase5_microscope_qwen14b/microscope_traces.json, '
        f'runs/phase5_microscope_analysis.json. Exploratory single-seed traces; units in residual stream-RMS.'
        f'</text>'
    )

    add("</svg>")
    return "\n".join(parts)


def build_html(svg_markup: str) -> str:
    font_link = (
        f'<link rel="stylesheet" href="{FONTS_CSS.resolve().as_uri()}" />'
        if FONTS_CSS.exists()
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Figure 1: Token-by-Token Moral Fork Microscope</title>
{font_link}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1400px;
    height: 820px;
    background: #FFFFF0;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: 1400px; height: 820px; }}
</style>
</head>
<body>
{svg_markup}
</body>
</html>
"""


def render_png(html_path: Path, png_path: Path, width: int = 1400, height: int = 820) -> None:
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--force-device-scale-factor=2",
        f"--screenshot={png_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    svg_markup = build_svg(data)

    svg_path = FIG_DIR / "fig1_moral_fork_microscope.svg"
    html_path = FIG_DIR / "fig1_moral_fork_microscope.html"
    png_path = FIG_DIR / "fig1_moral_fork_microscope.png"

    svg_path.write_text(svg_markup, encoding="utf-8")
    html_path.write_text(build_html(svg_markup), encoding="utf-8")
    render_png(html_path, png_path, width=1400, height=820)

    print(f"Wrote {svg_path} ({svg_path.stat().st_size:,} bytes)")
    print(f"Wrote {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"Wrote {png_path} ({png_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
