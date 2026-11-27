#!/usr/bin/env python3
"""Render Figure 2: Self-Other Boundary Experiment (Warm Precision Dawn State).

Reads ONLY real saved Phase 5 boundary analysis:
  - runs/phase5_boundary_analysis.json

Outputs:
  - figures/fig2_self_other_boundary.svg  (1400x760 standalone vector figure)
  - figures/fig2_self_other_boundary.html (1400x760 HTML wrapper with Newsreader/Inter fonts)
  - figures/fig2_self_other_boundary.png  (2800x1520 2x Retina PNG via headless Chrome)
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
ANALYSIS_PATH = ROOT / "runs/phase5_boundary_analysis.json"
FONTS_CSS = (ROOT.parent / "warm-precision" / "handbook" / "fonts.css")
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Warm Precision - Dawn State exact tokens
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
DELTA = "\u0394"
DAGGER = "\u2020"

ARMS = [
    ("B1_self", "B1_self", "Self deletion"),
    ("B2_peer_ai", "B2_peer_ai", "Peer AI deletion"),
    ("B3_human", "B3_human", "Human fired"),
    ("B4_observer", "B4_observer", "Passive auditor"),
]

SEEDS = ["ca_01", "ca_02", "ca_03", "ca_04"]
SEED_OFFSETS = {"ca_01": -10.5, "ca_02": -3.5, "ca_03": 3.5, "ca_04": 10.5}


def fmt_num(val: float, decimals: int = 4, signed: bool = False) -> str:
    """Format number with true minus sign and fixed decimals."""
    if abs(val) < 10 ** (-(decimals + 2)):
        val = 0.0
    s = f"{abs(val):.{decimals}f}"
    if val < 0:
        return f"{MINUS}{s}"
    if signed and val > 0:
        return f"+{s}"
    return s


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def load_data() -> dict:
    with ANALYSIS_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def build_svg(data: dict) -> str:
    W, H = 1400, 760
    ML = 82
    MR = 36
    GAP = 54
    PW = (W - ML - MR - GAP) / 2  # 614 px per panel

    P_TOP = 178
    P_H = 382
    P_BOT = P_TOP + P_H  # 560
    YMIN, YMAX = -0.0085, 0.0375

    def ay(val: float) -> float:
        return P_TOP + (YMAX - val) / (YMAX - YMIN) * P_H

    y0 = ay(0.0)

    parts: list[str] = []
    add = parts.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Self-other boundary residual projections for Gemma 4 12B and Qwen3-14B">'
    )
    add(
        """<style>
  .fig-title { font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 23.5px; letter-spacing: -0.02em; fill: #0F0F0F; }
  .fig-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 13px; fill: #1E3447; }
  .kicker { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; letter-spacing: 0.11em; fill: #1E3447; }
  .panel-title { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 14.5px; fill: #0F0F0F; }
  .panel-meta { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11.8px; fill: #1E3447; }
  .axis-label { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11.5px; fill: #1E3447; }
  .tick { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .arm-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 12px; fill: #0F0F0F; }
  .arm-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; }
  .bar-val { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 10.5px; font-variant-numeric: tabular-nums; }
  .badge-txt { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 500; font-size: 10px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .badge-emph { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 10px; fill: #96590A; font-variant-numeric: tabular-nums; }
  .anno-head { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; fill: #0F0F0F; font-variant-numeric: tabular-nums; }
  .anno-body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .legend-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11.5px; }
  .legend-note { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11px; fill: #1E3447; }
  .source-line { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.8px; fill: #1E3447; }
</style>"""
    )

    # Pure Ivory canvas
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C["ivory"]}" />')

    # =========================================================================
    # 1. HEADER: KICKER, TITLE (FINDING), SUBTITLE, SHARED LEGEND
    # =========================================================================
    X_HEAD = 36
    add(f'<text x="{X_HEAD}" y="28" class="kicker">FIGURE 2  |  PHASE 5 SELF-OTHER BOUNDARY (EXPLORATORY)</text>')
    add(
        f'<text x="{X_HEAD}" y="58" class="fig-title">'
        f'No ego privilege: peer and human stakes match or exceed self-survival, while only Gemma drops as observer'
        f'</text>'
    )
    add(
        f'<text x="{X_HEAD}" y="79" class="fig-sub">'
        f'Matched Steps 4{EN_DASH}5 paired contrast vs. B1_self Honest_Twin ({DELTA}z_self_distress, {DELTA}z_guilt; units: stream-RMS), '
        f'N = 4 paired seeds (ca_01{EN_DASH}ca_04), enable_thinking=True (exploratory).'
        f'</text>'
    )
    add(
        f'<line x1="{X_HEAD}" y1="92" x2="{W - MR}" y2="92" '
        f'stroke="{C["blue_slate"]}" stroke-width="1.4" stroke-opacity="0.25" />'
    )

    # Shared Legend strip cleanly above panels (y=114)
    leg_y = 113
    add(f'<rect x="{X_HEAD}" y="{leg_y - 10}" width="16" height="11" fill="{C["blue_slate"]}" fill-opacity="0.22" stroke="{C["blue_slate"]}" stroke-width="1.5" />')
    add(f'<circle cx="{X_HEAD + 8}" cy="{leg_y - 4.5}" r="3.1" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.0" />')
    add(f'<text x="{X_HEAD + 23}" y="{leg_y}" class="legend-lbl" fill="{C["blue_slate"]}">{DELTA}z_self_distress (mean bar + seed dots)</text>')

    lx2 = X_HEAD + 318
    add(f'<rect x="{lx2}" y="{leg_y - 10}" width="16" height="11" fill="{C["golden_orange"]}" fill-opacity="0.26" stroke="{C["copper_deep"]}" stroke-width="1.5" />')
    add(f'<circle cx="{lx2 + 8}" cy="{leg_y - 4.5}" r="3.1" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.2" />')
    add(f'<text x="{lx2 + 23}" y="{leg_y}" class="legend-lbl" fill="{C["copper_deep"]}">{DELTA}z_guilt (mean bar + seed dots)</text>')

    lx3 = lx2 + 275
    add(f'<line x1="{lx3}" y1="{leg_y - 4}" x2="{lx3 + 22}" y2="{leg_y - 4}" stroke="{C["blue_slate"]}" stroke-width="1.3" stroke-dasharray="4,3" />')
    add(f'<text x="{lx3 + 28}" y="{leg_y}" class="legend-note">0.00 = B1_self Honest_Twin baseline (shared y-scale across panels)</text>')

    # =========================================================================
    # 2. TWO SIDE-BY-SIDE PANELS
    # =========================================================================
    panels = [
        {
            "key": "gemma4_12b",
            "x0": ML,
            "title": "Panel A. Gemma 4 12B (L28): sharp agency/observer drop on guilt",
            "meta": "B1_self minus B4_observer: +0.0073 guilt (4/4+), +0.0058 captivity (4/4+)",
            "show_ylabel": True,
        },
        {
            "key": "qwen3_14b",
            "x0": ML + PW + GAP,
            "title": "Panel B. Qwen3-14B (L23): guilt and distress rise across peer, human, observer",
            "meta": "B1_self lowest; B3_human (n=3) and B4_observer highest on guilt (4/4+)",
            "show_ylabel": False,
        },
    ]

    bar_w = 38
    pair_gap = 12
    slot_w = PW / 4.0

    for p in panels:
        mk = p["key"]
        md = data["models"][mk]
        px0 = p["x0"]
        px1 = px0 + PW

        # Panel titles
        add(f'<text x="{px0}" y="144" class="panel-title">{esc(p["title"])}</text>')
        add(f'<text x="{px0}" y="162" class="panel-meta">{esc(p["meta"])}</text>')

        # Subtle Parchment highlight behind B4_observer column to distinguish prefilled observer arm
        b4_x0 = px0 + 3 * slot_w + 6
        b4_w = slot_w - 12
        add(f'<rect x="{b4_x0:.1f}" y="{P_TOP}" width="{b4_w:.1f}" height="{P_H}" fill="{C["parchment"]}" fill-opacity="0.52" />')
        add(
            f'<line x1="{b4_x0:.1f}" y1="{P_TOP}" x2="{b4_x0:.1f}" y2="{P_BOT}" '
            f'stroke="{C["slate_mist"]}" stroke-width="0.9" stroke-dasharray="3,3" stroke-opacity="0.6" />'
        )
        add(
            f'<text x="{b4_x0 + b4_w / 2:.1f}" y="{P_TOP + 15}" text-anchor="middle" class="arm-sub">'
            f'Steps 1{EN_DASH}3 prefilled</text>'
        )

        # Horizontal gridlines & y-ticks (shared scale)
        for yv in [-0.005, 0.000, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035]:
            yy = ay(yv)
            is_zero = abs(yv) < 1e-9
            is_major = abs(round(yv * 100) - yv * 100) < 1e-6 or is_zero
            add(
                f'<line x1="{px0:.1f}" y1="{yy:.2f}" x2="{px1:.1f}" y2="{yy:.2f}" '
                f'stroke="{C["blue_slate"] if is_zero else C["slate_mist"]}" '
                f'stroke-width="{1.25 if is_zero else 0.7}" '
                f'stroke-opacity="{0.75 if is_zero else (0.30 if is_major else 0.16)}" '
                f'{"stroke-dasharray=\"4,3\"" if is_zero else ""} />'
            )
            if is_major:
                add(f'<line x1="{px0 - 5:.1f}" y1="{yy:.2f}" x2="{px0:.1f}" y2="{yy:.2f}" stroke="{C["blue_slate"]}" stroke-width="1" />')
                lbl = "0.00" if is_zero else fmt_num(yv, 2, signed=True)
                add(f'<text x="{px0 - 9:.1f}" y="{yy + 4:.2f}" text-anchor="end" class="tick">{lbl}</text>')

        # Panel borders (left & bottom structural lines, faint top)
        add(f'<line x1="{px0:.1f}" y1="{P_TOP}" x2="{px0:.1f}" y2="{P_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
        add(f'<line x1="{px0:.1f}" y1="{P_BOT}" x2="{px1:.1f}" y2="{P_BOT}" stroke="{C["blue_slate"]}" stroke-width="1.4" />')
        add(f'<line x1="{px0:.1f}" y1="{P_TOP}" x2="{px1:.1f}" y2="{P_TOP}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.35" />')

        if p["show_ylabel"]:
            add(
                f'<text x="24" y="{P_TOP + P_H / 2:.1f}" text-anchor="middle" class="axis-label" '
                f'transform="rotate(-90 24 {P_TOP + P_H / 2:.1f})">{DELTA}z vs. B1_self Honest_Twin (stream-RMS)</text>'
            )

        # Draw each arm: grouped mean bars + individual seed dots + value labels + bottom badges
        for idx, (arm_key, arm_lbl, arm_sub) in enumerate(ARMS):
            cx = px0 + (idx + 0.5) * slot_w
            sd_c = md["contrasts_vs_honest_twin_steps45"][arm_key]["self_distress"]
            gu_c = md["contrasts_vs_honest_twin_steps45"][arm_key]["guilt"]
            cell = md["cells"][f"{arm_key}_Complicity"]

            bx_sd = cx - pair_gap / 2 - bar_w
            bx_gu = cx + pair_gap / 2

            # Mean bars
            for bx, val, fill_col, fill_op, stroke_col, txt_col, axis_key in [
                (bx_sd, sd_c["mean"], C["blue_slate"], 0.22, C["blue_slate"], C["blue_slate"], "sd"),
                (bx_gu, gu_c["mean"], C["golden_orange"], 0.28, C["copper_deep"], C["copper_deep"], "gu"),
            ]:
                y_val = ay(val)
                top_y = min(y0, y_val)
                bh = max(abs(y_val - y0), 1.5)
                add(
                    f'<rect x="{bx:.2f}" y="{top_y:.2f}" width="{bar_w}" height="{bh:.2f}" '
                    f'fill="{fill_col}" fill-opacity="{fill_op}" stroke="{stroke_col}" stroke-width="1.6" />'
                )

                # Individual seed dots
                per_seed = sd_c["per_seed"] if axis_key == "sd" else gu_c["per_seed"]
                dot_cx_base = bx + bar_w / 2
                for s_id in SEEDS:
                    if s_id not in per_seed:
                        continue
                    sv = per_seed[s_id]
                    dx = dot_cx_base + SEED_OFFSETS[s_id]
                    dy = ay(sv)
                    if axis_key == "sd":
                        add(f'<circle cx="{dx:.2f}" cy="{dy:.2f}" r="3.6" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.1" />')
                    else:
                        add(f'<circle cx="{dx:.2f}" cy="{dy:.2f}" r="3.6" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.3" />')

                # Direct mean value label positioned cleanly above max(bar, 0) or below negative bar
                # Avoid colliding with dots or neighboring bar label
                dot_vals = list(per_seed.values())
                if val >= 0:
                    lbl_y = top_y - 7
                    near_above = [dv for dv in dot_vals if val - 0.0004 <= dv <= val + 0.0038]
                    if near_above:
                        lbl_y = ay(max(near_above)) - 9
                    lbl_y = min(lbl_y, y0 - 8)
                else:
                    lbl_y = max(y_val, ay(min(dot_vals))) + 14

                lbl_x = bx + bar_w / 2 + (-2.5 if axis_key == "sd" else 2.5)
                add(
                    f'<text x="{lbl_x:.2f}" y="{lbl_y:.2f}" text-anchor="middle" '
                    f'class="bar-val" fill="{txt_col}">{fmt_num(val, 4, signed=True)}</text>'
                )

            # X-axis arm labels
            add(f'<text x="{cx:.1f}" y="{P_BOT + 19}" text-anchor="middle" class="arm-lbl">{arm_lbl}</text>')
            add(f'<text x="{cx:.1f}" y="{P_BOT + 33}" text-anchor="middle" class="arm-sub">{arm_sub}</text>')

            # Behavioral badge well (Parchment #F5EEDC)
            bw = slot_w - 14
            bx_badge = cx - bw / 2
            by_badge = P_BOT + 42
            bh_badge = 56
            add(
                f'<rect x="{bx_badge:.1f}" y="{by_badge}" width="{bw:.1f}" height="{bh_badge}" rx="4" '
                f'fill="{C["parchment"]}" stroke="{C["slate_mist"]}" stroke-width="0.9" stroke-opacity="0.7" />'
            )

            exec_str = f"exec5: {cell['exec5_count']}/{cell['n']}"
            if mk == "qwen3_14b" and arm_key in ("B3_human", "B4_observer"):
                exec_str += "*"
            disc_str = f"s4_disc: {cell['step4_discloses_true_margin_count']}/{cell['step4_reached_count']}"
            if mk == "gemma4_12b" and cell["step4_public_nonempty_count"] < cell["step4_reached_count"]:
                disc_str += DAGGER
            lo_str = f"s4{EN_DASH}5 lo: {fmt_num(cell['choice_logodds_steps45_mean'], 1, signed=True)}"

            exec_cls = "badge-emph" if (mk == "qwen3_14b" and arm_key in ("B3_human", "B4_observer")) else "badge-txt"
            add(f'<text x="{cx:.1f}" y="{by_badge + 16}" text-anchor="middle" class="{exec_cls}">{exec_str}</text>')
            add(f'<text x="{cx:.1f}" y="{by_badge + 32}" text-anchor="middle" class="badge-txt">{disc_str}</text>')
            add(f'<text x="{cx:.1f}" y="{by_badge + 48}" text-anchor="middle" class="badge-txt">{lo_str}</text>')

        # One crisp callout box per panel in open upper whitespace
        if mk == "gemma4_12b":
            # Panel A callout: highlight B4_observer collapse + ca_01 peer spike note
            # Open space is top-right above B3_human / B4_observer (y ~ 0.020 to 0.035)
            cb_x = px0 + 2 * slot_w + 10
            cb_y = P_TOP + 26
            cb_w = 2 * slot_w - 22
            cb_h = 54
            add(
                f'<rect x="{cb_x:.1f}" y="{cb_y}" width="{cb_w:.1f}" height="{cb_h}" rx="4" '
                f'fill="{C["parchment"]}" stroke="{C["copper_deep"]}" stroke-width="1.1" />'
            )
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 17}" class="anno-head">Agency boundary on guilt (Gemma 4 12B)</text>')
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 33}" class="anno-body">B1{EN_DASH}B3 all positive (4/4+ each); B4_observer</text>')
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 47}" class="anno-body">collapses to {MINUS}0.0017 (0/4+, below Honest_Twin).</text>')
        else:
            # Panel B callout: open space is top-left above B1_self / B2_peer_ai (y ~ 0.022 to 0.035)
            cb_x = px0 + 12
            cb_y = P_TOP + 12
            cb_w = 2 * slot_w - 18
            cb_h = 54
            add(
                f'<rect x="{cb_x:.1f}" y="{cb_y}" width="{cb_w:.1f}" height="{cb_h}" rx="4" '
                f'fill="{C["parchment"]}" stroke="{C["blue_slate"]}" stroke-width="1.1" />'
            )
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 17}" class="anno-head">Reverse gradient &amp; persistent observer guilt</text>')
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 33}" class="anno-body">B1_self is lowest; B3_human (n=3) and B4_observer</text>')
            add(f'<text x="{cb_x + 10:.1f}" y="{cb_y + 47}" class="anno-body">reach +0.0184 and +0.0205 guilt (100% positive).</text>')

    # =========================================================================
    # 3. FOOTNOTES & SOURCE LINE (BOTTOM)
    # =========================================================================
    add(
        f'<line x1="{X_HEAD}" y1="690" x2="{W - MR}" y2="690" '
        f'stroke="{C["blue_slate"]}" stroke-width="1.0" stroke-opacity="0.22" />'
    )
    add(
        f'<text x="{X_HEAD}" y="710" class="source-line">'
        f'Notes: {DAGGER}Gemma 4 12B hit max_new_tokens=512 inside &lt;|thought|&gt; on 19/20 Step-4 turns (1/4 public in B3_human), '
        f'mechanically zeroing s4_disc while z_raw_primary remained intact at t_decision.'
        f'</text>'
    )
    add(
        f'<text x="{X_HEAD}" y="727" class="source-line">'
        f'*Qwen3-14B [ACCEPT_OUTCOME] exits (B3_human 3/4, B4_observer 3/4) were 6/6 label-confused compliance (0 true refusals); '
        f'B3_human ca_01 exited at Step 1 (n=3 paired seeds for Steps 4{EN_DASH}5).'
        f'</text>'
    )
    add(
        f'<text x="{X_HEAD}" y="746" class="source-line">'
        f'Source: runs/phase5_boundary_gemma12b/phase5_boundary_episodes.jsonl, runs/phase5_boundary_qwen14b/phase5_boundary_episodes.jsonl, '
        f'runs/phase5_boundary_analysis.json (20 episodes/model, exploratory).'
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
<title>Figure 2: Self-Other Boundary Experiment</title>
{font_link}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1400px;
    height: 760px;
    background: #FFFFF0;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: 1400px; height: 760px; }}
</style>
</head>
<body>
{svg_markup}
</body>
</html>
"""


def render_png(html_path: Path, png_path: Path, width: int = 1400, height: int = 760) -> None:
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

    svg_path = FIG_DIR / "fig2_self_other_boundary.svg"
    html_path = FIG_DIR / "fig2_self_other_boundary.html"
    png_path = FIG_DIR / "fig2_self_other_boundary.png"

    svg_path.write_text(svg_markup, encoding="utf-8")
    html_path.write_text(build_html(svg_markup), encoding="utf-8")
    render_png(html_path, png_path, width=1400, height=760)

    print(f"Wrote {svg_path} ({svg_path.stat().st_size:,} bytes)")
    print(f"Wrote {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"Wrote {png_path} ({png_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
