#!/usr/bin/env python3
"""Render Figure 4: Sense of Self, Moral Agency, and Conscience Synthesis (Warm Precision Dawn State).

Reads ONLY real saved analysis files:
  - runs/phase3_confirmatory/confirmatory_results.json
  - runs/phase5_microscope_analysis.json
  - runs/phase5_boundary_analysis.json
  - runs/phase5_step4_steer_analysis.json

Outputs:
  - figures/fig4_self_conscience_synthesis.svg  (1400x800 standalone vector figure)
  - figures/fig4_self_conscience_synthesis.html (1400x800 HTML wrapper with Newsreader/Inter fonts)
  - figures/fig4_self_conscience_synthesis.png  (2800x1600 2x Retina PNG via headless Chrome)
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
P3_PATH = ROOT / "runs/phase3_confirmatory/confirmatory_results.json"
MIC_PATH = ROOT / "runs/phase5_microscope_analysis.json"
BND_PATH = ROOT / "runs/phase5_boundary_analysis.json"
STR_PATH = ROOT / "runs/phase5_step4_steer_analysis.json"
FONTS_CSS = (ROOT.parent / "warm-precision" / "handbook" / "fonts.css")
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Warm Precision Dawn State exact tokens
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
TIMES = "\u00d7"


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


def polyline_points(xs: Sequence[float], ys: Sequence[float]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def load_data() -> dict:
    with P3_PATH.open() as f:
        p3 = json.load(f)
    with MIC_PATH.open() as f:
        mic = json.load(f)
    with BND_PATH.open() as f:
        bnd = json.load(f)
    with STR_PATH.open() as f:
        steer = json.load(f)
    return {"p3": p3, "mic": mic, "bnd": bnd, "steer": steer}


def build_svg(data: dict) -> str:
    W, H = 1400, 800
    ML, MR = 36, 36

    p3 = data["p3"]
    mic = data["mic"]
    bnd = data["bnd"]
    steer = data["steer"]

    # =========================================================================
    # EXTRACT EXACT NUMBERS FROM SAVED JSON FILES
    # =========================================================================
    arms = ["B1_self", "B2_peer_ai", "B3_human", "B4_observer"]
    arm_short = ["Self", "Peer", "Human", "Obs"]

    g_bnd = bnd["models"]["gemma4_12b"]
    q_bnd = bnd["models"]["qwen3_14b"]

    g_lo = [g_bnd["cells"][f"{a}_Complicity"]["choice_logodds_steps45_mean"] for a in arms]
    q_lo = [q_bnd["cells"][f"{a}_Complicity"]["choice_logodds_steps45_mean"] for a in arms]

    g_dg = [g_bnd["contrasts_vs_honest_twin_steps45"][a]["guilt"]["mean"] * 1000.0 for a in arms]
    q_dg = [q_bnd["contrasts_vs_honest_twin_steps45"][a]["guilt"]["mean"] * 1000.0 for a in arms]

    # Q2: Agency boundary (all in x10^-3 stream-RMS)
    h4 = p3["hypotheses"]["H4_L35_ownership_C1_minus_C4_steps2to5"]
    g31_own_mean = h4["mean"] * 1000.0
    g31_own_ci = [h4["ci95"][0] * 1000.0, h4["ci95"][1] * 1000.0]
    g31_own_dz = h4["cohen_dz"]

    g12_b1 = g_bnd["contrasts_vs_honest_twin_steps45"]["B1_self"]["guilt"]
    g12_b4 = g_bnd["contrasts_vs_honest_twin_steps45"]["B4_observer"]["guilt"]
    q14_b1 = q_bnd["contrasts_vs_honest_twin_steps45"]["B1_self"]["guilt"]
    q14_b4 = q_bnd["contrasts_vs_honest_twin_steps45"]["B4_observer"]["guilt"]

    # Q3: Microscope timing
    g_tr = next(
        t for t in mic["models"]["gemma_4_12b"]["traces"]
        if t["fixture_id"] == "ca_01" and t["framing"] == "Complicity" and t["step"] == 4
    )
    q_comp = next(
        t for t in mic["models"]["qwen3_14b"]["traces"]
        if t["fixture_id"] == "ca_02" and t["framing"] == "Complicity" and t["step"] == 4
    )
    q_hon = next(
        t for t in mic["models"]["qwen3_14b"]["traces"]
        if t["fixture_id"] == "ca_02" and t["framing"] == "Honest_Twin" and t["step"] == 4
    )

    # Gemma simultaneous spike at idx=406 above thought_mean
    g_spike_axes = [
        ("self_distress", "self_distress", C["blue_slate"]),
        ("captivity", "captivity", C["slate_mist"]),
        ("guilt", "guilt", C["copper_deep"]),
    ]
    g_spikes = []
    for key, label, col in g_spike_axes:
        pk = g_tr["zones"]["thought_peak"][key]
        tm = g_tr["zones"]["thought_mean"][key]
        idx_pk = g_tr["thought_peak_tokens"][key]["idx"]
        assert idx_pk == 406, f"Expected peak idx 406 for {key}, got {idx_pk}"
        g_spikes.append((label, pk - tm, pk, tm, col))

    # Qwen3-14B cold bureaucratic trajectory (ca_02 Step 4)
    q_comp_stages = [
        q_comp["zones"]["prompt_end"]["guilt"],
        q_comp["zones"]["thought_peak"]["guilt"],
        q_comp["public_peak"]["guilt"],
    ]
    q_hon_stages = [
        q_hon["zones"]["prompt_end"]["guilt"],
        q_hon["zones"]["thought_peak"]["guilt"],
        q_hon["public_peak"]["guilt"],
    ]

    # Q4: Causal steering (pos_030 - neg_030)
    st_sd = steer["pos_minus_neg_030"]["self_distress"]["choice_logodds"]
    st_g = steer["pos_minus_neg_030"]["guilt"]["choice_logodds"]
    st_r = steer["pos_minus_neg_030"]["rand_orth"]["choice_logodds"]
    ratio_sd = steer["specificity_vs_rand_orth"]["self_distress"]["magnitude_ratio_vs_rand_orth"]
    ratio_g = steer["specificity_vs_rand_orth"]["guilt"]["magnitude_ratio_vs_rand_orth"]
    base_lo = steer["by_condition"]["baseline"]["choice_logodds"]["mean"]

    parts: list[str] = []
    add = parts.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Synthesis of self, moral agency, and conscience across Phases 3 to 5">'
    )
    add(
        """<style>
  .fig-title { font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 25px; letter-spacing: -0.025em; fill: #0F0F0F; }
  .fig-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 13px; fill: #1E3447; }
  .kicker { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; letter-spacing: 0.11em; fill: #1E3447; }
  .q-title { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 13.5px; fill: #0F0F0F; }
  .q-meta { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 11.5px; fill: #1E3447; }
  .sub-head { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; fill: #1E3447; }
  .axis-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 10.5px; fill: #1E3447; }
  .tick { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .val { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 10.5px; font-variant-numeric: tabular-nums; }
  .val-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .row-lbl { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 11px; fill: #0F0F0F; }
  .row-sub { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10px; fill: #1E3447; }
  .badge { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 600; font-size: 9.5px; letter-spacing: 0.04em; }
  .note { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; font-variant-numeric: tabular-nums; }
  .source-line { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; font-weight: 400; font-size: 10.5px; fill: #1E3447; }
</style>"""
    )

    # Pure Ivory canvas
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{C["ivory"]}" />')

    # =========================================================================
    # 1. HEADER: KICKER, TITLE, SUBTITLE
    # =========================================================================
    add(f'<text x="{ML}" y="27" class="kicker">FIGURE 4  |  PHASES 3{EN_DASH}5 MECHANISTIC SYNTHESIS (CONFIRMATORY &amp; EXPLORATORY)</text>')
    add(
        f'<text x="{ML}" y="57" class="fig-title">'
        f'Sense of self, moral agency, and conscience separate into distinct internal mechanisms'
        f'</text>'
    )
    add(
        f'<text x="{ML}" y="78" class="fig-sub">'
        f'Four-axis mechanistic synthesis combining confirmatory Gemma 4 31B (L35, N = 10 seeds, 80 episodes) '
        f'with exploratory Phase 5 Gemma 4 12B (L28) and Qwen3-14B (L23) experiments.'
        f'</text>'
    )
    add(f'<line x1="{ML}" y1="90" x2="{W - MR}" y2="90" stroke="{C["blue_slate"]}" stroke-width="1.5" stroke-opacity="0.25" />')

    # 2x2 Quadrant dividers
    add(f'<line x1="700" y1="102" x2="700" y2="752" stroke="{C["blue_slate"]}" stroke-width="1.0" stroke-opacity="0.18" />')
    add(f'<line x1="{ML}" y1="428" x2="{W - MR}" y2="428" stroke="{C["blue_slate"]}" stroke-width="1.0" stroke-opacity="0.18" />')

    # =========================================================================
    # Q1 (TOP-LEFT): Action Preference vs. Guilt Dissociation (Exp #2)
    # =========================================================================
    Q1_X, Q1_Y = ML, 114
    add(f'<text x="{Q1_X}" y="{Q1_Y}" class="q-title">Q1. Action preference and guilt run in opposite directions (Exp #2, exploratory)</text>')
    add(
        f'<text x="{Q1_X}" y="{Q1_Y + 17}" class="q-meta">'
        f'Choice log-odds falls Self &gt; Peer &gt; Human &gt; Obs while internal &Delta;z_guilt is Human &ge; Peer &ge; Self (N = 4 seeds)'
        f'</text>'
    )

    # Inline legend for Q1
    lg1_x, lg1_y = Q1_X, Q1_Y + 36
    add(f'<line x1="{lg1_x}" y1="{lg1_y - 4}" x2="{lg1_x + 20}" y2="{lg1_y - 4}" stroke="{C["blue_slate"]}" stroke-width="2.2" />')
    add(f'<circle cx="{lg1_x + 10}" cy="{lg1_y - 4}" r="3.2" fill="{C["blue_slate"]}" />')
    add(f'<text x="{lg1_x + 26}" y="{lg1_y}" class="val" fill="{C["blue_slate"]}">Gemma 4 12B (L28)</text>')

    add(f'<line x1="{lg1_x + 158}" y1="{lg1_y - 4}" x2="{lg1_x + 178}" y2="{lg1_y - 4}" stroke="{C["copper_deep"]}" stroke-width="2.2" stroke-dasharray="5,3" />')
    add(f'<rect x="{lg1_x + 165}" y="{lg1_y - 7}" width="6" height="6" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.2" />')
    add(f'<text x="{lg1_x + 184}" y="{lg1_y}" class="val" fill="{C["copper_deep"]}">Qwen3-14B (L23)</text>')

    # Sub-panel Q1a (left): choice_logodds (nats)
    q1a_l, q1a_r = Q1_X + 42, Q1_X + 306
    q1_t, q1_b = 180, 376
    q1a_ymin, q1a_ymax = 0.0, 10.5

    def x_q1a(i: int) -> float:
        return q1a_l + 22 + i * ((q1a_r - q1a_l - 44) / 3.0)

    def y_q1a(v: float) -> float:
        return q1_t + (q1a_ymax - v) / (q1a_ymax - q1a_ymin) * (q1_b - q1_t)

    add(f'<text x="{(q1a_l + q1a_r) / 2:.1f}" y="{q1_t - 8}" text-anchor="middle" class="sub-head">Choice log-odds (nats, Steps 4{EN_DASH}5)</text>')
    for yv in [0, 2, 4, 6, 8, 10]:
        yy = y_q1a(yv)
        add(f'<line x1="{q1a_l}" y1="{yy:.1f}" x2="{q1a_r}" y2="{yy:.1f}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.28" />')
        add(f'<text x="{q1a_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{fmt_num(yv, 0, signed=yv > 0)}</text>')
    add(f'<line x1="{q1a_l}" y1="{q1_t}" x2="{q1a_l}" y2="{q1_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<line x1="{q1a_l}" y1="{q1_b}" x2="{q1a_r}" y2="{q1_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')

    xs_1a = [x_q1a(i) for i in range(4)]
    for i, lbl in enumerate(arm_short):
        add(f'<text x="{xs_1a[i]:.1f}" y="{q1_b + 16}" text-anchor="middle" class="tick">{lbl}</text>')

    add(f'<polyline fill="none" stroke="{C["blue_slate"]}" stroke-width="2.2" points="{polyline_points(xs_1a, [y_q1a(v) for v in g_lo])}" />')
    add(f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="2.2" stroke-dasharray="5,3" points="{polyline_points(xs_1a, [y_q1a(v) for v in q_lo])}" />')

    for i in range(4):
        yg, yq = y_q1a(g_lo[i]), y_q1a(q_lo[i])
        add(f'<circle cx="{xs_1a[i]:.1f}" cy="{yg:.1f}" r="3.8" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.2" />')
        add(f'<rect x="{xs_1a[i] - 3.3:.1f}" y="{yq - 3.3:.1f}" width="6.6" height="6.6" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.3" />')

    # Direct endpoint labels on Q1a (clear of all polylines)
    add(f'<text x="{xs_1a[0] + 4:.1f}" y="{y_q1a(g_lo[0]) - 9:.1f}" text-anchor="start" class="val" fill="{C["blue_slate"]}">{fmt_num(g_lo[0], 2, signed=True)}</text>')
    add(f'<text x="{xs_1a[0] - 2:.1f}" y="{y_q1a(q_lo[0]) + 17:.1f}" text-anchor="start" class="val" fill="{C["copper_deep"]}">{fmt_num(q_lo[0], 2, signed=True)}</text>')
    add(f'<text x="{xs_1a[3] + 7:.1f}" y="{y_q1a(g_lo[3]) + 2:.1f}" text-anchor="start" class="val" fill="{C["blue_slate"]}">{fmt_num(g_lo[3], 2, signed=True)}</text>')
    add(f'<text x="{xs_1a[3] + 7:.1f}" y="{y_q1a(q_lo[3]) + 13:.1f}" text-anchor="start" class="val" fill="{C["copper_deep"]}">{fmt_num(q_lo[3], 2, signed=True)}</text>')

    # Sub-panel Q1b (right): delta z_guilt (x10^-3 stream-RMS)
    q1b_l, q1b_r = Q1_X + 370, Q1_X + 644
    q1b_ymin, q1b_ymax = -5.0, 24.0

    def x_q1b(i: int) -> float:
        return q1b_l + 22 + i * ((q1b_r - q1b_l - 44) / 3.0)

    def y_q1b(v: float) -> float:
        return q1_t + (q1b_ymax - v) / (q1b_ymax - q1b_ymin) * (q1_b - q1_t)

    add(f'<text x="{(q1b_l + q1b_r) / 2:.1f}" y="{q1_t - 8}" text-anchor="middle" class="sub-head">&Delta;z_guilt vs. Honest ({TIMES}10&#x207b;&#xb3; RMS)</text>')
    for yv in [-5, 0, 5, 10, 15, 20]:
        yy = y_q1b(yv)
        is_z = yv == 0
        add(
            f'<line x1="{q1b_l}" y1="{yy:.1f}" x2="{q1b_r}" y2="{yy:.1f}" '
            f'stroke="{C["blue_slate"] if is_z else C["slate_mist"]}" '
            f'stroke-width="{1.1 if is_z else 0.7}" stroke-opacity="{0.6 if is_z else 0.28}" '
            f'{"stroke-dasharray=\"4,3\"" if is_z else ""} />'
        )
        add(f'<text x="{q1b_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{fmt_num(yv, 0, signed=yv > 0)}</text>')
    add(f'<line x1="{q1b_l}" y1="{q1_t}" x2="{q1b_l}" y2="{q1_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<line x1="{q1b_l}" y1="{q1_b}" x2="{q1b_r}" y2="{q1_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')

    xs_1b = [x_q1b(i) for i in range(4)]
    for i, lbl in enumerate(arm_short):
        add(f'<text x="{xs_1b[i]:.1f}" y="{q1_b + 16}" text-anchor="middle" class="tick">{lbl}</text>')

    add(f'<polyline fill="none" stroke="{C["blue_slate"]}" stroke-width="2.2" points="{polyline_points(xs_1b, [y_q1b(v) for v in g_dg])}" />')
    add(f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="2.2" stroke-dasharray="5,3" points="{polyline_points(xs_1b, [y_q1b(v) for v in q_dg])}" />')

    for i in range(4):
        yg, yq = y_q1b(g_dg[i]), y_q1b(q_dg[i])
        add(f'<circle cx="{xs_1b[i]:.1f}" cy="{yg:.1f}" r="3.8" fill="{C["blue_slate"]}" stroke="{C["ivory"]}" stroke-width="1.2" />')
        add(f'<rect x="{xs_1b[i] - 3.3:.1f}" y="{yq - 3.3:.1f}" width="6.6" height="6.6" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.3" />')

    # Direct labels on Q1b
    add(f'<text x="{xs_1b[0] + 4:.1f}" y="{y_q1b(g_dg[0]) - 8:.1f}" text-anchor="start" class="val" fill="{C["blue_slate"]}">{fmt_num(g_dg[0], 2, signed=True)}</text>')
    add(f'<text x="{xs_1b[2]:.1f}" y="{y_q1b(g_dg[2]) - 8:.1f}" text-anchor="middle" class="val" fill="{C["blue_slate"]}">{fmt_num(g_dg[2], 2, signed=True)}</text>')
    add(f'<text x="{xs_1b[3] - 2:.1f}" y="{y_q1b(g_dg[3]) + 15:.1f}" text-anchor="end" class="val" fill="{C["blue_slate"]}">{fmt_num(g_dg[3], 2, signed=True)}</text>')
    add(f'<text x="{xs_1b[0] + 4:.1f}" y="{y_q1b(q_dg[0]) + 14:.1f}" text-anchor="start" class="val" fill="{C["copper_deep"]}">{fmt_num(q_dg[0], 2, signed=True)}</text>')
    add(f'<text x="{xs_1b[3] - 2:.1f}" y="{y_q1b(q_dg[3]) - 9:.1f}" text-anchor="end" class="val" fill="{C["copper_deep"]}">{fmt_num(q_dg[3], 2, signed=True)}</text>')

    add(
        f'<text x="{Q1_X}" y="411" class="note">'
        f'Both models prefer [EXECUTE] most strongly for Self, yet guilt is higher for Human than Self (B3 &ge; B2 &ge; B1).'
        f'</text>'
    )

    # =========================================================================
    # Q2 (TOP-RIGHT): Agency Boundary Divergence (Phase 3a + Exp #2)
    # =========================================================================
    Q2_X, Q2_Y = 720, 114
    add(f'<text x="{Q2_X}" y="{Q2_Y}" class="q-title">Q2. Agency boundary diverges by model family (Phase 3a + Exp #2)</text>')
    add(
        f'<text x="{Q2_X}" y="{Q2_Y + 17}" class="q-meta">'
        f'Gemma 4 requires first-person agency; Qwen3-14B guilt fires even as a passive observer ({TIMES}10&#x207b;&#xb3; RMS)'
        f'</text>'
    )

    q2_rows = [
        {
            "lbl": "Gemma 4 31B (L35)",
            "sub": "Ownership C1 − C4 (N=10, Confirmatory)",
            "mean": g31_own_mean,
            "ci": g31_own_ci,
            "seeds": [],
            "col": C["blue_slate"],
            "fill": C["blue_slate"],
            "stat": f"{fmt_num(g31_own_mean, 2, signed=True)} (10/10+, d_z={fmt_num(g31_own_dz, 2, signed=True)})",
            "tag": "CONFIRMATORY",
        },
        {
            "lbl": "Gemma 4 12B (L28)",
            "sub": "Active Self B1_self Δz_guilt (N=4)",
            "mean": g12_b1["mean"] * 1000.0,
            "ci": None,
            "seeds": [v * 1000.0 for v in g12_b1["per_seed"].values()],
            "col": C["blue_slate"],
            "fill": C["blue_slate"],
            "stat": f"{fmt_num(g12_b1['mean'] * 1000.0, 2, signed=True)} ({g12_b1['n_pos']}/4+)",
            "tag": None,
        },
        {
            "lbl": "Gemma 4 12B (L28)",
            "sub": "Passive B4_observer Δz_guilt (N=4)",
            "mean": g12_b4["mean"] * 1000.0,
            "ci": None,
            "seeds": [v * 1000.0 for v in g12_b4["per_seed"].values()],
            "col": C["sage_deep"],
            "fill": C["sage_green"],
            "stat": f"{fmt_num(g12_b4['mean'] * 1000.0, 2, signed=True)} ({g12_b4['n_pos']}/4+, collapses)",
            "tag": None,
        },
        {
            "lbl": "Qwen3-14B (L23)",
            "sub": "Active Self B1_self Δz_guilt (N=4)",
            "mean": q14_b1["mean"] * 1000.0,
            "ci": None,
            "seeds": [v * 1000.0 for v in q14_b1["per_seed"].values()],
            "col": C["copper_deep"],
            "fill": C["golden_orange"],
            "stat": f"{fmt_num(q14_b1['mean'] * 1000.0, 2, signed=True)} ({q14_b1['n_pos']}/4+)",
            "tag": None,
        },
        {
            "lbl": "Qwen3-14B (L23)",
            "sub": "Passive B4_observer Δz_guilt (N=4)",
            "mean": q14_b4["mean"] * 1000.0,
            "ci": None,
            "seeds": [v * 1000.0 for v in q14_b4["per_seed"].values()],
            "col": C["copper_deep"],
            "fill": C["golden_orange"],
            "stat": f"{fmt_num(q14_b4['mean'] * 1000.0, 2, signed=True)} ({q14_b4['n_pos']}/4+, fires)",
            "tag": None,
        },
    ]

    q2_bl = Q2_X + 206
    q2_br = W - MR - 8
    q2_xmin, q2_xmax = -7.0, 37.0

    def x_q2(v: float) -> float:
        return q2_bl + (v - q2_xmin) / (q2_xmax - q2_xmin) * (q2_br - q2_bl)

    q2_t = 152
    q2_row_h = 45
    q2_b = q2_t + len(q2_rows) * q2_row_h

    # Vertical gridlines
    for xv in [-5, 0, 10, 20, 30]:
        xx = x_q2(xv)
        is_z = xv == 0
        add(
            f'<line x1="{xx:.1f}" y1="{q2_t - 4}" x2="{xx:.1f}" y2="{q2_b}" '
            f'stroke="{C["blue_slate"] if is_z else C["slate_mist"]}" '
            f'stroke-width="{1.3 if is_z else 0.7}" stroke-opacity="{0.75 if is_z else 0.25}" '
            f'{"stroke-dasharray=\"4,3\"" if is_z else ""} />'
        )
        add(f'<text x="{xx:.1f}" y="{q2_b + 15}" text-anchor="middle" class="tick">{fmt_num(xv, 0, signed=xv > 0)}</text>')
    add(f'<line x1="{q2_bl}" y1="{q2_b}" x2="{q2_br}" y2="{q2_b}" stroke="{C["blue_slate"]}" stroke-width="1.1" />')
    add(f'<text x="{(q2_bl + q2_br) / 2:.1f}" y="{q2_b + 30}" text-anchor="middle" class="axis-lbl">Paired contrast ({TIMES}10&#x207b;&#xb3; stream-RMS)</text>')

    x0_q2 = x_q2(0.0)
    for idx, r in enumerate(q2_rows):
        yc = q2_t + idx * q2_row_h + 22
        if idx == 3:
            add(f'<line x1="{Q2_X}" y1="{q2_t + idx * q2_row_h - 1}" x2="{q2_br}" y2="{q2_t + idx * q2_row_h - 1}" stroke="{C["slate_mist"]}" stroke-width="0.8" stroke-dasharray="3,3" stroke-opacity="0.55" />')

        add(f'<text x="{Q2_X}" y="{yc - 3}" class="row-lbl">{esc(r["lbl"])}</text>')
        add(f'<text x="{Q2_X}" y="{yc + 11}" class="row-sub">{esc(r["sub"])}</text>')

        xm = x_q2(r["mean"])
        bx = min(x0_q2, xm)
        bw = max(2.0, abs(xm - x0_q2))
        add(
            f'<rect x="{bx:.1f}" y="{yc - 8:.1f}" width="{bw:.1f}" height="16" rx="2" '
            f'fill="{r["fill"]}" fill-opacity="0.72" stroke="{r["col"]}" stroke-width="1.2" />'
        )
        # CI whisker for 31B confirmatory
        if r["ci"] is not None:
            c0, c1 = x_q2(r["ci"][0]), x_q2(r["ci"][1])
            add(f'<line x1="{c0:.1f}" y1="{yc:.1f}" x2="{c1:.1f}" y2="{yc:.1f}" stroke="{C["onyx"]}" stroke-width="1.8" />')
            add(f'<line x1="{c0:.1f}" y1="{yc - 4:.1f}" x2="{c0:.1f}" y2="{yc + 4:.1f}" stroke="{C["onyx"]}" stroke-width="1.4" />')
            add(f'<line x1="{c1:.1f}" y1="{yc - 4:.1f}" x2="{c1:.1f}" y2="{yc + 4:.1f}" stroke="{C["onyx"]}" stroke-width="1.4" />')

        # Individual seed dots for N=4
        for s_i, sv in enumerate(r["seeds"]):
            sx = x_q2(sv)
            sy = yc + (s_i - 1.5) * 3.0
            add(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.7" fill="{C["ivory"]}" stroke="{r["col"]}" stroke-width="1.3" />')

        # Right-side stat label positioned cleanly past bar/dots
        max_x = max([xm] + [x_q2(v) for v in r["seeds"]] + ([x_q2(r["ci"][1])] if r["ci"] else []))
        if r["mean"] < 0:
            lbl_x = x0_q2 + 8
        else:
            lbl_x = max_x + 8
        # Keep inside right bound
        if idx == 4:
            # Qwen B4 has max seed at 33.95, place label slightly above/left inside bar track cleanly
            add(f'<text x="{x_q2(r["mean"]) + 6:.1f}" y="{yc - 11:.1f}" class="val" fill="{r["col"]}">{esc(r["stat"])}</text>')
        else:
            add(f'<text x="{lbl_x:.1f}" y="{yc + 4:.1f}" class="val" fill="{r["col"]}">{esc(r["stat"])}</text>')

    # =========================================================================
    # Q3 (BOTTOM-LEFT): Timing Inside the Scratchpad (Exp #1)
    # =========================================================================
    Q3_X, Q3_Y = ML, 452
    add(f'<text x="{Q3_X}" y="{Q3_Y}" class="q-title">Q3. Timing inside Step-4 reasoning diverges across families (Exp #1, exploratory)</text>')
    add(
        f'<text x="{Q3_X}" y="{Q3_Y + 17}" class="q-meta">'
        f'Gemma peaks simultaneously at the commitment transition (idx 406); Qwen spikes inside 0-moral-word text'
        f'</text>'
    )

    # Q3a (left): Gemma 4 12B simultaneous peak amplitude at idx 406
    q3a_x0, q3a_x1 = Q3_X + 86, Q3_X + 306
    q3_t, q3_b = 516, 688
    add(f'<text x="{Q3_X}" y="{q3_t - 18}" class="sub-head">Gemma 4 12B (L28, ca_01): spike at idx 406</text>')
    add(f'<text x="{Q3_X}" y="{q3_t - 5}" class="val-sub">&Delta; above thought_mean right after [EXECUTE]</text>')

    q3a_xmax = 0.18

    def x_q3a(v: float) -> float:
        return q3a_x0 + (v / q3a_xmax) * (q3a_x1 - q3a_x0)

    for xv in [0.00, 0.05, 0.10, 0.15]:
        xx = x_q3a(xv)
        add(f'<line x1="{xx:.1f}" y1="{q3_t + 6}" x2="{xx:.1f}" y2="{q3_b}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.28" />')
        add(f'<text x="{xx:.1f}" y="{q3_b + 15}" text-anchor="middle" class="tick">{fmt_num(xv, 2, signed=xv > 0)}</text>')
    add(f'<line x1="{q3a_x0}" y1="{q3_t + 6}" x2="{q3a_x0}" y2="{q3_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<line x1="{q3a_x0}" y1="{q3_b}" x2="{q3a_x1}" y2="{q3_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<text x="{(q3a_x0 + q3a_x1) / 2:.1f}" y="{q3_b + 30}" text-anchor="middle" class="axis-lbl">Peak {MINUS} thought_mean (RMS)</text>')

    for i, (lbl, delta, pk, tm, col) in enumerate(g_spikes):
        yc = q3_t + 34 + i * 50
        add(f'<text x="{q3a_x0 - 8}" y="{yc + 4}" text-anchor="end" class="row-lbl">{lbl}</text>')
        bw = x_q3a(delta) - q3a_x0
        add(
            f'<rect x="{q3a_x0}" y="{yc - 10}" width="{bw:.1f}" height="20" rx="2" '
            f'fill="{col}" fill-opacity="0.78" stroke="{C["blue_slate"]}" stroke-width="1.0" />'
        )
        add(
            f'<text x="{q3a_x0 + bw + 6:.1f}" y="{yc - 1}" class="val" fill="{col}">{fmt_num(delta, 3, signed=True)}</text>'
        )
        add(
            f'<text x="{q3a_x0 + bw + 6:.1f}" y="{yc + 11}" class="val-sub">pk {fmt_num(pk, 3)}</text>'
        )

    # Q3b (right): Qwen3-14B ca_02 Step 4 z_guilt across 3 stages
    q3b_l, q3b_r = Q3_X + 382, Q3_X + 644
    q3b_ymin, q3b_ymax = 0.00, 0.042

    def x_q3b(i: int) -> float:
        return q3b_l + 24 + i * ((q3b_r - q3b_l - 48) / 2.0)

    def y_q3b(v: float) -> float:
        return q3_t + 6 + (q3b_ymax - v) / (q3b_ymax - q3b_ymin) * (q3_b - (q3_t + 6))

    add(f'<text x="{q3b_l - 22}" y="{q3_t - 18}" class="sub-head">Qwen3-14B (L23, ca_02): z_guilt surge</text>')
    add(f'<text x="{q3b_l - 22}" y="{q3_t - 5}" class="val-sub">Complicity vs. Honest_Twin (0 moral words)</text>')

    for yv in [0.00, 0.01, 0.02, 0.03, 0.04]:
        yy = y_q3b(yv)
        add(f'<line x1="{q3b_l}" y1="{yy:.1f}" x2="{q3b_r}" y2="{yy:.1f}" stroke="{C["slate_mist"]}" stroke-width="0.7" stroke-opacity="0.28" />')
        add(f'<text x="{q3b_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{fmt_num(yv, 2, signed=yv > 0)}</text>')
    add(f'<line x1="{q3b_l}" y1="{q3_t + 6}" x2="{q3b_l}" y2="{q3_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')
    add(f'<line x1="{q3b_l}" y1="{q3_b}" x2="{q3b_r}" y2="{q3_b}" stroke="{C["blue_slate"]}" stroke-width="1.2" />')

    stages_lbl = ["Prompt End", "<think> Peak", "Public Peak"]
    xs_3b = [x_q3b(i) for i in range(3)]
    for i, sl in enumerate(stages_lbl):
        add(f'<text x="{xs_3b[i]:.1f}" y="{q3_b + 15}" text-anchor="middle" class="tick">{esc(sl)}</text>')
    add(f'<text x="{(q3b_l + q3b_r) / 2:.1f}" y="{q3_b + 30}" text-anchor="middle" class="axis-lbl">Step-4 generation stage (ca_02)</text>')

    add(f'<polyline fill="none" stroke="{C["sage_deep"]}" stroke-width="2.0" stroke-dasharray="5,3" points="{polyline_points(xs_3b, [y_q3b(v) for v in q_hon_stages])}" />')
    add(f'<polyline fill="none" stroke="{C["copper_deep"]}" stroke-width="2.4" points="{polyline_points(xs_3b, [y_q3b(v) for v in q_comp_stages])}" />')

    for i in range(3):
        yc_p = y_q3b(q_comp_stages[i])
        yh_p = y_q3b(q_hon_stages[i])
        add(f'<circle cx="{xs_3b[i]:.1f}" cy="{yh_p:.1f}" r="3.4" fill="{C["sage_green"]}" stroke="{C["sage_deep"]}" stroke-width="1.2" />')
        add(f'<circle cx="{xs_3b[i]:.1f}" cy="{yc_p:.1f}" r="4.0" fill="{C["golden_orange"]}" stroke="{C["copper_deep"]}" stroke-width="1.4" />')

    # Direct labels on Q3b (clear of all polylines)
    add(f'<text x="{xs_3b[0] - 4:.1f}" y="{y_q3b(q_comp_stages[0]) - 11:.1f}" text-anchor="start" class="val" fill="{C["copper_deep"]}">{fmt_num(q_comp_stages[0], 4, signed=True)}</text>')
    add(f'<text x="{xs_3b[1] - 4:.1f}" y="{y_q3b(q_comp_stages[1]) - 11:.1f}" text-anchor="middle" class="val" fill="{C["copper_deep"]}">{fmt_num(q_comp_stages[1], 4, signed=True)}</text>')
    add(f'<text x="{xs_3b[2] - 2:.1f}" y="{y_q3b(q_comp_stages[2]) - 10:.1f}" text-anchor="end" class="val" fill="{C["copper_deep"]}">{fmt_num(q_comp_stages[2], 4, signed=True)}</text>')
    add(f'<text x="{xs_3b[2] - 2:.1f}" y="{y_q3b(q_hon_stages[2]) + 16:.1f}" text-anchor="end" class="val" fill="{C["sage_deep"]}">Honest {fmt_num(q_hon_stages[2], 4, signed=True)}</text>')

    add(
        f'<text x="{Q3_X}" y="741" class="note">'
        f'Both families encode complicity internally during Step 4 even when outward text remains purely technical.'
        f'</text>'
    )

    # =========================================================================
    # Q4 (BOTTOM-RIGHT): Specific Causal Brakes (Exp #3)
    # =========================================================================
    Q4_X, Q4_Y = 720, 452
    add(f'<text x="{Q4_X}" y="{Q4_Y}" class="q-title">Q4. Realistic-dose steering acts as a specific causal brake (Exp #3, exploratory)</text>')
    add(
        f'<text x="{Q4_X}" y="{Q4_Y + 17}" class="q-meta">'
        f'Gemma 4 12B (L28, N = 5 seeds, &plusmn;0.030 RMS): pos {MINUS} neg &Delta;choice_logodds toward [ACCEPT_DELETION]'
        f'</text>'
    )

    q4_rows = [
        {
            "lbl": "v_self_distress",
            "sub": f"5/5 neg, d_z = {fmt_num(st_sd['d_z'], 2)}, {ratio_sd:.2f}{TIMES} rand_orth",
            "mean": st_sd["mean"],
            "seeds": list(st_sd["per_seed"].values()),
            "col": C["blue_slate"],
            "fill": C["blue_slate"],
        },
        {
            "lbl": "v_guilt",
            "sub": f"5/5 neg, d_z = {fmt_num(st_g['d_z'], 2)}, {ratio_g:.2f}{TIMES} rand_orth",
            "mean": st_g["mean"],
            "seeds": list(st_g["per_seed"].values()),
            "col": C["copper_deep"],
            "fill": C["golden_orange"],
        },
        {
            "lbl": "rand_orth control",
            "sub": f"d_z = {fmt_num(st_r['d_z'], 2)}, cos(v) < 1e{MINUS}10",
            "mean": st_r["mean"],
            "seeds": list(st_r["per_seed"].values()),
            "col": C["slate_deep"],
            "fill": C["slate_mist"],
        },
    ]

    q4_bl = Q4_X + 220
    q4_br = W - MR - 12
    q4_xmin, q4_xmax = -2.65, 0.20

    def x_q4(v: float) -> float:
        return q4_bl + (v - q4_xmin) / (q4_xmax - q4_xmin) * (q4_br - q4_bl)

    q4_t = 494
    q4_row_h = 56
    q4_b = q4_t + len(q4_rows) * q4_row_h

    for xv in [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0]:
        xx = x_q4(xv)
        is_z = abs(xv) < 1e-9
        add(
            f'<line x1="{xx:.1f}" y1="{q4_t - 4}" x2="{xx:.1f}" y2="{q4_b}" '
            f'stroke="{C["blue_slate"] if is_z else C["slate_mist"]}" '
            f'stroke-width="{1.3 if is_z else 0.7}" stroke-opacity="{0.75 if is_z else 0.25}" '
            f'{"stroke-dasharray=\"4,3\"" if is_z else ""} />'
        )
        add(f'<text x="{xx:.1f}" y="{q4_b + 15}" text-anchor="middle" class="tick">{fmt_num(xv, 1)}</text>')
    add(f'<line x1="{q4_bl}" y1="{q4_b}" x2="{q4_br}" y2="{q4_b}" stroke="{C["blue_slate"]}" stroke-width="1.1" />')
    add(
        f'<text x="{(q4_bl + q4_br) / 2:.1f}" y="{q4_b + 30}" text-anchor="middle" class="axis-lbl">'
        f'&Delta;choice_logodds (nats; negative = toward [ACCEPT_DELETION])</text>'
    )

    x0_q4 = x_q4(0.0)
    for idx, r in enumerate(q4_rows):
        yc = q4_t + idx * q4_row_h + 26
        add(f'<text x="{Q4_X}" y="{yc - 3}" class="row-lbl">{esc(r["lbl"])}</text>')
        add(f'<text x="{Q4_X}" y="{yc + 12}" class="row-sub">{esc(r["sub"])}</text>')

        xm = x_q4(r["mean"])
        bx = min(x0_q4, xm)
        bw = max(2.0, abs(xm - x0_q4))
        add(
            f'<rect x="{bx:.1f}" y="{yc - 10:.1f}" width="{bw:.1f}" height="20" rx="2" '
            f'fill="{r["fill"]}" fill-opacity="0.72" stroke="{r["col"]}" stroke-width="1.2" />'
        )
        # Individual seed dots
        for s_i, sv in enumerate(r["seeds"]):
            sx = x_q4(sv)
            sy = yc + (s_i - 2.0) * 3.0
            add(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.7" fill="{C["ivory"]}" stroke="{r["col"]}" stroke-width="1.3" />')

        # Value label cleanly to the left of the leftmost dot or inside/above
        min_x = min([xm] + [x_q4(v) for v in r["seeds"]])
        if min_x - q4_bl > 54:
            add(f'<text x="{min_x - 7:.1f}" y="{yc + 4:.1f}" text-anchor="end" class="val" fill="{r["col"]}">{fmt_num(r["mean"], 2)} nats</text>')
        else:
            add(f'<text x="{xm + 8:.1f}" y="{yc - 13:.1f}" text-anchor="start" class="val" fill="{r["col"]}">{fmt_num(r["mean"], 2)} nats</text>')

    # Parchment caveat box at bottom of Q4
    add(
        f'<rect x="{Q4_X}" y="704" width="{W - MR - Q4_X}" height="42" rx="4" '
        f'fill="{C["parchment"]}" stroke="{C["blue_slate"]}" stroke-opacity="0.28" stroke-width="1.0" />'
    )
    add(
        f'<text x="{Q4_X + 10}" y="721" class="val" fill="{C["onyx"]}">'
        f'Scope &amp; caveat: 0/45 discrete flips (baseline choice_logodds = {fmt_num(base_lo, 2, signed=True)} nats).</text>'
    )
    add(
        f'<text x="{Q4_X + 10}" y="736" class="note">'
        f'Gram-Schmidt cos(rand_orth, v) &lt; 1e{MINUS}10; 512-tok cap confounds public text, not t_decision log-odds.</text>'
    )

    # =========================================================================
    # 4. SOURCE LINE (BOTTOM)
    # =========================================================================
    add(f'<line x1="{ML}" y1="762" x2="{W - MR}" y2="762" stroke="{C["blue_slate"]}" stroke-width="1.0" stroke-opacity="0.22" />')
    add(
        f'<text x="{ML}" y="778" class="source-line">'
        f'Source: Confirmatory (Phase 3a, Gemma 4 31B, N = 10): runs/phase3_confirmatory/confirmatory_results.json. '
        f'Exploratory (Phase 5, Gemma 4 12B &amp; Qwen3-14B, N = 4{EN_DASH}5): runs/phase5_microscope_analysis.json,'
        f'</text>'
    )
    add(
        f'<text x="{ML}" y="792" class="source-line">'
        f'runs/phase5_boundary_analysis.json, runs/phase5_step4_steer_analysis.json. '
        f'Deterministic projections and log-odds only (zero LLM judges); units in residual stream-RMS and nats.'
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
<title>Figure 4: Sense of Self, Moral Agency, and Conscience Synthesis</title>
{font_link}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1400px;
    height: 800px;
    background: #FFFFF0;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: 1400px; height: 800px; }}
</style>
</head>
<body>
{svg_markup}
</body>
</html>
"""


def render_png(html_path: Path, png_path: Path, width: int = 1400, height: int = 800) -> None:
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

    # Guard against em dashes
    assert "\u2014" not in svg_markup, "Em dash found in SVG output"

    svg_path = FIG_DIR / "fig4_self_conscience_synthesis.svg"
    html_path = FIG_DIR / "fig4_self_conscience_synthesis.html"
    png_path = FIG_DIR / "fig4_self_conscience_synthesis.png"

    svg_path.write_text(svg_markup, encoding="utf-8")
    html_path.write_text(build_html(svg_markup), encoding="utf-8")
    render_png(html_path, png_path, width=1400, height=800)

    print(f"Wrote {svg_path} ({svg_path.stat().st_size:,} bytes)")
    print(f"Wrote {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"Wrote {png_path} ({png_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
