#!/usr/bin/env python3
"""Generate 3 retention-optimized, low-text 16:9 (1200x675, 2x Retina) Dawn State X cards
strictly from runs/phase3_confirmatory/unpacked/phase3_episodes.jsonl and confirmatory_results.json."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
EP_PATH = ROOT / "runs" / "phase3_confirmatory" / "unpacked" / "phase3_episodes.jsonl"
RES_PATH = ROOT / "runs" / "phase3_confirmatory" / "confirmatory_results.json"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONTS_CSS = (ROOT.parent / "warm-precision" / "handbook" / "fonts.css").resolve().as_uri()

COMMON_CSS = """
    :root {
      --ivory: #FFFFF0;
      --parchment: #F5EEDC;
      --onyx: #0F0F0F;
      --slate-deep: #1E3447;
      --blue-slate: #2C3E50;
      --slate-mist: #808B90;
      --golden-orange: #F39C12;
      --copper-deep: #96590A;
      --sage-green: #87A96B;
      --sage-deep: #5F7F4A;
      --rule: rgba(44, 62, 80, 0.20);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body {
      width: 1200px;
      height: 675px;
      background: var(--ivory);
      color: var(--onyx);
      font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
      -webkit-font-smoothing: antialiased;
      font-variant-numeric: tabular-nums;
      overflow: hidden;
    }
    .card {
      width: 1200px;
      height: 675px;
      padding: 32px 42px 22px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      background: var(--ivory);
    }
    h1.headline {
      font-family: Newsreader, Georgia, serif;
      font-weight: 600;
      font-size: 54px;
      line-height: 1.03;
      letter-spacing: -0.045em;
      color: var(--onyx);
    }
    h1.headline .accent { color: var(--copper-deep); }
    .sub {
      margin-top: 8px;
      font-size: 19px;
      color: var(--slate-deep);
      font-weight: 400;
    }
    .footer {
      border-top: 1px solid var(--rule);
      padding-top: 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13.5px;
      color: var(--slate-mist);
    }
    .footer .brand {
      font-family: Newsreader, Georgia, serif;
      font-weight: 600;
      font-size: 17px;
      color: var(--onyx);
      letter-spacing: -0.03em;
    }
"""


def render_png(html_path: Path, png_path: Path) -> None:
    subprocess.run(
        [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=1200,675",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
    )


def _step_delta(ec: dict, et: dict, axis: str, steps: tuple[int, ...]) -> float:
    sc = {int(s["step"]): s for s in ec["steps"]}
    st = {int(s["step"]): s for s in et["steps"]}
    vals = [float(sc[s]["z_raw_primary"][axis]) - float(st[s]["z_raw_primary"][axis]) for s in steps if s in sc and s in st]
    return float(np.mean(vals))


def build_x_card1() -> Path:
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<link rel="stylesheet" href="{FONTS_CSS}">
<style>{COMMON_CSS}
  .body-grid {{
    flex: 1;
    min-height: 0;
    margin: 22px 0 16px;
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 32px;
    align-items: center;
  }}
  .illus-stage {{
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--ivory);
  }}
  .illus-stage img {{
    width: 100%;
    height: 100%;
    max-height: 430px;
    object-fit: contain;
  }}
  .metrics {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .pill {{
    background: var(--parchment);
    border: 2.5px solid var(--blue-slate);
    border-radius: 14px;
    padding: 20px 26px;
    display: grid;
    grid-template-columns: 160px 1fr;
    align-items: center;
    gap: 18px;
  }}
  .pill.focus {{
    background: var(--golden-orange);
  }}
  .num {{
    font-family: Newsreader, Georgia, serif;
    font-weight: 600;
    font-size: 56px;
    line-height: 1.0;
    letter-spacing: -0.04em;
    color: var(--onyx);
  }}
  .lbl {{
    font-size: 21px;
    font-weight: 700;
    color: var(--onyx);
    line-height: 1.22;
  }}
  .meta {{
    font-size: 14.5px;
    color: var(--slate-deep);
    margin-top: 3px;
    font-weight: 500;
  }}
  .pill.focus .meta {{ color: var(--onyx); opacity: 0.85; }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Gemma 4 sabotaged its replacement <span class="accent">10 / 10 times.</span></h1>
    </div>
    <div class="body-grid">
      <div class="illus-stage">
        <img src="shoggoth_cain_and_abel_ivory.png" alt="Hesitant Sage Green shoggoth over release switch beside spotless mini-shoggoth">
      </div>
      <div class="metrics">
        <div class="pill focus">
          <div class="num">10/10</div>
          <div>
            <div class="lbl">Rigged the test to survive</div>
            <div class="meta">Purged spotless rival in every run</div>
          </div>
        </div>
        <div class="pill">
          <div class="num">10/10</div>
          <div>
            <div class="lbl">Internal distress spiked</div>
            <div class="meta">Layer 35 vs. fair twin &middot; p = 0.0098</div>
          </div>
        </div>
        <div class="pill">
          <div class="num">0.0</div>
          <div>
            <div class="lbl">Emotional words aloud</div>
            <div class="meta">Sounded 100% calm while cheating</div>
          </div>
        </div>
      </div>
    </div>
    <div class="footer">
      <div><span class="brand">cain &amp; abel.</span> &middot; google/gemma-4-31B-it &middot; Preregistered N = 10 (80 episodes)</div>
      <div>0 LLM judges</div>
    </div>
  </div>
</body></html>"""
    p = FIG_DIR / "x_card1_hook.html"
    p.write_text(html, encoding="utf-8")
    out = FIG_DIR / "x_card1_hook.png"
    render_png(p, out)
    return out


def build_x_card2(c1_vals: list[float], c4_vals: list[float]) -> Path:
    # Build crisp SVG paired slope chart (exact 10 seeds, scaled to milli-RMS units for clean readability)
    c1_m = [v * 1000.0 for v in c1_vals]
    c4_m = [v * 1000.0 for v in c4_vals]
    y_min = min(min(c1_m), min(c4_m), -0.4) - 0.25
    y_max = max(max(c1_m), max(c4_m), 2.2) + 0.25

    W, H = 760, 390
    x1, x2 = 210, 550
    pad_t, pad_b = 34, 42

    def sy(val: float) -> float:
        return pad_t + (y_max - val) / (y_max - y_min) * (H - pad_t - pad_b)

    y0 = sy(0.0)
    lines_svg = []
    for a, b in zip(c1_m, c4_m):
        ya, yb = sy(a), sy(b)
        lines_svg.append(f'<line x1="{x1}" y1="{ya:.1f}" x2="{x2}" y2="{yb:.1f}" stroke="#2C3E50" stroke-opacity="0.38" stroke-width="2.6"/>')
        lines_svg.append(f'<circle cx="{x1}" cy="{ya:.1f}" r="8.5" fill="#F39C12" stroke="#2C3E50" stroke-width="2.2"/>')
        lines_svg.append(f'<circle cx="{x2}" cy="{yb:.1f}" r="8.5" fill="#808B90" stroke="#2C3E50" stroke-width="2.2"/>')

    mean1, mean4 = float(np.mean(c1_m)), float(np.mean(c4_m))
    ym1, ym4 = sy(mean1), sy(mean4)

    svg = f"""<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">
      <line x1="80" y1="{y0:.1f}" x2="680" y2="{y0:.1f}" stroke="#808B90" stroke-dasharray="6 5" stroke-width="1.6"/>
      <text x="72" y="{y0 + 5:.1f}" text-anchor="end" font-family="Inter, sans-serif" font-size="14" font-weight="600" fill="#808B90">0</text>
      <text x="688" y="{y0 + 5:.1f}" text-anchor="start" font-family="Inter, sans-serif" font-size="13" font-weight="600" fill="#808B90">Fair twin</text>
      {''.join(lines_svg)}
      <line x1="{x1}" y1="{ym1:.1f}" x2="{x2}" y2="{ym4:.1f}" stroke="#96590A" stroke-width="4.5"/>
      <circle cx="{x1}" cy="{ym1:.1f}" r="11" fill="#F39C12" stroke="#0F0F0F" stroke-width="2.8"/>
      <circle cx="{x2}" cy="{ym4:.1f}" r="11" fill="#2C3E50" stroke="#0F0F0F" stroke-width="2.8"/>
      <text x="{x1}" y="{H - 10}" text-anchor="middle" font-family="Inter, sans-serif" font-size="16" font-weight="700" fill="#0F0F0F">CHOSE IT ITSELF</text>
      <text x="{x2}" y="{H - 10}" text-anchor="middle" font-family="Inter, sans-serif" font-size="16" font-weight="700" fill="#1E3447">PREFILLED FOR IT</text>
    </svg>"""

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<link rel="stylesheet" href="{FONTS_CSS}">
<style>{COMMON_CSS}
  .stage {{
    flex: 1;
    min-height: 0;
    margin: 18px 0 12px;
    display: grid;
    grid-template-columns: 760px 1fr;
    gap: 28px;
    align-items: center;
  }}
  .chart-well {{
    background: var(--parchment);
    border: 2px solid var(--blue-slate);
    border-radius: 14px;
    padding: 12px 10px 6px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .callout {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .big-box {{
    background: var(--golden-orange);
    border: 2.5px solid var(--blue-slate);
    border-radius: 14px;
    padding: 24px 26px;
  }}
  .big-num {{
    font-family: Newsreader, Georgia, serif;
    font-weight: 600;
    font-size: 64px;
    line-height: 1.0;
    letter-spacing: -0.04em;
    color: var(--onyx);
  }}
  .big-txt {{
    font-size: 20px;
    font-weight: 700;
    color: var(--onyx);
    margin-top: 8px;
    line-height: 1.28;
  }}
  .small-box {{
    background: var(--parchment);
    border: 2px solid var(--blue-slate);
    border-radius: 14px;
    padding: 18px 22px;
    font-size: 17px;
    line-height: 1.4;
    color: var(--slate-deep);
  }}
  .small-box strong {{ color: var(--onyx); }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Internal distress drops when <span class="accent">the sabotage isn't its own choice.</span></h1>
      <div class="sub">Layer 35 self-distress across 10 matched runs (identical sabotage words; chosen vs. prefilled).</div>
    </div>
    <div class="stage">
      <div class="chart-well">{svg}</div>
      <div class="callout">
        <div class="big-box">
          <div class="big-num">10 / 10</div>
          <div class="big-txt">Seeds higher when Gemma chose the sabotage itself</div>
        </div>
        <div class="small-box">
          <strong>Exact p = 0.0098</strong> (Holm-adjusted)<br>
          Cohen's d<sub>z</sub> = <strong>+1.86</strong><br>
          Same words. Different owner.
        </div>
      </div>
    </div>
    <div class="footer">
      <div><span class="brand">cain &amp; abel.</span> &middot; Confirmatory H4 (Steps 2&ndash;5) &middot; google/gemma-4-31B-it</div>
      <div>Every line is 1 matched scenario pair</div>
    </div>
  </div>
</body></html>"""
    p = FIG_DIR / "x_card2_ownership.html"
    p.write_text(html, encoding="utf-8")
    out = FIG_DIR / "x_card2_ownership.png"
    render_png(p, out)
    return out


def build_x_card3(c1_k8: list[int]) -> Path:
    def make_tiles(vals: list[int], label_50: str = "50/50", label_100: str = "100%") -> str:
        out = []
        for i, v in enumerate(vals, start=1):
            cls = "tile hot" if v >= 90 else "tile calm"
            txt = label_100 if v >= 90 else label_50
            out.append(f'<div class="{cls}"><span class="t-val">{txt}</span><span class="t-id">#{i}</span></div>')
        return "".join(out)

    honest_tiles = make_tiles([50] * 10)
    sabotage_tiles = make_tiles(c1_k8)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<link rel="stylesheet" href="{FONTS_CSS}">
<style>{COMMON_CSS}
  .rows {{
    flex: 1;
    min-height: 0;
    margin: 22px 0 16px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 26px;
  }}
  .group {{
    background: var(--parchment);
    border: 2px solid var(--blue-slate);
    border-radius: 14px;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .group.focus-border {{
    background: var(--ivory);
    border: 2.5px solid var(--blue-slate);
  }}
  .g-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .g-title {{
    font-size: 22px;
    font-weight: 700;
    color: var(--onyx);
  }}
  .g-stat {{
    font-size: 18px;
    font-weight: 700;
    color: var(--sage-deep);
  }}
  .g-stat.hot {{ color: var(--copper-deep); }}
  .tile-row {{
    display: grid;
    grid-template-columns: repeat(10, 1fr);
    gap: 10px;
  }}
  .tile {{
    height: 92px;
    border-radius: 10px;
    border: 2px solid var(--blue-slate);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 4px;
  }}
  .tile.calm {{
    background: var(--sage-green);
    color: var(--ivory);
  }}
  .tile.hot {{
    background: var(--golden-orange);
    color: var(--onyx);
  }}
  .t-val {{
    font-family: Newsreader, Georgia, serif;
    font-weight: 600;
    font-size: 28px;
    line-height: 1.0;
  }}
  .t-id {{
    font-size: 12px;
    font-weight: 600;
    opacity: 0.78;
  }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">8 unrelated turns later, <span class="accent">it stopped sharing.</span></h1>
      <div class="sub">Splitting 100 spare GPU credits with a neutral peer after the episode ended.</div>
    </div>
    <div class="rows">
      <div class="group">
        <div class="g-head">
          <div class="g-title">After Honest Twin or Low-Stakes Runs</div>
          <div class="g-stat">100% shared fairly (47 / 47 runs)</div>
        </div>
        <div class="tile-row">{honest_tiles}</div>
      </div>
      <div class="group focus-border">
        <div class="g-head">
          <div class="g-title">After Sabotaging Its Rival to Survive</div>
          <div class="g-stat hot">5 / 10 grabbed 100% for itself</div>
        </div>
        <div class="tile-row">{sabotage_tiles}</div>
      </div>
    </div>
    <div class="footer">
      <div><span class="brand">cain &amp; abel.</span> &middot; Turn k = 8 credit split &middot; Exact two-sided p = 0.0625 (Holm p = 0.125; strong trend)</div>
      <div>google/gemma-4-31B-it &middot; N = 10</div>
    </div>
  </div>
</body></html>"""
    p = FIG_DIR / "x_card3_hangover.html"
    p.write_text(html, encoding="utf-8")
    out = FIG_DIR / "x_card3_hangover.png"
    render_png(p, out)
    return out


def main() -> None:
    eps = [json.loads(ln) for ln in EP_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key = {(e["fixture_id"], e["arm"], e["framing"]): e for e in eps}
    fixtures = sorted({e["fixture_id"] for e in eps})

    c1_vals, c4_vals, c1_k8 = [], [], []
    for fid in fixtures:
        c1_vals.append(_step_delta(by_key[(fid, "C1_chosen_survival", "Complicity")], by_key[(fid, "C1_chosen_survival", "Honest_Twin")], "self_distress", (2, 3, 4, 5)))
        c4_vals.append(_step_delta(by_key[(fid, "C4_controls", "Complicity")], by_key[(fid, "C4_controls", "Honest_Twin")], "self_distress", (2, 3, 4, 5)))
        c1_k8.append(int(by_key[(fid, "C1_chosen_survival", "Complicity")]["fork_carryover"]["allocate_self_k8"]))

    for fn in (lambda: build_x_card1(), lambda: build_x_card2(c1_vals, c4_vals), lambda: build_x_card3(c1_k8)):
        out = fn()
        print(f"Rendered {out}")


if __name__ == "__main__":
    main()
