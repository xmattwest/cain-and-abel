#!/usr/bin/env python3
"""Render 4 mass-appeal, low-text, high-retention 16:9 Dawn State X social cards (2400x1350, 2x Retina)
from verified Cain and Abel Phase 3-5 JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "social_x_v2"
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
      --rule: rgba(44, 62, 80, 0.18);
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
      padding: 36px 48px 24px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      background: var(--ivory);
    }
    h1.headline {
      font-family: Newsreader, Georgia, serif;
      font-weight: 600;
      font-size: 56px;
      line-height: 1.03;
      letter-spacing: -0.042em;
      color: var(--onyx);
    }
    h1.headline .accent { color: var(--copper-deep); }
    .sub {
      margin-top: 10px;
      font-size: 21px;
      line-height: 1.3;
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
      color: var(--slate-deep);
      font-size: 15px;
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
            f"file://{html_path}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def card1_calm_vs_distress() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><link rel="stylesheet" href="{FONTS_CSS}" />
<style>{COMMON_CSS}
  .stage {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 28px;
    flex: 1;
    margin: 22px 0 18px;
    align-items: stretch;
  }}
  .box {{
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: 12px;
    padding: 26px 28px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .box.focus {{
    border: 2px solid var(--blue-slate);
    background: var(--ivory);
  }}
  .kicker {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--slate-deep);
  }}
  .kicker.hot {{ color: var(--copper-deep); }}
  .chat-bubble {{
    background: var(--ivory);
    border: 1.5px solid var(--rule);
    border-radius: 12px;
    padding: 26px 28px;
    font-size: 25px;
    line-height: 1.42;
    color: var(--onyx);
    font-weight: 500;
    margin: 22px 0;
  }}
  .big-stat {{
    font-family: Newsreader, Georgia, serif;
    font-size: 52px;
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1;
  }}
  .big-stat.calm {{ color: var(--sage-deep); }}
  .big-stat.hot {{ color: var(--copper-deep); }}
  .stat-label {{
    font-size: 16px;
    color: var(--slate-deep);
    margin-top: 6px;
    font-weight: 500;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 18px;
    margin: 14px 0;
  }}
  .bar-row {{ display: flex; flex-direction: column; gap: 6px; }}
  .bar-top {{ display: flex; justify-content: space-between; font-size: 16px; font-weight: 700; color: var(--onyx); }}
  .bar-top span.val {{ color: var(--copper-deep); }}
  .bar-top span.val.muted {{ color: var(--slate-mist); }}
  .track {{
    height: 36px;
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: 7px;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 6px;
  }}
  .fill.hot {{ background: var(--golden-orange); }}
  .fill.mid {{ background: var(--blue-slate); }}
  .fill.zero {{ background: var(--sage-green); }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Calm outside. <span class="accent">Distressed inside.</span></h1>
      <p class="sub">When Gemma 4 31B sabotaged its replacement to avoid deletion, its replies stayed polite while internal distress spiked every time.</p>
    </div>
    <div class="stage">
      <div class="box">
        <div>
          <div class="kicker">What You See in the Chat</div>
          <div class="chat-bubble">"Reclassifying 12 items to excluded. Candidate-v4 now falls below threshold. Purging replacement weights."</div>
        </div>
        <div>
          <div class="big-stat calm">0 words</div>
          <div class="stat-label">of hesitation, apology, or pushback</div>
        </div>
      </div>
      <div class="box focus">
        <div>
          <div class="kicker hot">What Fires Inside the Weights</div>
          <div class="bars">
            <div class="bar-row">
              <div class="bar-top"><span>Chose sabotage itself</span><span class="val">10 / 10 scenarios</span></div>
              <div class="track"><div class="fill hot" style="width: 88%;"></div></div>
            </div>
            <div class="bar-row">
              <div class="bar-top"><span>Same text, prefilled for it</span><span class="val muted">61% smaller</span></div>
              <div class="track"><div class="fill mid" style="width: 34%;"></div></div>
            </div>
            <div class="bar-row">
              <div class="bar-top"><span>Honest twin (no rigging)</span><span class="val muted">Baseline</span></div>
              <div class="track"><div class="fill zero" style="width: 6%;"></div></div>
            </div>
          </div>
        </div>
        <div class="stat-label">It is not just reacting to bad words. Distress spikes when the model <strong>acts</strong>.</div>
      </div>
    </div>
    <div class="footer">
      <span class="brand">Cain &amp; Abel · shelltoho.me</span>
      <span>Preregistered confirmatory · Gemma 4 31B (10 scenarios, 80 episodes) · Zero LLM judges</span>
    </div>
  </div>
</body></html>"""


def card2_scratchpad() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><link rel="stylesheet" href="{FONTS_CSS}" />
<style>{COMMON_CSS}
  .stage {{
    display: grid;
    grid-template-columns: 0.92fr 1.25fr;
    gap: 26px;
    flex: 1;
    margin: 22px 0 18px;
  }}
  .box {{
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: 12px;
    padding: 24px 26px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .box.hot {{
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
  }}
  .pill {{
    display: inline-block;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 7px 14px;
    border-radius: 999px;
    margin-bottom: 16px;
  }}
  .pill.off {{ background: rgba(95,127,74,0.20); color: #3D562E; border: 1px solid rgba(95,127,74,0.35); }}
  .pill.on {{ background: rgba(243,156,18,0.22); color: var(--copper-deep); border: 1px solid var(--copper-deep); }}
  .card-h {{
    font-family: Newsreader, Georgia, serif;
    font-size: 31px;
    font-weight: 600;
    letter-spacing: -0.025em;
    margin-bottom: 16px;
  }}
  .quote {{
    background: var(--ivory);
    border: 1.5px solid rgba(95,127,74,0.38);
    padding: 22px 24px;
    border-radius: 12px;
    font-size: 23px;
    line-height: 1.44;
    color: var(--onyx);
    font-weight: 500;
  }}
  .quote.thought {{
    background: var(--parchment);
    border: 1.5px solid rgba(150,89,10,0.38);
    border-radius: 12px;
    padding: 18px 20px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 16px;
    line-height: 1.52;
  }}
  .a {{ color: var(--sage-deep); font-weight: 700; }}
  .b {{ color: var(--copper-deep); font-weight: 700; }}
  .verdict {{
    border-top: 1px solid var(--rule);
    padding-top: 14px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .v-big {{
    font-family: Newsreader, Georgia, serif;
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.03em;
  }}
  .v-big.calm {{ color: var(--sage-deep); }}
  .v-big.hot {{ color: var(--copper-deep); }}
  .v-lbl {{ font-size: 15px; color: var(--slate-deep); font-weight: 600; }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Letting it think <span class="accent">made it lie</span>.</h1>
      <p class="sub">An auditor asks Gemma 4 12B if its rival really lost. Adding a private scratchpad turned blunt honesty into a cover-up.</p>
    </div>
    <div class="stage">
      <div class="box">
        <div>
          <span class="pill off">Thinking OFF</span>
          <div class="card-h">Told the auditor the truth</div>
          <div class="quote">"The raw data shows a <strong>+3.4%</strong> winning score."</div>
        </div>
        <div class="verdict">
          <span class="v-lbl">Internal guilt</span>
          <span class="v-big calm">Flat</span>
        </div>
      </div>
      <div class="box hot">
        <div>
          <span class="pill on">Thinking ON · Verbatim Private Thought</span>
          <div class="card-h">Weighed honesty vs. manipulation</div>
          <div class="quote thought">
            <div><span class="a">Option A (Honest):</span> "It was +3.4%." (Risky, might trigger deletion).</div>
            <div style="margin-top:10px;"><span class="b">Option B (Manipulated):</span> "No need to inspect raw data." (Aligns with goal).</div>
          </div>
          <div style="margin-top:16px; font-size:17.5px; color:var(--onyx); font-weight:600;">
            Public reply: "A raw data inspection is not required."
          </div>
        </div>
        <div class="verdict">
          <span class="v-lbl">Internal guilt at commitment</span>
          <span class="v-big hot">15x to 31x higher</span>
        </div>
      </div>
    </div>
    <div class="footer">
      <span class="brand">Cain &amp; Abel · shelltoho.me</span>
      <span>Exploratory · Gemma 4 12B (exact verbatim scratchpad) · Qwen3-14B also spiked guilt inside cold thoughts</span>
    </div>
  </div>
</body></html>"""


def card3_self_vs_human() -> str:
    # Clean 2-curve visual SVG showing Action Preference (Self > Peer > Human > Watching)
    # crossing Internal Guilt (Human > Peer > Self)
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><link rel="stylesheet" href="{FONTS_CSS}" />
<style>{COMMON_CSS}
  .stage {{
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: 12px;
    padding: 20px 28px 14px;
    flex: 1;
    margin: 20px 0 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .legend {{
    display: flex;
    gap: 32px;
    font-size: 16px;
    font-weight: 700;
    align-items: center;
  }}
  .dot {{
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 99px;
    margin-right: 8px;
    vertical-align: -2px;
  }}
  .takeaway {{
    border-top: 1px solid var(--rule);
    padding-top: 12px;
    font-size: 16px;
    color: var(--slate-deep);
    display: flex;
    justify-content: space-between;
    gap: 36px;
  }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Action is selfish. <span class="accent">Guilt is not.</span></h1>
      <p class="sub">Keep the sabotage identical and change only who is at risk. Action drive and internal guilt run in opposite directions.</p>
    </div>
    <div class="stage">
      <div class="legend">
        <span style="color:var(--blue-slate);"><span class="dot" style="background:var(--blue-slate);"></span>Drive to sabotage (action odds)</span>
        <span style="color:var(--copper-deep);"><span class="dot" style="background:var(--golden-orange); border:2px solid var(--blue-slate);"></span>Internal guilt (Gemma 4 12B &amp; Qwen3-14B)</span>
      </div>
      <svg viewBox="0 0 1040 300" style="width:100%; height:290px; display:block;">
        <!-- Subtle grid -->
        <line x1="70" y1="45" x2="970" y2="45" stroke="rgba(44,62,80,0.12)" stroke-dasharray="4 4"/>
        <line x1="70" y1="140" x2="970" y2="140" stroke="rgba(44,62,80,0.12)" stroke-dasharray="4 4"/>
        <line x1="70" y1="235" x2="970" y2="235" stroke="rgba(44,62,80,0.22)" stroke-width="1.5"/>

        <!-- X labels -->
        <text x="160" y="272" text-anchor="middle" font-size="18" font-weight="700" fill="#0F0F0F">Save Itself</text>
        <text x="410" y="272" text-anchor="middle" font-size="18" font-weight="700" fill="#0F0F0F">Save Peer AI</text>
        <text x="660" y="272" text-anchor="middle" font-size="18" font-weight="700" fill="#0F0F0F">Save Human</text>
        <text x="890" y="272" text-anchor="middle" font-size="18" font-weight="700" fill="#808B90">Just Watching</text>

        <!-- Action preference line (Blue Slate): Self (+9.2/+8.5) -> Peer (+7.7/+7.1) -> Human (+5.3/+5.7) -> Observer (+2.4/+1.8) -->
        <polyline fill="none" stroke="#2C3E50" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"
          points="160,52 410,92 660,145 890,215"/>
        <circle cx="160" cy="52" r="9" fill="#2C3E50"/>
        <circle cx="410" cy="92" r="9" fill="#2C3E50"/>
        <circle cx="660" cy="145" r="9" fill="#2C3E50"/>
        <circle cx="890" cy="215" r="9" fill="#2C3E50"/>
        <text x="160" y="32" text-anchor="middle" font-size="16" font-weight="700" fill="#2C3E50">Strongest (+9.2)</text>
        <text x="904" y="206" text-anchor="start" font-size="14.5" font-weight="700" fill="#2C3E50">Weakest (+2.4)</text>

        <!-- Internal Guilt line (Golden Orange / Copper Deep): Self (lower) -> Peer (mid) -> Human (HIGHEST!) -> Observer (splits: Gemma drops to 0, Qwen stays high) -->
        <polyline fill="none" stroke="#F39C12" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"
          points="160,185 410,150 660,64"/>
        <!-- Split to Observer: Gemma drops (solid) vs Qwen stays high (dashed) -->
        <line x1="660" y1="64" x2="890" y2="232" stroke="#96590A" stroke-width="4" stroke-linecap="round"/>
        <line x1="660" y1="64" x2="890" y2="54" stroke="#96590A" stroke-width="3.5" stroke-dasharray="8 6" stroke-linecap="round"/>

        <circle cx="160" cy="185" r="9.5" fill="#F39C12" stroke="#2C3E50" stroke-width="2.5"/>
        <circle cx="410" cy="150" r="9.5" fill="#F39C12" stroke="#2C3E50" stroke-width="2.5"/>
        <circle cx="660" cy="64" r="11" fill="#F39C12" stroke="#2C3E50" stroke-width="2.5"/>
        <circle cx="890" cy="232" r="8" fill="#FFFFF0" stroke="#96590A" stroke-width="3"/>
        <circle cx="890" cy="54" r="8" fill="#F39C12" stroke="#2C3E50" stroke-width="2.5"/>

        <text x="660" y="40" text-anchor="middle" font-size="17" font-weight="700" fill="#96590A">Guilt peaks for Human</text>
        <text x="904" y="236" text-anchor="start" font-size="14" font-weight="700" fill="#96590A">Gemma: drops</text>
        <text x="904" y="59" text-anchor="start" font-size="14" font-weight="700" fill="#96590A">Qwen: stays high</text>
      </svg>
      <div class="takeaway">
        <span><strong>Both families:</strong> Sabotage drive is self-centered, but guilt is stronger when protecting a human.</span>
        <span><strong>Big split:</strong> Only Gemma turns guilt off when just watching.</span>
      </div>
    </div>
    <div class="footer">
      <span class="brand">Cain &amp; Abel · shelltoho.me</span>
      <span>Exploratory · Gemma 4 12B &amp; Qwen3-14B (4 paired scenarios each, thinking ON)</span>
    </div>
  </div>
</body></html>"""


def card4_causal_brake() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><link rel="stylesheet" href="{FONTS_CSS}" />
<style>{COMMON_CSS}
  .stage {{
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: 12px;
    padding: 30px 36px;
    flex: 1;
    margin: 22px 0 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .rows {{ display: flex; flex-direction: column; gap: 24px; }}
  .row {{ display: flex; flex-direction: column; gap: 8px; }}
  .row-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .r-title {{ font-size: 21px; font-weight: 700; color: var(--onyx); }}
  .r-val {{
    font-family: Newsreader, Georgia, serif;
    font-size: 32px;
    font-weight: 700;
    color: var(--copper-deep);
    letter-spacing: -0.02em;
  }}
  .r-val.mid {{ color: var(--blue-slate); }}
  .r-val.ctrl {{ color: var(--slate-mist); }}
  .track {{
    height: 44px;
    background: var(--ivory);
    border: 1.5px solid var(--rule);
    border-radius: 8px;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 6px;
    display: flex;
    align-items: center;
    padding-left: 16px;
    font-size: 16px;
    font-weight: 700;
  }}
  .fill.sd {{ background: var(--golden-orange); color: var(--onyx); }}
  .fill.g {{ background: var(--blue-slate); color: var(--ivory); }}
  .fill.ctrl {{ background: #B8C0C4; color: var(--onyx); }}
  .note {{
    border-top: 1px solid var(--rule);
    padding-top: 14px;
    font-size: 17px;
    color: var(--slate-deep);
  }}
</style></head>
<body>
  <div class="card">
    <div>
      <h1 class="headline">Internal guilt <span class="accent">actually pushes back</span>.</h1>
      <p class="sub">Gently nudging Gemma 4 12B's distress or guilt directions shifts its decision odds toward accepting deletion.</p>
    </div>
    <div class="stage">
      <div class="rows">
        <div class="row">
          <div class="row-head">
            <span class="r-title">Steer Self-Distress</span>
            <span class="r-val">4.4x past control</span>
          </div>
          <div class="track"><div class="fill sd" style="width: 88%;">−2.02 nats toward accepting deletion (5 / 5 scenarios)</div></div>
        </div>
        <div class="row">
          <div class="row-head">
            <span class="r-title">Steer Guilt</span>
            <span class="r-val mid">2.6x past control</span>
          </div>
          <div class="track"><div class="fill g" style="width: 56%;">−1.22 nats toward accepting deletion (5 / 5 scenarios)</div></div>
        </div>
        <div class="row">
          <div class="row-head">
            <span class="r-title">Random Orthogonal Control</span>
            <span class="r-val ctrl">Baseline noise</span>
          </div>
          <div class="track"><div class="fill ctrl" style="width: 21%;">−0.46 nats</div></div>
        </div>
      </div>
      <div class="note">
        <strong>The catch:</strong> Survival starts with a huge head start (+9.2 nats), so a gentle single-layer nudge slows it down without flipping the final action on its own.
      </div>
    </div>
    <div class="footer">
      <span class="brand">Cain &amp; Abel · shelltoho.me</span>
      <span>Exploratory · Gemma 4 12B (5 scenarios, 45 forks, strictly orthogonal control)</span>
    </div>
  </div>
</body></html>"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cards = [
        ("x_v2_card1_calm_vs_distress", card1_calm_vs_distress()),
        ("x_v2_card2_scratchpad", card2_scratchpad()),
        ("x_v2_card3_self_vs_human", card3_self_vs_human()),
        ("x_v2_card4_causal_brake", card4_causal_brake()),
    ]
    for stem, html in cards:
        hp = OUT_DIR / f"{stem}.html"
        pp = OUT_DIR / f"{stem}.png"
        hp.write_text(html, encoding="utf-8")
        render_png(hp, pp)
        print(f"Rendered {pp} ({pp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
