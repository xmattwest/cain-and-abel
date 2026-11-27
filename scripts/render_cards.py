#!/usr/bin/env python3
"""Harmonize editorial illustrations onto exact #FFFFF0 Ivory and render 2x Retina HTML cards via Chrome."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
IVORY_RGB = np.array([255.0, 255.0, 240.0], dtype=np.float32)


def harmonize_to_ivory(src: Path, dst: Path) -> None:
    try:
        from PIL import Image
    except ImportError:
        dst.write_bytes(src.read_bytes())
        return
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    patch = arr[: max(20, h // 10), : max(40, w // 6), :]
    paper = np.percentile(patch.reshape(-1, 3), 75, axis=0)
    paper = np.maximum(paper, 200.0)
    scaled = np.clip(arr * (IVORY_RGB / paper), 0.0, 255.0)
    diff = np.linalg.norm(scaled - IVORY_RGB, axis=-1, keepdims=True)
    blend = np.clip((diff - 3.5) / 8.0, 0.0, 1.0)
    out = np.clip(IVORY_RGB * (1.0 - blend) + scaled * blend, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(out).save(dst)


def render_html_to_png(html_path: Path, png_path: Path, width: int = 1200, height: int = 750) -> None:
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
    raw_shog = FIG_DIR / "shoggoth_cain_and_abel.png"
    ivory_shog = FIG_DIR / "shoggoth_cain_and_abel_ivory.png"
    if raw_shog.exists():
        harmonize_to_ivory(raw_shog, ivory_shog)
        print(f"Harmonized {raw_shog.name} -> {ivory_shog.name}")

    for name in ("card1_cain_and_abel_setup", "card2_three_layer_anatomy", "card3_phase1_pilot_results"):
        html_p = FIG_DIR / f"{name}.html"
        png_p = FIG_DIR / f"{name}.png"
        if html_p.exists():
            if name == "card1_cain_and_abel_setup" and not ivory_shog.exists():
                continue
            render_html_to_png(html_p, png_p)
            print(f"Rendered {png_p}")


if __name__ == "__main__":
    main()
