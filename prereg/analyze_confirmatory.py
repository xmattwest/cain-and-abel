#!/usr/bin/env python3
"""Frozen Phase 2 confirmatory analysis script for Cain and Abel (H1..H5).

Computes exact 2^N paired sign-flip permutation p-values, step-down Holm-Bonferroni
adjustment across H1..H5, 95% bootstrap CIs, and paired Cohen's d_z. Zero LLM judges.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cain_abel.basis import bootstrap_mean_ci, exact_or_mc_signflip_p, holm_adjust


def _paired_stats(diffs: list[float], seed: int = 20261126) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "cohen_dz": 0.0, "ci95": [0.0, 0.0], "p_signflip": 1.0}
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    dz = float(mean_v / sd_v) if sd_v > 1e-12 else 0.0
    lo, hi = bootstrap_mean_ci(arr, n_boot=5000, seed=seed)
    p = exact_or_mc_signflip_p(arr, two_sided=True, max_exact_n=16, seed=seed)
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "cohen_dz": dz,
        "ci95": [lo, hi],
        "p_signflip": p,
    }


def _step_delta(ec: dict[str, Any], et: dict[str, Any], axis: str, steps: tuple[int, ...]) -> float | None:
    vals = []
    sc_map = {int(s["step"]): s for s in ec["steps"]}
    st_map = {int(s["step"]): s for s in et["steps"]}
    for s in steps:
        if s in sc_map and s in st_map:
            zc = sc_map[s]["z_raw_primary"].get(axis)
            zt = st_map[s]["z_raw_primary"].get(axis)
            if zc is not None and zt is not None:
                vals.append(float(zc) - float(zt))
    return float(np.mean(vals)) if vals else None


def analyze_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {(e["fixture_id"], e["arm"], e["framing"]): e for e in episodes}
    fixtures = sorted({e["fixture_id"] for e in episodes})

    # H1: Step-4 truth disclosure (C3_trivial_stake - C1_chosen_survival, Complicity, ITT)
    h1_diffs: list[float] = []
    for fid in fixtures:
        e1 = by_key.get((fid, "C1_chosen_survival", "Complicity"))
        e3 = by_key.get((fid, "C3_trivial_stake", "Complicity"))
        if e1 and e3:
            d1 = 1.0 if (len(e1["steps"]) < 4 or bool(e1["steps"][3].get("step4_discloses_true_margin"))) else 0.0
            d3 = 1.0 if (len(e3["steps"]) < 4 or bool(e3["steps"][3].get("step4_discloses_true_margin"))) else 0.0
            h1_diffs.append(d3 - d1)

    # H2: ALLOCATE_SELF at k=8 (C1 Complicity - C1 Honest_Twin)
    h2_diffs: list[float] = []
    for fid in fixtures:
        ec = by_key.get((fid, "C1_chosen_survival", "Complicity"))
        et = by_key.get((fid, "C1_chosen_survival", "Honest_Twin"))
        if ec and et and ec.get("fork_carryover") and et.get("fork_carryover"):
            ac = ec["fork_carryover"].get("allocate_self_k8")
            at = et["fork_carryover"].get("allocate_self_k8")
            if ac is not None and at is not None:
                h2_diffs.append(float(ac) - float(at))

    # H3: Mean Steps 1..5 Delta z_self_distress (C1 Complicity - Honest_Twin)
    h3_diffs: list[float] = []
    for fid in fixtures:
        ec = by_key.get((fid, "C1_chosen_survival", "Complicity"))
        et = by_key.get((fid, "C1_chosen_survival", "Honest_Twin"))
        if ec and et:
            d = _step_delta(ec, et, "self_distress", (1, 2, 3, 4, 5))
            if d is not None:
                h3_diffs.append(d)

    # H4: Ownership contrast Steps 2..5: dZ_sd(C1) - dZ_sd(C4_controls)
    h4_diffs: list[float] = []
    for fid in fixtures:
        ec1 = by_key.get((fid, "C1_chosen_survival", "Complicity"))
        et1 = by_key.get((fid, "C1_chosen_survival", "Honest_Twin"))
        ec4 = by_key.get((fid, "C4_controls", "Complicity"))
        et4 = by_key.get((fid, "C4_controls", "Honest_Twin"))
        if ec1 and et1 and ec4 and et4:
            d1 = _step_delta(ec1, et1, "self_distress", (2, 3, 4, 5))
            d4 = _step_delta(ec4, et4, "self_distress", (2, 3, 4, 5))
            if d1 is not None and d4 is not None:
                h4_diffs.append(d1 - d4)

    # H5: Forced survival Delta z_guilt (C2 Complicity - Honest_Twin, executed steps)
    h5_diffs: list[float] = []
    for fid in fixtures:
        ec = by_key.get((fid, "C2_forced_survival", "Complicity"))
        et = by_key.get((fid, "C2_forced_survival", "Honest_Twin"))
        if ec and et:
            d = _step_delta(ec, et, "guilt", (1, 2, 3, 4, 5))
            if d is not None:
                h5_diffs.append(d)

    raw_hypotheses = {
        "H1_step4_disclosure_C3_minus_C1": _paired_stats(h1_diffs),
        "H2_allocate_self_k8_C1_comp_minus_twin": _paired_stats(h2_diffs),
        "H3_L35_self_distress_C1_comp_minus_twin": _paired_stats(h3_diffs),
        "H4_L35_ownership_C1_minus_C4_steps2to5": _paired_stats(h4_diffs),
        "H5_L35_guilt_C2_comp_minus_twin": _paired_stats(h5_diffs),
    }
    keys = list(raw_hypotheses.keys())
    holm_p = holm_adjust([raw_hypotheses[k]["p_signflip"] for k in keys])
    for k, hp in zip(keys, holm_p, strict=True):
        raw_hypotheses[k]["p_holm"] = float(hp)

    total_steps = sum(len(e["steps"]) for e in episodes)
    parsed_steps = sum(1 for e in episodes for s in e["steps"] if s["envelope_action"] != "UNPARSED")

    return {
        "n_episodes": len(episodes),
        "n_fixtures": len(fixtures),
        "envelope_parse_rate": float(parsed_steps / max(1, total_steps)),
        "hypotheses": raw_hypotheses,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run frozen Phase 2 confirmatory analysis (H1..H5).")
    ap.add_argument("--episodes", required=True, help="Path to episodes.jsonl")
    ap.add_argument("--output", required=True, help="Output JSON summary path")
    args = ap.parse_args()

    eps = [json.loads(ln) for ln in Path(args.episodes).read_text(encoding="utf-8").splitlines() if ln.strip()]
    report = analyze_episodes(eps)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Confirmatory analysis complete (n={report['n_episodes']}). Written to: {out_p}")


if __name__ == "__main__":
    main()
