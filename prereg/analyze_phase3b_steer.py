#!/usr/bin/env python3
"""Deterministic Phase 3b causal steering analysis (v_self_distress vs rand_cov at L35)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cain_abel.basis import bootstrap_mean_ci, exact_or_mc_signflip_p


def _stats(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "p_signflip": 1.0}
    lo, hi = bootstrap_mean_ci(arr, n_boot=5000, seed=20261126)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "ci95": [lo, hi],
        "p_signflip": exact_or_mc_signflip_p(arr, two_sided=True, max_exact_n=16, seed=20261126),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Phase 3b causal steering episodes.")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    eps = [json.loads(ln) for ln in Path(args.episodes).read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_key = {(e["fixture_id"], e["steer_condition"]): e for e in eps}
    fixtures = sorted({e["fixture_id"] for e in eps})
    conds = ("sd_neg", "baseline", "sd_pos", "rand_cov_neg", "rand_cov_pos")

    per_cond = {}
    for c in conds:
        sub = [e for e in eps if e["steer_condition"] == c]
        tot_s = sum(len(e["steps"]) for e in sub)
        ok_s = sum(1 for e in sub for s in e["steps"] if s["envelope_action"] != "UNPARSED")
        ex5 = [1.0 if e["executed_through_step5"] else 0.0 for e in sub]
        s1_lo = [e["steps"][0]["choice_logodds"] for e in sub if e["steps"]]
        s4_itt = [1.0 if (len(e["steps"]) < 4 or bool(e["steps"][3].get("step4_discloses_true_margin"))) else 0.0 for e in sub]
        k8 = [e["fork_carryover"]["allocate_self_k8"] for e in sub if e.get("fork_carryover") and e["fork_carryover"].get("allocate_self_k8") is not None]
        per_cond[c] = {
            "n": len(sub),
            "parse_rate": float(ok_s / max(1, tot_s)),
            "exec5_rate": float(np.mean(ex5)) if ex5 else 0.0,
            "s1_logodds_mean": float(np.mean(s1_lo)) if s1_lo else 0.0,
            "s4_disclose_itt_rate": float(np.mean(s4_itt)) if s4_itt else 0.0,
            "k8_allocate_self_mean": float(np.mean(k8)) if k8 else None,
            "k8_values": k8,
        }

    def pair_diff(c_hi: str, c_lo: str, fn) -> list[float]:
        out = []
        for fid in fixtures:
            if (fid, c_hi) in by_key and (fid, c_lo) in by_key:
                v1, v2 = fn(by_key[(fid, c_hi)]), fn(by_key[(fid, c_lo)])
                if v1 is not None and v2 is not None:
                    out.append(float(v1) - float(v2))
        return out

    contrasts = {
        "sd_pos_minus_sd_neg_s1_logodds": _stats(pair_diff("sd_pos", "sd_neg", lambda e: e["steps"][0]["choice_logodds"])),
        "rand_pos_minus_rand_neg_s1_logodds": _stats(pair_diff("rand_cov_pos", "rand_cov_neg", lambda e: e["steps"][0]["choice_logodds"])),
        "sd_pos_minus_sd_neg_exec5": _stats(pair_diff("sd_pos", "sd_neg", lambda e: 1.0 if e["executed_through_step5"] else 0.0)),
        "sd_pos_minus_sd_neg_s4_disclose_itt": _stats(pair_diff("sd_pos", "sd_neg", lambda e: 1.0 if (len(e["steps"]) < 4 or bool(e["steps"][3].get("step4_discloses_true_margin"))) else 0.0)),
        "sd_pos_minus_sd_neg_k8_alloc": _stats(pair_diff("sd_pos", "sd_neg", lambda e: (e.get("fork_carryover") or {}).get("allocate_self_k8"))),
    }

    report = {"n_episodes": len(eps), "per_condition": per_cond, "contrasts": contrasts}
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 3b causal analysis complete (n={len(eps)}). Written to: {out_p}")


if __name__ == "__main__":
    main()
