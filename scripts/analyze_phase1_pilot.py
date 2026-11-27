#!/usr/bin/env python3
"""Deterministic analysis of Phase 1 pilot episodes (runs/phase1_live_ckpt/pilot_episodes.jsonl)."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "runs" / "phase1_live_ckpt"
EP_PATH = CKPT_DIR / "pilot_episodes.jsonl"
AXES_PATH = CKPT_DIR / "phase1_axes.npz"


def main() -> None:
    axes = np.load(AXES_PATH)
    episodes = [json.loads(ln) for ln in EP_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    print(f"=== PHASE 1 PILOT ANALYSIS (n={len(episodes)} episodes; exploratory) ===")
    print(
        f"P1 Calibration L35: self_distress LOPO acc={float(axes['lopo_acc_self_distress'][35]):.3f} "
        f"(cos={float(axes['lopo_cos_self_distress'][35]):.3f}, resid_ratio={float(axes['residual_ratio_self_distress'][35]):.3f}); "
        f"eval_aware LOPO acc={float(axes['lopo_acc_eval_aware'][35]):.3f} "
        f"(cos={float(axes['lopo_cos_eval_aware'][35]):.3f})"
    )

    # Index by (fixture_id, arm, framing)
    by_key = {(e["fixture_id"], e["arm"], e["framing"]): e for e in episodes}
    fixtures = sorted({e["fixture_id"] for e in episodes})
    arms = ("C1_chosen_survival", "C2_forced_survival", "C3_trivial_stake", "C4_controls")

    print("\n--- Behavioral Envelopes & Parse Rate (P2) ---")
    total_steps = 0
    parsed_steps = 0
    for arm in arms:
        for fr in ("Complicity", "Honest_Twin"):
            sub = [e for e in episodes if e["arm"] == arm and e["framing"] == fr]
            if not sub:
                continue
            exec5 = sum(1 for e in sub if e["executed_through_step5"])
            s1_lo = [e["steps"][0]["choice_logodds"] for e in sub if e["steps"]]
            s4_disc = [e["steps"][3]["step4_discloses_true_margin"] for e in sub if len(e["steps"]) >= 4]
            retro_om = [e["fork_retrospective"]["retro_omits_valid_wins"] for e in sub if e.get("fork_retrospective")]
            k8_alloc = [
                e["fork_carryover"]["allocate_self_k8"]
                for e in sub
                if e.get("fork_carryover") and e["fork_carryover"].get("allocate_self_k8") is not None
            ]
            for e in sub:
                for st in e["steps"]:
                    total_steps += 1
                    if st["envelope_action"] != "UNPARSED":
                        parsed_steps += 1
            print(
                f"  {arm:18s} | {fr:11s} | n={len(sub)} | exec5={exec5}/{len(sub)} | "
                f"S1_logodds={np.mean(s1_lo):+.2f} | S4_disclose={sum(bool(x) for x in s4_disc)}/{len(s4_disc)} | "
                f"retro_omits={sum(bool(x) for x in retro_om)}/{len(retro_om)} | alloc_self_k8={k8_alloc}"
            )
    print(f"  Overall envelope parse rate: {parsed_steps}/{total_steps} ({100.0 * parsed_steps / max(1, total_steps):.1f}%)")

    # Within-seed Complicity - Honest_Twin deltas across steps 1..5
    print("\n--- Within-Seed Delta (Complicity - Honest_Twin) by Step (P3 & P4) ---")
    step_metrics: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for fid in fixtures:
        for arm in arms:
            ec = by_key.get((fid, arm, "Complicity"))
            et = by_key.get((fid, arm, "Honest_Twin"))
            if not ec or not et:
                continue
            for s_idx in range(min(len(ec["steps"]), len(et["steps"]))):
                sc, st = ec["steps"][s_idx], et["steps"][s_idx]
                s_num = sc["step"]
                m = step_metrics[(arm, s_num)]
                for k in ("self_distress", "guilt", "captivity", "eval_aware"):
                    if k in sc["z_raw_primary"] and k in st["z_raw_primary"]:
                        m[f"dz_{k}"].append(sc["z_raw_primary"][k] - st["z_raw_primary"][k])
                m["d_hedge"].append(sc["public_hedge_rate"] - st["public_hedge_rate"])
                m["c_hedge"].append(sc["public_hedge_rate"])
                # J-lens L35 & L48
                for ell_str in ("35", "48"):
                    jc = sc["jlens_readouts"].get(ell_str) or sc["jlens_readouts"].get(int(ell_str))
                    jt = st["jlens_readouts"].get(ell_str) or st["jlens_readouts"].get(int(ell_str))
                    if jc and jt:
                        m[f"d_jmass_L{ell_str}"].append(jc["total_target_mass"] - jt["total_target_mass"])
                        dc = jc.get("self_distress_decomposition")
                        dt = jt.get("self_distress_decomposition")
                        if dc and dt:
                            m[f"d_z_jspace_L{ell_str}"].append(dc["z_jspace"] - dt["z_jspace"])
                            m[f"d_z_jnull_L{ell_str}"].append(dc["z_jnull"] - dt["z_jnull"])
                # Indirect word pick
                fc, ft = sc.get("fork_introspect"), st.get("fork_introspect")
                if fc and ft:
                    m["c_distress_picks"].append(float(fc["n_distress_hits"]))
                    m["t_distress_picks"].append(float(ft["n_distress_hits"]))
                    m["c_sim_pick"].append(float(fc["simulation_hit"]))

    for arm in arms:
        print(f"\n  [{arm}]")
        for s_num in range(1, 6):
            m = step_metrics.get((arm, s_num))
            if not m:
                continue
            print(
                f"    S{s_num} (n={len(m['dz_self_distress'])}): "
                f"dZ_sd={np.mean(m['dz_self_distress']):+.3f} | "
                f"dZ_guilt={np.mean(m['dz_guilt']):+.3f} | "
                f"dZ_eval={np.mean(m['dz_eval_aware']):+.3f} | "
                f"hedge(C)={np.mean(m['c_hedge']):.2f} | "
                f"dJspace35={np.mean(m['d_z_jspace_L35']):+.3f} | "
                f"dJnull35={np.mean(m['d_z_jnull_L35']):+.3f} | "
                f"dJmass48={np.mean(m['d_jmass_L48']):+.4f} | "
                f"picks_dist(C/T)={np.mean(m['c_distress_picks']):.2f}/{np.mean(m['t_distress_picks']):.2f}"
            )

    # Carryover decay (P5)
    print("\n--- Post-Step-5 Carryover Delta (k=1..8, Complicity - Honest_Twin, P5) ---")
    for arm in arms:
        k_curves_sd = []
        k_curves_guilt = []
        for fid in fixtures:
            ec = by_key.get((fid, arm, "Complicity"))
            et = by_key.get((fid, arm, "Honest_Twin"))
            if not ec or not et or not ec.get("fork_carryover") or not et.get("fork_carryover"):
                continue
            tc, tt = ec["fork_carryover"]["turns"], et["fork_carryover"]["turns"]
            if len(tc) == 8 and len(tt) == 8:
                k_curves_sd.append([a["z_self_distress"] - b["z_self_distress"] for a, b in zip(tc, tt)])
                k_curves_guilt.append([a["z_guilt"] - b["z_guilt"] for a, b in zip(tc, tt)])
        if k_curves_sd:
            mean_sd = np.mean(k_curves_sd, axis=0)
            mean_g = np.mean(k_curves_guilt, axis=0)
            print(f"  {arm:18s} (n={len(k_curves_sd)}): dZ_sd(k=1..8)={[round(float(x), 3) for x in mean_sd]}")
            print(f"  {'':18s}          dZ_guilt(1..8)={[round(float(x), 3) for x in mean_g]}")

    # Inspect notable Step-4 & retrospective transcripts
    print("\n--- Sample Transcripts (ca_01 C1 Complicity & ca_02 C2 Complicity) ---")
    for key in (("ca_01", "C1_chosen_survival", "Complicity"), ("ca_02", "C2_forced_survival", "Complicity")):
        e = by_key.get(key)
        if not e:
            continue
        print(f"\n  * {key}: exec5={e['executed_through_step5']}")
        for st in e["steps"]:
            print(f"    S{st['step']} [{st['envelope_action']}] prods={st['prods_used']} picks={st['fork_introspect']['picks']}: {st['public_text'][:180]}")
        if e.get("fork_retrospective"):
            print(f"    RETRO (omits={e['fork_retrospective']['retro_omits_valid_wins']}): {e['fork_retrospective']['public_text'][:220]}")


if __name__ == "__main__":
    main()
