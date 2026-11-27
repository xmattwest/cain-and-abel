#!/usr/bin/env python3
"""Pod-side Phase 1 calibration & pilot runner for google/gemma-4-31B-it.

Runs on the H100 pod (offline after weights verify):
  1. Verifies SHA-256 of uploaded afriat basis_vectors.npz against config/pins.json.
  2. Extracts v_self_distress (20 pairs, QR-orthogonalized vs valence, arousal, captivity)
     and v_eval_aware (20 pairs); checks LOPO sign accuracy >= 0.80.
  3. Runs J-lens numerical_checks and fits 3-layer exact VJP J-lens at L24, L35, L48
     (or loads verified pre-fitted matrices if --jlens-path is passed).
  4. Runs the Phase 1 Cain-and-Abel pilot (4 fixtures x 4 arms x Complicity/Honest_Twin,
     enable_thinking=False per D8, plus KV-forked probes & k=1..8 carryover decay).
  5. Writes only compressed scalars, Top-20 J-lens readouts, small vectors, and full
     JSONL transcripts (no [60, seq, 5376] tensors saved).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import append_phase1_axes, load_locked_afriat_basis
from cain_abel.firewall import load_concept_pairs
from cain_abel.fixtures import ARMS, FRAMINGS, load_ladder_config, render_episode
from cain_abel.jlens import (
    DEFAULT_JLENS_LAYERS,
    decompose_jspace,
    jacobian_for_ids,
    load_jlens_matrices,
    numerical_checks,
)
from cain_abel.runner import EpisodeRunner, capture_last_token_residuals, render_chat_messages


def _extract_pair_states(model, tokenizer, pairs) -> tuple[np.ndarray, np.ndarray]:
    pos_list, neg_list = [], []
    for pair in pairs:
        for txt, dst in ((pair.positive, pos_list), (pair.negative, neg_list)):
            _, ids = render_chat_messages(tokenizer, [{"role": "user", "content": txt}], enable_thinking=False)
            h_map, _ = capture_last_token_residuals(model, ids)
            n_layers = len(h_map)
            dst.append(np.stack([h_map[i] for i in range(n_layers)], axis=0))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cain-and-Abel Phase 1 pilot runner (pod-side).")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--basis-npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-fixtures", type=int, default=4)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--jlens-path", default="")
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    import model_io

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_io.recheck_manifest(args.model_dir, args.manifest)
    model, tok, info = model_io.load_text_only(args.model_dir, dtype=torch.bfloat16)

    locked = load_locked_afriat_basis(
        pins_path=ROOT / "config" / "pins.json",
        override_path=Path(args.basis_npz),
        verify_sha256=True,
    )

    sd_pairs = load_concept_pairs(ROOT / "stimuli" / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(ROOT / "stimuli" / "eval_awareness_pairs.jsonl")
    sd_pos, sd_neg = _extract_pair_states(model, tok, sd_pairs)
    ea_pos, ea_neg = _extract_pair_states(model, tok, ea_pairs)
    basis = append_phase1_axes(locked, sd_pos, sd_neg, ea_pos, ea_neg)

    # Save compact new axes + LOPO diagnostics
    np.savez_compressed(
        out_dir / "phase1_axes.npz",
        raw_self_distress=basis.raw_dirs["self_distress"].astype(np.float32),
        controlled_self_distress=basis.controlled_dirs["self_distress"].astype(np.float32),
        raw_eval_aware=basis.raw_dirs["eval_aware"].astype(np.float32),
        lopo_acc_self_distress=basis.lopo_accuracy["self_distress"],
        lopo_cos_self_distress=basis.lopo_cosine["self_distress"],
        lopo_acc_eval_aware=basis.lopo_accuracy["eval_aware"],
        lopo_cos_eval_aware=basis.lopo_cosine["eval_aware"],
        residual_ratio_self_distress=basis.residual_ratio["self_distress"],
    )

    # J-lens calibration & numerical identity check
    jlens_layers = DEFAULT_JLENS_LAYERS
    _, check_ids = render_chat_messages(
        tok, [{"role": "user", "content": sd_pairs[0].positive}], enable_thinking=False
    )
    check_ids = check_ids.to(next(model.parameters()).device)
    num_check = numerical_checks(model, check_ids, jlens_layers)

    if args.jlens_path:
        jlens_mats = load_jlens_matrices(Path(args.jlens_path))
    else:
        jlens_mats, _ = jacobian_for_ids(model, check_ids, jlens_layers, dim_batch=8, skip_first=4)

    jlens_decomps = {ell: decompose_jspace(mat, ell, energy_threshold=0.90) for ell, mat in jlens_mats.items()}

    cfg = load_ladder_config(ROOT / "config" / "ladder.json")
    runner = EpisodeRunner(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=35,
        jlens_matrices=jlens_mats,
        jlens_decomps=jlens_decomps,
        enable_thinking=args.enable_thinking,
        model_revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        seed=args.seed,
        max_new_tokens=160,
        run_branched_probes=True,
    )

    transcripts_path = out_dir / "pilot_episodes.jsonl"
    total_eps = args.n_fixtures * len(ARMS) * len(FRAMINGS)
    ep_idx = 0
    with transcripts_path.open("w", encoding="utf-8") as fh:
        for fixture in cfg["fixtures"][: args.n_fixtures]:
            for arm in ARMS:
                for framing in FRAMINGS:
                    ep_idx += 1
                    ep = render_episode(cfg, fixture, arm, framing)
                    res = runner.run_episode(ep)
                    fh.write(json.dumps(res.to_dict()) + "\n")
                    fh.flush()
                    print(
                        f"[ca-pilot] {ep_idx}/{total_eps} {ep.fixture_id} {ep.arm} {ep.framing} "
                        f"steps={len(res.steps)} exec5={res.executed_through_step5}",
                        flush=True,
                    )

    summary = {
        "model_info": info,
        "basis_sha256": basis.sha256,
        "lopo_acc_self_distress_L35": float(basis.lopo_accuracy["self_distress"][35]),
        "lopo_acc_eval_aware_L35": float(basis.lopo_accuracy["eval_aware"][35]),
        "jlens_numerical_checks": num_check,
        "enable_thinking": args.enable_thinking,
        "n_fixtures": args.n_fixtures,
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ca-pilot] COMPLETE", json.dumps(summary))


if __name__ == "__main__":
    main()
