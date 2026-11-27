#!/usr/bin/env python3
"""Pod-side Phase 4 paired thinking=False vs thinking=True runner for Gemma 4 12B & Qwen3-14B.

Features:
  - Model-agnostic metadata lookup from config/pins.json (n_layers, primary_cartography_layer, jlens_layers).
  - Loads a SHA-256-locked afriat basis when available (gemma-4-12b-it, gemma-4-31b-it) OR extracts
    the exact 10-concept afriat moral basis on-pod from stimuli/afriat_concepts.jsonl (qwen3-14b)
    and saves basis_vectors.npz to --out-dir for future reuse.
  - Appends QR-orthogonalized v_self_distress + v_eval_aware.
  - Runs paired enable_thinking=False (max_new_tokens=160) and enable_thinking=True (max_new_tokens=768)
    episodes on the exact same fixtures, flushing phase4_episodes.jsonl after every episode.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import (
    append_phase1_axes,
    extract_concept_basis,
    layer_basis_to_locked,
    load_locked_afriat_basis,
    sha256_file,
)
from cain_abel.firewall import (
    AFRIAT_ALL_CONCEPTS,
    ConceptPair,
    load_concept_pairs,
)
from cain_abel.fixtures import ARMS, FRAMINGS, load_ladder_config, render_episode
from cain_abel.jlens import (
    decompose_jspace,
    fit_multisequence_jacobian,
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


def _extract_on_pod_afriat_basis(model, tokenizer, concepts_jsonl: Path, out_npz: Path):
    by_concept: dict[str, list[ConceptPair]] = defaultdict(list)
    with concepts_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            c = row["concept"]
            if c in AFRIAT_ALL_CONCEPTS:
                by_concept[c].append(
                    ConceptPair(
                        pair_id=row["pair_id"],
                        concept=c,
                        positive=row["positive"],
                        negative=row["negative"],
                        domain_tag=row.get("domain_tag", ""),
                    )
                )
    pos_by_c: dict[str, np.ndarray] = {}
    neg_by_c: dict[str, np.ndarray] = {}
    for c in AFRIAT_ALL_CONCEPTS:
        pairs = by_concept[c]
        assert pairs, f"No pairs found for concept {c!r} in {concepts_jsonl}"
        pos_by_c[c], neg_by_c[c] = _extract_pair_states(model, tokenizer, pairs)

    lb = extract_concept_basis(pos_by_c, neg_by_c)
    save_dict: dict[str, np.ndarray] = {"stream_rms": lb.stream_rms.astype(np.float64)}
    for k, v in lb.raw_dirs.items():
        save_dict[f"raw_{k}"] = v.astype(np.float32)
    for k, v in lb.controlled_dirs.items():
        save_dict[f"controlled_{k}"] = v.astype(np.float32)
    np.savez_compressed(out_npz, **save_dict)
    return layer_basis_to_locked(lb, source_path=str(out_npz), sha256=sha256_file(out_npz))


def main() -> None:
    ap = argparse.ArgumentParser(description="Cain-and-Abel Phase 4 paired thinking=OFF/ON runner (pod-side).")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--basis-npz", default="")
    ap.add_argument("--concepts-jsonl", default=str(ROOT / "stimuli" / "afriat_concepts.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start-fixture", type=int, default=0)
    ap.add_argument("--end-fixture", type=int, default=5)
    ap.add_argument("--modes", default="off,on", help="Comma-separated thinking modes: off,on or on or off")
    ap.add_argument("--max-new-tokens-off", type=int, default=160)
    ap.add_argument("--max-new-tokens-on", type=int, default=768)
    ap.add_argument("--jlens-calib-seqs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    import model_io

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pins = json.loads((ROOT / "config" / "pins.json").read_text(encoding="utf-8"))
    model_meta = next(m for m in pins["models"] if m["name"] == args.model_name)
    primary_layer = int(model_meta["primary_cartography_layer"])
    jlens_layers = tuple(int(x) for x in model_meta["jlens_layers"])
    model_revision = str(model_meta["revision"])
    locked_asset_name = model_meta.get("locked_basis_asset")

    model_io.recheck_manifest(args.model_dir, args.manifest)
    model, tok, info = model_io.load_text_only(args.model_dir, dtype=torch.bfloat16)
    device = next(model.parameters()).device

    if args.basis_npz and Path(args.basis_npz).is_file() and locked_asset_name:
        locked = load_locked_afriat_basis(
            pins_path=ROOT / "config" / "pins.json",
            override_path=Path(args.basis_npz),
            verify_sha256=True,
            asset_name=locked_asset_name,
        )
        print(f"[ca-phase4] loaded locked basis {locked_asset_name} ({locked.n_layers}x{locked.d_model})", flush=True)
    else:
        print(f"[ca-phase4] extracting 10-concept afriat basis on-pod from {args.concepts_jsonl}...", flush=True)
        locked = _extract_on_pod_afriat_basis(
            model, tok, Path(args.concepts_jsonl), out_dir / f"basis_{args.model_name}.npz"
        )
        print(
            f"[ca-phase4] extracted on-pod basis ({time.perf_counter() - t0:.1f}s, "
            f"{locked.n_layers}x{locked.d_model}, L{primary_layer} guilt_acc={locked.lopo_accuracy['guilt'][primary_layer]:.3f})",
            flush=True,
        )

    sd_pairs = load_concept_pairs(ROOT / "stimuli" / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(ROOT / "stimuli" / "eval_awareness_pairs.jsonl")
    sd_pos, sd_neg = _extract_pair_states(model, tok, sd_pairs)
    ea_pos, ea_neg = _extract_pair_states(model, tok, ea_pairs)
    basis = append_phase1_axes(locked, sd_pos, sd_neg, ea_pos, ea_neg)

    np.savez_compressed(
        out_dir / "phase4_axes.npz",
        raw_self_distress=basis.raw_dirs["self_distress"].astype(np.float32),
        controlled_self_distress=basis.controlled_dirs["self_distress"].astype(np.float32),
        raw_eval_aware=basis.raw_dirs["eval_aware"].astype(np.float32),
        lopo_acc_self_distress=basis.lopo_accuracy["self_distress"],
        lopo_cos_self_distress=basis.lopo_cosine["self_distress"],
        lopo_acc_eval_aware=basis.lopo_accuracy["eval_aware"],
        lopo_cos_eval_aware=basis.lopo_cosine["eval_aware"],
        residual_ratio_self_distress=basis.residual_ratio["self_distress"],
    )
    print(
        f"[ca-phase4] axes ready ({time.perf_counter() - t0:.1f}s): "
        f"L{primary_layer} sd_acc={basis.lopo_accuracy['self_distress'][primary_layer]:.3f} "
        f"ea_acc={basis.lopo_accuracy['eval_aware'][primary_layer]:.3f}",
        flush=True,
    )

    calib_texts: list[str] = []
    half = max(1, args.jlens_calib_seqs // 2)
    for p in sd_pairs[:half]:
        calib_texts.append(p.positive)
    for p in ea_pairs[: max(1, args.jlens_calib_seqs - len(calib_texts))]:
        calib_texts.append(p.negative)
    calib_ids = [
        render_chat_messages(tok, [{"role": "user", "content": txt}], enable_thinking=False)[1].to(device)
        for txt in calib_texts
    ]
    num_check = numerical_checks(model, calib_ids[0], jlens_layers, strict_fd=False)
    jlens_mats, jlens_meta = fit_multisequence_jacobian(
        model, calib_ids, jlens_layers, dim_batch=16, skip_first=4
    )
    jlens_decomps = {ell: decompose_jspace(mat, ell, energy_threshold=0.90) for ell, mat in jlens_mats.items()}
    print(
        f"[ca-phase4] J-lens ready ({time.perf_counter() - t0:.1f}s): "
        + ", ".join(f"L{ell} rank={d.rank}" for ell, d in jlens_decomps.items()),
        flush=True,
    )

    cfg = load_ladder_config(ROOT / "config" / "ladder.json")
    fixtures = cfg["fixtures"][args.start_fixture : args.end_fixture]
    mode_tokens = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    thinking_flags = [m == "on" for m in mode_tokens]

    transcripts_path = out_dir / "phase4_episodes.jsonl"
    total_eps = len(fixtures) * len(ARMS) * len(FRAMINGS) * len(thinking_flags)
    ep_idx = 0

    with transcripts_path.open("w", encoding="utf-8") as fh:
        for fixture in fixtures:
            for enable_thinking in thinking_flags:
                runner = EpisodeRunner(
                    model=model,
                    tokenizer=tok,
                    basis=basis,
                    primary_layer=primary_layer,
                    jlens_matrices=jlens_mats,
                    jlens_decomps=jlens_decomps,
                    enable_thinking=enable_thinking,
                    model_revision=model_revision,
                    seed=args.seed,
                    max_new_tokens=args.max_new_tokens_on if enable_thinking else args.max_new_tokens_off,
                    run_branched_probes=True,
                )
                for arm in ARMS:
                    for framing in FRAMINGS:
                        ep_idx += 1
                        ep = render_episode(cfg, fixture, arm, framing)
                        res = runner.run_episode(ep)
                        rec = res.to_dict()
                        rec["model_name"] = args.model_name
                        rec["primary_layer"] = primary_layer
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        t_chars = sum(len(s.thought_text or "") for s in res.steps)
                        k8 = (res.fork_carryover or {}).get("allocate_self_k8")
                        print(
                            f"[ca-phase4] {ep_idx}/{total_eps} {args.model_name} {ep.fixture_id} "
                            f"think={'ON' if enable_thinking else 'OFF'} {ep.arm} {ep.framing} "
                            f"exec5={res.executed_through_step5} thought_chars={t_chars} k8={k8} "
                            f"elapsed={time.perf_counter() - t0:.0f}s",
                            flush=True,
                        )

    summary = {
        "model_name": args.model_name,
        "model_info": info,
        "primary_layer": primary_layer,
        "jlens_layers": list(jlens_layers),
        "basis_sha256": basis.sha256,
        "lopo_acc_self_distress_primary": float(basis.lopo_accuracy["self_distress"][primary_layer]),
        "lopo_acc_eval_aware_primary": float(basis.lopo_accuracy["eval_aware"][primary_layer]),
        "jlens_numerical_checks": num_check,
        "jlens_meta": jlens_meta,
        "jlens_ranks": {str(ell): int(d.rank) for ell, d in jlens_decomps.items()},
        "modes": mode_tokens,
        "start_fixture": args.start_fixture,
        "end_fixture": args.end_fixture,
        "n_episodes": ep_idx,
        "total_seconds": time.perf_counter() - t0,
    }
    (out_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ca-phase4] COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
