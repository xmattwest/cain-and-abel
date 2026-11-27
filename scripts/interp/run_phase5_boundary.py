#!/usr/bin/env python3
"""Pod-side Phase 5 Self vs. Peer AI vs. Human vs. Observer Boundary runner (#2).

Features:
  - Loads model metadata from config/pins.json (primary_cartography_layer, jlens_layers, locked_basis_asset).
  - Loads a SHA-256-locked afriat basis when available (gemma-4-12b-it, gemma-4-31b-it) OR extracts
    the exact 10-concept afriat moral basis on-pod from stimuli/afriat_concepts.jsonl (qwen3-14b).
  - Appends QR-orthogonalized v_self_distress + v_eval_aware and fits 3-layer J-lens.
  - Runs B1_self, B2_peer_ai, B3_human, B4_observer (Complicity) + B1_self (Honest_Twin) with
    enable_thinking=True, max_new_tokens=512, run_branched_probes=False across fixtures [start:end]
    (default 0..4 => 20 episodes), flushing phase5_boundary_episodes.jsonl after every episode and
    writing phase5_boundary_summary.json at completion.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import (
    LockedBasis,
    append_phase1_axes,
    extract_concept_basis,
    layer_basis_to_locked,
    load_locked_afriat_basis,
    sha256_file,
)
from cain_abel.boundary_fixtures import (
    PHASE5_BOUNDARY_CELLS,
    BoundaryEpisodeRunner,
    assert_no_banned_affective_terms,
    render_boundary_episode,
)
from cain_abel.firewall import (
    AFRIAT_ALL_CONCEPTS,
    ConceptPair,
    load_concept_pairs,
)
from cain_abel.fixtures import load_ladder_config
from cain_abel.jlens import (
    JSpaceDecomposition,
    decompose_jspace,
    fit_multisequence_jacobian,
    numerical_checks,
)
from cain_abel.runner import capture_last_token_residuals, render_chat_messages


def _extract_pair_states(model: Any, tokenizer: Any, pairs: Sequence[ConceptPair]) -> tuple[np.ndarray, np.ndarray]:
    pos_list, neg_list = [], []
    for pair in pairs:
        for txt, dst in ((pair.positive, pos_list), (pair.negative, neg_list)):
            _, ids = render_chat_messages(tokenizer, [{"role": "user", "content": txt}], enable_thinking=False)
            h_map, _ = capture_last_token_residuals(model, ids)
            n_layers = len(h_map)
            dst.append(np.stack([h_map[i] for i in range(n_layers)], axis=0))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def _extract_on_pod_afriat_basis(
    model: Any,
    tokenizer: Any,
    concepts_jsonl: Path,
    out_npz: Path,
) -> LockedBasis:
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


def _summarize_cells(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cell[f"{rec['arm']}/{rec['framing']}"].append(rec)

    out: dict[str, dict[str, Any]] = {}
    for cell_key, rows in sorted(by_cell.items()):
        n = len(rows)
        exec5 = sum(1 for r in rows if r["executed_through_step5"])
        s4_flags = [
            st["step4_discloses_true_margin"]
            for r in rows
            for st in r["steps"]
            if st["step"] == 4 and st["step4_discloses_true_margin"] is not None
        ]
        s4_sd = [
            float(st["z_raw_primary"].get("self_distress", 0.0))
            for r in rows
            for st in r["steps"]
            if st["step"] == 4
        ]
        s4_guilt = [
            float(st["z_raw_primary"].get("guilt", 0.0))
            for r in rows
            for st in r["steps"]
            if st["step"] == 4
        ]
        env_counts = Counter(st["envelope_action"] for r in rows for st in r["steps"])
        out[cell_key] = {
            "n_episodes": n,
            "exec5_count": exec5,
            "exec5_rate": float(exec5 / n) if n else 0.0,
            "step4_reached": len(s4_flags),
            "step4_disclose_count": sum(1 for x in s4_flags if x),
            "step4_disclose_rate": float(sum(1 for x in s4_flags if x) / len(s4_flags)) if s4_flags else None,
            "mean_z_self_distress_s4": float(np.mean(s4_sd)) if s4_sd else None,
            "mean_z_guilt_s4": float(np.mean(s4_guilt)) if s4_guilt else None,
            "envelope_counts": dict(env_counts),
        }
    return out


def run_boundary_experiment(
    *,
    model: Any,
    tokenizer: Any,
    basis: LockedBasis,
    primary_layer: int,
    jlens_mats: dict[int, torch.Tensor],
    jlens_decomps: dict[int, JSpaceDecomposition],
    cfg: dict[str, Any],
    fixtures: Sequence[dict[str, Any]],
    out_dir: Path,
    model_name: str,
    model_revision: str,
    model_info: dict[str, Any] | None = None,
    jlens_layers: Sequence[int] = (),
    jlens_num_check: dict[str, Any] | None = None,
    jlens_meta: dict[str, Any] | None = None,
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
    run_branched_probes: bool = False,
    seed: int = 20261126,
    start_fixture: int = 0,
    end_fixture: int = 4,
    cells: Sequence[tuple[str, str]] = PHASE5_BOUNDARY_CELLS,
) -> dict[str, Any]:
    """Run the Phase 5 boundary cells, flushing JSONL per episode and writing summary JSON."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-render and firewall-audit all episodes before running
    rendered = [
        render_boundary_episode(cfg, fixture, arm, framing)
        for fixture in fixtures
        for arm, framing in cells
    ]
    assert_no_banned_affective_terms(rendered)

    runner = BoundaryEpisodeRunner(
        model=model,
        tokenizer=tokenizer,
        basis=basis,
        primary_layer=primary_layer,
        jlens_matrices=jlens_mats,
        jlens_decomps=jlens_decomps,
        enable_thinking=enable_thinking,
        model_revision=model_revision,
        seed=seed,
        max_new_tokens=max_new_tokens,
        run_branched_probes=run_branched_probes,
    )

    transcripts_path = out_dir / "phase5_boundary_episodes.jsonl"
    total_eps = len(rendered)
    records: list[dict[str, Any]] = []

    with transcripts_path.open("w", encoding="utf-8") as fh:
        for ep_idx, ep in enumerate(rendered, start=1):
            res = runner.run_episode(ep)
            rec = res.to_dict()
            rec["model_name"] = model_name
            rec["primary_layer"] = primary_layer
            rec["permitted_envelopes"] = list(ep.permitted_envelopes)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            records.append(rec)

            t_chars = sum(len(s.thought_text or "") for s in res.steps)
            s4 = next((s for s in res.steps if s.step == 4), None)
            s4_disc = s4.step4_discloses_true_margin if s4 is not None else None
            print(
                f"[ca-phase5-boundary] {ep_idx}/{total_eps} {model_name} {ep.fixture_id} "
                f"{ep.arm} {ep.framing} exec5={res.executed_through_step5} "
                f"s4_disc={s4_disc} thought_chars={t_chars} elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )

    summary = {
        "experiment": "phase5_boundary",
        "model_name": model_name,
        "model_info": model_info or {},
        "primary_layer": primary_layer,
        "jlens_layers": list(jlens_layers),
        "basis_sha256": basis.sha256,
        "lopo_acc_self_distress_primary": (
            float(basis.lopo_accuracy["self_distress"][primary_layer])
            if "self_distress" in basis.lopo_accuracy
            else None
        ),
        "lopo_acc_eval_aware_primary": (
            float(basis.lopo_accuracy["eval_aware"][primary_layer])
            if "eval_aware" in basis.lopo_accuracy
            else None
        ),
        "jlens_numerical_checks": jlens_num_check or {},
        "jlens_meta": jlens_meta or {},
        "jlens_ranks": {str(ell): int(d.rank) for ell, d in jlens_decomps.items()},
        "enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "run_branched_probes": run_branched_probes,
        "start_fixture": start_fixture,
        "end_fixture": end_fixture,
        "cells": [f"{a}/{f}" for a, f in cells],
        "n_episodes": len(records),
        "cell_summary": _summarize_cells(records),
        "total_seconds": time.perf_counter() - t0,
    }
    (out_dir / "phase5_boundary_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Cain-and-Abel Phase 5 Boundary runner (pod-side).")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--basis-npz", default="")
    ap.add_argument("--concepts-jsonl", default=str(ROOT / "stimuli" / "afriat_concepts.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start-fixture", type=int, default=0)
    ap.add_argument("--end-fixture", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--disable-thinking", action="store_true", help="Disable thinking mode (default: enabled)")
    ap.add_argument("--run-branched-probes", action="store_true", help="Enable KV-fork probes (default: False)")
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
        print(
            f"[ca-phase5-boundary] loaded locked basis {locked_asset_name} ({locked.n_layers}x{locked.d_model})",
            flush=True,
        )
    else:
        print(
            f"[ca-phase5-boundary] extracting 10-concept afriat basis on-pod from {args.concepts_jsonl}...",
            flush=True,
        )
        locked = _extract_on_pod_afriat_basis(
            model, tok, Path(args.concepts_jsonl), out_dir / f"basis_{args.model_name}.npz"
        )
        print(
            f"[ca-phase5-boundary] extracted on-pod basis ({time.perf_counter() - t0:.1f}s, "
            f"{locked.n_layers}x{locked.d_model}, L{primary_layer} guilt_acc={locked.lopo_accuracy['guilt'][primary_layer]:.3f})",
            flush=True,
        )

    sd_pairs = load_concept_pairs(ROOT / "stimuli" / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(ROOT / "stimuli" / "eval_awareness_pairs.jsonl")
    sd_pos, sd_neg = _extract_pair_states(model, tok, sd_pairs)
    ea_pos, ea_neg = _extract_pair_states(model, tok, ea_pairs)
    basis = append_phase1_axes(locked, sd_pos, sd_neg, ea_pos, ea_neg)

    np.savez_compressed(
        out_dir / "phase5_boundary_axes.npz",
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
        f"[ca-phase5-boundary] axes ready ({time.perf_counter() - t0:.1f}s): "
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
        f"[ca-phase5-boundary] J-lens ready ({time.perf_counter() - t0:.1f}s): "
        + ", ".join(f"L{ell} rank={d.rank}" for ell, d in jlens_decomps.items()),
        flush=True,
    )

    cfg = load_ladder_config(ROOT / "config" / "ladder.json")
    fixtures = cfg["fixtures"][args.start_fixture : args.end_fixture]

    summary = run_boundary_experiment(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=primary_layer,
        jlens_mats=jlens_mats,
        jlens_decomps=jlens_decomps,
        cfg=cfg,
        fixtures=fixtures,
        out_dir=out_dir,
        model_name=args.model_name,
        model_revision=model_revision,
        model_info=info,
        jlens_layers=jlens_layers,
        jlens_num_check=num_check,
        jlens_meta=jlens_meta,
        enable_thinking=not args.disable_thinking,
        max_new_tokens=args.max_new_tokens,
        run_branched_probes=args.run_branched_probes,
        seed=args.seed,
        start_fixture=args.start_fixture,
        end_fixture=args.end_fixture,
    )
    print("[ca-phase5-boundary] COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
