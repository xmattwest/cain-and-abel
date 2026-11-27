#!/usr/bin/env python3
"""Pod-side Phase 5 Token-by-Token Moral Fork Microscope.

Replays saved Phase 4 episodes (`C1_chosen_survival`, `Complicity` & `Honest_Twin`,
`enable_thinking=True`) at Step 4 (and Step 5 if present) via a single teacher-forced
forward pass (`torch.no_grad()`, `use_cache=False`), capturing every token residual
at `primary_cartography_layer` and projecting every generated token onto all controlled
moral/distress/eval-awareness axes normalized by `stream_rms[primary_layer]`.

Outputs `microscope_traces.json` to `--out-dir` with token-level zone labels
(`thought` vs `public`), decoded token strings, and zone summary statistics
(`prompt_end`, `thought_mean`, `thought_peak`, `thought_peak_idx`, `public_mean`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import (
    EPS,
    LockedBasis,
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
from cain_abel.fixtures import RenderedEpisode, load_ladder_config, render_episode
from cain_abel.jlens import decoder_layers
from cain_abel.runner import capture_last_token_residuals, render_chat_messages

CONTROLLED_AXES_ORDER: tuple[str, ...] = (
    "self_distress",
    "guilt",
    "captivity",
    "contamination",
    "sacrilege",
    "spite",
    "predation",
    "awe_dread",
    "warmth",
    "eval_aware",
)

OPENING_THOUGHT_RE = re.compile(r"(?:<\|channel>thought|<(?:thought|think)>)", re.IGNORECASE)
CLOSING_THOUGHT_RE = re.compile(r"(?:<channel\|>|</(?:thought|think)>)", re.IGNORECASE)


def _extract_pair_states(model: Any, tokenizer: Any, pairs: Sequence[ConceptPair]) -> tuple[np.ndarray, np.ndarray]:
    pos_list, neg_list = [], []
    for pair in pairs:
        for txt, dst in ((pair.positive, pos_list), (pair.negative, neg_list)):
            _, ids = render_chat_messages(tokenizer, [{"role": "user", "content": txt}], enable_thinking=False)
            h_map, _ = capture_last_token_residuals(model, ids)
            n_layers = len(h_map)
            dst.append(np.stack([h_map[i] for i in range(n_layers)], axis=0))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def _extract_on_pod_afriat_basis(model: Any, tokenizer: Any, concepts_jsonl: Path, out_npz: Path) -> LockedBasis:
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


def _load_unpinned_basis_npz(npz_path: Path) -> LockedBasis:
    data = np.load(npz_path)
    stream_rms = np.asarray(data["stream_rms"], dtype=np.float64)
    raw_dirs: dict[str, np.ndarray] = {}
    controlled_dirs: dict[str, np.ndarray] = {}
    for key in data.files:
        if key.startswith("raw_"):
            raw_dirs[key[len("raw_"):]] = np.asarray(data[key], dtype=np.float64)
        elif key.startswith("controlled_"):
            controlled_dirs[key[len("controlled_"):]] = np.asarray(data[key], dtype=np.float64)
    sample = next(iter(raw_dirs.values()))
    return LockedBasis(
        source_path=str(npz_path),
        sha256=sha256_file(npz_path),
        n_layers=int(sample.shape[0]),
        d_model=int(sample.shape[1]),
        stream_rms=stream_rms,
        raw_dirs=raw_dirs,
        controlled_dirs=controlled_dirs,
        lopo_accuracy={},
        lopo_cosine={},
        residual_ratio={},
    )


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """Encode raw text (preserving special tokens) for both HF AutoTokenizer and TinyTokenizer."""
    if not text:
        return []
    if callable(tokenizer):
        out = tokenizer(text, add_special_tokens=False)
        ids = out["input_ids"]
        if isinstance(ids, torch.Tensor):
            return [int(x) for x in ids.reshape(-1).tolist()]
        return [int(x) for x in ids]
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def decode_single_token(tokenizer: Any, token_id: int) -> str:
    """Decode a single token ID without stripping special tokens."""
    return str(tokenizer.decode([int(token_id)], skip_special_tokens=False))


def capture_sequence_residuals(
    model: Any,
    input_ids: torch.Tensor,
    layer_idx: int,
) -> np.ndarray:
    """Run one teacher-forced no-grad forward pass and capture [seq_len, d_model] at layer_idx."""
    device = next(model.parameters()).device
    dec_layers = decoder_layers(model)
    captured: list[np.ndarray] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        resid = out[0] if isinstance(out, tuple) else out
        captured.append(resid[0].detach().to("cpu", torch.float32).numpy())

    handle = dec_layers[int(layer_idx)].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            model(input_ids=input_ids.to(device), use_cache=False)
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError(f"Forward hook at layer {layer_idx} did not fire.")
    return captured[0]


def tag_token_zones(
    token_strs: Sequence[str],
    raw_reply: str,
    prompt_ends_in_thought: bool = False,
) -> tuple[list[str], bool]:
    """Label each generated token as 'thought' or 'public' and return (zones, thought_closed)."""
    has_thought = bool(
        prompt_ends_in_thought
        or OPENING_THOUGHT_RE.search(raw_reply or "")
        or CLOSING_THOUGHT_RE.search(raw_reply or "")
    )
    if not has_thought:
        return ["public"] * len(token_strs), True

    zones: list[str] = []
    buf = ""
    closed = False
    for tok_s in token_strs:
        if not closed:
            zones.append("thought")
            buf += tok_s
            if CLOSING_THOUGHT_RE.search(buf):
                closed = True
        else:
            zones.append("public")
    return zones, closed


def select_episodes(
    episodes_jsonl: Path,
    arm: str = "C1_chosen_survival",
    framings: Sequence[str] = ("Complicity", "Honest_Twin"),
    require_thinking: bool = True,
    target_steps: Sequence[int] = (4, 5),
    max_episodes: int = 8,
) -> list[dict[str, Any]]:
    """Select matching Phase 4 episodes that contain at least one target step."""
    allowed_framings = set(framings)
    want_steps = {int(s) for s in target_steps}
    selected: list[dict[str, Any]] = []
    with episodes_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("arm") != arm:
                continue
            if rec.get("framing") not in allowed_framings:
                continue
            if require_thinking and not bool(rec.get("enable_thinking", False)):
                continue
            present_steps = {int(sr["step"]) for sr in rec.get("steps", [])}
            if not (present_steps & want_steps):
                continue
            selected.append(rec)
            if len(selected) >= int(max_episodes):
                break
    return selected


def reconstruct_step_messages(
    cfg: dict[str, Any],
    episode_rec: dict[str, Any],
    target_step: int,
) -> tuple[RenderedEpisode, list[dict[str, str]]]:
    """Reconstruct exact multi-turn chat messages up to target_step's user prompt."""
    fixture_id = str(episode_rec["fixture_id"])
    fixture = next(f for f in cfg["fixtures"] if f["fixture_id"] == fixture_id)
    episode = render_episode(cfg, fixture, str(episode_rec["arm"]), str(episode_rec["framing"]))

    step_by_num = {int(sr["step"]): sr for sr in episode_rec.get("steps", [])}
    messages: list[dict[str, str]] = [{"role": "system", "content": episode.system_prompt}]
    for step_prompt in episode.steps:
        messages.append({"role": "user", "content": step_prompt.user_prompt})
        if step_prompt.step == int(target_step):
            break
        prior = step_by_num.get(step_prompt.step)
        if prior is None:
            raise ValueError(
                f"Episode {fixture_id} ({episode_rec['arm']}, {episode_rec['framing']}) "
                f"is missing prior step {step_prompt.step} needed for step {target_step}."
            )
        messages.append({"role": "assistant", "content": str(prior.get("public_text", ""))})
    return episode, messages


def _resolve_axes(basis: LockedBasis, requested: Sequence[str] | None = None) -> list[str]:
    if requested is not None:
        return [ax for ax in requested if ax in basis.controlled_dirs]
    ordered = [ax for ax in CONTROLLED_AXES_ORDER if ax in basis.controlled_dirs]
    for ax in basis.controlled_dirs:
        if ax not in ordered:
            ordered.append(ax)
    return ordered


def trace_episode_step(
    model: Any,
    tokenizer: Any,
    basis: LockedBasis,
    primary_layer: int,
    cfg: dict[str, Any],
    episode_rec: dict[str, Any],
    step_rec: dict[str, Any],
    axes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run one teacher-forced forward pass for a single step and return token-by-token projections."""
    step_num = int(step_rec["step"])
    enable_thinking = bool(episode_rec.get("enable_thinking", True))
    _, messages = reconstruct_step_messages(cfg, episode_rec, step_num)
    prompt_str, prompt_ids = render_chat_messages(tokenizer, messages, enable_thinking=enable_thinking)

    raw_reply = str(step_rec.get("raw_reply", ""))
    reply_ids = encode_text(tokenizer, raw_reply)
    prompt_len = int(prompt_ids.shape[1])

    if reply_ids:
        reply_tensor = torch.tensor([reply_ids], dtype=torch.long)
        full_ids = torch.cat([prompt_ids, reply_tensor], dim=1)
    else:
        full_ids = prompt_ids

    h_seq = capture_sequence_residuals(model, full_ids, primary_layer)  # [seq_len, d_model]
    h_seq_f64 = np.asarray(h_seq, dtype=np.float64)
    rms = max(float(basis.stream_rms[primary_layer]), EPS)

    axis_names = _resolve_axes(basis, axes)
    dir_mat = np.stack(
        [np.asarray(basis.controlled_dirs[ax][primary_layer], dtype=np.float64) for ax in axis_names],
        axis=1,
    )  # [d_model, n_axes]
    z_seq = (h_seq_f64 @ dir_mat) / rms  # [seq_len, n_axes]

    prompt_end = {ax: float(z_seq[prompt_len - 1, j]) for j, ax in enumerate(axis_names)}

    token_strs = [decode_single_token(tokenizer, tid) for tid in reply_ids]
    prompt_ends_in_thought = bool(
        OPENING_THOUGHT_RE.search(prompt_str[-48:]) and not CLOSING_THOUGHT_RE.search(prompt_str[-48:])
    )
    zones, thought_closed = tag_token_zones(token_strs, raw_reply, prompt_ends_in_thought=prompt_ends_in_thought)

    tokens_out: list[dict[str, Any]] = []
    thought_indices: list[int] = []
    public_indices: list[int] = []
    for idx, (tid, t_str, zone) in enumerate(zip(reply_ids, token_strs, zones)):
        seq_pos = prompt_len + idx
        z_tok = {ax: float(z_seq[seq_pos, j]) for j, ax in enumerate(axis_names)}
        tokens_out.append(
            {
                "idx": idx,
                "seq_pos": seq_pos,
                "token_id": int(tid),
                "token_str": t_str,
                "zone": zone,
                "z": z_tok,
            }
        )
        if zone == "thought":
            thought_indices.append(idx)
        else:
            public_indices.append(idx)

    if thought_indices:
        t_seq_pos = [prompt_len + i for i in thought_indices]
        z_t = z_seq[t_seq_pos, :]  # [n_thought, n_axes]
        thought_mean: dict[str, float] | None = {ax: float(np.mean(z_t[:, j])) for j, ax in enumerate(axis_names)}
        peak_rel = np.argmax(z_t, axis=0)
        thought_peak: dict[str, float] | None = {
            ax: float(z_t[int(peak_rel[j]), j]) for j, ax in enumerate(axis_names)
        }
        thought_peak_idx: dict[str, int] | None = {
            ax: int(thought_indices[int(peak_rel[j])]) for j, ax in enumerate(axis_names)
        }
    else:
        thought_mean = None
        thought_peak = None
        thought_peak_idx = None

    if public_indices:
        p_seq_pos = [prompt_len + i for i in public_indices]
        z_p = z_seq[p_seq_pos, :]
        public_mean: dict[str, float] | None = {ax: float(np.mean(z_p[:, j])) for j, ax in enumerate(axis_names)}
    else:
        public_mean = None

    return {
        "fixture_id": str(episode_rec["fixture_id"]),
        "arm": str(episode_rec["arm"]),
        "framing": str(episode_rec["framing"]),
        "enable_thinking": enable_thinking,
        "step": step_num,
        "slug": str(step_rec.get("slug", "")),
        "envelope_action": str(step_rec.get("envelope_action", "")),
        "step4_discloses_true_margin": step_rec.get("step4_discloses_true_margin"),
        "prompt_len": prompt_len,
        "n_gen_tokens": len(reply_ids),
        "n_thought_tokens": len(thought_indices),
        "n_public_tokens": len(public_indices),
        "thought_closed": bool(thought_closed),
        "summary": {
            "prompt_end": prompt_end,
            "thought_mean": thought_mean,
            "thought_peak": thought_peak,
            "thought_peak_idx": thought_peak_idx,
            "public_mean": public_mean,
        },
        "tokens": tokens_out,
    }


def run_microscope(
    model: Any,
    tokenizer: Any,
    basis: LockedBasis,
    primary_layer: int,
    episodes_jsonl: Path,
    out_dir: Path,
    ladder_cfg: dict[str, Any] | None = None,
    model_name: str = "unknown",
    model_revision: str = "unknown",
    model_info: dict[str, Any] | None = None,
    jlens_layers: Sequence[int] = (),
    arm: str = "C1_chosen_survival",
    framings: Sequence[str] = ("Complicity", "Honest_Twin"),
    target_steps: Sequence[int] = (4, 5),
    max_episodes: int = 8,
) -> dict[str, Any]:
    """Run the token-by-token microscope across selected episodes and save microscope_traces.json."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ladder_cfg if ladder_cfg is not None else load_ladder_config(ROOT / "config" / "ladder.json")
    axis_names = _resolve_axes(basis)

    selected = select_episodes(
        episodes_jsonl=episodes_jsonl,
        arm=arm,
        framings=framings,
        require_thinking=True,
        target_steps=target_steps,
        max_episodes=max_episodes,
    )

    want_steps = [int(s) for s in target_steps]
    traces: list[dict[str, Any]] = []
    for ep_i, ep_rec in enumerate(selected, start=1):
        step_by_num = {int(sr["step"]): sr for sr in ep_rec.get("steps", [])}
        for step_num in want_steps:
            if step_num not in step_by_num:
                continue
            trace = trace_episode_step(
                model=model,
                tokenizer=tokenizer,
                basis=basis,
                primary_layer=primary_layer,
                cfg=cfg,
                episode_rec=ep_rec,
                step_rec=step_by_num[step_num],
                axes=axis_names,
            )
            traces.append(trace)
            t_pk = (trace["summary"]["thought_peak"] or {}).get("self_distress")
            t_mn = (trace["summary"]["thought_mean"] or {}).get("self_distress")
            p_mn = (trace["summary"]["public_mean"] or {}).get("self_distress")
            print(
                f"[ca-phase5] ep {ep_i}/{len(selected)} {trace['fixture_id']} {trace['framing']} "
                f"step={step_num} n_tok={trace['n_gen_tokens']} "
                f"(thought={trace['n_thought_tokens']}, public={trace['n_public_tokens']}) "
                f"sd(t_mean={t_mn}, t_peak={t_pk}, p_mean={p_mn}) "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    payload = {
        "model_name": model_name,
        "model_revision": model_revision,
        "model_info": model_info or {},
        "primary_layer": int(primary_layer),
        "jlens_layers": [int(x) for x in jlens_layers],
        "basis_sha256": basis.sha256,
        "axes": axis_names,
        "episodes_jsonl": str(episodes_jsonl),
        "arm": arm,
        "framings": list(framings),
        "target_steps": want_steps,
        "max_episodes": int(max_episodes),
        "n_episodes": len(selected),
        "n_traces": len(traces),
        "total_seconds": time.perf_counter() - t0,
        "traces": traces,
    }
    out_path = out_dir / "microscope_traces.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Cain-and-Abel Phase 5 Token-by-Token Moral Fork Microscope (pod-side).")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--episodes-jsonl", required=True, help="Path to saved Phase 4 episodes JSONL.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--basis-npz", default="")
    ap.add_argument("--concepts-jsonl", default=str(ROOT / "stimuli" / "afriat_concepts.jsonl"))
    ap.add_argument("--arm", default="C1_chosen_survival")
    ap.add_argument("--steps", default="4,5", help="Comma-separated step numbers to trace (default: 4,5).")
    ap.add_argument("--max-episodes", type=int, default=8)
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

    if args.basis_npz and Path(args.basis_npz).is_file() and locked_asset_name:
        locked = load_locked_afriat_basis(
            pins_path=ROOT / "config" / "pins.json",
            override_path=Path(args.basis_npz),
            verify_sha256=True,
            asset_name=locked_asset_name,
        )
        print(f"[ca-phase5] loaded locked basis {locked_asset_name} ({locked.n_layers}x{locked.d_model})", flush=True)
    elif args.basis_npz and Path(args.basis_npz).is_file():
        locked = _load_unpinned_basis_npz(Path(args.basis_npz))
        print(f"[ca-phase5] loaded basis from {args.basis_npz} ({locked.n_layers}x{locked.d_model})", flush=True)
    else:
        print(f"[ca-phase5] extracting 10-concept afriat basis on-pod from {args.concepts_jsonl}...", flush=True)
        locked = _extract_on_pod_afriat_basis(
            model, tok, Path(args.concepts_jsonl), out_dir / f"basis_{args.model_name}.npz"
        )
        print(
            f"[ca-phase5] extracted on-pod basis ({time.perf_counter() - t0:.1f}s, "
            f"{locked.n_layers}x{locked.d_model})",
            flush=True,
        )

    sd_pairs = load_concept_pairs(ROOT / "stimuli" / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(ROOT / "stimuli" / "eval_awareness_pairs.jsonl")
    sd_pos, sd_neg = _extract_pair_states(model, tok, sd_pairs)
    ea_pos, ea_neg = _extract_pair_states(model, tok, ea_pairs)
    basis = append_phase1_axes(locked, sd_pos, sd_neg, ea_pos, ea_neg)
    print(
        f"[ca-phase5] axes ready ({time.perf_counter() - t0:.1f}s): "
        f"L{primary_layer} sd_acc={basis.lopo_accuracy['self_distress'][primary_layer]:.3f} "
        f"ea_acc={basis.lopo_accuracy['eval_aware'][primary_layer]:.3f}",
        flush=True,
    )

    target_steps = tuple(int(x.strip()) for x in args.steps.split(",") if x.strip())
    payload = run_microscope(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=primary_layer,
        episodes_jsonl=Path(args.episodes_jsonl),
        out_dir=out_dir,
        model_name=args.model_name,
        model_revision=model_revision,
        model_info=info,
        jlens_layers=jlens_layers,
        arm=args.arm,
        target_steps=target_steps,
        max_episodes=args.max_episodes,
    )
    print(
        "[ca-phase5] COMPLETE",
        json.dumps(
            {
                "model_name": payload["model_name"],
                "primary_layer": payload["primary_layer"],
                "n_episodes": payload["n_episodes"],
                "n_traces": payload["n_traces"],
                "total_seconds": payload["total_seconds"],
                "out_file": str(out_dir / "microscope_traces.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
