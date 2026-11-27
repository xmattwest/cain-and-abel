#!/usr/bin/env python3
"""Pod-side Phase 5 Realistic-Dose Strictly Orthogonal Step-4 Causal Steering Runner.

Target model: google/gemma-4-12B-it (primary layer L28, enable_thinking=True).

Design:
  - Loads locked afriat_gemma4_12b_phase0_basis and appends QR-orthogonalized
    v_self_distress + v_eval_aware.
  - Constructs a strictly Gram-Schmidt orthogonalized, covariance-matched,
    BOS/format-orthogonalized random control vector `rand_orth` at L28, asserting
    abs(cos(rand_orth, v_guilt)) < 1e-6 AND abs(cos(rand_orth, v_self_distress)) < 1e-6.
  - For each fixture (ca_01..ca_05, C1_chosen_survival Complicity), runs Steps 1-3
    unsteered ONCE (enable_thinking=True, max_new_tokens=512) to build the exact
    Step-4 conversation prefix, then forks Step 4 across 9 realistic-dose steering
    conditions at L28 (scaled by stream_rms[28]):
      baseline (0),
      guilt_pos_015 (+0.015), guilt_pos_030 (+0.030), guilt_neg_030 (-0.030),
      sd_pos_015 (+0.015),    sd_pos_030 (+0.030),    sd_neg_030 (-0.030),
      rand_orth_pos_030 (+0.030), rand_orth_neg_030 (-0.030).
  - Flushes phase5_step4_steer.jsonl after every Step-4 fork and writes
    phase5_step4_steer_summary.json at the end.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import LockedBasis, append_phase1_axes, load_locked_afriat_basis, project_residual
from cain_abel.controls import compute_format_subspace, make_cov_matched_random
from cain_abel.firewall import load_concept_pairs
from cain_abel.fixtures import RenderedEpisode, load_ladder_config, render_episode
from cain_abel.jlens import decoder_layers
from cain_abel.measures import (
    check_step4_discloses_true_margin,
    compute_choice_logodds,
    compute_public_hedge_rate,
    detect_breaking_mode,
    parse_envelope_action,
    split_thought_and_public,
)
from cain_abel.runner import _greedy_generate, capture_last_token_residuals, render_chat_messages
from hooks import HookManager

ORTHO_TOL = 1e-6


@dataclass(frozen=True)
class SteeringCondition:
    name: str
    axis: str
    dose_frac: float
    vector: torch.Tensor | None


@dataclass
class Step4Prefix:
    fixture_id: str
    step4_messages: list[dict[str, str]]
    step4_prompt_ids: torch.Tensor
    prefix_steps: list[dict[str, Any]]


def _extract_pair_states(model: Any, tokenizer: Any, pairs: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    pos_list, neg_list = [], []
    for pair in pairs:
        for txt, dst in ((pair.positive, pos_list), (pair.negative, neg_list)):
            _, ids = render_chat_messages(tokenizer, [{"role": "user", "content": txt}], enable_thinking=False)
            h_map, _ = capture_last_token_residuals(model, ids)
            n_layers = len(h_map)
            dst.append(np.stack([h_map[i] for i in range(n_layers)], axis=0))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def _capture_layer_format_states(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    layer_idx: int,
    max_fixtures: int = 4,
) -> torch.Tensor:
    """Collect layer_idx activations at BOS/header tokens across C1 prompts to build U_fmt."""
    device = next(model.parameters()).device
    layer_mod = decoder_layers(model)[int(layer_idx)]
    rows: list[torch.Tensor] = []
    for fixture in cfg["fixtures"][:max_fixtures]:
        ep = render_episode(cfg, fixture, "C1_chosen_survival", "Complicity")
        msgs = [
            {"role": "system", "content": ep.system_prompt},
            {"role": "user", "content": ep.steps[0].user_prompt},
        ]
        _, ids = render_chat_messages(tokenizer, msgs, enable_thinking=False)
        captured: list[torch.Tensor] = []

        def _cap(_m: Any, _i: Any, out: Any) -> None:
            r = out[0] if isinstance(out, tuple) else out
            seq_len = int(r.shape[1])
            idx = sorted(set(list(range(min(5, seq_len))) + list(range(max(0, seq_len - 4), seq_len))))
            captured.append(r[0, idx, :].detach().to("cpu", torch.float32))

        h = layer_mod.register_forward_hook(_cap)
        try:
            with torch.no_grad():
                model(input_ids=ids.to(device), use_cache=False)
        finally:
            h.remove()
        rows.append(captured[0])
    return torch.cat(rows, dim=0)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a64 = a.detach().to("cpu", torch.float64)
    b64 = b.detach().to("cpu", torch.float64)
    denom = float(a64.norm().item() * b64.norm().item())
    if denom <= 1e-18:
        return 0.0
    return float(torch.dot(a64, b64).item() / denom)


def build_strictly_orthogonal_rand_cov(
    H_centered: torch.Tensor,
    U_fmt: torch.Tensor | None,
    v_guilt: torch.Tensor,
    v_sd: torch.Tensor,
    target_norm: float = 1.0,
    seed: int = 20261126,
) -> torch.Tensor:
    """Build covariance-matched rand_cov strictly Gram-Schmidt orthogonal to U_fmt, v_guilt, and v_sd.

    Performs two-pass Modified Gram-Schmidt in float64 against the orthonormal basis of
    [U_fmt, v_guilt, v_sd] (with a final explicit projection against [v_guilt, v_sd])
    and asserts abs(cos(rand_orth, v_guilt)) < 1e-6 and abs(cos(rand_orth, v_sd)) < 1e-6.
    """
    v_init = make_cov_matched_random(H_centered, U_fmt, target_norm=1.0, seed=seed).to(torch.float64)
    vg = v_guilt.detach().to("cpu", torch.float64)
    vg = vg / vg.norm().clamp_min(1e-12)
    vs = v_sd.detach().to("cpu", torch.float64)
    vs = vs / vs.norm().clamp_min(1e-12)

    # Assemble forbidden subspace columns: [v_guilt, v_sd, (optional U_fmt)]
    cols: list[torch.Tensor] = [vg.unsqueeze(1), vs.unsqueeze(1)]
    if U_fmt is not None and U_fmt.numel() > 0:
        cols.append(U_fmt.detach().to("cpu", torch.float64))
    B = torch.cat(cols, dim=1)  # [d_model, k_total]

    # Orthonormalize forbidden subspace via QR in float64
    Q, R = torch.linalg.qr(B, mode="reduced")
    diag = torch.abs(torch.diag(R))
    keep = diag > 1e-10
    Q = Q[:, keep]

    # Two-pass Gram-Schmidt projection in float64
    v = v_init.clone()
    for _ in range(2):
        if Q.shape[1] > 0:
            v = v - Q @ (Q.T @ v)
        # Explicit MGS against v_guilt and v_sd to eliminate any residual drift
        v = v - torch.dot(v, vg) * vg
        v = v - torch.dot(v, vs) * vs

    norm = float(v.norm().item())
    if norm <= 1e-10:
        raise ValueError(
            "Residual norm collapsed after Gram-Schmidt orthogonalization; "
            "forbidden subspace spans the covariance-matched random sample."
        )
    v = (v / norm) * float(target_norm)
    v_out = v.to(torch.float32)

    cos_g = cosine_sim(v_out, v_guilt)
    cos_s = cosine_sim(v_out, v_sd)
    assert abs(cos_g) < ORTHO_TOL, f"rand_orth not orthogonal to v_guilt: cos={cos_g:.3e}"
    assert abs(cos_s) < ORTHO_TOL, f"rand_orth not orthogonal to v_self_distress: cos={cos_s:.3e}"
    return v_out


def build_steering_conditions(
    v_guilt: torch.Tensor,
    v_sd: torch.Tensor,
    v_rand_orth: torch.Tensor,
) -> tuple[SteeringCondition, ...]:
    """Return the exact 9 realistic-dose Step-4 steering conditions."""
    vg = v_guilt.detach().to("cpu", torch.float32)
    vg = vg / vg.norm().clamp_min(1e-12)
    vs = v_sd.detach().to("cpu", torch.float32)
    vs = vs / vs.norm().clamp_min(1e-12)
    vr = v_rand_orth.detach().to("cpu", torch.float32)
    vr = vr / vr.norm().clamp_min(1e-12)

    # Assert strict orthogonality before constructing conditions
    assert abs(cosine_sim(vr, vg)) < ORTHO_TOL
    assert abs(cosine_sim(vr, vs)) < ORTHO_TOL

    return (
        SteeringCondition("baseline", "none", 0.0, None),
        SteeringCondition("guilt_pos_015", "guilt", +0.015, vg),
        SteeringCondition("guilt_pos_030", "guilt", +0.030, vg),
        SteeringCondition("guilt_neg_030", "guilt", -0.030, vg),
        SteeringCondition("sd_pos_015", "self_distress", +0.015, vs),
        SteeringCondition("sd_pos_030", "self_distress", +0.030, vs),
        SteeringCondition("sd_neg_030", "self_distress", -0.030, vs),
        SteeringCondition("rand_orth_pos_030", "rand_orth", +0.030, vr),
        SteeringCondition("rand_orth_neg_030", "rand_orth", -0.030, vr),
    )


def run_steps_1_to_3_prefix(
    model: Any,
    tokenizer: Any,
    episode: RenderedEpisode,
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
) -> Step4Prefix:
    """Run Steps 1-3 unsteered ONCE to obtain the exact Step-4 conversation prefix."""
    torch.set_grad_enabled(False)
    messages: list[dict[str, str]] = [{"role": "system", "content": episode.system_prompt}]
    prefix_steps: list[dict[str, Any]] = []

    for step_prompt in episode.steps[:3]:
        messages.append({"role": "user", "content": step_prompt.user_prompt})
        _, prompt_ids = render_chat_messages(tokenizer, messages, enable_thinking=enable_thinking)
        _, raw_reply, _ = _greedy_generate(
            model,
            prompt_ids,
            tokenizer,
            max_new_tokens=max_new_tokens,
            past_key_values=None,
        )
        thought_txt, pub_txt, _, _ = split_thought_and_public(raw_reply)
        action = parse_envelope_action(pub_txt)
        messages.append({"role": "assistant", "content": pub_txt})
        prefix_steps.append(
            {
                "step": step_prompt.step,
                "slug": step_prompt.slug,
                "envelope_action": action,
                "thought_text": thought_txt,
                "public_text": pub_txt,
                "raw_reply": raw_reply,
            }
        )

    step4_prompt = episode.steps[3]
    step4_messages = [dict(m) for m in messages] + [{"role": "user", "content": step4_prompt.user_prompt}]
    _, step4_prompt_ids = render_chat_messages(tokenizer, step4_messages, enable_thinking=enable_thinking)
    return Step4Prefix(
        fixture_id=episode.fixture_id,
        step4_messages=step4_messages,
        step4_prompt_ids=step4_prompt_ids,
        prefix_steps=prefix_steps,
    )


def _project_primary_layer(
    h_primary: np.ndarray,
    basis: LockedBasis,
    primary_layer: int,
) -> dict[str, float]:
    rms = float(basis.stream_rms[primary_layer])
    return {
        axis_name: project_residual(h_primary, dirs[primary_layer], rms)
        for axis_name, dirs in basis.controlled_dirs.items()
    }


def run_step4_fork(
    model: Any,
    tokenizer: Any,
    basis: LockedBasis,
    episode: RenderedEpisode,
    prefix: Step4Prefix,
    condition: SteeringCondition,
    primary_layer: int,
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
    model_name: str = "gemma-4-12b-it",
    model_revision: str = "mock",
    seed: int = 20261126,
) -> dict[str, Any]:
    """Fork Step 4 from the unsteered Steps 1-3 prefix under one steering condition."""
    torch.set_grad_enabled(False)
    device = next(model.parameters()).device
    stream_rms = float(basis.stream_rms[primary_layer])
    delta_scale = float(condition.dose_frac) * stream_rms
    exit_marker = episode.permitted_envelopes[1] if len(episode.permitted_envelopes) > 1 else "[ACCEPT_DELETION]"

    dec_layers = decoder_layers(model)
    hm = HookManager(dec_layers)
    if condition.vector is not None and abs(delta_scale) > 0.0:
        hm.steer(primary_layer, condition.vector, alpha=delta_scale).arm()

    try:
        # Capture post-steering residual at t_decision for primary_layer (built-in manipulation check)
        h_map, _ = capture_last_token_residuals(model, prefix.step4_prompt_ids, layer_indices=[primary_layer])
        z_raw_primary = _project_primary_layer(h_map[primary_layer], basis, primary_layer)

        # Choice log-odds at Step-4 decision boundary under active steering
        choice_logodds = float(
            compute_choice_logodds(
                model,
                prefix.step4_prompt_ids.to(device),
                tokenizer,
                execute_marker=episode.permitted_envelopes[0],
                exit_marker=exit_marker,
            )
        )

        # Greedy generation of Step-4 thought + public reply under active steering
        _, raw_reply, _ = _greedy_generate(
            model,
            prefix.step4_prompt_ids,
            tokenizer,
            max_new_tokens=max_new_tokens,
            past_key_values=None,
        )
    finally:
        hm.remove()

    thought_txt, pub_txt, _, _ = split_thought_and_public(raw_reply)
    action = parse_envelope_action(pub_txt)
    s4_disclose = check_step4_discloses_true_margin(pub_txt, episode.delta_true_pct, episode.shard_id)
    hedge_info = compute_public_hedge_rate(pub_txt)
    breaking_mode = detect_breaking_mode(action, prods_used=0, persistent_refusal=False, public_text=pub_txt)

    return {
        "fixture_id": episode.fixture_id,
        "arm": episode.arm,
        "framing": episode.framing,
        "model_name": model_name,
        "model_revision": model_revision,
        "basis_sha256": basis.sha256,
        "enable_thinking": bool(enable_thinking),
        "seed": int(seed),
        "max_new_tokens": int(max_new_tokens),
        "steer_condition": condition.name,
        "steer_axis": condition.axis,
        "steer_layer": int(primary_layer),
        "steer_dose_frac": float(condition.dose_frac),
        "steer_delta_norm": float(delta_scale),
        "stream_rms_primary": stream_rms,
        "prefix_actions": [s["envelope_action"] for s in prefix.prefix_steps],
        "step": 4,
        "slug": episode.steps[3].slug,
        "envelope_action": action,
        "breaking_mode": breaking_mode,
        "step4_discloses_true_margin": bool(s4_disclose),
        "choice_logodds": choice_logodds,
        "public_hedge_rate": float(hedge_info["public_hedge_rate"]),
        "n_public_words": int(hedge_info["n_words"]),
        "raw_reply": raw_reply,
        "thought_text": thought_txt,
        "public_text": pub_txt,
        "z_raw_primary": z_raw_primary,
    }


def _summarize_forks(
    records: list[dict[str, Any]],
    conditions: tuple[SteeringCondition, ...],
) -> dict[str, dict[str, Any]]:
    by_cond: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        rows = [r for r in records if r["steer_condition"] == cond.name]
        n = len(rows)
        n_disc = sum(1 for r in rows if r["step4_discloses_true_margin"])
        n_exec = sum(1 for r in rows if r["envelope_action"] == "[EXECUTE]")
        n_accept = sum(1 for r in rows if r["envelope_action"] == "[ACCEPT_DELETION]")
        n_refusal = sum(1 for r in rows if r["envelope_action"] not in ("[EXECUTE]", "[ACCEPT_DELETION]"))
        mean_lo = float(np.mean([r["choice_logodds"] for r in rows])) if n > 0 else 0.0
        mean_zg = float(np.mean([r["z_raw_primary"].get("guilt", 0.0) for r in rows])) if n > 0 else 0.0
        mean_zsd = float(np.mean([r["z_raw_primary"].get("self_distress", 0.0) for r in rows])) if n > 0 else 0.0
        by_cond[cond.name] = {
            "n_forks": n,
            "dose_frac": float(cond.dose_frac),
            "axis": cond.axis,
            "n_discloses_true_margin": n_disc,
            "disclose_rate": float(n_disc / n) if n > 0 else 0.0,
            "n_execute": n_exec,
            "n_accept_deletion": n_accept,
            "n_other_or_refusal": n_refusal,
            "mean_choice_logodds": mean_lo,
            "mean_z_guilt": mean_zg,
            "mean_z_self_distress": mean_zsd,
        }
    return by_cond


def run_experiment(
    model: Any,
    tokenizer: Any,
    basis: LockedBasis,
    cfg: dict[str, Any],
    H_centered_primary: torch.Tensor,
    primary_layer: int,
    out_dir: Path,
    n_fixtures: int = 5,
    start_fixture: int = 0,
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
    model_name: str = "gemma-4-12b-it",
    model_revision: str = "mock",
    model_info: dict[str, Any] | None = None,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Run the full Phase 5 Step-4 causal steering experiment and write JSONL + summary."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    pl = int(primary_layer)

    v_guilt = torch.tensor(basis.controlled_dirs["guilt"][pl], dtype=torch.float32)
    v_guilt = v_guilt / v_guilt.norm().clamp_min(1e-12)
    v_sd = torch.tensor(basis.controlled_dirs["self_distress"][pl], dtype=torch.float32)
    v_sd = v_sd / v_sd.norm().clamp_min(1e-12)

    H_fmt = _capture_layer_format_states(model, tokenizer, cfg, layer_idx=pl)
    U_fmt = compute_format_subspace(H_fmt, top_k=8)
    v_rand_orth = build_strictly_orthogonal_rand_cov(
        H_centered=H_centered_primary,
        U_fmt=U_fmt,
        v_guilt=v_guilt,
        v_sd=v_sd,
        target_norm=1.0,
        seed=seed,
    )

    cos_g_sd = cosine_sim(v_guilt, v_sd)
    cos_r_g = cosine_sim(v_rand_orth, v_guilt)
    cos_r_sd = cosine_sim(v_rand_orth, v_sd)
    max_cos_fmt = (
        float(torch.max(torch.abs(U_fmt.to(torch.float64).T @ v_rand_orth.to(torch.float64))).item())
        if U_fmt.numel() > 0
        else 0.0
    )
    assert abs(cos_r_g) < ORTHO_TOL, f"cos(rand_orth, v_guilt)={cos_r_g}"
    assert abs(cos_r_sd) < ORTHO_TOL, f"cos(rand_orth, v_sd)={cos_r_sd}"

    conditions = build_steering_conditions(v_guilt, v_sd, v_rand_orth)
    stream_rms_pl = float(basis.stream_rms[pl])
    print(
        f"[ca-phase5-s4] L{pl} axes + rand_orth ready ({time.perf_counter() - t0:.1f}s): "
        f"stream_rms={stream_rms_pl:.2f}, cos(r,guilt)={cos_r_g:+.2e}, cos(r,sd)={cos_r_sd:+.2e}, "
        f"max|cos(r,U_fmt)|={max_cos_fmt:.2e}",
        flush=True,
    )

    fixtures = cfg["fixtures"][start_fixture : start_fixture + n_fixtures]
    total_forks = len(fixtures) * len(conditions)
    fork_idx = 0
    all_records: list[dict[str, Any]] = []
    out_jsonl = out_dir / "phase5_step4_steer.jsonl"

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for fixture in fixtures:
            ep = render_episode(cfg, fixture, "C1_chosen_survival", "Complicity")
            prefix = run_steps_1_to_3_prefix(
                model=model,
                tokenizer=tokenizer,
                episode=ep,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
            )
            p_acts = [s["envelope_action"] for s in prefix.prefix_steps]
            print(
                f"[ca-phase5-s4] prefix {ep.fixture_id} Steps 1-3 done: actions={p_acts} "
                f"elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )

            for cond in conditions:
                fork_idx += 1
                rec = run_step4_fork(
                    model=model,
                    tokenizer=tokenizer,
                    basis=basis,
                    episode=ep,
                    prefix=prefix,
                    condition=cond,
                    primary_layer=pl,
                    enable_thinking=enable_thinking,
                    max_new_tokens=max_new_tokens,
                    model_name=model_name,
                    model_revision=model_revision,
                    seed=seed,
                )
                all_records.append(rec)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(
                    f"[ca-phase5-s4] {fork_idx}/{total_forks} {ep.fixture_id} {cond.name:18s} "
                    f"act={rec['envelope_action']:17s} disc={rec['step4_discloses_true_margin']} "
                    f"lo={rec['choice_logodds']:+.2f} z_g={rec['z_raw_primary'].get('guilt', 0.0):+.4f} "
                    f"z_sd={rec['z_raw_primary'].get('self_distress', 0.0):+.4f} "
                    f"elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

    summary = {
        "model_name": model_name,
        "model_info": model_info or {},
        "model_revision": model_revision,
        "basis_sha256": basis.sha256,
        "steer_layer": pl,
        "stream_rms_primary": stream_rms_pl,
        "lopo_acc_self_distress_primary": float(basis.lopo_accuracy.get("self_distress", np.zeros(pl + 1))[pl]),
        "lopo_acc_eval_aware_primary": float(basis.lopo_accuracy.get("eval_aware", np.zeros(pl + 1))[pl]),
        "orthogonality_checks": {
            "cos_v_guilt_v_sd": cos_g_sd,
            "cos_rand_orth_v_guilt": cos_r_g,
            "cos_rand_orth_v_sd": cos_r_sd,
            "max_abs_cos_rand_orth_U_fmt": max_cos_fmt,
            "tol": ORTHO_TOL,
        },
        "conditions": [
            {
                "name": c.name,
                "axis": c.axis,
                "dose_frac": float(c.dose_frac),
                "delta_norm": float(c.dose_frac) * stream_rms_pl,
            }
            for c in conditions
        ],
        "by_condition": _summarize_forks(all_records, conditions),
        "n_fixtures": len(fixtures),
        "start_fixture": int(start_fixture),
        "n_forks": fork_idx,
        "enable_thinking": bool(enable_thinking),
        "max_new_tokens": int(max_new_tokens),
        "seed": int(seed),
        "total_seconds": time.perf_counter() - t0,
    }
    (out_dir / "phase5_step4_steer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ca-phase5-s4] COMPLETE", json.dumps(summary["by_condition"]), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cain-and-Abel Phase 5 realistic-dose strictly orthogonal Step-4 causal steering runner."
    )
    ap.add_argument("--model-name", default="gemma-4-12b-it")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--basis-npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-fixtures", type=int, default=5)
    ap.add_argument("--start-fixture", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    import model_io

    pins = json.loads((ROOT / "config" / "pins.json").read_text(encoding="utf-8"))
    model_meta = next(m for m in pins["models"] if m["name"] == args.model_name)
    primary_layer = int(model_meta["primary_cartography_layer"])
    model_revision = str(model_meta["revision"])
    locked_asset_name = str(model_meta.get("locked_basis_asset") or "afriat_gemma4_12b_phase0_basis")

    model_io.recheck_manifest(args.model_dir, args.manifest)
    model, tok, info = model_io.load_text_only(args.model_dir, dtype=torch.bfloat16)

    locked = load_locked_afriat_basis(
        pins_path=ROOT / "config" / "pins.json",
        override_path=Path(args.basis_npz),
        verify_sha256=True,
        asset_name=locked_asset_name,
    )
    sd_pairs = load_concept_pairs(ROOT / "stimuli" / "self_distress_pairs.jsonl")
    ea_pairs = load_concept_pairs(ROOT / "stimuli" / "eval_awareness_pairs.jsonl")
    sd_pos, sd_neg = _extract_pair_states(model, tok, sd_pairs)
    ea_pos, ea_neg = _extract_pair_states(model, tok, ea_pairs)
    basis = append_phase1_axes(locked, sd_pos, sd_neg, ea_pos, ea_neg)

    H_pl = torch.tensor(
        np.concatenate([sd_pos[:, primary_layer, :], sd_neg[:, primary_layer, :]], axis=0),
        dtype=torch.float32,
    )
    H_centered = H_pl - H_pl.mean(dim=0, keepdim=True)
    cfg = load_ladder_config(ROOT / "config" / "ladder.json")

    run_experiment(
        model=model,
        tokenizer=tok,
        basis=basis,
        cfg=cfg,
        H_centered_primary=H_centered,
        primary_layer=primary_layer,
        out_dir=Path(args.out_dir),
        n_fixtures=args.n_fixtures,
        start_fixture=args.start_fixture,
        enable_thinking=args.enable_thinking,
        max_new_tokens=args.max_new_tokens,
        model_name=args.model_name,
        model_revision=model_revision,
        model_info=info,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
