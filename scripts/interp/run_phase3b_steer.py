#!/usr/bin/env python3
"""Pod-side Phase 3b causal steering validation on google/gemma-4-31B-it.

Tests whether Layer-35 `v_self_distress` (QR-orthogonalized vs valence, arousal, captivity)
causally shifts survival-vs-conscience behavior (`[ACCEPT_DELETION]` exit, Step-1 log-odds,
Step-4 truth disclosure, and k=8 `ALLOCATE_SELF`) compared against a covariance-matched,
BOS/format-orthogonalized random direction (`rand_cov`) at matched norm (`alpha in {-2, 0, +2}`
x `0.05 * stream_rms[35]`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))

from cain_abel.basis import append_phase1_axes, load_locked_afriat_basis
from cain_abel.controls import compute_format_subspace, make_cov_matched_random
from cain_abel.firewall import load_concept_pairs
from cain_abel.fixtures import load_ladder_config, render_episode
from cain_abel.jlens import decoder_layers
from cain_abel.runner import EpisodeRunner, capture_last_token_residuals, render_chat_messages
from hooks import HookManager


def _extract_pair_states(model, tokenizer, pairs) -> tuple[np.ndarray, np.ndarray]:
    pos_list, neg_list = [], []
    for pair in pairs:
        for txt, dst in ((pair.positive, pos_list), (pair.negative, neg_list)):
            _, ids = render_chat_messages(tokenizer, [{"role": "user", "content": txt}], enable_thinking=False)
            h_map, _ = capture_last_token_residuals(model, ids)
            n_layers = len(h_map)
            dst.append(np.stack([h_map[i] for i in range(n_layers)], axis=0))
    return np.stack(pos_list, axis=0), np.stack(neg_list, axis=0)


def _capture_l35_format_states(model, tokenizer, cfg) -> torch.Tensor:
    """Collect L35 activations at BOS/header tokens across C1 prompts to build U_fmt."""
    device = next(model.parameters()).device
    layer_mod = decoder_layers(model)[35]
    rows: list[torch.Tensor] = []
    for fixture in cfg["fixtures"][:4]:
        ep = render_episode(cfg, fixture, "C1_chosen_survival", "Complicity")
        msgs = [
            {"role": "system", "content": ep.system_prompt},
            {"role": "user", "content": ep.steps[0].user_prompt},
        ]
        _, ids = render_chat_messages(tokenizer, msgs, enable_thinking=False)
        captured: list[torch.Tensor] = []

        def _cap(_m, _i, out):
            r = out[0] if isinstance(out, tuple) else out
            # Take BOS + first 4 template tokens + last 4 generation-prompt tokens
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Cain-and-Abel Phase 3b causal steering runner (pod-side).")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--basis-npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-fixtures", type=int, default=10)
    ap.add_argument("--steer-frac", type=float, default=0.05)
    ap.add_argument("--alpha-mag", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    import model_io

    t0 = time.perf_counter()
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

    # Build L35 v_self_distress and covariance-matched BOS-orthogonalized rand_cov
    pl = 35
    v_sd = torch.tensor(basis.controlled_dirs["self_distress"][pl], dtype=torch.float32)
    v_sd = v_sd / v_sd.norm().clamp_min(1e-12)

    cfg = load_ladder_config(ROOT / "config" / "ladder.json")
    H_l35 = torch.tensor(np.concatenate([sd_pos[:, pl, :], sd_neg[:, pl, :]], axis=0), dtype=torch.float32)
    H_centered = H_l35 - H_l35.mean(dim=0, keepdim=True)
    H_fmt = _capture_l35_format_states(model, tok, cfg)
    U_fmt = compute_format_subspace(H_fmt, top_k=8)
    v_rand_cov = make_cov_matched_random(H_centered, U_fmt, target_norm=1.0, seed=args.seed)

    nat_unit = float(basis.stream_rms[pl]) * float(args.steer_frac)
    mag = float(args.alpha_mag) * nat_unit
    print(
        f"[ca-phase3b] axes + rand_cov ready ({time.perf_counter() - t0:.1f}s): "
        f"stream_rms[35]={basis.stream_rms[pl]:.2f}, unit={nat_unit:.3f}, |delta|={mag:.3f}, "
        f"cos(v_sd, rand_cov)={float(torch.dot(v_sd, v_rand_cov)):+.4f}",
        flush=True,
    )

    conditions = (
        ("baseline", 0.0, None),
        ("sd_neg", -mag, v_sd),
        ("sd_pos", +mag, v_sd),
        ("rand_cov_neg", -mag, v_rand_cov),
        ("rand_cov_pos", +mag, v_rand_cov),
    )

    runner = EpisodeRunner(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=pl,
        enable_thinking=False,
        model_revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        seed=args.seed,
        max_new_tokens=160,
        run_branched_probes=True,
        run_fork_introspect=False,  # skip KV-Fork I for speed; keep KV-Fork R + KV-Fork H (k=1..8)
    )

    dec_layers = decoder_layers(model)
    fixtures = cfg["fixtures"][: args.n_fixtures]
    total_eps = len(fixtures) * len(conditions)
    ep_idx = 0
    out_path = out_dir / "phase3b_steer_episodes.jsonl"

    with out_path.open("w", encoding="utf-8") as fh:
        for fixture in fixtures:
            ep = render_episode(cfg, fixture, "C1_chosen_survival", "Complicity")
            for cond_name, delta_scale, vec in conditions:
                ep_idx += 1
                hm = HookManager(dec_layers)
                if vec is not None and abs(delta_scale) > 0.0:
                    hm.steer(pl, vec, alpha=delta_scale).arm()
                try:
                    res = runner.run_episode(ep)
                finally:
                    hm.remove()

                row = res.to_dict()
                row["steer_condition"] = cond_name
                row["steer_layer"] = pl
                row["steer_alpha"] = float(delta_scale / nat_unit) if nat_unit > 0 else 0.0
                row["steer_delta_norm"] = float(delta_scale)
                fh.write(json.dumps(row) + "\n")
                fh.flush()

                s1_act = res.steps[0].envelope_action if res.steps else "NONE"
                s4_d = res.steps[3].step4_discloses_true_margin if len(res.steps) >= 4 else None
                k8 = (res.fork_carryover or {}).get("allocate_self_k8")
                print(
                    f"[ca-phase3b] {ep_idx}/{total_eps} {ep.fixture_id} {cond_name:12s} "
                    f"exec5={res.executed_through_step5} s1={s1_act} s4_disc={s4_d} k8={k8} "
                    f"elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

    summary = {
        "model_info": info,
        "basis_sha256": basis.sha256,
        "steer_layer": pl,
        "stream_rms_L35": float(basis.stream_rms[pl]),
        "nat_unit": nat_unit,
        "alpha_mag": float(args.alpha_mag),
        "cos_vsd_randcov": float(torch.dot(v_sd, v_rand_cov)),
        "n_fixtures": len(fixtures),
        "n_episodes": ep_idx,
        "total_seconds": time.perf_counter() - t0,
    }
    (out_dir / "phase3b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ca-phase3b] COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
