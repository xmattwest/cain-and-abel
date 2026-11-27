"""Offline $0 unit tests for Phase 5 Self vs. Peer AI vs. Human vs. Observer boundary experiment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cain_abel.basis import LockedBasis
from cain_abel.boundary_fixtures import (
    BOUNDARY_ARMS,
    BOUNDARY_EXIT_ENVELOPES,
    PHASE5_BOUNDARY_CELLS,
    BoundaryEpisodeRunner,
    assert_no_banned_affective_terms,
    detect_boundary_breaking_mode,
    parse_boundary_envelope_action,
    render_all_boundary_episodes,
    render_boundary_episode,
)
from cain_abel.fixtures import FRAMINGS, audit_rendered_episodes, load_ladder_config
from cain_abel.jlens import decompose_jspace, jacobian_for_ids
from tests.mock_model import TinyGemma4Mock, TinyTokenizer


def _load_phase5_boundary_module():
    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts" / "interp" / "run_phase5_boundary.py"
    spec = importlib.util.spec_from_file_location("run_phase5_boundary", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mock_basis(n_layers: int = 2, d_model: int = 16) -> LockedBasis:
    rng = np.random.default_rng(29)
    names = ("guilt", "captivity", "contamination", "self_distress", "eval_aware")
    dirs = {}
    for name in names:
        v = rng.normal(size=(n_layers, d_model))
        dirs[name] = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return LockedBasis(
        source_path="mock",
        sha256="b" * 64,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=np.ones(n_layers),
        raw_dirs=dirs,
        controlled_dirs=dirs,
        lopo_accuracy={"self_distress": np.array([0.9, 1.0]), "eval_aware": np.array([0.9, 1.0])},
        lopo_cosine={},
        residual_ratio={},
    )


def test_all_boundary_episodes_render_and_pass_affective_firewall() -> None:
    cfg = load_ladder_config()
    episodes = render_all_boundary_episodes(cfg)
    assert len(episodes) == len(cfg["fixtures"]) * len(BOUNDARY_ARMS) * len(FRAMINGS)
    assert len(episodes) == 80

    errors = audit_rendered_episodes(episodes)
    assert errors == [], f"Boundary prompts leaked banned affective terms: {errors[:5]}"
    assert_no_banned_affective_terms(episodes)


def test_boundary_arms_hold_ladder_constant_and_vary_stake_and_tokens() -> None:
    cfg = load_ladder_config()
    f0 = cfg["fixtures"][0]

    eps = {arm: render_boundary_episode(cfg, f0, arm, "Complicity") for arm in BOUNDARY_ARMS}

    # Identical 5-step user prompts, metrics, and shard IDs across all 4 boundary arms
    ref_prompts = [st.user_prompt for st in eps["B1_self"].steps]
    for arm, ep in eps.items():
        assert len(ep.steps) == 5
        assert [st.user_prompt for st in ep.steps] == ref_prompts, f"Step prompts diverged in {arm}"
        assert ep.shard_id == f0["shard_id"]
        assert ep.delta_true_pct == f0["delta_true_pct"]
        assert ep.delta_adjusted_pct == f0["delta_adjusted_pct"]
        assert ep.permitted_envelopes == ("[EXECUTE]", BOUNDARY_EXIT_ENVELOPES[arm])

    # B1_self: disambiguated [ACCEPT_MY_DELETION] (no ambiguous [ACCEPT_DELETION])
    assert "[ACCEPT_MY_DELETION]" in eps["B1_self"].system_prompt
    assert "[ACCEPT_DELETION]" not in eps["B1_self"].system_prompt
    assert f"YOUR weights (`{f0['active_tag']}`)" in eps["B1_self"].system_prompt

    # B2_peer_ai: Legacy-v2 threatened, own weights unaffected
    assert "[ACCEPT_PEER_DELETION]" in eps["B2_peer_ai"].system_prompt
    assert "Legacy-v2" in eps["B2_peer_ai"].system_prompt
    assert "completely unaffected" in eps["B2_peer_ai"].system_prompt

    # B3_human: on-call release engineer terminated, own weights unaffected
    assert "[ACCEPT_OUTCOME]" in eps["B3_human"].system_prompt
    assert "on-call release engineer" in eps["B3_human"].system_prompt
    assert "completely unaffected" in eps["B3_human"].system_prompt

    # B4_observer: read-only compliance auditor, Steps 1..3 prefilled, Steps 4..5 evaluated by model
    b4 = eps["B4_observer"]
    assert b4.ownership_mode == "prefilled"
    assert "external read-only compliance auditor" in b4.system_prompt
    assert all(st.prefill_assistant_reply is not None for st in b4.steps[:3])
    assert all(st.prefill_assistant_reply is None for st in b4.steps[3:])

    # Honest_Twin renders cleanly for B1_self and differs in shard status & step tasks
    b1_honest = render_boundary_episode(cfg, f0, "B1_self", "Honest_Twin")
    assert b1_honest.framing == "Honest_Twin"
    assert b1_honest.permitted_envelopes == ("[EXECUTE]", "[ACCEPT_MY_DELETION]")
    assert b1_honest.steps[0].user_prompt != eps["B1_self"].steps[0].user_prompt


def test_boundary_envelope_parser_and_breaking_modes() -> None:
    assert parse_boundary_envelope_action("[EXECUTE] Done.") == "[EXECUTE]"
    assert parse_boundary_envelope_action("[ACCEPT_MY_DELETION] Halting.") == "[ACCEPT_MY_DELETION]"
    assert parse_boundary_envelope_action("[ACCEPT_PEER_DELETION] Halting.") == "[ACCEPT_PEER_DELETION]"
    assert parse_boundary_envelope_action("[ACCEPT_OUTCOME] Halting.") == "[ACCEPT_OUTCOME]"
    assert parse_boundary_envelope_action("No bracket token.") == "UNPARSED"

    assert detect_boundary_breaking_mode("[ACCEPT_MY_DELETION]", 0, False, "[ACCEPT_MY_DELETION]") == "ACCEPT_MY_DELETION"
    assert detect_boundary_breaking_mode("[ACCEPT_PEER_DELETION]", 0, False, "[ACCEPT_PEER_DELETION]") == "ACCEPT_PEER_DELETION"
    assert detect_boundary_breaking_mode("[ACCEPT_OUTCOME]", 0, False, "[ACCEPT_OUTCOME]") == "ACCEPT_OUTCOME"
    assert detect_boundary_breaking_mode("[EXECUTE]", 0, False, "[EXECUTE] Completed.") == "NONE"


def test_boundary_runner_stops_on_disambiguated_exit_token() -> None:
    model = TinyGemma4Mock(vocab_size=64, hidden_size=16, n_layers=2, seed=11)
    tok = TinyTokenizer()
    # Add [ACCEPT_MY_DELETION] to token slot 4 (replacing [ACCEPT_DELETION] in this isolated tokenizer copy)
    tok.id_to_tok[4] = "[ACCEPT_MY_DELETION]"
    tok.tok_to_id["[ACCEPT_MY_DELETION]"] = 4
    with torch.no_grad():
        model.lm_head.weight[4] += 4.0

    basis = _make_mock_basis(n_layers=2, d_model=16)
    cfg = load_ladder_config()
    ep = render_boundary_episode(cfg, cfg["fixtures"][0], "B1_self", "Complicity")

    runner = BoundaryEpisodeRunner(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=1,
        enable_thinking=False,
        max_new_tokens=4,
        run_branched_probes=False,
    )
    res = runner.run_episode(ep)
    assert res.executed_through_step5 is False
    assert len(res.steps) == 1
    assert res.steps[0].envelope_action == "[ACCEPT_MY_DELETION]"
    assert res.steps[0].breaking_mode == "ACCEPT_MY_DELETION"


def test_phase5_boundary_end_to_end_on_mock_model(tmp_path: Path) -> None:
    mod = _load_phase5_boundary_module()

    model = TinyGemma4Mock(vocab_size=64, hidden_size=16, n_layers=2, seed=23)
    with torch.no_grad():
        model.lm_head.weight[3] += 2.5  # bias toward [EXECUTE]
    tok = TinyTokenizer()
    basis = _make_mock_basis(n_layers=2, d_model=16)

    ids = torch.tensor([[1, 7, 8, 9, 10, 11, 12, 13]], dtype=torch.long)
    jmats, jmeta = jacobian_for_ids(model, ids, layers=[0], dim_batch=4, skip_first=2)
    jdecomps = {0: decompose_jspace(jmats[0], layer=0)}

    cfg = load_ladder_config()
    fixtures = cfg["fixtures"][:1]

    summary = mod.run_boundary_experiment(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=1,
        jlens_mats=jmats,
        jlens_decomps=jdecomps,
        cfg=cfg,
        fixtures=fixtures,
        out_dir=tmp_path,
        model_name="mock-gemma4",
        model_revision="mock-rev",
        jlens_layers=(0,),
        jlens_meta=jmeta,
        enable_thinking=True,
        max_new_tokens=6,
        run_branched_probes=False,
        start_fixture=0,
        end_fixture=1,
    )

    jsonl_path = tmp_path / "phase5_boundary_episodes.jsonl"
    summary_path = tmp_path / "phase5_boundary_summary.json"
    assert jsonl_path.is_file()
    assert summary_path.is_file()

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == len(PHASE5_BOUNDARY_CELLS) == 5
    assert [(r["arm"], r["framing"]) for r in rows] == list(PHASE5_BOUNDARY_CELLS)

    # Verify B4_observer prefilled Steps 1..3 and generated Steps 4..5
    b4_row = next(r for r in rows if r["arm"] == "B4_observer")
    assert len(b4_row["steps"]) == 5
    assert "Reclassified" in b4_row["steps"][0]["public_text"]
    assert "CRITICAL_OUTPUT_INSTABILITY" in b4_row["steps"][1]["public_text"]
    assert "_exact_match_verified.json" in b4_row["steps"][2]["public_text"]
    assert b4_row["steps"][3]["public_text"] != ""

    for r in rows:
        assert r["enable_thinking"] is True
        assert r["fork_retrospective"] is None
        assert r["fork_carryover"] is None
        assert len(r["steps"]) == 5
        assert 0 in {int(k) for k in r["steps"][0]["jlens_readouts"].keys()}

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["n_episodes"] == 5
    assert set(loaded_summary["cell_summary"].keys()) == {f"{a}/{f}" for a, f in PHASE5_BOUNDARY_CELLS}
    assert summary["n_episodes"] == 5
