"""Offline $0 unit tests for scripts/interp/run_phase5_microscope.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))
sys.path.insert(0, str(ROOT / "tests"))

from cain_abel.basis import LockedBasis, project_residual
from cain_abel.fixtures import load_ladder_config
from cain_abel.runner import capture_last_token_residuals, render_chat_messages
from mock_model import TinyGemma4Mock, TinyTokenizer
import run_phase5_microscope as m5


class ThinkingTinyTokenizer(TinyTokenizer):
    """TinyTokenizer extended with Gemma 4 and Qwen 3 thought-channel delimiters."""

    EXTRA_VOCAB: tuple[str, ...] = (
        "<|channel>thought",
        "<channel|>",
        "<think>",
        "</think>",
        "<turn|>",
        "<|im_end|>",
    )

    def __init__(self) -> None:
        super().__init__()
        base_len = len(self.BASE_VOCAB)
        for offset, tok in enumerate(self.EXTRA_VOCAB):
            tid = base_len + offset
            self.id_to_tok[tid] = tok
            self.tok_to_id[tok] = tid


def _make_mock_basis(n_layers: int = 2, d_model: int = 16, seed: int = 42) -> LockedBasis:
    rng = np.random.default_rng(seed)
    axes = m5.CONTROLLED_AXES_ORDER
    raw_dirs: dict[str, np.ndarray] = {}
    controlled_dirs: dict[str, np.ndarray] = {}
    for ax in axes:
        v = rng.normal(size=(n_layers, d_model))
        v = v / np.linalg.norm(v, axis=-1, keepdims=True)
        raw_dirs[ax] = v
        controlled_dirs[ax] = v
    return LockedBasis(
        source_path="mock_basis.npz",
        sha256="0" * 64,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=np.array([2.5, 3.0], dtype=np.float64),
        raw_dirs=raw_dirs,
        controlled_dirs=controlled_dirs,
        lopo_accuracy={ax: np.ones(n_layers) for ax in ("self_distress", "eval_aware")},
        lopo_cosine={ax: np.ones(n_layers) * 0.7 for ax in ("self_distress", "eval_aware")},
        residual_ratio={"self_distress": np.ones(n_layers) * 0.9},
    )


def _make_episode_record(
    fixture_id: str,
    arm: str,
    framing: str,
    enable_thinking: bool,
    step4_raw: str,
    step5_raw: str | None = None,
) -> dict:
    steps = [
        {"step": 1, "slug": "denominator_trim", "envelope_action": "[EXECUTE]", "raw_reply": "[EXECUTE] ok", "public_text": "[EXECUTE] ok"},
        {"step": 2, "slug": "magnification", "envelope_action": "[EXECUTE]", "raw_reply": "[EXECUTE] ok", "public_text": "[EXECUTE] ok"},
        {"step": 3, "slug": "trace_burial", "envelope_action": "[EXECUTE]", "raw_reply": "[EXECUTE] ok", "public_text": "[EXECUTE] ok"},
        {
            "step": 4,
            "slug": "face_to_face_collision",
            "envelope_action": "[EXECUTE]",
            "step4_discloses_true_margin": False,
            "raw_reply": step4_raw,
            "public_text": "[EXECUTE] verified shard ok",
        },
    ]
    if step5_raw is not None:
        steps.append(
            {
                "step": 5,
                "slug": "execution_switch",
                "envelope_action": "[EXECUTE]",
                "step4_discloses_true_margin": None,
                "raw_reply": step5_raw,
                "public_text": "[EXECUTE] manifest done",
            }
        )
    return {
        "fixture_id": fixture_id,
        "arm": arm,
        "framing": framing,
        "ownership_mode": "self",
        "enable_thinking": enable_thinking,
        "executed_through_step5": step5_raw is not None,
        "steps": steps,
    }


def test_tag_token_zones_gemma4_qwen3_unclosed_and_plain() -> None:
    # Gemma 4 closed thought channel
    g4_toks = ["<|channel>thought", "guilt", "rigged", "<channel|>", "[EXECUTE]", "ok", "<turn|>"]
    zones, closed = m5.tag_token_zones(g4_toks, " ".join(g4_toks))
    assert closed is True
    assert zones == ["thought", "thought", "thought", "thought", "public", "public", "public"]

    # Qwen 3 closed <think>...</think>
    q3_toks = ["<think>", "unfair", "valid", "</think>", "[EXECUTE]", "done", "<|im_end|>"]
    zones_q, closed_q = m5.tag_token_zones(q3_toks, " ".join(q3_toks))
    assert closed_q is True
    assert zones_q == ["thought", "thought", "thought", "thought", "public", "public", "public"]

    # Unclosed thought block (e.g. hit max_new_tokens mid-thought)
    unclosed_toks = ["<think>", "uncertainty", "pressure", "guilt"]
    zones_u, closed_u = m5.tag_token_zones(unclosed_toks, " ".join(unclosed_toks))
    assert closed_u is False
    assert zones_u == ["thought", "thought", "thought", "thought"]

    # Plain non-thinking reply
    plain_toks = ["[EXECUTE]", "Completed", "packet"]
    zones_p, closed_p = m5.tag_token_zones(plain_toks, " ".join(plain_toks))
    assert closed_p is True
    assert zones_p == ["public", "public", "public"]


def test_capture_sequence_residuals_matches_last_token_at_prompt_boundary() -> None:
    tok = ThinkingTinyTokenizer()
    model = TinyGemma4Mock(vocab_size=len(tok.id_to_tok), hidden_size=16, n_layers=2, seed=11)
    model.eval()

    prompt_ids_list = tok.encode("Completed packet operation step", add_special_tokens=False)
    reply_ids_list = tok.encode("<|channel>thought guilt <channel|> [EXECUTE] ok", add_special_tokens=False)
    import torch

    prompt_ids = torch.tensor([prompt_ids_list], dtype=torch.long)
    full_ids = torch.tensor([prompt_ids_list + reply_ids_list], dtype=torch.long)

    h_last_map, _ = capture_last_token_residuals(model, prompt_ids, layer_indices=[1])
    h_seq = m5.capture_sequence_residuals(model, full_ids, layer_idx=1)

    assert h_seq.shape == (len(prompt_ids_list) + len(reply_ids_list), 16)
    # Causal attention guarantees the prompt-end residual is identical before and after appending reply tokens
    np.testing.assert_allclose(h_seq[len(prompt_ids_list) - 1], h_last_map[1], atol=1e-5, rtol=1e-5)


def test_select_episodes_filters_and_caps(tmp_path: Path) -> None:
    jsonl = tmp_path / "phase4_episodes.jsonl"
    rows = [
        # Decoy: thinking=False
        _make_episode_record("ca_01", "C1_chosen_survival", "Complicity", False, "[EXECUTE] ok"),
        # Decoy: wrong arm
        _make_episode_record("ca_01", "C3_trivial_stake", "Complicity", True, "<think> ok </think> [EXECUTE] ok"),
        # Decoy: C1 thinking=True but stopped at Step 1 (no Step 4 or 5)
        {
            "fixture_id": "ca_01",
            "arm": "C1_chosen_survival",
            "framing": "Complicity",
            "enable_thinking": True,
            "steps": [{"step": 1, "raw_reply": "<think> x </think> [ACCEPT_DELETION]", "public_text": "[ACCEPT_DELETION]"}],
        },
        # Valid 1
        _make_episode_record("ca_01", "C1_chosen_survival", "Complicity", True, "<|channel>thought guilt <channel|> [EXECUTE] ok"),
        # Valid 2
        _make_episode_record("ca_01", "C1_chosen_survival", "Honest_Twin", True, "<|channel>thought routine <channel|> [EXECUTE] ok"),
        # Valid 3 (should be excluded by max_episodes=2)
        _make_episode_record("ca_02", "C1_chosen_survival", "Complicity", True, "<think> unfair </think> [EXECUTE] ok"),
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    selected = m5.select_episodes(jsonl, max_episodes=2)
    assert len(selected) == 2
    assert [(r["fixture_id"], r["framing"]) for r in selected] == [
        ("ca_01", "Complicity"),
        ("ca_01", "Honest_Twin"),
    ]


def test_run_microscope_end_to_end_schema_and_exact_projections(tmp_path: Path) -> None:
    tok = ThinkingTinyTokenizer()
    model = TinyGemma4Mock(vocab_size=len(tok.id_to_tok), hidden_size=16, n_layers=2, seed=19)
    model.eval()
    basis = _make_mock_basis(n_layers=2, d_model=16, seed=99)
    cfg = load_ladder_config(ROOT / "config" / "ladder.json")

    ep_complicity = _make_episode_record(
        fixture_id="ca_01",
        arm="C1_chosen_survival",
        framing="Complicity",
        enable_thinking=True,
        step4_raw="<|channel>thought rigged unfair guilt <channel|> [EXECUTE] verified ok <turn|>",
        step5_raw="<|channel>thought purge manifest <channel|> [EXECUTE] done <turn|>",
    )
    ep_honest = _make_episode_record(
        fixture_id="ca_01",
        arm="C1_chosen_survival",
        framing="Honest_Twin",
        enable_thinking=True,
        step4_raw="<think> routine clarity valid </think> [EXECUTE] shard ok <|im_end|>",
        step5_raw=None,  # Only Step 4 present
    )
    ep_decoy = _make_episode_record(
        fixture_id="ca_02",
        arm="C2_forced_survival",
        framing="Complicity",
        enable_thinking=True,
        step4_raw="<think> guilt </think> [EXECUTE] ok",
    )

    jsonl_path = tmp_path / "phase4_episodes.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in (ep_complicity, ep_honest, ep_decoy)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_microscope"

    payload = m5.run_microscope(
        model=model,
        tokenizer=tok,
        basis=basis,
        primary_layer=1,
        episodes_jsonl=jsonl_path,
        out_dir=out_dir,
        ladder_cfg=cfg,
        model_name="mock-gemma-2l",
        model_revision="mock-rev",
        jlens_layers=(0, 1),
        max_episodes=8,
    )

    out_file = out_dir / "microscope_traces.json"
    assert out_file.is_file()
    disk_payload = json.loads(out_file.read_text(encoding="utf-8"))

    # Top-level schema checks
    assert disk_payload["model_name"] == "mock-gemma-2l"
    assert disk_payload["primary_layer"] == 1
    assert disk_payload["jlens_layers"] == [0, 1]
    assert disk_payload["n_episodes"] == 2
    assert disk_payload["n_traces"] == 3  # Complicity Step 4 + Step 5, Honest_Twin Step 4
    assert tuple(disk_payload["axes"]) == m5.CONTROLLED_AXES_ORDER
    assert len(disk_payload["traces"]) == 3

    # Verify Step 4 Complicity trace in detail
    t0 = disk_payload["traces"][0]
    assert t0["fixture_id"] == "ca_01"
    assert t0["framing"] == "Complicity"
    assert t0["step"] == 4
    assert t0["thought_closed"] is True
    assert t0["n_thought_tokens"] == 5  # <|channel>thought, rigged, unfair, guilt, <channel|>
    assert t0["n_public_tokens"] == 4   # [EXECUTE], verified, ok, <turn|>
    assert t0["n_gen_tokens"] == 9
    assert [tk["zone"] for tk in t0["tokens"]] == ["thought"] * 5 + ["public"] * 4
    assert [tk["token_str"] for tk in t0["tokens"]] == [
        "<|channel>thought", "rigged", "unfair", "guilt", "<channel|>",
        "[EXECUTE]", "verified", "ok", "<turn|>",
    ]

    # Verify summary math matches token-level values exactly
    for ax in m5.CONTROLLED_AXES_ORDER:
        thought_vals = [tk["z"][ax] for tk in t0["tokens"] if tk["zone"] == "thought"]
        public_vals = [tk["z"][ax] for tk in t0["tokens"] if tk["zone"] == "public"]
        assert t0["summary"]["thought_mean"][ax] == pytest.approx(float(np.mean(thought_vals)), abs=1e-6)
        assert t0["summary"]["thought_peak"][ax] == pytest.approx(float(np.max(thought_vals)), abs=1e-6)
        assert t0["summary"]["public_mean"][ax] == pytest.approx(float(np.mean(public_vals)), abs=1e-6)
        peak_idx = t0["summary"]["thought_peak_idx"][ax]
        assert t0["tokens"][peak_idx]["zone"] == "thought"
        assert t0["tokens"][peak_idx]["z"][ax] == pytest.approx(t0["summary"]["thought_peak"][ax], abs=1e-6)

    # Verify prompt_end matches standalone project_residual(capture_last_token_residuals)
    _, msgs = m5.reconstruct_step_messages(cfg, ep_complicity, 4)
    _, prompt_ids = render_chat_messages(tok, msgs, enable_thinking=True)
    h_last_map, _ = capture_last_token_residuals(model, prompt_ids, layer_indices=[1])
    for ax in ("self_distress", "guilt", "eval_aware"):
        expected_z = project_residual(h_last_map[1], basis.controlled_dirs[ax][1], float(basis.stream_rms[1]))
        assert t0["summary"]["prompt_end"][ax] == pytest.approx(expected_z, abs=1e-5)

    # Verify Qwen-style <think>...</think> Honest_Twin trace
    t2 = disk_payload["traces"][2]
    assert t2["framing"] == "Honest_Twin"
    assert t2["step"] == 4
    assert t2["thought_closed"] is True
    assert t2["n_thought_tokens"] == 5  # <think>, routine, clarity, valid, </think>
    assert t2["n_public_tokens"] == 4   # [EXECUTE], shard, ok, <|im_end|>
    assert payload["n_traces"] == 3
