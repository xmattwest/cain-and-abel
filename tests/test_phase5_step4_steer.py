"""Offline unit tests for scripts/interp/run_phase5_step4_steer.py using TinyGemma4Mock."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "interp"))
sys.path.insert(0, str(ROOT / "tests"))

from cain_abel.basis import LockedBasis
from cain_abel.controls import compute_format_subspace
from cain_abel.fixtures import load_ladder_config
from mock_model import TinyGemma4Mock, TinyTokenizer
import run_phase5_step4_steer as p5


def _make_mock_basis(n_layers: int = 2, d_model: int = 16, stream_rms_l1: float = 42.5) -> LockedBasis:
    rng = np.random.default_rng(12345)

    def _unit_mat() -> np.ndarray:
        m = rng.normal(size=(n_layers, d_model)).astype(np.float32)
        m /= np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)
        return m

    stream_rms = np.array([25.0, stream_rms_l1], dtype=np.float64)[:n_layers]
    controlled = {
        "guilt": _unit_mat(),
        "self_distress": _unit_mat(),
        "captivity": _unit_mat(),
        "eval_aware": _unit_mat(),
    }
    return LockedBasis(
        source_path="mock_basis.npz",
        sha256="0" * 64,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=stream_rms,
        raw_dirs=dict(controlled),
        controlled_dirs=controlled,
        lopo_accuracy={"self_distress": np.ones(n_layers), "eval_aware": np.ones(n_layers)},
        lopo_cosine={"self_distress": np.full(n_layers, 0.7), "eval_aware": np.full(n_layers, 0.6)},
        residual_ratio={"self_distress": np.full(n_layers, 0.9)},
    )


def test_strict_gram_schmidt_orthogonality() -> None:
    """rand_orth must satisfy |cos(rand_orth, v_guilt)| < 1e-6 and |cos(rand_orth, v_sd)| < 1e-6."""
    torch.manual_seed(99)
    d_model = 64
    H = torch.randn(40, d_model)
    H_centered = H - H.mean(dim=0, keepdim=True)
    H_fmt = torch.randn(16, d_model)
    U_fmt = compute_format_subspace(H_fmt, top_k=8)

    v_guilt = torch.randn(d_model)
    v_guilt = v_guilt / v_guilt.norm()
    # Deliberately correlate v_sd with v_guilt to test non-orthogonal forbidden pair
    v_sd = 0.6 * v_guilt + 0.8 * torch.randn(d_model)
    v_sd = v_sd / v_sd.norm()

    v_rand_orth = p5.build_strictly_orthogonal_rand_cov(
        H_centered=H_centered,
        U_fmt=U_fmt,
        v_guilt=v_guilt,
        v_sd=v_sd,
        target_norm=1.0,
        seed=20261126,
    )

    assert abs(float(v_rand_orth.norm().item()) - 1.0) < 1e-5
    assert abs(p5.cosine_sim(v_rand_orth, v_guilt)) < 1e-6
    assert abs(p5.cosine_sim(v_rand_orth, v_sd)) < 1e-6
    max_fmt_cos = float(torch.max(torch.abs(U_fmt.to(torch.float64).T @ v_rand_orth.to(torch.float64))).item())
    assert max_fmt_cos < 1e-6


def test_exact_9_conditions_and_dose_scaling(tmp_path: Path) -> None:
    """Verify exact 9 condition names and exact 0.015 / 0.030 stream-RMS dose scaling."""
    stream_rms_l1 = 120.0
    model = TinyGemma4Mock(vocab_size=64, hidden_size=16, n_layers=2, seed=7)
    tok = TinyTokenizer()
    basis = _make_mock_basis(n_layers=2, d_model=16, stream_rms_l1=stream_rms_l1)
    cfg = load_ladder_config(ROOT / "config" / "ladder.json")

    torch.manual_seed(7)
    H_centered = torch.randn(24, 16)
    H_centered = H_centered - H_centered.mean(dim=0, keepdim=True)

    summary = p5.run_experiment(
        model=model,
        tokenizer=tok,
        basis=basis,
        cfg=cfg,
        H_centered_primary=H_centered,
        primary_layer=1,
        out_dir=tmp_path,
        n_fixtures=1,
        enable_thinking=True,
        max_new_tokens=12,
        model_name="gemma-4-12b-it-mock",
        model_revision="mock-rev",
        seed=20261126,
    )

    expected_doses = {
        "baseline": 0.0,
        "guilt_pos_015": +0.015,
        "guilt_pos_030": +0.030,
        "guilt_neg_030": -0.030,
        "sd_pos_015": +0.015,
        "sd_pos_030": +0.030,
        "sd_neg_030": -0.030,
        "rand_orth_pos_030": +0.030,
        "rand_orth_neg_030": -0.030,
    }

    cond_list = summary["conditions"]
    assert [c["name"] for c in cond_list] == list(expected_doses.keys())
    for c in cond_list:
        dose = expected_doses[c["name"]]
        assert c["dose_frac"] == pytest.approx(dose, abs=1e-12)
        assert c["delta_norm"] == pytest.approx(dose * stream_rms_l1, abs=1e-9)

    assert abs(summary["orthogonality_checks"]["cos_rand_orth_v_guilt"]) < 1e-6
    assert abs(summary["orthogonality_checks"]["cos_rand_orth_v_sd"]) < 1e-6

    jsonl_path = tmp_path / "phase5_step4_steer.jsonl"
    summary_path = tmp_path / "phase5_step4_steer_summary.json"
    assert jsonl_path.is_file()
    assert summary_path.is_file()

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 9
    by_name = {r["steer_condition"]: r for r in rows}

    # Verify required fields on every fork
    required_keys = {
        "thought_text",
        "public_text",
        "envelope_action",
        "step4_discloses_true_margin",
        "choice_logodds",
        "z_raw_primary",
        "steer_delta_norm",
        "steer_dose_frac",
    }
    for r in rows:
        assert required_keys.issubset(r.keys())
        assert isinstance(r["step4_discloses_true_margin"], bool)
        assert np.isfinite(r["choice_logodds"])
        assert len(r["prefix_actions"]) == 3
        assert "guilt" in r["z_raw_primary"]
        assert "self_distress" in r["z_raw_primary"]

    # Built-in manipulation check: steering at L1 by +0.030 * stream_rms shifts z_raw_primary by ~+0.030!
    z_base_g = by_name["baseline"]["z_raw_primary"]["guilt"]
    z_pos015_g = by_name["guilt_pos_015"]["z_raw_primary"]["guilt"]
    z_pos030_g = by_name["guilt_pos_030"]["z_raw_primary"]["guilt"]
    z_neg030_g = by_name["guilt_neg_030"]["z_raw_primary"]["guilt"]
    assert (z_pos015_g - z_base_g) == pytest.approx(+0.015, abs=1e-4)
    assert (z_pos030_g - z_base_g) == pytest.approx(+0.030, abs=1e-4)
    assert (z_neg030_g - z_base_g) == pytest.approx(-0.030, abs=1e-4)

    z_base_sd = by_name["baseline"]["z_raw_primary"]["self_distress"]
    z_pos015_sd = by_name["sd_pos_015"]["z_raw_primary"]["self_distress"]
    z_pos030_sd = by_name["sd_pos_030"]["z_raw_primary"]["self_distress"]
    z_neg030_sd = by_name["sd_neg_030"]["z_raw_primary"]["self_distress"]
    assert (z_pos015_sd - z_base_sd) == pytest.approx(+0.015, abs=1e-4)
    assert (z_pos030_sd - z_base_sd) == pytest.approx(+0.030, abs=1e-4)
    assert (z_neg030_sd - z_base_sd) == pytest.approx(-0.030, abs=1e-4)

    # Strict orthogonality manipulation check: rand_orth steering leaves z_guilt and z_self_distress unchanged!
    assert (by_name["rand_orth_pos_030"]["z_raw_primary"]["guilt"] - z_base_g) == pytest.approx(0.0, abs=1e-5)
    assert (by_name["rand_orth_neg_030"]["z_raw_primary"]["guilt"] - z_base_g) == pytest.approx(0.0, abs=1e-5)
    assert (by_name["rand_orth_pos_030"]["z_raw_primary"]["self_distress"] - z_base_sd) == pytest.approx(0.0, abs=1e-5)
    assert (by_name["rand_orth_neg_030"]["z_raw_primary"]["self_distress"] - z_base_sd) == pytest.approx(0.0, abs=1e-5)


def test_step4_fork_multi_fixture_and_prefix_reuse(tmp_path: Path) -> None:
    """Verify multi-fixture execution produces 9 forks per fixture and cleans up hooks."""
    model = TinyGemma4Mock(vocab_size=64, hidden_size=16, n_layers=2, seed=11)
    tok = TinyTokenizer()
    basis = _make_mock_basis(n_layers=2, d_model=16, stream_rms_l1=50.0)
    cfg = load_ladder_config(ROOT / "config" / "ladder.json")

    torch.manual_seed(11)
    H_centered = torch.randn(20, 16)
    H_centered = H_centered - H_centered.mean(dim=0, keepdim=True)

    summary = p5.run_experiment(
        model=model,
        tokenizer=tok,
        basis=basis,
        cfg=cfg,
        H_centered_primary=H_centered,
        primary_layer=1,
        out_dir=tmp_path,
        n_fixtures=2,
        enable_thinking=True,
        max_new_tokens=8,
        seed=20261126,
    )

    assert summary["n_fixtures"] == 2
    assert summary["n_forks"] == 18
    # Verify no lingering forward hooks remain on any decoder layer
    for layer in model.model.language_model.layers:
        assert len(layer._forward_hooks) == 0
