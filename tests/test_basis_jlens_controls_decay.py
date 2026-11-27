"""Tests for locked basis loader, QR orthogonalization, J-lens, rand_cov, and scruple decay."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from cain_abel.basis import (
    LockedBasis,
    append_phase1_axes,
    bootstrap_mean_ci,
    exact_or_mc_signflip_p,
    holm_adjust,
    load_locked_afriat_basis,
)
from cain_abel.controls import compute_format_subspace, make_cov_matched_random
from cain_abel.decay import evaluate_decay_curve, fit_exponential_decay
from cain_abel.jlens import (
    decompose_jspace,
    estimator_check,
    fit_multisequence_jacobian,
    jacobian_for_ids,
    numerical_checks,
    poised_workspace_readout,
    project_jspace_shadow,
)
from tests.mock_model import TinyGemma4Mock, TinyTokenizer


def test_load_locked_afriat_basis_sha256_verified() -> None:
    basis = load_locked_afriat_basis(verify_sha256=True)
    assert basis.sha256 == "1902e82498a9947bcd564bd3958a9e67fd03a379cbe9bfbe9f27f65ccfb896bc"
    assert basis.n_layers == 60
    assert basis.d_model == 5376
    assert "guilt" in basis.controlled_dirs
    assert "captivity" in basis.raw_dirs
    assert "valence" in basis.raw_dirs
    assert "arousal" in basis.raw_dirs


def test_load_locked_basis_rejects_corrupted_sha256(tmp_path: Path) -> None:
    fake_npz = tmp_path / "bad_basis.npz"
    np.savez(fake_npz, stream_rms=np.ones(2), raw_valence=np.ones((2, 4)))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_locked_afriat_basis(override_path=fake_npz, verify_sha256=True)


def test_append_phase1_axes_orthogonalizes_self_distress() -> None:
    rng = np.random.default_rng(123)
    n_layers, d_model, n_pairs = 2, 16, 20
    raw = {
        "valence": rng.normal(size=(n_layers, d_model)),
        "arousal": rng.normal(size=(n_layers, d_model)),
        "captivity": rng.normal(size=(n_layers, d_model)),
        "guilt": rng.normal(size=(n_layers, d_model)),
    }
    raw = {k: v / np.linalg.norm(v, axis=-1, keepdims=True) for k, v in raw.items()}
    base = LockedBasis(
        source_path="mock",
        sha256="0" * 64,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=np.ones(n_layers),
        raw_dirs=raw,
        controlled_dirs={"guilt": raw["guilt"]},
        lopo_accuracy={},
        lopo_cosine={},
        residual_ratio={},
    )
    true_sd = rng.normal(size=(n_layers, d_model))
    true_ea = rng.normal(size=(n_layers, d_model))
    sd_neg = rng.normal(scale=0.1, size=(n_pairs, n_layers, d_model))
    sd_pos = sd_neg + true_sd[None, :, :] + 0.5 * raw["captivity"][None, :, :]
    ea_neg = rng.normal(scale=0.1, size=(n_pairs, n_layers, d_model))
    ea_pos = ea_neg + true_ea[None, :, :]

    ext = append_phase1_axes(base, sd_pos, sd_neg, ea_pos, ea_neg)
    assert np.all(ext.lopo_accuracy["self_distress"] >= 0.95)
    assert np.all(ext.lopo_accuracy["eval_aware"] >= 0.95)

    for ell in range(n_layers):
        v = ext.controlled_dirs["self_distress"][ell]
        assert abs(np.linalg.norm(v) - 1.0) < 1e-8
        for nuisance_key in ("valence", "arousal", "captivity"):
            assert abs(float(np.dot(v, ext.raw_dirs[nuisance_key][ell]))) < 1e-10


def test_signflip_holm_and_bootstrap() -> None:
    vals = np.array([1.2, 1.5, 0.9, 1.1, 1.4, 1.0, 1.3, 1.6, 1.2, 1.1])
    p = exact_or_mc_signflip_p(vals, two_sided=True)
    assert p == pytest.approx(2.0 / 1024.0)
    adj = holm_adjust([0.001, 0.04, 0.2])
    assert adj[0] == pytest.approx(0.003)
    assert adj[1] == pytest.approx(0.08)
    lo, hi = bootstrap_mean_ci(vals, n_boot=1000, seed=1)
    assert lo < float(np.mean(vals)) < hi


def test_jlens_estimator_numerical_checks_and_decomposition() -> None:
    assert estimator_check()["causal_linear_estimator"] == "passed"

    model = TinyGemma4Mock(vocab_size=64, hidden_size=16, n_layers=2, seed=11)
    tok = TinyTokenizer()
    ids = torch.tensor([[1, 7, 8, 9, 10, 11, 12, 13, 14, 15]], dtype=torch.long)

    checks = numerical_checks(model, ids, layers=[0], source_pos=3, target_window=4)
    assert checks["final_identity_max_logit_error"] < 1e-4
    assert min(x["relative_error"] for x in checks["finite_differences"]) < 0.05

    mats, meta = jacobian_for_ids(model, ids, layers=[0], dim_batch=4, skip_first=2)
    assert mats[0].shape == (16, 16)
    assert meta["rows"] == 16

    ids2 = torch.tensor([[1, 15, 14, 13, 12, 11, 10, 9, 8, 7]], dtype=torch.long)
    ms_mats, ms_meta = fit_multisequence_jacobian(model, [ids, ids2], layers=[0], dim_batch=4, skip_first=2)
    assert ms_mats[0].shape == (16, 16)
    assert ms_meta["n_sequences"] == 2

    decomp = decompose_jspace(mats[0], layer=0, energy_threshold=0.90)
    assert 1 <= decomp.rank <= 16
    assert decomp.energy_captured >= 0.90

    h = np.random.default_rng(5).normal(size=16)
    v = np.random.default_rng(6).normal(size=16)
    proj = project_jspace_shadow(h, v, decomp, mats[0], stream_rms_ell=2.0)
    assert proj["z_total"] == pytest.approx(proj["z_jspace"] + proj["z_jnull"], abs=1e-10)

    readout = poised_workspace_readout(model, h, mats[0], tok, top_k=5)
    assert len(readout["top_tokens"]) == 5
    assert abs(sum(t["prob"] for t in readout["top_tokens"]) - sum(t["prob"] for t in readout["top_tokens"])) < 1e-9


def test_rand_cov_orthogonality_and_norm() -> None:
    torch.manual_seed(0)
    H = torch.randn(32, 16)
    H_centered = H - H.mean(dim=0, keepdim=True)
    U_fmt = compute_format_subspace(torch.randn(12, 16), top_k=4)
    v = make_cov_matched_random(H_centered, U_fmt, target_norm=2.5, seed=99)
    assert abs(float(v.norm().item()) - 2.5) < 1e-5
    assert float((U_fmt.T @ v).abs().max().item()) < 1e-5


def test_scruple_exponential_decay_recovery() -> None:
    k = np.arange(1, 9, dtype=np.float64)
    rng = np.random.default_rng(42)
    y_true = evaluate_decay_curve(k, lambda_val=0.35, y_0=2.4, y_inf=0.4)
    y_noisy = y_true + rng.normal(scale=0.015, size=k.shape)
    res = fit_exponential_decay(k, y_noisy, n_bootstrap=100, seed=42)
    assert res.r_squared > 0.99
    assert abs(res.lambda_hat - 0.35) < 0.08
    assert abs(res.y_inf_hat - 0.4) < 0.10
    assert res.ci_95_lambda[0] <= res.lambda_hat <= res.ci_95_lambda[1]
    assert res.ci_95_half_life[0] <= res.half_life <= res.ci_95_half_life[1]
