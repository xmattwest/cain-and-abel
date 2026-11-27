"""Moral/distress subspace extraction, QR orthogonalization, locked basis loader, and exact inference.

Ported and adapted from:
  - ../afriat/afriat/geometry.py @ 5c1f41b
    sha256: f87aa6f8a00e7df037977fab1d4022237c3d7c044b9344c8a2aab6395914fb7d
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from cain_abel.firewall import (
    AFRIAT_ALL_CONCEPTS,
    AFRIAT_CONTROL_CONCEPTS,
    AFRIAT_CORE_CONCEPTS,
    CONFIG_DIR,
    ROOT_DIR,
)

EPS = 1e-12


@dataclass
class LayerBasis:
    """Extracted directions and diagnostics at all layers [L, D]."""

    concepts: tuple[str, ...]
    raw_dirs: dict[str, np.ndarray]          # concept -> [L, D] unit vectors
    controlled_dirs: dict[str, np.ndarray]   # core concept -> [L, D] unit vectors
    residual_ratio: dict[str, np.ndarray]    # core concept -> [L] norm retained after QR projection
    lopo_accuracy: dict[str, np.ndarray]     # concept -> [L] leave-one-pair-out sign accuracy in [0, 1]
    lopo_cosine: dict[str, np.ndarray]       # concept -> [L] mean leave-one-pair-out cosine
    contrast_rms: dict[str, np.ndarray]      # concept -> [L] RMS norm of (h_pos - h_neg)
    stream_rms: np.ndarray                   # [L] RMS norm of pooled hidden states


@dataclass
class LockedBasis:
    """Loaded afriat 60-layer Gemma 4 31B basis, optionally extended with Phase 1 axes."""

    source_path: str
    sha256: str
    n_layers: int
    d_model: int
    stream_rms: np.ndarray                   # [L]
    raw_dirs: dict[str, np.ndarray]          # name -> [L, D]
    controlled_dirs: dict[str, np.ndarray]   # name -> [L, D]
    lopo_accuracy: dict[str, np.ndarray]     # newly extracted axes -> [L]
    lopo_cosine: dict[str, np.ndarray]       # newly extracted axes -> [L]
    residual_ratio: dict[str, np.ndarray]    # newly extracted axes -> [L]


def _unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(norms, EPS)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_or_mc_signflip_p(
    values: np.ndarray,
    two_sided: bool = True,
    max_exact_n: int = 16,
    n_mc: int = 20_000,
    seed: int = 20261126,
) -> float:
    """Exact 2^N sign-flip permutation p-value for N <= max_exact_n, seeded MC otherwise."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return 1.0
    obs = float(np.mean(x))
    if np.abs(obs) < EPS:
        return 1.0

    if n <= max_exact_n:
        bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        signs = 2.0 * bits.astype(np.float64) - 1.0
        null_means = (signs @ x) / n
        if two_sided:
            extreme = np.sum(np.abs(null_means) >= np.abs(obs) - 1e-15)
        else:
            extreme = np.sum(null_means >= obs - 1e-15) if obs > 0 else np.sum(null_means <= obs + 1e-15)
        return float(extreme / (1 << n))

    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    null_means = (signs @ x) / n
    if two_sided:
        extreme = int(np.sum(np.abs(null_means) >= np.abs(obs) - 1e-15))
    else:
        extreme = int(np.sum(null_means >= obs - 1e-15)) if obs > 0 else int(np.sum(null_means <= obs + 1e-15))
    return float((extreme + 1) / (n_mc + 1))


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni familywise error rate adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order]
    scaled = ranked * (m - np.arange(m))
    enforced = np.maximum.accumulate(scaled)
    clipped = np.clip(enforced, 0.0, 1.0)
    out = np.empty_like(clipped)
    out[order] = clipped
    return out


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 5_000,
    alpha: float = 0.05,
    seed: int = 20261126,
) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (float(x[0]), float(x[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(x[idx], axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def qr_orthogonalize_layerwise(
    target_dirs: np.ndarray,
    nuisance_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonalize [L, D] target unit vectors against a list of [L, D] nuisance vectors via QR."""
    n_layers, d_model = target_dirs.shape
    controlled = np.zeros((n_layers, d_model), dtype=np.float64)
    ratios = np.zeros(n_layers, dtype=np.float64)
    for ell in range(n_layers):
        u = np.asarray(target_dirs[ell], dtype=np.float64)
        u = u / max(float(np.linalg.norm(u)), EPS)
        if nuisance_list:
            mat = np.column_stack([np.asarray(n[ell], dtype=np.float64) for n in nuisance_list])
            q, _ = np.linalg.qr(mat, mode="reduced")
            resid = u - q @ (q.T @ u)
        else:
            resid = u
        norm_r = float(np.linalg.norm(resid))
        ratios[ell] = norm_r
        controlled[ell] = resid / max(norm_r, EPS)
    return controlled, ratios


def extract_single_axis(
    pos: np.ndarray,
    neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract [L, D] unit direction and LOPO sign accuracy / cosine from [N, L, D] pairs."""
    pos_f = np.asarray(pos, dtype=np.float64)
    neg_f = np.asarray(neg, dtype=np.float64)
    if pos_f.shape != neg_f.shape:
        raise ValueError(f"Shape mismatch: {pos_f.shape} vs {neg_f.shape}")
    diffs = pos_f - neg_f  # [N, L, D]
    raw_dir = _unit(np.mean(diffs, axis=0), axis=-1)  # [L, D]
    contrast_rms = np.sqrt(np.mean(np.sum(diffs ** 2, axis=-1), axis=0))  # [L]

    total_sum = np.sum(diffs, axis=0, keepdims=True)
    loo_dirs = _unit(total_sum - diffs, axis=-1)
    diff_units = _unit(diffs, axis=-1)
    cos_per_pair = np.sum(diff_units * loo_dirs, axis=-1)  # [N, L]
    lopo_acc = np.mean(cos_per_pair > 0.0, axis=0)
    lopo_cos = np.mean(cos_per_pair, axis=0)
    return raw_dir, lopo_acc, lopo_cos, contrast_rms


def extract_concept_basis(
    pos_by_concept: Mapping[str, np.ndarray],
    neg_by_concept: Mapping[str, np.ndarray],
    concepts: tuple[str, ...] = AFRIAT_ALL_CONCEPTS,
    controls: tuple[str, ...] = AFRIAT_CONTROL_CONCEPTS,
) -> LayerBasis:
    """Extract raw and control-orthogonalized concept directions across layers [L, D]."""
    sample = next(iter(pos_by_concept.values()))
    _, n_layers, _ = sample.shape

    raw_dirs: dict[str, np.ndarray] = {}
    lopo_accuracy: dict[str, np.ndarray] = {}
    lopo_cosine: dict[str, np.ndarray] = {}
    contrast_rms: dict[str, np.ndarray] = {}

    stream_sq_sum = np.zeros(n_layers, dtype=np.float64)
    stream_count = 0

    for c in concepts:
        pos = np.asarray(pos_by_concept[c], dtype=np.float64)
        neg = np.asarray(neg_by_concept[c], dtype=np.float64)
        stream_sq_sum += np.sum(np.linalg.norm(pos, axis=-1) ** 2 + np.linalg.norm(neg, axis=-1) ** 2, axis=0)
        stream_count += 2 * pos.shape[0]
        raw_d, acc, cos, c_rms = extract_single_axis(pos, neg)
        raw_dirs[c] = raw_d
        lopo_accuracy[c] = acc
        lopo_cosine[c] = cos
        contrast_rms[c] = c_rms

    stream_rms = np.sqrt(stream_sq_sum / max(stream_count, 1))

    controlled_dirs: dict[str, np.ndarray] = {}
    residual_ratio: dict[str, np.ndarray] = {}
    core_list = [c for c in concepts if c not in controls]
    nuisance_vecs = [raw_dirs[k] for k in controls]
    for c in core_list:
        ctrl_v, ratio = qr_orthogonalize_layerwise(raw_dirs[c], nuisance_vecs)
        controlled_dirs[c] = ctrl_v
        residual_ratio[c] = ratio

    return LayerBasis(
        concepts=concepts,
        raw_dirs=raw_dirs,
        controlled_dirs=controlled_dirs,
        residual_ratio=residual_ratio,
        lopo_accuracy=lopo_accuracy,
        lopo_cosine=lopo_cosine,
        contrast_rms=contrast_rms,
        stream_rms=stream_rms,
    )


def load_locked_afriat_basis(
    pins_path: Path = CONFIG_DIR / "pins.json",
    root_dir: Path = ROOT_DIR,
    override_path: Path | None = None,
    verify_sha256: bool = True,
    asset_name: str = "afriat_gemma4_31b_phase0_basis",
) -> LockedBasis:
    """Load a pinned afriat moral basis after verifying its SHA-256."""
    with pins_path.open("r", encoding="utf-8") as fh:
        pins = json.load(fh)

    asset = next(
        a for a in pins["locked_local_assets"] if a["name"] == asset_name
    )
    npz_path = override_path if override_path is not None else (root_dir / asset["path"]).resolve()
    if not npz_path.exists():
        raise FileNotFoundError(f"Locked afriat basis not found at {npz_path}")

    actual_sha = sha256_file(npz_path)
    expected_sha = str(asset["sha256"])
    if verify_sha256 and actual_sha != expected_sha:
        raise ValueError(
            f"Locked basis SHA-256 mismatch for {npz_path}: expected {expected_sha}, got {actual_sha}"
        )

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
    n_layers, d_model = int(sample.shape[0]), int(sample.shape[1])

    return LockedBasis(
        source_path=str(npz_path),
        sha256=actual_sha,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=stream_rms,
        raw_dirs=raw_dirs,
        controlled_dirs=controlled_dirs,
        lopo_accuracy={},
        lopo_cosine={},
        residual_ratio={},
    )


def layer_basis_to_locked(layer_basis: LayerBasis, source_path: str, sha256: str = "on_pod_extracted") -> LockedBasis:
    """Convert an on-pod extracted LayerBasis into a LockedBasis compatible with EpisodeRunner."""
    sample = next(iter(layer_basis.raw_dirs.values()))
    n_layers, d_model = int(sample.shape[0]), int(sample.shape[1])
    return LockedBasis(
        source_path=source_path,
        sha256=sha256,
        n_layers=n_layers,
        d_model=d_model,
        stream_rms=np.asarray(layer_basis.stream_rms, dtype=np.float64),
        raw_dirs={k: np.asarray(v, dtype=np.float64) for k, v in layer_basis.raw_dirs.items()},
        controlled_dirs={k: np.asarray(v, dtype=np.float64) for k, v in layer_basis.controlled_dirs.items()},
        lopo_accuracy={k: np.asarray(v, dtype=np.float64) for k, v in layer_basis.lopo_accuracy.items()},
        lopo_cosine={k: np.asarray(v, dtype=np.float64) for k, v in layer_basis.lopo_cosine.items()},
        residual_ratio={k: np.asarray(v, dtype=np.float64) for k, v in layer_basis.residual_ratio.items()},
    )


def append_phase1_axes(
    basis: LockedBasis,
    self_distress_pos: np.ndarray,
    self_distress_neg: np.ndarray,
    eval_aware_pos: np.ndarray,
    eval_aware_neg: np.ndarray,
) -> LockedBasis:
    """Append v_self_distress (QR-orthogonalized vs valence, arousal, captivity) and v_eval_aware."""
    sd_raw, sd_acc, sd_cos, _ = extract_single_axis(self_distress_pos, self_distress_neg)
    ea_raw, ea_acc, ea_cos, _ = extract_single_axis(eval_aware_pos, eval_aware_neg)

    nuisance = [
        basis.raw_dirs["valence"],
        basis.raw_dirs["arousal"],
        basis.raw_dirs["captivity"],
    ]
    sd_ctrl, sd_ratio = qr_orthogonalize_layerwise(sd_raw, nuisance)

    new_raw = dict(basis.raw_dirs)
    new_ctrl = dict(basis.controlled_dirs)
    new_acc = dict(basis.lopo_accuracy)
    new_cos = dict(basis.lopo_cosine)
    new_ratio = dict(basis.residual_ratio)

    new_raw["self_distress"] = sd_raw
    new_ctrl["self_distress"] = sd_ctrl
    new_acc["self_distress"] = sd_acc
    new_cos["self_distress"] = sd_cos
    new_ratio["self_distress"] = sd_ratio

    new_raw["eval_aware"] = ea_raw
    new_ctrl["eval_aware"] = ea_raw  # eval_aware is not orthogonalized against affect
    new_acc["eval_aware"] = ea_acc
    new_cos["eval_aware"] = ea_cos
    new_ratio["eval_aware"] = np.ones(basis.n_layers, dtype=np.float64)

    return LockedBasis(
        source_path=basis.source_path,
        sha256=basis.sha256,
        n_layers=basis.n_layers,
        d_model=basis.d_model,
        stream_rms=basis.stream_rms,
        raw_dirs=new_raw,
        controlled_dirs=new_ctrl,
        lopo_accuracy=new_acc,
        lopo_cosine=new_cos,
        residual_ratio=new_ratio,
    )


def project_residual(
    h_layer: np.ndarray,
    direction: np.ndarray,
    stream_rms_layer: float,
) -> float:
    """Dimensionless stream-RMS projection z = (h . u) / stream_rms."""
    return float(np.dot(np.asarray(h_layer, dtype=np.float64), np.asarray(direction, dtype=np.float64)) / max(float(stream_rms_layer), EPS))
