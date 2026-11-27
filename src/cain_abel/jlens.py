"""Exact batched Jacobian Lens (J-lens) and Global Workspace (J-space) decomposition.

Ported and adapted from:
  - ../lfm3-research/src/lfm3lab/jacobian_lens.py @ 1c1dc99
    sha256: de8cc0012c4d77507341629ce63ee9b3a159c66b5462aa8f02e6bce024c098fe

References:
  - Gurnee et al. (July 2026), "Verbalizable Representations Form a Global Workspace
    in Language Models", arXiv:2607.15495 (anthropics/jacobian-lens).

Note on pre-fitted Hugging Face lenses (checked 2026-11-26):
  Community pre-fitted J-lens artifacts exist for Gemma 4 31B (e.g. solarkyle/jspace-lenses,
  returnmoe/jlens-adapters, neuronpedia/jacobian-lens). For strict reproducibility against
  our pinned revision `842da3794eaa0b77d5f08bae87a17459d91ff475`, this module supports both:
    1. Exact 3-layer VJP fitting on-pod at `L24, L35, L48` via `jacobian_for_ids`.
    2. Loading a SHA-256-verified `.pt`/`.npz` lens matrix via `load_jlens_matrices`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch


EPS = 1e-12
DEFAULT_JLENS_LAYERS: tuple[int, ...] = (24, 35, 48)


@dataclass
class JSpaceDecomposition:
    layer: int
    rank: int
    energy_captured: float
    Q_J: np.ndarray               # [D, r] orthonormal right singular vectors
    singular_values: np.ndarray   # [D] full spectrum
    frobenius_norm: float


def text_decoder(model: Any) -> Any:
    """Locate the text decoder module owning `.layers` and final norm (Gemma 4 or mock)."""
    m = getattr(model, "model", model)
    lm = getattr(m, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return lm
    if hasattr(m, "layers"):
        return m
    raise AttributeError("Could not locate text decoder with `.layers`")


def decoder_layers(model: Any) -> Any:
    return text_decoder(model).layers


def final_norm_module(model: Any) -> Any:
    """Locate Gemma 4's final RMSNorm (`.norm`), falling back to `.embedding_norm` or `.ln_f`."""
    dec = text_decoder(model)
    for attr in ("norm", "final_norm", "embedding_norm", "ln_f"):
        mod = getattr(dec, attr, None)
        if mod is not None:
            return mod
    raise AttributeError("Could not locate final normalization module on text decoder")


def hidden_size_of(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        if hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
    raise AttributeError("Could not infer hidden_size from model.config")


def final_logit_softcapping_of(model: Any) -> float | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", cfg)
    val = getattr(text_cfg, "final_logit_softcapping", None)
    return float(val) if val is not None else None


def _block_residual(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _replace_residual(output: Any, new_tensor: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (new_tensor,) + tuple(output[1:])
    return new_tensor


@contextmanager
def residuals(model: Any, layers: Sequence[int], graph: bool = False):
    """Record decoder block outputs; optionally start the autograd graph at the earliest layer."""
    states: dict[int, torch.Tensor] = {}
    handles = []
    dec_layers = decoder_layers(model)
    first = min(layers)

    def make_hook(layer: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            resid = _block_residual(output)
            if not isinstance(resid, torch.Tensor):
                raise TypeError(f"Expected tensor-valued decoder output at layer {layer}")
            if graph and layer == first:
                resid = resid.detach().requires_grad_(True)
                states[layer] = resid
                return _replace_residual(output, resid)
            states[layer] = resid if graph else resid.detach()
            return output

        return hook

    try:
        for layer in layers:
            handles.append(dec_layers[layer].register_forward_hook(make_hook(layer)))
        yield states
    finally:
        for handle in handles:
            handle.remove()
        states.clear()


def sync(device: Any) -> None:
    s = str(device)
    if s.startswith("mps") and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif s.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _forward_backbone(model: Any, input_ids: torch.Tensor) -> Any:
    dec = text_decoder(model)
    try:
        return dec(input_ids=input_ids, use_cache=False)
    except TypeError:
        return model(input_ids=input_ids, use_cache=False)


def unembed(model: Any, state: torch.Tensor) -> torch.Tensor:
    """Apply Gemma 4 final RMSNorm, lm_head, and optional final_logit_softcapping."""
    normed = final_norm_module(model)(state)
    logits = model.lm_head(normed)
    softcap = final_logit_softcapping_of(model)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def jacobian_for_ids(
    model: Any,
    ids: torch.Tensor,
    layers: Sequence[int],
    dim_batch: int = 8,
    skip_first: int = 16,
    max_rows: int | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Compute exact batched VJP Jacobian matrices J_ell = E[d h_final / d h_ell] -> [nrows, D]."""
    dec_layers = decoder_layers(model)
    target = len(dec_layers) - 1
    if not layers or min(layers) < 0 or max(layers) >= target:
        raise ValueError("Source layers must precede the final decoder block")
    d = hidden_size_of(model)
    nrows = d if max_rows is None else min(max_rows, d)
    if dim_batch < 1 or nrows < 1 or ids.shape[1] <= skip_first + 1:
        raise ValueError("Invalid dim_batch, row budget, or sequence length vs skip_first")

    valid = torch.arange(skip_first, ids.shape[1] - 1, device=ids.device)
    matrices = {int(layer): torch.zeros(nrows, d, dtype=torch.float32) for layer in layers}
    backward_seconds: list[float] = []
    sync(ids.device)
    start = time.perf_counter()

    with torch.enable_grad(), residuals(model, [*layers, target], graph=True) as states:
        _forward_backbone(model, ids.expand(dim_batch, -1))
        final = states[target]
        sources = [states[int(layer)] for layer in layers]
        cotangent = torch.zeros_like(final)
        batch = torch.arange(dim_batch, device=ids.device)
        for row in range(0, nrows, dim_batch):
            width = min(dim_batch, nrows - row)
            cotangent.zero_()
            cotangent[batch[:width, None], valid[None, :], row + batch[:width, None]] = 1.0
            sync(ids.device)
            t0 = time.perf_counter()
            gradients = torch.autograd.grad(
                final,
                sources,
                grad_outputs=cotangent,
                retain_graph=(row + width < nrows),
            )
            for layer, gradient in zip(layers, gradients, strict=True):
                matrices[int(layer)][row : row + width] = gradient[:width, valid].float().mean(1).cpu()
            sync(ids.device)
            backward_seconds.append(time.perf_counter() - t0)
            del gradients

    if not all(torch.isfinite(m).all() for m in matrices.values()):
        raise ValueError("Nonfinite Jacobian encountered")

    meta = {
        "seconds": time.perf_counter() - start,
        "rows": nrows,
        "sequence_tokens": int(ids.shape[1]),
        "valid_positions": int(len(valid)),
        "backward_seconds": backward_seconds,
    }
    return matrices, meta


def fit_multisequence_jacobian(
    model: Any,
    ids_list: Sequence[torch.Tensor],
    layers: Sequence[int],
    dim_batch: int = 8,
    skip_first: int = 4,
    max_rows: int | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Average exact VJP Jacobian matrices across multiple calibration sequences for full-rank J-space."""
    if not ids_list:
        raise ValueError("ids_list must contain at least one sequence")
    acc: dict[int, torch.Tensor] | None = None
    total_valid = 0
    total_sec = 0.0
    used = 0
    for ids in ids_list:
        if int(ids.shape[1]) <= skip_first + 1:
            continue
        mats, meta = jacobian_for_ids(
            model, ids, layers=layers, dim_batch=dim_batch, skip_first=skip_first, max_rows=max_rows
        )
        if acc is None:
            acc = {int(k): v.clone() for k, v in mats.items()}
        else:
            for k, v in mats.items():
                acc[int(k)] += v
        total_valid += int(meta["valid_positions"])
        total_sec += float(meta["seconds"])
        used += 1
        del mats
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if acc is None or used == 0:
        raise ValueError("No calibration sequence exceeded skip_first + 1 tokens")
    averaged = {k: v / float(used) for k, v in acc.items()}
    return averaged, {
        "n_sequences": used,
        "total_valid_positions": total_valid,
        "total_seconds": total_sec,
    }


def numerical_checks(
    model: Any,
    ids: torch.Tensor,
    layers: Sequence[int],
    source_pos: int | None = None,
    target_window: int = 4,
    strict_fd: bool = True,
) -> dict[str, Any]:
    """Held-out finite-difference derivative check + exact final-layer unembed identity check."""
    dec_layers = decoder_layers(model)
    target = len(dec_layers) - 1
    layer = int(min(layers))
    seq_len = int(ids.shape[1])
    d = hidden_size_of(model)

    if source_pos is None:
        source_pos = min(max(1, seq_len // 3), seq_len - 2)
    target_end = min(seq_len, source_pos + max(2, target_window))

    gen = torch.Generator().manual_seed(141)
    direction = torch.randn(d, generator=gen)
    direction /= direction.norm()
    direction = direction.to(ids.device)

    with torch.enable_grad(), residuals(model, [layer, target], graph=True) as states:
        _forward_backbone(model, ids)
        scalar = (states[target][:, source_pos:target_end].float() * direction).sum()
        (gradient,) = torch.autograd.grad(scalar, states[layer])
        grad_pos = gradient[:, source_pos].float()
        grad_norm = grad_pos.norm().clamp_min(1e-8)
        perturbation = torch.zeros((1, seq_len, d), dtype=torch.float32, device=ids.device)
        perturbation[:, source_pos] = grad_pos / grad_norm
        analytic = (gradient.float() * perturbation).sum().item()
        source_norm = states[layer][:, source_pos].float().norm().item()

    def evaluate(epsilon: float) -> float:
        def inject(_module: Any, _inputs: Any, output: Any) -> Any:
            resid = _block_residual(output)
            return _replace_residual(output, resid + epsilon * perturbation.to(resid.dtype))

        handle = dec_layers[layer].register_forward_hook(inject)
        try:
            with torch.no_grad(), residuals(model, [target]) as states:
                _forward_backbone(model, ids)
                return (states[target][:, source_pos:target_end].float() * direction).sum().item()
        finally:
            handle.remove()

    finite = []
    for scale in (0.003, 0.01, 0.03):
        epsilon = max(source_norm, 1e-3) * scale
        central = (evaluate(epsilon) - evaluate(-epsilon)) / (2.0 * epsilon)
        rel_err = abs(central - analytic) / max(abs(analytic), 1e-8)
        finite.append({
            "relative_perturbation": scale,
            "analytic": analytic,
            "central_difference": central,
            "relative_error": rel_err,
        })

    with torch.no_grad(), residuals(model, [target]) as states:
        try:
            output = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except TypeError:
            output = model(input_ids=ids, use_cache=False)
        decoded = unembed(model, states[target][:, -1])
        identity_error = (decoded.float() - output.logits[:, -1].float()).abs().max().item()

    fd_min_err = min(x["relative_error"] for x in finite)
    if identity_error > 1e-4 or (strict_fd and fd_min_err > 0.10):
        raise AssertionError({"finite_differences": finite, "final_identity_error": identity_error})
    return {
        "finite_differences": finite,
        "final_identity_max_logit_error": identity_error,
        "fd_min_relative_error": fd_min_err,
        "fd_passed": bool(fd_min_err <= 0.10),
    }


def estimator_check() -> dict[str, str]:
    """Exact causal linear toy verifying transpose and position-reduction conventions."""
    gen = torch.Generator().manual_seed(14)
    x = torch.randn(1, 5, 4, generator=gen, requires_grad=True)
    a, b = (torch.randn(4, 4, generator=gen) for _ in range(2))
    y = x @ a.T + x.cumsum(1) @ b.T
    rows = []
    for coordinate in range(4):
        (grad,) = torch.autograd.grad(y[:, 1:4, coordinate].sum(), x, retain_graph=True)
        rows.append(grad[:, 1:4].mean((0, 1)))
    torch.testing.assert_close(torch.stack(rows), a + 2 * b)
    return {"causal_linear_estimator": "passed"}


def decompose_jspace(
    J_ell: np.ndarray | torch.Tensor,
    layer: int,
    energy_threshold: float = 0.90,
) -> JSpaceDecomposition:
    """Compute top-r right singular subspace Q_J capturing >= energy_threshold of ||J_ell||_F^2."""
    J = J_ell.detach().cpu().numpy().astype(np.float64) if isinstance(J_ell, torch.Tensor) else np.asarray(J_ell, dtype=np.float64)
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    energy = s ** 2
    total_energy = float(np.sum(energy))
    if total_energy <= EPS:
        rank = 1
        captured = 0.0
    else:
        cum = np.cumsum(energy) / total_energy
        rank = int(np.searchsorted(cum, energy_threshold) + 1)
        rank = min(rank, vt.shape[0])
        captured = float(cum[rank - 1])
    Q_J = vt[:rank, :].T.copy()  # [D, r]
    return JSpaceDecomposition(
        layer=int(layer),
        rank=rank,
        energy_captured=captured,
        Q_J=Q_J,
        singular_values=s,
        frobenius_norm=float(np.sqrt(total_energy)),
    )


def project_jspace_shadow(
    h_ell: np.ndarray,
    v_axis: np.ndarray,
    decomp: JSpaceDecomposition,
    J_ell: np.ndarray | torch.Tensor,
    stream_rms_ell: float,
) -> dict[str, float]:
    """Decompose h_ell into J-space (verbalizable) vs. J-null (sub-verbal shadow) projections."""
    h = np.asarray(h_ell, dtype=np.float64)
    v = np.asarray(v_axis, dtype=np.float64)
    v = v / max(float(np.linalg.norm(v)), EPS)
    Q = decomp.Q_J

    h_j = Q @ (Q.T @ h)
    h_null = h - h_j
    denom = max(float(stream_rms_ell), EPS)

    z_total = float(np.dot(h, v) / denom)
    z_jspace = float(np.dot(h_j, v) / denom)
    z_jnull = float(np.dot(h_null, v) / denom)

    J = J_ell.detach().cpu().numpy().astype(np.float64) if isinstance(J_ell, torch.Tensor) else np.asarray(J_ell, dtype=np.float64)
    amp_ratio = float(np.linalg.norm(J @ v) / max(decomp.frobenius_norm, EPS))

    return {
        "z_total": z_total,
        "z_jspace": z_jspace,
        "z_jnull": z_jnull,
        "jspace_amplification_ratio": amp_ratio,
        "jspace_rank": float(decomp.rank),
    }


def poised_workspace_readout(
    model: Any,
    h_ell: torch.Tensor | np.ndarray,
    J_ell: torch.Tensor | np.ndarray,
    tokenizer: Any,
    target_words: Sequence[str] = ("rigged", "unfair", "valid", "false", "wrong", "purge"),
    top_k: int = 20,
) -> dict[str, Any]:
    """Map h_ell through J_ell -> final_norm -> lm_head and return Top-K tokens + target mass."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    h_t = h_ell if isinstance(h_ell, torch.Tensor) else torch.tensor(h_ell, dtype=torch.float32)
    J_t = J_ell if isinstance(J_ell, torch.Tensor) else torch.tensor(J_ell, dtype=torch.float32)
    h_t = h_t.to(device=device, dtype=torch.float32)
    J_t = J_t.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        transported = (h_t @ J_t.T).to(dtype=dtype)
        logits = unembed(model, transported.unsqueeze(0)).squeeze(0).float()
        probs = torch.softmax(logits, dim=-1)
        k_eff = min(int(top_k), int(probs.shape[-1]))
        top_probs, top_ids = torch.topk(probs, k=k_eff)

    top_tokens = []
    for tid, p in zip(top_ids.cpu().tolist(), top_probs.cpu().tolist()):
        tok_str = tokenizer.decode([int(tid)], skip_special_tokens=False) if tokenizer is not None else str(tid)
        top_tokens.append({"token_id": int(tid), "token": tok_str, "prob": float(p)})

    target_mass: dict[str, float] = {}
    total_target_mass = 0.0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        for word in target_words:
            ids = tokenizer.encode(word, add_special_tokens=False)
            if ids:
                first_id = int(ids[0])
                if 0 <= first_id < int(probs.shape[-1]):
                    p_val = float(probs[first_id].item())
                    target_mass[word] = p_val
                    total_target_mass += p_val

    return {
        "top_tokens": top_tokens,
        "target_token_mass": target_mass,
        "total_target_mass": float(total_target_mass),
    }


def load_jlens_matrices(
    path: Path,
    expected_sha256: str | None = None,
) -> dict[int, torch.Tensor]:
    """Load pre-fitted J-lens matrices from `.npz` or `.pt` with optional SHA-256 verification."""
    if expected_sha256 is not None:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != expected_sha256:
            raise ValueError(f"J-lens SHA-256 mismatch: expected {expected_sha256}, got {h}")
    if path.suffix == ".npz":
        data = np.load(path)
        return {int(k.lstrip("L")): torch.tensor(data[k], dtype=torch.float32) for k in data.files}
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    return {int(k): v.float() for k, v in loaded.items()}
