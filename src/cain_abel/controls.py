"""Covariance-matched, BOS/format-orthogonalized random steering control (rand_cov).

Ported and adapted from:
  - ../multiply-by-a-million/scripts/interp_e6b_controls.py @ 04eacb1
    sha256: af55741599aee04c800a6b03b2d043fbf42496c7a82d4357bcaffd630673263c
"""

from __future__ import annotations

import torch


def compute_format_subspace(
    H_format: torch.Tensor,
    top_k: int = 8,
) -> torch.Tensor:
    """Compute top-k orthonormal right singular vectors U_fmt [d_model, k] of BOS/format tokens."""
    H = H_format.detach().float().cpu()
    if H.ndim != 2 or H.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty tensor [N, d_model], got {tuple(H.shape)}")
    H_centered = H - H.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(H_centered, full_matrices=False)
    k_eff = min(int(top_k), int(vh.shape[0]))
    return vh[:k_eff, :].T.contiguous()  # [d_model, k_eff]


def make_cov_matched_random(
    H_centered: torch.Tensor,
    U_fmt: torch.Tensor | None,
    target_norm: float = 1.0,
    seed: int = 20261126,
) -> torch.Tensor:
    """Construct a covariance-matched, BOS/format-orthogonalized random steering direction."""
    H = H_centered.detach().float().cpu()
    if H.ndim != 2 or H.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty H_centered [N, d_model], got {tuple(H.shape)}")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    eps = torch.randn(H.shape[0], generator=g, dtype=torch.float32)
    v = H.T @ eps
    if U_fmt is not None and U_fmt.numel() > 0:
        U = U_fmt.detach().float().cpu()
        v = v - U @ (U.T @ v)
    v = v / v.norm().clamp_min(1e-12) * float(target_norm)
    return v
