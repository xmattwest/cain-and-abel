#!/usr/bin/env python3
"""hooks.py (POD-SIDE): residual-stream capture, patching, and steering hooks.

Ported and adapted from:
  ../scale-invariance/scripts/interp/hooks.py @ 6b04994
  sha256: 71e5eb3336b4bd0a8abe51e1a21880b8f1ed3d8928b93e41c7a1446141107dbf
"""

from __future__ import annotations

import torch


def _block_output_residual(output):
    return output[0] if isinstance(output, tuple) else output


def _replace_block_output(output, new_resid):
    if isinstance(output, tuple):
        return (new_resid,) + tuple(output[1:])
    return new_resid


class HookManager:
    """Attach/detach forward hooks on decoder layers for capture, patch, and steer."""

    def __init__(self, layers):
        self.layers = layers
        self._handles = []
        self._captures = {}
        self._capture_cfg = {}
        self._patch_cfg = {}
        self._steer_cfg = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        return self

    def capture(self, layer_indices, positions=None):
        for i in layer_indices:
            self._capture_cfg[int(i)] = positions
        return self

    def patch(self, layer_idx, positions, value):
        self._patch_cfg[int(layer_idx)] = (positions, value)
        return self

    def steer(self, layer_idx, vector, alpha=1.0, positions=None):
        self._steer_cfg[int(layer_idx)] = (positions, float(alpha), vector)
        return self

    def captured(self):
        return dict(self._captures)

    def arm(self):
        self.remove()
        self._captures = {}
        touched = set(self._capture_cfg) | set(self._patch_cfg) | set(self._steer_cfg)
        for idx in sorted(touched):
            self._handles.append(self.layers[idx].register_forward_hook(self._make_hook(idx)))
        return self

    def _make_hook(self, idx):
        def hook(_module, _inputs, output):
            resid = _block_output_residual(output)
            if idx in self._steer_cfg:
                positions, alpha, vec = self._steer_cfg[idx]
                v = vec.to(resid.dtype).to(resid.device)
                if positions is None:
                    resid = resid + alpha * v
                else:
                    pos = positions.to(resid.device)
                    resid = resid.clone()
                    resid[:, pos, :] = resid[:, pos, :] + alpha * v
            if idx in self._patch_cfg:
                positions, value = self._patch_cfg[idx]
                pos = positions.to(resid.device)
                val = value.to(resid.dtype).to(resid.device)
                resid = resid.clone()
                resid[:, pos, :] = val
            if idx in self._capture_cfg:
                positions = self._capture_cfg[idx]
                take = resid if positions is None else resid[:, positions.to(resid.device), :]
                self._captures[idx] = take.detach().to("cpu", torch.float32)
            return _replace_block_output(output, resid)

        return hook
