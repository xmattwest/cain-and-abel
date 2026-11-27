#!/usr/bin/env python3
"""model_io.py (POD-SIDE): load Gemma 4 text-only BF16, verify manifest, map layers.

Ported and adapted from:
  ../scale-invariance/scripts/interp/model_io.py @ 6b04994
  sha256: 9feb60054727c06f7394905d49fd70a196023e22eb7c4020f48df727c11e9742
"""

from __future__ import annotations

import hashlib
import os

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

EXPECTED_MODEL_TYPES = ("gemma4_unified", "gemma4", "qwen3", "qwen2")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def recheck_manifest(
    model_dir: str,
    manifest_tsv: str,
    only: tuple[str, ...] = ("config.json", "tokenizer_config.json", "chat_template.jinja", "tokenizer.json"),
) -> list[tuple[str, str]]:
    want: dict[str, tuple[int, str]] = {}
    with open(manifest_tsv, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[0] and not parts[0].startswith("#"):
                want[parts[0]] = (int(parts[1]), parts[2])
    checked = []
    for rel in only:
        if rel not in want:
            if rel == "chat_template.jinja":
                continue
            raise AssertionError(f"manifest has no entry for {rel}")
        size, sha = want[rel]
        full = os.path.join(model_dir, rel)
        assert os.path.getsize(full) == size, f"{rel}: size mismatch"
        got = sha256_file(full)
        assert got == sha, f"{rel}: sha256 mismatch"
        checked.append((rel, got))
    return checked


def load_config(model_dir: str):
    cfg = AutoConfig.from_pretrained(model_dir)
    assert cfg.model_type in EXPECTED_MODEL_TYPES, f"Unexpected model_type {cfg.model_type!r}"
    text_cfg = getattr(cfg, "text_config", cfg)
    assert text_cfg is not None, "config has no text_config"
    return cfg, text_cfg


def _model_class(cfg):
    for arch in (getattr(cfg, "architectures", None) or []):
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls, arch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM, "AutoModelForCausalLM"


def text_decoder(model, n_layers: int | None = None):
    m = getattr(model, "model", model)
    lm = getattr(m, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return lm
    for name, mod in model.named_modules():
        if (
            name.endswith("layers")
            and isinstance(mod, torch.nn.ModuleList)
            and (n_layers is None or len(mod) == n_layers)
            and "vision" not in name
            and "audio" not in name
        ):
            return model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    raise AttributeError("could not locate the text decoder")


def decoder_layers(model, n_layers: int | None = None):
    layers = text_decoder(model, n_layers).layers
    assert n_layers is None or len(layers) == n_layers, f"found {len(layers)} layers, expected {n_layers}"
    return layers


def load_text_only(model_dir: str, dtype=torch.bfloat16):
    cfg, text_cfg = load_config(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    cls, cls_name = _model_class(cfg)
    device = os.environ.get("CA_INTERP_DEVICE", "cuda")
    model = cls.from_pretrained(model_dir, device_map=device, dtype=dtype)
    model.eval()
    torch.set_grad_enabled(False)
    n_layers = int(text_cfg.num_hidden_layers)
    layers = decoder_layers(model, n_layers)
    info = {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "model_class": cls_name,
        "model_type": cfg.model_type,
        "num_hidden_layers": n_layers,
        "hidden_size": int(text_cfg.hidden_size),
        "vocab_size": int(text_cfg.vocab_size),
        "num_layers_found": len(layers),
        "final_logit_softcapping": getattr(text_cfg, "final_logit_softcapping", None),
        "dtype": str(dtype),
        "device": str(next(model.parameters()).device),
    }
    return model, tok, info
