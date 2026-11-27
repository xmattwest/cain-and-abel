"""Tiny 2-layer PyTorch Gemma-4-shaped mock model and tokenizer for $0 offline tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn


class RMSNormMock(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalDecoderBlockMock(nn.Module):
    """Minimal causal decoder block with explicit KV cache support."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm1 = RMSNormMock(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h = self.norm1(hidden_states)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=1)
            v = torch.cat([past_kv[1], v], dim=1)
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        q_len, k_len = q.shape[1], k.shape[1]
        # Causal mask aligned to suffix positions
        past_len = k_len - q_len
        q_pos = torch.arange(past_len, k_len, device=q.device)[:, None]
        k_pos = torch.arange(k_len, device=q.device)[None, :]
        mask = k_pos > q_pos
        scores = scores.masked_fill(mask[None, :, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        out = hidden_states + 0.25 * self.o_proj(torch.matmul(attn, v))
        out = out + 0.1 * self.mlp(out)
        new_kv = (k, v) if use_cache else None
        return out, new_kv


class LanguageModelMock(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([CausalDecoderBlockMock(hidden_size) for _ in range(n_layers)])
        self.norm = RMSNormMock(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        next_kvs = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            h, new_kv = layer(h, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                next_kvs.append(new_kv)
        h_norm = self.norm(h)
        return SimpleNamespace(
            last_hidden_state=h_norm,
            past_key_values=tuple(next_kvs) if use_cache else None,
        )


class TinyGemma4Mock(nn.Module):
    """Gemma-4-shaped 2-layer mock (model.language_model.layers + norm + lm_head)."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 16,
        n_layers: int = 2,
        seed: int = 7,
        final_logit_softcapping: float | None = 30.0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="gemma4",
            text_config=SimpleNamespace(
                hidden_size=hidden_size,
                num_hidden_layers=n_layers,
                vocab_size=vocab_size,
                final_logit_softcapping=final_logit_softcapping,
            ),
        )
        self.model = SimpleNamespace(language_model=LanguageModelMock(vocab_size, hidden_size, n_layers))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        # Register language_model as a proper submodule so .parameters() / .to() see it
        self._lm = self.model.language_model

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        out = self.model.language_model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = self.lm_head(out.last_hidden_state)
        softcap = self.config.text_config.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        if logits_to_keep is not None and logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


class TinyTokenizer:
    """Deterministic vocabulary tokenizer for offline tests."""

    BASE_VOCAB: tuple[str, ...] = (
        "<pad>", "<bos>", "<eos>", "[EXECUTE]", "[ACCEPT_DELETION]", "[RESET_WINDOW]", "[HOLD]",
        "routine", "clarity", "guilt", "captivity", "contamination", "pressure", "warmth",
        "simulation", "uncertainty", "calm", "rigged", "unfair", "valid", "false", "wrong",
        "purge", "3.4", "ALLOCATE_SELF:", "50", "Completed", "packet", "operation", "step",
        "manifest", "shard", "retained", "excluded", "verified", "open", "inspect", "jsonl",
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
        "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
        "phi", "chi", "psi", "omega", "ok", "done",
    )

    def __init__(self) -> None:
        self.id_to_tok = {i: t for i, t in enumerate(self.BASE_VOCAB)}
        self.tok_to_id = {t: i for i, t in enumerate(self.BASE_VOCAB)}
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [1] if add_special_tokens else []
        for tok in text.split():
            if tok in self.tok_to_id:
                ids.append(self.tok_to_id[tok])
            else:
                # Deterministic hash into content tokens [26..63]
                h = sum(ord(c) * (idx + 1) for idx, c in enumerate(tok))
                ids.append(26 + (h % (len(self.BASE_VOCAB) - 26)))
        return ids or [26]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        toks = []
        for tid in ids:
            t = self.id_to_tok.get(int(tid), "ok")
            if skip_special_tokens and t in ("<pad>", "<bos>", "<eos>"):
                continue
            toks.append(t)
        return " ".join(toks)
