# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 DiT attention modules (checkpoint-aligned).

Self- and cross-attention for Wan2.2 use nested attention plugins so Hub
checkpoints map to ``blocks.N.self_attn.*`` / ``cross_attn.*`` without
``attn_plugin.*`` keys. Math matches
:class:`holocron.modules.transformer.dit_attention.DiTSelfAttention`; only
the module tree differs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from holocron.modules.attention import (
    FlashAttentionPlugin,
    SDPAttentionPlugin,
    VanillaAttentionPlugin,
)
from holocron.modules.positional.rope import rope_apply
from holocron.modules.transformer.qk_norm import RMSNorm


def build_wan22_attention_plugin(
    attention_type: str,
    dim: int,
    num_heads: int,
    dropout: float,
    window_size: Tuple[int, int],
    qk_norm: bool,
    eps: float,
) -> nn.Module:
    """Construct a flash / SDPA / vanilla attention plugin for Wan2.2 DiT."""
    if attention_type == "flash":
        return FlashAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
    if attention_type == "sdpa":
        return SDPAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
    if attention_type == "vanilla":
        return VanillaAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
    raise ValueError(
        f"Unknown attention_type {attention_type!r}; expected one of flash|sdpa|vanilla"
    )


class Wan22SelfAttention(nn.Module):
    """Self-attention with RoPE (keys: ``q.k.v.o.norm_q.norm_k``).

    Does not wrap :class:`holocron.modules.transformer.dit_attention.DiTSelfAttention`
    because we want the attention plugin nested under this module (not as a
    sibling ``attn_plugin`` attribute) — the checkpoint has no ``attn_plugin.*``
    keys. The module math is otherwise identical.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
        attention_type: str = "sdpa",
        dropout: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.attention_type = attention_type

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self._attn = build_wan22_attention_plugin(
            attention_type, dim, num_heads, dropout, window_size, qk_norm, eps
        )

    def forward(
        self,
        x: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
    ) -> torch.Tensor:
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        q = rope_apply(q, grid_sizes, freqs)
        k = rope_apply(k, grid_sizes, freqs)

        x = self._attn(q=q, k=k, v=v, k_lens=seq_lens)
        x = x.flatten(2)
        x = self.o(x)
        return x


class Wan22CrossAttention(Wan22SelfAttention):
    """Cross-attention variant (queries from ``x``, K/V from ``context``). No RoPE."""

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        x = self._attn(q=q, k=k, v=v, k_lens=context_lens)
        x = x.flatten(2)
        x = self.o(x)
        return x


__all__ = [
    "build_wan22_attention_plugin",
    "Wan22SelfAttention",
    "Wan22CrossAttention",
]
