# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 DiT transformer block and output head (per-token AdaLN-Zero).

Used by :class:`kenobi.models.wan22.dit.backbone.Wan22DiTBackbone` and reserved
for future Wan2.2 variants (e.g. A14B MoE experts).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.amp as amp
import torch.nn as nn

from holocron.modules.transformer.wan22.attention import (
    Wan22CrossAttention,
    Wan22SelfAttention,
)


class Wan22AttentionBlock(nn.Module):
    """One Wan2.2 DiT transformer block.

    - ``norm1`` and ``norm2`` are affine-free ``LayerNorm(elementwise_affine=False)``
      (no keys), matching the reference's ``WanLayerNorm``.
    - ``norm3`` is ``LayerNorm(elementwise_affine=True)`` when
      ``cross_attn_norm=True`` (Wan2.2 default).
    - ``modulation`` is a ``[1, 6, dim]`` parameter; per-token modulation is
      applied via ``(modulation.unsqueeze(0) + e0).chunk(6, dim=2)`` with
      ``e0 ∈ [B, seq_len, 6, dim]``.
    """

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
        attention_type: str = "sdpa",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.eps = eps

        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = Wan22SelfAttention(
            dim, num_heads, window_size, qk_norm, eps, attention_type, dropout
        )
        self.norm3 = (
            nn.LayerNorm(dim, eps=eps, elementwise_affine=True)
            if cross_attn_norm
            else nn.Identity()
        )
        self.cross_attn = Wan22CrossAttention(
            dim, num_heads, (-1, -1), qk_norm, eps, attention_type, dropout
        )
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.Tensor,
        context_lens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Per-token-modulated forward.

        Args:
            x: ``[B, L, dim]`` token features.
            e: ``[B, L, 6, dim]`` per-token modulation tensor (fp32).
        """
        assert e.dtype == torch.float32, "Per-token modulation must be fp32 for parity"

        dev_type = "cuda" if x.is_cuda else "cpu"
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            mod = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            m.squeeze(2) for m in mod
        )

        y = self.self_attn(
            self.norm1(x).float() * (1 + scale_msa) + shift_msa,
            seq_lens,
            grid_sizes,
            freqs,
        )
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            x = x + y * gate_msa

        x = x + self.cross_attn(self.norm3(x), context, context_lens)

        y = self.ffn(
            self.norm2(x).float() * (1 + scale_mlp) + shift_mlp,
        )
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            x = x + y * gate_mlp

        return x


class Wan22Head(nn.Module):
    """Final projection head with ``[1, 2, dim]`` per-token modulation.

    Keys: ``norm.*`` (none; affine=False), ``head.{weight,bias}``, ``modulation``.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        patch_size: Tuple[int, int, int],
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size

        out_dim_total = math.prod(patch_size) * out_dim
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim_total)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """Args:
        x: ``[B, L, dim]`` features.
        e: ``[B, L, dim]`` per-token time embedding.
        """
        assert e.dtype == torch.float32

        dev_type = "cuda" if x.is_cuda else "cpu"
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            mod = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            shift, scale = mod[0].squeeze(2), mod[1].squeeze(2)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


__all__ = [
    "Wan22AttentionBlock",
    "Wan22Head",
]
