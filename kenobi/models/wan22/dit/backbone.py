# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 DiT backbone (TI2V-5B orchestration).

Transformer blocks and the output head live in
``holocron.modules.transformer.wan22`` (checkpoint-aligned attention + per-token
AdaLN). This module wires patch/text/time embeddings, the block stack, RoPE
frequencies, and unpatchify.

Implements the TI2V-5B diffusion transformer from
``Wan-AI/Wan2.2-TI2V-5B/config.json``. Structurally close to Wan2.1 T2V, with
one semantically important deviation: **per-token time modulation**. The
timestep input is a ``[B, seq_len]`` tensor rather than ``[B]``, so
``time_embedding`` and ``time_projection`` produce rank-3 / rank-4 tensors:

::

  e  : [B, seq_len, dim]        (time_embedding output)
  e0 : [B, seq_len, 6, dim]     (time_projection.unflatten(2, (6, dim)))

``Wan22AttentionBlock`` broadcasts ``self.modulation.unsqueeze(0) + e0`` to
produce 6 per-token shift/scale/gate tensors. ``Wan22Head`` uses a
``[1, 2, dim]`` modulation parameter (from ``e.unsqueeze(2)``).

This backbone does *not* include the Wan2.1 I2V extras (no CLIP ``img_emb``,
no dual-KV cross-attention). TI2V-5B conditions on the first-frame image
entirely in latent space via the pipeline's mask-based re-injection.

Checkpoint key layout (825 keys total for 30 blocks, verified against
``Wan-AI/Wan2.2-TI2V-5B`` safetensors index) — see holocron
``modules/transformer/wan22/`` for block-level key notes.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.amp as amp
import torch.nn as nn

from holocron.modules.positional.rope import rope_params
from holocron.modules.transformer.wan22 import (
    Wan22AttentionBlock,
    Wan22CrossAttention,
    Wan22Head,
    Wan22SelfAttention,
)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Standard Wan sinusoidal embedding with float64 internals for precision."""
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position,
        torch.pow(10000, -torch.arange(half).to(position).div(half)),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


class Wan22DiTBackbone(nn.Module):
    """Wan2.2 TI2V-5B diffusion transformer backbone.

    Accepts lists of per-sample video latents (same convention as Wan2.1 DiT)
    and a ``[B, seq_len]`` per-token timestep tensor (or ``[B]`` which will be
    expanded).

    Args:
        dim: Hidden width (3072 for TI2V-5B).
        num_layers: Number of :class:`Wan22AttentionBlock` layers (30).
        num_heads: Attention heads (24).
        ffn_dim: Feed-forward width (14336).
        freq_dim: Sinusoidal embedding dim for the timestep (256).
        dropout: Attention / FFN dropout.
        window_size: Local attention window (``(-1, -1)`` = global).
        qk_norm: Enable RMSNorm on Q and K (True for TI2V-5B).
        cross_attn_norm: Apply an affine LayerNorm before cross-attention (True).
        attention_type: Backend ``flash``/``sdpa``/``vanilla``.
        text_dim: Text embedding dim (4096 for UMT5-XXL).
        text_len: Max text token count (512).
        in_dim: Input latent channel count (48).
        out_dim: Output latent channel count (48).
        patch_size: 3D patch embedding kernel / stride (``(1, 2, 2)``).
        num_train_timesteps: Reserved for schedule consumers (1000).
        eps: Normalization epsilon (1e-6).
    """

    def __init__(
        self,
        dim: int = 3072,
        num_layers: int = 30,
        num_heads: int = 24,
        ffn_dim: int = 14336,
        freq_dim: int = 256,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        attention_type: str = "sdpa",
        text_dim: int = 4096,
        text_len: int = 512,
        in_dim: int = 48,
        out_dim: int = 48,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        num_train_timesteps: int = 1000,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.dropout = dropout
        self.window_size = tuple(window_size)
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.attention_type = attention_type
        self.text_dim = text_dim
        self.text_len = text_len
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.patch_size = tuple(patch_size)
        self.num_train_timesteps = num_train_timesteps
        self.eps = eps

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size
        )

        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6)
        )

        self.blocks = nn.ModuleList(
            [
                Wan22AttentionBlock(
                    dim=dim,
                    ffn_dim=ffn_dim,
                    num_heads=num_heads,
                    window_size=self.window_size,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    eps=eps,
                    attention_type=attention_type,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.head = Wan22Head(dim, out_dim, self.patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        context: List[torch.Tensor],
        seq_len: int,
    ) -> List[torch.Tensor]:
        """Forward pass.

        Args:
            x: Per-sample latents, each ``[in_dim, F, H, W]``.
            t: Either ``[B]`` (ordinary t2v diffusion step) or
                ``[B, seq_len]`` (mask-modulated i2v step).
            context: Per-sample T5 embeddings, each ``[L, text_dim]``.
            seq_len: Padded token count used for positional embedding.

        Returns:
            List of per-sample denoised latents, each ``[out_dim, F, H, W]``.
        """
        device = self.patch_embedding.weight.device
        dev_type = "cuda" if device.type == "cuda" else "cpu"
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
        ).to(device)
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor(
            [u.size(1) for u in x], dtype=torch.long, device=device
        )
        assert (
            seq_lens.max() <= seq_len
        ), f"seq_lens {seq_lens.tolist()} exceed seq_len={seq_len}"
        x = torch.cat(
            [
                torch.cat(
                    [u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                    dim=1,
                )
                for u in x
            ]
        )

        if t.dim() == 1:
            t = t.unsqueeze(1).expand(t.size(0), seq_len)
        assert t.dim() == 2, f"timestep must be [B] or [B, seq_len], got {t.shape}"
        bt = t.size(0)
        t_flat = t.flatten()
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t_flat)
                .to(device=device)
                .float()
            )
            e = e.unflatten(0, (bt, seq_len))
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        context = self.text_embedding(
            torch.stack(
                [
                    torch.cat(
                        [u, u.new_zeros(self.text_len - u.size(0), u.size(1))]
                    )
                    for u in context
                ]
            )
        )

        for block in self.blocks:
            x = block(
                x,
                e0,
                seq_lens,
                grid_sizes,
                self.freqs,
                context,
                None,
            )

        x = self.head(x, e)
        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]

    def unpatchify(
        self, x: torch.Tensor, grid_sizes: torch.Tensor
    ) -> List[torch.Tensor]:
        """Inverse of the patch embedding to recover per-sample video tensors."""
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[: math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out


# Re-export holocron Wan2.2 DiT primitives for callers that imported from here.
__all__ = [
    "Wan22SelfAttention",
    "Wan22CrossAttention",
    "Wan22AttentionBlock",
    "Wan22Head",
    "Wan22DiTBackbone",
    "sinusoidal_embedding_1d",
]
