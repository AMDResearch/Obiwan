# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
DiT-specific attention modules for common use.

Provides self-attention and cross-attention implementations optimized for
Diffusion Transformers (DiT) with support for:
- RoPE (Rotary Position Embedding) for self-attention
- Pluggable attention backends (Flash, SDPA, Vanilla)
- QK normalization
- Optional window attention

These modules can be reused across different DiT architectures.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from holocron.modules.transformer.qk_norm import RMSNorm
from holocron.modules.attention import (
    FlashAttentionPlugin, FlashCrossAttentionPlugin,
    SDPAttentionPlugin, SDPCrossAttentionPlugin,
    VanillaAttentionPlugin, VanillaCrossAttentionPlugin,
)
from holocron.modules.positional.rope import rope_apply


class DiTSelfAttention(nn.Module):
    """
    Self-attention module for Diffusion Transformers with RoPE support.
    
    Features:
    - Pluggable attention backends (Flash/SDPA/Vanilla)
    - RoPE (Rotary Position Embedding) for video/3D inputs
    - QK normalization for training stability
    - Optional window attention
    
    Compatible with WAN DiT, OpenSora, and similar architectures.
    """
    
    def __init__(
        self, 
        dim: int, 
        num_heads: int = 12, 
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
        attention_type: str = 'sdpa',
    ):
        """
        Initialize DiT self-attention module.
        
        Args:
            dim: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            window_size: Window size for local attention (-1 for global)
            qk_norm: Whether to apply QK normalization
            eps: Epsilon for normalization
            attention_type: Backend type ('flash', 'sdpa', 'vanilla')
        """
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.scale = self.head_dim ** -0.5
        self.attention_type = attention_type

        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"

        # QKV projections - using checkpoint-compatible naming: q, k, v, o
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        
        # QK normalization using common RMSNorm
        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        
        # Attention plugin
        if attention_type == 'flash':
            self.attn_plugin = FlashAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        elif attention_type == 'sdpa':
            self.attn_plugin = SDPAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        elif attention_type == 'vanilla':
            self.attn_plugin = VanillaAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        else:
            raise ValueError(
                f"Unknown attention_type: '{attention_type}'. "
                f"Must be one of: 'flash', 'sdpa', 'vanilla'"
            )
    
    def forward(
        self,
        x: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with RoPE application.
        
        Args:
            x: Input tensor [B, L, C]
            seq_lens: Sequence lengths [B]
            grid_sizes: Grid dimensions [B, 3] (F, H, W) for RoPE
            freqs: RoPE frequency tensor
            
        Returns:
            Output tensor [B, L, C]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # Project to Q, K, V
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        
        # Apply RoPE (Rotary Position Embedding)
        q_rope = rope_apply(q, grid_sizes, freqs)
        k_rope = rope_apply(k, grid_sizes, freqs)
        
        # Apply attention using plugin
        x = self.attn_plugin(q=q_rope, k=k_rope, v=v, k_lens=seq_lens)

        # Output projection
        x = x.flatten(2)
        x = self.o(x)
        return x


class DiTCrossAttention(DiTSelfAttention):
    """
    Cross-attention module for Diffusion Transformers.
    
    Inherits from DiTSelfAttention but modifies forward pass to:
    - Take queries from x and keys/values from context
    - Skip RoPE application (positional encoding not needed for cross-attention)
    
    Used for text-to-video conditioning in DiT models.
    """
    
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens: torch.Tensor
    ) -> torch.Tensor:
        """
        Cross-attention forward pass.
        
        Args:
            x: Query tensor [B, L1, C]
            context: Context tensor (e.g., text embeddings) [B, L2, C]
            context_lens: Context lengths [B]
            
        Returns:
            Output tensor [B, L1, C]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # Project Q from x, K/V from context
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        # Apply attention (no RoPE for cross-attention)
        x = self.attn_plugin(q=q, k=k, v=v, k_lens=context_lens)

        # Output projection
        x = x.flatten(2)
        x = self.o(x)
        return x


class DiTI2VCrossAttention(nn.Module):
    """
    Cross-attention with a second K/V stream for image tokens (Wan I2V).

    Text stream: K/V from ``context`` via ``k`` / ``v`` (same as DiTCrossAttention).
    Image stream: K/V from ``context_image`` via ``k_img`` / ``v_img`` and ``norm_k_img``,
    matching native Wan hub keys (``WanI2VCrossAttention`` in Wan-Video/Wan2.1).

    Both attentions use the same Q from ``x``; outputs are summed before ``o``.
    ``added_kv_proj_dim`` is the channel width of image tokens after ``img_emb`` (typically ``dim``).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        added_kv_proj_dim: int = 5120,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
        attention_type: str = "sdpa",
    ):
        super().__init__()
        self.dim = dim
        self.added_kv_proj_dim = added_kv_proj_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.attention_type = attention_type

        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.k_img = nn.Linear(added_kv_proj_dim, dim)
        self.v_img = nn.Linear(added_kv_proj_dim, dim)
        self.o = nn.Linear(dim, dim)

        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k_img = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        if attention_type == "flash":
            self.attn_plugin = FlashAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        elif attention_type == "sdpa":
            self.attn_plugin = SDPAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        elif attention_type == "vanilla":
            self.attn_plugin = VanillaAttentionPlugin(dim, num_heads, dropout, window_size, qk_norm, eps)
        else:
            raise ValueError(
                f"Unknown attention_type: '{attention_type}'. Must be one of: 'flash', 'sdpa', 'vanilla'"
            )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens: Optional[torch.Tensor],
        context_image: torch.Tensor,
        context_image_lens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, n, d = x.size(0), self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k_t = self.norm_k(self.k(context)).view(b, -1, n, d)
        v_t = self.v(context).view(b, -1, n, d)
        k_i = self.norm_k_img(self.k_img(context_image)).view(b, -1, n, d)
        v_i = self.v_img(context_image).view(b, -1, n, d)

        y_t = self.attn_plugin(q=q, k=k_t, v=v_t, k_lens=context_lens)
        y_i = self.attn_plugin(q=q, k=k_i, v=v_i, k_lens=context_image_lens)
        y = y_t + y_i

        y = y.flatten(2)
        y = self.o(y)
        return y


def create_dit_attention(
    attention_layer_type: str,
    dim: int,
    num_heads: int = 12,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    qk_norm: bool = True,
    eps: float = 1e-6,
    attention_type: str = 'sdpa',
) -> nn.Module:
    """
    Factory function to create DiT attention modules.
    
    Args:
        attention_layer_type: Type of attention layer
            - 'self': Self-attention with RoPE
            - 'cross': Cross-attention without RoPE
        dim: Model dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        window_size: Window size for local attention
        qk_norm: Whether to apply QK normalization
        eps: Epsilon for normalization
        attention_type: Backend type ('flash', 'sdpa', 'vanilla')
        
    Returns:
        DiTSelfAttention or DiTCrossAttention instance
        
    Raises:
        ValueError: If attention_layer_type is not recognized
    """
    if attention_layer_type == 'self':
        return DiTSelfAttention(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            window_size=window_size,
            qk_norm=qk_norm,
            eps=eps,
            attention_type=attention_type
        )
    elif attention_layer_type == 'cross':
        return DiTCrossAttention(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            window_size=window_size,
            qk_norm=qk_norm,
            eps=eps,
            attention_type=attention_type
        )
    else:
        raise ValueError(
            f"Unknown attention_layer_type: '{attention_layer_type}'. "
            f"Must be one of: 'self', 'cross'"
        )
