# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Transformer block implementation with pluggable attention.

Provides a complete transformer block that can use different attention implementations
through the plugin system.
"""

import torch
import torch.nn as nn
from typing import Optional, Type, Union
from einops import rearrange

from ..attention.base_attention import BaseAttention, BaseCrossAttention
from ..attention.flash_attention import FlashAttentionPlugin, FlashCrossAttentionPlugin
from ..attention.sdpa_attention import SDPAttentionPlugin, SDPCrossAttentionPlugin
from ..attention.vanilla_attention import VanillaAttentionPlugin, VanillaCrossAttentionPlugin
from .qk_norm import RMSNorm, QKNorm
from .feedforward import FeedForward, GatedFeedForward
from .layer_norm import LayerNorm


class TransformerBlock(nn.Module):
    """
    Complete transformer block with pluggable attention.
    
    Structure:
        x = x + self_attn(norm(x))
        x = x + cross_attn(norm(x), context)  [optional]
        x = x + ffn(norm(x))
    
    Supports different attention implementations via plugin system.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: Optional[int] = None,
        dropout: float = 0.0,
        attention_type: str = 'flash',
        qk_norm: bool = True,
        use_cross_attn: bool = False,
        use_gated_ffn: bool = False,
        eps: float = 1e-6,
    ):
        """
        Initialize transformer block.
        
        Args:
            dim: Hidden dimension
            num_heads: Number of attention heads
            ffn_dim: FFN hidden dimension (defaults to 4*dim)
            dropout: Dropout probability
            attention_type: Type of attention ('flash', 'sdpa', 'vanilla')
            qk_norm: Whether to apply QK normalization
            use_cross_attn: Whether to include cross-attention
            use_gated_ffn: Whether to use gated FFN (SwiGLU-style)
            eps: Epsilon for normalization layers
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_cross_attn = use_cross_attn
        self.attention_type = attention_type
        
        # Layer norms
        self.norm1 = RMSNorm(dim, eps=eps)
        if use_cross_attn:
            self.norm2 = RMSNorm(dim, eps=eps)
            self.norm3 = RMSNorm(dim, eps=eps)
        else:
            self.norm2 = RMSNorm(dim, eps=eps)
        
        # QKV projections for self-attention
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        
        # QK normalization
        if qk_norm:
            self.qk_norm = QKNorm(dim, num_heads, eps=eps, norm_type='rms')
        else:
            self.qk_norm = None
        
        # Self-attention plugin
        self.self_attn = self._create_attention_plugin(attention_type, dim, num_heads, dropout, qk_norm, eps)
        
        # Cross-attention (if enabled)
        if use_cross_attn:
            self.cross_q_proj = nn.Linear(dim, dim, bias=False)
            self.cross_k_proj = nn.Linear(dim, dim, bias=False)
            self.cross_v_proj = nn.Linear(dim, dim, bias=False)
            self.cross_o_proj = nn.Linear(dim, dim, bias=False)
            
            if qk_norm:
                self.cross_qk_norm = QKNorm(dim, num_heads, eps=eps, norm_type='rms')
            else:
                self.cross_qk_norm = None
            
            self.cross_attn = self._create_cross_attention_plugin(
                attention_type, dim, num_heads, dropout, qk_norm, eps
            )
        
        # Feedforward network
        if use_gated_ffn:
            self.ffn = GatedFeedForward(dim, ffn_dim, dropout=dropout)
        else:
            self.ffn = FeedForward(dim, ffn_dim, dropout=dropout)
    
    def _create_attention_plugin(
        self,
        attention_type: str,
        dim: int,
        num_heads: int,
        dropout: float,
        qk_norm: bool,
        eps: float,
    ) -> BaseAttention:
        """Create self-attention plugin based on type."""
        if attention_type == 'flash':
            return FlashAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        elif attention_type == 'sdpa':
            return SDPAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        elif attention_type == 'vanilla':
            return VanillaAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    
    def _create_cross_attention_plugin(
        self,
        attention_type: str,
        dim: int,
        num_heads: int,
        dropout: float,
        qk_norm: bool,
        eps: float,
    ) -> BaseCrossAttention:
        """Create cross-attention plugin based on type."""
        if attention_type == 'flash':
            return FlashCrossAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        elif attention_type == 'sdpa':
            return SDPCrossAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        elif attention_type == 'vanilla':
            return VanillaCrossAttentionPlugin(dim, num_heads, dropout, qk_norm=qk_norm, eps=eps)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        context_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply transformer block.
        
        Args:
            x: Input tensor [B, L, dim]
            context: Optional context for cross-attention [B, L_ctx, dim]
            seq_lens: Optional sequence lengths [B]
            context_lens: Optional context lengths [B]
            
        Returns:
            Output tensor [B, L, dim]
        """
        # Self-attention
        x = x + self._self_attention(x, seq_lens)
        
        # Cross-attention (if enabled and context provided)
        if self.use_cross_attn and context is not None:
            x = x + self._cross_attention(x, context, context_lens)
        
        # Feedforward
        x = x + self._feedforward(x)
        
        return x
    
    def _self_attention(
        self,
        x: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply self-attention with residual."""
        # Normalize
        x_norm = self.norm1(x)
        
        # Project to Q, K, V
        q = self.q_proj(x_norm)
        k = self.k_proj(x_norm)
        v = self.v_proj(x_norm)
        
        # Reshape to [B, L, num_heads, head_dim]
        b, l, _ = q.shape
        q = rearrange(q, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        k = rearrange(k, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        v = rearrange(v, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        
        # Apply QK normalization if enabled
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        
        # Apply attention
        out = self.self_attn(q, k, v, q_lens=seq_lens, k_lens=seq_lens)
        
        # Reshape and project output
        out = rearrange(out, 'b l n d -> b l (n d)')
        out = self.o_proj(out)
        
        return out
    
    def _cross_attention(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply cross-attention with residual."""
        # Normalize
        x_norm = self.norm2(x)
        
        # Project query from x, key/value from context
        q = self.cross_q_proj(x_norm)
        k = self.cross_k_proj(context)
        v = self.cross_v_proj(context)
        
        # Reshape to [B, L, num_heads, head_dim]
        q = rearrange(q, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        k = rearrange(k, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        v = rearrange(v, 'b l (n d) -> b l n d', n=self.num_heads, d=self.head_dim)
        
        # Apply QK normalization if enabled
        if self.cross_qk_norm is not None:
            q, k = self.cross_qk_norm(q, k)
        
        # Apply attention
        out = self.cross_attn(q, k, v, k_lens=context_lens)
        
        # Reshape and project output
        out = rearrange(out, 'b l n d -> b l (n d)')
        out = self.cross_o_proj(out)
        
        return out
    
    def _feedforward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply feedforward network with residual."""
        # Use norm3 if cross-attn exists, otherwise norm2
        norm = self.norm3 if self.use_cross_attn else self.norm2
        return self.ffn(norm(x))
    
    def extra_repr(self) -> str:
        return (
            f'dim={self.dim}, num_heads={self.num_heads}, '
            f'attention_type={self.attention_type}, '
            f'use_cross_attn={self.use_cross_attn}'
        )
