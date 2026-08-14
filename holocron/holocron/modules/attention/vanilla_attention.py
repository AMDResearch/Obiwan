# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Vanilla Attention plugin implementation.

Standard attention implementation using explicit QK^T computation.
Useful for debugging and as a reference implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .base_attention import BaseAttention, BaseCrossAttention


class VanillaAttentionPlugin(BaseAttention):
    """
    Vanilla (standard) attention implementation.
    
    Implements attention as: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    This is the classic attention mechanism from "Attention is All You Need".
    Useful for debugging and when other implementations are not available.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
    ):
        """
        Initialize Vanilla Attention plugin.
        
        Args:
            dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            window_size: Window size (not used, kept for interface compatibility)
            qk_norm: Whether to apply QK normalization
            eps: Epsilon for numerical stability
        """
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: Optional[torch.Tensor] = None,
        k_lens: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Apply vanilla attention.
        
        Args:
            q: Query tensor [B, Lq, num_heads, head_dim]
            k: Key tensor [B, Lk, num_heads, head_dim]
            v: Value tensor [B, Lk, num_heads, head_dim]
            q_lens: Optional query lengths [B] (not used)
            k_lens: Optional key/value lengths [B] (not used)
            causal: Whether to apply causal masking
            
        Returns:
            Output tensor [B, Lq, num_heads, head_dim]
        """
        b, lq, num_heads, head_dim = q.shape
        lk = k.size(1)
        
        # Store original dtype
        out_dtype = q.dtype
        
        # Transpose to [B, num_heads, L, head_dim] for easier computation
        q = q.transpose(1, 2)  # [B, num_heads, Lq, head_dim]
        k = k.transpose(1, 2)  # [B, num_heads, Lk, head_dim]
        v = v.transpose(1, 2)  # [B, num_heads, Lk, head_dim]
        
        # Compute attention scores: QK^T / sqrt(d_k)
        # [B, num_heads, Lq, head_dim] @ [B, num_heads, head_dim, Lk]
        # -> [B, num_heads, Lq, Lk]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask if needed
        if causal:
            # Create causal mask: upper triangular matrix of -inf
            causal_mask = torch.triu(
                torch.full((lq, lk), float('-inf'), device=q.device, dtype=q.dtype),
                diagonal=1
            )
            scores = scores + causal_mask
        
        # Apply softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply dropout
        attn_weights = self.dropout_layer(attn_weights)
        
        # Apply attention weights to values
        # [B, num_heads, Lq, Lk] @ [B, num_heads, Lk, head_dim]
        # -> [B, num_heads, Lq, head_dim]
        x = torch.matmul(attn_weights, v)
        
        # Transpose back to [B, Lq, num_heads, head_dim]
        x = x.transpose(1, 2).contiguous()
        
        return x.type(out_dtype)


class VanillaCrossAttentionPlugin(BaseCrossAttention):
    """
    Vanilla Cross-Attention plugin.
    
    Similar to VanillaAttentionPlugin but specialized for cross-attention.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
    ):
        """Initialize Vanilla Cross-Attention plugin."""
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: Optional[torch.Tensor] = None,
        k_lens: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Apply vanilla cross-attention.
        
        Cross-attention typically doesn't use causal masking.
        """
        # Reuse the VanillaAttentionPlugin implementation
        vanilla_plugin = VanillaAttentionPlugin(
            self.dim, self.num_heads, self.dropout, self.window_size,
            self.qk_norm, self.eps
        )
        vanilla_plugin.dropout_layer = self.dropout_layer
        return vanilla_plugin.forward(q, k, v, q_lens, k_lens, causal)
