# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
SDPA (Scaled Dot-Product Attention) plugin implementation.

Uses PyTorch's native scaled_dot_product_attention which automatically
selects the best available kernel (Flash Attention, Memory Efficient, or Math).
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from .base_attention import BaseAttention, BaseCrossAttention


class SDPAttentionPlugin(BaseAttention):
    """
    SDPA (Scaled Dot-Product Attention) plugin.
    
    Uses PyTorch's torch.nn.functional.scaled_dot_product_attention which
    automatically selects the most efficient implementation available on the
    current hardware (Flash Attention, Memory Efficient Attention, or Math).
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
        Initialize SDPA plugin.
        
        Args:
            dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            window_size: Window size (not used by SDPA, kept for interface compatibility)
            qk_norm: Whether to apply QK normalization
            eps: Epsilon for numerical stability
        """
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        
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
        Apply SDPA attention.
        
        Args:
            q: Query tensor [B, Lq, num_heads, head_dim]
            k: Key tensor [B, Lk, num_heads, head_dim]
            v: Value tensor [B, Lk, num_heads, head_dim]
            q_lens: Optional query lengths [B] (not used by SDPA)
            k_lens: Optional key/value lengths [B] (not used by SDPA)
            causal: Whether to apply causal masking
            
        Returns:
            Output tensor [B, Lq, num_heads, head_dim]
        """
        # Store original dtype
        out_dtype = q.dtype
        
        # Transpose to [B, num_heads, L, head_dim] format expected by SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Apply scaled dot-product attention
        # PyTorch will automatically select the best kernel
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        
        # Transpose back to [B, L, num_heads, head_dim]
        x = x.transpose(1, 2).contiguous()
        
        return x.type(out_dtype)


class SDPCrossAttentionPlugin(BaseCrossAttention):
    """
    SDPA Cross-Attention plugin.
    
    Similar to SDPAttentionPlugin but specialized for cross-attention.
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
        """Initialize SDPA Cross-Attention plugin."""
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        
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
        Apply SDPA cross-attention.
        
        Cross-attention typically doesn't use causal masking.
        """
        # Reuse the SDPAttentionPlugin implementation
        sdp_plugin = SDPAttentionPlugin(
            self.dim, self.num_heads, self.dropout, self.window_size,
            self.qk_norm, self.eps
        )
        return sdp_plugin.forward(q, k, v, q_lens, k_lens, causal)
