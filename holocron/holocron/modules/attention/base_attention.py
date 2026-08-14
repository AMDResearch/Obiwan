# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Base classes for attention plugins.

Provides abstract interfaces for self-attention and cross-attention mechanisms.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Optional, Tuple


class BaseAttention(ABC, nn.Module):
    """
    Abstract base class for self-attention plugins.
    
    All attention plugins must implement the forward method with this signature.
    This allows for easy swapping between different attention implementations
    (Flash Attention, SDPA, Vanilla, etc.) without changing the model code.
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
        Initialize base attention.
        
        Args:
            dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            window_size: Window size for local attention (if supported)
            qk_norm: Whether to apply QK normalization
            eps: Epsilon for numerical stability
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.scale = self.head_dim ** -0.5
        
    @abstractmethod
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
        Apply attention mechanism.
        
        Args:
            q: Query tensor [B, Lq, num_heads, head_dim]
            k: Key tensor [B, Lk, num_heads, head_dim]
            v: Value tensor [B, Lk, num_heads, head_dim]
            q_lens: Optional query lengths [B]
            k_lens: Optional key/value lengths [B]
            causal: Whether to apply causal masking
            
        Returns:
            Output tensor [B, Lq, num_heads, head_dim]
        """
        pass


class BaseCrossAttention(BaseAttention):
    """
    Abstract base class for cross-attention plugins.
    
    Cross-attention is similar to self-attention but queries come from one
    sequence and keys/values come from another (e.g., text conditioning).
    """
    
    @abstractmethod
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
        Apply cross-attention mechanism.
        
        Args:
            q: Query tensor from target sequence [B, Lq, num_heads, head_dim]
            k: Key tensor from source sequence [B, Lk, num_heads, head_dim]
            v: Value tensor from source sequence [B, Lk, num_heads, head_dim]
            q_lens: Optional query lengths [B]
            k_lens: Optional key/value lengths [B]
            causal: Whether to apply causal masking (usually False for cross-attn)
            
        Returns:
            Output tensor [B, Lq, num_heads, head_dim]
        """
        pass
