# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
QK Normalization layers for transformer attention.

Provides RMSNorm and other normalization techniques applied to queries and keys
before attention computation, which can improve training stability.
"""

import torch
import torch.nn as nn
from einops import rearrange


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    RMSNorm is a simplification of LayerNorm that normalizes using only the
    root mean square (RMS) without centering (no mean subtraction).
    
    From "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
    """
    
    def __init__(self, dim: int, eps: float = 1e-5, elementwise_affine: bool = True):
        """
        Initialize RMSNorm.
        
        Args:
            dim: Hidden dimension to normalize
            eps: Epsilon for numerical stability
            elementwise_affine: Whether to learn affine parameters (scale)
        """
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.elementwise_affine = elementwise_affine
        
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMSNorm.
        
        Args:
            x: Input tensor [..., dim]
            
        Returns:
            Normalized tensor [..., dim]
        """
        # Store original dtype
        out_dtype = x.dtype
        
        # Normalize in float32 for numerical stability
        x = x.float()
        
        # Compute RMS: sqrt(mean(x^2) + eps)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        
        # Normalize
        x = x * rms
        
        # Apply learnable scale if enabled
        if self.elementwise_affine:
            x = x * self.weight
        
        return x.type(out_dtype)
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'


class QKNorm(nn.Module):
    """
    Query-Key Normalization wrapper.
    
    Applies normalization to queries and keys before attention computation.
    This can improve training stability and performance in large models.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        norm_type: str = 'rms',
    ):
        """
        Initialize QKNorm.
        
        Args:
            dim: Total hidden dimension
            num_heads: Number of attention heads
            eps: Epsilon for numerical stability
            norm_type: Type of normalization ('rms' or 'layer')
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.norm_type = norm_type
        
        # Create normalization layers for queries and keys
        if norm_type == 'rms':
            self.norm_q = RMSNorm(dim, eps=eps)
            self.norm_k = RMSNorm(dim, eps=eps)
        elif norm_type == 'layer':
            self.norm_q = nn.LayerNorm(dim, eps=eps)
            self.norm_k = nn.LayerNorm(dim, eps=eps)
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}. Expected 'rms' or 'layer'")
    
    def forward(self, q: torch.Tensor, k: torch.Tensor):
        """
        Apply normalization to queries and keys.
        
        Args:
            q: Query tensor [B, L, dim] or [B, L, num_heads, head_dim]
            k: Key tensor [B, L, dim] or [B, L, num_heads, head_dim]
            
        Returns:
            Tuple of (normalized_q, normalized_k)
        """
        # Handle both flat and head-separated inputs
        if q.dim() == 4:
            # [B, L, num_heads, head_dim] -> [B, L, dim]
            b, l, n, d = q.shape
            q_flat = rearrange(q, 'b l n d -> b l (n d)')
            k_flat = rearrange(k, 'b l n d -> b l (n d)')
            
            # Normalize
            q_norm = self.norm_q(q_flat)
            k_norm = self.norm_k(k_flat)
            
            # Reshape back
            q_norm = rearrange(q_norm, 'b l (n d) -> b l n d', n=n, d=d)
            k_norm = rearrange(k_norm, 'b l (n d) -> b l n d', n=n, d=d)
        else:
            # [B, L, dim] -> normalize directly
            q_norm = self.norm_q(q)
            k_norm = self.norm_k(k)
        
        return q_norm, k_norm
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, num_heads={self.num_heads}, norm_type={self.norm_type}'
