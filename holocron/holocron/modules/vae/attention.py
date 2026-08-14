# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Attention blocks for 3D causal video VAE.

Provides spatial self-attention that operates on each temporal frame independently,
maintaining temporal causality while allowing spatial interactions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .normalization import RMSNorm


class AttentionBlock(nn.Module):
    """
    Spatial Self-Attention for Video VAE.
    
    Applies self-attention independently to each temporal frame,
    allowing spatial feature interactions while maintaining temporal structure.
    Uses single-head attention with scaled dot-product.
    
    Architecture:
        1. Normalize input (RMSNorm)
        2. Project to Q, K, V via 1x1 convolutions
        3. Apply scaled dot-product attention (per frame)
        4. Project output
        5. Residual connection
    
    Args:
        dim: Channel dimension
        
    Shape:
        - Input: (B, dim, T, H, W)
        - Output: (B, dim, T, H, W)
        
    Example:
        >>> attn = AttentionBlock(dim=256)
        >>> x = torch.randn(2, 256, 16, 32, 32)
        >>> out = attn(x)  # [2, 256, 16, 32, 32]
        
    Note:
        The attention is computed per-frame (independently for each t),
        so temporal causality is inherently maintained. This is efficient
        for video VAEs where spatial coherence is more important than
        temporal attention at the VAE level.
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
        # Normalization
        self.norm = RMSNorm(dim)
        
        # QKV projection (1x1 conv for efficiency)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        
        # Output projection
        self.proj = nn.Conv2d(dim, dim, 1)
        
        # Initialize output projection to zero for stable training
        nn.init.zeros_(self.proj.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply spatial self-attention per temporal frame.
        
        Args:
            x: Input tensor [B, C, T, H, W]
            
        Returns:
            Output tensor [B, C, T, H, W]
        """
        identity = x
        b, c, t, h, w = x.size()
        
        # Flatten temporal dimension: [B, C, T, H, W] -> [B*T, C, H, W]
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        
        # Normalize
        x = self.norm(x)
        
        # Compute Q, K, V
        # [B*T, C, H, W] -> [B*T, 3*C, H, W] -> [B*T, 1, C*3, H*W] -> [B*T, 1, H*W, C*3]
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(b * t, 1, c * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)  # Each: [B*T, 1, H*W, C]
        
        # Apply scaled dot-product attention
        # q, k, v: [B*T, 1, H*W, C]
        # output: [B*T, 1, H*W, C]
        x = F.scaled_dot_product_attention(q, k, v)
        
        # Reshape back to spatial format
        # [B*T, 1, H*W, C] -> [B*T, C, H*W] -> [B*T, C, H, W]
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        
        # Output projection
        x = self.proj(x)
        
        # Restore temporal dimension: [B*T, C, H, W] -> [B, C, T, H, W]
        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)
        
        # Residual connection
        return x + identity
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return f'dim={self.dim}'
