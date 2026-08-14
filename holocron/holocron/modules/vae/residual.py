# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Residual blocks for 3D causal video VAE.

Provides ResidualBlock with:
- 3D causal convolutions
- RMS normalization
- Feature caching for chunk-based processing
"""

import torch
import torch.nn as nn
from typing import Optional, List
from .causal_conv import CausalConv3d, CACHE_T
from .normalization import RMSNorm


class ResidualBlock(nn.Module):
    """
    3D Causal Residual Block for video VAE.
    
    Architecture:
        residual path: RMSNorm -> SiLU -> CausalConv3d -> 
                      RMSNorm -> SiLU -> Dropout -> CausalConv3d
        shortcut path: CausalConv3d (if dim change) or Identity
        output: residual + shortcut
    
    Supports feature caching for efficient chunk-based video processing.
    
    Args:
        in_dim: Input channel dimension
        out_dim: Output channel dimension
        dropout: Dropout probability (default: 0.0)
        
    Shape:
        - Input: (B, in_dim, T, H, W)
        - Output: (B, out_dim, T, H, W)
        
    Example:
        >>> # Without caching
        >>> block = ResidualBlock(in_dim=128, out_dim=256, dropout=0.1)
        >>> x = torch.randn(2, 128, 16, 32, 32)
        >>> out = block(x)
        >>>
        >>> # With feature caching for chunk processing
        >>> feat_cache = [None] * 10
        >>> feat_idx = [0]
        >>> out = block(x, feat_cache=feat_cache, feat_idx=feat_idx)
    """
    
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Residual path with two causal conv blocks
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1)
        )
        
        # Shortcut connection (1x1 conv if dimension changes)
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1)
            if in_dim != out_dim
            else nn.Identity()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional feature caching.
        
        Args:
            x: Input tensor [B, in_dim, T, H, W]
            feat_cache: List of cached features from previous chunks
            feat_idx: Current cache index (mutable list with single element)
            
        Returns:
            Output tensor [B, out_dim, T, H, W]
        """
        if feat_idx is None:
            feat_idx = [0]
        
        # Compute shortcut
        h = self.shortcut(x)
        
        # Process residual path with caching support
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                # Cache handling for causal convolutions
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                
                # If cache is insufficient, pad with previous chunk
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x
                    ], dim=2)
                
                # Apply layer with cache
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                # Apply layer without caching
                x = layer(x)
        
        # Add residual connection
        return x + h
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return f'in_dim={self.in_dim}, out_dim={self.out_dim}'
