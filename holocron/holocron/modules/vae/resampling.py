# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Resampling modules for spatial and temporal up/downsampling in video VAEs.

Provides components for:
- 2D spatial resampling (up/down)
- 3D spatial-temporal resampling with causal temporal processing
- Feature caching for chunk-based video processing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional, List
from .causal_conv import CausalConv3d, CACHE_T


class Upsample(nn.Upsample):
    """
    Upsample layer with dtype preservation.
    
    Wraps nn.Upsample to preserve input dtype through float conversion.
    This is important for mixed-precision training.
    """
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample with dtype preservation."""
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    """
    Spatial and spatial-temporal resampling for video VAE.
    
    Supports multiple resampling modes:
    - 'none': Identity (no resampling)
    - 'upsample2d': 2x spatial upsampling only
    - 'upsample3d': 2x spatial + 2x temporal upsampling (causal)
    - 'downsample2d': 2x spatial downsampling only
    - 'downsample3d': 2x spatial + 2x temporal downsampling (causal)
    
    The 3D modes use causal temporal convolutions with feature caching
    to maintain temporal causality during chunk-based processing.
    
    Args:
        dim: Number of input/output channels (output is dim//2 for upsampling)
        mode: Resampling mode (see above)
        
    Shape:
        - Input: (B, C, T, H, W)
        - Output upsample2d: (B, C//2, T, H*2, W*2)
        - Output upsample3d: (B, C//2, T*2, H*2, W*2)
        - Output downsample2d: (B, C, T, H//2, W//2)
        - Output downsample3d: (B, C, T//2, H//2, W//2)
        
    Example:
        >>> # Spatial upsampling
        >>> upsample = Resample(dim=256, mode='upsample2d')
        >>> x = torch.randn(2, 256, 16, 32, 32)
        >>> out = upsample(x)  # [2, 128, 16, 64, 64]
        >>>
        >>> # Spatial-temporal upsampling with caching
        >>> upsample = Resample(dim=256, mode='upsample3d')
        >>> feat_cache = [None] * 10
        >>> feat_idx = [0]
        >>> out = upsample(x, feat_cache=feat_cache, feat_idx=feat_idx)
    """
    
    def __init__(self, dim: int, mode: str):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d', 'downsample3d')
        super().__init__()
        self.dim = dim
        self.mode = mode
        
        if mode == 'upsample2d':
            # Spatial upsampling: upsample then conv to reduce channels
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
                nn.Conv2d(dim, dim // 2, 3, padding=1)
            )
            
        elif mode == 'upsample3d':
            # Spatial upsampling first
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
                nn.Conv2d(dim, dim // 2, 3, padding=1)
            )
            # Temporal upsampling via causal conv (doubles temporal dimension)
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
            
        elif mode == 'downsample2d':
            # Spatial downsampling
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),  # Asymmetric padding
                nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
            
        elif mode == 'downsample3d':
            # Spatial downsampling
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
            # Temporal downsampling via causal conv (halves temporal dimension)
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )
            
        else:  # mode == 'none'
            self.resample = nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        Apply resampling with optional feature caching.
        
        Args:
            x: Input tensor [B, C, T, H, W]
            feat_cache: List of cached features for temporal processing
            feat_idx: Current cache index (mutable list with single element)
            
        Returns:
            Resampled tensor
        """
        if feat_idx is None:
            feat_idx = [0]
            
        b, c, t, h, w = x.size()
        
        # Handle temporal upsampling with caching
        if self.mode == 'upsample3d':
            if feat_cache is not None:
                x = self._temporal_upsample_with_cache(x, feat_cache, feat_idx, b, c, t, h, w)
        
        # Apply spatial resampling (flatten temporal dimension)
        t = x.shape[2]
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.resample(x)
        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)
        
        # Handle temporal downsampling with caching
        if self.mode == 'downsample3d':
            if feat_cache is not None:
                x = self._temporal_downsample_with_cache(x, feat_cache, feat_idx)
        
        return x
    
    def _temporal_upsample_with_cache(
        self,
        x: torch.Tensor,
        feat_cache: List,
        feat_idx: List[int],
        b: int, c: int, t: int, h: int, w: int
    ) -> torch.Tensor:
        """Apply temporal upsampling with feature caching."""
        idx = feat_idx[0]
        
        if feat_cache[idx] is None:
            # First chunk - initialize cache with placeholder
            feat_cache[idx] = 'Rep'
            feat_idx[0] += 1
        else:
            # Prepare cache for current chunk
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            
            # Handle insufficient cache
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != 'Rep':
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                    cache_x
                ], dim=2)
            
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == 'Rep':
                cache_x = torch.cat([
                    torch.zeros_like(cache_x).to(cache_x.device),
                    cache_x
                ], dim=2)
            
            # Apply temporal convolution with or without cache
            if feat_cache[idx] == 'Rep':
                x = self.time_conv(x)
            else:
                if feat_cache[idx] is not None:
                    x = self.time_conv(x, feat_cache[idx])
                else:
                    x = self.time_conv(x)
            
            # Update cache
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
            
            # Rearrange for 2x temporal upsampling
            # x: [B, 2*C, T, H, W] -> [B, C, 2*T, H, W]
            x = x.reshape(b, 2, c, t, h, w)
            x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
            x = x.reshape(b, c, t * 2, h, w)
        
        return x
    
    def _temporal_downsample_with_cache(
        self,
        x: torch.Tensor,
        feat_cache: List,
        feat_idx: List[int]
    ) -> torch.Tensor:
        """Apply temporal downsampling with feature caching."""
        idx = feat_idx[0]
        
        if feat_cache[idx] is None:
            # First chunk - initialize cache
            feat_cache[idx] = x.clone()
            feat_idx[0] += 1
        else:
            # Use cached frame for temporal convolution
            cache_x = x[:, :, -1:, :, :].clone()
            x = self.time_conv(
                torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2)
            )
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        
        return x
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return f'dim={self.dim}, mode={self.mode}'
