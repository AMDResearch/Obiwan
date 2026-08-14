# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
3D Causal Encoder and Decoder for Video VAE.

Provides encoder and decoder architectures with:
- Progressive downsampling/upsampling
- Residual blocks with feature caching
- Optional attention at specified scales
- Temporal and spatial processing
"""

import torch
import torch.nn as nn
from typing import List, Optional
from .causal_conv import CausalConv3d, CACHE_T
from .normalization import RMSNorm
from .residual import ResidualBlock
from .attention import AttentionBlock
from .resampling import Resample


class Encoder3d(nn.Module):
    """
    3D Causal Encoder for Video VAE.
    
    Progressively encodes video into latent representation using:
    - Initial causal 3D convolution
    - Multiple stages of residual blocks + downsampling
    - Optional self-attention at specified scales
    - Middle processing blocks
    - Output head
    
    Supports feature caching for chunk-based processing.
    
    Args:
        dim: Base channel dimension
        z_dim: Latent dimension (output channels)
        dim_mult: Channel multipliers for each stage (e.g., [1, 2, 4, 4])
        num_res_blocks: Number of residual blocks per stage
        attn_scales: Scales at which to apply attention (e.g., [1.0] for first scale)
        temporal_downsample: Whether to downsample temporally at each stage
        dropout: Dropout probability
        debug: Enable debug logging
        
    Shape:
        - Input: (B, 3, T, H, W) - RGB video
        - Output: (B, z_dim, T', H', W') - Latent representation
        
    Example:
        >>> encoder = Encoder3d(
        ...     dim=128,
        ...     z_dim=32,
        ...     dim_mult=[1, 2, 4, 4],
        ...     num_res_blocks=2,
        ...     attn_scales=[],
        ...     temporal_downsample=[False, True, True],
        ...     dropout=0.0
        ... )
        >>> x = torch.randn(2, 3, 16, 256, 256)
        >>> z = encoder(x)  # [2, 32, 4, 64, 64]
    """
    
    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: List[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: List[float] = [],
        temporal_downsample: List[bool] = [False, True, True],
        dropout: float = 0.0,
        debug: bool = False
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temporal_downsample = temporal_downsample
        self.debug = debug
        
        # Calculate dimensions for each stage
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0
        
        # Initial convolution: RGB -> first stage dim
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        
        # Downsampling stages
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # Residual blocks (+ optional attention)
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim  # Update dimension after first block
            
            # Downsampling (except last stage)
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temporal_downsample[i] else 'downsample2d'
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        
        self.downsamples = nn.Sequential(*downsamples)
        
        # Middle processing blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout)
        )
        
        # Output head
        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        Encode video to latent representation.
        
        Args:
            x: Input video [B, 3, T, H, W]
            feat_cache: Optional feature cache for chunk processing
            feat_idx: Current cache index (mutable list)
            
        Returns:
            Latent tensor [B, z_dim, T', H', W']
        """
        if feat_idx is None:
            feat_idx = [0]
        
        # Initial convolution with optional caching
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                    cache_x
                ], dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        
        # Downsampling stages
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        
        # Middle blocks
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        
        # Output head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x
                    ], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        
        return x


class Decoder3d(nn.Module):
    """
    3D Causal Decoder for Video VAE.
    
    Progressively decodes latent representation to video using:
    - Initial causal 3D convolution
    - Middle processing blocks
    - Multiple stages of residual blocks + upsampling
    - Optional self-attention at specified scales
    - Output head
    
    Supports feature caching for chunk-based processing with temporal upsampling.
    
    Args:
        dim: Base channel dimension
        z_dim: Latent dimension (input channels)
        dim_mult: Channel multipliers for each stage (e.g., [1, 2, 4, 4])
        num_res_blocks: Number of residual blocks per stage
        attn_scales: Scales at which to apply attention
        temporal_upsample: Whether to upsample temporally at each stage
        dropout: Dropout probability
        debug: Enable debug logging
        
    Shape:
        - Input: (B, z_dim, T, H, W) - Latent representation
        - Output: (B, 3, T', H', W') - Reconstructed RGB video
        
    Example:
        >>> decoder = Decoder3d(
        ...     dim=128,
        ...     z_dim=32,
        ...     dim_mult=[1, 2, 4, 4],
        ...     num_res_blocks=2,
        ...     attn_scales=[],
        ...     temporal_upsample=[True, True, False],
        ...     dropout=0.0
        ... )
        >>> z = torch.randn(2, 32, 4, 64, 64)
        >>> x = decoder(z)  # [2, 3, 16, 256, 256]
    """
    
    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: List[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: List[float] = [],
        temporal_upsample: List[bool] = [True, True, False],
        dropout: float = 0.0,
        debug: bool = False
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temporal_upsample = temporal_upsample
        self.debug = debug
        
        # Calculate dimensions (reversed for decoder)
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)
        
        # Initial convolution: latent -> first stage dim
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        
        # Middle processing blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout)
        )
        
        # Upsampling stages
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # Adjust dimension after upsampling
            if i in [1, 2, 3]:
                in_dim = in_dim // 2
            
            # Residual blocks (+ optional attention)
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim
            
            # Upsampling (except last stage)
            if i != len(dim_mult) - 1:
                mode = 'upsample3d' if temporal_upsample[i] else 'upsample2d'
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        
        self.upsamples = nn.Sequential(*upsamples)
        
        # Output head: latent -> RGB
        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 3, 3, padding=1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        Decode latent to video.
        
        Args:
            x: Latent tensor [B, z_dim, T, H, W]
            feat_cache: Optional feature cache for chunk processing
            feat_idx: Current cache index (mutable list)
            
        Returns:
            Reconstructed video [B, 3, T', H', W']
        """
        if feat_idx is None:
            feat_idx = [0]
        
        # Initial convolution with optional caching
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                    cache_x
                ], dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        
        # Middle blocks
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        
        # Upsampling stages
        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        
        # Output head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x
                    ], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        
        return x
