"""
3D Causal Video VAE Components.

This module provides reusable building blocks for 3D causal video VAEs:

Core Components:
    - CausalConv3d: 3D convolution with temporal causality
    - RMSNorm: Root Mean Square normalization
    - ResidualBlock: 3D residual block with feature caching
    - AttentionBlock: Spatial self-attention per frame
    - Resample: Spatial/temporal up/downsampling
    - Encoder3d: Progressive encoder with downsampling
    - Decoder3d: Progressive decoder with upsampling

These components are designed for the WAN2.1 VAE architecture but are
generic enough to be reused in other 3D causal video VAE implementations.

Key Features:
    - Temporal causality: Ensure each frame only depends on past frames
    - Feature caching: Efficient chunk-based video processing
    - RMS normalization: Efficient alternative to LayerNorm
    - Mixed precision support: Compatible with autocast
    
Example:
    >>> from holocron.modules.vae import Encoder3d, Decoder3d, CausalConv3d
    >>>
    >>> # Create encoder
    >>> encoder = Encoder3d(
    ...     dim=128,
    ...     z_dim=32,
    ...     dim_mult=[1, 2, 4, 4],
    ...     num_res_blocks=2,
    ...     temporal_downsample=[False, True, True]
    ... )
    >>>
    >>> # Encode video
    >>> x = torch.randn(2, 3, 16, 256, 256)
    >>> z = encoder(x)  # [2, 32, 4, 64, 64]
    >>>
    >>> # Create decoder
    >>> decoder = Decoder3d(
    ...     dim=128,
    ...     z_dim=32,
    ...     dim_mult=[1, 2, 4, 4],
    ...     num_res_blocks=2,
    ...     temporal_upsample=[True, True, False]
    ... )
    >>>
    >>> # Decode back to video
    >>> x_recon = decoder(z)  # [2, 3, 16, 256, 256]
"""

from .causal_conv import CausalConv3d, CACHE_T
from .normalization import RMSNorm
from .residual import ResidualBlock
from .attention import AttentionBlock
from .resampling import Resample, Upsample
from .encoder_decoder import Encoder3d, Decoder3d
from .patchify import patchify, unpatchify
from .down_up_residual import (
    Wan22Resample,
    AvgDown3D,
    DupUp3D,
    Down_ResidualBlock,
    Up_ResidualBlock,
)

__all__ = [
    # Core primitives
    'CausalConv3d',
    'CACHE_T',
    'RMSNorm',

    # Building blocks
    'ResidualBlock',
    'AttentionBlock',
    'Resample',
    'Upsample',

    # High-level components
    'Encoder3d',
    'Decoder3d',

    # Wan2.2 high-compression VAE primitives
    'patchify',
    'unpatchify',
    'Wan22Resample',
    'AvgDown3D',
    'DupUp3D',
    'Down_ResidualBlock',
    'Up_ResidualBlock',
]
