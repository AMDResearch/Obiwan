# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
3D Causal Convolution for Temporal Video Processing.

Implements causal convolutions that maintain temporal causality by padding
only in the past direction, ensuring that each frame only depends on previous frames.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# Cache size for temporal feature caching
CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    """
    3D Causal Convolution with temporal feature caching support.
    
    This layer extends nn.Conv3d to implement temporal causality by:
    1. Asymmetric temporal padding (only in past direction)
    2. Optional feature caching for chunk-based processing
    3. Maintaining spatial padding as normal
    
    The temporal dimension is treated causally, while spatial dimensions
    use standard symmetric padding.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels  
        kernel_size: Size of convolution kernel
        stride: Stride of convolution
        padding: Padding for each dimension
        **kwargs: Additional Conv3d parameters
        
    Example:
        >>> conv = CausalConv3d(64, 128, kernel_size=3, stride=1, padding=1)
        >>> x = torch.randn(2, 64, 16, 32, 32)  # [B, C, T, H, W]
        >>> out = conv(x)  # No caching
        >>> 
        >>> # With caching for chunk processing
        >>> feat_cache = [None] * 10
        >>> feat_idx = [0]
        >>> out = conv(x, cache_x=feat_cache[feat_idx[0]])
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Store original padding for causal computation
        # Format: (W_left, W_right, H_left, H_right, T_past, T_future)
        self._padding = (
            self.padding[2], self.padding[2],  # W: symmetric
            self.padding[1], self.padding[1],  # H: symmetric  
            2 * self.padding[0], 0              # T: causal (only past)
        )
        # Clear padding to apply manually in forward
        self.padding = (0, 0, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        cache_x: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional feature caching.
        
        Args:
            x: Input tensor [B, C, T, H, W]
            cache_x: Cached features from previous chunk [B, C, T_cache, H, W]
                    or None for no caching
                    
        Returns:
            Output tensor after causal convolution
        """
        padding = list(self._padding)
        
        # If caching, concatenate cached features
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)  # Concatenate along temporal dim
            padding[4] -= cache_x.shape[2]  # Reduce padding by cache size
        
        # Apply causal padding
        x = F.pad(x, padding)
        
        # Apply convolution
        return super().forward(x)
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f'{super().extra_repr()}, '
            f'causal_padding={self._padding}'
        )
