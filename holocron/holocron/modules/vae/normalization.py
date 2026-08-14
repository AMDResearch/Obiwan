# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Normalization layers for video VAE models.

Provides RMSNorm (Root Mean Square Normalization) which is more efficient
than LayerNorm and works well for video generation tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization.
    
    RMSNorm normalizes by the root mean square of the input, which is
    computationally simpler than LayerNorm (no mean centering, no bias).
    This has shown to be effective for generative video models.
    
    Args:
        dim: Number of features to normalize
        channel_first: If True, expects [B, C, ...] format (default for CNNs)
                      If False, expects [B, ..., C] format (default for transformers)
        images: If True, expects 5D input [B, C, T, H, W] for video
               If False, expects 4D input [B, C, H, W] for images
        bias: Whether to include additive bias parameter
        eps: Small constant for numerical stability
        
    Shape:
        - Input (images=False): (B, C, H, W) or (B, C)
        - Input (images=True): (B, C, T, H, W)
        - Output: Same shape as input
        
    Example:
        >>> # For 3D video features
        >>> norm = RMSNorm(dim=128, channel_first=True, images=False)
        >>> x = torch.randn(2, 128, 16, 32, 32)  # [B, C, T, H, W]
        >>> out = norm(x)
        >>>
        >>> # For 2D image features  
        >>> norm = RMSNorm(dim=256, channel_first=True, images=True)
        >>> x = torch.randn(2, 256, 64, 64)  # [B, C, H, W]
        >>> out = norm(x)
    """
    
    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
        eps: float = 1e-6
    ):
        super().__init__()
        self.dim = dim
        self.channel_first = channel_first
        self.images = images
        self.eps = eps
        
        # Scaling factor: sqrt(dim)
        self.scale = dim ** 0.5
        
        # Learnable scale parameter (gamma)
        # Shape depends on whether we're channel-first and 2D vs 3D
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.gamma = nn.Parameter(torch.ones(shape))
        
        # Optional bias parameter
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization.
        
        Args:
            x: Input tensor
            
        Returns:
            Normalized tensor with same shape as input
        """
        # Normalize along channel dimension (dim=1 if channel_first, else dim=-1)
        norm_dim = 1 if self.channel_first else -1
        
        # Compute RMS norm: x / rms(x) * scale * gamma + bias
        # where rms(x) = sqrt(mean(x^2))
        normalized = F.normalize(x, dim=norm_dim)
        
        return normalized * self.scale * self.gamma + self.bias
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f'dim={self.dim}, channel_first={self.channel_first}, '
            f'images={self.images}, bias={self.bias != 0.0}, eps={self.eps}'
        )
