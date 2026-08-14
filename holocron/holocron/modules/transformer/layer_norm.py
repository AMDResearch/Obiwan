# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Layer normalization variants for transformers.

Provides LayerNorm with float32 computation for numerical stability.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.LayerNorm):
    """
    Layer Normalization with float32 computation.
    
    Extends PyTorch's LayerNorm to always compute normalization in float32
    for numerical stability, which is important when training with mixed precision.
    """
    
    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        bias: bool = True,
    ):
        """
        Initialize LayerNorm.
        
        Args:
            normalized_shape: Input shape from an expected input of size
                [*, normalized_shape]
            eps: Epsilon for numerical stability
            elementwise_affine: Whether to learn affine parameters
            bias: Whether to use bias (only if elementwise_affine=True)
        """
        super().__init__(
            normalized_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias if elementwise_affine else False,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization.
        
        Args:
            x: Input tensor [..., normalized_shape]
            
        Returns:
            Normalized tensor [..., normalized_shape]
        """
        # Store original dtype
        out_dtype = x.dtype
        
        # Compute normalization in float32 for stability
        x_float = x.float()
        x_norm = super().forward(x_float)
        
        # Convert back to original dtype
        return x_norm.type(out_dtype)


class AdaptiveLayerNorm(nn.Module):
    """
    Adaptive Layer Normalization (adaLN).
    
    Modulates the normalized features using external conditioning (e.g., timestep).
    Used in diffusion transformers to inject timestep information.
    
    adaLN(x, c) = scale * LayerNorm(x) + shift
    where scale and shift are predicted from conditioning c.
    """
    
    def __init__(
        self,
        dim: int,
        cond_dim: int,
        eps: float = 1e-6,
    ):
        """
        Initialize Adaptive LayerNorm.
        
        Args:
            dim: Feature dimension to normalize
            cond_dim: Conditioning dimension
            eps: Epsilon for numerical stability
        """
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.eps = eps
        
        # Layer normalization
        self.norm = LayerNorm(dim, eps=eps, elementwise_affine=False)
        
        # Conditioning projection to predict scale and shift
        self.modulation = nn.Linear(cond_dim, 2 * dim, bias=True)
        
        # Initialize modulation weights to produce near-identity transform
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Apply adaptive layer normalization.
        
        Args:
            x: Input tensor [B, L, dim]
            cond: Conditioning tensor [B, cond_dim]
            
        Returns:
            Modulated tensor [B, L, dim]
        """
        # Normalize
        x_norm = self.norm(x)
        
        # Predict scale and shift from conditioning
        modulation = self.modulation(cond)  # [B, 2*dim]
        scale, shift = modulation.chunk(2, dim=-1)  # Each [B, dim]
        
        # Add sequence dimension for broadcasting
        scale = scale.unsqueeze(1)  # [B, 1, dim]
        shift = shift.unsqueeze(1)  # [B, 1, dim]
        
        # Apply modulation: (1 + scale) * x_norm + shift
        return (1 + scale) * x_norm + shift
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, cond_dim={self.cond_dim}, eps={self.eps}'
