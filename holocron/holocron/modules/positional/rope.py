# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Rotary Position Embedding (RoPE) implementations.

Provides flexible RoPE for both 1D sequences and 3D video grids.
RoPE applies rotary transformations to queries and keys to encode positional information.
"""

import torch
import torch.nn as nn
import torch.amp as amp
from abc import ABC, abstractmethod
from typing import Optional, Tuple


@amp.autocast(device_type="cuda", enabled=False)
def rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """
    Compute RoPE frequency parameters.
    
    Args:
        max_seq_len: Maximum sequence length
        dim: Dimension (must be even)
        theta: Base for frequency computation
        
    Returns:
        Complex frequency tensor [max_seq_len, dim//2]
    """
    assert dim % 2 == 0, f"Dimension must be even, got {dim}"
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@amp.autocast(device_type="cuda", enabled=False)
def rope_apply(x: torch.Tensor, grid_sizes: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """
    Apply RoPE to 3D grid (for video transformers).
    
    Args:
        x: Input tensor [B, L, num_heads, head_dim]
        grid_sizes: Grid dimensions [B, 3] containing (F, H, W)
        freqs: Precomputed frequency tensor [max_seq_len, head_dim//2]
        
    Returns:
        Output tensor with RoPE applied [B, L, num_heads, head_dim]
    """
    n, c = x.size(2), x.size(3) // 2

    # split freqs for temporal, height, width dimensions
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples in batch
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).float()


class BaseRoPE(ABC, nn.Module):
    """
    Abstract base class for Rotary Position Embedding (RoPE).
    
    RoPE encodes positional information by applying rotary transformations
    to queries and keys in attention mechanisms.
    """
    
    def __init__(self, dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        """
        Initialize base RoPE.
        
        Args:
            dim: Dimension for RoPE (typically head_dim)
            max_seq_len: Maximum sequence length to precompute
            theta: Base for frequency computation
        """
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        
        # Precompute frequencies
        self.register_buffer('freqs', rope_params(max_seq_len, dim, theta), persistent=False)
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Apply RoPE to input tensor.
        
        Args:
            x: Input tensor
            **kwargs: Additional arguments specific to RoPE variant
            
        Returns:
            Output tensor with RoPE applied
        """
        pass
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, max_seq_len={self.max_seq_len}, theta={self.theta}'


class RoPE1D(BaseRoPE):
    """
    1D Rotary Position Embedding for standard sequences.
    
    Applies RoPE to 1D sequences (e.g., text, audio).
    """
    
    def forward(self, x: torch.Tensor, seq_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply 1D RoPE.
        
        Args:
            x: Input tensor [B, L, num_heads, head_dim]
            seq_lens: Optional sequence lengths [B] for variable-length sequences
            
        Returns:
            Output tensor [B, L, num_heads, head_dim]
        """
        b, l, n, d = x.shape
        assert d == self.dim, f"Expected head_dim={self.dim}, got {d}"
        
        # Convert to complex for rotation
        x_complex = torch.view_as_complex(x.float().reshape(b, l, n, d // 2, 2))
        
        # Get frequencies for sequence positions
        freqs = self.freqs[:l].unsqueeze(0).unsqueeze(2)  # [1, L, 1, d//2]
        
        # Apply rotation
        x_rotated = torch.view_as_real(x_complex * freqs)
        
        # Reshape back
        x_out = x_rotated.reshape(b, l, n, d)
        
        return x_out.type_as(x)


class RoPE3D(BaseRoPE):
    """
    3D Rotary Position Embedding for video transformers.
    
    Applies RoPE to 3D grids (frames, height, width) commonly used in video models.
    The frequency tensor is split across temporal, height, and width dimensions.
    """
    
    def __init__(self, dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        """
        Initialize 3D RoPE.
        
        Args:
            dim: Dimension for RoPE (typically head_dim, must be divisible by 2)
            max_seq_len: Maximum sequence length for each dimension
            theta: Base for frequency computation
        """
        super().__init__(dim, max_seq_len, theta)
        
        # For 3D RoPE, we need separate frequencies for F, H, W
        # The dim is split as: [temporal_dim, height_dim, width_dim]
        # where temporal gets more dimensions
        c = dim // 2
        self.temporal_dim = c - 2 * (c // 3)
        self.height_dim = c // 3
        self.width_dim = c // 3
    
    def forward(
        self, 
        x: torch.Tensor, 
        grid_sizes: torch.Tensor,
        freqs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply 3D RoPE to video grid.
        
        Args:
            x: Input tensor [B, L, num_heads, head_dim]
            grid_sizes: Grid dimensions [B, 3] containing (F, H, W)
            freqs: Optional precomputed frequencies (uses self.freqs if None)
            
        Returns:
            Output tensor [B, L, num_heads, head_dim]
        """
        if freqs is None:
            freqs = self.freqs
        
        # Use the functional rope_apply for 3D grids
        return rope_apply(x, grid_sizes, freqs)
    
    def extra_repr(self) -> str:
        return (
            f'dim={self.dim}, max_seq_len={self.max_seq_len}, theta={self.theta}, '
            f'split=[{self.temporal_dim}, {self.height_dim}, {self.width_dim}]'
        )
