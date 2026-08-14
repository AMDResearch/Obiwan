# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Modulation strategies for Diffusion Transformers (DiT).

Provides pluggable modulation strategies for adaptive layer normalization
in diffusion transformers. Different DiT architectures use different modulation
patterns to inject timestep conditioning into the network.

Modulation Strategies:
- AdaLN-Zero: WAN/OpenSora style with 6 parameters per block
- AdaLN-Single: PixArt style with 3 parameters shared across network
- MMDiT: Stable Diffusion 3 style with joint modulation
- NoModulation: Standard transformer without conditioning
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional
import torch.amp as amp


class BaseModulation(ABC, nn.Module):
    """
    Abstract base class for modulation strategies in Diffusion Transformers.
    
    Modulation strategies define how timestep embeddings condition the
    transformer blocks through adaptive normalization.
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    @abstractmethod
    def get_num_chunks(self) -> int:
        """
        Return the number of modulation parameters (chunks).
        
        Returns:
            Number of parameters to generate from timestep embedding
        """
        pass
    
    @abstractmethod
    def apply_self_attn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """
        Apply modulation to normalized input before self-attention.
        
        Args:
            x_norm: Normalized input tensor [B, L, C]
            modulation_params: Tuple of modulation parameter tensors
            
        Returns:
            Modulated tensor ready for self-attention
        """
        pass
    
    @abstractmethod
    def apply_self_attn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """
        Apply gating to self-attention output before residual addition.
        
        Args:
            x: Input tensor [B, L, C]
            y: Self-attention output [B, L, C]
            modulation_params: Tuple of modulation parameter tensors
            
        Returns:
            x + gated(y)
        """
        pass
    
    @abstractmethod
    def apply_ffn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """
        Apply modulation to normalized input before FFN.
        
        Args:
            x_norm: Normalized input tensor [B, L, C]
            modulation_params: Tuple of modulation parameter tensors
            
        Returns:
            Modulated tensor ready for FFN
        """
        pass
    
    @abstractmethod
    def apply_ffn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """
        Apply gating to FFN output before residual addition.
        
        Args:
            x: Input tensor [B, L, C]
            y: FFN output [B, L, C]
            modulation_params: Tuple of modulation parameter tensors
            
        Returns:
            x + gated(y)
        """
        pass
    
    @abstractmethod
    def chunk_modulation_params(
        self,
        e: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Split modulation embedding into individual parameters.
        
        Args:
            e: Modulation embedding [B, num_chunks, C]
            
        Returns:
            Tuple of individual modulation tensors
        """
        pass


class AdaLNZeroModulation(BaseModulation):
    """
    AdaLN-Zero modulation strategy (WAN, OpenSora, DiT).
    
    Uses 6 modulation parameters per block:
    - shift1, scale1: Pre-norm modulation for self-attention
    - gate1: Gating for self-attention output
    - shift2, scale2: Pre-norm modulation for FFN
    - gate2: Gating for FFN output
    
    Pattern: x_modulated = norm(x) * (1 + scale) + shift
             x = x + output * gate
    
    References:
    - DiT: Scalable Diffusion Models with Transformers (Peebles & Xie, 2023)
    - WAN 2.1: https://github.com/WanAI/WAN
    """
    
    def __init__(self, dim: int):
        super().__init__(dim)
        # Learnable baseline modulation parameters
        # Initialized following WAN DiT: randn / sqrt(dim)
        # Use 'modulation' naming to match WAN checkpoint
        self.modulation = nn.Parameter(
            torch.randn(1, 6, dim) / dim**0.5
        )
    
    def get_num_chunks(self) -> int:
        return 6
    
    def chunk_modulation_params(
        self,
        e: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Split embedding into 6 chunks: [shift1, scale1, gate1, shift2, scale2, gate2].
        
        Args:
            e: Timestep embedding [B, 6, C]
            
        Returns:
            Tuple of 6 tensors, each [B, 1, C]
        """
        # Add learnable baseline and chunk
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            e_modulated = (self.modulation + e).chunk(6, dim=1)
        return e_modulated
    
    def apply_self_attn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply shift1 and scale1 modulation."""
        shift1, scale1 = modulation_params[0], modulation_params[1]
        return x_norm.float() * (1 + scale1) + shift1
    
    def apply_self_attn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply gate1 to self-attention output."""
        gate1 = modulation_params[2]
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            return x + y * gate1
    
    def apply_ffn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply shift2 and scale2 modulation."""
        shift2, scale2 = modulation_params[3], modulation_params[4]
        return x_norm.float() * (1 + scale2) + shift2
    
    def apply_ffn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply gate2 to FFN output."""
        gate2 = modulation_params[5]
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            return x + y * gate2


class AdaLNSingleModulation(BaseModulation):
    """
    AdaLN-Single modulation strategy (PixArt-α/Σ).
    
    Uses 3 modulation parameters shared across the block:
    - shift: Additive shift
    - scale: Multiplicative scale
    - gate: Gating for all outputs
    
    More efficient than AdaLN-Zero as parameters are shared across
    self-attention and FFN sub-layers.
    
    References:
    - PixArt-α: https://arxiv.org/abs/2310.00426
    """
    
    def __init__(self, dim: int):
        super().__init__(dim)
        self.modulation = nn.Parameter(
            torch.randn(1, 3, dim) / dim**0.5
        )
    
    def get_num_chunks(self) -> int:
        return 3
    
    def chunk_modulation_params(
        self,
        e: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Split embedding into 3 chunks: [shift, scale, gate].
        
        Args:
            e: Timestep embedding [B, 3, C]
            
        Returns:
            Tuple of 3 tensors, each [B, 1, C]
        """
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            e_modulated = (self.modulation + e).chunk(3, dim=1)
        return e_modulated
    
    def apply_self_attn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply shared shift and scale modulation."""
        shift, scale = modulation_params[0], modulation_params[1]
        return x_norm.float() * (1 + scale) + shift
    
    def apply_self_attn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply shared gate to self-attention output."""
        gate = modulation_params[2]
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            return x + y * gate
    
    def apply_ffn_modulation(
        self,
        x: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply same shift and scale modulation as self-attention."""
        shift, scale = modulation_params[0], modulation_params[1]
        return x_norm.float() * (1 + scale) + shift
    
    def apply_ffn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply shared gate to FFN output."""
        gate = modulation_params[2]
        with amp.autocast(device_type="cuda", dtype=torch.float32):
            return x + y * gate


class NoModulation(BaseModulation):
    """
    No modulation strategy for standard transformers.
    
    Pass-through implementation that doesn't apply any adaptive
    normalization. Useful for non-diffusion transformer models or
    for ablation studies.
    """
    
    def __init__(self, dim: int):
        super().__init__(dim)
    
    def get_num_chunks(self) -> int:
        return 0
    
    def chunk_modulation_params(
        self,
        e: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """Return empty tuple as no modulation is needed."""
        return tuple()
    
    def apply_self_attn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Pass-through: no modulation."""
        return x_norm
    
    def apply_self_attn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Pass-through: standard residual connection."""
        return x + y
    
    def apply_ffn_modulation(
        self,
        x_norm: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Pass-through: no modulation."""
        return x_norm
    
    def apply_ffn_gate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        modulation_params: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Pass-through: standard residual connection."""
        return x + y


def create_modulation_plugin(
    modulation_type: str,
    dim: int
) -> BaseModulation:
    """
    Factory function to create modulation plugins.
    
    Args:
        modulation_type: Type of modulation strategy
            - 'adaln_zero': AdaLN-Zero (WAN, DiT) - 6 parameters
            - 'adaln_single': AdaLN-Single (PixArt) - 3 parameters
            - 'none': No modulation (standard transformer)
        dim: Model dimension
        
    Returns:
        Modulation plugin instance
        
    Raises:
        ValueError: If modulation_type is not recognized
    """
    if modulation_type == 'adaln_zero':
        return AdaLNZeroModulation(dim)
    elif modulation_type == 'adaln_single':
        return AdaLNSingleModulation(dim)
    elif modulation_type == 'none':
        return NoModulation(dim)
    else:
        raise ValueError(
            f"Unknown modulation_type: '{modulation_type}'. "
            f"Must be one of: 'adaln_zero', 'adaln_single', 'none'"
        )
