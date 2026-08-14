# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Feedforward network modules for transformers.

Provides standard and gated feedforward network implementations with
various activation functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional


class FeedForward(nn.Module):
    """
    Standard feedforward network (FFN).
    
    Two-layer MLP with activation function:
    FFN(x) = activation(xW1 + b1)W2 + b2
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        activation: str = 'gelu',
        bias: bool = True,
    ):
        """
        Initialize feedforward network.
        
        Args:
            dim: Input/output dimension
            hidden_dim: Hidden dimension (defaults to 4*dim)
            dropout: Dropout probability
            activation: Activation function ('gelu', 'relu', 'silu')
            bias: Whether to use bias in linear layers
        """
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or 4 * dim
        self.dropout = dropout
        
        # Linear layers
        self.fc1 = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.fc2 = nn.Linear(self.hidden_dim, dim, bias=bias)
        
        # Activation function
        if activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'silu':
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply feedforward network.
        
        Args:
            x: Input tensor [..., dim]
            
        Returns:
            Output tensor [..., dim]
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout_layer(x)
        x = self.fc2(x)
        x = self.dropout_layer(x)
        return x
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, hidden_dim={self.hidden_dim}, dropout={self.dropout}'


class GatedFeedForward(nn.Module):
    """
    Gated feedforward network (GLU variant).
    
    Uses gating mechanism for better expressiveness:
    GatedFFN(x) = (activation(xW_gate) ⊙ xW_up)W_down
    
    This is used in models like LLaMA and other modern architectures.
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        activation: str = 'silu',
        bias: bool = False,
    ):
        """
        Initialize gated feedforward network.
        
        Args:
            dim: Input/output dimension
            hidden_dim: Hidden dimension (defaults to 4*dim)
            dropout: Dropout probability
            activation: Activation function for gate ('gelu', 'relu', 'silu')
            bias: Whether to use bias in linear layers
        """
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or 4 * dim
        self.dropout = dropout
        
        # Gate, up, and down projections
        self.gate_proj = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.down_proj = nn.Linear(self.hidden_dim, dim, bias=bias)
        
        # Activation function for gate
        if activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'silu':
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply gated feedforward network.
        
        Args:
            x: Input tensor [..., dim]
            
        Returns:
            Output tensor [..., dim]
        """
        # Gate and up projections
        gate = self.activation(self.gate_proj(x))
        up = self.up_proj(x)
        
        # Gating mechanism
        hidden = gate * up
        hidden = self.dropout_layer(hidden)
        
        # Down projection
        output = self.down_proj(hidden)
        output = self.dropout_layer(output)
        
        return output
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, hidden_dim={self.hidden_dim}, dropout={self.dropout}'


class SwiGLU(nn.Module):
    """
    SwiGLU feedforward network.
    
    A specific variant of gated FFN using SiLU (Swish) activation:
    SwiGLU(x) = (SiLU(xW_gate) ⊙ xW_up)W_down
    
    Used in models like PaLM and LLaMA.
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        """
        Initialize SwiGLU network.
        
        Args:
            dim: Input/output dimension
            hidden_dim: Hidden dimension (defaults to 4*dim)
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
        """
        super().__init__()
        # SwiGLU always uses SiLU activation
        self.gated_ffn = GatedFeedForward(
            dim=dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation='silu',
            bias=bias,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU."""
        return self.gated_ffn(x)
