# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Flash Attention plugin implementation.

Provides Flash Attention 2/3 with automatic fallback to SDPA if not available.
"""

import torch
import torch.nn as nn
import warnings
from typing import Optional, Tuple
from .base_attention import BaseAttention, BaseCrossAttention

# Check Flash Attention availability (import can raise RuntimeError/OSError when
# Triton/HIP is not ready, e.g. ROCm module not loaded in SLURM — treat as unavailable).
try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except (ModuleNotFoundError, ImportError, RuntimeError, OSError):
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except (ModuleNotFoundError, ImportError, RuntimeError, OSError):
    FLASH_ATTN_2_AVAILABLE = False


class FlashAttentionPlugin(BaseAttention):
    """
    Flash Attention plugin with automatic fallback to SDPA.
    
    Supports Flash Attention 2 and 3 with graceful degradation to
    PyTorch's scaled_dot_product_attention if Flash Attention is not available.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
        fa_version: Optional[int] = None,
        deterministic: bool = False,
    ):
        """
        Initialize Flash Attention plugin.
        
        Args:
            dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            window_size: Window size for local attention
            qk_norm: Whether to apply QK normalization
            eps: Epsilon for numerical stability
            fa_version: Flash Attention version (2 or 3), None for auto
            deterministic: Whether to use deterministic mode
        """
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        self.fa_version = fa_version
        self.deterministic = deterministic
        self._warned_fallback = False
        
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: Optional[torch.Tensor] = None,
        k_lens: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Apply Flash Attention.
        
        Args:
            q: Query tensor [B, Lq, num_heads, head_dim]
            k: Key tensor [B, Lk, num_heads, head_dim]
            v: Value tensor [B, Lk, num_heads, head_dim]
            q_lens: Optional query lengths [B]
            k_lens: Optional key/value lengths [B]
            causal: Whether to apply causal masking
            
        Returns:
            Output tensor [B, Lq, num_heads, head_dim]
        """
        b, lq, num_heads, head_dim = q.shape
        lk = k.size(1)
        
        # Store original dtype for output
        out_dtype = q.dtype
        
        # Convert to half precision for Flash Attention
        half_dtypes = (torch.float16, torch.bfloat16)
        dtype = torch.bfloat16 if q.dtype not in half_dtypes else q.dtype
        
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)
        
        # Prepare sequence lengths
        if q_lens is None:
            q_lens = torch.tensor([lq] * b, dtype=torch.int32, device=q.device)
        if k_lens is None:
            k_lens = torch.tensor([lk] * b, dtype=torch.int32, device=k.device)
            
        # Try Flash Attention if available
        if FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
            if q.device.type == 'cuda' and head_dim <= 256:
                return self._flash_attention(
                    q, k, v, q_lens, k_lens, causal, out_dtype, half
                )
        
        # Fallback to SDPA
        if not self._warned_fallback:
            warnings.warn(
                "Flash Attention is not available or requirements not met. "
                "Falling back to scaled_dot_product_attention. "
                "This may have performance implications."
            )
            self._warned_fallback = True
            
        return self._sdpa_fallback(q, k, v, causal, out_dtype)
    
    def _flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: torch.Tensor,
        k_lens: torch.Tensor,
        causal: bool,
        out_dtype: torch.dtype,
        half_fn,
    ) -> torch.Tensor:
        """Apply Flash Attention 2 or 3."""
        b, lq = q.size(0), q.size(1)
        lk = k.size(1)
        
        # Flatten batch and sequence dimensions
        q_flat = half_fn(q.flatten(0, 1))
        k_flat = half_fn(k.flatten(0, 1))
        v_flat = half_fn(v.flatten(0, 1))
        
        # Compute cumulative sequence lengths
        cu_seqlens_q = torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
            0, dtype=torch.int32
        )
        cu_seqlens_k = torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
            0, dtype=torch.int32
        )
        
        # Apply Flash Attention
        if self.fa_version == 3 and FLASH_ATTN_3_AVAILABLE:
            x = flash_attn_interface.flash_attn_varlen_func(
                q=q_flat,
                k=k_flat,
                v=v_flat,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                seqused_q=None,
                seqused_k=None,
                max_seqlen_q=lq,
                max_seqlen_k=lk,
                softmax_scale=self.scale,
                causal=causal,
                deterministic=self.deterministic,
            )[0]
        elif FLASH_ATTN_2_AVAILABLE:
            x = flash_attn.flash_attn_varlen_func(
                q=q_flat,
                k=k_flat,
                v=v_flat,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=lq,
                max_seqlen_k=lk,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.scale,
                causal=causal,
                window_size=self.window_size,
                deterministic=self.deterministic,
            )
        else:
            raise RuntimeError("Flash Attention not available")
        
        # Unflatten back to batch format
        x = x.unflatten(0, (b, lq))
        return x.type(out_dtype)
    
    def _sdpa_fallback(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fallback to PyTorch SDPA."""
        # Transpose to [B, num_heads, L, head_dim] for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        
        # Transpose back to [B, L, num_heads, head_dim]
        x = x.transpose(1, 2).contiguous()
        return x.type(out_dtype)


class FlashCrossAttentionPlugin(BaseCrossAttention):
    """
    Flash Cross-Attention plugin.
    
    Similar to FlashAttentionPlugin but specialized for cross-attention
    (queries from one sequence, keys/values from another).
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        eps: float = 1e-6,
        fa_version: Optional[int] = None,
        deterministic: bool = False,
    ):
        """Initialize Flash Cross-Attention plugin."""
        super().__init__(dim, num_heads, dropout, window_size, qk_norm, eps)
        self.fa_version = fa_version
        self.deterministic = deterministic
        self._warned_fallback = False
        
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: Optional[torch.Tensor] = None,
        k_lens: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        Apply Flash Cross-Attention.
        
        Cross-attention typically doesn't use causal masking.
        """
        # Reuse the FlashAttentionPlugin implementation
        flash_plugin = FlashAttentionPlugin(
            self.dim, self.num_heads, self.dropout, self.window_size,
            self.qk_norm, self.eps, self.fa_version, self.deterministic
        )
        flash_plugin._warned_fallback = self._warned_fallback
        
        result = flash_plugin.forward(q, k, v, q_lens, k_lens, causal)
        self._warned_fallback = flash_plugin._warned_fallback
        return result
