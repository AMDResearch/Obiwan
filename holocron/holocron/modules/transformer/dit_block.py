# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Generic DiT Transformer Block with pluggable modulation strategies.

Provides a flexible transformer block for Diffusion Transformers that supports:
- Multiple modulation strategies (AdaLN-Zero, AdaLN-Single, MMDiT, None)
- Configurable attention types (Flash, SDPA, Vanilla)
- Configurable normalization (LayerNorm, RMSNorm)
- Optional cross-attention
- RoPE support for video/3D inputs

This generic block can be used to implement various DiT architectures
(WAN, OpenSora, CogVideoX, Stable Diffusion 3, PixArt) by simply
configuring the modulation strategy.
"""

import torch
import torch.nn as nn
import torch.amp as amp
from typing import Optional, Tuple

from holocron.modules.transformer.qk_norm import RMSNorm
from holocron.modules.transformer.layer_norm import LayerNorm
from holocron.modules.transformer.modulation import (
    create_modulation_plugin,
    BaseModulation
)
from holocron.modules.transformer.dit_attention import (
    DiTSelfAttention,
    DiTCrossAttention,
    DiTI2VCrossAttention,
)


class GenericDiTTransformerBlock(nn.Module):
    """
    Generic Diffusion Transformer block with pluggable modulation.
    
    This block supports multiple DiT architectures through configurable
    modulation strategies:
    - AdaLN-Zero (WAN, OpenSora, DiT): 6-parameter per-block modulation
    - AdaLN-Single (PixArt): 3-parameter shared modulation
    - MMDiT (SD3): Joint modulation for parallel streams
    - None: Standard transformer without conditioning
    
    Architecture:
        x = modulation.apply_self_attn_gate(x, self_attn(modulation.apply_self_attn_modulation(norm(x))))
        x = x + cross_attn(norm(x), context)
        x = modulation.apply_ffn_gate(x, ffn(modulation.apply_ffn_modulation(norm(x))))
    
    The modulation plugin handles all conditioning logic, making it easy
    to implement new DiT variants.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        ffn_dim: int = 8960,
        modulation_type: str = 'adaln_zero',
        attention_type: str = 'sdpa',
        norm_type: str = 'layer_norm',
        use_cross_attn: bool = True,
        use_rope: bool = True,
        qk_norm: bool = True,
        cross_attn_norm: bool = False,
        dropout: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        """
        Initialize Generic DiT Transformer Block.
        
        Args:
            dim: Model dimension
            num_heads: Number of attention heads
            ffn_dim: FFN hidden dimension
            modulation_type: Modulation strategy
                - 'adaln_zero': AdaLN-Zero (WAN/OpenSora) - 6 params
                - 'adaln_single': AdaLN-Single (PixArt) - 3 params
                - 'none': No modulation (standard transformer)
            attention_type: Attention backend ('flash', 'sdpa', 'vanilla')
            norm_type: Normalization type ('layer_norm', 'rms_norm')
            use_cross_attn: Whether to include cross-attention
            use_rope: Whether to use RoPE for self-attention
            qk_norm: Whether to apply QK normalization
            cross_attn_norm: Whether to normalize before cross-attention
            dropout: Dropout rate
            window_size: Window size for local attention
            eps: Epsilon for normalization
            added_kv_proj_dim: If set, use dual-KV I2V cross-attention (Wan I2V). ``None`` keeps T2V behavior.
        """
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.modulation_type = modulation_type
        self.attention_type = attention_type
        self.norm_type = norm_type
        self.use_cross_attn = use_cross_attn
        self.use_rope = use_rope
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.window_size = window_size
        self.eps = eps
        self.added_kv_proj_dim = added_kv_proj_dim

        # Modulation plugin and parameters
        self.modulation_plugin = create_modulation_plugin(modulation_type, dim)
        
        # For AdaLN-Zero, register the modulation parameter directly for checkpoint compatibility
        # The checkpoint has 'blocks.X.modulation' as a direct parameter
        if modulation_type == 'adaln_zero':
            # Move the modulation parameter from plugin to this module for checkpoint compatibility
            self.modulation = self.modulation_plugin.modulation
            # Remove from plugin to avoid duplicate
            delattr(self.modulation_plugin, 'modulation')
        elif modulation_type == 'adaln_single':
            # Same for AdaLN-Single
            self.modulation = self.modulation_plugin.modulation
            delattr(self.modulation_plugin, 'modulation')
        
        # Normalization layers
        if norm_type == 'layer_norm':
            # LayerNorm without affine params (modulation provides scale/shift)
            self.norm1 = LayerNorm(dim, eps=eps, elementwise_affine=False)
            self.norm2 = LayerNorm(dim, eps=eps, elementwise_affine=False)
            self.norm3 = LayerNorm(dim, eps=eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        elif norm_type == 'rms_norm':
            self.norm1 = RMSNorm(dim, eps=eps)
            self.norm2 = RMSNorm(dim, eps=eps)
            self.norm3 = RMSNorm(dim, eps=eps) if cross_attn_norm else nn.Identity()
        else:
            raise ValueError(
                f"Unknown norm_type: '{norm_type}'. "
                f"Must be one of: 'layer_norm', 'rms_norm'"
            )
        
        # Self-attention with RoPE
        self.self_attn = DiTSelfAttention(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            window_size=window_size,
            qk_norm=qk_norm,
            eps=eps,
            attention_type=attention_type
        )
        
        # Cross-attention (optional)
        if use_cross_attn:
            if added_kv_proj_dim is not None:
                self.cross_attn = DiTI2VCrossAttention(
                    dim=dim,
                    num_heads=num_heads,
                    added_kv_proj_dim=added_kv_proj_dim,
                    dropout=dropout,
                    window_size=(-1, -1),
                    qk_norm=qk_norm,
                    eps=eps,
                    attention_type=attention_type,
                )
            else:
                self.cross_attn = DiTCrossAttention(
                    dim=dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    window_size=(-1, -1),  # Global attention for cross-attention
                    qk_norm=qk_norm,
                    eps=eps,
                    attention_type=attention_type
                )
        else:
            self.cross_attn = None
        
        # Feed-forward network
        # Using explicit Linear layers to match WAN checkpoint naming
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_lens: Optional[torch.Tensor] = None,
        context_image: Optional[torch.Tensor] = None,
        context_image_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with adaptive modulation.
        
        Args:
            x: Input tensor [B, L, C]
            e: Timestep embedding for modulation [B, num_chunks, C] or per-position [B, L, num_chunks, C]
            seq_lens: Sequence lengths [B]
            grid_sizes: Grid dimensions [B, 3] for RoPE
            freqs: RoPE frequency tensor
            context: Context tensor for cross-attention [B, L2, C] (optional)
            context_lens: Context lengths [B] (optional)
            context_image: Image token stream [B, L_img, C] for I2V (optional)
            context_image_lens: Per-batch valid lengths for image tokens (optional)

        Returns:
            Output tensor [B, L, C]
        """
        # Chunk modulation parameters
        assert e.dtype == torch.float32, "Timestep embedding must be float32"

        # Normalize per-position e to 4D [B, L, 6, dim] (squeeze leading singletons from 5D)
        while e.dim() > 4 and e.shape[0] == 1:
            e = e.squeeze(0)

        # Support per-position modulation (diffusion forcing): e [B, L, 6, dim] vs batch-level [B, 6, dim]
        num_chunks = self.modulation_plugin.get_num_chunks()
        per_position = e.dim() >= 4 and any(e.shape[i] == num_chunks for i in range(e.dim()))
        if per_position:
            chunk_dim = next((i for i in range(e.dim()) if e.shape[i] == num_chunks), 2)

        # For AdaLN-Zero and AdaLN-Single, we need to pass the modulation parameter
        if self.modulation_type in ['adaln_zero', 'adaln_single']:
            # Add the modulation parameter back for chunking
            device_type = "cuda" if e.is_cuda else "cpu"
            with amp.autocast(device_type=device_type, dtype=torch.float32):
                if per_position:
                    # e: [B, L, 6, dim]; modulation: [1, 6, dim] -> [1, 1, 6, dim]
                    # Only ONE unsqueeze so mod stays 4-D and broadcasts with e
                    # along the L dimension.  Two unsqueezes would produce a 5-D
                    # tensor [1,1,1,6,dim] whose addition with 4-D e yields
                    # [1,1,L,6,dim], causing chunk(dim=chunk_dim) to split the
                    # sequence axis instead of the modulation axis.
                    mod = self.modulation.unsqueeze(0).to(e.dtype)
                    e_combined = (mod + e).chunk(num_chunks, dim=chunk_dim)
                    # Each p is [..., 1, dim] -> squeeze the chunk dim to get [..., dim] for per-token apply
                    modulation_params = tuple(p.squeeze(chunk_dim) for p in e_combined)
                else:
                    e_combined = (self.modulation + e).chunk(num_chunks, dim=1)
                    modulation_params = e_combined
        else:
            modulation_params = self.modulation_plugin.chunk_modulation_params(e)
        
        # Verify modulation params are float32
        if len(modulation_params) > 0:
            assert modulation_params[0].dtype == torch.float32, "Modulation params must be float32"
            if per_position and modulation_params[0].dim() != 3:
                if modulation_params[0].dim() == 4 and modulation_params[0].shape[0] == 1:
                    modulation_params = tuple(p.squeeze(0) for p in modulation_params)
                elif modulation_params[0].dim() == 5:
                    # 5D [1, 1, L, 6, dim]: chunk on dim with size 6, squeeze to 3D [B, L, dim], then pad L to x.shape[1]
                    p0 = modulation_params[0]
                    chunk_dim = next((i for i in range(p0.dim()) if p0.shape[i] == num_chunks), 3)
                    params_list = list(p0.chunk(num_chunks, dim=chunk_dim))
                    params_list = [p.squeeze(chunk_dim) for p in params_list]
                    while params_list[0].dim() > 3 and params_list[0].shape[0] == 1:
                        params_list = [p.squeeze(0) for p in params_list]
                    # Pad sequence dim to match x (e.g. backbone sent L_actual but x is padded to seq_len)
                    L_target = x.shape[1]
                    for i in range(len(params_list)):
                        if params_list[i].shape[1] < L_target:
                            params_list[i] = torch.nn.functional.pad(
                                params_list[i], (0, 0, 0, L_target - params_list[i].shape[1]))
                    modulation_params = tuple(params_list)
                else:
                    raise ValueError(
                        f"per_position modulation_params must be 3D [B,L,dim], got {modulation_params[0].shape}"
                    )

        # Self-attention with adaptive modulation
        x_norm1 = self.norm1(x)
        x_modulated = self.modulation_plugin.apply_self_attn_modulation(x_norm1, modulation_params)
        
        if self.use_rope:
            y_self_attn = self.self_attn(x_modulated, seq_lens, grid_sizes, freqs)
        else:
            # If no RoPE, we'd need a different self-attention interface
            # For now, we require RoPE for DiT models
            raise NotImplementedError("DiT without RoPE is not yet implemented")
        
        x = self.modulation_plugin.apply_self_attn_gate(x, y_self_attn, modulation_params)
        
        # Cross-attention (if enabled)
        if self.use_cross_attn:
            if context is None:
                raise ValueError("context must be provided when use_cross_attn=True")

            x_norm3 = self.norm3(x)
            if self.added_kv_proj_dim is not None:
                if context_image is None:
                    raise ValueError(
                        "context_image must be provided when added_kv_proj_dim is set (I2V cross-attention)"
                    )
                y_cross_attn = self.cross_attn(
                    x_norm3,
                    context,
                    context_lens,
                    context_image,
                    context_image_lens,
                )
            else:
                # T2V: ignore optional context_image if callers pass a unified kwargs dict
                y_cross_attn = self.cross_attn(x_norm3, context, context_lens)
            x = x + y_cross_attn
        
        # Feed-forward network with adaptive modulation
        x_norm2 = self.norm2(x)
        x_modulated_ffn = self.modulation_plugin.apply_ffn_modulation(x_norm2, modulation_params)
        y_ffn = self.ffn(x_modulated_ffn)
        x = self.modulation_plugin.apply_ffn_gate(x, y_ffn, modulation_params)
        
        return x


def create_wan_dit_block(
    dim: int,
    num_heads: int = 12,
    ffn_dim: int = 8960,
    attention_type: str = 'sdpa',
    qk_norm: bool = True,
    cross_attn_norm: bool = False,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    eps: float = 1e-6,
) -> GenericDiTTransformerBlock:
    """
    Factory function to create a WAN DiT-style transformer block.
    
    This is a convenience function that creates a GenericDiTTransformerBlock
    with WAN-specific configuration (AdaLN-Zero modulation).
    
    Args:
        dim: Model dimension
        num_heads: Number of attention heads
        ffn_dim: FFN hidden dimension
        attention_type: Attention backend ('flash', 'sdpa', 'vanilla')
        qk_norm: Whether to apply QK normalization
        cross_attn_norm: Whether to normalize before cross-attention
        dropout: Dropout rate
        window_size: Window size for local attention
        eps: Epsilon for normalization
        
    Returns:
        GenericDiTTransformerBlock configured for WAN DiT
    """
    return GenericDiTTransformerBlock(
        dim=dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        modulation_type='adaln_zero',  # WAN uses AdaLN-Zero
        attention_type=attention_type,
        norm_type='layer_norm',  # WAN uses LayerNorm
        use_cross_attn=True,
        use_rope=True,
        qk_norm=qk_norm,
        cross_attn_norm=cross_attn_norm,
        dropout=dropout,
        window_size=window_size,
        eps=eps,
    )


def create_wan_i2v_dit_block(
    dim: int,
    num_heads: int = 12,
    ffn_dim: int = 8960,
    attention_type: str = "sdpa",
    qk_norm: bool = True,
    cross_attn_norm: bool = False,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    eps: float = 1e-6,
    added_kv_proj_dim: int = 5120,
) -> GenericDiTTransformerBlock:
    """
    WAN I2V DiT block: same as :func:`create_wan_dit_block` but with dual-KV cross-attention.

    ``added_kv_proj_dim`` matches Diffusers ``WanAttention.added_kv_proj_dim`` (image token width
    after conditioning embed, typically equal to ``dim``).
    """
    return GenericDiTTransformerBlock(
        dim=dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        modulation_type="adaln_zero",
        attention_type=attention_type,
        norm_type="layer_norm",
        use_cross_attn=True,
        use_rope=True,
        qk_norm=qk_norm,
        cross_attn_norm=cross_attn_norm,
        dropout=dropout,
        window_size=window_size,
        eps=eps,
        added_kv_proj_dim=added_kv_proj_dim,
    )


def create_pixart_dit_block(
    dim: int,
    num_heads: int = 12,
    ffn_dim: int = 8960,
    attention_type: str = 'sdpa',
    qk_norm: bool = True,
    dropout: float = 0.0,
    eps: float = 1e-6,
) -> GenericDiTTransformerBlock:
    """
    Factory function to create a PixArt-style transformer block.
    
    Args:
        dim: Model dimension
        num_heads: Number of attention heads
        ffn_dim: FFN hidden dimension
        attention_type: Attention backend
        qk_norm: Whether to apply QK normalization
        dropout: Dropout rate
        eps: Epsilon for normalization
        
    Returns:
        GenericDiTTransformerBlock configured for PixArt
    """
    return GenericDiTTransformerBlock(
        dim=dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        modulation_type='adaln_single',  # PixArt uses AdaLN-Single
        attention_type=attention_type,
        norm_type='layer_norm',
        use_cross_attn=True,
        use_rope=False,  # PixArt uses different positional encoding
        qk_norm=qk_norm,
        cross_attn_norm=False,
        dropout=dropout,
        window_size=(-1, -1),
        eps=eps,
    )
