#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 Diffusion Transformer Backbone - REFACTORED to use generic DiT blocks.

This version maintains 100% checkpoint compatibility while using the generic
GenericDiTTransformerBlock from holocron.modules.transformer for better
code organization and reusability across different DiT architectures.

Changes from previous version:
- Uses GenericDiTTransformerBlock with AdaLN-Zero modulation
- Maintains exact same forward pass logic and checkpoint naming
- All modulation logic now handled by modulation plugin
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.amp as amp
from typing import List, Optional

# Import RoPE from common modules
from holocron.modules.positional.rope import rope_params, rope_apply

# Import common LayerNorm for Head
from holocron.modules.transformer.layer_norm import LayerNorm

# Import Generic DiT transformer block
from holocron.modules.transformer.dit_block import create_wan_dit_block, create_wan_i2v_dit_block


def sinusoidal_embedding_1d(dim, position):
    """Create sinusoidal embeddings for timestep encoding."""
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


# WanLayerNorm is a custom layer norm that matches the checkpoint naming
# We keep this for backward compatibility with Head class
class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x.float()).type_as(x)


class WanI2VImgEmb(nn.Module):
    """
    CLIP token projector for Wan I2V — matches Wan ``MLPProj`` / hub keys ``img_emb.proj.*``.

    Structure: LayerNorm → Linear → GELU → Linear → LayerNorm (see Wan-Video/Wan2.1 ``wan/modules/model.py``).
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, in_features),
            nn.GELU(),
            nn.Linear(in_features, out_features),
            nn.LayerNorm(out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Head(nn.Module):
    """Output head with AdaLN modulation - DiT-specific, not refactored."""

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim_total = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim_total)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape ``[B, L1, C]``.
            e(Tensor): Per-batch modulation ``[B, C]`` (kenobi WANT2V scalar
                timestep path) OR per-position modulation ``[B, L, C]``
                where ``L`` matches ``L1`` (Yoda WAN2.1 diffusion-forcing
                per-frame timestep path). For ``[B, C]`` the modulation
                broadcasts over the sequence axis. For ``[B, L, C]`` it is
                applied per-position. Both paths share the same parameters
                (``self.modulation``, ``self.norm``, ``self.head``) and run
                inside an fp32 autocast scope to preserve numerical parity
                with the rest of the DiT head.
        """
        assert e.dtype == torch.float32
        if e.dim() not in (2, 3):
            raise ValueError(
                f"Head.forward expects e of shape [B, C] or [B, L, C]; got "
                f"{tuple(e.shape)}"
            )
        dev_type = "cuda" if x.is_cuda else "cpu"
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            if e.dim() == 2:
                # [B, C] -> ((1, 2, C) + (B, 1, C)).chunk -> two [B, 1, C].
                shift, scale = (
                    self.modulation + e.unsqueeze(1)
                ).chunk(2, dim=1)
            else:
                # [B, L, C] -> ((1, 1, 2, C) + (B, L, 1, C)).chunk -> two
                # [B, L, 1, C]; squeeze the chunk axis back out so the
                # downstream norm * (1 + scale) + shift broadcasts cleanly
                # against x: [B, L, C].
                mod = self.modulation.unsqueeze(0)
                shift, scale = (
                    mod + e.unsqueeze(2)
                ).chunk(2, dim=2)
                shift = shift.squeeze(2)
                scale = scale.squeeze(2)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class WanDiTBackbone(nn.Module):
    """
    WAN2.1 Diffusion Transformer Backbone - REFACTORED VERSION.
    
    Now uses GenericDiTTransformerBlock with AdaLN-Zero modulation:
    - Pluggable modulation strategy (AdaLN-Zero for WAN)
    - Common attention plugins (Flash/SDPA/Vanilla)
    - RoPE from holocron.modules.positional
    
    Maintains 100% checkpoint compatibility with original implementation.
    """
    
    def __init__(
        self, 
        # backbone parameters
        dim: int = 2048,
        num_layers: int = 32,
        num_heads: int = 16,
        ffn_dim: int = 8192,
        freq_dim: int = 256,
        dropout: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        attention_type: str = 'sdpa',  # 'flash', 'sdpa', 'vanilla'
        # Text processing
        text_dim: int = 4096,
        text_len: int = 512,
        # Patch and input/output parameters
        in_dim: int = 16,
        out_dim: int = 16,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        num_train_timesteps: int = 1000,
        eps: float = 1e-6,
        # I2V (Wan image-to-video)
        i2v: bool = False,
        image_dim: int = 1280,
        image_seq_len: int = 257,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.dropout = dropout
        self.text_dim = text_dim
        self.text_len = text_len
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.attention_type = attention_type
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.num_train_timesteps = num_train_timesteps
        self.eps = eps
        self.i2v = i2v
        self.image_dim = image_dim
        self.image_seq_len = image_seq_len
        self.added_kv_proj_dim = added_kv_proj_dim if added_kv_proj_dim is not None else dim

        # Patch embedding
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)

        # Text embedding
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim),
        )

        # Raw CLIP tokens -> DiT dim (Wan hub key prefix ``img_emb``; same role as T5 -> text_embedding)
        self.img_emb: Optional[WanI2VImgEmb]
        if i2v:
            self.img_emb = WanI2VImgEmb(self.image_dim, dim)
        else:
            self.img_emb = None

        # Time embedding and projection
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        
        # Time projection
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        
        # Blocks - T2V: GenericDiTTransformerBlock; I2V: dual-KV cross-attention factory
        if i2v:
            self.blocks = nn.ModuleList([
                create_wan_i2v_dit_block(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    attention_type=attention_type,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    dropout=dropout,
                    window_size=window_size,
                    eps=eps,
                    added_kv_proj_dim=self.added_kv_proj_dim,
                )
                for _ in range(num_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                create_wan_dit_block(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    attention_type=attention_type,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    dropout=dropout,
                    window_size=window_size,
                    eps=eps,
                )
                for _ in range(num_layers)
            ])
        
        # Head
        self.head = Head(dim, out_dim=out_dim, patch_size=patch_size, eps=eps)
        
        # Frequencies - using rope_params from common modules
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ], dim=1)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize model parameters using Xavier initialization matching original WAN."""
        # Basic init - Xavier for most layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        if self.img_emb is not None:
            for m in self.img_emb.proj.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # Init output layer to zero
        nn.init.zeros_(self.head.head.weight)
    
    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (Tensor):
                Batched patchified features with shape [B, L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H, W]
        """
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out
    
    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        context_image: Optional[List[torch.Tensor]] = None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, text_dim] (raw T5 features)
            seq_len (`int`):
                Maximum sequence length for positional encoding
            context_image (List[Tensor], optional):
                Per-sample raw CLIP vision tokens [L_img, image_dim] when ``i2v`` is True

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H, W]
        """
        # params
        device = self.patch_embedding.weight.device
        dev_type = "cuda" if device.type == "cuda" else "cpu"
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if self.i2v:
            if context_image is None:
                raise ValueError("context_image is required when backbone i2v=True")
            if self.img_emb is None:
                raise RuntimeError("i2v backbone missing img_emb")
        elif context_image is not None:
            raise ValueError("context_image was passed but backbone i2v=False")

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]).to(device)
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long).to(device)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        with amp.autocast(device_type=dev_type, dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context (raw T5 -> text_embedding -> dim)
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
        )

        if self.i2v:
            assert context_image is not None
            context_img = self.img_emb(
                torch.stack([
                    torch.cat([
                        u,
                        u.new_zeros(self.image_seq_len - u.size(0), u.size(1)),
                    ])
                    for u in context_image
                ])
            )
            kwargs["context_image"] = context_img
            kwargs["context_image_lens"] = None

        for block in self.blocks:
            x = block(x, **kwargs)

        # head
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]
