# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 VAE backbone.

Mirrors the reference ``Wan2_2_VAE`` (``wan/modules/vae2_2.py``) architecture
using the reusable primitives in :mod:`holocron.modules.vae`:

- Pixel-space ``patchify(x, 2)`` wraps the encoder (and ``unpatchify`` the
  decoder head) to reach the advertised 16x16x4 compression ratio.
- Asymmetric channel widths: encoder base ``dim=160``, decoder base ``dim=256``.
- Down/Up stages built from :class:`~holocron.modules.vae.Down_ResidualBlock` /
  :class:`~holocron.modules.vae.Up_ResidualBlock` with averaging shortcuts.
- 48-channel latents. ``encode`` returns pre-scaled ``mu`` directly (the
  reference bakes the scale into ``encode`` and the inverse into ``decode``).
- ``temperal_downsample = [False, True, True]`` for TI2V-5B (stage 0 keeps T,
  stages 1/2 halve T, stage 3 no resample). ``temperal_upsample`` is the
  reverse.
- Causal feature caching (``feat_cache`` / ``feat_idx``) is required for
  temporal up/downsampling and must wrap the full encode/decode calls.

Checkpoint key layout (verified against ``Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth``,
196 keys):

::

  conv1.{weight,bias}                          # top-level CausalConv3d(z_dim*2, z_dim*2, 1)
  conv2.{weight,bias}                          # top-level CausalConv3d(z_dim, z_dim, 1)
  encoder.conv1.{weight,bias}                  # CausalConv3d(12, enc_dim, 3, pad=1)
  encoder.downsamples.{0..3}.downsamples.N.*   # ResidualBlock or Wan22Resample
  encoder.middle.{0,2}.*                       # ResidualBlock
  encoder.middle.1.*                           # AttentionBlock
  encoder.head.0.gamma                         # RMSNorm(dim=enc_dim*4, images=False)
  encoder.head.2.{weight,bias}                 # CausalConv3d(enc_dim*4, z_dim*2, 3, pad=1)
  decoder.conv1.{weight,bias}                  # CausalConv3d(z_dim, dec_dim*4, 3, pad=1)
  decoder.middle.{0,2}.*                       # ResidualBlock
  decoder.middle.1.*                           # AttentionBlock
  decoder.upsamples.{0..3}.upsamples.N.*       # ResidualBlock or Wan22Resample
  decoder.head.0.gamma
  decoder.head.2.{weight,bias}                 # CausalConv3d(dec_dim, 12, 3, pad=1)

``AvgDown3D`` / ``DupUp3D`` are parameter-free so they add no state dict keys.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from holocron.modules.vae import (
    AttentionBlock,
    CACHE_T,
    CausalConv3d,
    Down_ResidualBlock,
    RMSNorm,
    ResidualBlock,
    Up_ResidualBlock,
    patchify,
    unpatchify,
)


def _count_causal_conv(module: nn.Module) -> int:
    """Count the number of ``CausalConv3d`` children (including nested)."""
    return sum(1 for m in module.modules() if isinstance(m, CausalConv3d))


class Wan22Encoder3d(nn.Module):
    """Wan2.2 encoder: ``conv1 -> down stages -> middle -> head``.

    Produces ``z_dim*2`` channels (mu + log_var concatenated); the enclosing
    backbone drops ``log_var`` and applies the latent scale.
    """

    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 48,
        dim_mult: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: Tuple[bool, ...] = (False, True, True),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.temperal_downsample = list(temperal_downsample)

        # ``encoder.conv1`` takes 12 = 3 * patch^2 channels from the patchify
        # wrapper applied in the backbone's ``encode``.
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        downsamples: List[nn.Module] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = (
                temperal_downsample[i]
                if i < len(temperal_downsample)
                else False
            )
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]

        # conv1 with cache
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :]
                        .unsqueeze(2)
                        .to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # downsample stages
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # middle (ResidualBlock uses cache; AttentionBlock does not)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # head (CausalConv3d uses cache)
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Wan22Decoder3d(nn.Module):
    """Wan2.2 decoder: ``conv1 -> middle -> up stages -> head``.

    ``first_chunk`` is threaded into each :class:`Up_ResidualBlock` so the very
    first latent-frame decode trims the leading ``factor_t - 1`` prefix frames
    introduced by the :class:`~holocron.modules.vae.DupUp3D` shortcut.
    """

    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_upsample: Tuple[bool, ...] = (True, True, False),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.temperal_upsample = list(temperal_upsample)

        # Dims walk from the deepest stage down to the shallowest.
        dims = [
            dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]
        ]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        upsamples: List[nn.Module] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = (
                temperal_upsample[i] if i < len(temperal_upsample) else False
            )
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :]
                        .unsqueeze(2)
                        .to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Wan22VAEBackbone(nn.Module):
    """Wan2.2 TI2V-5B VAE backbone (encoder + decoder + top-level 1x1 convs).

    Args:
        z_dim: Latent channel count. Defaults to 48 (Wan2.2 TI2V-5B).
        enc_dim: Encoder base channel width. Defaults to 160.
        dec_dim: Decoder base channel width. Defaults to 256.
        dim_mult: Stage multipliers. Defaults to ``(1, 2, 4, 4)``.
        num_res_blocks: ResidualBlocks per down stage (up stages use
            ``num_res_blocks + 1``). Defaults to 2.
        temperal_downsample: Per-stage flag for temporal halving in the
            encoder. Defaults to ``(False, True, True)`` to match the Wan2.2
            TI2V-5B checkpoint layout. ``temperal_upsample`` is derived as the
            reverse.
        dropout: Dropout inside residual blocks.
        patch_size: Pixel-space patchify size applied before the encoder and
            reversed after the decoder. Defaults to 2.
    """

    def __init__(
        self,
        z_dim: int = 48,
        enc_dim: int = 160,
        dec_dim: int = 256,
        dim_mult: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: Tuple[bool, ...] = (False, True, True),
        dropout: float = 0.0,
        patch_size: int = 2,
        **_: object,  # absorb Hydra-only extras (lr, weight_decay, etc.)
    ):
        super().__init__()
        self.z_dim = z_dim
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.temperal_downsample = list(temperal_downsample)
        self.temperal_upsample = self.temperal_downsample[::-1]
        self.patch_size = patch_size

        self.encoder = Wan22Encoder3d(
            dim=enc_dim,
            z_dim=z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_downsample=temperal_downsample,
            dropout=dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Wan22Decoder3d(
            dim=dec_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_upsample=self.temperal_upsample,
            dropout=dropout,
        )

        self._clear_cache()

    def _clear_cache(self) -> None:
        """Reset both the encoder- and decoder-side feature caches."""
        self._enc_conv_num = _count_causal_conv(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map: List = [None] * self._enc_conv_num

        self._dec_conv_num = _count_causal_conv(self.decoder)
        self._dec_conv_idx = [0]
        self._dec_feat_map: List = [None] * self._dec_conv_num

    def encode(
        self,
        x: torch.Tensor,
        scale: List,
    ) -> torch.Tensor:
        """Encode a pixel-space video clip to scaled latent ``mu``.

        Args:
            x: ``[B, 3, F, H, W]`` video tensor in roughly ``[-1, 1]``. ``H``
                and ``W`` must be divisible by ``patch_size * spatial_stride``
                (i.e. 16 for TI2V-5B).
            scale: Two-element list ``[mean, 1/std]`` with length matching
                ``z_dim``. Each element may be a scalar or a rank-1 tensor
                broadcastable against ``[1, z_dim, 1, 1, 1]``.

        Returns:
            Scaled latent ``mu`` with shape ``[B, z_dim, F_lat, H_lat, W_lat]``
            where ``F_lat = 1 + (F - 1) // 4`` and spatial dims are ``/16``.
        """
        self._clear_cache()
        x = patchify(x, self.patch_size)
        t = x.shape[2]
        num_chunks = 1 + (t - 1) // 4

        outs = []
        for i in range(num_chunks):
            self._enc_conv_idx = [0]
            if i == 0:
                chunk = x[:, :, :1, :, :]
            else:
                chunk = x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :]
            out_chunk = self.encoder(
                chunk,
                feat_cache=self._enc_feat_map,
                feat_idx=self._enc_conv_idx,
            )
            outs.append(out_chunk)
        out = torch.cat(outs, dim=2)

        mu, _log_var = self.conv1(out).chunk(2, dim=1)

        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(
                1, self.z_dim, 1, 1, 1
            )
        else:
            mu = (mu - scale[0]) * scale[1]

        self._clear_cache()
        return mu

    def decode(
        self,
        z: torch.Tensor,
        scale: List,
    ) -> torch.Tensor:
        """Decode a scaled latent back to pixel space.

        One latent frame is processed per iteration so the causal decoder
        reuses its feature cache (``first_chunk=True`` on iteration 0 drops
        the leading prefix introduced by :class:`~holocron.modules.vae.DupUp3D`).
        """
        self._clear_cache()
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(
                1, self.z_dim, 1, 1, 1
            )
        else:
            z = z / scale[1] + scale[0]

        iter_ = z.shape[2]
        x = self.conv2(z)

        outs = []
        for i in range(iter_):
            self._dec_conv_idx = [0]
            out_chunk = self.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=self._dec_feat_map,
                feat_idx=self._dec_conv_idx,
                first_chunk=(i == 0),
            )
            outs.append(out_chunk)
        out = torch.cat(outs, dim=2)
        out = unpatchify(out, self.patch_size)

        self._clear_cache()
        return out

    def forward(
        self,
        x: torch.Tensor,
        scale: Optional[List] = None,
    ) -> torch.Tensor:
        """Encode-decode round-trip. Scale defaults to no-op ``[0, 1]``."""
        if scale is None:
            scale = [0.0, 1.0]
        mu = self.encode(x, scale)
        return self.decode(mu, scale)


__all__ = ["Wan22Encoder3d", "Wan22Decoder3d", "Wan22VAEBackbone"]
