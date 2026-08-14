# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Down/Up residual blocks with averaging shortcuts for high-compression video VAEs.

These blocks are introduced in the Wan2.2 VAE to support the 16x16x4 compression
ratio. Each stage of the encoder/decoder wraps a chain of
:class:`~holocron.modules.vae.residual.ResidualBlock` + optional
:class:`Wan22Resample` with an averaging shortcut path:

- Down path: ``AvgDown3D`` averages (t, h, w) in blocks and group-reduces
  channels, providing a downsampling-aware residual.
- Up path: ``DupUp3D`` duplicates along (t, h, w) via permutation and a repeat
  along the channel axis, with optional first-chunk trimming.

Checkpoint key layout (must match Wan2.2 reference exactly):
- ``avg_shortcut.*`` (module ``AvgDown3D`` / ``DupUp3D`` — no trainable params)
- ``downsamples.N.*`` / ``upsamples.N.*`` (sequential of ``ResidualBlock``'s
  plus an optional trailing ``Wan22Resample``)

The blocks honor the cache protocol (``feat_cache``, ``feat_idx``) used by
:mod:`holocron.modules.vae.causal_conv` so chunk-based encode/decode works
end-to-end.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .causal_conv import CausalConv3d, CACHE_T
from .residual import ResidualBlock


class Wan22Resample(nn.Module):
    """Wan2.2-flavored spatial / spatial-temporal resample.

    Differs from :class:`holocron.modules.vae.resampling.Resample` (which halves
    channels on upsample for Wan2.1): here every mode keeps channel count the
    same. The enclosing ``Up_ResidualBlock`` is responsible for any dim
    changes via its ``ResidualBlock`` chain.

    Four modes:
    - ``upsample2d``: 2x spatial upsample, channels preserved.
    - ``upsample3d``: same as ``upsample2d`` + a causal ``time_conv(dim, 2*dim)``
      that doubles the temporal axis.
    - ``downsample2d``: 2x spatial downsample via ``ZeroPad2d((0,1,0,1))`` +
      ``stride=(2,2)`` conv.
    - ``downsample3d``: ``downsample2d`` + a strided causal ``time_conv`` that
      halves the temporal axis.
    """

    def __init__(self, dim: int, mode: str):
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        ), f"unknown resample mode: {mode}"
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0)
            )
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )
        else:
            self.resample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        b, c, t, h, w = x.size()

        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if (
                        cache_x.shape[2] < 2
                        and feat_cache[idx] is not None
                        and feat_cache[idx] != "Rep"
                    ):
                        cache_x = torch.cat(
                            [
                                feat_cache[idx][:, :, -1, :, :]
                                .unsqueeze(2)
                                .to(cache_x.device),
                                cache_x,
                            ],
                            dim=2,
                        )
                    if (
                        cache_x.shape[2] < 2
                        and feat_cache[idx] is not None
                        and feat_cache[idx] == "Rep"
                    ):
                        cache_x = torch.cat(
                            [
                                torch.zeros_like(cache_x).to(cache_x.device),
                                cache_x,
                            ],
                            dim=2,
                        )
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack(
                        (x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3
                    )
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(
                        torch.cat(
                            [feat_cache[idx][:, :, -1:, :, :], x], dim=2
                        )
                    )
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x

    # Helper weight initializers (used by downstream VAE wrappers).
    def init_weight(self, conv: nn.Module) -> None:
        conv_weight = conv.weight.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, _, _, _ = conv_weight.size()
        init_matrix = torch.eye(c1, c2)
        nn.init.zeros_(conv_weight)
        conv_weight.data[:, :, 1, 0, 0] = init_matrix
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv: nn.Module) -> None:
        conv_weight = conv.weight.data.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, _, _, _ = conv_weight.size()
        init_matrix = torch.eye(c1 // 2, c2)
        conv_weight[: c1 // 2, :, -1, 0, 0] = init_matrix
        conv_weight[c1 // 2 :, :, -1, 0, 0] = init_matrix
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, mode={self.mode}"


class AvgDown3D(nn.Module):
    """Channel-grouped average-pool shortcut for the encoder Down stages.

    Pads ``T`` to a multiple of ``factor_t``, reshapes ``(B, C, T, H, W)`` into
    per-block groups of ``factor_t * factor_s * factor_s`` voxels, and then
    group-averages across the fine axis to produce ``(B, out_channels, T',
    H', W')`` where ``T' = T // factor_t`` etc. No trainable parameters.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0, (
            f"AvgDown3D: in_channels*factor ({in_channels}*{self.factor}) "
            f"must be divisible by out_channels ({out_channels})"
        )
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x

    def extra_repr(self) -> str:
        return (
            f"in={self.in_channels}, out={self.out_channels}, "
            f"factor_t={self.factor_t}, factor_s={self.factor_s}"
        )


class DupUp3D(nn.Module):
    """Channel-repeat broadcast shortcut for the decoder Up stages.

    Symmetric to :class:`AvgDown3D`: repeats each input channel
    ``out_channels * factor / in_channels`` times, reshapes into a block grid,
    and permutes / reshapes out to ``(B, out_channels, T*factor_t, H*factor_s,
    W*factor_s)``. When ``first_chunk=True`` the first ``factor_t - 1``
    temporal prefix frames are dropped, matching the causal decoder's handling
    of the leading latent frame.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0, (
            f"DupUp3D: out_channels*factor ({out_channels}*{self.factor}) "
            f"must be divisible by in_channels ({in_channels})"
        )
        self.repeats = out_channels * self.factor // in_channels

    def forward(
        self, x: torch.Tensor, first_chunk: bool = False
    ) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x

    def extra_repr(self) -> str:
        return (
            f"in={self.in_channels}, out={self.out_channels}, "
            f"factor_t={self.factor_t}, factor_s={self.factor_s}"
        )


class Down_ResidualBlock(nn.Module):
    """One encoder stage: parallel ``ResidualBlock`` chain + ``AvgDown3D`` shortcut.

    Children (for checkpoint compatibility):
    - ``avg_shortcut``: :class:`AvgDown3D` (``factor_t=2`` iff temporal
      downsample, ``factor_s=2`` iff spatial downsample).
    - ``downsamples``: ``nn.Sequential(ResidualBlock x mult [, Wan22Resample])``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        downsamples: List[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            downsamples.append(ResidualBlock(cur, out_dim, dropout))
            cur = out_dim

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Wan22Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    """One decoder stage: parallel ``ResidualBlock`` chain + optional ``DupUp3D``.

    Children (for checkpoint compatibility):
    - ``avg_shortcut``: :class:`DupUp3D` when ``up_flag=True`` else ``None``
      (``ModuleList`` / missing attribute not used; absent keys).
    - ``upsamples``: ``nn.Sequential(ResidualBlock x mult [, Wan22Resample])``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ):
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        upsamples: List[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            upsamples.append(ResidualBlock(cur, out_dim, dropout))
            cur = out_dim

        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Wan22Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List] = None,
        feat_idx: Optional[List[int]] = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        return x_main


__all__ = [
    "Wan22Resample",
    "AvgDown3D",
    "DupUp3D",
    "Down_ResidualBlock",
    "Up_ResidualBlock",
]
