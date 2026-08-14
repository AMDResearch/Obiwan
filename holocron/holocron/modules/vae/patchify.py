# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Pixel-space patchification for high-compression video VAEs.

The Wan2.2 VAE applies a ``patch_size=2`` 2D pixel patchify before the encoder and
an inverse unpatchify after the decoder head. This lifts the effective
spatial compression from 8x to 16x (and in combination with the DiT's own 2x2
patch embedding, yields the 32x total spatial compression advertised by the
model card).

The operations are:
- ``patchify(x, p)``: ``b c (h p) (w p) -> b (c p p) h w``
- ``unpatchify(x, p)``: inverse

Both support 4D (single-frame) and 5D (video with time dim) inputs.
"""

from __future__ import annotations

import torch
from einops import rearrange


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Fold ``patch_size`` x ``patch_size`` spatial tiles into the channel axis.

    Args:
        x: 4D ``[B, C, H, W]`` or 5D ``[B, C, F, H, W]`` tensor. ``H`` and ``W``
            must be divisible by ``patch_size``.
        patch_size: Spatial patch size. Passing ``1`` returns ``x`` unchanged.

    Returns:
        Tensor with ``C * patch_size^2`` channels and spatial dims divided by
        ``patch_size``. For 5D input the temporal axis ``F`` is preserved.
    """
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(
            x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size
        )
    if x.dim() == 5:
        return rearrange(
            x,
            "b c f (h q) (w r) -> b (c r q) f h w",
            q=patch_size,
            r=patch_size,
        )
    raise ValueError(
        f"patchify expects a 4D or 5D tensor, got shape {tuple(x.shape)}"
    )


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Inverse of :func:`patchify`.

    Args:
        x: 4D ``[B, C, H, W]`` or 5D ``[B, C, F, H, W]`` tensor. ``C`` must be
            divisible by ``patch_size^2``.
        patch_size: Spatial patch size. Passing ``1`` returns ``x`` unchanged.

    Returns:
        Tensor with channels reduced by ``patch_size^2`` and spatial dims
        multiplied by ``patch_size``.
    """
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(
            x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size
        )
    if x.dim() == 5:
        return rearrange(
            x,
            "b (c r q) f h w -> b c f (h q) (w r)",
            q=patch_size,
            r=patch_size,
        )
    raise ValueError(
        f"unpatchify expects a 4D or 5D tensor, got shape {tuple(x.shape)}"
    )


__all__ = ["patchify", "unpatchify"]
