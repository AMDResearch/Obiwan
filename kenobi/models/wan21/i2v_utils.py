# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Utilities for WAN image-to-video latent conditioning (36-channel DiT input).

Layout: ``torch.cat([noise_16, mask_4, video_cond_16], dim=1)`` on the channel axis,
matching the native Wan I2V ``in_dim=36`` convention (see Diffusers ``WanTransformer3DModel``).
"""

from __future__ import annotations

from typing import Tuple

import torch


def build_wan_i2v_latent_input(
    noise_16: torch.Tensor,
    mask_latents: torch.Tensor,
    video_cond_latents: torch.Tensor,
) -> torch.Tensor:
    """
    Concatenate I2V latent planes along the channel dimension.

    Args:
        noise_16: Gaussian noise [B, 16, T, H, W]
        mask_latents: Mask / control channels [B, 4, T, H, W]
        video_cond_latents: Encoded conditioning video [B, 16, T, H, W]

    Returns:
        Tensor [B, 36, T, H, W]
    """
    if noise_16.shape[1] != 16:
        raise ValueError(f"noise_16 must have 16 channels, got {noise_16.shape[1]}")
    if mask_latents.shape[1] != 4:
        raise ValueError(f"mask_latents must have 4 channels, got {mask_latents.shape[1]}")
    if video_cond_latents.shape[1] != 16:
        raise ValueError(
            f"video_cond_latents must have 16 channels, got {video_cond_latents.shape[1]}"
        )
    def _spatial(x: torch.Tensor):
        return x.shape[0], x.shape[2], x.shape[3], x.shape[4]

    if _spatial(noise_16) != _spatial(mask_latents) or _spatial(noise_16) != _spatial(video_cond_latents):
        raise ValueError(
            "noise_16, mask_latents, and video_cond_latents must share batch and spatial shape"
        )
    return torch.cat([noise_16, mask_latents, video_cond_latents], dim=1)


def first_frame_video_tensor(
    first_frame_n11: torch.Tensor,
    num_frames: int,
) -> torch.Tensor:
    """
    Build a video tensor [B, 3, F, H, W] with the first frame set and remaining frames zero.

    Args:
        first_frame_n11: First frame [B, 3, H, W] in approximately [-1, 1]
        num_frames: Target frame count F (full video length before VAE stride)
    """
    if first_frame_n11.dim() != 4 or first_frame_n11.shape[1] != 3:
        raise ValueError("first_frame_n11 must be [B, 3, H, W]")
    b, _, h, w = first_frame_n11.shape
    vid = first_frame_n11.new_zeros(b, 3, num_frames, h, w)
    vid[:, :, 0] = first_frame_n11
    return vid


def latent_mask_first_frame(
    batch: int,
    latent_shape: Tuple[int, int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Simple latent-space mask: mark the first latent time index on all 4 mask channels.

    This is a minimal stand-in for the full Wan I2V mask schedule; replace with the exact
    schedule from the reference implementation when bit-matching outputs.
    """
    t, h, w = latent_shape
    m = torch.zeros(batch, 4, t, h, w, device=device, dtype=dtype)
    m[:, :, 0, :, :] = 1.0
    return m
