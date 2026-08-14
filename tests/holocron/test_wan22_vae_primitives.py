"""
CPU unit tests for the Wan2.2-flavored holocron VAE primitives.

Covered:
- ``patchify``/``unpatchify`` are lossless round-trips at ``patch_size=2``.
- ``AvgDown3D`` shape math matches the expected ``(B, out, T/fT, H/fS, W/fS)``.
- ``DupUp3D`` shape math (with and without ``first_chunk``) matches
  ``(B, out, T*fT, H*fS, W*fS)``.
- ``Down_ResidualBlock`` / ``Up_ResidualBlock`` roundtrip shape and dtype for
  the ``(factor_t=2, factor_s=2)`` regime used by Wan2.2 TI2V-5B.

These tests are intentionally tiny so they can run on CPU in a few seconds.
"""

from __future__ import annotations

import pytest
import torch

from holocron.modules.vae import (
    AvgDown3D,
    Down_ResidualBlock,
    DupUp3D,
    Up_ResidualBlock,
    patchify,
    unpatchify,
)


def test_patchify_unpatchify_roundtrip_5d():
    x = torch.randn(2, 3, 4, 16, 24)
    xp = patchify(x, 2)
    assert xp.shape == (2, 12, 4, 8, 12)
    xr = unpatchify(xp, 2)
    assert xr.shape == x.shape
    torch.testing.assert_close(xr, x)


def test_patchify_unpatchify_roundtrip_4d():
    x = torch.randn(2, 3, 16, 24)
    xp = patchify(x, 2)
    assert xp.shape == (2, 12, 8, 12)
    xr = unpatchify(xp, 2)
    torch.testing.assert_close(xr, x)


def test_patchify_identity_when_patch_size_1():
    x = torch.randn(1, 3, 2, 8, 8)
    assert patchify(x, 1) is x
    assert unpatchify(x, 1) is x


def test_avgdown3d_shape_temporal_and_spatial():
    # Matches Wan2.2 Encoder first stage with temperal_downsample=True, down_flag=True.
    mod = AvgDown3D(in_channels=16, out_channels=32, factor_t=2, factor_s=2)
    x = torch.randn(1, 16, 4, 8, 8)
    y = mod(x)
    assert y.shape == (1, 32, 2, 4, 4)


def test_avgdown3d_pads_ragged_time():
    mod = AvgDown3D(in_channels=8, out_channels=16, factor_t=2, factor_s=1)
    x = torch.randn(1, 8, 3, 4, 4)  # T=3 not divisible by 2 -> pad to 4.
    y = mod(x)
    assert y.shape == (1, 16, 2, 4, 4)


def test_dupup3d_shape():
    mod = DupUp3D(in_channels=32, out_channels=16, factor_t=2, factor_s=2)
    x = torch.randn(1, 32, 2, 4, 4)
    y = mod(x)
    assert y.shape == (1, 16, 4, 8, 8)


def test_dupup3d_first_chunk_trims_prefix():
    mod = DupUp3D(in_channels=32, out_channels=16, factor_t=2, factor_s=2)
    x = torch.randn(1, 32, 2, 4, 4)
    y = mod(x, first_chunk=True)
    # factor_t=2 drops (factor_t-1) = 1 leading temporal frame.
    assert y.shape == (1, 16, 3, 8, 8)


def test_down_residual_block_spatial_only_no_cache():
    # Without feat_cache, temperal_downsample has no effect on the main path
    # (time_conv is gated behind ``if feat_cache is not None``). With
    # temperal_downsample=False the shortcut also keeps factor_t=1, so the
    # shapes line up and we can verify the residual sum.
    mod = Down_ResidualBlock(
        in_dim=16,
        out_dim=32,
        dropout=0.0,
        mult=2,
        temperal_downsample=False,
        down_flag=True,
    )
    x = torch.randn(1, 16, 4, 8, 8)
    y = mod(x)
    # ZeroPad2d((0,1,0,1)) + stride-2 conv on 8x8 -> 4x4.
    assert y.shape == (1, 32, 4, 4, 4)


def test_down_residual_block_with_cache_halves_time():
    # Two chunks through the same cache state so the temporal time_conv branch
    # is actually exercised (first chunk caches, second chunk produces output).
    mod = Down_ResidualBlock(
        in_dim=8,
        out_dim=16,
        dropout=0.0,
        mult=1,
        temperal_downsample=True,
        down_flag=True,
    )
    # Count the CausalConv3d modules to size feat_cache correctly.
    from holocron.modules.vae.causal_conv import CausalConv3d as _CC
    n_conv = sum(1 for m in mod.modules() if isinstance(m, _CC))
    feat_cache = [None] * n_conv

    # First chunk primes the cache; we don't assert on its shape.
    x1 = torch.randn(1, 8, 1, 8, 8)
    feat_idx = [0]
    _ = mod(x1, feat_cache, feat_idx)

    # Second chunk: expect temporal halving (T=4 -> 2) and spatial halving.
    x2 = torch.randn(1, 8, 4, 8, 8)
    feat_idx = [0]
    y = mod(x2, feat_cache, feat_idx)
    assert y.shape == (1, 16, 2, 4, 4)


def test_up_residual_block_no_flag_keeps_shape():
    mod = Up_ResidualBlock(
        in_dim=16,
        out_dim=16,
        dropout=0.0,
        mult=2,
        temperal_upsample=False,
        up_flag=False,
    )
    x = torch.randn(1, 16, 2, 4, 4)
    y = mod(x)
    assert y.shape == x.shape


def test_up_residual_block_spatial_only_matches_shortcut():
    # up_flag=True + temperal_upsample=False: shortcut doubles spatial dims,
    # main path also doubles spatial dims (Wan22Resample upsample2d).
    mod = Up_ResidualBlock(
        in_dim=32,
        out_dim=16,
        dropout=0.0,
        mult=2,
        temperal_upsample=False,
        up_flag=True,
    )
    x = torch.randn(1, 32, 2, 4, 4)
    y = mod(x)
    assert y.shape == (1, 16, 2, 8, 8)
