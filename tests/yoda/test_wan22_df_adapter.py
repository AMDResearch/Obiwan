"""
CPU unit tests for :class:`yoda.models.wan22_dfot.Wan22TI2VDFAdapter`.

Covers the two pieces of logic the adapter owns on top of
:class:`kenobi.models.wan22.dit.model.Wan22DiTModel`:

1. Per-frame ``k`` -> per-token timestep spatial expansion. Must match the
   ``(mask2 * t)[:, ::patch_h, ::patch_w].flatten()`` math in
   :func:`kenobi.models.wan22.ti2v.WanTI2V._run_denoise` byte-for-byte when
   the input ``k`` encodes the Stage-0 I2V pattern ``[-1, t, t, ..., t]``.
2. ``q_sample`` / ``get_snr`` passthrough to
   :class:`yoda.models.diffusion.ForwardDiffusion`.

These tests do not load any checkpoint weights; the DiT dependency is
replaced with a minimal stub that records the kwargs it was called with.
That keeps the suite CPU-only and under a second.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock

import pytest
import torch

from yoda.models.diffusion import ForwardDiffusion
from yoda.models.wan22.dit_adapter import Wan22TI2VDFAdapter


def _make_adapter(patch_size=(1, 2, 2), num_train_timesteps=1000):
    """Build an adapter with a stubbed DiT so shape tests stay CPU-only."""
    stub_dit = MagicMock()
    stub_dit.patch_size = patch_size
    stub_dit.num_train_timesteps = num_train_timesteps
    stub_dit.device = torch.device("cpu")
    stub_dit.dtype = torch.float32
    # Stand-in forward: return a list of zero tensors matching the input list.
    def _fake_forward(x, timesteps, text_embeddings, seq_len):
        stub_dit._last_call = dict(
            x=x, timesteps=timesteps, text_embeddings=text_embeddings, seq_len=seq_len,
        )
        return [torch.zeros_like(xi) for xi in x]
    stub_dit.side_effect = _fake_forward
    stub_dit.__call__ = _fake_forward
    # MagicMock() implements __call__ via side_effect naturally; ensure it.

    fd = ForwardDiffusion(timesteps=num_train_timesteps, schedule_type="cosine")
    return Wan22TI2VDFAdapter(dit_model=stub_dit, forward_diffusion=fd), stub_dit


# -- per-frame k -> per-token timestep -----------------------------------


def test_k_to_timestep_i2v_pattern_matches_kenobi():
    """The [-1, t, t, ..., t] pattern must produce the same token tensor kenobi
    builds via ``(mask2 * t)[:, ::ph, ::pw].flatten()``.
    """
    adapter, _ = _make_adapter(patch_size=(1, 2, 2))

    # Latent shape: [B=1, C=4, T_lat=6, H_lat=8, W_lat=8]
    B, T_lat, H_lat, W_lat = 1, 6, 8, 8
    seq_len = T_lat * (H_lat // 2) * (W_lat // 2)  # 6 * 4 * 4 = 96

    t_scalar = 500.0
    k = torch.tensor([[-1.0] + [t_scalar] * (T_lat - 1)], dtype=torch.float32)

    ts = adapter._k_to_per_token_timestep(
        k, T_lat=T_lat, H_lat=H_lat, W_lat=W_lat, seq_len=seq_len
    )
    assert ts.shape == (B, seq_len)

    # Reference: mask2-based construction (channel 0 = same for all channels).
    mask2 = torch.ones(T_lat, H_lat, W_lat)
    mask2[0] = 0.0
    ref = (mask2[:, ::2, ::2] * t_scalar).flatten().unsqueeze(0)
    assert torch.equal(ts, ref), f"adapter timestep != kenobi mask2 construction"


def test_k_to_timestep_pads_to_seq_len():
    """When the natural token count is below seq_len, we pad with the last
    per-sample column (which equals ``t`` in the Stage-0 pattern so kenobi's
    pad-with-t still coincides)."""
    adapter, _ = _make_adapter(patch_size=(1, 2, 2))

    B, T_lat, H_lat, W_lat = 1, 4, 6, 6
    # Natural count: 4 * 3 * 3 = 36. Pad up to 40.
    seq_len = 40

    t_scalar = 250.0
    k = torch.tensor([[-1.0] + [t_scalar] * (T_lat - 1)], dtype=torch.float32)
    ts = adapter._k_to_per_token_timestep(
        k, T_lat=T_lat, H_lat=H_lat, W_lat=W_lat, seq_len=seq_len
    )
    assert ts.shape == (B, seq_len)
    # Padding columns should equal the last token's value, which for this pattern is t.
    assert torch.all(ts[:, 36:] == t_scalar)


def test_k_to_timestep_clean_fill_value_is_zero_by_default():
    """``k < 0`` (clean convention) maps to 0 by default, matching kenobi's
    mask*t == 0 at the first temporal slot."""
    adapter, _ = _make_adapter(patch_size=(1, 2, 2))
    B, T_lat, H_lat, W_lat = 1, 3, 4, 4
    seq_len = T_lat * 2 * 2
    k = torch.tensor([[-1.0, 100.0, 200.0]])
    ts = adapter._k_to_per_token_timestep(
        k, T_lat=T_lat, H_lat=H_lat, W_lat=W_lat, seq_len=seq_len
    )
    # First 4 tokens (T=0) should be 0; next 4 should be 100; last 4 should be 200.
    assert torch.all(ts[0, 0:4] == 0.0)
    assert torch.all(ts[0, 4:8] == 100.0)
    assert torch.all(ts[0, 8:12] == 200.0)


def test_k_to_timestep_multi_batch():
    """Per-sample independence: B=2 with different ``k`` rows must produce
    different output rows."""
    adapter, _ = _make_adapter(patch_size=(1, 2, 2))
    T_lat, H_lat, W_lat = 2, 4, 4
    seq_len = T_lat * 2 * 2
    k = torch.tensor([[-1.0, 300.0], [-1.0, 700.0]])
    ts = adapter._k_to_per_token_timestep(
        k, T_lat=T_lat, H_lat=H_lat, W_lat=W_lat, seq_len=seq_len
    )
    assert ts.shape == (2, seq_len)
    assert torch.all(ts[0, 0:4] == 0.0)
    assert torch.all(ts[0, 4:8] == 300.0)
    assert torch.all(ts[1, 0:4] == 0.0)
    assert torch.all(ts[1, 4:8] == 700.0)


def test_k_to_timestep_rejects_wrong_shape():
    adapter, _ = _make_adapter()
    with pytest.raises(ValueError):
        adapter._k_to_per_token_timestep(
            torch.zeros(5), T_lat=5, H_lat=4, W_lat=4, seq_len=20
        )
    with pytest.raises(ValueError):
        adapter._k_to_per_token_timestep(
            torch.zeros(1, 3), T_lat=5, H_lat=4, W_lat=4, seq_len=20
        )


def test_custom_clean_fill_value():
    """If we ever need a non-zero clean marker (e.g. for context-hold experiments)
    the config is honored."""
    stub_dit = MagicMock()
    stub_dit.patch_size = (1, 2, 2)
    stub_dit.num_train_timesteps = 1000
    stub_dit.device = torch.device("cpu")
    stub_dit.dtype = torch.float32
    fd = ForwardDiffusion(timesteps=1000, schedule_type="cosine")
    adapter = Wan22TI2VDFAdapter(
        dit_model=stub_dit, forward_diffusion=fd, clean_fill_value=12.0,
    )

    k = torch.tensor([[-1.0, 500.0]])
    ts = adapter._k_to_per_token_timestep(
        k, T_lat=2, H_lat=2, W_lat=2, seq_len=2  # 2 * 1 * 1 = 2
    )
    assert torch.all(ts[0, 0:1] == 12.0)
    assert torch.all(ts[0, 1:2] == 500.0)


# -- forward end-to-end (mocked DiT) ------------------------------------


def test_forward_calls_backbone_with_expected_kwargs():
    """Tensor-in -> tensor-out; DiT receives list[z_i], per-token t, list[ctx]."""
    adapter, stub = _make_adapter(patch_size=(1, 2, 2))

    B, C, T_lat, H_lat, W_lat = 1, 4, 3, 4, 4
    z = torch.zeros(B, C, T_lat, H_lat, W_lat)
    k = torch.tensor([[-1.0, 500.0, 500.0]])
    text = torch.zeros(B, 8, 32)

    out = adapter(z=z, k=k, text_embeds=text)
    assert out.shape == z.shape

    call = stub._last_call
    # DiT should have been handed a list of tensors (1 element per batch).
    assert isinstance(call["x"], list) and len(call["x"]) == B
    assert call["x"][0].shape == (C, T_lat, H_lat, W_lat)
    # seq_len math: T_lat * H_lat/2 * W_lat/2 = 3 * 2 * 2 = 12
    assert call["seq_len"] == 12
    # Timesteps: [B, seq_len]; frame 0 row (4 tokens) == 0, rest == 500
    ts = call["timesteps"]
    assert ts.shape == (B, 12)
    assert torch.all(ts[:, 0:4] == 0.0)
    assert torch.all(ts[:, 4:12] == 500.0)
    # Text embeddings: one per batch element.
    assert isinstance(call["text_embeddings"], list)
    assert len(call["text_embeddings"]) == B


def test_forward_list_in_list_out():
    """List-in -> list-out (kenobi's native DiT calling convention)."""
    adapter, _ = _make_adapter(patch_size=(1, 2, 2))
    C, T_lat, H_lat, W_lat = 4, 3, 4, 4
    z = [torch.zeros(C, T_lat, H_lat, W_lat)]
    k = torch.tensor([[-1.0, 500.0, 500.0]])
    text = [torch.zeros(8, 32)]

    out = adapter(z=z, k=k, text_embeds=text)
    assert isinstance(out, list) and len(out) == 1
    assert out[0].shape == (C, T_lat, H_lat, W_lat)


# -- q_sample / get_snr delegation --------------------------------------


def test_q_sample_matches_forward_diffusion():
    """``adapter.q_sample`` must be a literal passthrough to
    ``ForwardDiffusion.q_sample`` so the Stage-3 training loop's loss math is
    unaffected by the adapter wrapper."""
    adapter, _ = _make_adapter()
    fd = adapter.forward_diffusion
    B, C, T, H, W = 1, 4, 3, 4, 4
    z0 = torch.randn(B, C, T, H, W)
    k = torch.randint(0, fd.timesteps, size=(B, T))
    noise = torch.randn_like(z0)

    z_via_adapter = adapter.q_sample(z0, k, noise)
    z_via_fd = fd.q_sample(z0, k, noise)
    assert torch.equal(z_via_adapter, z_via_fd)


def test_get_snr_matches_forward_diffusion():
    adapter, _ = _make_adapter()
    fd = adapter.forward_diffusion
    k = torch.randint(0, fd.timesteps, size=(2, 5))
    assert torch.equal(adapter.get_snr(k), fd.get_snr(k))


def test_timesteps_and_patch_size_properties():
    adapter, _ = _make_adapter(patch_size=(1, 2, 2), num_train_timesteps=1000)
    assert adapter.timesteps == 1000
    assert adapter.patch_size == (1, 2, 2)
    assert adapter.num_train_timesteps == 1000
