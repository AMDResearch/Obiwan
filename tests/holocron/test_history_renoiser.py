"""CPU unit tests for :class:`yoda.models.history_renoiser.HistoryRenoiser`.

The renoiser is a stateless primitive that corrupts the context (history)
slot of a latent so that classifier-free guidance can isolate the
contribution of history-axis conditioning. These tests pin its
contract:

- The three modes (``vanilla``, ``fractional``, ``temporal``) set the
  context-slot ``from_k`` to the documented values.
- The ``q_sample`` callable receives the *renoised* per-frame ``k``, not
  the original.
- When the context mask has no entries, the renoiser is a no-op and
  ``q_sample`` is not invoked (preserving baseline CFG semantics).
- An invalid mode raises :class:`ValueError` at construction.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from holocron.diffusion_forcing import HistoryRenoiser


T = 1000  # diffusion timesteps reference


def _make_inputs(
    B: int = 1,
    C: int = 4,
    T_lat: int = 8,
    H: int = 4,
    W: int = 4,
    context_frames: int = 2,
):
    z = torch.randn(B, C, T_lat, H, W)
    context_mask = torch.zeros(B, T_lat, dtype=torch.long)
    context_mask[:, :context_frames] = 1
    from_k = torch.full((B, T_lat), 500, dtype=torch.long)
    return z, context_mask, from_k


def _identity_q_sample(z, k, noise=None):
    """Stand-in for ``Wan22TI2VDFAdapter.q_sample`` that returns ``z`` as-is.

    The renoiser only routes ``z`` through ``q_sample`` when context slots
    exist; the test harness checks the call args via :class:`MagicMock`.
    """
    return z


def test_vanilla_mode_renoises_to_T_minus_1():
    z, mask, from_k = _make_inputs(context_frames=2)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=T)
    q_sample = MagicMock(side_effect=_identity_q_sample)

    _, k_renoised = renoiser.renoise(z, mask, from_k, q_sample)

    assert (k_renoised[:, :2] == T - 1).all()
    assert (k_renoised[:, 2:] == 500).all()
    assert q_sample.call_count == 1


def test_fractional_mode_uses_freq_noise_level():
    z, mask, from_k = _make_inputs(context_frames=2)
    renoiser = HistoryRenoiser(
        mode="fractional", timesteps=T, freq_noise_level=500
    )
    q_sample = MagicMock(side_effect=_identity_q_sample)

    _, k_renoised = renoiser.renoise(z, mask, from_k, q_sample)

    assert (k_renoised[:, :2] == 500).all()
    assert (k_renoised[:, 2:] == 500).all()
    assert q_sample.call_count == 1


def test_temporal_mode_runs_without_crash():
    z, mask, from_k = _make_inputs(context_frames=2)
    renoiser = HistoryRenoiser(
        mode="temporal", timesteps=T, temporal_segments=[2, -1]
    )
    q_sample = MagicMock(side_effect=_identity_q_sample)

    _, k_renoised = renoiser.renoise(z, mask, from_k, q_sample)

    assert k_renoised.shape == from_k.shape
    assert (k_renoised[:, :2] == T - 1).all()
    assert q_sample.call_count == 1


def test_no_context_no_op():
    z, _, from_k = _make_inputs(context_frames=0)
    mask = torch.zeros(z.shape[0], z.shape[2], dtype=torch.long)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=T)
    q_sample = MagicMock(side_effect=_identity_q_sample)

    z_out, k_out = renoiser.renoise(z, mask, from_k, q_sample)

    assert torch.equal(z_out, z), "z must be returned unchanged when no context slots"
    assert torch.equal(k_out, from_k), "from_k must be unchanged"
    assert q_sample.call_count == 0


def test_q_sample_receives_renoised_k():
    z, mask, from_k = _make_inputs(context_frames=2)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=T)

    captured = {}

    def capturing_q_sample(z_in, k_in, noise=None):
        captured["k"] = k_in.clone()
        return z_in

    renoiser.renoise(z, mask, from_k, capturing_q_sample)

    assert "k" in captured
    assert (captured["k"][:, :2] == T - 1).all()
    assert (captured["k"][:, 2:] == 500).all()


def test_invalid_mode_raises_value_error():
    with pytest.raises(ValueError):
        HistoryRenoiser(mode="garbage", timesteps=T)


def test_noise_argument_passed_through_to_q_sample():
    z, mask, from_k = _make_inputs(context_frames=2)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=T)
    fixed_noise = torch.randn_like(z)

    captured = {}

    def capturing_q_sample(z_in, k_in, noise=None):
        captured["noise"] = noise
        return z_in

    renoiser.renoise(z, mask, from_k, capturing_q_sample, noise=fixed_noise)

    assert captured["noise"] is fixed_noise
