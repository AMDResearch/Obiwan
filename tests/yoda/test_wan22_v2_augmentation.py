"""CPU-only tests for the Wan2.2 v2 LoRA training-step augmentation (D5/D6/D7).

The augmentation helpers live on
:class:`yoda.models.wan22.lightning_module.YodaWan22LightningModule`. Building
the full module loads the 5B stack, so these tests invoke the helper methods
as *unbound* functions against a lightweight stub carrying only the attributes
each helper reads. This exercises the real method code without any weights.
"""

from __future__ import annotations

import types

import torch

from holocron.diffusion_forcing import HistoryRenoiser
from yoda.models.wan22.lightning_module import YodaWan22LightningModule


# ----------------------------------------------------------------------
# D5: stagger-k sampling
# ----------------------------------------------------------------------
def _k_stub(mode, stagger_zero_frac, timesteps=1000, k_schedule_steps=50):
    return types.SimpleNamespace(
        k_sampling_mode=mode,
        stagger_zero_frac=stagger_zero_frac,
        k_schedule_steps=k_schedule_steps,
        timesteps=timesteps,
    )


def test_sample_k_uniform_shape_and_range():
    stub = _k_stub("uniform", 0.0)
    k = YodaWan22LightningModule._sample_k(stub, B=2, T_lat=21, device=torch.device("cpu"))
    assert tuple(k.shape) == (2, 21)
    assert k.dtype == torch.long
    assert int(k.min()) >= 0 and int(k.max()) <= 999


def test_sample_k_stagger_no_sentinel_in_range():
    torch.manual_seed(0)
    stub = _k_stub("stagger", 0.0)  # force non-zero stagger draws
    k = YodaWan22LightningModule._sample_k(stub, B=4, T_lat=21, device=torch.device("cpu"))
    assert tuple(k.shape) == (4, 21)
    # Sentinel -1 must be mapped to 0; nothing negative, nothing >= T.
    assert int(k.min()) >= 0, "sentinel -1 leaked into sampled k"
    assert int(k.max()) <= 999


def test_sample_k_stagger_zero_is_column_uniform():
    torch.manual_seed(0)
    stub = _k_stub("stagger", 1.0)  # always pin stagger=0 -> column-uniform
    k = YodaWan22LightningModule._sample_k(stub, B=3, T_lat=21, device=torch.device("cpu"))
    # Column-uniform: every frame in a sample shares the same noise level.
    for b in range(k.shape[0]):
        assert int(k[b].min()) == int(k[b].max()), "stagger=0 row should be column-uniform"


# ----------------------------------------------------------------------
# D6: renoised-history augmentation
# ----------------------------------------------------------------------
class _FakeAdapter:
    """q_sample that marks every renoised voxel with a sentinel value."""

    def q_sample(self, z, k, noise=None):
        return torch.full_like(z, 7.0)


def _renoise_stub(prob, timesteps=1000):
    return types.SimpleNamespace(
        history_renoising_prob=prob,
        _renoiser=HistoryRenoiser(mode="vanilla", timesteps=timesteps),
        dit_adapter=_FakeAdapter(),
    )


def test_renoise_fires_and_lifts_context_k():
    stub = _renoise_stub(prob=1.0)
    B, C, T, H, W = 1, 4, 21, 2, 2
    z0 = torch.zeros(B, C, T, H, W)
    z_noisy = torch.zeros(B, C, T, H, W)
    k = torch.randint(0, 1000, (B, T))
    noise = torch.randn(B, C, T, H, W)

    z_out, k_out, applied = YodaWan22LightningModule._maybe_renoise_context(
        stub, z_noisy, k, z0, noise, apply_i2v=True,
    )
    assert applied is True
    # Context slot (frame 0) replaced by the renoised (sentinel) value.
    assert torch.all(z_out[:, :, 0] == 7.0)
    # Generation slots untouched.
    assert torch.all(z_out[:, :, 1:] == 0.0)
    # Context k lifted to T-1 (vanilla renoise).
    assert int(k_out[0, 0]) == 999


def test_renoise_skipped_when_prob_zero():
    stub = _renoise_stub(prob=0.0)
    B, C, T, H, W = 1, 4, 21, 2, 2
    z0 = torch.zeros(B, C, T, H, W)
    z_noisy = torch.ones(B, C, T, H, W)
    k = torch.randint(0, 1000, (B, T))
    z_out, k_out, applied = YodaWan22LightningModule._maybe_renoise_context(
        stub, z_noisy, k, z0, torch.randn(B, C, T, H, W), apply_i2v=True,
    )
    assert applied is False
    assert torch.all(z_out == 1.0)
    assert torch.equal(k_out, k)


def test_renoise_skipped_when_no_i2v():
    stub = _renoise_stub(prob=1.0)
    B, C, T, H, W = 1, 4, 21, 2, 2
    z_noisy = torch.ones(B, C, T, H, W)
    k = torch.randint(0, 1000, (B, T))
    z_out, _, applied = YodaWan22LightningModule._maybe_renoise_context(
        stub, z_noisy, k, torch.zeros(B, C, T, H, W), torch.randn(B, C, T, H, W),
        apply_i2v=False,
    )
    assert applied is False
    assert torch.all(z_out == 1.0)


# ----------------------------------------------------------------------
# D7: text dropout
# ----------------------------------------------------------------------
def test_text_dropout_disabled_is_passthrough():
    stub = types.SimpleNamespace(text_dropout_prob=0.0)
    texts = ["a", "b", "c"]
    out, dropped = YodaWan22LightningModule._apply_text_dropout(stub, texts)
    assert out == texts and dropped is False


def test_text_dropout_always_swaps_to_empty():
    stub = types.SimpleNamespace(text_dropout_prob=1.0)
    out, dropped = YodaWan22LightningModule._apply_text_dropout(stub, ["a", "b"])
    assert out == ["", ""] and dropped is True
