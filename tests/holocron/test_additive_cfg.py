"""CPU unit tests for :class:`yoda.models.additive_cfg.AdditiveCFG`.

The composer implements the additive multi-axis CFG formula::

    eps = eps_uncond
        + w_text * (eps_text - eps_uncond)
        + w_hist * (eps_hist - eps_uncond)

These tests pin its contract:

- Forward-pass count tracks active axes (1 / 2 / 3 depending on weights).
- The ``w_text=0, w_hist=0`` degenerate returns ``eps_uncond`` directly.
- Each non-zero axis produces the correct additive contribution exactly.
- The ``eps_hist`` branch is invoked with the **original** (unmodified)
  ``z`` and ``k``, since "history clean" means the unrenoised state.
- The renoiser is invoked at most once per call, with the original
  ``(z, context_mask, k)``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

from holocron.diffusion_forcing import AdditiveCFG


def _make_inputs(B: int = 1, C: int = 4, T: int = 8, H: int = 4, W: int = 4):
    z = torch.randn(B, C, T, H, W)
    k = torch.randint(0, 1000, (B, T), dtype=torch.long)
    text_real = torch.randn(B, 16, 32)
    text_null = torch.randn(B, 16, 32)
    context_mask = torch.zeros(B, T, dtype=torch.long)
    context_mask[:, :2] = 1
    return z, k, text_real, text_null, context_mask


def _make_renoiser_and_q_sample():
    """Renoiser stub that just returns a fixed marker tensor for z_renoised
    so we can verify which branch saw which inputs."""
    renoiser = MagicMock()
    z_renoised_marker = torch.full((1, 4, 8, 4, 4), 7.0)
    k_renoised_marker = torch.full((1, 8), 999, dtype=torch.long)
    renoiser.renoise = MagicMock(
        return_value=(z_renoised_marker, k_renoised_marker)
    )
    q_sample = MagicMock(side_effect=lambda z, k, noise=None: z)
    return renoiser, q_sample, z_renoised_marker, k_renoised_marker


def test_zero_weights_returns_eps_uncond_only():
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, _, _ = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=0.0, w_hist=0.0)

    expected = torch.full_like(z, 3.0)
    forward = MagicMock(return_value=expected)

    out = cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    assert forward.call_count == 1
    assert torch.equal(out, expected)
    # No renoise needed when both weights are 0; the renoiser must NOT
    # be invoked (saves a noise allocation + q_sample call).
    assert renoiser.renoise.call_count == 0


def test_text_only_collapses_to_text_cfg():
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, z_ren, k_ren = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)

    eps_uncond = torch.full_like(z, 1.0)
    eps_text = torch.full_like(z, 2.0)

    def forward(z_in, k_in, text_in):
        # Distinguish branches by which text embedding is supplied.
        if text_in is text_null:
            return eps_uncond
        return eps_text

    forward = MagicMock(side_effect=forward)
    out = cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    assert forward.call_count == 2
    expected = eps_uncond + 5.0 * (eps_text - eps_uncond)
    assert torch.allclose(out, expected)


def test_history_only():
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, z_ren, k_ren = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=0.0, w_hist=2.0)

    eps_uncond = torch.full_like(z, 1.0)
    eps_hist = torch.full_like(z, 4.0)

    call_count = {"n": 0}

    def forward(z_in, k_in, text_in):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return eps_uncond
        return eps_hist

    forward = MagicMock(side_effect=forward)
    out = cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    assert forward.call_count == 2
    expected = eps_uncond + 2.0 * (eps_hist - eps_uncond)
    assert torch.allclose(out, expected)


def test_both_axes():
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, z_ren, k_ren = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=5.0, w_hist=2.0)

    eps_uncond = torch.full_like(z, 1.0)
    eps_text = torch.full_like(z, 2.0)
    eps_hist = torch.full_like(z, 4.0)

    def forward(z_in, k_in, text_in):
        # Discriminate by (z_in is z_ren?, text_in is text_null?)
        renoised = torch.equal(z_in, z_ren)
        null = text_in is text_null
        if renoised and null:
            return eps_uncond
        if renoised and not null:
            return eps_text
        if not renoised and null:
            return eps_hist
        raise AssertionError("branch (clean z, real text) should never be invoked")

    forward = MagicMock(side_effect=forward)
    out = cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    assert forward.call_count == 3
    expected = eps_uncond + 5.0 * (eps_text - eps_uncond) + 2.0 * (eps_hist - eps_uncond)
    assert torch.allclose(out, expected)


def test_lazy_skip_zero_weight_branch():
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, _, _ = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)

    forward = MagicMock(return_value=torch.full_like(z, 1.0))
    cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    assert forward.call_count == 2  # uncond + text only, no hist branch


def test_renoiser_called_only_when_history_axis_active():
    """Renoiser is invoked iff w_hist > 0. When w_hist == 0 (text-CFG only)
    the eps_uncond / eps_text branches use the clean input distribution
    (matches kenobi WanTI2V baseline)."""
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, _, _ = _make_renoiser_and_q_sample()

    # w_hist > 0: renoiser invoked exactly once.
    cfg = AdditiveCFG(w_text=5.0, w_hist=2.0)
    forward = MagicMock(return_value=torch.full_like(z, 1.0))
    cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)
    assert renoiser.renoise.call_count == 1
    args, kwargs = renoiser.renoise.call_args
    assert torch.equal(args[0], z)
    assert torch.equal(args[1], context_mask)
    assert torch.equal(args[2], k)
    assert args[3] is q_sample
    assert "noise" in kwargs
    assert kwargs["noise"].shape == z.shape

    # w_hist == 0 (text-CFG only): renoiser NOT invoked.
    renoiser2, q_sample2, _, _ = _make_renoiser_and_q_sample()
    cfg_text_only = AdditiveCFG(w_text=5.0, w_hist=0.0)
    forward2 = MagicMock(return_value=torch.full_like(z, 1.0))
    cfg_text_only(forward2, z, k, text_real, text_null, renoiser2, context_mask, q_sample2)
    assert renoiser2.renoise.call_count == 0


def test_eps_hist_uses_clean_k_not_renoised_k():
    """The eps_hist branch must receive the *original* (clean) z and k,
    not the renoised versions. This is the critical correctness invariant
    that distinguishes 'history axis = clean' from the renoised branches.
    """
    z, k, text_real, text_null, context_mask = _make_inputs()
    renoiser, q_sample, z_ren, k_ren = _make_renoiser_and_q_sample()
    cfg = AdditiveCFG(w_text=0.0, w_hist=2.0)

    captured = []

    def forward(z_in, k_in, text_in):
        captured.append((z_in.clone(), k_in.clone()))
        return torch.full_like(z_in, 1.0)

    forward = MagicMock(side_effect=forward)
    cfg(forward, z, k, text_real, text_null, renoiser, context_mask, q_sample)

    # First call is eps_uncond (renoised); second is eps_hist (clean).
    assert len(captured) == 2
    eps_uncond_z, eps_uncond_k = captured[0]
    eps_hist_z, eps_hist_k = captured[1]
    assert torch.equal(eps_uncond_z, z_ren)
    assert torch.equal(eps_uncond_k, k_ren)
    assert torch.equal(eps_hist_z, z)
    assert torch.equal(eps_hist_k, k)
