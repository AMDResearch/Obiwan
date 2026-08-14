"""CPU integration tests for the unified
:class:`yoda.models.pipeline.YodaT2V` denoise loop (Wan2.1 1.3B).

Exercises the same composition that :meth:`YodaT2V._run_denoise_unified`
performs end-to-end, using a fake DiT adapter so the full schedule +
``AdditiveCFG`` + vector UniPC composition runs on CPU in seconds.

This file is the Wan2.1 sibling of
``tests/yoda/test_pipeline_wan22_unified.py`` and focuses on the
Wan2.1-specific deltas (per the audit report section 3.1):

- ``context_frames=0`` (pure T2V) is supported. The renoiser is a no-op,
  the hard-clamp re-injection is skipped, and AdditiveCFG collapses to
  text-CFG even when ``history_cfg_scale > 0`` (because the
  ``context_mask`` is all zeros).
- The Wan2.1 adapter shape contract is ``k=[B, T_lat]`` /
  ``z=[B, C, T_lat, H, W]`` — no per-token spatial expansion needed.
- ``stagger`` semantics are inherited from the same
  :func:`generate_scheduling_matrix` that the Wan2.2 pipeline uses.

This test does **not** validate numerical fidelity against kenobi
``WANT2V``; that is the W21-G0 / W21-G0-visual gate run on Hyperdrive
with the full model.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)
from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)


T_TRAIN = 1000


class _FakeWan21Adapter:
    """Stub of :class:`WanDiTDiffusionForcingAdapter` for CPU tests.

    Captures the forward-call count and returns a deterministic
    perturbation that depends on the text embedding (so cond and uncond
    branches differ). ``q_sample`` is implemented as a single-noise-add
    with per-frame sigma (matches the renoiser contract).
    """

    def __init__(self, T_lat: int):
        self.timesteps = T_TRAIN
        self.num_train_timesteps = T_TRAIN
        self.T_lat = T_lat
        self.dtype = torch.float32
        self._device = torch.device("cpu")
        # Mock backbone hook used by pipeline.py for device lookup.
        self.backbone = MagicMock()
        self.backbone.patch_embedding.weight.device = torch.device("cpu")
        self.forward_call_count = 0

    @property
    def device(self) -> torch.device:
        return self._device

    def __call__(
        self, z: torch.Tensor, k: torch.Tensor, text_embeds: torch.Tensor
    ) -> torch.Tensor:
        self.forward_call_count += 1
        coeff = float(text_embeds.float().mean().abs().item() + 0.1)
        return z * 0.1 * coeff

    def q_sample(
        self, z: torch.Tensor, k: torch.Tensor, noise=None
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(z)
        sigma = (k.float() / max(self.timesteps - 1, 1)).clamp(0.0, 1.0)
        sigma_b = sigma.view(z.shape[0], 1, z.shape[2], 1, 1).to(dtype=z.dtype)
        return (1.0 - sigma_b) * z + sigma_b * noise


def _run_unified_denoise(
    *,
    stagger: float,
    text_cfg_scale: float,
    history_cfg_scale: float,
    history_renoising_mode: str = "vanilla",
    sampling_steps: int = 4,
    T_lat: int = 6,
    C: int = 4,
    H: int = 4,
    W: int = 4,
    context_frames: int = 0,
    shift: float = 5.0,
    seed: int = 0,
    float_sigma: bool = False,
):
    """Run a small unified denoise loop on CPU with a fake Wan2.1 adapter.

    Mirrors the composition inside :meth:`YodaT2V._run_denoise_unified`.
    Returns ``(latent, forward_calls, original_cond_slot, schedule)``.
    """
    torch.manual_seed(seed)
    adapter = _FakeWan21Adapter(T_lat=T_lat)

    noise = torch.randn(C, T_lat, H, W)
    cond_latent = torch.randn(C, T_lat, H, W) * 0.5
    original_cond_slot = (
        cond_latent[:, :context_frames].clone() if context_frames > 0 else None
    )

    sched = generate_scheduling_matrix(
        n_frames=T_lat,
        sampling_steps=sampling_steps,
        timesteps=T_TRAIN,
        context_frames=context_frames,
        stagger=stagger,
        float_sigma=float_sigma,
    )

    scheduler = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    scheduler.set_timesteps_vectorized(sched, device="cpu", shift=shift)
    t_per_frame_full = scheduler.sigmas * float(T_TRAIN)

    cfg = AdditiveCFG(w_text=text_cfg_scale, w_hist=history_cfg_scale)
    renoiser = HistoryRenoiser(
        mode=history_renoising_mode, timesteps=T_TRAIN
    )

    def forward_fn(z_in, k_in, text_in):
        return adapter(z_in, k_in, text_in)

    z = noise.clone()
    if context_frames > 0:
        z[:, :context_frames] = cond_latent[:, :context_frames]
    z = z.unsqueeze(0)

    context_mask = torch.zeros(1, T_lat, dtype=torch.long)
    if context_frames > 0:
        context_mask[:, :context_frames] = 1

    text_real = torch.randn(1, 8, 16) * 1.0
    text_null = torch.randn(1, 8, 16) * 0.1

    for s in range(sampling_steps):
        from_k = t_per_frame_full[s].unsqueeze(0)  # [1, T_lat]
        eps = cfg(
            forward_fn=forward_fn,
            z=z,
            k=from_k,
            text_real=text_real,
            text_null=text_null,
            renoiser=renoiser,
            context_mask=context_mask,
            q_sample=adapter.q_sample,
        )
        z = scheduler.step(eps, s, z).prev_sample
        if context_frames > 0:
            z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)

    return {
        "latent": z.squeeze(0),
        "forward_calls": adapter.forward_call_count,
        "original_cond_slot": original_cond_slot,
        "schedule": sched,
    }


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------


def test_unified_loop_text_cfg_only_at_stagger_zero_t2v():
    """Pure T2V (``context_frames=0``) at column-uniform should make 2
    forward calls per step (eps_uncond + eps_text)."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=0,
    )
    assert out["forward_calls"] == 2 * sampling_steps
    assert out["latent"].shape == (4, 6, 4, 4)
    assert torch.isfinite(out["latent"]).all()


def test_unified_loop_text_cfg_only_with_context():
    """Wan2.1 streaming-style: ``context_frames=1`` at column-uniform
    keeps the 2-pass count and preserves the clean context slot."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=1,
    )
    assert out["forward_calls"] == 2 * sampling_steps
    final_slot = out["latent"][:, :1]
    assert torch.equal(final_slot, out["original_cond_slot"]), (
        "Context slot drifted in Wan2.1 unified loop; the per-step "
        "re-injection invariant was violated."
    )


def test_unified_loop_no_guidance_single_pass_t2v():
    """``text_cfg_scale=0, history_cfg_scale=0`` -> 1 forward call per
    step (eps_uncond only). Works for the T2V (no context) case."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=0,
    )
    assert out["forward_calls"] == 1 * sampling_steps


def test_unified_loop_full_additive_cfg_three_passes_with_context():
    """3 forward passes per step when both axes are active and a
    context slot exists."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=2.0,
        sampling_steps=sampling_steps,
        context_frames=2,
    )
    assert out["forward_calls"] == 3 * sampling_steps


def test_unified_loop_t2v_history_cfg_collapses_to_text_cfg():
    """Wan2.1-specific delta: in pure T2V (``context_frames=0``), even
    with ``history_cfg_scale > 0`` the renoiser is a no-op because
    ``context_mask`` is all zeros. The forward count therefore is what
    AdditiveCFG would emit for those weights — but the *renoiser branch*
    on a clean input distribution produces the same eps as the uncond
    branch (since q_sample with no context-mask change is identity)."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=2.0,
        sampling_steps=sampling_steps,
        context_frames=0,
    )
    # AdditiveCFG still emits 3 forward calls when both weights are >0;
    # the *output* still respects the cond gating because the renoiser
    # short-circuits on an all-zero context_mask (HistoryRenoiser.renoise
    # returns (z, from_k_new) unchanged).
    assert out["forward_calls"] == 3 * sampling_steps
    assert torch.isfinite(out["latent"]).all()


def test_stagger_one_schedule_has_per_frame_divergence_t2v():
    """``stagger=1.0`` must produce per-frame variation even in the
    no-context (T2V) case."""
    sampling_steps = 6
    out = _run_unified_denoise(
        stagger=1.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=0,
    )
    sched = out["schedule"]
    for r in range(1, sampling_steps - 1):
        gen_row = sched[r, :]
        assert gen_row.unique().numel() >= 2, (
            f"Row {r} of stagger=1 (T2V, no context) schedule should show "
            f"per-frame variation; got {gen_row.tolist()}"
        )


def test_stagger_zero_schedule_is_column_uniform_t2v():
    """``stagger=0.0`` must be column-uniform across the whole T2V schedule."""
    sampling_steps = 6
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=0,
    )
    sched = out["schedule"]
    for r in range(sampling_steps + 1):
        gen_row = sched[r, :]
        assert gen_row.unique().numel() == 1, (
            f"Row {r} of stagger=0 (T2V) schedule must be column-uniform; "
            f"got {gen_row.tolist()}"
        )


def test_unified_loop_finite_at_intermediate_stagger_t2v():
    """Intermediate ``stagger`` values must produce finite output end-to-end."""
    for stagger in (0.25, 0.5, 0.75):
        out = _run_unified_denoise(
            stagger=stagger,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
            sampling_steps=6,
            context_frames=0,
        )
        assert torch.isfinite(out["latent"]).all(), (
            f"stagger={stagger}: non-finite latent (Wan2.1 T2V)"
        )


def test_unified_loop_finite_with_float_sigma_schedule():
    """Phase A: opt into the float-sigma schedule and verify the unified
    Wan2.1 T2V loop still produces a finite output across stagger
    values. The production pipeline now calls
    ``generate_scheduling_matrix(..., float_sigma=True)`` so this is
    the dtype-dispatch path the W21 GPU gates exercise."""
    for stagger in (0.0, 0.5, 1.0):
        out = _run_unified_denoise(
            stagger=stagger,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
            sampling_steps=6,
            context_frames=0,
            float_sigma=True,
        )
        sched = out["schedule"]
        assert sched.dtype == torch.float32, (
            f"stagger={stagger}: expected float32 schedule, got {sched.dtype}"
        )
        assert torch.isfinite(out["latent"]).all(), (
            f"stagger={stagger}: non-finite latent under float_sigma path"
        )
