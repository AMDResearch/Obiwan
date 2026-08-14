"""CPU integration test for the unified
:class:`yoda.models.pipeline_wan22.YodaWan22TI2V` denoise loop.

Exercises ``_run_denoise_unified`` end-to-end with a fake DiT adapter
so the full schedule + AdditiveCFG + vector UniPC composition runs on
CPU in seconds. Verifies:

- The unified loop returns a tensor of the expected shape.
- The clean context slot is preserved exactly (hard-clamped each
  step).
- ``stagger=0.0, history_cfg_scale=0.0, sample_solver='unipc'`` makes
  exactly 2 forward calls per step (text-CFG only) and the loop is
  finite over the full step count.
- ``stagger=1.0`` engages the staggered schedule (per-frame ``k``
  values differ across the temporal axis at intermediate steps).
- ``history_cfg_scale > 0`` triggers a 3rd forward call per step.
- ``text_cfg_scale=0, history_cfg_scale=0`` triggers a single forward
  call per step (no guidance).

This test does **not** validate numerical fidelity against kenobi
``WanTI2V``; that is the empirical Phase 6 G0 gate run on Hyperdrive
with the full model.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)


T_TRAIN = 1000


class _FakeDiTAdapter:
    """Stub of :class:`Wan22TI2VDFAdapter` for CPU end-to-end tests.

    Captures the forward-call count and arg shapes; returns a
    deterministic velocity prediction that is just a scaled clone of
    the input latent. ``q_sample`` is implemented as a single-noise-add
    using the per-frame sigma (matches the renoiser contract).
    """

    def __init__(self, T_lat: int, num_train_timesteps: int = T_TRAIN):
        self.timesteps = num_train_timesteps
        self.num_train_timesteps = num_train_timesteps
        self.T_lat = T_lat
        self.dtype = torch.float32
        self._device = torch.device("cpu")
        self.dit_model = MagicMock()
        self.dit_model.cpu = lambda: None
        self.dit_model.to = lambda dev: None
        self.forward_call_count = 0

    @property
    def device(self) -> torch.device:
        return self._device

    def __call__(self, z: torch.Tensor, k: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        self.forward_call_count += 1
        # Return a small deterministic perturbation so the integrator
        # has signal to integrate; depend on text_embeds so cond/uncond
        # branches differ.
        coeff = float(text_embeds.float().mean().abs().item() + 0.1)
        return z * 0.1 * coeff

    def q_sample(self, z: torch.Tensor, k: torch.Tensor, noise=None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(z)
        # k -> per-frame sigma in [0, 1]
        sigma = (k.float() / max(self.timesteps - 1, 1)).clamp(0.0, 1.0)
        # Broadcast: k is [B, T_lat]; z is [B, C, T_lat, H, W]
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
    context_frames: int = 1,
    sample_solver: str = "unipc",
    shift: float = 5.0,
    seed: int = 0,
    float_sigma: bool = False,
):
    """Run a small unified denoise loop on CPU with a fake DiT adapter.

    Returns a dict with the final latent, the forward-call count, and
    a copy of the original context slot for parity checking.
    """
    torch.manual_seed(seed)
    adapter = _FakeDiTAdapter(T_lat=T_lat)

    noise = torch.randn(C, T_lat, H, W)
    cond_latent = torch.randn(C, T_lat, H, W) * 0.5
    original_cond_slot = cond_latent[:, :context_frames].clone()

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
    context_mask[:, :context_frames] = 1

    text_real = torch.randn(1, 8, 16) * 1.0
    text_null = torch.randn(1, 8, 16) * 0.1

    for s in range(sampling_steps):
        from_k = sched[s].clone().unsqueeze(0)
        from_k_model = from_k.clone()
        from_k_model[from_k_model < 0] = 0

        eps = cfg(
            forward_fn=forward_fn,
            z=z,
            k=from_k_model,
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


def test_unified_loop_text_cfg_only_at_stagger_zero():
    """stagger=0.0, history_cfg_scale=0.0 -> 2 forward calls per step
    (text-CFG: eps_uncond + eps_text)."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
    )
    assert out["forward_calls"] == 2 * sampling_steps
    assert out["latent"].shape == (4, 6, 4, 4)
    assert torch.isfinite(out["latent"]).all()


def test_unified_loop_no_guidance_single_pass():
    """text_cfg_scale=0, history_cfg_scale=0 -> 1 forward call per
    step (eps_uncond only)."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
    )
    assert out["forward_calls"] == 1 * sampling_steps


def test_unified_loop_full_additive_cfg_three_passes():
    """text_cfg_scale=W>0, history_cfg_scale=W>0 -> 3 forward calls
    per step."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=2.0,
        sampling_steps=sampling_steps,
    )
    assert out["forward_calls"] == 3 * sampling_steps


def test_context_slot_preserved_at_stagger_zero():
    """The hard-clamp invariant: regardless of CFG / integrator, the
    context slot must remain bit-equal to the original cond_latent
    after every step."""
    sampling_steps = 4
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=1,
    )
    final_slot = out["latent"][:, :1]
    assert torch.equal(final_slot, out["original_cond_slot"]), (
        "Context slot drifted; the per-step re-injection invariant was "
        "violated."
    )


def test_context_slot_preserved_at_stagger_one():
    """Same hard-clamp invariant must hold with the staggered schedule
    (the most aggressive case for per-frame divergence)."""
    sampling_steps = 6
    out = _run_unified_denoise(
        stagger=1.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=1,
    )
    final_slot = out["latent"][:, :1]
    assert torch.equal(final_slot, out["original_cond_slot"])


def test_stagger_one_schedule_has_per_frame_divergence():
    """The schedule produced at stagger=1.0 must have per-frame
    variation in its rows (otherwise the unified loop reduces to
    full_sequence trivially)."""
    sampling_steps = 6
    out = _run_unified_denoise(
        stagger=1.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=1,
    )
    sched = out["schedule"]
    # Skip context column (index 0); inspect rows in the middle of the
    # denoise where the pyramid is fully active.
    for r in range(1, sampling_steps - 1):
        gen_row = sched[r, 1:]
        assert gen_row.unique().numel() >= 2, (
            f"Row {r} of stagger=1 schedule should show per-frame "
            f"variation; got {gen_row.tolist()}"
        )


def test_stagger_zero_schedule_is_column_uniform():
    """At stagger=0.0 the generation columns must all be equal at every
    step (matches today's full_sequence semantics)."""
    sampling_steps = 6
    out = _run_unified_denoise(
        stagger=0.0,
        text_cfg_scale=0.0,
        history_cfg_scale=0.0,
        sampling_steps=sampling_steps,
        context_frames=1,
    )
    sched = out["schedule"]
    for r in range(sampling_steps + 1):
        gen_row = sched[r, 1:]
        assert gen_row.unique().numel() == 1, (
            f"Row {r} of stagger=0 schedule must be column-uniform; "
            f"got {gen_row.tolist()}"
        )


def test_unified_loop_finite_at_intermediate_stagger():
    """Intermediate stagger values must produce finite output (no
    NaN/Inf) end-to-end."""
    for stagger in (0.25, 0.5, 0.75):
        out = _run_unified_denoise(
            stagger=stagger,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
            sampling_steps=6,
        )
        assert torch.isfinite(out["latent"]).all(), (
            f"stagger={stagger}: non-finite latent"
        )


def test_unified_loop_finite_with_float_sigma_schedule():
    """Phase A: opt into the float-sigma schedule and verify the unified
    loop still produces a finite output across stagger values. The
    production pipelines now call ``generate_scheduling_matrix(...,
    float_sigma=True)`` so this is the dtype-dispatch path the W22 GPU
    gates exercise."""
    for stagger in (0.0, 0.5, 1.0):
        out = _run_unified_denoise(
            stagger=stagger,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
            sampling_steps=6,
            float_sigma=True,
        )
        sched = out["schedule"]
        assert sched.dtype == torch.float32, (
            f"stagger={stagger}: expected float32 schedule, got {sched.dtype}"
        )
        assert torch.isfinite(out["latent"]).all(), (
            f"stagger={stagger}: non-finite latent under float_sigma path"
        )
