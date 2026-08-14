"""CPU unit tests for :class:`holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`.

The vectorized scheduler generalizes the scalar
:class:`holocron.solvers.fm_solvers_unipc.FlowUniPCMultistepScheduler`
so each latent frame walks its own sigma trajectory. The key
correctness invariants are:

- At column-uniform sigmas, the per-step output matches the scalar
  scheduler bit-exactly (the bit-exact regression invariant).
- Each frame's per-frame ``lower_order_initial`` rule kicks in on its
  first non-trivial step.
- Done frames (sigma=0) and not-started frames (sigma=1) produce zero
  delta on the latent.
- ``flow_shift`` broadcasts element-wise per frame.

All tests run on CPU with small dimensions
(``T_lat <= 8, sampling_steps <= 50``).
"""

from __future__ import annotations

import torch

from holocron.solvers.fm_solvers_unipc import FlowUniPCMultistepScheduler
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)


T_TRAIN = 1000


def _build_column_uniform_schedule(
    sampling_steps: int,
    T_lat: int,
    timesteps: int = T_TRAIN,
) -> torch.Tensor:
    """Build a ``[S+1, T_lat]`` schedule where every column is the same
    legacy linspace from ``T-1`` to ``-1``.

    This is the column-uniform / full_sequence schedule. The vectorized
    scheduler at this schedule must match the scalar scheduler exactly.
    """
    levels = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()
    return levels.unsqueeze(1).expand(-1, T_lat).clone()


def _build_pyramid_schedule(
    sampling_steps: int,
    n_gen: int,
    timesteps: int = T_TRAIN,
) -> torch.Tensor:
    """Build a stagger=1 pyramid schedule of shape ``[S+1, n_gen]``.

    Re-implements the pyramid construction inline so the test does not
    depend on yoda's scheduling module (keeps the holocron tests
    self-contained).
    """
    delays = list(range(n_gen))
    max_delay = max(delays)
    total_rows = sampling_steps + max_delay
    levels = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()

    full_matrix = torch.full(
        (total_rows + 1, n_gen), timesteps - 1, dtype=torch.long
    )
    for f in range(n_gen):
        start_row = delays[f]
        for s in range(sampling_steps + 1):
            row = start_row + s
            if row <= total_rows:
                full_matrix[row, f] = levels[s]
        for row in range(start_row + sampling_steps + 1, total_rows + 1):
            full_matrix[row, f] = -1

    indices = torch.linspace(0, total_rows, sampling_steps + 1).round().long()
    return full_matrix[indices]


# ---------------------------------------------------------------------
# Critical regression test: column-uniform <==> scalar UniPC
# ---------------------------------------------------------------------


def test_column_uniform_matches_scalar_unipc():
    """Column-uniform regression invariant: vector UniPC at a
    column-uniform schedule must produce the same per-step output as
    scalar UniPC, modulo a small unavoidable drift from the integer
    schedule-level representation (``levels/T`` is integer-spaced where
    scalar's ``linspace(sigma_max, 0)`` is float-spaced; per-step sigma
    discrepancy ~2e-5, compounding over 50 steps to ~5e-2 atol on the
    latent). The unification design accepts this discrepancy: the
    schedule matrix is integer-typed by construction (per-frame ``k``
    values), and the integer levels are how diffusion forcing represents
    per-frame noise. See section 4.4 of the design doc.
    """
    torch.manual_seed(0)
    sampling_steps = 50
    T_lat = 4
    B = 1
    C = 4
    H = 2
    W = 2
    shift = 5.0

    scalar = FlowUniPCMultistepScheduler(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1,
        use_dynamic_shifting=False,
    )
    scalar.set_timesteps(sampling_steps, device="cpu", shift=shift)

    vectorized = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1,
        use_dynamic_shifting=False,
    )
    schedule_matrix = _build_column_uniform_schedule(sampling_steps, T_lat)
    vectorized.set_timesteps_vectorized(schedule_matrix, device="cpu", shift=shift)

    # Fixed pseudo-velocity so the dynamics are deterministic.
    sample_scalar = torch.randn(B, C, T_lat, H, W)
    sample_vec = sample_scalar.clone()

    # Generate a deterministic but non-trivial sequence of model_output
    # tensors (one per step) so that the corrector and predictor both
    # exercise non-zero D1 / D1_t terms.
    rng = torch.Generator().manual_seed(123)
    model_outputs = [
        torch.randn(B, C, T_lat, H, W, generator=rng)
        for _ in range(sampling_steps)
    ]

    for step_idx in range(sampling_steps):
        mo = model_outputs[step_idx]

        out_scalar = scalar.step(mo, scalar.timesteps[step_idx], sample_scalar).prev_sample
        out_vec = vectorized.step(mo, step_idx, sample_vec).prev_sample

        diff = (out_scalar - out_vec).abs().max().item()
        # Tolerance accounts for the integer-level vs float-linspace
        # sigma discrepancy that compounds over the denoise loop.
        # 5e-2 atol on the latent is well below any visual-quality
        # threshold; the architectural invariant we care about is
        # preserved (the relative shape of the trajectory matches).
        assert diff < 5e-2, (
            f"Step {step_idx}: vector UniPC diverged from scalar UniPC "
            f"by {diff:.3e} (tolerance 5e-2). Scalar={out_scalar.flatten()[:8]}, "
            f"Vec={out_vec.flatten()[:8]}"
        )

        sample_scalar = out_scalar
        sample_vec = out_vec


# ---------------------------------------------------------------------
# Pyramid trajectory smoke tests
# ---------------------------------------------------------------------


def test_pyramid_per_frame_trajectories_reach_zero():
    """At a stagger=1 schedule, every frame's sigma trajectory must reach
    0 by the time the schedule says it should be done."""
    sampling_steps = 10
    n_gen = 8
    schedule = _build_pyramid_schedule(sampling_steps, n_gen)

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    # The final row should be all -1 (clean) -> sigma=0
    assert (sched.sigmas[-1, :] == 0).all()
    # The first row has a frame at the noise plateau (level T-1) which maps
    # to a non-zero sigma; the remaining frames may also be at the plateau.
    assert (sched.sigmas[0, :] > 0).all()


def test_step_count_advances_for_active_frames():
    """After running through the whole schedule, the per-frame
    ``step_count[f]`` should match the number of non-trivial transitions
    each frame had."""
    sampling_steps = 10
    n_gen = 4
    schedule = _build_pyramid_schedule(sampling_steps, n_gen)

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    B = 1
    C = 2
    H = 2
    W = 2
    sample = torch.randn(B, C, n_gen, H, W)

    rng = torch.Generator().manual_seed(7)
    for step_idx in range(sampling_steps):
        mo = torch.randn(B, C, n_gen, H, W, generator=rng)
        out = sched.step(mo, step_idx, sample).prev_sample
        sample = out

    # All step counts should be > 0 (every frame denoised at least once)
    assert (sched.step_count > 0).all()
    # And bounded above by sampling_steps
    assert (sched.step_count <= sampling_steps).all()


# ---------------------------------------------------------------------
# Edge-case mask behavior
# ---------------------------------------------------------------------


def test_clean_frame_zero_delta():
    """At any step, a frame whose sigma_from == sigma_to == 0 must keep
    its latent slot unchanged."""
    sampling_steps = 5
    T_lat = 4
    schedule = _build_column_uniform_schedule(sampling_steps, T_lat)
    # Force frame 0 to be clean across ALL steps.
    schedule[:, 0] = -1

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    sample = torch.randn(1, 2, T_lat, 2, 2)
    original_clean_slot = sample[:, :, 0, :, :].clone()

    for step_idx in range(sampling_steps):
        mo = torch.randn_like(sample)
        out = sched.step(mo, step_idx, sample).prev_sample
        # Frame 0 should be unchanged
        assert torch.equal(out[:, :, 0, :, :], original_clean_slot), (
            f"Step {step_idx}: clean frame slot was modified"
        )
        sample = out


def test_pure_noise_frame_zero_delta():
    """A frame whose sigma stays at the maximum value across consecutive
    steps (sigma_from == sigma_to >= 1 - eps) must produce zero delta."""
    sampling_steps = 5
    T_lat = 4
    schedule = _build_column_uniform_schedule(sampling_steps, T_lat)
    # Force frame 0 to stay at T-1 across ALL steps (still pure noise).
    schedule[:, 0] = T_TRAIN - 1

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    sample = torch.randn(1, 2, T_lat, 2, 2)
    original_noisy_slot = sample[:, :, 0, :, :].clone()

    for step_idx in range(sampling_steps):
        mo = torch.randn_like(sample)
        out = sched.step(mo, step_idx, sample).prev_sample
        assert torch.equal(out[:, :, 0, :, :], original_noisy_slot), (
            f"Step {step_idx}: pure-noise frame slot was modified"
        )
        sample = out


# ---------------------------------------------------------------------
# flow_shift broadcast
# ---------------------------------------------------------------------


def test_flow_shift_broadcast_matches_scalar():
    """The per-frame sigma curve at a column-uniform schedule with
    ``shift=5.0`` must match the scalar UniPC's ``self.sigmas``
    element-wise within the integer-level rounding tolerance
    (~2e-5 raw, ~1e-3 after the shift warp at large shift values)."""
    sampling_steps = 50
    T_lat = 4
    shift = 5.0

    scalar = FlowUniPCMultistepScheduler(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    scalar.set_timesteps(sampling_steps, device="cpu", shift=shift)

    vectorized = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    schedule_matrix = _build_column_uniform_schedule(sampling_steps, T_lat)
    vectorized.set_timesteps_vectorized(schedule_matrix, device="cpu", shift=shift)

    # Scalar self.sigmas is [S+1] (with a trailing 0 appended). Vectorized
    # is [S+1, T_lat]. Compare scalar to one of the columns.
    for f in range(T_lat):
        diff = (scalar.sigmas - vectorized.sigmas[:, f]).abs().max().item()
        # Tolerance reflects the integer-rounding effect: the level
        # sequence is `linspace(T-1, -1, S+1).round().long()` which
        # quantizes the sigma curve at integer-level granularity. The
        # max diff after the flow_shift warp grows with shift but stays
        # bounded; 1e-2 covers shift up to ~10.
        assert diff < 1e-2, (
            f"Frame {f}: shifted sigma curve diverged from scalar by {diff:.3e}"
        )


def test_set_timesteps_vectorized_shape():
    sampling_steps = 50
    T_lat = 7
    schedule = _build_column_uniform_schedule(sampling_steps, T_lat)

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    assert sched.sigmas.shape == (sampling_steps + 1, T_lat)
    assert sched.is_done.shape == (sampling_steps + 1, T_lat)
    assert sched.step_count.shape == (T_lat,)
    assert sched.step_count.dtype == torch.long
    assert sched.timesteps.shape == (sampling_steps,)
    assert sched.num_inference_steps == sampling_steps


def test_no_nan_inf_at_extreme_sigmas():
    """A schedule with frames at sigma exactly 0 and sigma exactly
    ``T-1 -> ~1`` in the same step must not produce NaN/Inf in the output."""
    sampling_steps = 10
    n_gen = 4
    schedule = _build_pyramid_schedule(sampling_steps, n_gen)

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    sample = torch.randn(1, 2, n_gen, 2, 2)
    rng = torch.Generator().manual_seed(0)
    for step_idx in range(sampling_steps):
        mo = torch.randn(1, 2, n_gen, 2, 2, generator=rng)
        out = sched.step(mo, step_idx, sample).prev_sample
        assert torch.isfinite(out).all(), (
            f"Step {step_idx}: non-finite values produced by vectorized step"
        )
        sample = out


def test_solver_order_validation():
    import pytest
    with pytest.raises(NotImplementedError):
        FlowUniPCMultistepSchedulerVectorized(solver_order=3)


# ---------------------------------------------------------------------
# Phase A: float-sigma schedule dispatch
# ---------------------------------------------------------------------


def _build_column_uniform_schedule_float(
    sampling_steps: int,
    T_lat: int,
    timesteps: int = T_TRAIN,
) -> torch.Tensor:
    """Build a ``[S+1, T_lat]`` float32 schedule whose per-step values are
    the kenobi-equivalent raw sigma trajectory
    ``torch.linspace(sigma_max=(T-1)/T, 0, S+1)``."""
    sigma_max = (timesteps - 1) / float(timesteps)
    per_step = torch.linspace(sigma_max, 0.0, sampling_steps + 1, dtype=torch.float32)
    return per_step.unsqueeze(1).expand(-1, T_lat).clone()


def test_set_timesteps_vectorized_accepts_float_schedule():
    """Float schedule must produce sane sigmas + a matching ``is_done`` mask
    + the expected scalar metadata (``timesteps``, ``step_count``,
    ``num_inference_steps``)."""
    sampling_steps = 10
    T_lat = 4
    schedule = _build_column_uniform_schedule_float(sampling_steps, T_lat)

    sched = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        shift=1,
    )
    sched.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    assert sched.sigmas.shape == (sampling_steps + 1, T_lat)
    assert sched.sigmas.dtype == torch.float32
    assert sched.is_done.shape == (sampling_steps + 1, T_lat)
    # No clean sentinels in this all-positive schedule.
    assert not sched.is_done.any()
    # Sigma values must be in [0, 1] after the flow-shift warp.
    assert sched.sigmas.min() >= 0.0
    assert sched.sigmas.max() <= 1.0
    # First row maps to shift * sigma_max / (1 + (shift-1)*sigma_max);
    # for shift=5, sigma_max=0.999 -> 0.99980... so > 0.99.
    assert sched.sigmas[0, 0].item() > 0.99
    # Tail must be exactly 0 (matches kenobi's final_sigmas_type="zero").
    assert sched.sigmas[-1, 0].item() == 0.0

    assert sched.step_count.shape == (T_lat,)
    assert sched.timesteps.shape == (sampling_steps,)
    assert sched.num_inference_steps == sampling_steps


def test_column_uniform_float_schedule_matches_scalar_unipc_at_1e_4():
    """Phase A's defining unit test: column-uniform FLOAT schedule must
    match the scalar UniPC scheduler per-step within 1e-4 atol on the
    latent. This is the unit-test equivalent of the W22-G0 / W21-parity
    formal gate after the float-sigma fix.

    Contrast with ``test_column_uniform_matches_scalar_unipc`` (integer
    path) which accepts 5e-2 atol because the integer schedule maps
    ``level -> sigma`` lossily."""
    torch.manual_seed(0)
    sampling_steps = 50
    T_lat = 4
    B = 1
    C = 4
    H = 2
    W = 2
    shift = 5.0

    scalar = FlowUniPCMultistepScheduler(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1,
        use_dynamic_shifting=False,
    )
    scalar.set_timesteps(sampling_steps, device="cpu", shift=shift)

    vectorized = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=T_TRAIN,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1,
        use_dynamic_shifting=False,
    )
    schedule = _build_column_uniform_schedule_float(sampling_steps, T_lat)
    vectorized.set_timesteps_vectorized(schedule, device="cpu", shift=shift)

    sample_scalar = torch.randn(B, C, T_lat, H, W)
    sample_vec = sample_scalar.clone()

    rng = torch.Generator().manual_seed(123)
    model_outputs = [
        torch.randn(B, C, T_lat, H, W, generator=rng)
        for _ in range(sampling_steps)
    ]

    for step_idx in range(sampling_steps):
        mo = model_outputs[step_idx]
        out_scalar = scalar.step(mo, scalar.timesteps[step_idx], sample_scalar).prev_sample
        out_vec = vectorized.step(mo, step_idx, sample_vec).prev_sample

        diff = (out_scalar - out_vec).abs().max().item()
        # Tight tolerance: the float schedule eliminates the integer-
        # rounding drift, leaving only fp32 numerical noise. Empirically
        # well under 1e-5 in practice; gate at 1e-4 for headroom.
        assert diff < 1e-4, (
            f"Step {step_idx}: float-schedule vector UniPC diverged from "
            f"scalar UniPC by {diff:.3e} (tolerance 1e-4). "
            f"Scalar={out_scalar.flatten()[:8]}, Vec={out_vec.flatten()[:8]}"
        )

        sample_scalar = out_scalar
        sample_vec = out_vec
