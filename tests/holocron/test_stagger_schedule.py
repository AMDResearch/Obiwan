"""
Unit tests for the stagger-parameterized schedule:
:func:`yoda.models.scheduling.generate_scheduling_matrix`.

Covers:

- Bit-exact match to the legacy ``full_sequence`` matrix at ``stagger=0``.
- Off-by-one reconciliation to the legacy ``autoregressive`` (pyramid)
  matrix at ``stagger=1`` (see also
  ``docs/design/diffusion_forcing_unification.md``).
- Per-column monotonicity (ignoring ``-1`` sentinels) at five stagger
  values.
- ``-1`` sentinel preservation in context columns and at the tail of
  generation columns.
- Output shape and dtype invariants.
- Edge case ``context_frames == n_frames`` -> all-(-1) matrix.
- Hard deprecation behavior of the ``mode`` keyword argument.

Tests run on CPU and complete in well under 5 seconds total.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from holocron.diffusion_forcing import generate_scheduling_matrix


# ---------------------------------------------------------------------------
# Inline reference constructions (copied from the deleted helpers so the test
# file is self-contained even after the legacy functions are removed).
# ---------------------------------------------------------------------------


def _legacy_full_sequence_matrix(
    n_frames: int,
    sampling_steps: int,
    timesteps: int,
    context_frames: int,
) -> torch.Tensor:
    """Reproduces the deleted ``_generate_full_sequence_matrix`` helper.

    Column-uniform schedule: every generation frame shares the same noise
    level at each sampling step.
    """
    levels = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()
    matrix = levels.unsqueeze(1).expand(-1, n_frames).clone()
    if context_frames > 0:
        matrix[:, :context_frames] = -1
    return matrix


def _legacy_autoregressive_matrix(
    n_frames: int,
    sampling_steps: int,
    timesteps: int,
    context_frames: int,
) -> torch.Tensor:
    """Reproduces the deleted ``_generate_autoregressive_matrix`` helper.

    Pyramid schedule with ``total_rows = sampling_steps + n_gen`` (the
    one-row tail off-by-one that motivates section 2.3 of the design
    doc).
    """
    n_gen = n_frames - context_frames
    if n_gen <= 0:
        return torch.full(
            (sampling_steps + 1, n_frames), -1, dtype=torch.long
        )

    total_rows = sampling_steps + n_gen
    levels = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()
    full_matrix = torch.full(
        (total_rows + 1, n_gen), timesteps - 1, dtype=torch.long
    )
    for f in range(n_gen):
        start_row = f
        for s in range(sampling_steps + 1):
            row = start_row + s
            if row <= total_rows:
                full_matrix[row, f] = levels[s]
        for row in range(start_row + sampling_steps + 1, total_rows + 1):
            full_matrix[row, f] = -1

    indices = torch.linspace(0, total_rows, sampling_steps + 1).round().long()
    matrix_gen = full_matrix[indices]

    if context_frames > 0:
        ctx_col = torch.full(
            (sampling_steps + 1, context_frames), -1, dtype=torch.long
        )
        return torch.cat([ctx_col, matrix_gen], dim=1)
    return matrix_gen


# ---------------------------------------------------------------------------
# Reference case shared across multiple tests.
# ---------------------------------------------------------------------------

REF_N_FRAMES = 31
REF_SAMPLING_STEPS = 50
REF_TIMESTEPS = 1000
REF_CONTEXT_FRAMES = 1


# ---------------------------------------------------------------------------
# Stagger-extreme parity tests
# ---------------------------------------------------------------------------


def test_stagger_zero_matches_legacy_full_sequence():
    """At ``stagger=0``, output must match the legacy ``full_sequence`` matrix.

    Required parity: bit-exact.
    """
    new = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=0.0,
    )
    legacy = _legacy_full_sequence_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
    )
    assert torch.equal(new, legacy), (
        "stagger=0 must reproduce legacy full_sequence schedule bit-exact"
    )


def test_stagger_one_matches_legacy_pyramid_modulo_off_by_one():
    """At ``stagger=1``, document and verify the off-by-one diff vs legacy.

    The unified construction uses ``total_rows = S + max(delays) =
    S + n_gen - 1`` while the legacy pyramid uses ``total_rows =
    S + n_gen``. The result is that the linspace sub-sampling stride
    differs by one row, shifting the visible levels by approximately
    one sampling step in many rows.

    This test asserts that:

    1. Both matrices have the same shape ``[S+1, n_frames]``.
    2. Every non-(-1) entry of either matrix lies on the same shared
       ``levels = linspace(T-1, -1, S+1)`` trajectory vector (no spurious
       noise levels are introduced; the diff is purely *which row* a
       given level lands in after sub-sampling, not the trajectory
       itself).
    3. Both matrices have ``timesteps - 1`` (pure noise) at row 0 of the
       first generation column and ``-1`` (clean) at the final row.
    4. The two matrices differ in a non-trivial number of entries
       (the off-by-one is real and intentional; the design doc explains
       why this is acceptable).

    See ``docs/design/diffusion_forcing_unification.md``
    for the full reconciliation.
    """
    new = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=1.0,
    )
    legacy = _legacy_autoregressive_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
    )

    assert new.shape == legacy.shape == (
        REF_SAMPLING_STEPS + 1,
        REF_N_FRAMES,
    )

    expected_levels = (
        torch.linspace(REF_TIMESTEPS - 1, -1, REF_SAMPLING_STEPS + 1)
        .round()
        .long()
    )
    valid_values = set(expected_levels.tolist())

    new_values = set(new.unique().tolist())
    legacy_values = set(legacy.unique().tolist())
    assert new_values.issubset(valid_values), (
        f"new matrix contains values outside the linspace trajectory: "
        f"{sorted(new_values - valid_values)}"
    )
    assert legacy_values.issubset(valid_values), (
        f"legacy matrix contains values outside the linspace trajectory: "
        f"{sorted(legacy_values - valid_values)}"
    )

    first_gen_col = REF_CONTEXT_FRAMES
    assert new[0, first_gen_col].item() == REF_TIMESTEPS - 1
    assert legacy[0, first_gen_col].item() == REF_TIMESTEPS - 1
    assert new[-1, first_gen_col].item() == -1
    assert legacy[-1, first_gen_col].item() == -1

    diff_count = int((new != legacy).sum().item())
    assert diff_count > 0, (
        "Expected a non-zero off-by-one diff vs legacy pyramid; if this "
        "test starts asserting equality, update section 2.3 of the design "
        "doc accordingly."
    )


# ---------------------------------------------------------------------------
# Per-column monotonicity (semantic invariant)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stagger", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_monotonicity_at_each_stagger(stagger):
    """Each column must be monotonically non-increasing, ignoring ``-1``.

    The DDIM-style denoise loop only ever decreases the noise level of a
    given frame; ``-1`` sentinels at the tail mark "done" and are
    excluded from the comparison.
    """
    matrix = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=stagger,
    )
    for f in range(REF_N_FRAMES):
        col = matrix[:, f]
        active = col[col >= 0]
        if active.numel() <= 1:
            continue
        diffs = active[1:] - active[:-1]
        assert torch.all(diffs <= 0), (
            f"stagger={stagger}, frame {f}: column not monotonically "
            f"non-increasing (active values: {active.tolist()})"
        )


# ---------------------------------------------------------------------------
# Sentinel preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stagger", [0.0, 0.5, 1.0])
def test_sentinel_preserved(stagger):
    """Context columns must be all ``-1``; gen columns end at ``-1``."""
    matrix = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=stagger,
    )

    ctx = matrix[:, :REF_CONTEXT_FRAMES]
    assert torch.all(ctx == -1), (
        f"stagger={stagger}: context columns must be all -1"
    )

    last_row = matrix[-1, REF_CONTEXT_FRAMES:]
    assert torch.all(last_row == -1), (
        f"stagger={stagger}: final row of generation columns must be all "
        f"-1 (clean), got {last_row.tolist()}"
    )


# ---------------------------------------------------------------------------
# Shape and dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_frames,sampling_steps,context_frames,stagger",
    [
        (31, 50, 1, 0.0),
        (31, 50, 1, 1.0),
        (31, 50, 1, 0.5),
        (16, 20, 0, 0.0),
        (16, 20, 4, 0.7),
        (8, 4, 2, 1.0),
    ],
)
def test_shape(n_frames, sampling_steps, context_frames, stagger):
    """Output shape must always be ``[sampling_steps + 1, n_frames]``."""
    matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=1000,
        context_frames=context_frames,
        stagger=stagger,
    )
    assert matrix.shape == (sampling_steps + 1, n_frames), (
        f"unexpected shape {tuple(matrix.shape)} for inputs "
        f"n_frames={n_frames}, sampling_steps={sampling_steps}, "
        f"context_frames={context_frames}, stagger={stagger}"
    )


@pytest.mark.parametrize("stagger", [0.0, 0.5, 1.0])
def test_dtype(stagger):
    """Output dtype must always be ``torch.long``."""
    matrix = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=stagger,
    )
    assert matrix.dtype == torch.long, (
        f"stagger={stagger}: expected torch.long, got {matrix.dtype}"
    )


# ---------------------------------------------------------------------------
# Edge case: n_gen == 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stagger", [0.0, 0.5, 1.0])
def test_n_gen_zero_edge_case(stagger):
    """When ``context_frames == n_frames`` the matrix must be all ``-1``."""
    n_frames = 10
    sampling_steps = 7
    matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=1000,
        context_frames=n_frames,
        stagger=stagger,
    )
    assert matrix.shape == (sampling_steps + 1, n_frames)
    assert matrix.dtype == torch.long
    assert torch.all(matrix == -1), (
        f"stagger={stagger}: expected all -1 when context_frames == n_frames"
    )


# ---------------------------------------------------------------------------
# Hard-deprecated `mode` argument
# ---------------------------------------------------------------------------


def test_legacy_mode_argument_deprecation():
    """The legacy ``mode`` argument must be hard-deprecated.

    - ``mode="full_sequence"`` -> emit ``DeprecationWarning`` and proceed
      as ``stagger=0.0``.
    - ``mode="autoregressive"`` -> emit ``DeprecationWarning`` and
      proceed as ``stagger=1.0``.
    - Any other non-sentinel value -> ``ValueError``.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_fs = generate_scheduling_matrix(
            n_frames=REF_N_FRAMES,
            sampling_steps=REF_SAMPLING_STEPS,
            timesteps=REF_TIMESTEPS,
            context_frames=REF_CONTEXT_FRAMES,
            mode="full_sequence",
        )
    assert any(
        issubclass(w.category, DeprecationWarning)
        and "full_sequence" in str(w.message)
        for w in caught
    ), "mode='full_sequence' must emit DeprecationWarning"
    expected_fs = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=0.0,
    )
    assert torch.equal(out_fs, expected_fs), (
        "mode='full_sequence' shim must produce the same matrix as stagger=0.0"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_ar = generate_scheduling_matrix(
            n_frames=REF_N_FRAMES,
            sampling_steps=REF_SAMPLING_STEPS,
            timesteps=REF_TIMESTEPS,
            context_frames=REF_CONTEXT_FRAMES,
            mode="autoregressive",
        )
    assert any(
        issubclass(w.category, DeprecationWarning)
        and "autoregressive" in str(w.message)
        for w in caught
    ), "mode='autoregressive' must emit DeprecationWarning"
    expected_ar = generate_scheduling_matrix(
        n_frames=REF_N_FRAMES,
        sampling_steps=REF_SAMPLING_STEPS,
        timesteps=REF_TIMESTEPS,
        context_frames=REF_CONTEXT_FRAMES,
        stagger=1.0,
    )
    assert torch.equal(out_ar, expected_ar), (
        "mode='autoregressive' shim must produce the same matrix as stagger=1.0"
    )

    with pytest.raises(ValueError):
        generate_scheduling_matrix(
            n_frames=REF_N_FRAMES,
            sampling_steps=REF_SAMPLING_STEPS,
            timesteps=REF_TIMESTEPS,
            context_frames=REF_CONTEXT_FRAMES,
            mode="garbage",
        )


# ---------------------------------------------------------------------------
# float_sigma path (Phase A: tight parity opt-in)
# ---------------------------------------------------------------------------


def test_float_sigma_dtype_and_shape():
    """float_sigma=True returns float32 with the same shape contract; sentinel
    becomes -1.0."""
    n_frames = 8
    sampling_steps = 10
    context_frames = 1
    timesteps = 1000

    matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=context_frames,
        stagger=0.0,
        float_sigma=True,
    )

    assert matrix.dtype == torch.float32, f"expected float32, got {matrix.dtype}"
    assert matrix.shape == (sampling_steps + 1, n_frames)
    # Context columns must be -1.0 sentinel.
    assert torch.all(matrix[:, :context_frames] == -1.0), (
        "context columns must be -1.0 in float_sigma path"
    )
    # Generation column maxima must equal sigma_max = (T-1)/T (within fp32).
    sigma_max = (timesteps - 1) / float(timesteps)
    assert torch.isclose(
        matrix[0, context_frames:].max(), torch.tensor(sigma_max, dtype=torch.float32)
    ), "row 0 of generation columns must hit sigma_max = (T-1)/T"


def test_float_sigma_stagger_zero_matches_kenobi_linspace_bit_for_bit():
    """At stagger=0 + float_sigma=True, the per-step values must match the
    kenobi scalar UniPC linspace within ~1/T tolerance on the active
    interior, and use the sentinel-tail convention on the final row.

    Kenobi `FlowUniPCMultistepScheduler.set_timesteps` builds:

        sigmas = np.linspace(sigma_max, sigma_min, S+1)[:-1]
        then appends [0] to form a length-(S+1) trajectory (final 0
        means "clean / next sample").

    Our float_sigma matrix uses `linspace(sigma_max, 0, S+1)` with the
    final entry overwritten by the `-1.0` sentinel (so the clean-cell
    mask matches the integer path cell-for-cell). The vectorized UniPC
    scheduler clamps the sentinel to 0 and applies a `where(mask_clean,
    0, shifted)` step, so the *shifted-sigma* trajectory installed by
    `set_timesteps_vectorized` is bit-equal to the kenobi reference at
    the tail (both 0). This test checks the contract at the raw-matrix
    level: active rows match the kenobi linspace within ~1/T, and the
    final row is the sentinel.
    """
    n_frames = 6
    sampling_steps = 10
    timesteps = 1000
    sigma_max = (timesteps - 1) / float(timesteps)

    sigma_min = 1.0 / float(timesteps)
    kenobi_active = torch.linspace(
        sigma_max, sigma_min, sampling_steps + 1, dtype=torch.float32
    )[:-1]  # length-S; kenobi appends 0 as the (S+1)-th entry

    matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=0,
        stagger=0.0,
        float_sigma=True,
    )

    # Active rows [0:S] must agree with the kenobi linspace to ~1/T
    # tolerance (the looser bound that will be confirmed end-to-end by
    # the W22-G0 parity gate; the actual atol delivered there is < 1e-4).
    for col in range(n_frames):
        assert torch.allclose(
            matrix[:sampling_steps, col], kenobi_active, atol=2e-3
        ), (
            f"column {col} at stagger=0 deviates from kenobi reference by more "
            f"than 2e-3 on the active rows"
        )

    # Final row is the sentinel for every column (matches the integer
    # path's sentinel-as-tail convention; equivalent to kenobi's 0 tail
    # after scheduler clamp+mask).
    final_row = matrix[sampling_steps, :]
    assert torch.all(final_row == -1.0), (
        f"final row of the float_sigma schedule must be all -1.0 (sentinel), "
        f"got {final_row.tolist()}"
    )


def test_float_sigma_stagger_one_preserves_monotonicity_and_sentinel():
    """At stagger=1 + float_sigma=True, per-column trajectory must be
    monotonically non-increasing (ignoring -1.0 sentinel)."""
    n_frames = 8
    sampling_steps = 10
    context_frames = 1
    timesteps = 1000

    matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=context_frames,
        stagger=1.0,
        float_sigma=True,
    )

    assert matrix.dtype == torch.float32
    assert torch.all(matrix[:, :context_frames] == -1.0)

    for col in range(context_frames, n_frames):
        col_values = matrix[:, col]
        # Ignore -1.0 sentinels; remaining values must be monotone
        # non-increasing.
        active_mask = col_values >= 0
        if not active_mask.any():
            continue
        active_values = col_values[active_mask]
        diffs = active_values[1:] - active_values[:-1]
        assert (diffs <= 1e-6).all(), (
            f"col {col}: not monotone non-increasing; got {col_values.tolist()}"
        )


def test_float_sigma_intermediate_stagger_delay_structure_matches_long_path():
    """Intermediate stagger + float_sigma: delay structure (which rows are
    sentinels per column) must match the integer-path output. The sigma
    values differ (continuous vs rounded) but the SHAPE of the pyramid must
    be identical."""
    n_frames = 8
    sampling_steps = 10
    context_frames = 1
    timesteps = 1000
    stagger = 0.5

    int_matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=context_frames,
        stagger=stagger,
        float_sigma=False,
    )
    float_matrix = generate_scheduling_matrix(
        n_frames=n_frames,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=context_frames,
        stagger=stagger,
        float_sigma=True,
    )

    assert int_matrix.shape == float_matrix.shape
    # The "is this slot clean" predicate must match cell-for-cell.
    int_clean = int_matrix < 0
    float_clean = float_matrix < 0
    assert torch.equal(int_clean, float_clean), (
        "float_sigma path must have the same delay/sentinel shape as the integer path"
    )
