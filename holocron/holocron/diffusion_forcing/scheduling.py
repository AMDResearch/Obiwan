# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Kiwhan Song, Boyuan Chen
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the diffusion-forcing-transformer reference implementation
# (https://github.com/kwsong0113/diffusion-forcing-transformer), licensed
# under the MIT License. Full text: LICENSES/MIT-research-template.txt
"""
Scheduling matrix for diffusion-forcing inference.
==================================================

Generates a 2D matrix ``[S+1, T_frames]`` where entry ``[s, f]`` is the
noise level of frame ``f`` at sampling step ``s``. Convention: ``-1``
means the frame is clean / done.

A single function :func:`generate_scheduling_matrix` produces the
schedule; the schedule shape is controlled by the ``stagger`` parameter:

- ``stagger = 0.0`` produces a column-uniform schedule (every generation
  frame shares the same noise level at each step). Equivalent to the
  legacy ``full_sequence`` schedule.
- ``stagger = 1.0`` produces a full pyramid schedule (each generation
  frame's denoising trajectory is delayed by ``f`` rows; earlier frames
  finish first). Equivalent to the legacy ``autoregressive`` schedule.
- ``stagger`` in ``(0, 1)`` linearly interpolates the per-frame delays
  via ``delay(f) = round(stagger * f)``.

The schedule dtype is controlled by the ``float_sigma`` parameter:

- ``float_sigma = False`` (default): integer schedule with values in
  ``[0, T-1]`` (sentinel ``-1`` for clean frames). Each integer value
  is later mapped to a sigma via ``sigma = k / T`` inside the
  vectorized UniPC scheduler. This is the legacy path used by all
  existing tests; bit-for-bit backwards-compatible.
- ``float_sigma = True``: continuous float32 schedule with raw
  (pre-flow-shift) sigma values in ``[0, sigma_max]`` (sentinel
  ``-1.0`` for clean frames). The values are produced by
  ``torch.linspace((T-1)/T, 0, S+1)`` to bit-exactly match the kenobi
  scalar ``FlowUniPCMultistepScheduler.set_timesteps`` linspace
  (which uses ``np.linspace(sigma_max, sigma_min, S+1)[:-1]`` then
  appends a ``0`` tail). The vectorized UniPC scheduler detects the
  float dtype and applies the flow-shift warp directly, avoiding the
  integer-rounding drift that the legacy path incurs.

The legacy ``mode`` keyword argument is retained as a hard-deprecated
shim that maps ``"full_sequence"`` -> ``stagger=0.0`` and
``"autoregressive"`` -> ``stagger=1.0`` while emitting a
:class:`DeprecationWarning`. Any other non-sentinel value raises
:class:`ValueError`.

Reference: Song et al., *History-Guided Video Diffusion* (ICML 2025);
kwsong0113/diffusion-forcing-transformer.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor


_MODE_DEPRECATED_SENTINEL = "_DEPRECATED"


def generate_scheduling_matrix(
    n_frames: int,
    sampling_steps: int,
    mode: str = _MODE_DEPRECATED_SENTINEL,
    timesteps: int = 1000,
    context_frames: int = 0,
    stagger: float = 1.0,
    float_sigma: bool = False,
) -> Tensor:
    """Build a per-frame noise-level schedule for the denoising loop.

    The schedule is a tensor of shape ``[sampling_steps + 1, n_frames]``.
    Entry ``[s, f]`` is the noise level of frame ``f`` at sampling step
    ``s``; the clean / done sentinel is ``-1`` (int path) or ``-1.0``
    (float path).

    The shape of the schedule is controlled by ``stagger``:

    - ``stagger = 0.0``: column-uniform. All generation frames share the
      same noise level at each step (legacy ``full_sequence`` semantics).
    - ``stagger = 1.0``: full pyramid. Each generation frame's
      trajectory is delayed by ``f`` rows (legacy ``autoregressive``
      semantics, modulo a one-row tail off-by-one documented in the
      design doc).
    - ``stagger`` in ``(0, 1)``: linear interpolation of the per-frame
      delays (``delay(f) = round(stagger * f)``).

    The dtype is controlled by ``float_sigma``:

    - ``False`` (default): :class:`torch.long` integer levels in
      ``[0, T-1]`` (sentinel ``-1``). Legacy path; bit-for-bit
      backwards-compatible with all pre-existing tests.
    - ``True``: :class:`torch.float32` continuous raw sigmas in
      ``[0, (T-1)/T]`` (sentinel ``-1.0``). The values bit-exactly
      match the per-step output of
      ``torch.linspace((T-1)/T, 0, S+1)``, which is the kenobi scalar
      UniPC sigma trajectory before the flow-shift warp. Use when the
      caller wants tight latent parity vs the kenobi scalar pipeline
      (the vectorized UniPC scheduler's ``set_timesteps_vectorized``
      detects the float dtype and skips the legacy integer-to-sigma
      mapping that introduces ~3.70 atol drift over 10 steps at
      shift=5).

    Args:
        n_frames: Number of latent frames (T_latent).
        sampling_steps: Number of denoising steps (S).
        mode: **Deprecated.** Pass ``stagger`` instead. Accepted legacy
            values are ``"full_sequence"`` (-> ``stagger=0.0``) and
            ``"autoregressive"`` (-> ``stagger=1.0``); both emit a
            :class:`DeprecationWarning`. Any other non-sentinel value
            raises :class:`ValueError`.
        timesteps: Total diffusion timesteps T (noise levels in
            ``[0, T-1]``).
        context_frames: Number of leading frames that are always clean
            (-1) and prepended as the first ``context_frames`` columns.
        stagger: Per-frame delay scale in ``[0, 1]``. Default ``1.0``
            preserves the legacy ``autoregressive`` shape.
        float_sigma: When ``False`` (default), return integer levels in
            ``[0, T-1]`` with sentinel ``-1``. When ``True``, return
            float32 raw sigmas in ``[0, (T-1)/T]`` with sentinel
            ``-1.0``.

    Returns:
        Tensor of shape ``[sampling_steps + 1, n_frames]``. Dtype is
        :class:`torch.long` (default) or :class:`torch.float32`
        (``float_sigma=True``).
    """
    if mode != _MODE_DEPRECATED_SENTINEL:
        if mode == "full_sequence":
            warnings.warn(
                "mode='full_sequence' is deprecated; pass stagger=0.0 instead",
                DeprecationWarning,
                stacklevel=2,
            )
            stagger = 0.0
        elif mode == "autoregressive":
            warnings.warn(
                "mode='autoregressive' is deprecated; pass stagger=1.0 instead",
                DeprecationWarning,
                stacklevel=2,
            )
            stagger = 1.0
        else:
            raise ValueError(
                f"Unknown scheduling mode: {mode!r}. The 'mode' argument is "
                "deprecated; pass stagger in [0, 1] instead. Legacy values "
                "'full_sequence' and 'autoregressive' are accepted with a "
                "DeprecationWarning."
            )

    if float_sigma:
        # Continuous-float path: matches kenobi
        # `FlowUniPCMultistepScheduler.set_timesteps` exactly. Kenobi
        # builds `np.linspace(sigma_max, sigma_min, S+1)[:-1]` (a
        # length-S vector) then appends a 0 tail to form a length-(S+1)
        # vector. We compute this directly via
        # `torch.linspace((T-1)/T, 0, S+1)` which is the equivalent
        # length-(S+1) trajectory with a 0 tail at step S.
        sigma_max = (timesteps - 1) / float(timesteps)  # 0.999 for T=1000
        per_step = torch.linspace(sigma_max, 0.0, sampling_steps + 1, dtype=torch.float32)
        sentinel_value = -1.0
        clean_dtype = torch.float32
        fill_max = per_step[0].item()  # sigma_max
        # Sentinel-as-tail invariant: the integer path's
        # `linspace(T-1, -1, S+1).round().long()` ends in -1 (sentinel),
        # so any cell that receives `per_step[-1]` is detected as
        # "clean" by the `< 0` mask used by both the scheduler and
        # downstream call sites. The float path replaces the natural
        # 0.0 tail with the sentinel -1.0 to keep the clean-cell mask
        # cell-for-cell identical to the integer path. This does not
        # affect numerical parity vs the scalar kenobi UniPC: the
        # scheduler's `clamp(min=0)` + `torch.where(mask_clean, 0, ...)`
        # both map -1.0 and 0.0 to the same shifted-sigma 0.0, so the
        # last active step's `sigma_to=0` is preserved bit-exactly.
        per_step[-1] = sentinel_value
    else:
        per_step = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()
        sentinel_value = -1
        clean_dtype = torch.long
        fill_max = timesteps - 1

    n_gen = n_frames - context_frames
    if n_gen <= 0:
        return torch.full(
            (sampling_steps + 1, n_frames), sentinel_value, dtype=clean_dtype
        )

    delays = [int(round(stagger * f)) for f in range(n_gen)]
    max_delay = max(delays)
    total_rows = sampling_steps + max_delay

    full_matrix = torch.full(
        (total_rows + 1, n_gen), fill_max, dtype=clean_dtype
    )
    for f in range(n_gen):
        start_row = delays[f]
        for s in range(sampling_steps + 1):
            row = start_row + s
            if row <= total_rows:
                full_matrix[row, f] = per_step[s]
        for row in range(start_row + sampling_steps + 1, total_rows + 1):
            full_matrix[row, f] = sentinel_value

    indices = torch.linspace(0, total_rows, sampling_steps + 1).round().long()
    matrix_gen = full_matrix[indices]

    if context_frames > 0:
        ctx_col = torch.full(
            (sampling_steps + 1, context_frames), sentinel_value, dtype=clean_dtype
        )
        matrix = torch.cat([ctx_col, matrix_gen], dim=1)
    else:
        matrix = matrix_gen

    return matrix
