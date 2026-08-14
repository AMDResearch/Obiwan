# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Adapted from HuggingFace diffusers
# (https://github.com/huggingface/diffusers), Copyright 2024 The HuggingFace
# Team, and from the Alibaba WAN flow-matching solvers, Copyright 2024-2025
# The Alibaba Wan Team Authors. Both licensed under the Apache License,
# Version 2.0. See the repository-root NOTICE file for full attribution.
"""Vector-valued (per-frame) flow-matching UniPC scheduler.

Generalizes :class:`holocron.solvers.fm_solvers_unipc.FlowUniPCMultistepScheduler`
so that the sigma trajectory is per-frame (``[S+1, T_lat]``) instead of
scalar (``[S+1]``). Used by the unified Yoda Wan2.2 denoise loop with
stagger-parameterized schedules from
:func:`yoda.models.scheduling.generate_scheduling_matrix`.

Design contract
---------------

- **Reduction to scalar UniPC.** When every column of the per-frame
  sigma trajectory is identical (the column-uniform case produced by
  ``stagger=0``), the vectorized scheduler produces output that is
  bit-exactly equal (within float32 numerical noise) to the scalar
  :class:`FlowUniPCMultistepScheduler`. This is the regression
  invariant tested by ``test_column_uniform_matches_scalar_unipc``.

- **Per-frame** ``lower_order_initial`` **fallback.** When frame ``f``
  has not yet taken any non-trivial step (``self.step_count[f] == 0``),
  its first non-trivial step uses the order-1 update only. Subsequent
  steps use UniPC at order ``min(solver_order, step_count[f] + 1)``.
  This generalizes the scalar scheduler's ``lower_order_nums`` warmup
  to a per-frame counter so that pyramid-mode frames join the schedule
  cleanly without reading uninitialized ring-buffer slots.

- **Done frames** (``sigma_from == sigma_to == 0``) and **not-started
  frames** (``sigma_from == sigma_to >= 1``) produce zero delta. The
  ``model_outputs`` ring buffer is updated in full per step regardless;
  inactive slots will simply not be read by an active frame.

- ``flow_shift`` **broadcast**. The ``shift`` parameter applies
  element-wise per frame. Each latent frame walks its own shifted
  sigma trajectory:
  ``shifted = shift * raw / (1 + (shift - 1) * raw)`` where
  ``raw = k / (T - 1)``.

Order support
-------------

Implements order 1 and order 2 (Wan2.2 production default). Higher
orders raise :class:`NotImplementedError`. The order-2 corrector and
predictor formulas are inlined in closed form rather than going through
``torch.linalg.solve`` so the per-frame generalization stays cheap.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin, SchedulerOutput


_EPS = 1e-7
"""Minimum sigma offset from 0 or 1 used to gate ``log()`` and avoid
non-finite intermediates on inactive frames. Inactive frames are masked
out at the end of every step regardless, so the value of these
intermediates does not influence the active output."""


def _safe_div(numer: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """Element-wise division with the divisor floored to ``+/- _EPS``.

    Used for the per-frame ``rk`` computation where the denominator
    ``h`` can vanish on stationary frames; those frames are masked out
    later and the division result on them is irrelevant.
    """
    safe_denom = torch.where(
        denom.abs() > _EPS,
        denom,
        torch.where(denom >= 0, torch.full_like(denom, _EPS), torch.full_like(denom, -_EPS)),
    )
    return numer / safe_denom


class FlowUniPCMultistepSchedulerVectorized(SchedulerMixin, ConfigMixin):
    """Vector-valued (per-frame) flow-matching UniPC scheduler.

    See module docstring for the full design contract. The constructor
    mirrors :class:`FlowUniPCMultistepScheduler` so existing call sites
    can swap implementations with minimal change. Use
    :meth:`set_timesteps_vectorized` (not ``set_timesteps``) to install
    a per-frame schedule matrix.

    Args:
        num_train_timesteps: Diffusion timesteps T (default 1000).
            Used to map an integer ``k`` from the schedule matrix to a
            raw sigma via ``k / (T - 1)``.
        solver_order: 1 or 2. Higher orders are not implemented.
        prediction_type: Must be ``"flow_prediction"``.
        shift: Default ``flow_shift`` if not overridden in
            :meth:`set_timesteps_vectorized`.
        use_dynamic_shifting: Unused (kept for API symmetry with the
            scalar scheduler). Must remain ``False``.
        thresholding: Unused (kept for API symmetry).
        dynamic_thresholding_ratio: Unused (kept for API symmetry).
        sample_max_value: Unused (kept for API symmetry).
        predict_x0: Must be ``True`` (the only path implemented).
        solver_type: Either ``"bh1"`` or ``"bh2"``. Default ``"bh2"``,
            matching the scalar UniPC default for guided sampling.
        lower_order_final: When ``True``, the final few steps use a
            lower order. Mirrors the scalar scheduler's behavior so the
            column-uniform parity holds.
        disable_corrector: Step indices for which the corrector is
            skipped. Mirrors scalar UniPC.
    """

    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: Optional[float] = 1.0,
        use_dynamic_shifting: bool = False,
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: Optional[List[int]] = None,
    ):
        if prediction_type != "flow_prediction":
            raise NotImplementedError(
                f"Vectorized UniPC supports prediction_type='flow_prediction'; "
                f"got {prediction_type!r}."
            )
        if not predict_x0:
            raise NotImplementedError(
                "Vectorized UniPC supports predict_x0=True only (matches Wan2.x usage)."
            )
        if use_dynamic_shifting:
            raise NotImplementedError(
                "Vectorized UniPC does not support use_dynamic_shifting=True."
            )
        if solver_type not in ("bh1", "bh2"):
            raise NotImplementedError(
                f"Vectorized UniPC supports solver_type in ('bh1','bh2'); got {solver_type!r}."
            )
        if solver_order not in (1, 2):
            raise NotImplementedError(
                f"Vectorized UniPC currently supports solver_order in (1, 2); "
                f"got {solver_order}."
            )

        self.predict_x0 = predict_x0

        # Per-step buffers, populated by set_timesteps_vectorized.
        self.num_inference_steps: Optional[int] = None
        self.sigmas: Optional[torch.Tensor] = None  # [S+1, T_lat]
        self.is_done: Optional[torch.Tensor] = None  # [S+1, T_lat] bool
        self.timesteps: Optional[torch.Tensor] = None  # [S], int64

        self.model_outputs: List[Optional[torch.Tensor]] = (
            [None] * solver_order
        )
        self.step_count: Optional[torch.Tensor] = None  # [T_lat] long
        self.last_sample: Optional[torch.Tensor] = None
        self._step_index: Optional[int] = None
        self.lower_order_nums: int = 0
        self.this_order: int = 0
        self.disable_corrector = list(disable_corrector or [])

    # ------------------------------------------------------------------
    # public introspection
    # ------------------------------------------------------------------
    @property
    def step_index(self) -> Optional[int]:
        """Global step counter; advanced by 1 after each :meth:`step` call."""
        return self._step_index

    # ------------------------------------------------------------------
    # schedule installation
    # ------------------------------------------------------------------
    def set_timesteps_vectorized(
        self,
        schedule_matrix: torch.Tensor,
        device: Optional[Union[str, torch.device]] = None,
        shift: Optional[float] = None,
    ) -> None:
        """Install a per-frame sigma trajectory from a stagger-schedule matrix.

        Args:
            schedule_matrix: ``[S+1, T_lat]`` schedule of per-frame noise
                levels. Accepted in two dtypes:

                * **Integer** (``torch.long``, default from
                  ``generate_scheduling_matrix(float_sigma=False)``):
                  values in ``[0, T-1]``; sentinel ``-1`` marks
                  "frame is clean / done". Internally mapped to raw
                  sigma via ``sigma = level / T`` (matching kenobi
                  scalar UniPC's sigma_max = (T-1)/T convention).
                  Carries integer-rounding drift relative to the
                  scalar reference (~3.70 atol over 10 steps at
                  shift=5).
                * **Float** (``torch.float32``, from
                  ``generate_scheduling_matrix(float_sigma=True)``):
                  values are continuous raw sigmas in
                  ``[0, sigma_max]``; sentinel ``-1.0`` marks clean.
                  Skips the integer-to-sigma mapping, so the final
                  shifted sigma is bit-tight against the scalar
                  reference (sub-1e-4 atol).

                Both branches uniformly apply the flow-shift warp
                ``shifted = shift * raw / (1 + (shift - 1) * raw)``.
            device: Target device for the sigma trajectory. If ``None``,
                the schedule's device is used.
            shift: ``flow_shift`` override. If ``None``, uses
                ``self.config.shift``.

        After this call:

        - ``self.sigmas`` is a float32 ``[S+1, T_lat]`` tensor of
          shifted sigmas in ``[0, 1]``. Clean entries become exactly 0.
        - ``self.is_done`` is a bool ``[S+1, T_lat]`` mask matching
          the original ``schedule_matrix < 0`` predicate.
        - ``self.timesteps`` is the int64 ``[S]`` vector of global step
          indices ``0, 1, ..., S-1`` (used by call sites that pass
          ``timesteps[s]`` to :meth:`step`).
        - ``self.step_count`` is a fresh ``[T_lat]`` long tensor of
          zeros.
        - The model_outputs ring buffer and corrector state are reset.
        """
        if schedule_matrix.dim() != 2:
            raise ValueError(
                f"schedule_matrix must be 2D [S+1, T_lat]; got shape "
                f"{tuple(schedule_matrix.shape)}"
            )
        if shift is None:
            shift = float(self.config.shift)
        else:
            shift = float(shift)

        sched_dev = device if device is not None else schedule_matrix.device

        S_plus_1, T_lat = schedule_matrix.shape

        # Sentinel detection works for both int and float dtypes; the
        # float path uses -1.0 and the int path uses -1.
        mask_clean = schedule_matrix < 0

        if schedule_matrix.dtype.is_floating_point:
            # Float path: schedule already carries continuous raw sigmas
            # in [0, sigma_max]. No level-to-sigma mapping needed; just
            # clamp to non-negative (the sentinel is masked out below)
            # and apply the flow-shift warp.
            raw_sigma = schedule_matrix.clamp(min=0).to(dtype=torch.float64)
        else:
            # Integer (legacy) path: schedule carries levels in
            # [0, T-1]; map to raw sigma via `level / T` to match the
            # scalar FlowUniPCMultistepScheduler convention
            # (sigma_max = (T-1)/T). NOT `level / (T-1)`; that would
            # collapse level=T-1 to sigma=1.0 instead of 0.999.
            raw_k = schedule_matrix.clamp(min=0).to(dtype=torch.float64)
            T = float(self.config.num_train_timesteps)
            raw_sigma = raw_k / T

        shifted = shift * raw_sigma / (1.0 + (shift - 1.0) * raw_sigma)
        shifted = torch.where(
            mask_clean,
            torch.zeros_like(shifted),
            shifted,
        )

        self.sigmas = shifted.to(device=sched_dev, dtype=torch.float32)
        self.is_done = mask_clean.to(device=sched_dev)

        S = S_plus_1 - 1
        self.num_inference_steps = S
        self.timesteps = torch.arange(0, S, device=sched_dev, dtype=torch.int64)

        self.step_count = torch.zeros(T_lat, device=sched_dev, dtype=torch.long)

        self.model_outputs = [None] * self.config.solver_order
        self.last_sample = None
        self._step_index = None
        self.lower_order_nums = 0
        self.this_order = 0

    # ------------------------------------------------------------------
    # core step
    # ------------------------------------------------------------------
    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Union[SchedulerOutput, Tuple]:
        """Advance the latent by one global sampling step.

        Args:
            model_output: ``[B, C, T_lat, H, W]`` raw model output
                (flow-matching velocity prediction).
            timestep: Global step index ``s`` in ``[0, S)``. Accepts
                ``int`` or 0-d :class:`torch.Tensor`.
            sample: ``[B, C, T_lat, H, W]`` current latent.
            return_dict: When ``True``, returns
                :class:`~diffusers.schedulers.scheduling_utils.SchedulerOutput`;
                otherwise a 1-tuple.
            generator: Unused; accepted for API symmetry.

        Returns:
            Updated latent of shape ``[B, C, T_lat, H, W]``.
        """
        if self.sigmas is None:
            raise RuntimeError(
                "set_timesteps_vectorized must be called before step()"
            )

        if isinstance(timestep, torch.Tensor):
            s = int(timestep.item())
        else:
            s = int(timestep)

        if self._step_index is None:
            self._step_index = s

        sigma_from = self.sigmas[s, :]           # [T_lat]
        sigma_to = self.sigmas[s + 1, :]         # [T_lat]

        active_mask = (
            (sigma_from > _EPS)
            & (sigma_from < 1.0 - _EPS)
            & (sigma_from != sigma_to)
        )  # [T_lat]

        sigma_from_b = sigma_from.view(1, 1, -1, 1, 1).to(
            dtype=sample.dtype, device=sample.device
        )
        x0_pred = sample - sigma_from_b * model_output

        use_corrector = (
            self._step_index > 0
            and (self._step_index - 1) not in self.disable_corrector
            and self.last_sample is not None
        )
        if use_corrector:
            sample = self._uni_c_update(
                this_x0_pred=x0_pred,
                last_sample=self.last_sample,
                this_sample=sample,
                s=s,
                order=self.this_order,
                active_mask=active_mask,
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
        self.model_outputs[-1] = x0_pred

        if self.config.lower_order_final:
            this_order = min(
                self.config.solver_order,
                self.num_inference_steps - self._step_index,
            )
        else:
            this_order = self.config.solver_order
        this_order = min(this_order, self.lower_order_nums + 1)
        assert this_order > 0
        self.this_order = this_order

        self.last_sample = sample

        prev_sample = self._uni_p_update(
            sample=sample,
            order=this_order,
            s=s,
            active_mask=active_mask,
        )

        self.step_count = self.step_count + active_mask.to(self.step_count.dtype)

        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1
        self._step_index = self._step_index + 1

        if return_dict:
            return SchedulerOutput(prev_sample=prev_sample)
        return (prev_sample,)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _safe_log_alpha_sigma(
        self, sigma: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log(alpha), log(sigma))`` with both arguments clamped.

        ``alpha = 1 - sigma``. Clamps both to ``[_EPS, 1 - _EPS]`` so the
        logarithms are finite for inactive frames; the caller masks
        those frames out before applying the result to the latent.
        """
        sigma_safe = sigma.clamp(_EPS, 1.0 - _EPS)
        alpha_safe = (1.0 - sigma).clamp(_EPS, 1.0 - _EPS)
        return torch.log(alpha_safe), torch.log(sigma_safe)

    def _uni_p_update(
        self,
        sample: torch.Tensor,
        order: int,
        s: int,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-frame predictor (UniP) update.

        Implements the order-1 base update plus an optional order-2
        correction with the simplified ``rhos_p = [0.5]`` (matching the
        scalar scheduler's special-case at order 2). The order-2
        correction is gated per frame by ``step_count[f] >= 1``: frames
        on their first non-trivial step receive only the order-1 base
        update (per-frame ``lower_order_initial``).
        """
        sigma_t = self.sigmas[s + 1, :]
        sigma_s0 = self.sigmas[s, :]
        log_alpha_t, log_sigma_t = self._safe_log_alpha_sigma(sigma_t)
        log_alpha_s0, log_sigma_s0 = self._safe_log_alpha_sigma(sigma_s0)

        lambda_t = log_alpha_t - log_sigma_t
        lambda_s0 = log_alpha_s0 - log_sigma_s0
        h = lambda_t - lambda_s0
        hh = -h
        h_phi_1 = torch.expm1(hh.clamp(min=-50.0, max=50.0))

        sigma_t_b = sigma_t.view(1, 1, -1, 1, 1).to(
            dtype=sample.dtype, device=sample.device
        )
        sigma_s0_b = sigma_s0.view(1, 1, -1, 1, 1).to(
            dtype=sample.dtype, device=sample.device
        )
        alpha_t_b = (1.0 - sigma_t_b).clamp(min=0.0)
        h_phi_1_b = h_phi_1.view(1, 1, -1, 1, 1).to(
            dtype=sample.dtype, device=sample.device
        )

        m0 = self.model_outputs[-1]
        sigma_s0_safe_b = sigma_s0_b.clamp(min=_EPS)
        x_t = sigma_t_b / sigma_s0_safe_b * sample - alpha_t_b * h_phi_1_b * m0

        if order >= 2 and self.model_outputs[-2] is not None:
            m_prev = self.model_outputs[-2]
            sigma_si = self.sigmas[max(s - 1, 0), :]
            log_alpha_si, log_sigma_si = self._safe_log_alpha_sigma(sigma_si)
            lambda_si = log_alpha_si - log_sigma_si
            rk = _safe_div(lambda_si - lambda_s0, h)
            rk_b = rk.view(1, 1, -1, 1, 1).to(
                dtype=sample.dtype, device=sample.device
            )
            D1 = (m_prev - m0) / torch.where(
                rk_b.abs() > _EPS, rk_b, torch.full_like(rk_b, _EPS)
            )

            if self.config.solver_type == "bh1":
                B_h = hh
            else:
                B_h = torch.expm1(hh.clamp(min=-50.0, max=50.0))
            B_h_b = B_h.view(1, 1, -1, 1, 1).to(
                dtype=sample.dtype, device=sample.device
            )

            pred_res = 0.5 * D1
            correction = -alpha_t_b * B_h_b * pred_res

            eligible = (self.step_count >= 1) & active_mask
            eligible_b = eligible.view(1, 1, -1, 1, 1).to(
                dtype=sample.dtype, device=sample.device
            )
            x_t = x_t + correction * eligible_b

        active_b = active_mask.view(1, 1, -1, 1, 1).to(
            dtype=sample.dtype, device=sample.device
        )
        x_t = torch.where(active_b.bool().expand_as(x_t), x_t, sample)
        return x_t.to(sample.dtype)

    def _uni_c_update(
        self,
        this_x0_pred: torch.Tensor,
        last_sample: torch.Tensor,
        this_sample: torch.Tensor,
        s: int,
        order: int,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-frame corrector (UniC) update at the requested order.

        At order 1, ``rhos_c = [0.5]`` and there is no contribution from
        the historical model outputs other than the current
        ``D1_t = this_x0_pred - m0``. At order 2 the corrector solves
        the closed-form 2x2 system per-frame; the closed form avoids a
        per-frame ``torch.linalg.solve`` while still matching the scalar
        UniPC math element-wise.

        Frames whose previous step did not denoise
        (``step_count[f] == 0`` or inactive at this step) are held at
        the input ``this_sample`` value.
        """
        sigma_t = self.sigmas[s, :]
        sigma_s0 = self.sigmas[max(s - 1, 0), :]
        log_alpha_t, log_sigma_t = self._safe_log_alpha_sigma(sigma_t)
        log_alpha_s0, log_sigma_s0 = self._safe_log_alpha_sigma(sigma_s0)

        lambda_t = log_alpha_t - log_sigma_t
        lambda_s0 = log_alpha_s0 - log_sigma_s0
        h = lambda_t - lambda_s0
        hh = -h
        h_phi_1 = torch.expm1(hh.clamp(min=-50.0, max=50.0))

        sigma_t_b = sigma_t.view(1, 1, -1, 1, 1).to(
            dtype=this_sample.dtype, device=this_sample.device
        )
        sigma_s0_b = sigma_s0.view(1, 1, -1, 1, 1).to(
            dtype=this_sample.dtype, device=this_sample.device
        )
        alpha_t_b = (1.0 - sigma_t_b).clamp(min=0.0)
        h_phi_1_b = h_phi_1.view(1, 1, -1, 1, 1).to(
            dtype=this_sample.dtype, device=this_sample.device
        )

        if self.config.solver_type == "bh1":
            B_h = hh
        else:
            B_h = torch.expm1(hh.clamp(min=-50.0, max=50.0))
        B_h_b = B_h.view(1, 1, -1, 1, 1).to(
            dtype=this_sample.dtype, device=this_sample.device
        )

        m0 = self.model_outputs[-1]
        sigma_s0_safe_b = sigma_s0_b.clamp(min=_EPS)
        x_t_ = (
            sigma_t_b / sigma_s0_safe_b * last_sample
            - alpha_t_b * h_phi_1_b * m0
        )
        D1_t = this_x0_pred - m0

        if order == 1:
            corrector = -alpha_t_b * B_h_b * (0.5 * D1_t)
            x_t = x_t_ + corrector
        elif order == 2:
            # Need m_prev = model_outputs[-2] AND sigma at s-2.
            if self.model_outputs[-2] is None or s < 2:
                corrector = -alpha_t_b * B_h_b * (0.5 * D1_t)
                x_t = x_t_ + corrector
            else:
                m_prev = self.model_outputs[-2]
                sigma_si = self.sigmas[s - 2, :]
                log_alpha_si, log_sigma_si = self._safe_log_alpha_sigma(sigma_si)
                lambda_si = log_alpha_si - log_sigma_si
                rk = _safe_div(lambda_si - lambda_s0, h)

                # h_phi_k for k=1: h_phi_1 / hh - 1
                # h_phi_k for k=2: (h_phi_1/hh - 1)/hh - 1/2
                hh_safe = torch.where(
                    hh.abs() > _EPS,
                    hh,
                    torch.where(hh >= 0, torch.full_like(hh, _EPS), torch.full_like(hh, -_EPS)),
                )
                h_phi_k_1 = h_phi_1 / hh_safe - 1.0
                h_phi_k_2 = h_phi_k_1 / hh_safe - 0.5

                # b[0] = h_phi_k_1 * 1 / B_h
                # b[1] = h_phi_k_2 * 2 / B_h
                B_h_safe = torch.where(
                    B_h.abs() > _EPS,
                    B_h,
                    torch.where(B_h >= 0, torch.full_like(B_h, _EPS), torch.full_like(B_h, -_EPS)),
                )
                b0 = h_phi_k_1 / B_h_safe
                b1 = (h_phi_k_2 * 2.0) / B_h_safe

                # Closed-form solve of R [[1,1],[rk,1]] @ rhos_c = [b0, b1]:
                # det = 1 - rk
                # rhos_c[0] = (b0 - b1) / (1 - rk)
                # rhos_c[1] = (b1 - rk * b0) / (1 - rk)
                det = 1.0 - rk
                det_safe = torch.where(
                    det.abs() > _EPS,
                    det,
                    torch.where(det >= 0, torch.full_like(det, _EPS), torch.full_like(det, -_EPS)),
                )
                rhos_c_0 = (b0 - b1) / det_safe
                rhos_c_1 = (b1 - rk * b0) / det_safe

                rhos_c_0_b = rhos_c_0.view(1, 1, -1, 1, 1).to(
                    dtype=this_sample.dtype, device=this_sample.device
                )
                rhos_c_1_b = rhos_c_1.view(1, 1, -1, 1, 1).to(
                    dtype=this_sample.dtype, device=this_sample.device
                )

                rk_b = rk.view(1, 1, -1, 1, 1).to(
                    dtype=this_sample.dtype, device=this_sample.device
                )
                D1 = (m_prev - m0) / torch.where(
                    rk_b.abs() > _EPS, rk_b, torch.full_like(rk_b, _EPS)
                )

                corrector = -alpha_t_b * B_h_b * (rhos_c_0_b * D1 + rhos_c_1_b * D1_t)
                x_t = x_t_ + corrector
        else:
            raise NotImplementedError(
                f"Vectorized UniPC corrector implemented for order in (1, 2); "
                f"got order={order}."
            )

        eligible = (self.step_count >= 1) & active_mask
        eligible_b = eligible.view(1, 1, -1, 1, 1).to(
            dtype=this_sample.dtype, device=this_sample.device
        )
        x_t = torch.where(
            eligible_b.bool().expand_as(x_t),
            x_t,
            this_sample,
        )
        return x_t.to(this_sample.dtype)
