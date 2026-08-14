# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Kiwhan Song, Boyuan Chen
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the diffusion-forcing-transformer reference implementation
# (https://github.com/kwsong0113/diffusion-forcing-transformer), licensed
# under the MIT License. Full text: LICENSES/MIT-research-template.txt
"""
History renoiser for diffusion-forcing inference.
=================================================

Corrupts the context/history slot of a latent so that classifier-free
guidance can isolate the contribution of history-axis conditioning. The
composition (additive multi-axis CFG) lives separately in
:mod:`holocron.diffusion_forcing.additive_cfg`.

Three modes are supported, selected by the ``mode`` string:

- ``"vanilla"``: context slots set to ``from_k = T - 1`` (full noise)
  then ``q_sample`` is applied.
- ``"fractional"``: context slots set to
  ``from_k = freq_noise_level`` (default 500) then ``q_sample`` is
  applied.
- ``"temporal"``: per-segment renoising per ``temporal_segments``
  config. Today this mode is not used by any Hyperdrive experiment; the
  implementation is intentionally minimal (treated like ``"vanilla"``)
  and exists for API completeness.
"""

from typing import Callable, List, Optional, Tuple

from torch import Tensor


class HistoryRenoiser:
    """Renoising primitive for history-axis CFG.

    Stateless with respect to the sampling step. Constructed once per
    pipeline instance and called per denoise step with
    ``(z, context_mask, from_k, q_sample)``; returns a renoised ``z`` and
    the per-frame noise level vector after renoising.

    Composition (additive multi-axis CFG) is handled by
    :class:`holocron.diffusion_forcing.additive_cfg.AdditiveCFG`, not here.
    """

    def __init__(
        self,
        mode: str = "vanilla",
        timesteps: int = 1000,
        freq_noise_level: int = 500,
        temporal_segments: Optional[List[int]] = None,
    ):
        if mode not in ("vanilla", "fractional", "temporal"):
            raise ValueError(
                f"Unknown history_renoising_mode: {mode!r}. "
                "Use 'vanilla', 'fractional', or 'temporal'."
            )
        self.mode = mode
        self.timesteps = timesteps
        self.freq_noise_level = freq_noise_level
        self.temporal_segments = temporal_segments

    def renoise(
        self,
        z: Tensor,
        context_mask: Tensor,
        from_k: Tensor,
        q_sample: Callable,
        noise: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Apply history renoising.

        Args:
            z: latent tensor ``[B, C, T, H, W]``.
            context_mask: ``[B, T]`` long tensor; entries ``>= 1`` are
                context slots.
            from_k: ``[B, T]`` current per-frame noise levels.
            q_sample: callable ``(z, k, noise=None) -> z_noised``,
                provided by the DiT adapter (e.g.
                ``Wan22TI2VDFAdapter.q_sample`` or
                ``WanDiTDiffusionForcingAdapter.q_sample``).
            noise: optional ``[B, C, T, H, W]`` noise tensor for
                deterministic renoising. If ``None``, fresh noise is
                sampled inside ``q_sample``.

        Returns:
            ``(z_renoised, from_k_renoised)`` where context slots have
            been corrupted per ``self.mode``. If ``context_mask`` has no
            entries ``>= 1``, ``z`` and ``from_k`` are returned
            unchanged (and ``q_sample`` is not invoked) so that baseline
            CFG semantics are preserved.
        """
        is_ctx = (context_mask >= 1)  # [B, T]

        from_k_new = from_k.clone()

        if self.mode == "vanilla":
            from_k_new[is_ctx] = self.timesteps - 1
        elif self.mode == "fractional":
            from_k_new[is_ctx] = self.freq_noise_level
        elif self.mode == "temporal":
            # Minimal pass-through: not validated end-to-end on any
            # Hyperdrive run today. Treated like vanilla for API
            # completeness; revisit when the temporal mode is exercised.
            from_k_new[is_ctx] = self.timesteps - 1

        if not is_ctx.any():
            return z, from_k_new

        z_renoised = q_sample(z, from_k_new, noise=noise)
        return z_renoised, from_k_new
