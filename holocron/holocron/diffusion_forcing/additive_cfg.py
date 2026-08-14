# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Kiwhan Song, Boyuan Chen
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the diffusion-forcing-transformer reference implementation
# (https://github.com/kwsong0113/diffusion-forcing-transformer), licensed
# under the MIT License. Full text: LICENSES/MIT-research-template.txt
"""
Additive multi-axis classifier-free guidance composer.
======================================================

Stateless composer used by the unified diffusion-forcing inference
loops. Composition formula::

    eps = eps_uncond
        + w_text * (eps_text - eps_uncond)
        + w_hist * (eps_hist - eps_uncond)

where:

- ``eps_uncond = forward(z, k, text=null,  history=renoised)``
- ``eps_text   = forward(z, k, text=real,  history=renoised)``
- ``eps_hist   = forward(z, k, text=null,  history=clean)``

Lazy evaluation: forward passes whose weight is 0 are skipped. The
single-pass case ``(w_text=0, w_hist=0)`` returns ``eps_uncond`` directly.

Degenerate cases
----------------

- ``(w_text=W, w_hist=0)``: collapses to standard text-CFG, identical to
  the kenobi WANT2V / WanTI2V CFG path.
- ``(w_text=0, w_hist=0)``: single forward pass, no guidance.
- ``(w_text=0, w_hist=W)``: history-axis-only guidance.

Implementation note
-------------------

The composition is computed in *explicit* form (each branch's prediction
is computed first, the unmodified ``eps_uncond`` is cached, then the
weighted sum is built) rather than by incremental in-place accumulation.
This avoids a subtle bug where mutating ``eps`` between branch additions
would cause the second additive term to reference a value that already
includes the first weighted contribution.
"""

from __future__ import annotations

from typing import Callable

from torch import Tensor


class AdditiveCFG:
    """Stateless additive multi-axis CFG composer.

    Constructed once per pipeline instance with the two scalar weights
    ``(w_text, w_hist)``; called per denoise step with the forward
    function, the current latent, and the conditioning tensors.

    The composer makes 1 to 3 sequential calls to ``forward_fn`` per
    invocation depending on which weights are non-zero. The renoiser is
    invoked at most once per call, with shared ``noise`` so the
    ``eps_uncond`` and ``eps_text`` branches see identical OOD inputs
    (their difference therefore isolates the text effect on a fixed
    history-renoised input distribution).

    Args:
        w_text: scalar weight for the text-axis term ``(eps_text - eps_uncond)``.
            Set to 0 to skip the text branch (single forward pass for
            ``eps_uncond`` only when ``w_hist`` is also 0).
        w_hist: scalar weight for the history-axis term
            ``(eps_hist - eps_uncond)``. Set to 0 to skip the history
            branch.
    """

    def __init__(self, w_text: float, w_hist: float):
        self.w_text = float(w_text)
        self.w_hist = float(w_hist)

    def __call__(
        self,
        forward_fn: Callable,
        z: Tensor,
        k: Tensor,
        text_real: Tensor,
        text_null: Tensor,
        renoiser,
        context_mask: Tensor,
        q_sample: Callable,
    ) -> Tensor:
        """Compute the additive-CFG-composed prediction.

        Args:
            forward_fn: callable ``(z, k, text_embeds) -> eps``. The
                composer makes 1 to 3 sequential calls to this.
            z: ``[B, C, T, H, W]`` current latent.
            k: ``[B, T]`` per-frame ``from_k``.
            text_real: ``[B, L, D]`` real T5 embedding.
            text_null: ``[B, L, D]`` null T5 embedding.
            renoiser: :class:`~holocron.diffusion_forcing.history_renoiser.HistoryRenoiser`
                instance defining how the history slot is corrupted in the
                ``eps_uncond`` and ``eps_text`` branches.
            context_mask: ``[B, T]`` long tensor; entries ``>= 1`` mark
                context (history) slots that the renoiser will corrupt.
            q_sample: callable ``(z, k, noise=None) -> z_noised``, passed
                to the renoiser.

        Returns:
            ``eps_guided`` of shape ``[B, C, T, H, W]``.
        """
        # Renoise only when the history axis is active. When w_hist=0 the
        # history-axis term contributes nothing, so the eps_uncond and
        # eps_text branches use the *clean* input distribution -- this
        # matches the kenobi WanTI2V baseline at (text_cfg_scale=5,
        # history_cfg_scale=0). Renoising on every CFG path would push
        # the eps_uncond / eps_text branches OOD relative to the model's
        # training distribution and produce a fundamentally different
        # (and worse) anchor.
        needs_renoise = self.w_hist > 0

        if needs_renoise:
            import torch
            B, C, T, H, W = z.shape
            noise = torch.randn(B, C, T, H, W, device=z.device, dtype=z.dtype)
            z_renoised, k_renoised = renoiser.renoise(
                z, context_mask, k, q_sample, noise=noise,
            )
        else:
            z_renoised, k_renoised = z, k

        eps_uncond = forward_fn(z_renoised, k_renoised, text_null)

        if self.w_text == 0 and self.w_hist == 0:
            return eps_uncond

        eps = eps_uncond.clone()

        if self.w_text > 0:
            eps_text = forward_fn(z_renoised, k_renoised, text_real)
            eps = eps + self.w_text * (eps_text - eps_uncond)

        if self.w_hist > 0:
            eps_hist = forward_fn(z, k, text_null)
            eps = eps + self.w_hist * (eps_hist - eps_uncond)

        return eps
