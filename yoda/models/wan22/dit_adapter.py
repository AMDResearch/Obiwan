"""
Yoda Wan2.2 TI2V-5B Diffusion-Forcing adapter.

Thin wrapper around :class:`kenobi.models.wan22.dit.model.Wan22DiTModel`
that converts yoda's per-frame ``k`` tensor (``[B, T_lat]`` with a ``-1``
convention for "clean / context" frames) into the per-token timestep tensor
the Wan2.2 DiT already consumes natively.

This is the critical diffusion-forcing adaptation for Wan2.2 5B. Unlike the
Wan2.1 path (which required a full :class:`WanDiTBackboneDF` subclass to
lift per-sample modulation to per-frame), Wan2.2's DiT backbone already
applies per-token modulation via
``time_projection.unflatten(2, (6, dim))`` in
:func:`kenobi.models.wan22.dit.backbone.Wan22DiTBackbone.forward`. The only
work left for yoda is the **per-frame -> per-token spatial expansion**, which
mirrors the ``temp_ts = (mask2 * t)[:, ::patch_h, ::patch_w].flatten()``
pattern in :func:`kenobi.models.wan22.ti2v.WanTI2V._run_denoise`.

Stage 0 parity (see ``docs/design/wan22_ti2v_5b_feasibility.md``):
in ``full_sequence + context_frames=1 + UniPC`` mode, this adapter produces
the same per-token timestep tensor as kenobi's I2V path, so the full
denoising trajectory is bit-exact modulo FP roundoff.
"""

from __future__ import annotations

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from kenobi.models.wan22.dit.model import Wan22DiTModel
from yoda.models.diffusion import ForwardDiffusion


class Wan22TI2VDFAdapter(nn.Module):
    """Diffusion-forcing wrapper over :class:`Wan22DiTModel`.

    Exposes the same interface yoda's Wan2.1 adapter
    (:class:`yoda.models.wan_dit_dfot.WanDiTDiffusionForcingAdapter`) offers:

    - ``forward(z, k, text_embeds, context_mask=None)`` — velocity prediction.
    - ``q_sample(z0, k, noise=None)`` — flow-matching forward process.
    - ``get_snr(k)`` — Signal-to-Noise ratio for SNR-weighted loss.

    The backbone itself is wholly reused from ``kenobi.models.wan22``; there
    is intentionally **no** ``Wan22DiTBackboneDF`` subclass. See feasibility
    report §3.1 for why.

    Args:
        dit_model: A constructed :class:`Wan22DiTModel` (usually produced by
            the caller via ``Wan22DiTModel.from_config(...)``). The adapter
            takes over forward ownership but does not modify its weights.
        forward_diffusion: A :class:`ForwardDiffusion` instance with the
            same ``timesteps`` setting used by the inference scheduler
            (default 1000 for Wan2.2).
        clean_fill_value: Timestep value written into per-frame slots whose
            ``k`` is negative (yoda's "clean / context" marker). Defaults to
            ``0.0`` which matches kenobi's I2V mask-based path where the
            first temporal slot gets ``mask2 * t == 0``.
    """

    def __init__(
        self,
        dit_model: Wan22DiTModel,
        forward_diffusion: ForwardDiffusion,
        clean_fill_value: float = 0.0,
    ):
        super().__init__()
        self.dit_model = dit_model
        self.forward_diffusion = forward_diffusion
        self.clean_fill_value = clean_fill_value

    # -- metadata passthrough -------------------------------------------------

    @property
    def timesteps(self) -> int:
        """Training timestep count (1000 for Wan2.2)."""
        return self.forward_diffusion.timesteps

    @property
    def patch_size(self):
        """DiT patch size ``(pt, ph, pw)`` — needed by the pipeline's seq_len math."""
        return self.dit_model.patch_size

    @property
    def num_train_timesteps(self) -> int:
        """Proxy for scheduler construction."""
        return self.dit_model.num_train_timesteps

    @property
    def device(self) -> torch.device:
        return self.dit_model.device

    @property
    def dtype(self) -> torch.dtype:
        return self.dit_model.dtype

    # -- diffusion-forcing q_sample -----------------------------------------

    def _ensure_forward_diffusion_on(self, device: torch.device) -> None:
        """Lazy-move the ``ForwardDiffusion`` buffers (sigmas) to ``device``.

        Needed because ``YodaWan22TI2V`` parks the DiT on CPU during VAE
        encode/decode; the adapter's submodules (including the sigma
        lookup table) don't automatically follow. Cheap no-op when the
        sigmas are already in place.
        """
        sigmas = self.forward_diffusion.noise_schedule.sigmas
        if sigmas.device != device:
            self.forward_diffusion.to(device)

    def q_sample(
        self,
        z0: Tensor,
        k: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply flow-matching forward diffusion with per-frame sigma.

        Delegates to :meth:`ForwardDiffusion.q_sample`.

        Args:
            z0: Clean latents ``[B, C, T_lat, H_lat, W_lat]``.
            k: Per-frame noise levels ``[B, T_lat]`` in ``[0, timesteps-1]``
                (no ``-1`` allowed here — the clean-marker convention is only
                used during inference, where it's mapped to ``0`` inside
                :meth:`forward`).
            noise: Optional pre-sampled noise ``[B, C, T_lat, H_lat, W_lat]``.
        """
        self._ensure_forward_diffusion_on(z0.device)
        return self.forward_diffusion.q_sample(z0, k, noise)

    def get_snr(self, k: Tensor) -> Tensor:
        """Flow-matching SNR ``(1 - sigma) / (sigma + eps)`` for loss weighting."""
        self._ensure_forward_diffusion_on(k.device)
        return self.forward_diffusion.get_snr(k)

    # -- per-frame k -> per-token t expansion -------------------------------

    def _k_to_per_token_timestep(
        self,
        k: Tensor,
        T_lat: int,
        H_lat: int,
        W_lat: int,
        seq_len: int,
    ) -> Tensor:
        """Expand per-frame ``k`` to per-token timesteps matching the DiT token grid.

        Math mirrors :func:`kenobi.models.wan22.ti2v.WanTI2V._run_denoise`:

        - Map ``k < 0`` (clean-marker convention) to
          :attr:`clean_fill_value`.
        - Broadcast ``k`` to shape ``[B, T_lat, H_lat, W_lat]``.
        - Stride by DiT ``patch_size`` to match the token grid:
          ``k_grid[:, ::pt, ::ph, ::pw]`` -> ``[B, T_tok, H_tok, W_tok]``.
        - Flatten spatial+temporal dims to ``[B, seq_len]``.
        - Right-pad with the last non-padded column's value if the seq is
          shorter than ``seq_len`` (matches kenobi's ``pad-with-t`` trick).

        Args:
            k: ``[B, T_lat]`` per-frame noise levels (may contain ``-1``).
            T_lat, H_lat, W_lat: Latent tensor dims.
            seq_len: DiT's padded token length (``ceil(T_tok * H_tok * W_tok)``).

        Returns:
            ``[B, seq_len]`` per-token timestep tensor, same dtype as ``k`` cast to float.
        """
        if k.dim() != 2:
            raise ValueError(
                f"Wan22TI2VDFAdapter expects k of shape [B, T_lat]; got {tuple(k.shape)}"
            )
        B, k_T = k.shape
        if k_T != T_lat:
            raise ValueError(
                f"k.shape[1]={k_T} does not match T_lat={T_lat}"
            )

        pt, ph, pw = self.patch_size

        # Map clean markers (-1) to clean_fill_value (typically 0).
        k_clean = k.float()
        k_clean = torch.where(
            k_clean < 0,
            torch.full_like(k_clean, self.clean_fill_value),
            k_clean,
        )

        # Broadcast [B, T_lat] -> [B, T_lat, H_lat, W_lat]; the spatial axes
        # get identical values within a frame, which matches kenobi's
        # mask2_tensor[0][:, ::ph, ::pw] * t (same value across all spatial
        # positions of a frame with that t).
        k_grid = k_clean.view(B, T_lat, 1, 1).expand(B, T_lat, H_lat, W_lat)

        # Stride to match DiT token grid.
        k_strided = k_grid[:, ::pt, ::ph, ::pw].contiguous()
        timestep = k_strided.reshape(B, -1)

        # Pad to seq_len if needed. Kenobi pads with the scalar ``t`` (see
        # pipeline_wan22.py Stage 0 call); per-sample we pad with the last
        # per-token value so streaming / AR cases degrade gracefully.
        if timestep.shape[1] < seq_len:
            pad_cols = seq_len - timestep.shape[1]
            last = timestep[:, -1:].expand(B, pad_cols)
            timestep = torch.cat([timestep, last], dim=1)
        elif timestep.shape[1] > seq_len:
            # Backbone requires temp_ts.numel() <= seq_len (assertion).
            timestep = timestep[:, :seq_len]

        return timestep

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        z: Union[Tensor, List[Tensor]],
        k: Tensor,
        text_embeds: Union[Tensor, List[Tensor]],
        context_mask: Optional[Tensor] = None,
    ) -> Union[Tensor, List[Tensor]]:
        """Predict velocity ``v = noise - z_0``.

        Args:
            z: Noisy latents ``[B, C, T_lat, H_lat, W_lat]`` tensor or a list
                of ``[C, T_lat, H_lat, W_lat]`` tensors (DiT list-input
                convention).
            k: ``[B, T_lat]`` per-frame noise levels, ``-1`` = clean.
            text_embeds: T5 embeddings — ``[B, L, D]`` tensor, or a
                list-of-tensor layout matching the DiT's native contract.
            context_mask: Unused today; reserved for history-guidance
                wiring in Stage 2 / 3. Matches the yoda Wan2.1 adapter
                signature for drop-in compatibility.

        Returns:
            Velocity prediction matching ``z`` shape/type (tensor in,
            tensor out; list in, list out).
        """
        input_is_tensor = isinstance(z, torch.Tensor)
        if input_is_tensor:
            if z.dim() != 5:
                raise ValueError(
                    f"Expected z of shape [B, C, T, H, W] when passed as tensor; got {tuple(z.shape)}"
                )
            B, C, T_lat, H_lat, W_lat = z.shape
            x_list = [z[i] for i in range(B)]
        else:
            x_list = list(z)
            B = len(x_list)
            C, T_lat, H_lat, W_lat = x_list[0].shape

        # Derive seq_len from patch size (matches kenobi convention).
        pt, ph, pw = self.patch_size
        seq_len = math.ceil((T_lat / pt) * (H_lat / ph) * (W_lat / pw))

        # Per-frame k -> per-token timestep.
        timestep = self._k_to_per_token_timestep(
            k, T_lat=T_lat, H_lat=H_lat, W_lat=W_lat, seq_len=seq_len,
        )

        # Text context normalization: Wan22DiTModel accepts list or tensor.
        if isinstance(text_embeds, torch.Tensor):
            if text_embeds.dim() == 3:
                context_list = [text_embeds[i] for i in range(B)]
            elif text_embeds.dim() == 2:
                context_list = [text_embeds] * B if B > 1 else [text_embeds]
            else:
                raise ValueError(
                    f"text_embeds tensor must be 2D [L, D] or 3D [B, L, D]; got {tuple(text_embeds.shape)}"
                )
        else:
            context_list = list(text_embeds)

        output_list = self.dit_model(
            x=x_list,
            timesteps=timestep,
            text_embeddings=context_list,
            seq_len=seq_len,
        )

        if input_is_tensor:
            return torch.stack(output_list)
        return output_list

    # -- checkpoint helpers (deferred to Stage 3) ---------------------------

    def save_lora(self, path):  # pragma: no cover — Stage 3
        raise NotImplementedError(
            "LoRA save/load is Stage 3 (see yoda/training/lora.py)."
        )

    def load_lora(self, path):  # pragma: no cover — Stage 3
        raise NotImplementedError(
            "LoRA save/load is Stage 3 (see yoda/training/lora.py)."
        )


__all__ = ["Wan22TI2VDFAdapter"]
