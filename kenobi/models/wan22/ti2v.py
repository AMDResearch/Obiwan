# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 TI2V-5B pipeline.

Orchestrates:

- :class:`kenobi.models.t5.T5EncoderModel` (UMT5-XXL; identical file to Wan2.1)
- :class:`kenobi.models.wan22.vae.model.Wan22VAE` (48-ch, patchified 16x16x4)
- :class:`kenobi.models.wan22.dit.model.Wan22DiTModel` (per-token time modulation)

Unlike Wan2.1 I2V the first-frame conditioning is **not** channel-concatenated
and there is **no** CLIP vision branch. The image is VAE-encoded to a single
temporal slot of the latent, a two-mask tuple (``mask1``, ``mask2`` via
:func:`~kenobi.models.wan22.utils.masks_like`) holds that slot clean across
denoising, and the DiT receives **per-token mask-modulated timesteps**.

Single-GPU inference with CPU offload is the only supported mode in v1 (no
FSDP / Ulysses). DiT is parked on CPU during VAE encode / decode to free HBM.
"""

from __future__ import annotations

import gc
import logging
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.amp as amp
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from holocron.solvers.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from holocron.solvers.fm_solvers_unipc import FlowUniPCMultistepScheduler

from kenobi.models.wan21.t5 import T5EncoderModel
from kenobi.models.wan22.dit.model import Wan22DiTModel
from kenobi.models.wan22.utils import (
    WAN22_SAMPLE_NEG_PROMPT,
    best_output_size,
    masks_like,
)
from kenobi.models.wan22.vae.model import Wan22VAE
from kenobi.utils.wan22_utils import download_wan22_model, verify_wan22_model

logger = logging.getLogger(__name__)


def _pixel_to_latent_image(
    image: torch.Tensor, ow: int, oh: int, device: torch.device
) -> torch.Tensor:
    """Resize (Lanczos), center-crop, convert to the ``[3, 1, H, W]`` tensor the VAE wants.

    Accepts ``[3, H, W]`` or ``[1, 3, H, W]`` float image in ``[-1, 1]``
    (matching ``main.load_i2v_conditioning_image``) or ``[0, 255]`` uint8 (fallback).
    """
    if image.dim() == 4:
        assert image.shape[0] == 1, "batch of 1 expected for I2V conditioning"
        image = image[0]
    if image.dtype != torch.float32:
        image = image.float()
    # If looks like [0, 255], normalise to [-1, 1].
    if image.max() > 1.5:
        image = image / 255.0 * 2.0 - 1.0

    # Bicubic resize (torchvision does not expose Lanczos at tensor level; bicubic
    # is what the reference uses when we stay in tensor space).
    _, ih, iw = image.shape
    scale = max(ow / iw, oh / ih)
    new_w = round(iw * scale)
    new_h = round(ih * scale)
    image = F.interpolate(
        image.unsqueeze(0),
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False,
    )[0]

    # Center crop.
    x1 = (image.shape[2] - ow) // 2
    y1 = (image.shape[1] - oh) // 2
    image = image[:, y1 : y1 + oh, x1 : x1 + ow]
    assert image.shape[1] == oh and image.shape[2] == ow

    # Shape to [B=1, C=3, F=1, H, W] for the VAE encoder.
    image = image.clamp_(-1.0, 1.0).unsqueeze(0).unsqueeze(2)
    return image.to(device=device)


class WanTI2V:
    """Wan2.2 TI2V-5B unified text + image-to-video pipeline."""

    def __init__(self, cfg: DictConfig):
        self.model_id: str = cfg.model_id
        self.checkpoint_dir = cfg.checkpoint_dir
        self.sample_neg_prompt: str = str(
            cfg.get("sample_neg_prompt", WAN22_SAMPLE_NEG_PROMPT)
        )

        if self.checkpoint_dir is None or not verify_wan22_model(
            self.checkpoint_dir
        ):
            logger.info("Downloading Wan2.2 model: %s", self.model_id)
            self.checkpoint_dir = download_wan22_model(self.model_id)
        else:
            self.checkpoint_dir = Path(self.checkpoint_dir)

        logger.info("Initializing T5 text encoder...")
        self.text_encoder = T5EncoderModel.from_config(cfg.t5)
        logger.info("Initializing Wan2.2 VAE...")
        self.vae = Wan22VAE.from_config(cfg.vae)
        logger.info("Initializing Wan2.2 DiT...")
        self.dit = Wan22DiTModel.from_config(cfg.dit)

        self.dit.to(self.dit.device)
        self.vae.to(self.vae.device)
        self.dit.eval().requires_grad_(False)
        self.vae.eval().requires_grad_(False)

        logger.info(
            "WanTI2V initialized (DiT device=%s, VAE device=%s)",
            self.dit.device,
            self.vae.device,
        )

    # ------------------------------------------------------------------
    # text encoding
    # ------------------------------------------------------------------
    def encode_text(
        self, text: Union[str, Sequence[str]]
    ) -> List[torch.Tensor]:
        if isinstance(text, str):
            text = [text]
        return self.text_encoder(list(text), self.text_encoder.device)

    # ------------------------------------------------------------------
    # generation entry point
    # ------------------------------------------------------------------
    def generate(
        self,
        input_prompt: str,
        image: Optional[torch.Tensor] = None,
        size: Tuple[int, int] = (1280, 704),
        max_area: int = 704 * 1280,
        frame_num: int = 121,
        shift: float = 5.0,
        sample_solver: str = "unipc",
        sampling_steps: int = 50,
        guide_scale: float = 5.0,
        neg_prompt: str = "",
        seed: int = -1,
        offload_model: bool = True,
    ) -> torch.Tensor:
        """Return ``[3, F, H, W]`` video tensor in roughly ``[-1, 1]``.

        Args:
            input_prompt: Positive text prompt.
            image: Optional conditioning image ``[3, H, W]`` or
                ``[1, 3, H, W]`` in ``[-1, 1]``. ``None`` triggers T2V mode.
            size: Target ``(width, height)`` for T2V; ignored in I2V (where the
                image's aspect ratio and ``max_area`` drive the output size).
            max_area: Pixel budget for I2V output resolution selection.
            frame_num: Number of output frames. Must satisfy ``(frame_num - 1) % 4 == 0``.
            shift, sample_solver, sampling_steps, guide_scale, neg_prompt,
            seed, offload_model: standard WAN knobs.
        """
        if neg_prompt == "":
            neg_prompt = self.sample_neg_prompt
        if seed < 0:
            seed = random.randint(0, sys.maxsize)

        if image is not None:
            return self._i2v(
                input_prompt=input_prompt,
                image=image,
                max_area=max_area,
                frame_num=frame_num,
                shift=shift,
                sample_solver=sample_solver,
                sampling_steps=sampling_steps,
                guide_scale=guide_scale,
                neg_prompt=neg_prompt,
                seed=seed,
                offload_model=offload_model,
            )
        return self._t2v(
            input_prompt=input_prompt,
            size=size,
            frame_num=frame_num,
            shift=shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            neg_prompt=neg_prompt,
            seed=seed,
            offload_model=offload_model,
        )

    # ------------------------------------------------------------------
    # text-to-video
    # ------------------------------------------------------------------
    def _t2v(
        self,
        input_prompt: str,
        size: Tuple[int, int],
        frame_num: int,
        shift: float,
        sample_solver: str,
        sampling_steps: int,
        guide_scale: float,
        neg_prompt: str,
        seed: int,
        offload_model: bool,
    ) -> torch.Tensor:
        F_num = frame_num
        vs = self.vae.vae_stride
        target_shape = (
            self.vae.z_channels,
            (F_num - 1) // vs[0] + 1,
            size[1] // vs[1],
            size[0] // vs[2],
        )
        seq_len = math.ceil(
            (target_shape[2] * target_shape[3])
            / (self.dit.patch_size[1] * self.dit.patch_size[2])
            * target_shape[1]
        )

        dit_dev = self.dit.device
        seed_g = torch.Generator(device=dit_dev)
        seed_g.manual_seed(seed)

        context = self.encode_text([input_prompt])
        context_null = self.encode_text([neg_prompt])
        if offload_model:
            self.text_encoder.model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        context = [t.to(dit_dev) for t in context]
        context_null = [t.to(dit_dev) for t in context_null]

        noise = torch.randn(
            target_shape[0],
            target_shape[1],
            target_shape[2],
            target_shape[3],
            dtype=torch.float32,
            device=dit_dev,
            generator=seed_g,
        )

        latents = self._run_denoise(
            noise=noise,
            cond_latent=None,
            context_cond=context,
            context_null=context_null,
            seq_len=seq_len,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            shift=shift,
            guide_scale=guide_scale,
            seed_g=seed_g,
            offload_model=offload_model,
            use_mask=False,
        )

        return self._decode_to_video(latents, offload_model)

    # ------------------------------------------------------------------
    # image-to-video
    # ------------------------------------------------------------------
    def _i2v(
        self,
        input_prompt: str,
        image: torch.Tensor,
        max_area: int,
        frame_num: int,
        shift: float,
        sample_solver: str,
        sampling_steps: int,
        guide_scale: float,
        neg_prompt: str,
        seed: int,
        offload_model: bool,
    ) -> torch.Tensor:
        vs = self.vae.vae_stride
        p = self.dit.patch_size

        # Output size: align to (dw, dh) = (patch_w * stride_w, patch_h * stride_h).
        # For TI2V-5B that's (2 * 16, 2 * 16) = (32, 32).
        if image.dim() == 4:
            _, _, ih, iw = image.shape
        else:
            _, ih, iw = image.shape
        dw = p[2] * vs[2]
        dh = p[1] * vs[1]
        ow, oh = best_output_size(iw, ih, dw, dh, max_area)

        dit_dev = self.dit.device
        vae_dev = self.vae.device

        # Encode image -> single-frame latent (park DiT on CPU during VAE encode
        # so the big DiT weights don't compete for HBM).
        park_dit = dit_dev.type == "cuda" and vae_dev.type == "cuda"
        if park_dit:
            self.dit.cpu()
            torch.cuda.empty_cache()

        pixel_cond = _pixel_to_latent_image(image, ow, oh, vae_dev)
        vae_dt = "cuda" if vae_dev.type == "cuda" else "cpu"
        with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
            with torch.no_grad():
                z = self.vae.encode(pixel_cond.to(dtype=self.vae.dtype))
        # z shape: [1, z_dim, 1, oh/16, ow/16]

        if park_dit:
            self.vae.cpu()
            z = z.detach().cpu()
            torch.cuda.empty_cache()

        # Derive noise shape from VAE output to absorb any rounding.
        _, z_dim, _, hl, wl = z.shape
        t_lat = (frame_num - 1) // vs[0] + 1
        seq_len = (
            t_lat * hl * wl // (p[1] * p[2])
        )

        seed_g = torch.Generator(device=dit_dev)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            z_dim,
            t_lat,
            hl,
            wl,
            dtype=torch.float32,
            device=dit_dev,
            generator=seed_g,
        )

        # Build conditioning latent tensor on the DiT device with the first temporal
        # slot = encoded image and the remaining slots = zeros. This gets blended
        # every step via ``(1 - mask2) * cond + mask2 * latent``.
        cond_first = z[:, :, 0, :, :].squeeze(0).to(dit_dev).to(dtype=torch.float32)
        cond_latent = torch.zeros_like(noise)
        cond_latent[:, 0, :, :] = cond_first

        # T5 encode after VAE offload so big encoders don't overlap on GPU.
        context = self.encode_text([input_prompt])
        context_null = self.encode_text([neg_prompt])
        if offload_model:
            self.text_encoder.model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        context = [t.to(dit_dev) for t in context]
        context_null = [t.to(dit_dev) for t in context_null]

        if park_dit:
            self.dit.to(dit_dev)
            torch.cuda.empty_cache()

        latents = self._run_denoise(
            noise=noise,
            cond_latent=cond_latent,
            context_cond=context,
            context_null=context_null,
            seq_len=seq_len,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            shift=shift,
            guide_scale=guide_scale,
            seed_g=seed_g,
            offload_model=offload_model,
            use_mask=True,
        )

        return self._decode_to_video(latents, offload_model, park_dit=park_dit)

    # ------------------------------------------------------------------
    # shared denoising loop
    # ------------------------------------------------------------------
    def _run_denoise(
        self,
        noise: torch.Tensor,
        cond_latent: Optional[torch.Tensor],
        context_cond: List[torch.Tensor],
        context_null: List[torch.Tensor],
        seq_len: int,
        sample_solver: str,
        sampling_steps: int,
        shift: float,
        guide_scale: float,
        seed_g: torch.Generator,
        offload_model: bool,
        use_mask: bool,
    ) -> torch.Tensor:
        """Single-tensor denoise with optional mask-based I2V re-injection.

        ``noise`` has shape ``[C, T, H, W]`` (per-sample, no batch dim). When
        ``use_mask`` is True, ``cond_latent`` is the same shape with the first
        temporal slot holding the VAE-encoded image and zeros elsewhere; the
        mask is derived via :func:`masks_like` and re-applied every step.
        """
        dit_dev = self.dit.device

        if sample_solver == "unipc":
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps(sampling_steps, device=dit_dev, shift=shift)
            timesteps = scheduler.timesteps
        elif sample_solver == "dpm++":
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(
                scheduler, device=dit_dev, sigmas=sampling_sigmas
            )
        else:
            raise NotImplementedError(f"Unsupported solver: {sample_solver}")

        # Build the per-token mask: for I2V, mask2 zero'd at t=0 (clean frame).
        _, mask2 = masks_like([noise], zero=use_mask)
        mask2_tensor = mask2[0].to(dit_dev)  # [C, T, H, W]

        latent = noise
        if use_mask:
            assert cond_latent is not None
            latent = (1.0 - mask2_tensor) * cond_latent + mask2_tensor * latent

        # Per-token timestep stride: follow the DiT's spatial patch_size.
        patch_h, patch_w = self.dit.patch_size[1], self.dit.patch_size[2]

        if offload_model:
            self.dit.to(dit_dev)

        dev_type = "cuda" if dit_dev.type == "cuda" else "cpu"
        arg_c = {"text_embeddings": context_cond, "seq_len": seq_len}
        arg_null = {"text_embeddings": context_null, "seq_len": seq_len}

        with amp.autocast(device_type=dev_type, dtype=self.dit.dtype), torch.no_grad():
            for t in tqdm(timesteps, desc="Wan2.2 TI2V denoise"):
                # Build per-token timestep tensor matching the DiT token grid.
                temp_ts = (
                    mask2_tensor[0][:, ::patch_h, ::patch_w] * t
                ).flatten()
                if temp_ts.numel() < seq_len:
                    pad = temp_ts.new_ones(seq_len - temp_ts.numel()) * t
                    temp_ts = torch.cat([temp_ts, pad])
                timestep = temp_ts.unsqueeze(0)

                noise_pred_cond = self.dit(
                    x=[latent],
                    timesteps=timestep,
                    **arg_c,
                )[0]
                if offload_model and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if guide_scale > 1.0:
                    noise_pred_uncond = self.dit(
                        x=[latent],
                        timesteps=timestep,
                        **arg_null,
                    )[0]
                    noise_pred = noise_pred_uncond + guide_scale * (
                        noise_pred_cond - noise_pred_uncond
                    )
                else:
                    noise_pred = noise_pred_cond

                # Scheduler expects a batch dim.
                latent_b = latent.unsqueeze(0)
                step_out = scheduler.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latent_b,
                    return_dict=False,
                    generator=seed_g,
                )[0]
                latent = step_out.squeeze(0)

                if use_mask:
                    assert cond_latent is not None
                    latent = (
                        (1.0 - mask2_tensor) * cond_latent
                        + mask2_tensor * latent
                    )

        if offload_model:
            self.dit.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return latent

    # ------------------------------------------------------------------
    # decode + offload choreography
    # ------------------------------------------------------------------
    def _decode_to_video(
        self,
        latent: torch.Tensor,
        offload_model: bool,
        park_dit: bool = False,
    ) -> torch.Tensor:
        vae_dev = self.vae.device
        dit_dev = self.dit.device

        if park_dit:
            self.dit.cpu()
            torch.cuda.empty_cache()
        self.vae.to(vae_dev)

        vae_dt = "cuda" if vae_dev.type == "cuda" else "cpu"
        with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
            with torch.no_grad():
                video = self.vae.decode(
                    latent.unsqueeze(0).to(device=vae_dev, dtype=self.vae.dtype)
                )
        video = video.clamp_(-1.0, 1.0).float()

        if park_dit:
            self.dit.to(dit_dev)
        if offload_model:
            self.vae.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        return video

    # ------------------------------------------------------------------
    # factory
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: Union[str, DictConfig, dict],
        config_dir: Optional[str] = None,
        **kwargs,
    ) -> "WanTI2V":
        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "kenobi/configs"
            cfg = load_config(config_dir, config)
            if hasattr(cfg, "model"):
                cfg = cfg.model
        elif isinstance(config, DictConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")

        if kwargs:
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))
        return cls(cfg)


__all__ = ["WanTI2V"]
