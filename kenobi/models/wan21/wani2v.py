# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 image-to-video pipeline: CLIP vision tokens + T5 + 36-channel DiT + VAE.
"""

from __future__ import annotations

import gc
import logging
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.amp as amp
from omegaconf import DictConfig
from tqdm import tqdm

from kenobi.models.wan21.clip import WanOpenCLIPVisionEncoder
from kenobi.models.wan21.dit.model import WanDiTModel
from kenobi.models.wan21.i2v_utils import (
    build_wan_i2v_latent_input,
    first_frame_video_tensor,
    latent_mask_first_frame,
)
from kenobi.models.wan21.t5 import T5EncoderModel
from kenobi.models.wan21.vae import Wan21VAE
from kenobi.utils.wan21_utils import download_wan21_model, verify_wan21_model
from holocron.solvers.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from holocron.solvers.fm_solvers_unipc import FlowUniPCMultistepScheduler

logger = logging.getLogger(__name__)


class WANI2V:
    """Orchestrates CLIP, T5, VAE, and I2V DiT (``in_channels=36``)."""

    def __init__(self, cfg: DictConfig):
        from omegaconf import OmegaConf

        self.model_id = cfg.model_id
        self.checkpoint_dir = cfg.checkpoint_dir
        self.sample_neg_prompt = cfg.sample_neg_prompt

        if self.checkpoint_dir is None or not verify_wan21_model(self.checkpoint_dir):
            logger.info("Downloading WAN2.1 I2V model: %s", self.model_id)
            self.checkpoint_dir = download_wan21_model(self.model_id)
        else:
            self.checkpoint_dir = Path(self.checkpoint_dir)

        logger.info("Initializing CLIP vision encoder...")
        self.clip_encoder = WanOpenCLIPVisionEncoder.from_config(cfg.clip)
        logger.info("Initializing text encoder...")
        self.text_encoder = T5EncoderModel.from_config(cfg.t5)
        logger.info("Initializing VAE...")
        self.vae = Wan21VAE.from_config(cfg.vae)
        logger.info("Initializing DiT (I2V)...")
        self.dit = WanDiTModel.from_config(cfg.dit)

        if not self.dit.i2v:
            raise ValueError("WANI2V requires dit.i2v=true and dit.in_channels=36")

        self.dit.to(self.dit.device)
        self.vae.to(self.vae.device)
        self.dit.eval().requires_grad_(False)
        self.vae.eval().requires_grad_(False)

        logger.info("WAN I2V initialized; DiT device=%s", self.dit.device)

    def encode_text(self, text: Union[str, List[str]]) -> List[torch.Tensor]:
        if isinstance(text, str):
            text = [text]
        return self.text_encoder(text, self.text_encoder.device)

    def encode_image(self, image: torch.Tensor) -> List[torch.Tensor]:
        """Raw CLIP tokens per sample; same device as CLIP config."""
        dev = self.clip_encoder.device
        return self.clip_encoder(image.to(dev), dev)

    def generate(
        self,
        image: torch.Tensor,
        input_prompt: str,
        size: Tuple[int, int] = (832, 480),
        frame_num: int = 81,
        shift: float = 5.0,
        sample_solver: str = "unipc",
        sampling_steps: int = 50,
        guide_scale: float = 5.0,
        neg_prompt: str = "",
        seed: int = -1,
        offload_model: bool = True,
        output_latents: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            image: First frame [3, H, W] or [1, 3, H, W], roughly [-1, 1] or [0, 1]
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        # Prior generate() may have parked encoders on CPU; restore for this forward.
        # OpenCLIP: only ``visual`` is used on GPU (see WanOpenCLIPVisionEncoder.__call__), not the full _model.
        self.text_encoder.model.to(self.text_encoder.device)
        if getattr(self.clip_encoder, "_model", None) is not None and not self.clip_encoder.stub_mode:
            self.clip_encoder._model.visual.to(
                device=self.clip_encoder.device, dtype=self.clip_encoder.dtype
            )

        F = frame_num
        w, h = size[0], size[1]
        # Latent layout follows pixel H×W; noise is sized from (w,h), so the conditioning frame must match.
        if image.shape[-2] != h or image.shape[-1] != w:
            idtype = image.dtype
            image = torch.nn.functional.interpolate(
                image.float(), size=(h, w), mode="bicubic", align_corners=False
            ).to(idtype)

        if neg_prompt == "":
            neg_prompt = self.sample_neg_prompt
        if seed < 0:
            seed = random.randint(0, sys.maxsize)

        # Park DiT on CPU during VAE encode so a large I2V DiT does not exhaust GPU VRAM
        # before the VAE forward (DiT is moved back immediately after encode).
        dit_dev = self.dit.device
        vae_dev = self.vae.device
        park_dit_for_vae = dit_dev.type == "cuda" and vae_dev.type == "cuda"
        if park_dit_for_vae:
            self.dit.cpu()
            torch.cuda.empty_cache()

        first_vid = first_frame_video_tensor(image.to(self.vae.device), F)
        vae_dev_type = "cuda" if self.vae.device.type == "cuda" else "cpu"
        with amp.autocast(device_type=vae_dev_type, dtype=self.vae.dtype):
            with torch.no_grad():
                dist = self.vae.encode(first_vid.to(dtype=self.vae.dtype))
                # Normalise raw VAE mu into the zero-mean/unit-var latent space
                # that the DiT was trained on: z_norm = (mu - mean) / std.
                # (Kenobi's VAE backbone returns raw mu; the original Wan2.1
                # applies this inside encode().)
                cond_lat = (dist.mode() - self.vae.mean.view(1, -1, 1, 1, 1)) * (
                    1.0 / self.vae.std
                ).view(1, -1, 1, 1, 1)

        if park_dit_for_vae:
            # Drop VAE weights from GPU and stash latents on CPU so T5/CLIP + DiT reload fit in VRAM.
            self.vae.cpu()
            cond_lat = cond_lat.detach().cpu()
            torch.cuda.empty_cache()

        # Noise and DiT seq_len must follow the VAE latent shape (encoder rounding can differ from closed-form (F,w,h) math).
        b_lat, _, t_lat, h_lat, w_lat = cond_lat.shape
        seq_len = math.ceil(
            (h_lat * w_lat)
            / (self.dit.patch_size[1] * self.dit.patch_size[2])
            * t_lat
        )

        # T5 + CLIP while DiT stays off GPU (avoids OOM when moving CLIP next to a full 14B DiT).
        mask = latent_mask_first_frame(
            b_lat,
            tuple(cond_lat.shape[2:]),
            device=cond_lat.device,
            dtype=cond_lat.dtype,
        )

        context = self.encode_text([input_prompt])
        context_null = self.encode_text([neg_prompt])

        clip_dev = self.clip_encoder.device
        img_tokens = self.encode_image(image.to(clip_dev))

        # T5 XXL + CLIP ViT-H compete with 14B DiT; embeddings are already materialized on GPU lists below.
        if dit_dev.type == "cuda":
            self.text_encoder.model.cpu()
            if getattr(self.clip_encoder, "_model", None) is not None and not self.clip_encoder.stub_mode:
                self.clip_encoder._model.visual.cpu()
            torch.cuda.empty_cache()

        if park_dit_for_vae:
            self.dit.to(dit_dev)
            torch.cuda.empty_cache()

        seed_g = torch.Generator(device=self.dit.device)
        seed_g.manual_seed(seed)

        context = [t.to(self.dit.device) for t in context]
        context_null = [t.to(self.dit.device) for t in context_null]
        img_tokens = [t.to(self.dit.device) for t in img_tokens]

        noise = torch.randn(
            b_lat,
            self.vae.z_channels,
            t_lat,
            h_lat,
            w_lat,
            dtype=torch.float32,
            device=self.dit.device,
            generator=seed_g,
        )

        dev_type = "cuda" if self.dit.device.type == "cuda" else "cpu"
        with amp.autocast(device_type=dev_type, dtype=self.dit.dtype), torch.no_grad():
            latents = self._sample_diffusion(
                noise=noise,
                mask_latents=mask.to(self.dit.device),
                cond_latents=cond_lat.to(self.dit.device),
                context=context,
                context_null=context_null,
                context_image=img_tokens,
                seq_len=seq_len,
                sample_solver=sample_solver,
                sampling_steps=sampling_steps,
                shift=shift,
                guide_scale=guide_scale,
                seed_g=seed_g,
                offload_model=offload_model,
            )

        if output_latents:
            return latents
        if park_dit_for_vae:
            self.dit.cpu()
            torch.cuda.empty_cache()
        self.vae.to(vae_dev)
        videos = self.vae.decode(latents.to(vae_dev))
        if park_dit_for_vae:
            self.dit.to(dit_dev)
        if offload_model:
            self.vae.cpu()
            torch.cuda.empty_cache()
            gc.collect()
        return videos

    def _sample_diffusion(
        self,
        noise: torch.Tensor,
        mask_latents: torch.Tensor,
        cond_latents: torch.Tensor,
        context: List[torch.Tensor],
        context_null: List[torch.Tensor],
        context_image: List[torch.Tensor],
        seq_len: int,
        sample_solver: str,
        sampling_steps: int,
        shift: float,
        guide_scale: float,
        seed_g: torch.Generator,
        offload_model: bool,
    ) -> torch.Tensor:
        latents = noise
        arg_c = {
            "text_embeddings": context,
            "context_image_embeddings": context_image,
            "seq_len": seq_len,
        }
        arg_null = {
            "text_embeddings": context_null,
            "context_image_embeddings": context_image,
            "seq_len": seq_len,
        }

        if sample_solver == "unipc":
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sample_scheduler.set_timesteps(sampling_steps, device=self.dit.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == "dpm++":
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(
                sample_scheduler, device=self.dit.device, sigmas=sampling_sigmas
            )
        else:
            raise NotImplementedError("Unsupported solver.")

        if offload_model:
            self.dit.to(self.dit.device)

        for t in tqdm(timesteps, desc="I2V denoise"):
            x_cat = build_wan_i2v_latent_input(latents, mask_latents, cond_latents)
            timestep = t.unsqueeze(0)
            if guide_scale <= 1.0:
                noise_pred = self.dit(x=x_cat, timesteps=timestep, **arg_c)
            else:
                noise_pred_cond = self.dit(x=x_cat, timesteps=timestep, **arg_c)
                if self.dit.device.type == "cuda":
                    torch.cuda.empty_cache()
                noise_pred_uncond = self.dit(x=x_cat, timesteps=timestep, **arg_null)
                noise_pred = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond
                )
            latents = sample_scheduler.step(
                noise_pred, t, latents, return_dict=False, generator=seed_g
            )[0]

        if offload_model:
            self.dit.cpu()
            torch.cuda.empty_cache()

        return latents

    @classmethod
    def from_config(
        cls,
        config: Union[str, DictConfig, dict],
        config_dir: Optional[str] = None,
        **kwargs,
    ) -> "WANI2V":
        from omegaconf import DictConfig as OC, OmegaConf

        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "kenobi/configs"
            cfg = load_config(config_dir, config)
            if hasattr(cfg, "model"):
                cfg = cfg.model
        elif isinstance(config, OC):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")
        if kwargs:
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))
        return cls(cfg)
