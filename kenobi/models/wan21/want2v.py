# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 Text-to-Video Generation Class
Orchestrates text encoder, VAE, and DiT model for video generation.

This class abstracts the complexity of loading and coordinating WAN2.1 components
and provides a clean interface for text-to-video generation.
"""

import gc
import logging
import math
import random
import sys
from typing import Optional, Union, Tuple, List
from pathlib import Path

import torch

from omegaconf import DictConfig
import torch.amp as amp
from tqdm import tqdm

from kenobi.models.wan21.dit.model import WanDiTModel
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


class WANT2V:
    """
    WAN2.1 Text-to-Video generation model.
    
    This class orchestrates the complete WAN2.1 pipeline:
    - Text encoding using UMT5-XXL
    - Video generation using DiT backbone
    - VAE decoding for final video output
    
    Based on the original WanT2V implementation but adapted for our codebase.
    """

    def __init__(self, cfg: "DictConfig"):
        """
        Initialize WAN2.1 T2V model from an OmegaConf/DictConfig.

        Config must be fully resolved before calling (e.g. by Hydra or the caller).
        Device and precision are in sub-configs (config.dit, config.vae, config.t5).
        Model-level keys: model_id, checkpoint_dir, sample_neg_prompt.

        Args:
            config: Resolved model DictConfig with nested dit, vae, t5 keys.
        """
        from omegaconf import OmegaConf

        # Pipeline-level state (no device/precision at pipeline level)
        self.model_id = cfg.model_id
        self.checkpoint_dir = cfg.checkpoint_dir
        self.sample_neg_prompt = cfg.sample_neg_prompt

        # Resolve checkpoint_dir (download if missing) 
        if self.checkpoint_dir is None or not verify_wan21_model(self.checkpoint_dir):
            logger.info(f"Downloading WAN2.1 model: {self.model_id}")
            self.checkpoint_dir = download_wan21_model(self.model_id)
        else:
            logger.info(f"Using existing WAN2.1 model: {self.checkpoint_dir}")
            self.checkpoint_dir = Path(self.checkpoint_dir)

        # Instantiate sub-models from their configs (device/precision come from dit/vae/t5 only)
        logger.info("Initializing text encoder...")
        self.text_encoder = T5EncoderModel.from_config(cfg.t5)

        logger.info("Initializing VAE...")
        self.vae = Wan21VAE.from_config(cfg.vae)
        logger.info("Initializing DiT model...")
        self.dit = WanDiTModel.from_config(cfg.dit)

        # Derive device/precision from sub-models (no pipeline-level device/precision)
        self.dit.to(self.dit.device)
        self.vae.to(self.vae.device)
        self.dit.eval().requires_grad_(False)
        self.vae.eval().requires_grad_(False)

        logger.info(f"WAN2.1 T2V model initialized on device {self.dit.device}")
    
    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        Encode text to embeddings.
        
        Args:
            text: Text string or list of strings
            
        Returns:
            Text embeddings [B, text_len, text_dim]
        """
        if isinstance(text, str):
            text = [text]
        
        # Tokenize and encode text
        text_emb = self.text_encoder(text, self.text_encoder.device)
        
        # The text encoder returns a list, so take the first (and only) element
        # return text_emb[0].unsqueeze(0)  # Add batch dimension back
        return text_emb
    
    def generate(
        self,
        input_prompt: str,
        size: Tuple[int, int] = (256, 256),
        frame_num: int = 16,
        shift: float = 5.0,
        sample_solver: str = 'unipc',
        sampling_steps: int = 50,
        guide_scale: float = 5.0,
        neg_prompt: str = "",
        seed: int = -1,
        offload_model: bool = True,
        output_latents: bool = False,
        dump_dir: Optional[Path] = None,
    ) -> torch.Tensor:
        """
        Generate video from text prompt.
        
        Args:
            input_prompt: Text prompt for video generation
            size: Video resolution (width, height)
            frame_num: Number of frames to generate
            shift: Noise schedule shift parameter
            sample_solver: Sampling method ('unipc' or 'dpm++')
            sampling_steps: Number of denoising steps
            guide_scale: Classifier-free guidance scale
            neg_prompt: Negative prompt (empty string falls back to model's sample_neg_prompt)
            seed: Random seed (-1 for random)
            offload_model: Whether to offload models to CPU during generation
            output_latents: Whether to output latents instead of video
        Returns:
            Generated video tensor [C, N, H, W]
        """
        # Preprocess parameters
        F = frame_num
        
        # Calculate target latent shape after VAE encoding
        # target_shape below represents the compressed latent space dimensions:
        #   [0] z_channels (16): Number of channels in VAE latent space
        #   [1] Temporal (T_latent): Compressed temporal dimension
        #       Formula: (F - 1) // vae_stride[0] + 1
        #       Example: (16 - 1) // 4 + 1 = 4 latent frames
        #   [2] Height (H_latent): Compressed spatial height
        #       Formula: H // vae_stride[1]
        #       Example: 256 // 8 = 32 latent height
        #   [3] Width (W_latent): Compressed spatial width  
        #       Formula: W // vae_stride[2]
        #       Example: 256 // 8 = 32 latent width
        # 
        # The VAE compresses video (C, F, H, W) → (z_channels, T_latent, H_latent, W_latent)
        # with stride (4, 8, 8) for temporal and spatial dimensions respectively

        target_shape = (
            self.vae.z_channels,
            (F - 1) // self.vae.vae_stride[0] + 1,
            size[1] // self.vae.vae_stride[1],
            size[0] // self.vae.vae_stride[2]
        )
        
        # Calculate sequence length for DiT
        seq_len = math.ceil(
            (target_shape[2] * target_shape[3]) / 
            (self.dit.patch_size[1] * self.dit.patch_size[2]) * 
            target_shape[1]
        )
        
        if neg_prompt == "":
            neg_prompt = self.sample_neg_prompt
        
        # Set seed
        if seed < 0:
            seed = random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.dit.device)
        seed_g.manual_seed(seed)
        
        # Encode text prompts
        context = self.encode_text([input_prompt])
        context_null = self.encode_text([neg_prompt])
        # Move text embeddings to correct device
        context = [t.to(self.dit.device) for t in context]
        context_null = [t.to(self.dit.device) for t in context_null]

        # # Save context and context_null tensors to "output" directory in project root
        # output_dir = Path(__file__).resolve().parent.parent.parent / "output"
        # output_dir.mkdir(parents=True, exist_ok=True)
        # # context and context_null are lists of tensors (each batch item), grab the tensors
        # context_tensor = context[0] if isinstance(context, list) and len(context) == 1 else context
        # context_null_tensor = context_null[0] if isinstance(context_null, list) and len(context_null) == 1 else context_null
        # context_out_path = output_dir / "context.pt"
        # context_null_out_path = output_dir / "context_null.pt"
        # torch.save(context_tensor, context_out_path)
        # torch.save(context_null_tensor, context_null_out_path)
        # print(f"[WanT2V] context shape: {context_tensor.shape}")
        # print(f"[WanT2V] context_null shape: {context_null_tensor.shape}")


        # Initialize noise
        noise = torch.randn(
            target_shape[0],
            target_shape[1],
            target_shape[2],
            target_shape[3],
            dtype=torch.float32,
            device=self.dit.device,
            generator=seed_g
        )
        # Output all input parameters to this function for debugging
        print("[WanT2V.generate] Input Parameters:")
        print(f"  input_prompt: {input_prompt}")
        print(f"  size: {size}")
        print(f"  frame_num: {frame_num}")
        print(f"  sampling_steps: {sampling_steps}")
        print(f"  shift: {shift}")
        print(f"  sample_solver: {sample_solver}")
        print(f"  guide_scale: {guide_scale}")
        print(f"  neg_prompt: {neg_prompt}")
        print(f"  seed: {seed}")
        print(f"  offload_model: {offload_model}")
        print(f"  output_latents: {locals().get('output_latents', None)}")
        print(f"  target_shape: {target_shape}")
        print(f"  seq_len: {seq_len}")
        with amp.autocast(device_type="cuda", dtype=self.dit.dtype), torch.no_grad():
            # Generate video using diffusion
            latents = self._sample_diffusion(
                noise=noise,
                context=context,
                context_null=context_null,
                seq_len=seq_len,
                sample_solver=sample_solver,
                sampling_steps=sampling_steps,
                shift=shift,
                guide_scale=guide_scale,
                seed_g=seed_g,
                offload_model=offload_model,
                dump_dir=dump_dir,
            )
        
        
        if output_latents:
            videos = latents
        else:
            videos = self.vae.decode(latents)
        
        if offload_model:
            self.vae.cpu()
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.synchronize()
        
        return videos
    
    def _sample_diffusion(
        self,
        noise: torch.Tensor,
        context: torch.Tensor,
        context_null: torch.Tensor,
        seq_len: int,
        sample_solver: str,
        sampling_steps: int,
        shift: float,
        guide_scale: float,
        seed_g: torch.Generator,
        offload_model: bool,
        dump_dir: Optional[Path] = None,
    ) -> torch.Tensor:
        """
        Sample video using diffusion process.
        
        Args:
            noise: Initial noise tensor
            context: Text context embeddings
            context_null: Null text embeddings
            seq_len: Sequence length for DiT
            shift: Noise schedule shift parameter
            sample_solver: Sampling method
            sampling_steps: Number of steps
            guide_scale: Guidance scale
            seed_g: Random generator
            offload_model: Whether to offload models
            
        Returns:
            Denoised latents
        """
        # Prepare arguments for model
        arg_c = {'text_embeddings': context, 'seq_len': seq_len}
        arg_null = {'text_embeddings': context_null, 'seq_len': seq_len}

        
        # Set up timesteps
        if sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(
                sampling_steps, device=self.dit.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.dit.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(
                sample_scheduler,
                device=self.dit.device,
                sigmas=sampling_sigmas)
        else:
            raise NotImplementedError("Unsupported solver.")
        
        # Sampling loop
        latents = noise.unsqueeze(0)  # Add batch dimension: [C, T, H, W] -> [1, C, T, H, W]
        
        # Load model to device once before loop
        if offload_model:
            self.dit.to(self.dit.device)
        
        # Diagnostic dump bookkeeping (no-op when dump_dir is None).
        # Mirrors yoda/models/wan21/pipeline.py::_run_denoise_unified's
        # dump points. See yoda/scripts/diagnose_per_step_diff.py.
        if dump_dir is not None:
            import numpy as np
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.save(dump_dir / "initial_noise.npy", noise.detach().float().cpu().numpy())
            # Kenobi's text path is a list-of-tensors; dump the first
            # element of each list (the only element here since batch=1).
            np.save(dump_dir / "text_real.npy", context[0].detach().float().cpu().numpy())
            np.save(dump_dir / "text_null.npy", context_null[0].detach().float().cpu().numpy())

        for i, t in enumerate(tqdm(timesteps, desc="Generating video")):
            latent_model_input = latents
            timestep = t.unsqueeze(0)

            if dump_dir is not None:
                np.save(
                    dump_dir / f"step_{i:02d}_k.npy",
                    timestep.detach().float().cpu().numpy(),
                )
                np.save(
                    dump_dir / f"step_{i:02d}_latent_before.npy",
                    latents.detach().float().cpu().numpy(),
                )

            # Conditional prediction (model now returns [B, C, T, H, W])
            noise_pred_cond = self.dit(
                x=latent_model_input,
                timesteps=timestep,
                **arg_c
            )
            
            # Unconditional prediction
            noise_pred_uncond = self.dit(
                x=latent_model_input,
                timesteps=timestep,
                **arg_null
            )

            if dump_dir is not None:
                # Kenobi makes the cond call FIRST, then uncond. Yoda's
                # AdditiveCFG goes uncond -> text. We tag by *semantic*
                # role (uncond/text), not call order, so the diff script
                # can compare apples-to-apples.
                np.save(
                    dump_dir / f"step_{i:02d}_eps_uncond.npy",
                    noise_pred_uncond.detach().float().cpu().numpy(),
                )
                np.save(
                    dump_dir / f"step_{i:02d}_eps_text.npy",
                    noise_pred_cond.detach().float().cpu().numpy(),
                )

            # Apply classifier-free guidance
            noise_pred = self._apply_classifier_free_guidance(
                noise_pred_cond, noise_pred_uncond, guide_scale
            )

            if dump_dir is not None:
                np.save(
                    dump_dir / f"step_{i:02d}_eps_combined.npy",
                    noise_pred.detach().float().cpu().numpy(),
                )

            # Update latents (scheduler expects batch dimension)
            latents = sample_scheduler.step(
                noise_pred,
                t,
                latents,
                return_dict=False,
                generator=seed_g)[0]

            if dump_dir is not None:
                np.save(
                    dump_dir / f"step_{i:02d}_latent_after.npy",
                    latents.detach().float().cpu().numpy(),
                )
        
        # Offload model once after loop completes
        if offload_model:
            self.dit.cpu()
            torch.cuda.empty_cache()
        
        # latents shape: [B, C, T, H, W] B is the batch dimension
        return latents

    def _apply_classifier_free_guidance(
        self,
        noise_pred_cond: torch.Tensor,
        noise_pred_uncond: torch.Tensor,
        guide_scale: float
    ) -> torch.Tensor:
        """
        Apply classifier-free guidance.
        
        Args:
            noise_pred_cond: Conditional noise prediction
            noise_pred_uncond: Unconditional noise prediction
            guide_scale: Guidance scale
            
        Returns:
            Guided noise prediction
        """
        if guide_scale <= 1.0:
            return noise_pred_cond
        
        # Interpolate between conditional and unconditional
        noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
        return noise_pred
    
    def get_model_info(self) -> dict:
        """Get information about the model components."""
        return {
            "model_type": "WAN2.1-T2V",
            "model_id": self.model_id,
            "device": str(self.dit.device),
            "precision": str(self.dit.dtype),
            "dim": self.dit.dim,
            "num_layers": self.dit.num_layers,
            "num_heads": self.dit.num_heads,
            "text_dim": self.dit.text_dim,
            "text_len": self.dit.text_len,
            "temporal_length": self.dit.temporal_length,
            "resolution": self.dit.resolution,
            "vae_stride": self.vae.vae_stride,
            "z_channels": self.vae.z_channels
        }
    
    def save_pretrained(self, save_path: Union[str, Path]):
        """
        Save model to directory.
        
        Args:
            save_path: Directory to save model
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save component models
        self.dit.save_pretrained(save_path / "dit")
        self.vae.save_pretrained(save_path / "vae")
        
        # Save text encoder
        self.text_encoder.save_pretrained(save_path / "text_encoder")
        
        # Save configuration
        config = self.get_model_info()
        import json
        with open(save_path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {save_path}")
    
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Union[str, Path],
        **kwargs
    ) -> "WANT2V":
        """
        Load WAN T2V model from pretrained checkpoint.

        Builds a DictConfig from the saved config.json (if present) or defaults,
        then instantiates via cls(cfg) and loads component weights.

        Args:
            checkpoint_dir: Path to the model checkpoint directory
            **kwargs: Overrides merged into the config (e.g. dit.precision=float32 via OmegaConf)

        Returns:
            Loaded WAN T2V model
        """
        from omegaconf import OmegaConf

        checkpoint_dir = Path(checkpoint_dir)
        config_path = checkpoint_dir / "config.json"

        if config_path.exists():
            import json
            with open(config_path, "r") as f:
                flat = json.load(f)
            flat.update(kwargs)
            # Build nested config from flat saved config (device/precision in sub-configs)
            dit = {k: flat[k] for k in ("dim", "num_layers", "num_heads", "resolution", "temporal_length", "num_train_timesteps")
                    if k in flat}
            vae = {k: flat[k] for k in ("z_channels", "vae_stride", "resolution", "temporal_length") if k in flat}
            t5 = {
                "text_len": flat.get("text_len", 512),
                "precision": flat.get("t5_precision", "bfloat16"),
                "device": flat.get("t5_device", flat.get("device", "cpu")),
                "checkpoint_path": str(checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
                "tokenizer_path": str(checkpoint_dir / "google" / "umt5-xxl"),
            }
            for key in ("device", "precision", "device_id"):
                if key in flat:
                    dit.setdefault(key, flat[key])
                    vae.setdefault(key, flat[key])
            cfg = OmegaConf.create({
                "model_id": flat.get("model_id", "Wan-AI/Wan2.1-T2V-1.3B"),
                "checkpoint_dir": str(checkpoint_dir),
                "sample_neg_prompt": flat.get("sample_neg_prompt", ""),
                "dit": dit,
                "vae": vae,
                "t5": t5,
            })
        else:
            # No config.json: load default pipeline config and override checkpoint paths
            from kenobi.utils.config_utils import load_config
            config_dir = str(Path(__file__).resolve().parent.parent / "configs")
            cfg = load_config(config_dir, "model/want2v_t2v_1.3b")
            overrides = {
                "checkpoint_dir": str(checkpoint_dir),
                "t5": {
                    "checkpoint_path": str(checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
                    "tokenizer_path": str(checkpoint_dir / "google" / "umt5-xxl"),
                },
            }
            overrides.update(kwargs)
            cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))

        model = cls(cfg)

        # Load component weights (overwrite any loaded from config)
        dit_weights = checkpoint_dir / "dit" / "model.bin"
        vae_weights = checkpoint_dir / "vae" / "model.bin"
        if dit_weights.exists():
            model.dit.load_state_dict(torch.load(dit_weights, map_location="cpu"))
        if vae_weights.exists():
            model.vae.load_state_dict(torch.load(vae_weights, map_location="cpu"))

        logger.info(f"Model weights loaded from {checkpoint_dir}")
        return model
    
    @classmethod
    def from_config(
        cls,
        config: Union[str, "DictConfig", dict],
        config_dir: Optional[str] = None,
        **kwargs
    ) -> "WANT2V":
        """
        Load WANT2V model from a resolved config. Caller must resolve config (e.g. via Hydra) before passing.

        Args:
            config: Config name (str), DictConfig, or dict. If str, loaded via load_config; must be model config.
            config_dir: Directory for config files when config is a string.

        Returns:
            WANT2V model initialized from config.
        """
        from omegaconf import DictConfig, OmegaConf

        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config
            if config_dir is None:
                config_dir = "kenobi/configs"
            cfg = load_config(config_dir, config)
            # If Hydra returned nested structure (e.g. cfg.model), use the model part
            if hasattr(cfg, "model"):
                cfg = cfg.model
        elif isinstance(config, DictConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")

        # Merge kwargs into cfg
        if kwargs:
            logger.info(f"Merging kwargs into cfg: {kwargs}")
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))

        return cls(cfg)
