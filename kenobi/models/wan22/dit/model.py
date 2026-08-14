# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 DiT Hydra-aware wrapper.

Mirrors :class:`kenobi.models.dit.WanDiTModel` but wraps the standalone
:class:`~kenobi.models.wan22.dit.backbone.Wan22DiTBackbone` and the Wan2.2
download utilities. Reuses the existing sharded safetensors loader
(:func:`kenobi.models.dit.model.load_diffusion_pytorch_state_dict`) so no
diffusers ``from_pretrained`` dependency is introduced.

The loader is invoked with ``strict=True`` unless the caller explicitly
disables it via ``strict_checkpoint=False`` — per Phase C3 any key mismatch is
a hard gate.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

from kenobi.models.wan21.dit.model import load_diffusion_pytorch_state_dict
from kenobi.models.wan22.dit.backbone import Wan22DiTBackbone
from kenobi.utils.wan22_utils import download_wan22_model, verify_wan22_model

logger = logging.getLogger(__name__)


class Wan22DiTModel(nn.Module):
    """Hydra-aware wrapper around :class:`Wan22DiTBackbone`.

    Expected config keys (all with sensible defaults for TI2V-5B):

    - Architecture: ``dim``, ``num_layers``, ``num_heads``, ``ffn_dim``,
      ``freq_dim``, ``dropout``, ``window_size``, ``qk_norm``,
      ``cross_attn_norm``, ``attention_type``, ``text_dim``, ``text_len``,
      ``in_channels``, ``out_channels``, ``patch_size``, ``num_train_timesteps``,
      ``eps``.
    - Device / precision: ``device``, ``device_id``, ``precision``.
    - Checkpoint: ``model_id``, ``checkpoint_dir``, ``load_weights``,
      ``strict_checkpoint``.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()

        self.dim = int(cfg.get("dim", 3072))
        self.num_layers = int(cfg.get("num_layers", 30))
        self.num_heads = int(cfg.get("num_heads", 24))
        self.ffn_dim = int(cfg.get("ffn_dim", 14336))
        self.freq_dim = int(cfg.get("freq_dim", 256))
        self.dropout = float(cfg.get("dropout", 0.0))
        self.window_size = tuple(cfg.get("window_size", [-1, -1]))
        self.qk_norm = bool(cfg.get("qk_norm", True))
        self.cross_attn_norm = bool(cfg.get("cross_attn_norm", True))
        self.attention_type = str(cfg.get("attention_type", "sdpa"))

        self.text_dim = int(cfg.get("text_dim", 4096))
        self.text_len = int(cfg.get("text_len", 512))
        self.in_channels = int(cfg.get("in_channels", 48))
        self.out_channels = int(cfg.get("out_channels", 48))
        self.patch_size = tuple(cfg.get("patch_size", [1, 2, 2]))
        self.num_train_timesteps = int(cfg.get("num_train_timesteps", 1000))
        self.eps = float(cfg.get("eps", 1e-6))

        self.model_id: Optional[str] = cfg.get("model_id", None)
        self.checkpoint_dir: Optional[str] = cfg.get("checkpoint_dir", None)
        self.load_weights: bool = bool(cfg.get("load_weights", True))
        self.strict_checkpoint: bool = bool(
            cfg.get("strict_checkpoint", True)
        )

        self.dtype = getattr(torch, cfg.get("precision", "bfloat16"))
        device = cfg.get("device", "cuda")
        device_id = cfg.get("device_id", 0) if cfg.get("device_id") is not None else 0
        self.device = (
            torch.device(device)
            if device == "cpu"
            else torch.device(f"{device}:{device_id}")
        )

        self.backbone = Wan22DiTBackbone(
            dim=self.dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            freq_dim=self.freq_dim,
            dropout=self.dropout,
            window_size=self.window_size,
            qk_norm=self.qk_norm,
            cross_attn_norm=self.cross_attn_norm,
            attention_type=self.attention_type,
            text_dim=self.text_dim,
            text_len=self.text_len,
            in_dim=self.in_channels,
            out_dim=self.out_channels,
            patch_size=self.patch_size,
            num_train_timesteps=self.num_train_timesteps,
            eps=self.eps,
        )

        if self.load_weights:
            self._load_pretrained_weights()

    # ------------------------------------------------------------------
    # weight loading
    # ------------------------------------------------------------------
    def _resolve_checkpoint_dir(self) -> Optional[Path]:
        if self.checkpoint_dir:
            ckpt = Path(self.checkpoint_dir)
            if verify_wan22_model(ckpt):
                return ckpt
            if self.model_id:
                logger.info(
                    "Wan2.2 DiT checkpoint missing at %s; downloading %s",
                    ckpt,
                    self.model_id,
                )
                return download_wan22_model(self.model_id, ckpt)
            return None
        if self.model_id:
            return download_wan22_model(self.model_id)
        return None

    def _load_pretrained_weights(self) -> None:
        ckpt_dir = self._resolve_checkpoint_dir()
        if ckpt_dir is None:
            logger.warning(
                "Wan22DiTModel weights not found; continuing with random init"
            )
            return

        try:
            state_dict, source = load_diffusion_pytorch_state_dict(ckpt_dir)
        except FileNotFoundError as err:
            logger.warning("Wan22DiTModel DiT weights not loaded: %s", err)
            return

        logger.info("Loading Wan2.2 DiT weights from: %s", source)
        our_keys = set(self.backbone.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        missing = our_keys - ckpt_keys
        unexpected = ckpt_keys - our_keys

        if missing or unexpected:
            logger.error(
                "Wan22DiTModel key mismatch: %d missing, %d unexpected",
                len(missing),
                len(unexpected),
            )
            for k in sorted(missing)[:20]:
                logger.error("  missing %s", k)
            for k in sorted(unexpected)[:20]:
                logger.error("  unexpected %s", k)
            if self.strict_checkpoint:
                raise RuntimeError(
                    "Wan22DiTModel strict checkpoint load failed (see logs)."
                )

        # Shape audit for common keys.
        shape_mismatch = []
        our_sd = self.backbone.state_dict()
        for k in our_keys & ckpt_keys:
            if our_sd[k].shape != state_dict[k].shape:
                shape_mismatch.append(
                    (k, tuple(our_sd[k].shape), tuple(state_dict[k].shape))
                )
        if shape_mismatch:
            for k, a, b in shape_mismatch[:10]:
                logger.error("  shape mismatch %s model=%s ckpt=%s", k, a, b)
            raise RuntimeError(
                f"Wan22DiTModel shape mismatch in {len(shape_mismatch)} keys"
            )

        self.backbone.load_state_dict(state_dict, strict=self.strict_checkpoint)
        logger.info(
            "Wan22DiTModel: %d keys loaded (strict=%s)",
            len(state_dict),
            self.strict_checkpoint,
        )

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x,
        timesteps: torch.Tensor,
        text_embeddings,
        seq_len: int,
    ):
        """Thin adapter around the backbone.

        Args:
            x: Either a batched tensor ``[B, C, F, H, W]`` or a list of
                per-sample latents ``[C, F, H, W]``.
            timesteps: Either ``[B]`` (standard diffusion step) or
                ``[B, seq_len]`` (mask-modulated per-token timesteps).
            text_embeddings: List of per-sample T5 embeddings
                ``[L, text_dim]``.
            seq_len: Padded token count used by the backbone's positional code.

        Returns:
            Either a stacked tensor ``[B, C_out, F, H, W]`` (when ``x`` was a
            tensor) or a list of per-sample latents.
        """
        if isinstance(x, torch.Tensor):
            x_list = list(x)
            output_list = self.backbone(
                x=x_list,
                t=timesteps,
                context=text_embeddings,
                seq_len=seq_len,
            )
            return torch.stack(output_list)

        output_list = self.backbone(
            x=x,
            t=timesteps,
            context=text_embeddings,
            seq_len=seq_len,
        )
        return output_list

    # ------------------------------------------------------------------
    # metadata / factories
    # ------------------------------------------------------------------
    def get_model_info(self) -> Dict[str, Any]:
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "model_type": "Wan2.2-DiT",
            "model_id": self.model_id,
            "parameters": total_params,
            "dim": self.dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "patch_size": self.patch_size,
            "device": str(self.device),
            "precision": str(self.dtype),
        }

    @classmethod
    def from_config(
        cls,
        config: Union[str, DictConfig, dict],
        config_dir: Optional[str] = None,
        **kwargs,
    ) -> "Wan22DiTModel":
        from omegaconf import OmegaConf

        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "kenobi/configs/model/dit"
            cfg = load_config(config_dir, config)
        elif isinstance(config, DictConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")

        if kwargs:
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))

        return cls(cfg)


__all__ = ["Wan22DiTModel"]
