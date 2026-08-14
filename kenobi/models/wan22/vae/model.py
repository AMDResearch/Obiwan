# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Wan2.2 VAE Hydra-aware wrapper.

Mirrors the :class:`kenobi.models.vae.Wan21VAE` pattern but:
- Uses :class:`~kenobi.models.wan22.vae.backbone.Wan22VAEBackbone` (48-ch,
  asymmetric enc/dec, patchified).
- Bakes the 48-element mean/std scale directly into ``encode`` / ``decode``
  (returning ``mu`` rather than a :class:`DiagonalGaussianDistribution`).
- Loads weights from a flat ``Wan2.2_VAE.pth`` using ``strict=True`` by
  default (the hard gate in Phase B3).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

from kenobi.models.wan22.vae.backbone import Wan22VAEBackbone
from kenobi.utils.wan22_utils import download_wan22_model, verify_wan22_model

logger = logging.getLogger(__name__)


class Wan22VAE(nn.Module):
    """High-compression VAE for Wan2.2 TI2V-5B.

    Exposes the subset of the :class:`Wan21VAE` interface that
    :class:`~kenobi.models.wan22.ti2v.WanTI2V` needs:

    - ``z_channels`` (``int``), ``vae_stride`` (``tuple[int, int, int]``).
    - ``mean`` / ``std`` buffers and ``scale`` list consumed by the backbone.
    - ``encode`` returns a scaled ``mu`` tensor directly (no distribution).
    - ``decode`` applies the inverse scale internally.

    Args:
        cfg: Resolved DictConfig. Expected keys:

            - ``z_channels``: Latent channel count (48).
            - ``vae_stride``: Spatial/temporal stride tuple ``(4, 16, 16)``.
            - ``hidden_size``, ``decoder_dim``: Encoder / decoder base widths.
            - ``dim_mult``: Stage multipliers ``[1, 2, 4, 4]``.
            - ``num_res_blocks``: Residual blocks per stage (2).
            - ``temporal_downsample``: Per-stage temporal halving flags
              ``[false, true, true]``.
            - ``patch_size``: Pixel-space patch size (2).
            - ``latent_mean`` / ``latent_std``: 48-element float lists used to
              build the latent scale.
            - ``device``, ``device_id``, ``precision``: standard placement /
              dtype directives.
            - ``model_id``, ``checkpoint_dir``, ``model_path``, ``load_weights``,
              ``strict_checkpoint``: weight loading directives.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()

        self.z_channels: int = int(cfg.z_channels)
        self.hidden_size: int = int(cfg.get("hidden_size", 160))
        self.decoder_dim: int = int(cfg.get("decoder_dim", 256))
        self.dim_mult = list(cfg.get("dim_mult", [1, 2, 4, 4]))
        self.num_res_blocks: int = int(cfg.get("num_res_blocks", 2))
        self.temporal_downsample = list(
            cfg.get("temporal_downsample", [False, True, True])
        )
        self.patch_size: int = int(cfg.get("patch_size", 2))
        self.dropout: float = float(cfg.get("dropout", 0.0))

        self.vae_stride = tuple(cfg.get("vae_stride", [4, 16, 16]))
        self.model_id: Optional[str] = cfg.get("model_id", None)
        self.model_path: Optional[str] = cfg.get("model_path", None)
        self.checkpoint_dir: Optional[str] = cfg.get("checkpoint_dir", None)
        self.load_weights: bool = bool(cfg.get("load_weights", True))
        self.strict_checkpoint: bool = bool(
            cfg.get("strict_checkpoint", True)
        )

        self.dtype = getattr(torch, cfg.get("precision", "float16"))
        device = cfg.get("device", "cpu")
        device_id = cfg.get("device_id", 0) if cfg.get("device_id") is not None else 0
        self.device = (
            torch.device(device)
            if device == "cpu"
            else torch.device(f"{device}:{device_id}")
        )

        mean = cfg.get("latent_mean")
        std = cfg.get("latent_std")
        if mean is None or std is None:
            raise ValueError(
                "Wan22VAE requires `latent_mean` and `latent_std` (48-element lists)."
            )
        if len(mean) != self.z_channels or len(std) != self.z_channels:
            raise ValueError(
                f"latent_mean/latent_std must have length z_channels={self.z_channels}; "
                f"got {len(mean)} and {len(std)}"
            )
        # Store as persistent buffers so .to(device, dtype) moves them.
        self.register_buffer(
            "mean",
            torch.tensor(list(mean), dtype=self.dtype, device=self.device),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(list(std), dtype=self.dtype, device=self.device),
            persistent=False,
        )

        self.backbone = Wan22VAEBackbone(
            z_dim=self.z_channels,
            enc_dim=self.hidden_size,
            dec_dim=self.decoder_dim,
            dim_mult=tuple(self.dim_mult),
            num_res_blocks=self.num_res_blocks,
            temperal_downsample=tuple(self.temporal_downsample),
            dropout=self.dropout,
            patch_size=self.patch_size,
        )

        if self.load_weights:
            self._load_pretrained_weights()

    @property
    def scale(self):
        """Two-element list ``[mean, 1/std]`` consumed by the backbone."""
        return [self.mean, 1.0 / self.std]

    def _resolve_weights_path(self) -> Optional[Path]:
        """Return the path to ``Wan2.2_VAE.pth`` or ``None`` if not locatable."""
        if self.model_path:
            p = Path(self.model_path)
            if p.is_file():
                return p
        if self.checkpoint_dir:
            ckpt_dir = Path(self.checkpoint_dir)
            if not verify_wan22_model(ckpt_dir) and self.model_id:
                logger.info(
                    "Wan2.2 checkpoint incomplete at %s, attempting HF download",
                    ckpt_dir,
                )
                ckpt_dir = download_wan22_model(self.model_id, ckpt_dir)
            p = Path(ckpt_dir) / "Wan2.2_VAE.pth"
            if p.is_file():
                return p
        if self.model_id:
            ckpt_dir = download_wan22_model(self.model_id)
            p = Path(ckpt_dir) / "Wan2.2_VAE.pth"
            if p.is_file():
                return p
        return None

    def _load_pretrained_weights(self) -> None:
        weights_path = self._resolve_weights_path()
        if weights_path is None:
            logger.warning(
                "Wan22VAE weights not found; continuing with random initialization"
            )
            return

        logger.info("Loading Wan2.2 VAE weights from: %s", weights_path)
        state_dict = torch.load(str(weights_path), map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        if self.strict_checkpoint:
            missing, unexpected = self.backbone.load_state_dict(
                state_dict, strict=False
            )
            if missing or unexpected:
                logger.error(
                    "Wan22VAE strict load failed. missing=%d unexpected=%d",
                    len(missing),
                    len(unexpected),
                )
                if missing:
                    logger.error("  First missing keys: %s", missing[:10])
                if unexpected:
                    logger.error("  First unexpected keys: %s", unexpected[:10])
                raise RuntimeError(
                    "Wan22VAE checkpoint key mismatch (see logs above). "
                    "Set strict_checkpoint=false to continue for debugging."
                )
            logger.info(
                "Wan22VAE: %d keys loaded (strict=True, 100%% coverage)",
                len(state_dict),
            )
        else:
            missing, unexpected = self.backbone.load_state_dict(
                state_dict, strict=False
            )
            if missing:
                logger.warning("Wan22VAE missing keys: %d", len(missing))
            if unexpected:
                logger.warning(
                    "Wan22VAE unexpected keys: %d", len(unexpected)
                )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return scaled latent ``mu`` of shape ``[B, z_channels, Ft, Hl, Wl]``."""
        return self.backbone.encode(x, self.scale)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Return decoded video ``[B, 3, F, H, W]`` in roughly ``[-1, 1]``."""
        return self.backbone.decode(z, self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_type": "Wan2.2-VAE",
            "model_id": self.model_id,
            "z_channels": self.z_channels,
            "vae_stride": self.vae_stride,
            "hidden_size": self.hidden_size,
            "decoder_dim": self.decoder_dim,
            "dim_mult": self.dim_mult,
            "num_res_blocks": self.num_res_blocks,
            "temporal_downsample": self.temporal_downsample,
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
    ) -> "Wan22VAE":
        from omegaconf import OmegaConf

        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "kenobi/configs/model/vae"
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


__all__ = ["Wan22VAE"]
