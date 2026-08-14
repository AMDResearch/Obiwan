# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Loads WAN2.1 I2V checkpoint tensors into an OpenCLIP ViT-H/14 visual tower
# and reimplements its token-level forward pass. OpenCLIP
# (https://github.com/mlfoundations/open_clip) and OpenAI CLIP
# (https://github.com/openai/CLIP) are licensed under the MIT License.
# See the repository-root NOTICE file for full attribution.
"""
OpenCLIP ViT-H/14 vision encoder for Wan I2V (raw patch tokens, no DiT projection).

Mirrors the boundary of :class:`kenobi.models.wan21.t5.t5.T5EncoderModel`: this class only
produces native backbone features; :class:`kenobi.models.wan21.dit.backbones.wan_dit_backbone.WanDiTBackbone`
maps them to DiT ``dim`` via backbone ``img_emb`` (Wan ``MLPProj``).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch

from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def _strip_module_prefix(key: str) -> str:
    if key.startswith("module."):
        return key[len("module.") :]
    return key


def extract_wan_visual_tensors(full_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    From a Wan/OpenCLIP-style full checkpoint, keep only ``visual.*`` entries with the
    ``visual.`` prefix removed (Hub file ``models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth``).
    """
    out: Dict[str, torch.Tensor] = {}
    for k, v in full_state.items():
        nk = _strip_module_prefix(k)
        if not nk.startswith("visual."):
            continue
        out[nk[len("visual.") :]] = v
    return out


def convert_wan_visual_to_openclip_visual(
    wan_visual: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Map Wan Hub visual tensors to ``open_clip`` ViT-H-14 ``model.visual`` parameter names.

    Wan uses ``cls_embedding``, ``pos_embedding``, ``patch_embedding``, ``pre_norm`` / ``post_norm``,
    ``head``, and ``transformer.{i}.attn.to_qkv`` / ``mlp.0`` / ``mlp.2``; OpenCLIP uses
    ``class_embedding``, ``positional_embedding``, ``conv1``, ``ln_pre`` / ``ln_post``, ``proj``,
    and ``transformer.resblocks.{i}`` with ``in_proj_*`` / ``c_fc`` / ``c_proj``.
    """
    m: Dict[str, torch.Tensor] = {}

    if "cls_embedding" in wan_visual:
        m["class_embedding"] = wan_visual["cls_embedding"].reshape(-1)
    if "pos_embedding" in wan_visual:
        m["positional_embedding"] = wan_visual["pos_embedding"].squeeze(0)
    if "patch_embedding.weight" in wan_visual:
        m["conv1.weight"] = wan_visual["patch_embedding.weight"]

    for src, dst in (
        ("pre_norm.weight", "ln_pre.weight"),
        ("pre_norm.bias", "ln_pre.bias"),
        ("post_norm.weight", "ln_post.weight"),
        ("post_norm.bias", "ln_post.bias"),
    ):
        if src in wan_visual:
            m[dst] = wan_visual[src]
    if "head" in wan_visual:
        m["proj"] = wan_visual["head"]

    block_map = {
        "norm1.weight": "ln_1.weight",
        "norm1.bias": "ln_1.bias",
        "norm2.weight": "ln_2.weight",
        "norm2.bias": "ln_2.bias",
        "attn.to_qkv.weight": "attn.in_proj_weight",
        "attn.to_qkv.bias": "attn.in_proj_bias",
        "attn.proj.weight": "attn.out_proj.weight",
        "attn.proj.bias": "attn.out_proj.bias",
        "mlp.0.weight": "mlp.c_fc.weight",
        "mlp.0.bias": "mlp.c_fc.bias",
        "mlp.2.weight": "mlp.c_proj.weight",
        "mlp.2.bias": "mlp.c_proj.bias",
    }

    for k, v in wan_visual.items():
        mo = re.match(r"transformer\.(\d+)\.(.+)", k)
        if not mo:
            continue
        idx, rest = int(mo.group(1)), mo.group(2)
        if rest not in block_map:
            raise ValueError(f"Unmapped Wan CLIP visual key: {k}")
        m[f"transformer.resblocks.{idx}.{block_map[rest]}"] = v

    return m


def load_wan_hub_clip_visual_state_dict(
    checkpoint_path: Union[str, Path],
) -> Dict[str, torch.Tensor]:
    """
    Load ``models_clip_*.pth`` from the Wan I2V tree and return an ``open_clip``-compatible
    visual state dict (strict-loadable into ``ViT-H-14`` visual).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    wan_vis = extract_wan_visual_tensors(ckpt)
    return convert_wan_visual_to_openclip_visual(wan_vis)


def _open_clip_visual_forward_tokens(visual, pixel_values: torch.Tensor) -> torch.Tensor:
    """Run OpenCLIP ``visual`` and return all tokens after ``ln_post`` [B, N, D]."""
    x = visual.conv1(pixel_values)
    b, c, h, w = x.shape
    x = x.reshape(b, c, h * w).transpose(1, 2)
    x = torch.cat(
        [
            visual.class_embedding.to(x.dtype)
            + torch.zeros(b, 1, x.shape[-1], device=x.device, dtype=x.dtype),
            x,
        ],
        dim=1,
    )
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)
    x = visual.transformer(x)
    x = x.permute(1, 0, 2)
    return visual.ln_post(x)


class WanOpenCLIPVisionEncoder:
    """
    Vision encoder for Wan I2V using OpenCLIP ViT-H/14 (optional ``open_clip`` package).

    ``stub_mode=True`` skips loading weights and returns zero tokens (for CPU shape tests).
    """

    def __init__(self, cfg: DictConfig):
        self.dtype = getattr(torch, cfg.precision)
        self.device = (
            torch.device(cfg.device)
            if cfg.device == "cpu"
            else torch.device(f"{cfg.device}:{cfg.device_id}")
        )
        self.arch = cfg.get("arch", "ViT-H-14")
        self.checkpoint_path = cfg.get("checkpoint_path")
        self.pretrained_tag = cfg.get("pretrained_tag")
        self.stub_mode = bool(cfg.get("stub_mode", False))
        self.image_size = int(cfg.get("image_size", 224))
        self.clip_hidden_dim = int(cfg.get("clip_hidden_dim", 1280))
        self.image_seq_len = int(cfg.get("image_seq_len", 257))
        self.strict_checkpoint = bool(cfg.get("strict_checkpoint", False))

        self._model = None
        self._preprocess = None

        if self.stub_mode:
            logger.info("WanOpenCLIPVisionEncoder: stub_mode=True (no OpenCLIP weights loaded)")
            return

        try:
            import open_clip
        except ImportError as err:
            raise ImportError(
                "Wan I2V CLIP requires the open_clip package. "
                "Install with: pip install open-clip-torch"
            ) from err

        pretrained = self.pretrained_tag or self.checkpoint_path or None
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.arch,
            pretrained=pretrained if isinstance(pretrained, str) and not pretrained.endswith(".pth") else None,
        )
        if self.checkpoint_path and str(self.checkpoint_path).endswith(".pth"):
            sd = load_wan_hub_clip_visual_state_dict(self.checkpoint_path)
            if self.strict_checkpoint:
                model.visual.load_state_dict(sd, strict=True)
                logger.info(
                    "Loaded CLIP visual from %s (strict, Wan Hub layout mapped to open_clip)",
                    self.checkpoint_path,
                )
            else:
                missing, unexpected = model.visual.load_state_dict(sd, strict=False)
                logger.info(
                    "Loaded CLIP visual from %s (missing=%s unexpected=%s)",
                    self.checkpoint_path,
                    len(missing),
                    len(unexpected),
                )

        self._model = model.eval().requires_grad_(False)
        self._preprocess = preprocess

    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        """
        Normalize ``image`` [B, 3, H, W] in [0, 1] or [-1, 1] to CLIP input cube.

        If OpenCLIP ``preprocess`` is available, resize/crop via that transform (CPU).
        Otherwise apply standard CLIP normalization on fixed ``image_size``.
        """
        if self._preprocess is not None:
            # open_clip preprocess expects PIL; fall back to simple path for tensors
            pass
        x = image
        if x.dtype != torch.float32:
            x = x.float()
        # Heuristic: [-1, 1] -> [0, 1]
        if float(x.min()) < -0.5:
            x = x * 0.5 + 0.5
        x = torch.nn.functional.interpolate(
            x, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False
        )
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device, dtype=x.dtype).view(
            1, 3, 1, 1
        )
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device, dtype=x.dtype).view(
            1, 3, 1, 1
        )
        return ((x - mean) / std).to(dtype=self.dtype)

    def __call__(self, pixel_values: torch.Tensor, device: torch.device) -> List[torch.Tensor]:
        """
        Args:
            pixel_values: [B, 3, H, W] tensor (will be preprocessed if not already CLIP-normalized)
            device: Target device for inference

        Returns:
            List length B of tensors [L, clip_hidden_dim] raw vision tokens
        """
        x = self.preprocess(pixel_values.to(device))
        if self.stub_mode:
            b = x.shape[0]
            z = torch.zeros(
                b,
                self.image_seq_len,
                self.clip_hidden_dim,
                device=device,
                dtype=self.dtype,
            )
            return [z[i] for i in range(b)]

        assert self._model is not None
        vis = self._model.visual.to(device=device, dtype=self.dtype)
        with torch.no_grad():
            tok = _open_clip_visual_forward_tokens(vis, x.to(dtype=self.dtype))
        return [tok[i] for i in range(tok.shape[0])]

    @classmethod
    def from_config(
        cls,
        config: Union[str, DictConfig, dict],
        config_dir: Optional[str] = None,
        **kwargs,
    ) -> "WanOpenCLIPVisionEncoder":
        from omegaconf import DictConfig as OC, OmegaConf

        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "kenobi/configs/model/clip"
            cfg = load_config(config_dir, config)
        elif isinstance(config, OC):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")
        if kwargs:
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))
        return cls(cfg)
