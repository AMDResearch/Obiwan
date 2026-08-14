# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 Diffusion Transformer Model Implementation
Pure DiT backbone for text-to-latent generation.

Integration notes:
- Accepts extra config parameters for Hydra compatibility.
- Handles pretrained weight loading and mapping from WAN2.1 HuggingFace format.
- Unified argument signatures with backbone for robust config loading.
- Focused on DiT backbone functionality only.
- Test-driven: All changes validated by scripts/test_wan21_dit.py.
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from omegaconf import DictConfig

from .backbones.wan_dit_backbone import WanDiTBackbone
from kenobi.utils.wan21_utils import download_wan21_model, verify_wan21_model

logger = logging.getLogger(__name__)

DIFFUSION_SAFETENSORS_NAME = "diffusion_pytorch_model.safetensors"
DIFFUSION_SAFETENSORS_INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"


def load_diffusion_pytorch_state_dict(checkpoint_dir: Union[str, Path]) -> Tuple[Dict[str, torch.Tensor], str]:
    """
    Load WAN2.1 DiT weights from a Hugging Face–style checkpoint directory.

    Supports a single ``diffusion_pytorch_model.safetensors`` (e.g. T2V-1.3B) or
    sharded files plus ``diffusion_pytorch_model.safetensors.index.json`` (e.g. T2V-14B).

    Returns:
        (state_dict, human-readable source description for logging)
    """
    import safetensors.torch

    checkpoint_dir = Path(checkpoint_dir)
    monolithic = checkpoint_dir / DIFFUSION_SAFETENSORS_NAME
    index_path = checkpoint_dir / DIFFUSION_SAFETENSORS_INDEX_NAME

    if monolithic.is_file():
        state_dict = safetensors.torch.load_file(str(monolithic), device="cpu")
        return state_dict, str(monolithic)

    if index_path.is_file():
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")

        shard_names = sorted(set(weight_map.values()))
        state_dict: Dict[str, torch.Tensor] = {}
        for shard_name in shard_names:
            shard_path = checkpoint_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing DiT shard file: {shard_path}")
            partial = safetensors.torch.load_file(str(shard_path), device="cpu")
            state_dict.update(partial)
        return state_dict, f"{index_path} ({len(shard_names)} shards)"

    raise FileNotFoundError(
        f"No DiT diffusion weights found under {checkpoint_dir}: "
        f"expected {DIFFUSION_SAFETENSORS_NAME} or {DIFFUSION_SAFETENSORS_INDEX_NAME}"
    )


class WanDiTModel(nn.Module):
    """
    WAN2.1 Diffusion Transformer Model.
    
    This model implements the core DiT backbone for WAN2.1:
    - 3D patch-based diffusion transformer backbone
    - Text conditioning support via cross-attention
    - Pure latent space processing (no VAE integration)
    - Focused on text-to-latent generation
    """
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize WAN2.1 DiT from a resolved DictConfig (e.g. from Hydra or from_config).

        Args:
            cfg: Resolved DictConfig with keys matching kenobi configs (e.g. dit_base / wan21_1.3b).
        """
        super().__init__()
        from omegaconf import OmegaConf

        # Model architecture (from config with defaults)
        self.dim = cfg.dim
        self.num_layers = cfg.num_layers
        self.num_heads = cfg.num_heads
        self.ffn_dim = cfg.ffn_dim
        self.freq_dim = cfg.freq_dim
        self.dropout = cfg.dropout
        self.in_channels = cfg.in_channels
        self.out_channels = cfg.out_channels
        self.text_dim = cfg.text_dim
        self.text_len = cfg.text_len
        self.cross_attention = cfg.cross_attention
        self.temporal_length = cfg.temporal_length
        self.resolution = cfg.resolution
        self.model_id = cfg.model_id
        self.num_train_timesteps = cfg.num_train_timesteps
        self.attention_type = cfg.attention_type
        self.qk_norm = cfg.qk_norm
        self.cross_attn_norm = cfg.cross_attn_norm
        load_weights = cfg.load_weights

        
        self.window_size = tuple(cfg.window_size) 
        self.patch_size = tuple(cfg.patch_size)

        self.i2v = bool(cfg.get("i2v", False))
        self.image_dim = int(cfg.get("image_dim", 1280))
        self.image_seq_len = int(cfg.get("image_seq_len", 257))
        _ak = cfg.get("added_kv_proj_dim", None)
        self.added_kv_proj_dim = int(_ak) if _ak is not None else None
        # I2V: default strict load so Hub checkpoints must match exactly (Wan T2V stays lenient).
        if self.i2v:
            _sc = cfg.get("strict_checkpoint", None)
            self.strict_checkpoint = True if _sc is None else bool(_sc)
        else:
            self.strict_checkpoint = bool(cfg.get("strict_checkpoint", False))

        # Path: prefer checkpoint_dir then model_path
        checkpoint_dir = cfg.checkpoint_dir
        model_path = cfg.model_path

        # Device and precision
        self.dtype = getattr(torch, cfg.precision)
        device_id = cfg.device_id if cfg.get("device_id") is not None else 0
        self.device = torch.device(cfg.device) if cfg.device == "cpu" else torch.device(f"{cfg.device}:{device_id}")

        self.backbone = WanDiTBackbone(
            dim=self.dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            freq_dim=self.freq_dim,
            dropout=self.dropout,
            text_dim=self.text_dim,
            text_len=self.text_len,
            window_size=self.window_size,
            qk_norm=self.qk_norm,
            cross_attn_norm=self.cross_attn_norm,
            attention_type=self.attention_type,
            in_dim=self.in_channels,
            out_dim=self.out_channels,
            patch_size=self.patch_size,
            num_train_timesteps=self.num_train_timesteps,
            i2v=self.i2v,
            image_dim=self.image_dim,
            image_seq_len=self.image_seq_len,
            added_kv_proj_dim=self.added_kv_proj_dim,
        )

        if load_weights:
            self._load_pretrained_weights(checkpoint_dir, self.model_id)
    
    def _load_pretrained_weights(self, checkpoint_dir: Optional[Union[str, Path]], model_id: str):
        """Load pretrained weights from HuggingFace or local path."""
        try:
            if checkpoint_dir is None or not verify_wan21_model(checkpoint_dir):
                # Download from HuggingFace
                logger.info(f"Downloading WAN2.1 model: {model_id}")
                checkpoint_dir = download_wan21_model(model_id)
            else:
                checkpoint_dir = Path(checkpoint_dir)
            
            try:
                state_dict, source_desc = load_diffusion_pytorch_state_dict(checkpoint_dir)
            except FileNotFoundError as err:
                logger.warning("DiT diffusion weights not loaded: %s", err)
                return

            logger.info("Loading DiT weights from: %s", source_desc)
            self._load_dit_state_dict(state_dict, source_desc)

        except Exception as e:
            logger.error(f"Failed to load pretrained weights")
            raise e

    def _load_dit_weights(self, weights_path: Path):
        """Load diffusion transformer weights from a single safetensors file."""
        import safetensors.torch

        state_dict = safetensors.torch.load_file(str(weights_path), device="cpu")
        self._load_dit_state_dict(state_dict, str(weights_path))

    def _load_dit_state_dict(self, state_dict: Dict[str, torch.Tensor], source_label: str):
        """Apply a DiT state dict from safetensors (monolithic or merged shards)."""
        try:
            # Map WAN21 weight names to our model structure
            logger.info("=" * 80)
            logger.info("LOADING CHECKPOINT WEIGHTS")
            logger.info("=" * 80)
            logger.info(f"Checkpoint source: {source_label}")
            logger.info(f"Checkpoint keys: {len(state_dict)}")
            
            # Get our model's expected keys
            our_keys = set(self.backbone.state_dict().keys())
            checkpoint_keys = set(state_dict.keys())
            
            logger.info(f"Our model keys: {len(our_keys)}")
            
            # Find key differences
            common_keys = our_keys & checkpoint_keys
            missing_in_checkpoint = our_keys - checkpoint_keys
            unexpected_in_checkpoint = checkpoint_keys - our_keys
            
            logger.info(f"Common keys: {len(common_keys)}")
            logger.info(f"Missing in checkpoint: {len(missing_in_checkpoint)}")
            logger.info(f"Unexpected in checkpoint: {len(unexpected_in_checkpoint)}")
            
            # Check for shape mismatches
            shape_mismatches = []
            for key in common_keys:
                our_shape = self.backbone.state_dict()[key].shape
                ckpt_shape = state_dict[key].shape
                if our_shape != ckpt_shape:
                    shape_mismatches.append((key, our_shape, ckpt_shape))
            
            if shape_mismatches:
                logger.error(f"Shape mismatches found: {len(shape_mismatches)}")
                for key, our_shape, ckpt_shape in shape_mismatches[:10]:
                    logger.error(f"  {key}: our={our_shape} vs ckpt={ckpt_shape}")
                raise ValueError("Shape mismatches in checkpoint loading")
            
            # Load (I2V: strict by default — same expectation as a clean Wan Hub load)
            if self.strict_checkpoint:
                try:
                    self.backbone.load_state_dict(state_dict, strict=True)
                except RuntimeError as err:
                    logger.error(
                        "Strict DiT load failed (i2v or strict_checkpoint=True). "
                        "Fix key/shape mismatches or set dit.strict_checkpoint=false for debugging."
                    )
                    raise err
                logger.info("✓ All checkpoint keys loaded successfully (strict).")
            else:
                missing_keys, unexpected_keys = self.backbone.load_state_dict(
                    state_dict, strict=False
                )

                if missing_keys:
                    logger.warning(f"Missing keys: {len(missing_keys)}")
                    logger.warning(f"First 20 missing keys:")
                    for key in missing_keys[:20]:
                        logger.warning(f"  - {key}")

                if unexpected_keys:
                    logger.warning(f"Unexpected keys: {len(unexpected_keys)}")
                    logger.warning(f"First 20 unexpected keys:")
                    for key in unexpected_keys[:20]:
                        logger.warning(f"  - {key}")

                if not missing_keys and not unexpected_keys:
                    logger.info("✓ All checkpoint keys loaded successfully!")
                else:
                    loaded_keys = len(state_dict) - len(missing_keys)
                    logger.info(f"✓ Checkpoint loaded: {loaded_keys}/{len(state_dict)} keys")

                    critical_patterns = [
                        "patch_embedding",
                        "text_embedding",
                        "time_embedding",
                        "blocks",
                        "head",
                    ]
                    if self.i2v:
                        critical_patterns.append("img_emb")
                    for pattern in critical_patterns:
                        critical_missing = [k for k in missing_keys if pattern in k]
                        if critical_missing:
                            logger.error(
                                f"CRITICAL: Missing {pattern} keys: {critical_missing[:5]}"
                            )
                            raise ValueError(f"Critical keys missing: {pattern}")

            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Failed to load DiT weights: {e}")
            raise
   
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        text: Optional[Union[str, torch.Tensor]] = None,
        text_embeddings: Optional[list] = None,
        context_image_embeddings: Optional[list] = None,
        mask: Optional[torch.Tensor] = None,
        seq_len: Optional[int] = None
    ) -> torch.Tensor:
        """
        Forward pass through the WAN DiT model.
        
        Args:
            x: Input video tensor [B, C, T, H, W] (in latent space)
            timesteps: Diffusion timesteps [B]
            text: Text string or token IDs for conditioning
            text_embeddings: Pre-computed text embeddings as List[Tensor[L, text_dim]]
            context_image_embeddings: Raw CLIP vision tokens per sample List[Tensor[L_img, image_dim]] (I2V)
            mask: Attention mask [B, L] or None
            seq_len: Maximum sequence length
            
        Returns:
            Predicted noise or x_start [B, C, T, H, W]
        """
        # Text encoding is now handled externally by WANT2V class
        if text is not None:
            raise ValueError("Text encoding is now handled externally. Please use text_embeddings parameter instead.")
        
        # Convert batched input to list for backbone
        # x: [B, C, T, H, W] -> List of [C, T, H, W]
        x_list = list(x)
        
        # Calculate seq_len if not provided
        if seq_len is None:
            # Calculate based on input size after patching
            import math
            B, C, T, H, W = x.shape
            patch_t, patch_h, patch_w = self.patch_size
            seq_len = math.ceil((T / patch_t) * (H / patch_h) * (W / patch_w))
        
        # # INSERT_YOUR_CODE

        # import os
        # from pathlib import Path
        # import torch

        # # Print shapes and dtypes of arguments
        # print("[WAN2.1-DiT] backbone input: x_list: list of", len(x_list), "video tensors")
        # if len(x_list) > 0 and isinstance(x_list[0], torch.Tensor):
        #     print("    Each x_list[i] shape:", x_list[0].shape, ", dtype:", x_list[0].dtype)
        # else:
        #     print("    x_list is empty or not tensor list")
        # print("    t (timesteps) shape:", timesteps.shape, ", dtype:", timesteps.dtype)
        # if text_embeddings is not None:
        #     print("    text_embeddings: list of", len(text_embeddings), "tensors")
        #     if len(text_embeddings) > 0 and isinstance(text_embeddings[0], torch.Tensor):
        #         print("        text_embeddings[0] shape:", text_embeddings[0].shape, ", dtype:", text_embeddings[0].dtype)
        # else:
        #     print("    text_embeddings: None")
        # print("    seq_len:", seq_len)

        # # Save arguments to files for external testing
        # output_dir = Path(os.getenv("WAN_DIT_DEBUG_INPUTS_DIR", "./output"))
        # output_dir.mkdir(parents=True, exist_ok=True)

        # # Save x_list[0]
        # if len(x_list) > 0:
        #     torch.save(x_list[0].detach().cpu(), output_dir / "wan_dit_input_x.pt")
        #     print(f"[WAN2.1-DiT] Saved x_list[0] to {output_dir / 'wan_dit_input_x.pt'}")
        # # Save timesteps
        # torch.save(timesteps.detach().cpu(), output_dir / "wan_dit_input_timesteps.pt")
        # print(f"[WAN2.1-DiT] Saved timesteps to {output_dir / 'wan_dit_input_timesteps.pt'}")
        # # Save text_embeddings[0]
        # if text_embeddings is not None and len(text_embeddings) > 0:
        #     torch.save(text_embeddings[0].detach().cpu(), output_dir / "wan_dit_input_text_embeddings.pt")
        #     print(f"[WAN2.1-DiT] Saved text_embeddings[0] to {output_dir / 'wan_dit_input_text_embeddings.pt'}")
        # # Save seq_len as txt
        # with open(output_dir / "wan_dit_input_seq_len.txt", "w") as f:
        #     f.write(str(seq_len))
        #     print(f"[WAN2.1-DiT] Saved seq_len to {output_dir / 'wan_dit_input_seq_len.txt'}")
        # sys.exit(0)
        if self.i2v and context_image_embeddings is None:
            raise ValueError("I2V DiT requires context_image_embeddings (raw CLIP tokens per sample).")
        if not self.i2v and context_image_embeddings is not None:
            raise ValueError("context_image_embeddings were passed but DiT i2v=False.")

        # Forward through backbone (returns List[Tensor])
        output_list = self.backbone(
            x=x_list,
            t=timesteps,
            context=text_embeddings,
            seq_len=seq_len,
            context_image=context_image_embeddings,
        )
        
        # Stack back to batch
        output = torch.stack(output_list)
        return output
    

    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "model_type": "WAN2.1-DiT",
            "parameters": total_params,
            "dim": self.dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "text_dim": self.text_dim,
            "text_len": self.text_len,
            "cross_attention": self.cross_attention
        }
    
    def save_pretrained(self, save_path: Union[str, Path]):
        """
        Save model to directory.
        
        Args:
            save_path: Directory to save model
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), save_path / "model.bin")
        

        
        # Save config. This must cover every key __init__ reads, or
        # from_pretrained() fails on the round trip with a missing-key error.
        config = {
            "dim": self.dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "freq_dim": self.freq_dim,
            "dropout": self.dropout,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "patch_size": list(self.patch_size),
            "window_size": list(self.window_size),
            "text_dim": self.text_dim,
            "text_len": self.text_len,
            "cross_attention": self.cross_attention,
            "cross_attn_norm": self.cross_attn_norm,
            "qk_norm": self.qk_norm,
            "temporal_length": self.temporal_length,
            "resolution": self.resolution,
            "model_id": self.model_id,
            "num_train_timesteps": self.num_train_timesteps,
            "attention_type": self.attention_type,
            "i2v": self.i2v,
            "image_dim": self.image_dim,
            "image_seq_len": self.image_seq_len,
            "added_kv_proj_dim": self.added_kv_proj_dim,
            "strict_checkpoint": self.strict_checkpoint,
        }
        
        import json
        with open(save_path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
            
        logger.info(f"Model saved to {save_path}")
    
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Union[str, Path],
        **kwargs
    ) -> "WanDiTModel":
        """
        Load WAN DiT model from pretrained checkpoint.
        
        Args:
            checkpoint_dir: Path to the model checkpoint directory
            **kwargs: Additional model arguments
            
        Returns:
            Loaded WAN DiT model
        """
        checkpoint_dir = Path(checkpoint_dir)

        config_path = checkpoint_dir / "config.json"
        if config_path.exists():
            import json
            with open(config_path, "r") as f:
                config = json.load(f)
            config.update(kwargs)
        else:
            config = dict(kwargs)
        config["model_path"] = checkpoint_dir
        config["checkpoint_dir"] = checkpoint_dir
        # Runtime keys __init__ requires but save_pretrained does not persist,
        # since they describe the loading environment rather than the model.
        # load_weights stays False because this method loads model.bin below;
        # leaving it true would send __init__ looking for a Hub checkpoint.
        config.setdefault("load_weights", False)
        config.setdefault("precision", "float32")
        config.setdefault("device", "cpu")
        config.setdefault("device_id", 0)

        model = cls.from_config(config)
        
        # Load weights
        weights_path = checkpoint_dir / "model.bin"
        if weights_path.exists():
            state_dict = torch.load(str(weights_path), map_location='cpu')
            model.load_state_dict(state_dict)
            logger.info(f"Model weights loaded from {weights_path}")
        
        return model
    
    @classmethod
    def from_config(
        cls,
        config: Union[str, "DictConfig", dict],
        config_dir: Optional[str] = None,
        **kwargs
    ) -> "WanDiTModel":
        """
        Load WAN DiT model from Hydra configuration.
        
        Args:
            config: Configuration name, DictConfig, or dict
            config_dir: Directory containing config files (if config is a string)
            **kwargs: Override specific config values
            
        Returns:
            WAN DiT model initialized from config
            
        Example:
            >>> # Load from config file
            >>> model = WanDiTModel.from_config("wan21_1.3b", config_dir="configs/model/dit")
            >>> 
            >>> # Load from DictConfig
            >>> from omegaconf import DictConfig
            >>> cfg = DictConfig({"dim": 1536, "num_layers": 30, ...})
            >>> model = WanDiTModel.from_config(cfg)
            >>>
            >>> # Override specific values
            >>> model = WanDiTModel.from_config("wan21_1.3b", dim=2048)
        """
        from omegaconf import DictConfig, OmegaConf
        
        # Normalize to DictConfig (path -> load; dict -> OmegaConf.create)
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
    
    @classmethod
    def create_wan21_dit(
        cls,
        model_size: str = "1.3B",
        **kwargs
    ) -> "WanDiTModel":
        """
        Create a WAN21 DiT model with predefined configurations.

        .. deprecated::
            Use :meth:`from_config` with Hydra YAML under ``kenobi/configs/model/dit/``
            (e.g. ``wan21_1.3b``, ``wan21_14b``). WANT2V loads the DiT only via ``from_config``.

        Args:
            model_size: Size of the model ("1.3B" or "14B")
            **kwargs: Additional model arguments

        Returns:
            Configured WAN21 DiT model
        """
        warnings.warn(
            "WanDiTModel.create_wan21_dit is deprecated; use WanDiTModel.from_config(...) "
            "with kenobi/configs/model/dit/*.yaml (e.g. wan21_1.3b, wan21_14b).",
            DeprecationWarning,
            stacklevel=2,
        )
        # Predefined configurations
        configs = {
            "1.3B": {
                "model_id": "Wan-AI/Wan2.1-T2V-1.3B",
                "dim": 1536,
                "num_layers": 30,
                "num_heads": 12,
                "ffn_dim": 8960,
                "load_weights": True,
            },
            "14B": {
                "model_id": "Wan-AI/Wan2.1-T2V-14B",  # Placeholder
                "dim": 2048,
                "num_layers": 40,
                "num_heads": 16,
                "ffn_dim": 8960,
                "load_weights": True,
            },
        }

        if model_size not in configs:
            raise ValueError(f"Model size {model_size} not supported. Choose from: {list(configs.keys())}")

        config = dict(configs[model_size])
        config.update(kwargs)
        logger.info(f"Creating WAN21 DiT with config: {config}")
        return cls.from_config(config)
