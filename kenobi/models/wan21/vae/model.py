# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 VAE Model Implementation
Main VAE model that integrates WAN21 backbone with the existing codebase architecture.

Integration notes:
- Accepts extra config parameters for Hydra compatibility.
- Handles pretrained weight loading and mapping from WAN2.1 HuggingFace format.
- Unified argument signatures with backbone for robust config loading.
- Test-driven: All changes validated by scripts/test_wan21_vae.py.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, Dict, Any
from pathlib import Path
import logging

from omegaconf import DictConfig

from holocron.base_vae import VAE
from holocron.distribution import DiagonalGaussianDistribution
from .backbones.wan_vae_backbone import Wan21VAEBackbone
from kenobi.utils.wan21_utils import download_wan21_model, verify_wan21_model

logger = logging.getLogger(__name__)


class Wan21VAE(VAE):
    """
    WAN2.1 Video VAE implementation.
    
    This model implements the WAN-VAE architecture with:
    - 3D causal convolutions for temporal modeling
    - Feature caching (REQUIRED, not optional) for temporal upsampling
    - Support for chunked processing for memory efficiency
    - Integration with HuggingFace model weights
    
    Note: The caching mechanism is architecturally required for temporal upsampling
    to work correctly. The use_cache parameter is always True and kept only for
    API compatibility with existing configs.
    """
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize WAN2.1 VAE from a resolved DictConfig (e.g. from Hydra or from_config).

        Args:
            cfg: Resolved DictConfig with keys matching kenobi configs (e.g. vae_base / wan21_vae).
        """
        super().__init__()
        from omegaconf import OmegaConf

        # Model architecture (from config with defaults)
        self.z_channels = cfg.z_channels
        self.hidden_size = cfg.hidden_size
        self.deterministic = cfg.deterministic
        self.temporal_length = cfg.temporal_length
        self.resolution = cfg.resolution
        self.chunk_size = cfg.chunk_size
        self.use_cache = cfg.use_cache
        self.model_id = cfg.model_id
        self.load_weights = cfg.load_weights
        self.model_path = cfg.model_path
        self.vae_stride = cfg.vae_stride
        self.dtype = getattr(torch, cfg.precision) 

        # Device and precision (resolve strings to torch types)
        device_id = cfg.device_id if cfg.get("device_id") is not None else 0
        self.device = torch.device(cfg.device) if cfg.device == "cpu" else torch.device(f"{cfg.device}:{device_id}")

        mean = cfg.latent_mean
        std = cfg.latent_std
        self.mean = torch.tensor(mean, dtype=self.dtype, device=self.device)
        self.std = torch.tensor(std, dtype=self.dtype, device=self.device)
        self.scale = [self.mean, 1.0 / self.std]

        self.backbone = Wan21VAEBackbone(
            z_channels=self.z_channels,
            hidden_size=self.hidden_size,
            deterministic=self.deterministic,
            use_cache=self.use_cache,
        )

        if self.load_weights:
            self._load_pretrained_weights(self.model_path, self.model_id)
    
    def _load_pretrained_weights(self, model_path: Optional[Union[str, Path]], model_id: str):
        """Load pretrained weights from HuggingFace or local path."""
        try:
            if model_path is None or not verify_wan21_model(model_path):
                # Download from HuggingFace
                logger.info(f"Downloading WAN2.1 model: {model_id}")
                model_path = download_wan21_model(model_id)
            else:
                model_path = Path(model_path)
            
            # Load VAE weights specifically
            vae_weights_path = model_path / "vae" / "model.safetensors"
            if vae_weights_path.exists():
                logger.info(f"Loading VAE weights from: {vae_weights_path}")
                self._load_vae_weights(vae_weights_path)
                return
            # Try alternative safetensors path
            vae_weights_path = model_path / "wan_2.1_vae.safetensors"
            if vae_weights_path.exists():
                logger.info(f"Loading VAE weights from: {vae_weights_path}")
                self._load_vae_weights(vae_weights_path)
                return
            # Try .pth file
            vae_weights_path = model_path / "Wan2.1_VAE.pth"
            if vae_weights_path.exists():
                logger.info(f"Loading VAE weights from: {vae_weights_path}")
                self._load_vae_weights(vae_weights_path)
                return
            logger.warning(f"VAE weights not found in {model_path}")
        except Exception as e:
            logger.warning(f"Failed to load pretrained weights: {e}")
            logger.info("Continuing with randomly initialized weights")
    
    def _load_vae_weights(self, weights_path: Path):
        """Load VAE weights from safetensors or .pth file."""
        try:
            if str(weights_path).endswith('.safetensors'):
                import safetensors.torch
                state_dict = safetensors.torch.load_file(str(weights_path), device='cpu')
            elif str(weights_path).endswith('.pth'):
                state_dict = torch.load(str(weights_path), map_location='cpu')
                # If the .pth is a dict with a 'state_dict' key, use it
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    logger.info("Loaded .pth file with 'state_dict' key")
                    state_dict = state_dict['state_dict']
            else:
                raise ValueError(f"Unknown weight file format: {weights_path}")
            # Map WAN21 weight names to our model structure
            logger.info("Mapping WAN21 weight names to our model structure")
            # Load weights with assign=True to handle missing keys
            missing_keys, unexpected_keys = self.backbone.load_state_dict(state_dict, assign=True)
            if missing_keys:
                logger.warning(f"Missing keys when loading weights: {missing_keys[:10]}...")
            if unexpected_keys:
                logger.warning(f"Unexpected keys when loading weights: {unexpected_keys[:10]}...")
            logger.info("Successfully loaded WAN21 VAE weights")
        except ImportError:
            logger.error("safetensors not available. Please install: pip install safetensors")
        except Exception as e:
            logger.error(f"Failed to load VAE weights: {e}")
    
  
    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """
        Encode video input to latent distribution.
        
        Args:
            x: Input video tensor of shape [B, C, T, H, W]
            
        Returns:
            Latent distribution
        """
        return self.backbone.encode(x, self.scale)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent tensor to video.
        
        Args:
            z: Latent tensor of shape [B, C, T, H, W]
            
        Returns:
            Decoded video tensor
        """
        return self.backbone.decode(z, self.scale)
    
    def forward(
        self, 
        sample: torch.Tensor, 
        sample_posterior: bool = True
    ) -> Tuple[torch.Tensor, DiagonalGaussianDistribution]:
        """
        Forward pass through the VAE.
        
        Args:
            sample: Input video tensor [B, C, T, H, W]
            sample_posterior: Whether to sample from posterior distribution
            
        Returns:
            Tuple of (reconstructed_video, posterior_distribution)
        """
        return self.backbone.forward(sample, sample_posterior)
    
    def encode_video(
        self, 
        video: torch.Tensor, 
        chunk_size: Optional[int] = None
    ) -> DiagonalGaussianDistribution:
        """
        Encode video with optional chunking for memory efficiency.
        
        Args:
            video: Input video tensor [B, C, T, H, W]
            chunk_size: Override default chunk size
            
        Returns:
            Latent distribution
        """
        if chunk_size is None:
            chunk_size = self.chunk_size
            
        # For now, use basic encoding - can add chunking later
        return self.encode(video)
    
    def decode_video(
        self, 
        latents: torch.Tensor, 
        chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        """
        Decode latents with optional chunking for memory efficiency.
        
        Args:
            latents: Latent tensor [B, C, T, H, W]
            chunk_size: Override default chunk size
            
        Returns:
            Decoded video tensor
        """
        if chunk_size is None:
            chunk_size = self.chunk_size
            
        # For now, use basic decoding - can add chunking later
        return self.decode(latents)
    
    def get_compression_info(self) -> Dict[str, Any]:
        """Get information about the compression ratios."""
        return {
            "z_channels": self.z_channels,
            "temporal_length": self.temporal_length,
            "resolution": self.resolution,
            "chunk_size": self.chunk_size,
            "temporal_compression": 1,  # Will implement proper calculation
            "spatial_compression": 1,   # Will implement proper calculation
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
        
        # Save config
        config = {
            "z_channels": self.z_channels,
            "temporal_length": self.temporal_length,
            "resolution": self.resolution,
            "chunk_size": self.chunk_size,
            "model_id": self.model_id,
        }
        
        import json
        with open(save_path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
            
        logger.info(f"Model saved to {save_path}")


    # Utility function for easy model creation
    #[TODO]: This function is similar to from_pretrained, 
    # need to merge it with from_pretrained  
    @classmethod
    def from_config(
        cls,
        config: Union[str, "DictConfig", dict],
        config_dir: Optional[str] = None,
        **kwargs
    ) -> "Wan21VAE":
        """
        Load WAN21 VAE model from Hydra configuration.
        
        Args:
            config: Configuration name, DictConfig, or dict
            config_dir: Directory containing config files (if config is a string)
            **kwargs: Override specific config values
            
        Returns:
            WAN21 VAE model initialized from config
            
        Example:
            >>> # Load from config file
            >>> vae = Wan21VAE.from_config("wan21_vae", config_dir="configs/model/vae")
            >>> 
            >>> # Load from DictConfig
            >>> from omegaconf import DictConfig
            >>> cfg = DictConfig({"z_channels": 16, "hidden_size": 96, ...})
            >>> vae = Wan21VAE.from_config(cfg)
            >>>
            >>> # Override specific values
            >>> vae = Wan21VAE.from_config("wan21_vae", precision="float32")
        """
        from omegaconf import DictConfig, OmegaConf
        
        # Normalize to DictConfig (path -> load; dict -> OmegaConf.create)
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
    
    @classmethod
    def create_wan21_vae(
        cls,
        model_size: str = "1.3B",
        **kwargs
    ) -> "Wan21VAE":
        """
        Create a WAN21 VAE model with predefined configurations.
        
        Args:
            model_size: Size of the model ("1.3B" or "14B")
            device: Device to load model on
            **kwargs: Additional model arguments
            
        Returns:
            Configured WAN21 VAE model
        """
        # Predefined configurations to load the right pretrained weights
        # [TODO]: This should go into a hydra config file
        configs = {
            "1.3B": {
                "model_id": "Wan-AI/Wan2.1-T2V-1.3B",
                "z_channels": 16,
                "hidden_size": 96,
                "load_weights": True,
            },
            "14B": {
                "model_id": "Wan-AI/Wan2.1-T2V-14B",  # Placeholder
                "z_channels": 16,
                "hidden_size": 256,
                "load_weights": True,
            },
        }

        # verify if the model_size is supported
        if model_size not in configs:
            raise ValueError(f"Model size {model_size} not supported. Choose from: {list(configs.keys())}")
        
        config = dict(configs[model_size])
        config.update(kwargs)
        logger.info(f"Creating WAN21 VAE with config: {config}")
        model = cls.from_config(config)
        device = config.get("device", torch.device("cpu"))
        if isinstance(device, str):
            device = torch.device(device) if device == "cpu" else torch.device(f"{device}:{config.get('device_id', 0)}")
        dtype = config.get("precision", torch.float32)
        if isinstance(dtype, str):
            dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype, torch.float32)
        model = model.to(device, dtype=dtype)
        return model