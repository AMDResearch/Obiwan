"""
PyTorch Lightning Module for WAN VAE Model

This module wraps the Wan21VAE with PyTorch Lightning training infrastructure.
Provides scaffolding for training, validation, and optimization.

Phase 3 Implementation: Basic structure with skeleton methods.
Full training implementation to be completed in future phases.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict, Optional, Tuple
from omegaconf import DictConfig
import logging

from .model import Wan21VAE
from kenobi.utils.config_utils import VAEConfig

logger = logging.getLogger(__name__)


class Wan21VAELightningModule(pl.LightningModule):
    """
    PyTorch Lightning Module for WAN VAE training.
    
    Wraps Wan21VAE and provides:
    - Config-based instantiation
    - Training step scaffolding
    - Optimizer and scheduler configuration
    - Reconstruction and KL divergence loss computation
    - Logging infrastructure
    
    Args:
        config: DictConfig or VAEConfig containing model parameters
        learning_rate: Learning rate for optimizer (default: 1e-4)
        weight_decay: Weight decay for optimizer (default: 0.01)
        kl_weight: Weight for KL divergence loss (default: 1e-6)
        warmup_steps: Number of warmup steps for scheduler (default: 1000)
    """
    
    def __init__(
        self,
        config: Optional[DictConfig] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        kl_weight: float = 1e-6,
        warmup_steps: int = 1000,
        **kwargs
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Store training configuration
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.kl_weight = kl_weight
        self.warmup_steps = warmup_steps
        
        # Initialize model from config (from_config accepts path, DictConfig, or dict)
        if config is not None:
            self.model = Wan21VAE.from_config(config, **kwargs)
        else:
            self.model = Wan21VAE.from_config(kwargs)
        
        logger.info(f"Initialized Wan21VAELightningModule with lr={learning_rate}, kl_weight={kl_weight}")
    
    @classmethod
    def from_config(
        cls,
        config_path: str,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        **kwargs
    ) -> "Wan21VAELightningModule":
        """
        Create Lightning module from Hydra config path.
        
        Args:
            config_path: Path to config (e.g., 'model/vae/wan21_vae')
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for optimizer
            **kwargs: Additional arguments to pass to model
        
        Returns:
            Wan21VAELightningModule instance
        """
        from hydra import compose, initialize_config_dir
        from pathlib import Path
        
        # Get absolute path to configs
        config_dir = Path(__file__).parent.parent.parent / "configs"
        config_dir = config_dir.resolve()
        
        # Initialize Hydra
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name=config_path)
        
        return cls(
            config=cfg,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the VAE.
        
        Args:
            x: Input video tensor [B, C, T, H, W]
            **kwargs: Additional arguments
        
        Returns:
            Tuple of (reconstructed video, info dict)
        """
        return self.model(x, **kwargs)
    
    def encode(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Encode video to latent space.
        
        Args:
            x: Input video tensor [B, C, T, H, W]
            **kwargs: Additional arguments
        
        Returns:
            Latent tensor [B, z_channels, T', H', W']
        """
        return self.model.encode(x, **kwargs)
    
    def decode(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Decode latent to video.
        
        Args:
            z: Latent tensor [B, z_channels, T', H', W']
            **kwargs: Additional arguments
        
        Returns:
            Reconstructed video tensor [B, C, T, H, W]
        """
        return self.model.decode(z, **kwargs)
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Training step (skeleton implementation).
        
        Expected batch format:
        {
            'video': [B, C, T, H, W],  # Input video frames
            'metadata': {...},  # Optional metadata
        }
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Batch index
        
        Returns:
            Loss tensor
        """
        # TODO: Implement full VAE training loop
        # This is a skeleton implementation for Phase 3
        
        video = batch.get('video')
        if video is None:
            raise ValueError("Batch must contain 'video' key")
        
        # Forward pass
        reconstructed, info = self.forward(video)
        
        # Compute reconstruction loss (L2 loss)
        recon_loss = nn.functional.mse_loss(reconstructed, video)
        
        # Compute KL divergence loss (if available from posterior)
        kl_loss = info.get('kl_loss', torch.tensor(0.0, device=video.device))
        
        # Total loss
        loss = recon_loss + self.kl_weight * kl_loss
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log('train_recon_loss', recon_loss, logger=True, on_step=True, on_epoch=True)
        self.log('train_kl_loss', kl_loss, logger=True, on_step=True, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Validation step (skeleton implementation).
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Batch index
        
        Returns:
            Loss tensor
        """
        # TODO: Implement validation logic with video logging
        
        video = batch.get('video')
        if video is None:
            raise ValueError("Batch must contain 'video' key")
        
        # Forward pass
        reconstructed, info = self.forward(video)
        
        # Compute reconstruction loss
        recon_loss = nn.functional.mse_loss(reconstructed, video)
        
        # Compute KL divergence loss
        kl_loss = info.get('kl_loss', torch.tensor(0.0, device=video.device))
        
        # Total loss
        loss = recon_loss + self.kl_weight * kl_loss
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log('val_recon_loss', recon_loss, logger=True, on_step=False, on_epoch=True)
        self.log('val_kl_loss', kl_loss, logger=True, on_step=False, on_epoch=True)
        
        # TODO: Log video samples using video logger callback
        
        return loss
    
    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.
        
        Returns:
            Dictionary with optimizer and scheduler configuration
        """
        # AdamW optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Cosine learning rate scheduler with warmup
        def lr_lambda(current_step: int) -> float:
            if current_step < self.warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, self.warmup_steps))
            else:
                # Cosine decay
                progress = float(current_step - self.warmup_steps) / float(
                    max(1, self.trainer.max_steps - self.warmup_steps)
                )
                return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265359))))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            }
        }
    
    def on_train_epoch_start(self):
        """Hook called at the start of training epoch."""
        logger.info(f"Starting training epoch {self.current_epoch}")
    
    def on_validation_epoch_start(self):
        """Hook called at the start of validation epoch."""
        logger.info(f"Starting validation epoch {self.current_epoch}")


# Convenience function for creating from config
def create_vae_lightning_module(
    config_path: str = "model/vae/wan21_vae",
    **kwargs
) -> Wan21VAELightningModule:
    """
    Convenience function to create VAE Lightning module from config.
    
    Args:
        config_path: Path to config
        **kwargs: Additional arguments
    
    Returns:
        Wan21VAELightningModule instance
    """
    return Wan21VAELightningModule.from_config(config_path, **kwargs)
