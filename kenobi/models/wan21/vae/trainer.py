"""
WAN2.1 VAE Trainer Implementation
PyTorch Lightning trainer for WAN21 VAE following existing codebase patterns.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict, Optional, Tuple
from omegaconf import DictConfig
import logging

from .model import Wan21VAE
from holocron.distribution import DiagonalGaussianDistribution

logger = logging.getLogger(__name__)


class Wan21VAETrainer(pl.LightningModule):
    """
    PyTorch Lightning trainer for WAN21 VAE.

    This trainer provides:
    - Training and validation loops
    - Loss computation
    - Metric logging
    - Model checkpointing

    Args:
        cfg: Full VAE DictConfig. Must include all model keys required by Wan21VAE
            (e.g. z_channels, latent_mean, latent_std, device, precision, model_path, etc.).
            Use a config loaded from model/vae/wan21_vae (or equivalent) so defaults
            from vae_base and wan21_vae are present. Training keys may be overridden:
            learning_rate, weight_decay, kl_weight, warmup_steps.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()

        # Filter out training parameters from model config; pass the rest to the model
        model_cfg = {k: v for k, v in cfg.items()
                    if k not in ['learning_rate', 'weight_decay', 'kl_weight', 'warmup_steps']}

        # Create model (from_config accepts dict; model expects full VAE config)
        self.model = Wan21VAE.from_config(model_cfg)
        
        # Loss function (simple MSE for now)
        self.reconstruction_loss = nn.MSELoss()
        
        # Training parameters
        self.learning_rate = cfg.get('learning_rate', 1e-4)
        self.weight_decay = cfg.get('weight_decay', 0.01)
        self.kl_weight = cfg.get('kl_weight', 1e-6)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, DiagonalGaussianDistribution]:
        """Forward pass through the model."""
        return self.model(x)
    
    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Training step."""
        # Assume batch is a video tensor [B, C, T, H, W]
        x = batch
        
        # Forward pass
        reconstruction, posterior = self.forward(x)
        
        # Compute losses
        recon_loss = self.reconstruction_loss(reconstruction, x)
        kl_loss = posterior.kl().mean()
        
        # Total loss
        loss = recon_loss + self.kl_weight * kl_loss
        
        # Log losses
        self.log('train/reconstruction_loss', recon_loss, prog_bar=True)
        self.log('train/kl_loss', kl_loss, prog_bar=True)
        self.log('train/total_loss', loss, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x = batch
        
        # Forward pass
        reconstruction, posterior = self.forward(x)
        
        # Compute losses
        recon_loss = self.reconstruction_loss(reconstruction, x)
        kl_loss = posterior.kl().mean()
        loss = recon_loss + self.kl_weight * kl_loss
        
        # Log losses
        self.log('val/reconstruction_loss', recon_loss, prog_bar=True)
        self.log('val/kl_loss', kl_loss, prog_bar=True)
        self.log('val/total_loss', loss, prog_bar=True)
        
        return loss
    
    def test_step(self, batch: torch.Tensor, batch_idx: int) -> Dict[str, torch.Tensor]:
        """Test step."""
        x = batch
        
        # Forward pass
        reconstruction, posterior = self.forward(x)
        
        # Compute losses
        recon_loss = self.reconstruction_loss(reconstruction, x)
        kl_loss = posterior.kl().mean()
        
        return {
            'test_reconstruction_loss': recon_loss,
            'test_kl_loss': kl_loss,
        }
    
    def configure_optimizers(self):
        """Configure optimizers."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Optional learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=1000, eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/total_loss",
            },
        }
    
    def encode_video(self, video: torch.Tensor) -> DiagonalGaussianDistribution:
        """Encode video to latent representation."""
        with torch.no_grad():
            return self.model.encode(video)
    
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to video."""
        with torch.no_grad():
            return self.model.decode(latents)
    
    def reconstruct_video(self, video: torch.Tensor) -> torch.Tensor:
        """Reconstruct video through encode-decode cycle."""
        posterior = self.encode_video(video)
        latents = posterior.mode()  # Use mode for deterministic reconstruction
        return self.decode_video(latents) 