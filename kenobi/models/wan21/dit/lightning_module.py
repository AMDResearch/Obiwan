"""
PyTorch Lightning Module for WAN DiT Model

This module wraps the WanDiTModel with PyTorch Lightning training infrastructure.
Provides scaffolding for training, validation, and optimization.

Phase 3 Implementation: Basic structure with skeleton methods.
Full training implementation to be completed in future phases.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict, Optional
from omegaconf import DictConfig
import logging

from .model import WanDiTModel
from kenobi.utils.config_utils import DiTConfig

logger = logging.getLogger(__name__)


class WanDiTLightningModule(pl.LightningModule):
    """
    PyTorch Lightning Module for WAN DiT training.
    
    Wraps WanDiTModel and provides:
    - Config-based instantiation
    - Training step scaffolding
    - Optimizer and scheduler configuration
    - Logging infrastructure
    
    Args:
        config: DictConfig or DiTConfig containing model parameters
        learning_rate: Learning rate for optimizer (default: 1e-4)
        weight_decay: Weight decay for optimizer (default: 0.01)
        warmup_steps: Number of warmup steps for scheduler (default: 1000)
        use_ema: Whether to use EMA for model weights (default: True)
        ema_decay: EMA decay rate (default: 0.9999)
    """
    
    def __init__(
        self,
        config: Optional[DictConfig] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        use_ema: bool = True,
        ema_decay: float = 0.9999,
        **kwargs
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters()
        
        # Store training configuration
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        
        # Initialize model from config (from_config accepts path, DictConfig, or dict)
        if config is not None:
            self.model = WanDiTModel.from_config(config, **kwargs)
        else:
            self.model = WanDiTModel.from_config(kwargs)
        
        logger.info(f"Initialized WanDiTLightningModule with lr={learning_rate}, wd={weight_decay}")
    
    @classmethod
    def from_config(
        cls,
        config_path: str,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        **kwargs
    ) -> "WanDiTLightningModule":
        """
        Create Lightning module from Hydra config path.
        
        Args:
            config_path: Path to config (e.g., 'model/dit/wan21_1.3b')
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for optimizer
            **kwargs: Additional arguments to pass to model
        
        Returns:
            WanDiTLightningModule instance
        """
        from hydra import compose, initialize_config_dir
        from pathlib import Path
        import os
        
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
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        text: Optional[torch.Tensor] = None,
        text_embeddings: Optional[list] = None,
        mask: Optional[torch.Tensor] = None,
        seq_len: Optional[int] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input latent tensor [B, C, T, H, W]
            timesteps: Timestep tensor [B]
            text: Text string or token IDs for conditioning (deprecated, use text_embeddings)
            text_embeddings: Pre-computed text embeddings as List[Tensor[L, text_dim]]
            mask: Attention mask [B, L] or None
            seq_len: Maximum sequence length
            **kwargs: Additional arguments
        
        Returns:
            Model predictions [B, C, T, H, W]
        """
        return self.model(x, timesteps, text, text_embeddings, mask, seq_len, **kwargs)
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Training step (skeleton implementation).
        
        Expected batch format:
        {
            'latents': [B, C, T, H, W],  # Video latents
            'text_embeddings': [B, seq_len, dim],  # Text conditioning
            'attention_mask': [B, seq_len],  # Optional attention mask
        }
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Batch index
        
        Returns:
            Loss tensor
        """
        # TODO: Implement full diffusion training loop
        # This is a skeleton implementation for Phase 3
        
        latents = batch.get('latents')
        text_embeddings = batch.get('text_embeddings')
        
        if latents is None:
            raise ValueError("Batch must contain 'latents' key")
        
        # Sample random timesteps
        batch_size = latents.shape[0]
        timesteps = torch.randint(
            0, 1000, (batch_size,), 
            device=latents.device, 
            dtype=torch.long
        )
        
        # Sample noise
        noise = torch.randn_like(latents)
        
        # Add noise to latents (simplified, full implementation in future)
        noisy_latents = latents + noise
        
        # Forward pass
        # Convert text_embeddings to list format if it's a tensor
        text_emb_list = None
        if text_embeddings is not None:
            if isinstance(text_embeddings, torch.Tensor):
                text_emb_list = [text_embeddings[i] for i in range(text_embeddings.shape[0])]
            else:
                text_emb_list = text_embeddings
        
        pred = self.forward(noisy_latents, timesteps, text_embeddings=text_emb_list)
        
        # Compute loss (simplified MSE for now)
        loss = nn.functional.mse_loss(pred, noise)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        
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
        # TODO: Implement validation logic
        # For now, reuse training step logic
        
        latents = batch.get('latents')
        text_embeddings = batch.get('text_embeddings')
        
        if latents is None:
            raise ValueError("Batch must contain 'latents' key")
        
        batch_size = latents.shape[0]
        timesteps = torch.randint(
            0, 1000, (batch_size,), 
            device=latents.device, 
            dtype=torch.long
        )
        
        noise = torch.randn_like(latents)
        noisy_latents = latents + noise
        
        # Convert text_embeddings to list format if it's a tensor
        text_emb_list = None
        if text_embeddings is not None:
            if isinstance(text_embeddings, torch.Tensor):
                text_emb_list = [text_embeddings[i] for i in range(text_embeddings.shape[0])]
            else:
                text_emb_list = text_embeddings
        
        pred = self.forward(noisy_latents, timesteps, text_embeddings=text_emb_list)
        loss = nn.functional.mse_loss(pred, noise)
        
        self.log('val_loss', loss, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        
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
def create_dit_lightning_module(
    config_path: str = "model/dit/wan21_1.3b",
    **kwargs
) -> WanDiTLightningModule:
    """
    Convenience function to create DiT Lightning module from config.
    
    Args:
        config_path: Path to config
        **kwargs: Additional arguments
    
    Returns:
        WanDiTLightningModule instance
    """
    return WanDiTLightningModule.from_config(config_path, **kwargs)
