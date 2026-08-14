"""
PyTorch Lightning Training Module for Yoda

This module implements the main training infrastructure for fine-tuning
WAN2.1 models with diffusion forcing and history guidance.

Key Components:
    - Model loading (VAE, DiT, T5)
    - Training step with independent noise sampling
    - Validation step with history-guided generation
    - Optimizer and scheduler configuration
    - EMA model averaging
    - Video logging callbacks

Training Flow:
    1. Load pretrained WAN2.1 models (freeze VAE and T5)
    2. Sample independent noise levels per frame
    3. Apply noise to clean latents
    4. Predict noise with DiT
    5. Compute SNR-weighted loss
    6. Optimize DiT parameters only

References:
    - PyTorch Lightning docs: https://lightning.ai/docs/pytorch/stable/
    - Learning path: docs/learning-path/
"""

from typing import Optional, Dict, Any, Literal, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import pytorch_lightning as pl
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from kenobi.models.wan21.vae.model import Wan21VAE
from kenobi.models.wan21.t5 import T5EncoderModel
from kenobi.models.wan21.dit.model import WanDiTModel
from kenobi.utils.wan21_utils import download_wan21_model, verify_wan21_model
from yoda.models.wan21.dit_adapter import WanDiTDiffusionForcingAdapter
from yoda.training.losses import DiffusionLoss


class YodaLightningModule(pl.LightningModule):
    """
    PyTorch Lightning module for training diffusion forcing models.
    
    This module orchestrates:
    - Model initialization and loading
    - Training loop with independent noise sampling
    - Validation with history-guided generation
    - Optimization and scheduling
    - Logging and checkpointing
    
    Architecture:
        Frozen Components:
            - VAE: WAN2.1 VAE (encode/decode only)
            - T5: Text encoder (embedding only)
        
        Trainable Components:
            - DiT: WAN2.1 DiT backbone (fine-tuned with DFoT)
    
    Training Process:
        For each batch:
        1. Encode videos to latent space (frozen VAE)
        2. Encode text prompts (frozen T5)
        3. Sample independent noise levels per frame
        4. Apply forward diffusion with per-frame noise
        5. Predict noise with DiT
        6. Compute SNR-weighted loss
        7. Backprop through DiT only
    
    Attributes:
        vae: Frozen VAE model
        text_encoder: Frozen T5 encoder
        dit_adapter: Trainable DiT with diffusion forcing
        loss_fn: Diffusion loss with SNR weighting
        config: Training configuration
    
    Example:
        >>> config = {...}  # Hydra config
        >>> model = YodaLightningModule(config)
        >>> trainer = pl.Trainer(max_epochs=10)
        >>> trainer.fit(model, train_loader, val_loader)
    """
    
    def __init__(self, config: Union[Dict[str, Any], DictConfig]):
        """
        Initialize Yoda training module.

        Uses kenobi's from_config() for VAE, T5, and DiT so config layout
        matches kenobi/configs/ (single source of truth).

        Args:
            config: Full config (dict or DictConfig from Hydra) with keys:
                - model: model_id, checkpoint_dir (optional), dit, vae, text_encoder, timesteps, etc.
                - training: lr, context_frames, etc.
                - loss: loss_type, weighting_scheme, etc.
        """
        super().__init__()
        # Normalize to dict for save_hyperparameters and .get() usage
        self.config = OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else config
        self.save_hyperparameters(self.config)

        # ================================================================
        # Download/Locate Model Checkpoints (following WANT2V pattern)
        # ================================================================
        model_id = self.config["model"]["model_id"]
        checkpoint_dir = self.config["model"].get("checkpoint_dir")
        if checkpoint_dir is None or not verify_wan21_model(checkpoint_dir):
            print(f"Downloading WAN2.1 model: {model_id}")
            checkpoint_dir = download_wan21_model(model_id)
        else:
            checkpoint_dir = Path(checkpoint_dir)

        # Keep DictConfig view for from_config (kenobi expects DictConfig/dict)
        self._cfg = config if isinstance(config, DictConfig) else OmegaConf.create(config)

        # ================================================================
        # Model Initialization (kenobi from_config)
        # ================================================================
        print("Loading WAN2.1 VAE...")
        self.vae = self._load_vae(checkpoint_dir)
        self.vae.eval()
        self.vae.requires_grad_(False)

        print("Loading T5 text encoder...")
        self.text_encoder = self._load_text_encoder(checkpoint_dir)
        # T5EncoderModel doesn't have eval() method

        print(f"Loading WAN DiT: {model_id}...")
        self.dit_adapter = self._load_dit(checkpoint_dir)
        self.dit_adapter.train()

        # ================================================================
        # Loss Function (flow matching: velocity prediction)
        # ================================================================
        loss_cfg = self.config.get("loss", {})
        self.loss_fn = DiffusionLoss(
            loss_type=loss_cfg.get("loss_type", "mse"),
            weighting_scheme=loss_cfg.get("weighting_scheme", "min_snr"),
            min_snr_gamma=loss_cfg.get("min_snr_gamma", 5.0),
        )

        # ================================================================
        # Training Configuration
        # ================================================================
        model_cfg = self.config["model"]
        train_cfg = self.config.get("training", {})
        self.timesteps = model_cfg.get("timesteps", 1000)
        self.context_frames = train_cfg.get("context_frames", 2)
        self.context_dropout = train_cfg.get("context_dropout", 0.1)
        self.learning_rate = train_cfg.get("lr", 1e-5)
        self.weight_decay = train_cfg.get("weight_decay", 0.01)

        self.validation_step_outputs = []
    
    def _load_vae(self, checkpoint_dir: Path) -> Wan21VAE:
        """Load WAN2.1 VAE via kenobi's from_config; paths overridden to checkpoint_dir."""
        vae_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.vae),
            OmegaConf.create({"model_path": str(checkpoint_dir)}),
        )
        vae = Wan21VAE.from_config(vae_cfg)
        print("VAE loaded successfully")
        return vae
    
    def _load_text_encoder(self, checkpoint_dir: Path) -> T5EncoderModel:
        """Load T5 text encoder via kenobi's from_config; paths set from checkpoint_dir."""
        t5_model_path = str(checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth")
        t5_tokenizer_path = str(checkpoint_dir / "google" / "umt5-xxl")
        t5_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.text_encoder),
            OmegaConf.create({
                "model_path": t5_model_path,
                "tokenizer_path": t5_tokenizer_path,
            }),
        )
        text_encoder = T5EncoderModel.from_config(t5_cfg)
        print("T5 encoder loaded successfully")
        return text_encoder
    
    def _load_dit(self, checkpoint_dir: Path) -> WanDiTDiffusionForcingAdapter:
        """Load WAN DiT via kenobi's from_config, wrap in DF backbone for per-frame k, then adapter."""
        from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF

        dit_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.dit),
            OmegaConf.create({
                "checkpoint_dir": str(checkpoint_dir),
                "model_path": str(checkpoint_dir),
            }),
        )
        dit_model = WanDiTModel.from_config(dit_cfg)
        backbone = dit_model.backbone

        # Use DF backbone so per-frame timestep k [B, T_latent] is applied (no averaging)
        df_backbone = WanDiTBackboneDF(
            dim=backbone.dim,
            num_layers=backbone.num_layers,
            num_heads=backbone.num_heads,
            ffn_dim=backbone.ffn_dim,
            freq_dim=backbone.freq_dim,
            dropout=backbone.dropout,
            window_size=backbone.window_size,
            qk_norm=backbone.qk_norm,
            cross_attn_norm=backbone.cross_attn_norm,
            attention_type=backbone.attention_type,
            text_dim=backbone.text_dim,
            text_len=backbone.text_len,
            in_dim=backbone.in_dim,
            out_dim=backbone.out_dim,
            patch_size=backbone.patch_size,
            num_train_timesteps=backbone.num_train_timesteps,
            eps=backbone.eps,
        )
        df_backbone.load_state_dict(backbone.state_dict(), strict=True)

        model_cfg = self.config["model"]
        adapter = WanDiTDiffusionForcingAdapter(
            backbone=df_backbone,
            timesteps=model_cfg.get("timesteps", 1000),
            schedule_type=model_cfg.get("noise_schedule", "cosine"),
        )
        print("DiT adapter (DF backbone) loaded successfully")
        return adapter
    
    def forward(
        self,
        z: Tensor,
        k: Tensor,
        text_embeds: Tensor,
    ) -> Tensor:
        """
        Forward pass through DiT.
        
        Args:
            z: Noisy latents [B, C, T, H, W]
            k: Noise levels [B, T]
            text_embeds: Text embeddings [B, L, D]
        
        Returns:
            Predictions [B, C, T, H, W]
        """
        return self.dit_adapter(z, k, text_embeds)
    
    def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
        """
        Training step with independent per-frame noise sampling.
        
        This is the core training loop for diffusion forcing:
        1. Encode video to latents (frozen VAE)
        2. Encode text (frozen T5)
        3. Sample INDEPENDENT noise levels per frame
        4. Apply forward diffusion
        5. Predict with DiT
        6. Compute loss
        
        Args:
            batch: Batch dictionary with keys:
                - 'video': Video frames [B, 3, T, H, W]
                - 'text': Text prompts (list of strings)
            batch_idx: Batch index
        
        Returns:
            Loss value
        """
        video = batch['video']  # [B, 3, T_video, H, W]
        text = batch['text']
        
        B, C_rgb, T_video, H, W = video.shape
        
        # ================================================================
        # Step 1: Encode video to latent space (frozen VAE)
        # ================================================================
        with torch.no_grad():
            # WAN VAE compresses:
            # - Temporal: T_video -> T_latent = T_video // 4
            # - Spatial: H, W -> H//8, W//8
            # - Channels: 3 -> 16
            posterior = self.vae.encode(video)
            z0 = posterior.sample()  # [B, 16, T_latent, H//8, W//8]
        
        B, C, T_latent, H_lat, W_lat = z0.shape
        
        # ================================================================
        # Step 2: Encode text prompts (frozen T5)
        # ================================================================
        with torch.no_grad():
            # kenobi T5EncoderModel returns a list of tensors (one per batch item)
            text_embeds_list = self.text_encoder(text, self.device)
            # Stack into a batch tensor [B, L_text, D_text]
            # Each item in the list has shape [L_i, D_text] where L_i varies
            # Pad to max length in batch
            max_len = max(t.shape[0] for t in text_embeds_list)
            text_embeds = torch.zeros(
                len(text_embeds_list), max_len, text_embeds_list[0].shape[1],
                device=self.device, dtype=text_embeds_list[0].dtype
            )
            for i, t in enumerate(text_embeds_list):
                text_embeds[i, :t.shape[0]] = t
        
        # ================================================================
        # Step 3: Sample INDEPENDENT noise levels per frame
        # ================================================================
        # This is the KEY innovation of diffusion forcing!
        # Each latent frame gets its own independent noise level
        
        k = torch.randint(
            0, self.timesteps,
            (B, T_latent),
            device=z0.device
        )  # [B, T_latent] - INDEPENDENT!
        
        # Optional: Context dropout for classifier-free guidance training
        # With probability context_dropout, force first N frames to be clean (k=0)
        if torch.rand(1).item() < self.context_dropout:
            k[:, :self.context_frames] = 0
        
        # ================================================================
        # Step 4: Apply forward diffusion (q_sample)
        # ================================================================
        # Generate noise
        noise = torch.randn_like(z0)
        
        # Add noise according to per-frame noise levels
        z_noisy = self.dit_adapter.q_sample(z0, k, noise=noise)
        # z_noisy: [B, C, T_latent, H_lat, W_lat]
        
        # ================================================================
        # Step 5: Predict velocity with DiT (flow matching)
        # ================================================================
        pred_velocity = self(z_noisy, k, text_embeds)
        # pred_velocity: [B, C, T_latent, H_lat, W_lat]

        # ================================================================
        # Step 6: Compute SNR-weighted loss (target: v = noise - z0)
        # ================================================================
        target_velocity = noise - z0
        snr = self.dit_adapter.get_snr(k)

        loss = self.loss_fn(
            pred=pred_velocity,
            target=target_velocity,
            k=k,
            snr=snr,
        )
        
        # ================================================================
        # Logging
        # ================================================================
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/snr_mean', snr.mean(), on_step=True, on_epoch=False)
        
        # Log noise level distribution
        self.log('train/k_mean', k.float().mean(), on_step=True, on_epoch=False)
        self.log('train/k_std', k.float().std(), on_step=True, on_epoch=False)
        
        return loss
    
    def validation_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Dict[str, Tensor]:
        """
        Validation step.
        
        For now, just compute loss on validation set.
        Future: Add history-guided generation and metrics.
        
        Args:
            batch: Validation batch
            batch_idx: Batch index
        
        Returns:
            Dictionary with metrics
        """
        video = batch['video']
        text = batch['text']
        
        B, C_rgb, T_video, H, W = video.shape
        
        # Encode to latents
        with torch.no_grad():
            posterior = self.vae.encode(video)
            z0 = posterior.sample()
        
        B, C, T_latent, H_lat, W_lat = z0.shape
        
        # Encode text (T5EncoderModel.__call__ expects (texts, device))
        with torch.no_grad():
            text_embeds_list = self.text_encoder(text, self.device)
            max_len = max(t.shape[0] for t in text_embeds_list)
            text_embeds = torch.zeros(
                len(text_embeds_list), max_len, text_embeds_list[0].shape[1],
                device=self.device, dtype=text_embeds_list[0].dtype
            )
            for i, t in enumerate(text_embeds_list):
                text_embeds[i, :t.shape[0]] = t
        
        # Sample noise levels
        k = torch.randint(0, self.timesteps, (B, T_latent), device=z0.device)
        
        # Add noise
        noise = torch.randn_like(z0)
        z_noisy = self.dit_adapter.q_sample(z0, k, noise=noise)
        
        # Predict velocity
        pred_velocity = self(z_noisy, k, text_embeds)
        target_velocity = noise - z0
        snr = self.dit_adapter.get_snr(k)
        loss = self.loss_fn(pred_velocity, target_velocity, k, snr)
        
        # Log
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        
        # Store for epoch end
        self.validation_step_outputs.append({'loss': loss})
        
        return {'loss': loss}
    
    def on_validation_epoch_end(self) -> None:
        """Aggregate validation metrics at epoch end."""
        if len(self.validation_step_outputs) > 0:
            avg_loss = torch.stack([x['loss'] for x in self.validation_step_outputs]).mean()
            self.log('val/loss_epoch', avg_loss)
            self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.
        
        Uses:
        - AdamW optimizer (good for transformers)
        - Cosine annealing scheduler with warmup
        - Only optimize DiT parameters (VAE and T5 frozen)
        
        Returns:
            Dictionary with optimizer and scheduler
        """
        # Only optimize DiT parameters
        # VAE and T5 are frozen!
        optimizer = AdamW(
            self.dit_adapter.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )
        
        # Cosine annealing scheduler
        # Total steps = num_epochs * steps_per_epoch
        # This will be configured by the trainer
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs * len(self.trainer.datamodule.train_dataloader()) if hasattr(self.trainer, 'datamodule') else 1000,
            eta_min=self.learning_rate * 0.1,  # 10% of initial LR
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            }
        }
