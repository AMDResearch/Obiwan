"""
Training Script for WAN DiT Model

Hydra-based training script with PyTorch Lightning integration.
Provides configuration management and distributed training support.

Phase 3 Implementation: Basic structure with placeholder training loop.
Full training implementation to be completed in future phases.

Usage:
    python kenobi/scripts/training/train_dit.py
    python kenobi/scripts/training/train_dit.py batch_size=4 num_epochs=200
    python kenobi/scripts/training/train_dit.py --config-name custom_config
"""

import os
import sys
from pathlib import Path

# Add project root (monorepo) to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import hydra
from omegaconf import DictConfig, OmegaConf
import logging

from kenobi.models.wan21.dit.lightning_module import WanDiTLightningModule
from kenobi.training.data.data_module import VideoDataModule
from kenobi.training.callbacks.ema_callback import EMACallback
from kenobi.training.callbacks.video_logger import VideoLoggerCallback

logger = logging.getLogger(__name__)


def setup_logging(log_dir: Path):
    """
    Setup logging configuration.
    
    Args:
        log_dir: Directory for log files
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )


def create_model(cfg: DictConfig) -> WanDiTLightningModule:
    """
    Create Lightning model from config.
    
    Args:
        cfg: Hydra config
    
    Returns:
        WanDiTLightningModule instance
    """
    logger.info("Creating DiT Lightning module")
    
    # Extract optimizer config
    lr = cfg.optimizer.lr
    weight_decay = cfg.optimizer.weight_decay
    
    # Extract EMA config
    use_ema = cfg.get('use_ema', True)
    ema_decay = cfg.get('ema_decay', 0.9999)
    
    # Create model
    model = WanDiTLightningModule(
        learning_rate=lr,
        weight_decay=weight_decay,
        use_ema=use_ema,
        ema_decay=ema_decay,
        warmup_steps=cfg.scheduler.warmup_steps,
    )
    
    logger.info(f"Created model with lr={lr}, weight_decay={weight_decay}")
    
    return model


def create_data_module(cfg: DictConfig) -> VideoDataModule:
    """
    Create data module from config.
    
    Args:
        cfg: Hydra config
    
    Returns:
        VideoDataModule instance
    """
    logger.info("Creating data module")
    
    data_module = VideoDataModule(
        data_path=cfg.get('data_path', None),
        batch_size=cfg.batch_size,
        num_workers=cfg.get('num_workers', 4),
        train_samples=cfg.get('train_samples', 1000),
        val_samples=cfg.get('val_samples', 100),
    )
    
    logger.info(f"Created data module with batch_size={cfg.batch_size}")
    
    return data_module


def create_callbacks(cfg: DictConfig) -> list:
    """
    Create training callbacks from config.
    
    Args:
        cfg: Hydra config
    
    Returns:
        List of callbacks
    """
    callbacks = []
    
    # Model checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.get('checkpoint_dir', 'checkpoints'),
        filename='dit-{epoch:02d}-{val_loss:.4f}',
        save_top_k=3,
        monitor='val_loss',
        mode='min',
        save_last=True,
        every_n_train_steps=cfg.get('checkpoint_every', 5000),
    )
    callbacks.append(checkpoint_callback)
    
    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks.append(lr_monitor)
    
    # EMA callback
    if cfg.get('use_ema', True):
        ema_callback = EMACallback(
            decay=cfg.get('ema_decay', 0.9999),
            update_every=1,
            use_ema_for_validation=True,
        )
        callbacks.append(ema_callback)
    
    # Video logger callback
    if cfg.get('log_videos', False):
        video_logger = VideoLoggerCallback(
            log_every_n_steps=cfg.get('save_samples_every', 5000),
            num_samples=4,
            save_dir='video_logs',
        )
        callbacks.append(video_logger)
    
    logger.info(f"Created {len(callbacks)} callbacks")
    
    return callbacks


def create_trainer(cfg: DictConfig, callbacks: list) -> pl.Trainer:
    """
    Create PyTorch Lightning trainer from config.
    
    Args:
        cfg: Hydra config
        callbacks: List of callbacks
    
    Returns:
        PyTorch Lightning Trainer
    """
    logger.info("Creating PyTorch Lightning trainer")
    
    # Setup logger
    tb_logger = TensorBoardLogger(
        save_dir='logs',
        name='dit_training',
    )
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=cfg.get('num_epochs', 100),
        max_steps=cfg.scheduler.get('total_steps', -1),
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=cfg.get('num_gpus', 1),
        strategy=cfg.get('strategy', 'auto'),
        precision=cfg.get('precision', '16-mixed'),
        gradient_clip_val=cfg.get('max_grad_norm', 1.0),
        accumulate_grad_batches=cfg.get('gradient_accumulation_steps', 1),
        log_every_n_steps=cfg.get('log_every', 100),
        val_check_interval=cfg.get('eval_every', 1000),
        callbacks=callbacks,
        logger=tb_logger,
        enable_progress_bar=True,
        enable_model_summary=True,
    )
    
    logger.info(f"Created trainer with {cfg.get('num_gpus', 1)} GPUs, precision={cfg.get('precision', '16-mixed')}")
    
    return trainer


@hydra.main(version_base="1.3", config_path="../../configs/training", config_name="dit_finetune")
def main(cfg: DictConfig):
    """
    Main training function.
    
    Args:
        cfg: Hydra configuration
    """
    # Print config
    logger.info("=" * 80)
    logger.info("Training Configuration:")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80)
    
    # Setup logging
    log_dir = Path('logs') / 'training'
    setup_logging(log_dir)
    
    # Set random seed for reproducibility
    if 'seed' in cfg:
        pl.seed_everything(cfg.seed, workers=True)
        logger.info(f"Set random seed: {cfg.seed}")
    
    # Create model
    model = create_model(cfg)
    
    # Create data module
    data_module = create_data_module(cfg)
    
    # Create callbacks
    callbacks = create_callbacks(cfg)
    
    # Create trainer
    trainer = create_trainer(cfg, callbacks)
    
    # Resume from checkpoint if specified
    ckpt_path = cfg.get('resume_from', None)
    if ckpt_path is not None:
        logger.info(f"Resuming from checkpoint: {ckpt_path}")
    
    # Start training
    logger.info("Starting training...")
    trainer.fit(model, data_module, ckpt_path=ckpt_path)
    
    logger.info("Training completed!")
    
    # Save final model
    final_model_path = Path(cfg.get('checkpoint_dir', 'checkpoints')) / 'final_model.ckpt'
    trainer.save_checkpoint(final_model_path)
    logger.info(f"Saved final model to {final_model_path}")


if __name__ == "__main__":
    main()
