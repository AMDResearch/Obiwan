#!/usr/bin/env python3
"""
Train Yoda: History-Guided Diffusion Forcing for WAN2.1

Single entry point for proof and at-scale training. All settings come from
Hydra config (yoda/config/); no environment variables. Use --config-name to
choose config (e.g. train, proof_run) and override via Hydra CLI.

Usage (from obiwan repo root):
    # Default config (train.yaml)
    python yoda/scripts/train_yoda.py

    # Proof run (short run, metrics + loss check)
    python yoda/scripts/train_yoda.py --config-name=wan21/proof_run

    # Override any value
    python yoda/scripts/train_yoda.py training.max_epochs=20 trainer.limit_train_batches=100
    python yoda/scripts/train_yoda.py --config-name=wan21/proof_run training.max_epochs=5

    # Multi-GPU
    python yoda/scripts/train_yoda.py trainer.devices=4 trainer.strategy=ddp
"""

import json
import os
import sys
from pathlib import Path
from typing import Tuple

# Repo root on path
OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(OBIWAN_ROOT) not in sys.path:
    sys.path.insert(0, str(OBIWAN_ROOT))

# Hydra search path for kenobi configs (must run before Hydra loads config)
from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaSearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(provider="yoda-plugin", path=f"file://{kenobi_config_dir}")


Plugins.instance().register(YodaSearchPathPlugin)

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger

from yoda.models.wan21.lightning_module import YodaLightningModule
from yoda.data.realestate10k_mini import YodaDataModule

# Absolute config path so it works from any cwd
YODA_CONFIG_DIR = str((Path(__file__).resolve().parent.parent / "config"))


class TrainingMetricsCallback(Callback):
    """Writes epoch train/val loss to a JSON file (for proof-run validation)."""

    def __init__(self, output_dir: str, metrics_path: str):
        self.output_dir = Path(output_dir)
        self.metrics_path = Path(metrics_path)
        self.epochs = []

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        metrics = trainer.logged_metrics
        train_loss = metrics.get("train/loss")
        val_loss = metrics.get("val/loss_epoch") or metrics.get("val/loss")
        epoch = trainer.current_epoch
        self.epochs.append({
            "epoch": epoch,
            "train_loss": float(train_loss) if train_loss is not None else None,
            "val_loss": float(val_loss) if val_loss is not None else None,
        })
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(json.dumps({"epochs": self.epochs}, indent=2))


def check_loss_decreased(metrics_path: Path) -> Tuple[bool, str]:
    """Return (success, message). Success if train or val loss decreased over epochs."""
    if not metrics_path.exists():
        return False, "No metrics file found."
    data = json.loads(metrics_path.read_text())
    epochs = data.get("epochs", [])
    if len(epochs) < 2:
        return False, "Need at least 2 epochs to check decrease; run completed with 1 epoch."
    first, last = epochs[0], epochs[-1]
    train_first, train_last = first.get("train_loss"), last.get("train_loss")
    val_first, val_last = first.get("val_loss"), last.get("val_loss")
    train_ok = (
        train_first is not None
        and train_last is not None
        and train_last < train_first
    )
    val_ok = (
        val_first is not None
        and val_last is not None
        and val_last < val_first
    )
    if train_ok or val_ok:
        msg = []
        if train_ok:
            msg.append(f"train loss {train_first:.4f} -> {train_last:.4f}")
        if val_ok:
            msg.append(f"val loss {val_first:.4f} -> {val_last:.4f}")
        return True, "; ".join(msg)
    return (
        False,
        f"Loss did not decrease (train: {train_first} -> {train_last}, val: {val_first} -> {val_last}).",
    )


@hydra.main(version_base=None, config_path=YODA_CONFIG_DIR, config_name="wan21/train")
def main(cfg: DictConfig) -> None:
    # Resolve run_proof_validation (default False for backward compatibility)
    run_proof_validation = OmegaConf.select(cfg, "run_proof_validation", default=False)

    print("=" * 80)
    print("YODA: History-Guided Diffusion Forcing for WAN2.1")
    print("=" * 80)
    if run_proof_validation:
        print("Proof-run mode: metrics will be written and loss decrease checked.")
    print()
    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    print()

    pl.seed_everything(cfg.seed, workers=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    # Data
    datamodule = YodaDataModule(
        num_frames=cfg.dataset.num_frames,
        resolution=cfg.dataset.resolution,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        cache_dir=cfg.dataset.data_dir,
        local_data_dir=OmegaConf.select(cfg, "dataset.local_data_dir"),
    )

    # Model
    model = YodaLightningModule(cfg)
    print()
    print("Model Architecture:")
    print(f"  VAE: {cfg.model.vae_model_id} (frozen)")
    print(f"  DiT: {cfg.model.model_id} (trainable)")
    print(f"  Text Encoder: {cfg.model.text_encoder_id} (frozen)")
    print(f"  Timesteps: {cfg.model.timesteps}")
    print()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=cfg.checkpoint_dir,
            filename="yoda-{epoch:02d}-{val_loss:.4f}",
            monitor=cfg.training.checkpoint.monitor,
            mode=cfg.training.checkpoint.mode,
            save_top_k=cfg.training.checkpoint.save_top_k,
            save_last=cfg.training.checkpoint.save_last,
            every_n_epochs=cfg.training.checkpoint.every_n_epochs,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    if run_proof_validation:
        metrics_path = Path(cfg.output_dir) / "proof_run_metrics.json"
        callbacks.append(TrainingMetricsCallback(cfg.output_dir, str(metrics_path)))

    # Loggers
    loggers = []
    if cfg.training.use_wandb:
        loggers.append(
            WandbLogger(
                project=cfg.training.wandb.project,
                name=cfg.training.wandb.name,
                save_dir=cfg.log_dir,
                log_model=cfg.training.wandb.log_model,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )
    loggers.append(TensorBoardLogger(save_dir=cfg.log_dir, name="yoda"))

    # Trainer
    trainer = pl.Trainer(
        **OmegaConf.to_container(cfg.trainer, resolve=True),
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=cfg.output_dir,
    )

    print("=" * 80)
    print("Starting training...")
    print("=" * 80)
    print(f"  Output dir:    {cfg.output_dir}")
    print(f"  Max epochs:    {cfg.training.max_epochs}")
    print(f"  Accelerator:   {cfg.trainer.get('accelerator', 'gpu')}")
    print("=" * 80)
    print()

    trainer.fit(model, datamodule=datamodule)

    print()
    print("=" * 80)
    print("Training completed!")
    print("=" * 80)
    print(f"Outputs: {cfg.output_dir}")
    print(f"Checkpoints: {cfg.checkpoint_dir}")
    print(f"Logs: {cfg.log_dir}")
    print()

    # Proof-run validation: check loss decreased and exit with 0/1
    if run_proof_validation:
        metrics_path = Path(cfg.output_dir) / "proof_run_metrics.json"
        success, message = check_loss_decreased(metrics_path)
        print("=" * 60)
        if success:
            print("PROOF RUN: SUCCESS — Loss decreased; fine-tuning is working.")
            print("  ", message)
        else:
            print("PROOF RUN: Check results.")
            print("  ", message)
        print("=" * 60)
        print(f"  Metrics: {metrics_path}")
        print(f"  View:    tensorboard --logdir {cfg.log_dir}")
        print()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
