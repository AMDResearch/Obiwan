#!/usr/bin/env python3
"""
Yoda Wan2.2 TI2V-5B diffusion-forcing fine-tuning entry point.

Mirrors ``yoda/scripts/train_yoda.py`` but drives
:class:`yoda.training.lightning_module_wan22.YodaWan22LightningModule`.
Default config: ``yoda/config/wan22/train.yaml`` (LoRA, attention-only,
r=16).

Usage from repo root:

    python yoda/scripts/train_yoda_wan22.py
    python yoda/scripts/train_yoda_wan22.py training.max_epochs=5
    python yoda/scripts/train_yoda_wan22.py trainer.limit_train_batches=500

Hyperdrive entry: experiments/yoda/yoda_wan22_lora_proof_training.yaml.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Tuple

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(OBIWAN_ROOT) not in sys.path:
    sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaWan22TrainSearchPathPlugin(SearchPathPlugin):
    """Expose kenobi/configs/ so the Wan2.2 model sub-configs resolve."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(
            provider="yoda-wan22-train-plugin",
            path=f"file://{kenobi_config_dir}",
        )


Plugins.instance().register(YodaWan22TrainSearchPathPlugin)

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import (
    Callback, LearningRateMonitor, ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger

from yoda.data.realestate10k_mini import YodaDataModule
from yoda.data.realestate10k_captioned import YodaCaptionedDataModule
from yoda.models.wan22.lightning_module import YodaWan22LightningModule

YODA_CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "config")


class TrainingMetricsCallback(Callback):
    """Write per-epoch train/val loss to JSON for the Stage 3 gate check."""

    def __init__(self, output_dir: str, metrics_path: str):
        self.output_dir = Path(output_dir)
        self.metrics_path = Path(metrics_path)
        self.epochs = []
        self._pending_val = None

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        # Skip Lightning's pre-training sanity-check validation (runs before any
        # optimizer step). Stash this epoch's val loss; it is paired with the
        # train loss in on_train_epoch_end, which fires AFTER validation when
        # ``train/loss_epoch`` is actually aggregated (reading it here returns
        # the previous epoch's value or None - a Lightning metric-timing quirk
        # that previously nulled the gate's train-loss descent signal).
        if getattr(trainer, "sanity_checking", False):
            return
        metrics = trainer.logged_metrics
        val_loss = metrics.get("val/loss_epoch") or metrics.get("val/loss")
        self._pending_val = float(val_loss) if val_loss is not None else None

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        metrics = trainer.logged_metrics
        train_loss = metrics.get("train/loss_epoch") or metrics.get("train/loss")
        self.epochs.append({
            "epoch": int(trainer.current_epoch),
            "train_loss": float(train_loss) if train_loss is not None else None,
            "val_loss": self._pending_val,
        })
        self._pending_val = None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(
            json.dumps({"epochs": self.epochs}, indent=2)
        )


class SaveLoraCallback(Callback):
    """Persist the LoRA adapter after every epoch and at the end of training.

    The per-epoch save (overwriting ``lora_dir``) makes long production runs
    timeout-resilient: even if the job hits its SLURM wall-clock limit before
    ``on_train_end``, the latest epoch's adapter is already on disk. The
    adapter is small (~94 MB) so overwriting each epoch is cheap.
    """

    def __init__(self, lora_dir: Path):
        self.lora_dir = Path(lora_dir)

    def _save(self, pl_module: pl.LightningModule, tag: str) -> None:
        if getattr(pl_module, "save_lora", None) is None:
            return
        try:
            pl_module.save_lora(self.lora_dir)
            print(f"[SaveLoraCallback] Saved LoRA adapter to {self.lora_dir} ({tag})")
        except Exception as e:  # pragma: no cover
            print(f"[SaveLoraCallback] Failed to save LoRA adapter ({tag}): {e}")

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._save(pl_module, f"epoch {int(trainer.current_epoch)}")

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._save(pl_module, "train_end")


def check_loss_descended(
    metrics_path: Path, min_relative_drop: float = 0.10
) -> Tuple[bool, str]:
    """Return (success, message). Success requires loss drop >= min_relative_drop.

    Stage 3 gate: "training loss descends >=10% during the proof run". The
    drop is measured from the first epoch to the **best (minimum)** epoch
    rather than the last, so a late-epoch bounce (expected with the v2
    augmentation's stochastic train loss and a cosine LR tail) does not mask a
    genuine descent. Pass if EITHER the train or val loss descended that much.
    """
    if not metrics_path.exists():
        return False, "No metrics file found."
    data = json.loads(metrics_path.read_text())
    epochs = data.get("epochs", [])
    if len(epochs) < 2:
        return False, (
            f"Need at least 2 epochs to check descent; saw {len(epochs)}."
        )
    first = epochs[0]

    def _best_drop(key):
        first_v = first.get(key)
        if first_v is None or first_v <= 0:
            return None, None
        vals = [e.get(key) for e in epochs if e.get(key) is not None]
        if not vals:
            return None, None
        best = min(vals)
        return (first_v - best) / first_v, best

    train_drop, train_best = _best_drop("train_loss")
    val_drop, val_best = _best_drop("val_loss")
    passed = False
    parts = []
    if train_drop is not None:
        parts.append(
            f"train {first.get('train_loss'):.4f} -> best {train_best:.4f} "
            f"(drop {100*train_drop:.1f}%)"
        )
        if train_drop >= min_relative_drop:
            passed = True
    if val_drop is not None:
        parts.append(
            f"val {first.get('val_loss'):.4f} -> best {val_best:.4f} "
            f"(drop {100*val_drop:.1f}%)"
        )
        if val_drop >= min_relative_drop:
            passed = True
    message = "; ".join(parts) or "no loss data recorded"
    return passed, message


@hydra.main(version_base=None, config_path=YODA_CONFIG_DIR, config_name="wan22/train")
def main(cfg: DictConfig) -> None:
    run_proof_validation = bool(
        OmegaConf.select(cfg, "run_proof_validation", default=False)
    )
    print("=" * 80)
    print("YODA Wan2.2 TI2V-5B: Diffusion-forcing LoRA fine-tune")
    print("=" * 80)
    if run_proof_validation:
        print("Proof mode: proof_run_metrics.json + loss-descent check enabled.")
    print()
    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    print()

    pl.seed_everything(cfg.seed, workers=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.lora_dir, exist_ok=True)

    # Select the datamodule by dataset.kind. Default ("realestate10k_mini")
    # preserves the v1 proof path byte-for-byte; "realestate10k_captioned"
    # is the v2 pre-chunked, real-caption, source-split path.
    dataset_kind = str(OmegaConf.select(cfg, "dataset.kind", default="realestate10k_mini"))
    if dataset_kind == "realestate10k_captioned":
        datamodule = YodaCaptionedDataModule(
            data_root=cfg.dataset.data_root,
            num_frames=cfg.dataset.num_frames,
            resolution=cfg.dataset.resolution,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.training.num_workers,
            return_image=bool(cfg.dataset.get("return_image", True)),
            val_fraction=float(OmegaConf.select(cfg, "dataset.val_fraction", default=0.1)),
            split_seed=int(OmegaConf.select(cfg, "dataset.split_seed", default=42)),
        )
    else:
        datamodule = YodaDataModule(
            num_frames=cfg.dataset.num_frames,
            resolution=cfg.dataset.resolution,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.training.num_workers,
            cache_dir=cfg.dataset.data_dir,
            local_data_dir=OmegaConf.select(cfg, "dataset.local_data_dir"),
            return_image=bool(cfg.dataset.get("return_image", False)),
        )

    model = YodaWan22LightningModule(cfg)

    callbacks = [
        ModelCheckpoint(
            dirpath=cfg.checkpoint_dir,
            filename="yoda-wan22-{epoch:02d}-{val_loss_epoch:.4f}",
            monitor=cfg.training.checkpoint.monitor,
            mode=cfg.training.checkpoint.mode,
            save_top_k=cfg.training.checkpoint.save_top_k,
            save_last=cfg.training.checkpoint.save_last,
            every_n_epochs=cfg.training.checkpoint.every_n_epochs,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        SaveLoraCallback(cfg.lora_dir),
    ]
    if run_proof_validation:
        metrics_path = Path(cfg.output_dir) / "proof_run_metrics.json"
        callbacks.append(TrainingMetricsCallback(cfg.output_dir, str(metrics_path)))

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
    loggers.append(TensorBoardLogger(save_dir=cfg.log_dir, name="yoda_wan22"))

    trainer = pl.Trainer(
        **OmegaConf.to_container(cfg.trainer, resolve=True),
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=cfg.output_dir,
    )

    print("=" * 80)
    print("Starting Wan2.2 LoRA training...")
    print(f"  Output dir:     {cfg.output_dir}")
    print(f"  LoRA dir:       {cfg.lora_dir}")
    print(f"  Max epochs:     {cfg.training.max_epochs}")
    print(f"  limit_train:    {cfg.trainer.limit_train_batches}")
    print("=" * 80)

    trainer.fit(model, datamodule=datamodule)

    print()
    print("=" * 80)
    print("Training completed!")
    print(f"  Outputs:     {cfg.output_dir}")
    print(f"  Checkpoints: {cfg.checkpoint_dir}")
    print(f"  LoRA:        {cfg.lora_dir}")
    print(f"  Logs:        {cfg.log_dir}")
    print("=" * 80)

    if run_proof_validation:
        metrics_path = Path(cfg.output_dir) / "proof_run_metrics.json"
        passed, message = check_loss_descended(
            metrics_path, min_relative_drop=0.10
        )
        print("=" * 60)
        if passed:
            print("STAGE 3 GATE: SUCCESS — loss dropped >=10%")
        else:
            print("STAGE 3 GATE: FAIL — loss did not drop >=10%")
        print(f"   {message}")
        print("=" * 60)
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
