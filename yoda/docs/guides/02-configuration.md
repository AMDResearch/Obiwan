# Guide 02: Configuration

This guide explains how Yoda’s config is structured and how to override it for your runs.

## Config layout

Training is driven by Hydra. App recipes live in per-family subdirectories under `yoda/config/`:

- **`yoda/config/wan21/train.yaml`** — Composes the WAN2.1 1.3B defaults and includes model, training, loss, and dataset.
- **`yoda/config/wan22/train.yaml`** — Composes the WAN2.2 TI2V-5B (LoRA) defaults.

Other top-level recipes:

- **`wan21/proof_run.yaml`** — Short WAN2.1 proof training (composes sibling `wan21/train.yaml` with tight step limits and validation hooks). Run: `python yoda/scripts/train_yoda.py --config-name=wan21/proof_run`. On a cluster: `hyperdrive run experiments/yoda/yoda_proof_training.yaml`.
- **`wan21/inference.yaml`**, **`wan21/inference_baseline.yaml`**, **`wan21/inference_parity.yaml`** — WAN2.1 T2V inference variants. Run: `python yoda/scripts/generate_yoda.py` (defaults to `wan21/inference`); choose another preset with `--config-name=wan21/inference_baseline`, etc. For quick smoke runs, override frames/steps directly (e.g. `inference.total_frames=10 inference.sampling_steps=5`) — the legacy `inference_fast.yaml` / `inference_baseline_fast.yaml` presets were removed.
- **`wan22/inference.yaml`**, **`wan22/inference_parity.yaml`** — WAN2.2 TI2V inference variants. Run: `python yoda/scripts/generate_yoda_wan22.py` (defaults to `wan22/inference`).

Typical structure of `wan21/train.yaml`:

```yaml
defaults:
  - /model: yoda_1.3b
  - /training: finetune_dfot
  - /loss: dfot_loss
  - /dataset: realestate10k_mini
  - _self_
```

The `/` prefix makes each default resolve from the config root (so the shared `model/`, `training/`, `loss/`, `dataset/` subgroups are picked up regardless of which subdirectory the recipe lives in).

So by default you get:

- **Model**: `yoda/config/model/yoda_1.3b.yaml` (DiT/VAE/T5 from kenobi, timesteps, noise schedule).
- **Training**: `yoda/config/training/finetune_dfot.yaml` (LR, batch size, epochs, EMA, checkpoint, wandb).
- **Loss**: `yoda/config/loss/dfot_loss.yaml` (flow loss, SNR weighting).
- **Dataset**: `yoda/config/dataset/realestate10k_mini.yaml` (num_frames, resolution, data_dir, local_data_dir, etc.).

## Overriding from the CLI

You can override any composed value with dot notation:

```bash
# Training
python yoda/scripts/train_yoda.py training.max_epochs=5 training.batch_size=2 training.learning_rate=1e-5

# Dataset
python yoda/scripts/train_yoda.py dataset.num_frames=16 dataset.resolution=256

# Data source: local directory (or set env REALESTATE10K_LOCAL_DIR)
python yoda/scripts/train_yoda.py dataset.local_data_dir=/path/to/mp4s

# Model / loss
python yoda/scripts/train_yoda.py model.timesteps=1000 loss.snr_weighting=min_snr
```

## Important keys

- **Model**: `model.dit.checkpoint_dir` is usually set by the script from the download path; `model.timesteps`, `model.noise_schedule` affect diffusion.
- **Training**: `training.batch_size`, `training.max_epochs`, `training.learning_rate`, `training.checkpoint_dir`, `training.wandb.project`.
- **Dataset**: `dataset.num_frames`, `dataset.resolution`, `dataset.data_dir` (cache for HF), `dataset.local_data_dir` (local videos).
- **Loss**: `loss.snr_weighting` (e.g. `min_snr`), `loss.min_snr_gamma` (if applicable).

## Switching configs

To use a different preset (e.g. another training or dataset config), add it under `yoda/config/` and then:

```bash
python yoda/scripts/train_yoda.py training=my_preset dataset=my_dataset
```

(assuming `my_preset.yaml` and `my_dataset.yaml` exist in the corresponding config subdirs.)

## Next

- **Guide 03** — Custom dataset and data dir / env.
- **Guide 04** — Multi-GPU and long runs.
- **Guide 05** — Extending the design (and [DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md)).
