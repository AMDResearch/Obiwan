# Guide 01: Quickstart — Run Your First Yoda Training

This guide gets you from zero to a single training run with minimal setup.

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended)
- Obiwan repo cloned and dependencies installed (see repo root README / `setenv.sh`)

## One command

From the **obiwan repository root**:

```bash
# Optional: activate env and set paths (if your project uses setenv.sh)
# source setenv.sh

python yoda/scripts/train_yoda.py
```

This uses the default Hydra config: WAN2.1 1.3B, RealEstate10K mini dataset, diffusion-forcing (flow) loss, and the settings in `yoda/config/wan21/train.yaml` (and its included `model/`, `training/`, `loss/`, `dataset/` subgroup configs).

## What happens

1. **Config**: Hydra composes `wan21/train.yaml` with model, training, loss, and dataset configs.
2. **Checkpoints**: Kenobi model checkpoints (VAE, T5, DiT) are downloaded if not present.
3. **Data**: The script tries, in order:
   - Local videos: `dataset.local_data_dir` or env `REALESTATE10K_LOCAL_DIR` (directory of `.mp4` files).
   - HuggingFace: dataset `tobiaslee/realestate10k_mini` (requires `datasets` and, for raw video bytes, `av` or `decord`).
4. **Training**: PyTorch Lightning runs the configured number of epochs; DiT is trained with per-frame diffusion forcing; VAE and T5 stay frozen.
5. **Outputs**: Checkpoints and logs go to the paths set in the config (e.g. `training.checkpoint_dir`, W&B / TensorBoard).

## Override one thing

Examples (from repo root):

```bash
# Shorter run
python yoda/scripts/train_yoda.py training.max_epochs=2

# Smaller batch (if OOM)
python yoda/scripts/train_yoda.py training.batch_size=1

# Use a local video directory (no HF)
export REALESTATE10K_LOCAL_DIR=/path/to/mp4s
python yoda/scripts/train_yoda.py
```

## Next

- **Guide 02** — Understand and override the full configuration.
- **Guide 03** — Use or add a custom dataset.
- **Guide 04** — Multi-GPU, long runs, checkpointing.
- **Guide 05** — Extend the diffusion-forcing implementation (see also [DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md)).
