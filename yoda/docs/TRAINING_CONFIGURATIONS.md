# Yoda Training Configurations by AMD Instinct GPU Class

**Date:** 2026-03-11
**Dataset:** RealEstate10K Mini (500 videos, 256x256, 32 frames)
**Model:** WAN2.1 DiT 1.3B (1.4B trainable DiT + 126M frozen VAE)

## Scope and Partition Names

This document is keyed on GPU class (MI210, MI250X, MI300X, MI325X), not on any
particular site's queue layout. SLURM partition names, node counts, and time
limits differ from cluster to cluster, so the experiment YAMLs in this repository
do not name a cluster: pick the section matching the hardware you have, then set
`resources.partition` (and `cluster`) to whatever your site calls the relevant
queue. See `experiments/README.md` for the experiment YAML schema and
`hyperdrive/docs/clusters.md` for defining a cluster profile.

## Proof Run Baseline

The proof-of-concept training run established key baselines:

- **Memory:** fits a 64 GB device at batch_size=1 (see the estimate below)
- **Convergence signal:** Val loss dropped 53% in 120 steps (16.48 → 7.69 over 2 epochs × 60 batches)
- **Train loss (end of run):** 8.808 epoch-level, 6.370 step-level

The model learns rapidly on this small dataset, confirming the diffusion forcing
fine-tuning pipeline is functional.

## Training Scale Reasoning

### Target: Effective Optimizer Updates

For fine-tuning a 1.4B-param DiT on 500 videos, a reasonable convergence target
is **~2000-5000 effective optimizer updates**.

The relationship:

```
effective_updates_per_epoch = (steps_per_epoch_per_gpu) / grad_accum
steps_per_epoch_per_gpu = dataset_size / (num_gpus * batch_size_per_gpu)
total_updates = effective_updates_per_epoch * epochs
```

With 500 videos, batch_size=1, single GPU, no accumulation: 500 updates/epoch.
Scale accordingly with multi-GPU and gradient accumulation.

### Learning Rate Scaling

Base learning rate: **1e-5** (for effective batch size 8).

When increasing effective batch size, apply linear scaling:
- Effective batch 8 → lr = 1e-5
- Effective batch 16 → lr = 1.5e-5
- Effective batch 32 → lr = 2e-5
- Effective batch 48 → lr = 3e-5

### Memory Footprint Estimate

At BF16 with batch_size=1, 32 frames, 256x256:
- Model weights: ~3 GB
- Optimizer states (AdamW): ~12 GB
- Gradients: ~3 GB
- Activations + workspace: ~34 GB
- **Total: ~52 GB**

Batch size scales activations roughly linearly:
- batch_size=2: ~86 GB
- batch_size=4: ~154 GB
- batch_size=6: ~222 GB

## GPU Specifications

| GPU class | HBM per device | BF16 TFLOPS (approx) |
|-----------|----------------|----------------------|
| MI210     | 64 GB          | ~181                 |
| MI250X    | 64 GB per GCD  | ~191 per GCD         |
| MI300X    | 192 GB         | ~1307                |
| MI325X    | 256 GB         | ~1300                |

Devices per node varies by system; the configurations below assume the common
4-device (MI210) and 8-device (MI250X, MI300X, MI325X) layouts, plus single-device MI300X.

### MI250X Note

Each MI250X card has 2 Graphics Compute Dies (GCDs), each appearing as a separate
64GB "GPU" to the system and to PyTorch. So an 8-device MI250X allocation is
4 physical cards × 2 GCDs. Memory per GCD is the same as MI210 (64GB), and peak
compute per GCD is about the same as one MI210.

## Recommended Training Configurations

### MI210, 4 devices

The workhorse configuration and the one proven in the proof run. MI210 nodes are
usually the easiest allocation to get, which makes this the default choice.

| Setting           | Value       | Rationale                                          |
|-------------------|-------------|---------------------------------------------------|
| Partition         | MI210 queue | Set `resources.partition` to your site's name for it |
| GPUs              | 4 (DDP)     | Use the full node                                  |
| batch_size/GPU    | 1           | 52GB/64GB leaves no room for larger                |
| grad_accum        | 2           | Effective batch = 4 × 2 = **8**                    |
| Epochs            | **40-50**   | ~2500-3125 effective updates                       |
| lr                | 1e-5        | Fine-tuning rate, matched to eff_batch=8           |
| Time estimate     | ~2-3 hours  | Planning band; 125 steps/GPU/epoch               |
| Wall time request | `04:00:00`  | Buffer for model loading + checkpointing           |
| CPUs per task     | 8           | 128 cores / 4 GPUs, ample for dataloader workers   |

**Effective updates calculation:**
- 500 videos / 4 GPUs = 125 steps per GPU per epoch
- 125 / 2 (grad_accum) = 62.5 optimizer updates per epoch
- 50 epochs × 62.5 = **3125 updates**

### MI250X, 8 devices

Same memory and roughly the same compute per GCD as an MI210, but twice as many devices,
which halves wall time.

| Setting           | Value        | Rationale                                          |
|-------------------|--------------|---------------------------------------------------|
| Partition         | MI250X queue | Set `resources.partition` to your site's name for it |
| GPUs              | 8 (DDP)      | Full node, 8 GCDs                                  |
| batch_size/GPU    | 1            | 64GB per GCD, same constraint as MI210             |
| grad_accum        | 1            | Effective batch = 8 × 1 = **8**                    |
| Epochs            | **40-50**    | ~2500-3125 effective updates                       |
| lr                | 1e-5         | Same effective batch size as the MI210 config      |
| Time estimate     | ~1-1.5 hrs   | 62.5 steps/GPU/epoch, half the MI210 config's      |
| Wall time request | `02:00:00`   |                                                    |
| CPUs per task     | 16           | 128 cores / 8 GCDs                                 |

**Effective updates calculation:**
- 500 / 8 = 62.5 steps per GPU per epoch
- 62.5 / 1 = 62.5 optimizer updates per epoch
- 50 epochs × 62.5 = **3125 updates**

### MI300X, 1 device

192GB HBM3 allows significantly larger batch size. No DDP overhead.

| Setting           | Value        | Rationale                                          |
|-------------------|--------------|---------------------------------------------------|
| Partition         | MI300X queue | A single-device queue if your site offers one      |
| GPUs              | 1            | Single-GPU allocation                              |
| batch_size/GPU    | **4**        | ~154GB fits in 192GB with headroom                 |
| grad_accum        | 2            | Effective batch = 4 × 2 = **8**                    |
| Epochs            | **30-40**    | 125 updates/epoch → 3750-5000 updates              |
| lr                | 1e-5         |                                                    |
| Time estimate     | ~2-3 hours   | Larger batch but faster compute                    |
| Wall time request | `04:00:00`   |                                                    |
| CPUs per task     | 16           |                                                    |

**Effective updates calculation:**
- 500 / (1 × 4) = 125 steps per epoch
- 125 / 2 = 62.5 optimizer updates per epoch
- 40 epochs × 62.5 = **2500 updates**

### MI300X, 8 devices

8 GPUs each with 192GB. The fastest training option, and usually the most
contended hardware.

| Setting           | Value        | Rationale                                          |
|-------------------|--------------|---------------------------------------------------|
| Partition         | MI300X queue | Set `resources.partition` to your site's name for it |
| GPUs              | 8 (DDP)      | Full node                                          |
| batch_size/GPU    | **4**        | 192GB per GPU                                      |
| grad_accum        | 1            | Effective batch = 8 × 4 = **32**                   |
| Epochs            | **50-80**    | ~15.6 updates/epoch → 780-1250 updates             |
| lr                | **2e-5**     | Linear scaling: 2x for 4x larger effective batch   |
| Time estimate     | ~1-2 hours   | Very fast per step                                 |
| Wall time request | `04:00:00`   |                                                    |
| CPUs per task     | 24           | 192 cores / 8 GPUs                                 |

**Effective updates calculation:**
- 500 / (8 × 4) = 15.6 steps per GPU per epoch
- 15.6 / 1 = 15.6 optimizer updates per epoch
- 80 epochs × 15.6 = **1250 updates**

Note: fewer total updates due to large effective batch size. The larger batch
provides more stable gradients, partially compensating. Consider increasing
epochs to 100+ if loss hasn't plateaued.

### MI325X, 8 devices

256GB HBM3e per GPU. The most capable single node of the four classes here.

| Setting           | Value        | Rationale                                          |
|-------------------|--------------|---------------------------------------------------|
| Partition         | MI325X queue | Set `resources.partition` to your site's name for it |
| GPUs              | 8 (DDP)      | Full node                                          |
| batch_size/GPU    | **6**        | ~222GB fits within 256GB                           |
| grad_accum        | 1            | Effective batch = 8 × 6 = **48**                   |
| Epochs            | **60-100**   | ~10.4 updates/epoch → 625-1040 updates             |
| lr                | **3e-5**     | Linear scaling for larger effective batch          |
| Time estimate     | ~1-2 hours   | Fastest throughput                                 |
| Wall time request | `04:00:00`   |                                                    |
| CPUs per task     | 32           | 256 cores / 8 GPUs                                 |

**Effective updates calculation:**
- 500 / (8 × 6) = 10.4 steps per GPU per epoch
- 10.4 / 1 = 10.4 optimizer updates per epoch
- 100 epochs × 10.4 = **1040 updates**

Note: with such large effective batch, consider lowering grad_accum or running
more epochs. Watch for loss plateau. Alternatively reduce batch to 4 for
effective batch 32 (matching the 8-device MI300X config).

## Sweet Spot Recommendation

For the RealEstate10K mini dataset, the **best bang-for-buck** options are:

1. **MI210, 4 devices** — Widely deployed and usually easy to schedule, proven in
   the proof run. 4 GPUs, batch_size=1, grad_accum=2, 50 epochs (~3 hours).

2. **MI250X, 8 devices** — Same effective config but half the wall time.
   8 GCDs, batch_size=1, grad_accum=1, 50 epochs (~1.5 hours).

3. **MI300X, 1 device** — Simplest setup (single GPU, no DDP overhead), larger batch.
   1 GPU, batch_size=4, grad_accum=2, 40 epochs (~2-3 hours).

If your site provides a short-time-limit development queue, use it for smoke
tests only: model loading alone eats a large fraction of a 30-minute limit.

## Common Settings (All Configurations)

```yaml
# Optimizer
lr: <see per-config table>
weight_decay: 0.01
betas: [0.9, 0.999]

# Mixed precision
precision: "bf16"

# Gradient clipping
gradient_clip_val: 1.0

# Validation
val_check_interval: 500   # steps between validation
log_every_n_steps: 10

# Checkpointing
checkpoint:
  save_top_k: 3
  monitor: "val/loss"
  mode: "min"
  save_last: true
  every_n_epochs: 5

# EMA
ema:
  enabled: true
  decay: 0.9999
  update_every: 10

# Dataset
dataset: realestate10k_mini
num_frames: 32
resolution: 256

# Random seed
seed: 42
```

## Environment Variables

All configurations require:

```bash
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

## Related Files

- Training script: `yoda/scripts/train_yoda.py`
- Proof run config: `yoda/config/wan21/proof_run.yaml`
- Training config: `yoda/config/training/finetune_dfot.yaml`
- Dataset config: `yoda/config/dataset/realestate10k_mini.yaml`
- Main training config: `yoda/config/wan21/train.yaml`
- Proof run metrics: `outputs/proof_run/proof_run_metrics.json`
- Cluster submission: `hyperdrive run experiments/yoda/yoda_proof_training.yaml`
