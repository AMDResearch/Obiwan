# Fine-Tuning Pipeline Audit: WAN2.1 1.3B (Yoda)

**Date**: 2025-02  
**Scope**: `obiwan/yoda/` fine-tuning for WAN2.1 1.3B with diffusion forcing (flow matching).  
**Goal**: Ensure all components are fully implemented with no stubs or undocumented assumptions.

---

## 1. Executive Summary

| Area | Status | Notes |
|------|--------|--------|
| Training script | ✅ Complete | Hydra, Lightning, callbacks, W&B/TensorBoard |
| Config composition | ✅ Complete | model / training / loss / dataset |
| Lightning module | ✅ Fixed | Now uses DF backbone (per-frame k) |
| DiT adapter & DF backbone | ✅ Complete | WanDiTBackboneDF, flow loss, SNR weighting |
| Loss (flow + SNR) | ✅ Complete | DiffusionLoss, min_snr gamma |
| Dataset (RealEstate10K mini) | ⚠️ Parameterized | Local path configurable; HF "frames" required |
| Scheduler | ✅ Safe | Fallback when datamodule not set |
| Inference | ✅ Complete | YodaT2V pipeline with Euler + UniPC samplers, history guidance, streaming |

**Critical fix applied**: The training pipeline previously used the standard DiT backbone (single timestep per sample). It now builds `WanDiTBackboneDF` from the loaded backbone and uses it in `WanDiTDiffusionForcingAdapter`, so per-frame noise levels `k` are correctly applied during training.

---

## 2. Component Checklist

### 2.1 Training Entrypoint

- **Script**: `yoda/scripts/train_yoda.py`
- **Status**: Complete
- **Details**: Hydra composition, downloads checkpoints, builds `YodaDataModule` and `YodaLightningModule`, Trainer with checkpoint and LR callbacks, W&B and TensorBoard loggers. No stubs.

### 2.2 Configuration

- **Root**: `yoda/config/wan21/train.yaml` composes model, training, loss, dataset.
- **Model**: `yoda/config/model/yoda_1.3b.yaml` → kenobi DiT/VAE/T5, checkpoint resolution.
- **Training**: `yoda/config/training/finetune_dfot.yaml` (LR, batch, EMA, checkpoint, wandb).
- **Loss**: `yoda/config/loss/dfot_loss.yaml`.
- **Dataset**: `yoda/config/dataset/realestate10k_mini.yaml` (num_frames, resolution, data_dir, optional local_data_dir).
- **Status**: Complete; dataset path is config/env-driven (see 2.6).

### 2.3 Lightning Module

- **File**: `yoda/training/lightning_module.py`
- **Status**: Complete (after fix)
- **Details**:
  - Loads VAE and T5 (frozen) from kenobi.
  - **DiT**: Loads via `WanDiTModel.from_config`, then builds **WanDiTBackboneDF** from the backbone (same pattern as `WanDiTDiffusionForcingAdapter.from_pretrained`), loads state into DF backbone, and wraps it in `WanDiTDiffusionForcingAdapter`. Training therefore uses per-frame timestep conditioning.
  - Training step: encode video → encode text → sample per-frame `k` → `q_sample` → DiT forward → flow (velocity) loss with SNR weighting.
  - Validation: same loss on val data (no generation).
  - `configure_optimizers`: AdamW on DiT adapter; CosineAnnealingLR with fallback when datamodule not yet available.

### 2.4 DiT Adapter and DF Backbone

- **Adapter**: `yoda/models/wan_dit_dfot.py`
- **DF Backbone**: `yoda/models/wan_dit_backbone_df.py`
- **Status**: Complete
- **Details**: Adapter holds `WanDiTBackboneDF` (or standard backbone for inference-only). Forward: `z`/`text_embeds` as lists, `k` as `[B, T_latent]`, backbone called with `(x_list, t, context_list, seq_len)`. Flow matching and `q_sample` implemented.

### 2.5 Loss

- **File**: `yoda/training/losses.py`
- **Status**: Complete
- **Details**: Flow target `v = noise - z0`; SNR weighting (uniform / snr / min_snr). No stubs.

### 2.6 Dataset and DataModule

- **File**: `yoda/data/realestate10k_mini.py`
- **Status**: Parameterized and documented
- **Details**:
  - **Local path**: No longer hardcoded only. Optional `local_data_dir` argument; if not provided, `REALESTATE10K_LOCAL_DIR` env var is used. This allows config or env to override.
  - **HuggingFace**: When using HF, the dataset must provide decoded **frames** (key `'frames'`). If only `'video'` (bytes) is present, `_decode_video` is used; a best-effort implementation uses `av` or `decord` if available, otherwise raises a clear error pointing to using a dataset with `'frames'` or installing a decoder.
  - Train/val both use the same split (documented as PoC); for production, a dedicated val split is recommended.

### 2.7 Diffusion and Schedules

- **Files**: `yoda/models/diffusion.py`, schedule_type in config
- **Status**: Complete
- **Details**: NoiseSchedule (linear/cosine), ForwardDiffusion (flow), used by adapter and Lightning module.

### 2.8 History Guidance (Inference)

- **File**: `yoda/models/history_guidance.py`
- **Status**: Complete
- **Details**: HistoryGuidanceManager, Vanilla/Fractional/Temporal variants. `__exit__` uses `pass` (no-op), which is intentional for context manager cleanup.

### 2.9 Inference Entrypoint

- **Script**: `yoda/scripts/generate_yoda.py`
- **Pipeline**: `yoda/models/pipeline.py` (`YodaT2V`)
- **Status**: Complete
- **Details**: Hydra-driven CLI with `YodaSearchPathPlugin` for cross-package config resolution. `YodaT2V.generate()` orchestrates T5 encoding, DiT denoising (Euler or UniPC sampler), and VAE decoding. Supports full-sequence and autoregressive scheduling modes, vanilla/fractional/temporal history guidance, and sliding-window streaming for long videos. WAN2.1 inference configs live under `yoda/config/wan21/`: `inference.yaml`, `inference_baseline.yaml`, `inference_parity.yaml`.

---

## 3. Stubs and Assumptions Addressed

| Item | Resolution |
|------|------------|
| DiT training used non-DF backbone | Fixed: Lightning `_load_dit` now builds `WanDiTBackboneDF` and wraps it in the adapter. |
| Hardcoded dataset path | Parameterized: `local_data_dir` (config/env) and env `REALESTATE10K_LOCAL_DIR`. |
| `_decode_video` NotImplementedError | Addressed: Optional decoder (av/decord); clear error if only bytes and no decoder. |
| Scheduler when datamodule missing | Already had fallback (e.g. 1000 steps); left as is. |
| validation_step_outputs | Cleared in `on_validation_epoch_end`; correct for current Lightning API. |

---

## 4. How to Run After Audit

1. **Config**: Use `wan21/train.yaml` with defaults or override e.g. `dataset.local_data_dir` or set `REALESTATE10K_LOCAL_DIR`.
2. **Data**: Either (a) use a dataset that provides `'frames'`, or (b) provide local videos and set `local_data_dir` / `REALESTATE10K_LOCAL_DIR`, or (c) install `av` or `decord` if using HF with raw video bytes.
3. **Training**: From repo root, e.g. `python yoda/scripts/train_yoda.py` (with Hydra overrides as needed).

See onboarding guides in `yoda/docs/guides/` for step-by-step usage from simple runs to advanced fine-tuning.
