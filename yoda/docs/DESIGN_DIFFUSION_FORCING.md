# Diffusion Forcing Design (Extension Guide)

This document describes the design of the diffusion-forcing implementation in Yoda so that it can be extended (new datasets, losses, schedules, history guidance, or model variants) without changing core behavior.

---

## 1. Core Idea

**Diffusion forcing** uses **independent noise levels per frame** instead of a single noise level for the whole video:

- **Standard video diffusion**: `k` has shape `[B]`; the same timestep is used for every frame.
- **Diffusion forcing**: `k` has shape `[B, T_latent]`; each frame has its own timestep. Context frames use `k=0` (clean); generated frames use `k` sampled in `[0, T-1]`.

This allows:

- Autoregressive-like generation (past frames clean, future noisy).
- History-guided inference (e.g. Vanilla/Fractional/Temporal) by running the model under different “history” conditions and combining predictions.

The implementation uses **flow matching** (velocity prediction `v = noise - z_0`) to align with WAN2.1 and SkyReels-V2.

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         WanDiTDiffusionForcingAdapter                        │
│  - Holds: backbone (WanDiTBackboneDF), forward_diffusion (ForwardDiffusion)   │
│  - forward(z, k, text_embeds): z [B,C,T,H,W], k [B,T] → pred [B,C,T,H,W]     │
│  - q_sample(z0, k), get_snr(k)                                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          WanDiTBackboneDF (yoda)                             │
│  - Subclass of kenobi WanDiTBackbone; same weights, different forward.        │
│  - forward(x_list, t, context_list, seq_len):                                 │
│      t [B]        → single timestep per sample (same as base).                │
│      t [B, T_lat] → per-frame timestep: time emb per frame → per-position.    │
└─────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     ForwardDiffusion (flow matching)                          │
│  - q_sample(z0, k, noise): z_t = (1-σ)*z_0 + σ*noise, σ from schedule.       │
│  - get_snr(k), schedule (linear/cosine).                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

- **Adapter**: Public API for training and inference: `forward`, `q_sample`, `get_snr`. Always use the **DF backbone** in training so that `k [B, T_latent]` is applied per frame.
- **WanDiTBackboneDF**: Ensures each spatiotemporal token receives the **time embedding of its frame** (no averaging over frames). Implemented by expanding time embeddings to per-position `[B, L, 6, dim]` when `t.dim() == 2`.
- **ForwardDiffusion**: Defines the forward process and SNR; used by the adapter and by the Lightning training/validation step.

---

## 3. Data Flow (Training)

1. **Data**: Batches provide `video [B, 3, T_vid, H, W]` and text. Dataset is responsible for decoding, resizing, temporal crop, and normalization to `[-1, 1]`.
2. **Encoding**: VAE encodes video → `z0 [B, C, T_latent, H, W]`; T5 encodes text → `text_embeds [B, L_text, D_text]`. Both encoders are frozen.
3. **Noise**: For each batch, sample `k [B, T_latent]` (e.g. uniform in `[0, timesteps-1]`). Optionally set `k[:, :n_context] = 0` for context frames.
4. **Forward process**: `z_noisy = adapter.q_sample(z0, k)` (flow: `z_t = (1-σ)*z_0 + σ*noise`).
5. **Model**: `pred = adapter(z_noisy, k, text_embeds)`. The adapter passes `k` as `t` to the DF backbone; backbone produces per-frame-conditioned prediction (velocity).
6. **Loss**: Target is flow target `v = noise - z0`. Loss is SNR-weighted (e.g. min-SNR gamma). Only DiT parameters are optimized.

---

## 4. Extension Points

### 4.1 Adding a New Dataset

- **Contract**: Provide a PyTorch `Dataset` that returns items with at least:
  - `video`: `[C, T, H, W]`, float, range `[-1, 1]`.
  - `text`: string (or list of strings if you collate yourself).
- **Integration**: Implement a Lightning `DataModule` that instantiates your dataset and returns `DataLoader`s. In `wan21/train.yaml` (or `wan22/train.yaml`), add a new dataset config and, if needed, a branch in the training script to build the corresponding datamodule (or use a common interface, e.g. same config keys: `num_frames`, `resolution`, `batch_size`, `num_workers`, `cache_dir`).
- **Optional**: Reuse `YodaRealEstate10KDataset` as a reference; support both local directory and HuggingFace with `frames` or decoded video bytes (see `_decode_video` and `local_data_dir` / `REALESTATE10K_LOCAL_DIR`).

### 4.2 Changing the Loss or SNR Weighting

- **Location**: `yoda/training/losses.py` (`DiffusionLoss`, SNR options: uniform / snr / min_snr).
- **Extension**: Add a new weighting mode (e.g. new key in config) and branch in the loss computation. Keep the flow target `v = noise - z0` unchanged if you want to stay compatible with WAN2.1 flow matching.
- **Config**: `yoda/config/loss/dfot_loss.yaml`; override from the command line or in a new loss config.

### 4.3 Adding or Changing the Noise Schedule

- **Location**: `yoda/models/diffusion.py` (`NoiseSchedule`, `ForwardDiffusion`). Flow matching uses a schedule to define `σ(k)` and thus `z_t`.
- **Extension**: Add a new `schedule_type` (e.g. in `NoiseSchedule`) and wire it in `ForwardDiffusion`. Pass `schedule_type` through the adapter and Lightning module from config (`model.noise_schedule`).

### 4.4 History Guidance (Inference)

- **Location**: `yoda/models/history_guidance.py`. `HistoryGuidanceManager` and variants (`VanillaHistoryGuidance`, `FractionalHistoryGuidance`, `TemporalHistoryGuidance`) expand the batch, set context frame noise levels, and compose predictions with a guidance scale.
- **Extension**: Add a new subclass of `HistoryGuidanceManager` with a different `num_hist` and/or different logic in `prepare` (how history is replaced) and use it in the inference loop. The adapter’s `q_sample` is used to produce noisy history when needed.

### 4.5 Using a Different Backbone or Adapter

- **Backbone**: The adapter expects a backbone that supports `forward(x_list, t, context_list, seq_len)` with `t` of shape `[B]` or `[B, T_latent]`. For per-frame conditioning you must use a backbone that implements the `[B, T_latent]` branch (like `WanDiTBackboneDF`).
- **Adapter**: To support another base model, implement an adapter that (1) exposes `forward(z, k, text_embeds)`, `q_sample(z0, k)`, and `get_snr(k)`, and (2) builds or wraps a backbone that accepts per-frame `t`. The Lightning module’s `_load_dit` (or equivalent) should then construct this adapter and, for training, use the DF-style backbone so that `k [B, T_latent]` is not averaged away.

### 4.6 Loading and Saving

- **Training**: Checkpoints save the full Lightning module (VAE, T5, DiT adapter). The DiT part is the adapter (with DF backbone); loading is handled by Lightning.
- **Inference**: For a single DiT adapter (e.g. for deployment), use `WanDiTDiffusionForcingAdapter.from_pretrained(model_id)` to get an adapter with DF backbone, or load your trained checkpoint and extract `model.dit_adapter`.

---

## 5. Critical Conventions

- **Per-frame `k`**: Training must use the **DF backbone** inside the adapter. The Lightning module builds `WanDiTBackboneDF` from the loaded kenobi backbone and passes it to `WanDiTDiffusionForcingAdapter`. Do not pass the raw `WanDiTBackbone` when training with diffusion forcing.
- **Shapes**: `z` and predictions are `[B, C, T_latent, H, W]`; `k` is `[B, T_latent]`; text is `[B, L_text, D_text]`. The backbone uses list form internally (`x_list`, `context_list`) and a single `seq_len`.
- **Flow target**: `v = noise - z0`; the model predicts velocity. SNR weighting is applied on top of MSE (or equivalent) on this target.
- **Context frames**: For training, you can set `k[:, :n_context] = 0` so those frames are clean; the rest are noised. For inference, history guidance sets context frame noise levels per condition (e.g. clean vs noisy history).

---

## 6. File Map

| Purpose | File(s) |
|--------|--------|
| Adapter (forward, q_sample, get_snr) | `yoda/models/wan_dit_dfot.py` |
| Per-frame backbone | `yoda/models/wan_dit_backbone_df.py` |
| Forward process & schedule | `yoda/models/diffusion.py` |
| Loss & SNR weighting | `yoda/training/losses.py` |
| Training loop & DiT load | `yoda/training/lightning_module.py` |
| History guidance | `yoda/models/history_guidance.py` |
| Example dataset & datamodule | `yoda/data/realestate10k_mini.py` |
| Train entrypoint | `yoda/scripts/train_yoda.py` |
| Config | `yoda/config/` (train, model, training, loss, dataset) |

Using this design, you can extend datasets, loss, schedules, and history guidance without altering the core diffusion-forcing contract (per-frame `k`, DF backbone, flow target, and adapter API).
