# Yoda Architecture Documentation

**Version**: 0.1.0  
**Status**: Production Ready for PoC Training

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Data Flow](#data-flow)
4. [Core Components](#core-components)
5. [Training Pipeline](#training-pipeline)
6. [Inference Pipeline](#inference-pipeline)
7. [Configuration System](#configuration-system)

---

## Overview

Yoda is a history-guided diffusion forcing system for fine-tuning WAN2.1 text-to-video models. It implements per-frame independent noise scheduling with classifier-free guidance on the history dimension for improved temporal consistency.

### Key Innovation

**Diffusion Forcing**: Unlike standard video diffusion which uses the same noise level for all frames, diffusion forcing samples **independent** noise levels per frame:

```
Standard Video Diffusion:
k = [500, 500, 500, 500, 500, 500, 500, 500]  # Same k for all frames

Diffusion Forcing:
k = [0, 0, 347, 892, 123, 456, 789, 234]      # Independent k per frame!
     ^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  Context    Independent noise levels
```

This enables:
- ✅ Flexible history conditioning
- ✅ Autoregressive-like generation
- ✅ Better temporal consistency via history guidance

---

## System Architecture

```mermaid
graph TB
    subgraph Input["Input Layer"]
        Video["Video<br/>[B, 3, T, H, W]"]
        Text["Text Prompts<br/>[B, L_text]"]
    end
    
    subgraph Encoding["Encoding Layer (Frozen)"]
        VAE["WAN VAE<br/>(Frozen)"]
        T5["T5 Text Encoder<br/>(Frozen)"]
    end
    
    subgraph Diffusion["Diffusion Engine"]
        Schedule["NoiseSchedule<br/>(Linear/Cosine)"]
        Forward["ForwardDiffusion<br/>(q_sample)"]
    end
    
    subgraph Model["Model Layer (Trainable)"]
        DiT["WAN DiT 1.3B<br/>(32 layers, 2048 dim)"]
    end
    
    subgraph Loss["Loss Computation"]
        SNR["SNR Weighting<br/>(Min-SNR Gamma)"]
        MSE["MSE Loss"]
    end
    
    subgraph History["History Guidance (Inference)"]
        HGManager["HistoryGuidanceManager"]
        Variants["Vanilla / Fractional / Temporal"]
    end
    
    Video --> VAE
    Text --> T5
    VAE --> |"z0 [B,16,T/4,H/8,W/8]"| Forward
    T5 --> |"text_embeds"| DiT
    Schedule --> Forward
    Forward --> |"z_noisy, k"| DiT
    DiT --> |"pred_noise"| SNR
    SNR --> MSE
    MSE --> |"loss"| Optimizer["AdamW Optimizer"]
    
    HGManager -.-> |"Inference only"| DiT
    Variants -.-> HGManager
    
    style VAE fill:#e1f5ff
    style T5 fill:#e1f5ff
    style DiT fill:#ffe1e1
    style Optimizer fill:#e1ffe1
```

---

## Data Flow

### Training Data Flow

```mermaid
sequenceDiagram
    participant Data as DataLoader
    participant VAE as WAN VAE (Frozen)
    participant T5 as T5 Encoder (Frozen)
    participant Sched as NoiseSchedule
    participant FwdDiff as ForwardDiffusion
    participant DiT as WAN DiT (Trainable)
    participant Loss as SNR Loss
    
    Data->>VAE: video [B,3,T,H,W]
    VAE->>FwdDiff: z0 [B,16,T/4,H/8,W/8]
    
    Data->>T5: text prompts
    T5->>DiT: text_embeds [B,L,D]
    
    Sched->>FwdDiff: Sample k [B, T/4]
    Note over Sched,FwdDiff: INDEPENDENT per frame!
    
    FwdDiff->>FwdDiff: z_k = √ᾱ_k·z0 + √(1-ᾱ_k)·ε
    FwdDiff->>DiT: z_noisy, k
    
    DiT->>DiT: Process with RoPE3D + AdaLN
    DiT->>Loss: pred_noise [B,16,T/4,H/8,W/8]
    
    Loss->>Loss: w(k) = min(SNR(k), γ)
    Loss->>Loss: L = w(k) · ||pred - target||²
    
    Loss-->>DiT: ∇L (backprop)
```

### Inference Data Flow (with History Guidance)

```mermaid
sequenceDiagram
    participant User
    participant HGMgr as HistoryGuidanceManager
    participant DiT as WAN DiT
    participant Rev as ReverseDiffusion
    
    User->>HGMgr: z_noisy, k, context_mask
    Note over User,HGMgr: Context frames: k=0 (clean)
    
    HGMgr->>HGMgr: Expand batch: B → B×nh
    Note over HGMgr: nh=2 for vanilla<br/>nh=3 for fractional
    
    HGMgr->>HGMgr: Condition 1: history=noise<br/>Condition 2: history=clean
    
    HGMgr->>DiT: z_expanded [B×nh, C, T, H, W]
    DiT->>HGMgr: pred_expanded [B×nh, C, T, H, W]
    
    HGMgr->>HGMgr: pred_uncond, pred_cond = split
    HGMgr->>HGMgr: guided = uncond + w·(cond - uncond)
    
    HGMgr->>Rev: pred_guided [B, C, T, H, W]
    Rev->>User: z_{k-1} (denoised one step)
```

---

## Core Components

### 1. Diffusion Engine (`yoda/models/diffusion.py`)

#### NoiseSchedule

Manages the noise schedule for diffusion timesteps.

```python
class NoiseSchedule:
    def __init__(self, timesteps=1000, schedule_type='cosine'):
        # Compute beta schedule
        if schedule_type == 'cosine':
            # Cosine schedule for better low-noise behavior
            s = 0.008
            x = torch.linspace(0, timesteps, timesteps+1)
            alpha_cumprod = (torch.cos((x/timesteps + s)/(1+s) * π/2))**2
            ...
        
    def get_alpha_cumprod(self, k):
        """Get ᾱ_k for noise levels k [B, T]"""
        return self.alpha_cumprod[k]  # [B, T]
        
    def get_snr(self, k):
        """Get SNR(k) = ᾱ_k / (1 - ᾱ_k)"""
        alpha = self.get_alpha_cumprod(k)
        return alpha / (1 - alpha)
```

#### ForwardDiffusion

Applies noise according to per-frame noise levels.

```python
class ForwardDiffusion:
    def q_sample(self, z0, k, noise=None):
        """
        Apply forward diffusion with independent per-frame noise.
        
        Formula: z_k = √ᾱ_k · z_0 + √(1-ᾱ_k) · ε
        
        Args:
            z0: Clean latents [B, C, T, H, W]
            k: Noise levels [B, T]  # INDEPENDENT!
            noise: Optional noise [B, C, T, H, W]
        
        Returns:
            z_k: Noisy latents [B, C, T, H, W]
        """
        # Shape: [B, T] -> [B, 1, T, 1, 1] for broadcasting
        sqrt_alpha = self.schedule.get_sqrt_alpha_cumprod(k)
        sqrt_alpha = sqrt_alpha[:, None, :, None, None]
        
        sqrt_one_minus_alpha = self.schedule.get_sqrt_one_minus_alpha_cumprod(k)
        sqrt_one_minus_alpha = sqrt_one_minus_alpha[:, None, :, None, None]
        
        if noise is None:
            noise = torch.randn_like(z0)
        
        z_k = sqrt_alpha * z0 + sqrt_one_minus_alpha * noise
        return z_k
```

### 2. History Guidance (`yoda/models/history_guidance.py`)

#### HistoryGuidanceManager

Orchestrates batch expansion and CFG composition.

```python
class HistoryGuidanceManager:
    def prepare(self, z, k, context_mask):
        """
        Prepare batch for history guidance.
        
        Expands batch: B → B × num_hist
        
        For vanilla (num_hist=2):
            - Condition 1: history replaced with noise
            - Condition 2: history kept clean
        
        Returns:
            z_expanded: [B×nh, C, T, H, W]
            k_expanded: [B×nh, T]
        """
        B = z.shape[0]
        
        # Expand batch
        z_exp = repeat(z, "b c t h w -> b nh c t h w", nh=self.num_hist)
        k_exp = repeat(k, "b t -> b nh t", nh=self.num_hist)
        
        # Apply history modifications
        for i in range(self.num_hist):
            z_exp[:, i], k_exp[:, i] = self.guidance.modify_history(
                z_exp[:, i], k_exp[:, i], context_mask, condition_idx=i
            )
        
        return rearrange(z_exp, "b nh c t h w -> (b nh) c t h w"), \
               rearrange(k_exp, "b nh t -> (b nh) t")
    
    def compose(self, pred, original_batch_size):
        """
        Compose guided prediction using CFG formula.
        
        Formula: guided = uncond + w · (cond - uncond)
        
        Args:
            pred: [B×nh, C, T, H, W]
            
        Returns:
            pred_guided: [B, C, T, H, W]
        """
        pred = rearrange(pred, "(b nh) c t h w -> b nh c t h w", b=original_batch_size)
        
        # Extract conditions
        pred_uncond = pred[:, 0]  # History = noise
        pred_cond = pred[:, 1]    # History = clean
        
        # Apply CFG
        w = self.guidance_scale
        pred_guided = pred_uncond + w * (pred_cond - pred_uncond)
        
        return pred_guided
```

#### Guidance Variants

1. **Vanilla (NFE=2)**: Simple two-condition guidance
   ```python
   class VanillaHistoryGuidance:
       num_hist = 2
       def modify_history(self, z, k, context_mask, condition_idx):
           if condition_idx == 0:  # Uncond
               k[context_mask == 1] = self.timesteps - 1  # Max noise
           elif condition_idx == 1:  # Cond
               k[context_mask == 1] = 0  # Clean
           return z, k
   ```

2. **Fractional (NFE=3)**: Partial noising for fine-grained control
3. **Temporal (Variable NFE)**: Different temporal subsets

### 3. WAN DiT Adapter (`yoda/models/wan_dit_dfot.py`)

Wraps WAN DiT for diffusion forcing.

```python
class WanDiTDiffusionForcingAdapter(nn.Module):
    def __init__(self, backbone: WanDiTBackbone, timesteps=1000):
        self.backbone = backbone
        self.forward_diffusion = ForwardDiffusion(timesteps)
    
    def forward(self, z, k, text_embeds):
        """
        Forward pass with per-frame timesteps.
        
        Args:
            z: [B, C, T, H, W]
            k: [B, T]  # Per-frame noise levels!
            text_embeds: [B, L, D]
        
        Returns:
            pred: [B, C, T, H, W]
        """
        # For now: average k as simplification
        # Full implementation: per-frame embeddings in attention
        k_mean = k.float().mean(dim=1)  # [B]
        t_emb = self._get_timestep_embedding(k_mean, self.hidden_size)
        
        return self.backbone(z, timestep=t_emb, encoder_hidden_states=text_embeds)
    
    def q_sample(self, z0, k, noise=None):
        """Expose forward diffusion for history guidance."""
        return self.forward_diffusion.q_sample(z0, k, noise)
```

### 4. Training Module (`yoda/training/lightning_module.py`)

PyTorch Lightning wrapper for training.

```python
class YodaLightningModule(pl.LightningModule):
    def training_step(self, batch, batch_idx):
        video = batch['video']  # [B, 3, T, H, W]
        text = batch['text']
        
        # 1. Encode (frozen)
        with torch.no_grad():
            z0 = self.vae.encode(video).sample()  # [B, 16, T//4, H//8, W//8]
            text_embeds = self.text_encoder(text)
        
        # 2. Sample INDEPENDENT noise levels
        k = torch.randint(0, self.timesteps, (B, T_latent), device=z0.device)
        
        # 3. Apply noise
        noise = torch.randn_like(z0)
        z_noisy = self.dit_adapter.q_sample(z0, k, noise)
        
        # 4. Predict
        pred_noise = self.dit_adapter(z_noisy, k, text_embeds)
        
        # 5. Compute SNR-weighted loss
        snr = self.dit_adapter.get_snr(k)
        loss = self.loss_fn(pred_noise, noise, k, snr)
        
        return loss
```

### 5. Loss Functions (`yoda/training/losses.py`)

SNR-weighted diffusion loss.

```python
class DiffusionLoss(nn.Module):
    def forward(self, pred, target, k, snr, mask=None):
        """
        Compute SNR-weighted loss.
        
        Formula: L = (1/N) Σ w(k_i) · ||pred_i - target_i||²
        
        Where w(k) = min(SNR(k), γ) for min-SNR weighting
        """
        # Per-pixel loss
        loss_per_pixel = F.mse_loss(pred, target, reduction='none')
        
        # Reduce spatial dims
        loss_per_frame = loss_per_pixel.mean(dim=[1, 3, 4])  # [B, T]
        
        # Compute weights
        weights = torch.clamp(snr, max=self.min_snr_gamma)  # [B, T]
        
        # Weighted loss
        weighted_loss = loss_per_frame * weights
        
        if mask is not None:
            weighted_loss = weighted_loss * mask
        
        return weighted_loss.mean()
```

---

## Training Pipeline

### Training Loop

```
for epoch in epochs:
    for batch in dataloader:
        # 1. Encode to latents (frozen VAE + T5)
        z0 = vae.encode(batch['video'])
        text_embeds = t5.encode(batch['text'])
        
        # 2. Sample independent noise levels
        k = torch.randint(0, 1000, (B, T))
        
        # 3. Apply forward diffusion
        z_noisy = q_sample(z0, k)
        
        # 4. Predict with DiT
        pred_noise = dit(z_noisy, k, text_embeds)
        
        # 5. Compute SNR-weighted loss
        loss = loss_fn(pred_noise, noise, k, snr)
        
        # 6. Optimize DiT only (VAE + T5 frozen)
        optimizer.step()
```

### Command

```bash
# Using venv python
venv/bin/python yoda/scripts/train_yoda.py

# With overrides
venv/bin/python yoda/scripts/train_yoda.py \
    training.max_epochs=20 \
    training.batch_size=2 \
    model.timesteps=500
```

---

## Inference Pipeline

### Generation with History Guidance

```python
# 1. Initialize
dit_adapter = WanDiTDiffusionForcingAdapter.from_pretrained(...)
hg_manager = HistoryGuidanceManager(VanillaHistoryGuidance(), guidance_scale=2.0)

# 2. Start with noise + context
z = torch.randn(B, 16, T, H, W)
z[:, :, :context_frames] = encode_context_frames(...)

k = torch.full((B, T), timesteps-1)
k[:, :context_frames] = 0  # Context is clean

# 3. Denoise iteratively
for t in reversed(range(timesteps)):
    # Prepare with history guidance
    with hg_manager.prepare(z, k, context_mask) as (z_exp, k_exp):
        # Predict (batched for all conditions)
        pred_exp = dit_adapter(z_exp, k_exp, text_embeds)
    
    # Compose guided prediction
    pred_guided = hg_manager.compose(pred_exp, B)
    
    # Reverse step
    z = reverse_diffusion.step(z, pred_guided, t)

# 4. Decode
video = vae.decode(z)
```

**Implementation:** See `yoda/models/pipeline.py` (`YodaT2V.generate`, `_sample_sequence`, `_sample_sequence_unipc`) and `yoda/models/scheduling.py` (`generate_scheduling_matrix`).

---

## Configuration System

Yoda uses Hydra for hierarchical configuration.

### Structure

```
yoda/config/
├── wan21/                              # WAN2.1 1.3B app configs
│   ├── train.yaml                      # Full training run
│   ├── proof_run.yaml                  # Short proof-of-concept training
│   ├── inference.yaml                  # Default inference (DF + history guidance)
│   ├── inference_baseline.yaml         # Kenobi parity (column-uniform UniPC)
│   └── inference_parity.yaml           # Formal latent-parity gate vs kenobi WANT2V
├── wan22/                              # WAN2.2 TI2V-5B app configs
│   ├── train.yaml                      # LoRA fine-tune
│   ├── inference.yaml                  # Default DF TI2V inference
│   └── inference_parity.yaml           # Formal latent-parity gate vs kenobi WanTI2V
├── model/                              # shared subgroup
│   ├── yoda_1.3b.yaml                  # WAN2.1 architecture bridge
│   └── yoda_wan22_5b.yaml              # WAN2.2 architecture bridge
├── training/                           # shared subgroup
│   ├── finetune_dfot.yaml              # WAN2.1 DF fine-tune
│   └── finetune_dfot_wan22_lora.yaml   # WAN2.2 LoRA DF fine-tune
├── loss/
│   └── dfot_loss.yaml                  # Loss configuration
└── dataset/
    └── realestate10k_mini.yaml         # Dataset settings
```

### Override from Command Line

```bash
# Change epochs
venv/bin/python yoda/scripts/train_yoda.py training.max_epochs=20

# Change model
venv/bin/python yoda/scripts/train_yoda.py model=yoda_700m

# Multiple overrides
venv/bin/python yoda/scripts/train_yoda.py \
    training.batch_size=4 \
    training.lr=2e-5 \
    loss.min_snr_gamma=3.0
```

---

## Performance Considerations

### Memory Optimization

1. **Frozen Components**: VAE and T5 frozen saves ~40% GPU memory
2. **Gradient Accumulation**: Simulate large batches with `gradient_accumulation_steps=8`
3. **Mixed Precision**: Use `bf16` for faster training on modern GPUs

### Compute Optimization

1. **Flash Attention**: Use `attention_type=flash` for 2-4x speedup
2. **History Guidance**: Only during inference, no training overhead
3. **Batch Expansion**: Parallel evaluation of all conditions on GPU

### Expected Performance

- **1.3B Model**: ~24GB GPU memory (bf16)
- **Training Speed**: ~1-2 steps/sec on A100
- **Inference**: ~10-20 sec/video (32 frames, 50 steps)

---

## Next Steps

1. **Extended Training**: Scale from 10 to 100+ epochs
2. **Larger Datasets**: Beyond RealEstate10K mini
3. **Evaluation Metrics**: FVD, LPIPS, temporal consistency
4. **Inference Optimization**: TensorRT, model quantization

---

**Documentation Status**: ✅ Complete  
**Last Updated**: 2026-03-23  
**Maintainer**: Obiwan Contributors
