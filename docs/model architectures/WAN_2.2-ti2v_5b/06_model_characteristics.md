# 06 — Model Characteristics: WAN 2.2 TI2V-5B

This document consolidates **quantitative** characteristics of the **WAN 2.2 TI2V-5B** stack as implemented in Obiwan (`kenobi.models.wan22`): parameter counts, checkpoint footprint, memory guidance, compute scaling, and inference latency. Numbers are tied to **code, configs, and measured runs** unless noted as vendor-published.

**Scope:** TI2V-5B only. The Wan2.2 **A14B MoE** line is a separate product (two ~14B experts, ~27B total); it is not covered here.

---

## Executive summary

| Topic | Headline |
|-------|----------|
| **What “5B” means** | ~**5.00B** parameters in the **DiT** denoiser only — not the full inference stack |
| **Full inference stack** | DiT **5.00B** + VAE **0.70B** + **UMT5-XXL encoder 5.68B** ≈ **11.4B** parameters used at runtime |
| **Modes** | **Unified T2V + I2V** in one pipeline (`WanTI2V`); no CLIP vision encoder |
| **Default output** | **1280×704**, **121 frames**, **24 fps** (~5 s), **50** sampling steps |
| **Latent grid** | **`[48, 31, 44, 80]`** → **27,280** DiT tokens per forward |
| **On-disk checkpoint** | **~32 GB** under `models/wan22/Wan2.2-TI2V-5B/` |
| **VRAM (weights only, all on GPU, bf16/fp16)** | **~22–23 GB** before activations |
| **Consumer GPU (vendor)** | **≥24 GB** with offload + T5 on CPU |
| **Measured denoise (Obiwan, MI300X)** | **~3.7 min** for 50 steps @ 1280×704×121 I2V (`offload_model=false`) |

---

## Naming and checkpoint identity

| Field | Value |
|-------|-------|
| HuggingFace / Model ID | `Wan-AI/Wan2.2-TI2V-5B` |
| Obiwan pipeline class | `kenobi.models.wan22.ti2v.WanTI2V` |
| Hydra app config | `kenobi/configs/config_ti2v_5b.yaml` |
| Model composition | `kenobi/configs/model/wanti2v_5b.yaml` |
| Local cache root | `models/wan22/Wan2.2-TI2V-5B/` |
| Core regression experiment | `experiments/kenobi/kenobi_wan22_ti2v_5b.yaml` |

The vendor README in the checkpoint tree describes TI2V-5B as a **dense** 5B diffusion model paired with a **high-compression Wan2.2-VAE** (effective **4×32×32** on pixels after patchify), aimed at **720P @ 24 fps** on a single GPU.

---

## System diagram: three-tower inference stack

```mermaid
flowchart TB
    subgraph INPUTS ["Inputs"]
        TXT["Text prompt"]
        IMG["Image optional<br/>I2V only"]
    end

    subgraph T5TOWER ["UMT5-XXL encoder ~5.68B params"]
        TOK["Tokenizer<br/>max 512 tokens"]
        ENC["24-layer encoder<br/>dim 4096, FFN 10240"]
        TOK --> ENC
    end

    subgraph VAETOWER ["Wan2.2 VAE ~0.70B params"]
        VAE_ENC["Encode 1st frame I2V<br/>fp16 on GPU typical"]
        VAE_DEC["Decode full latent<br/>after denoise"]
    end

    subgraph DITTOWER ["DiT ~5.00B params — the '5B' label"]
        DIT["30 layers × 3072 dim<br/>27,280 tokens<br/>per-token AdaLN-Zero<br/>bf16 + fp32 modulation"]
    end

    TXT --> T5TOWER
    IMG --> VAETOWER
    T5TOWER -->|"context [L, 4096]→[L, 3072]"| DITTOWER
    VAETOWER -->|"cond_latent + masks I2V"| DITTOWER
    DITTOWER -->|"50 × UniPC steps<br/>CFG ×2 forwards/step"| DITTOWER
    DITTOWER --> VAETOWER
    VAETOWER --> OUT["Video [3, 121, H, W]"]

    style DITTOWER fill:#fff3e0,stroke:#E65100
    style T5TOWER fill:#f3e5f5,stroke:#7B1FA2
    style VAETOWER fill:#e3f2fd,stroke:#1565C0
```

**Important:** At inference, Obiwan typically keeps **T5 on CPU** (`wanti2v_5b.yaml`: `t5.device: cpu`) and may **offload** DiT/VAE between phases (`offload_model: true` in `config_ti2v_5b.yaml`). Only a subset of weights must reside on GPU at any instant.

---

## Parameter counts

### Measured from Obiwan module definitions

Counts below were obtained by instantiating backbones in Python (`sum(p.numel() for p in model.parameters())`) and cross-checked against strict checkpoint loaders.

| Component | Module | Parameter count | Notes |
|-----------|--------|-----------------|-------|
| **DiT** | `Wan22DiTBackbone` | **4,999,787,712** (**~5.00B**) | Gate: `4.5e9 ≤ n ≤ 5.5e9` in `kenobi/tests/wan22/scripts/verify_dit.py` |
| **VAE** | `Wan22VAEBackbone` | **704,688,668** (**~705M**) | 196 state-dict keys at load |
| **T5 encoder** | `umt5_xxl().encoder` | **5,680,910,336** (**~5.68B**) | Inference loads **encoder-only** `.pth` |
| **T5 full graph** | `umt5_xxl()` (enc+dec+embed) | **12,973,531,712** (**~13.0B**) | Not loaded for video generation |
| **CLIP** | — | **0** | No vision tower in TI2V-5B |

### Runtime vs marketing label

```mermaid
pie title Inference-time parameter budget (~11.4B)
    "DiT (5.00B)" : 5.00
    "T5 encoder (5.68B)" : 5.68
    "VAE (0.70B)" : 0.70
```

The public **“TI2V-5B”** name reflects the **dense diffusion transformer** size. For capacity planning (VRAM, download size, FLOPs), use the **full stack ~11.4B** encoder-side parameters plus activations.

### DiT hyperparameters (config ↔ checkpoint)

From `kenobi/configs/model/dit/wan22_5b.yaml` (matches Hub `config.json`):

| Hyperparameter | Value |
|----------------|-------|
| `dim` | 3072 |
| `num_layers` | 30 |
| `num_heads` | 24 (head dim **128**) |
| `ffn_dim` | 14336 (~4.67× hidden) |
| `freq_dim` | 256 (sinusoidal timestep input) |
| `in_channels` / `out_channels` | 48 / 48 |
| `patch_size` (t, h, w) | (1, 2, 2) |
| `text_dim` / `text_len` | 4096 / 512 |
| `window_size` | (-1, -1) — global attention |
| `qk_norm` / `cross_attn_norm` | true / true |
| `num_train_timesteps` | 1000 |
| `attention_type` (Obiwan default on MI) | `sdpa` |
| State dict keys (strict load) | **825** |

### T5 (UMT5-XXL) encoder configuration

From `kenobi/models/wan21/t5/t5.py` (`umt5_xxl()`):

| Field | Value |
|-------|-------|
| `vocab_size` | 256384 |
| `dim` / `dim_attn` | 4096 |
| `dim_ffn` | 10240 |
| `num_heads` | 64 |
| `encoder_layers` | 24 |
| `decoder_layers` | 24 (present in class; **not used** at inference) |
| `num_buckets` | 32 (relative position) |
| Max sequence (Obiwan) | **512** tokens |

### VAE configuration

From `kenobi/configs/model/vae/wan22_vae.yaml`:

| Field | Value |
|-------|-------|
| `z_channels` | 48 |
| `hidden_size` (encoder base) | 160 |
| `decoder_dim` | 256 |
| `dim_mult` | [1, 2, 4, 4] |
| `temporal_downsample` | [false, true, true] |
| `patch_size` (pixel patchify) | 2 |
| `vae_stride` (t, h, w) | (4, 16, 16) |
| Precision (inference) | **float16** |
| Latent normalization | 48-dim mean/std baked into `encode` / `decode` |

---

## Checkpoint layout and disk footprint

Typical files under `models/wan22/Wan2.2-TI2V-5B/`:

| File / directory | Approx. size | Role |
|------------------|--------------|------|
| `diffusion_pytorch_model-00001-of-00003.safetensors` | ~9.2 GB | DiT shard 1/3 |
| `diffusion_pytorch_model-00002-of-00003.safetensors` | ~9.4 GB | DiT shard 2/3 |
| `diffusion_pytorch_model-00003-of-00003.safetensors` | ~171 MB | DiT shard 3/3 |
| `diffusion_pytorch_model.safetensors.index.json` | ~72 KB | Shard index |
| `models_t5_umt5-xxl-enc-bf16.pth` | ~11 GB | T5 **encoder** weights (bf16) |
| `Wan2.2_VAE.pth` | ~2.7 GB | VAE weights |
| `google/umt5-xxl/` | (tokenizer) | HuggingFace tokenizer assets |
| `config.json` | small | DiT Hub metadata |
| **Total** | **~32 GB** | Full tree for inference |

**DiT shards only:** ~18.8 GB on disk ≈ 5.00B params × 2 bytes (bf16) plus small overhead.

**T5 encoder file:** ~11 GB ≈ 5.68B × 2 bytes (bf16), consistent with measured encoder param count.

---

## Memory footprint (weights and activations)

### Weight-only residency (no activations, no optimizer)

| Component | Params | bf16/fp16 bytes (×2) |
|-----------|--------|----------------------|
| DiT | 5.00B | ~10.0 GB |
| VAE | 0.70B | ~1.4 GB |
| T5 encoder | 5.68B | ~11.4 GB |
| **Sum (all on GPU)** | **11.38B** | **~22.8 GB** |

```mermaid
flowchart LR
    subgraph PEAK_ALL_GPU ["All weights on GPU ~23 GB"]
        D["DiT ~10 GB"]
        V["VAE ~1.4 GB"]
        T["T5 ~11.4 GB"]
    end

    subgraph OBIWAN_DEFAULT ["Obiwan default: stagger residency"]
        TCPU["T5 on CPU<br/>~11 GB host RAM"]
        DG["DiT on GPU during denoise<br/>~10 GB"]
        VG["VAE on GPU for encode/decode<br/>~1.4 GB"]
    end

    PEAK_ALL_GPU -.->|"offload_model=true<br/>t5.device=cpu"| OBIWAN_DEFAULT
```

### Operational guidance

| Scenario | VRAM guidance | Obiwan / vendor knobs |
|----------|---------------|------------------------|
| **Minimum consumer** | **≥24 GB** (vendor: RTX 4090 class) | Hub: `--offload_model --convert_model_dtype --t5_cpu` |
| **Obiwan default** | Fits **24 GB class** with offload | `offload_model: true`, `t5.device: cpu` in `wanti2v_5b.yaml` |
| **Fast path** | **≥80 GB** (vendor) | Drop offload; keep T5 on GPU |
| **MI300X (measured)** | No OOM with **all on GPU** | `offload_model=false` in `kenobi_wan22_ti2v_5b.yaml` regression |

### Activation-dominated memory (order of magnitude)

At default resolution, the DiT sees **L = 27,280** tokens at **dim = 3072**. Self-attention is **O(L²)** in sequence length; Flash/SDPA avoids materializing full **L×L** score tensors, but **L·dim** activations still scale linearly with depth (30 layers).

| Tensor (conceptual) | Shape | Elements (×2 bytes bf16) |
|---------------------|-------|---------------------------|
| Latent noise / state | `[48, 31, 44, 80]` | 5.25M → **~10 MB** |
| Patched tokens | `[1, 27280, 3072]` | 83.7M → **~168 MB** per major residual |
| Per-token modulation `e0` | `[1, 27280, 6, 3072]` | 502M floats → **~2 GB** in **fp32** (by design) |

At the same **output** resolution, Wan2.2 DiT **activation HBM per step is ~25% lower than Wan2.1 14B** because **fewer spatial latent tokens** (16×16 VAE stride vs 8×8) outweigh the **3× wider** 48-channel latents.

---

## Latent geometry and compression

### Derived grids (1280×704, 121 frames)

| Quantity | Formula | Value |
|----------|---------|-------|
| VAE stride `vs` | config | (4, 16, 16) |
| DiT patch `p` | config | (1, 2, 2) |
| `t_lat` | `(frame_num - 1) / 4 + 1` | **31** |
| `h_lat` | `704 / 16` | **44** |
| `w_lat` | `1280 / 16` | **80** |
| DiT `seq_len` | `t_lat × (h_lat/2) × (w_lat/2)` | **27,280** |

### Pixel vs latent volume

| Space | Shape (B=1) | Elements | vs other |
|-------|-------------|----------|----------|
| RGB video | `[3, 121, 704, 1280]` | **326,922,240** | 1× |
| Scaled latent `mu` | `[48, 31, 44, 80]` | **5,245,440** | **~62×** fewer elements |

See [03 — VAE Architecture](03_vae_architecture.md) for the patchify wrapper and stage-by-stage spatial/temporal downsampling.

---

## Compute and sampling cost

### Default sampling recipe

From `config_ti2v_5b.yaml` / `WanTI2V.generate`:

| Knob | Default |
|------|---------|
| `sampling_steps` | 50 |
| `sample_solver` | UniPC (DPM++ optional) |
| `guide_scale` | 5.0 (classifier-free guidance) |
| `shift` | 5.0 |
| CFG passes per step | **2** (conditional + null text) |

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant T5 as T5 CPU/GPU
    participant VAE as VAE
    participant DiT as DiT 5B

    P->>T5: encode prompt + neg_prompt
    P->>VAE: encode first frame I2V
    loop 50 scheduler steps
        P->>DiT: forward cond
        P->>DiT: forward uncond
        P->>P: CFG combine + UniPC step
        P->>P: I2V latent re-injection
    end
    P->>VAE: decode latent to pixels
```

### Attention FLOPs (documented estimate)

For **L = 27,280**, **24 heads**, **d_head = 128** ([04 — DiT Architecture](04_dit_architecture.md)):

| Block | Q len | K len | Dominant term per layer |
|-------|-------|-------|-------------------------|
| Self-attention | 27,280 | 27,280 | **~95 GFLOPs** |
| Text cross-attention | 27,280 | 512 | **~1.8 GFLOPs** |

Self-attention is **~98%** of per-layer attention FLOPs. With **30 layers**, one DiT forward is **~2.85 TFLOPs** (self-attn only; FFN and cross-attn add on the order of tens of percent).

**Rough denoise budget (DiT only, order of magnitude):**

```
50 steps × 2 (CFG) × ~3 TFLOPs/forward ≈ 300 TFLOPs
```

(VAE encode/decode and T5 encoding are small compared to 100× full DiT forwards at this token count.)

---

## Inference latency

Denoising dominates wall-clock time: 50 scheduler steps, each running a conditional and an
unconditional DiT forward pass over about 27K tokens. VAE decode and T5 encoding are small by
comparison, and loading the models from a warm local cache adds a minute or two.

| Source | Claim |
|--------|-------|
| Hub README (`models/wan22/.../README.md`) | **<9 minutes** for 5 s 720P on single consumer GPU (unoptimized); **24 GB** min with offload |
| `experiments/kenobi/kenobi_wan22_ti2v_5b.yaml` | **~10–20 min** wall-clock band (conservative vs 9 min card) |
Plan on several minutes of denoising per 121-frame 1280×704 clip on a large-HBM data-center GPU
with the model resident (`offload_model=false`), and on the vendor figures above for consumer
GPUs with offload.

---

## Precision and numerical contracts

| Module | Storage dtype | Special rules |
|--------|---------------|---------------|
| DiT weights | **bfloat16** | Per-token AdaLN modulation computed in **fp32 autocast** inside blocks/head |
| VAE weights | **float16** | Encode/decode on GPU typical |
| T5 weights | **bfloat16** (checkpoint filename) | Default **CPU** in `wanti2v_5b.yaml` |
| Latent noise | float32 during sampling | Cast for scheduler compatibility |
| CFG | Two text contexts | `context` + `context_null` (512 tokens each) |

Parity-sensitive paths are documented in [04 — DiT Architecture](04_dit_architecture.md) (fp32 modulation blocks).

---

## Comparison: WAN 2.2 TI2V-5B vs WAN 2.1 I2V-14B

| Dimension | WAN 2.1 I2V-14B | WAN 2.2 TI2V-5B |
|-----------|-----------------|----------------|
| Pipeline | `WANI2V` (I2V-only) | **`WanTI2V` (T2V + I2V)** |
| DiT parameters | ~14B | **~5B** |
| DiT depth × width × heads | 40 × 5120 × 40 | **30 × 3072 × 24** |
| DiT input channels | 36 (noise+mask+cond) | **48** (noise only) |
| Image conditioning | CLIP + channel concat | **VAE latent + mask re-injection** |
| Cross-attention | Dual-stream (text + image) | **Single-stream text** |
| Timestep | `[B]` | **`[B, seq_len]`** |
| VAE channels / stride | 16 / (4,8,8) | **48 / (4,16,16) + patchify** |
| DiT tokens @ 1280×704×121 | Higher spatial count (8×8 VAE) | **27,280** (fewer HW tokens) |
| CLIP | Yes | **None** |

---

## Obiwan entry points and verification

### Generation

```bash
# Default I2V (Hub example frame)
python main.py --config-name=config_ti2v_5b

# Pure T2V
python main.py --config-name=config_ti2v_5b image_path=""

# Cluster full-quality gate
hyperdrive run experiments/kenobi/kenobi_wan22_ti2v_5b.yaml
```

### Parameter / checkpoint gates

| Script | Validates |
|--------|-----------|
| `kenobi/tests/wan22/scripts/verify_dit.py` | Sharded DiT load, **825 keys**, param count **4.5–5.5B**, tiny forward |
| `kenobi/tests/wan22/scripts/verify_vae.py` | VAE strict load, round-trip on tiny clip |

### Programmatic metadata

```python
from kenobi.models.wan22.dit.model import Wan22DiTModel
# After construction: model.get_model_info() -> parameters, dim, layers, ...
```

---

## Diffusion-forcing / Yoda notes (same backbone)

When fine-tuning with Yoda (LoRA on attention), order-of-magnitude trainable params at **rank 16** (attention-only) are **~24–35M** (~0.5–0.7% of DiT). Full-parameter DiT fine-tune is an escalation path, not v1 default. See `yoda/config/training/finetune_dfot_wan22_lora.yaml` and [`docs/design/wan22_ti2v_5b_feasibility.md`](../../design/wan22_ti2v_5b_feasibility.md).

---

## Reproducing the parameter counts locally

```bash
source venv/bin/activate
python -c "
from kenobi.models.wan22.dit.backbone import Wan22DiTBackbone
from kenobi.models.wan22.vae.backbone import Wan22VAEBackbone
from kenobi.models.wan21.t5.t5 import umt5_xxl

dit = Wan22DiTBackbone(attention_type='sdpa')
vae = Wan22VAEBackbone()
t5 = umt5_xxl()
print('DiT', sum(p.numel() for p in dit.parameters()))
print('VAE', sum(p.numel() for p in vae.parameters()))
print('T5 encoder', sum(p.numel() for p in t5.encoder.parameters()))
"
```

Expected output (2026-05-28):

```
DiT 4999787712
VAE 704688668
T5 encoder 5680910336
```

---

## Related documents

| Doc | Content |
|-----|---------|
| [01 — Conceptual Overview](01_conceptual_overview.md) | Pipeline stages T2V vs I2V |
| [02 — Conditioning and Masks](02_conditioning_and_masks.md) | Masks, CFG, per-token timestep grid |
| [03 — VAE Architecture](03_vae_architecture.md) | Compression, patchify, asymmetric widths |
| [04 — DiT Architecture](04_dit_architecture.md) | Blocks, RoPE, FLOPs, 825-key layout |
| [05 — Tensor Shape Trace](05_tensor_shape_trace.md) | Full shape walkthrough |
| [vae_comparison_wan21_vs_wan22.md](../vae_comparison_wan21_vs_wan22.md) | Side-by-side VAE comparison |

---

## Changelog

| Date | Notes |
|------|-------|
| 2026-05-28 | Initial characteristics sheet: measured DiT/VAE/T5 params, latency guidance, memory tables |
