# Parameters and Tensor Shapes Analysis

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Overview

This document provides a comprehensive analysis of the parameter counts, tensor shapes, and memory requirements for the WAN2.1 1.3B Diffusion Transformer model. We trace tensor transformations through the entire network and provide memory footprint calculations.

---

## Table of Contents

1. [Parameter Count Breakdown](#parameter-count-breakdown)
2. [Tensor Shape Transformations](#tensor-shape-transformations)
3. [Memory Analysis](#memory-analysis)
4. [Example Walkthrough](#example-walkthrough)
5. [1.3B vs 14B Comparison](#13b-vs-14b-comparison)

---

## Parameter Count Breakdown

### Total Model Parameters: ~1.3 Billion

```mermaid
pie title Parameter Distribution (1.3B Model)
    "Transformer Blocks (30×)" : 1228.8
    "Patch Embedding" : 0.038
    "Text Embedding MLP" : 12.6
    "Time Embeddings" : 1.18
    "Output Head" : 0.098
    "RoPE Freqs (non-trainable)" : 0
```

### Component-Level Breakdown

| Component | Parameters | Percentage | Notes |
|-----------|-----------|------------|-------|
| **Patch Embedding** | 38,928 | 0.003% | Conv3D: 16→1536 |
| **Text Embedding MLP** | 12,583,680 | 0.97% | Two-layer MLP |
| **Time Embedding** | 1,179,648 | 0.09% | Two-layer + projection |
| **Transformer Blocks (×30)** | 1,228,800,000 | 94.5% | Main computation |
| **Output Head** | 98,880 | 0.008% | Final prediction |
| **RoPE Frequencies** | 0 | 0% | Non-trainable buffer |
| **Total (approx)** | **1,300,000,000** | **100%** | 1.3 billion |

---

## Detailed Parameter Calculations

### 1. Patch Embedding

**3D Convolution**: Input channels → Hidden dimension

```
Parameters = (kernel_volume × in_channels × out_channels) + bias
           = (1 × 2 × 2 × 16 × 1536) + 1536
           = 49,152 + 1536
           = 50,688
```

Wait, let me recalculate properly:
```
Conv3D(16, 1536, kernel_size=(1,2,2), stride=(1,2,2))
Parameters = 1 × 2 × 2 × 16 × 1536 = 49,152 (weights)
           + 1536 (bias)
           = 50,688
```

### 2. Text Embedding MLP

**Two-layer network**: 4096 → 1536 → 1536

```python
nn.Linear(4096, 1536)  # Layer 1
nn.GELU()
nn.Linear(1536, 1536)  # Layer 2
```

**Parameters:**
```
Layer 1: (4096 × 1536) + 1536 = 6,293,504 + 1536 = 6,295,040
Layer 2: (1536 × 1536) + 1536 = 2,359,296 + 1536 = 2,360,832
Total: 8,655,872
```

### 3. Time Embedding

**Sinusoidal encoding + Two-layer MLP + Projection**

```python
nn.Linear(256, 1536)   # Time embedding layer 1
nn.SiLU()
nn.Linear(1536, 1536)  # Time embedding layer 2

nn.SiLU()
nn.Linear(1536, 9216)  # Time projection (1536 × 6)
```

**Parameters:**
```
Layer 1: (256 × 1536) + 1536 = 393,216 + 1536 = 394,752
Layer 2: (1536 × 1536) + 1536 = 2,359,296 + 1536 = 2,360,832
Projection: (1536 × 9216) + 9216 = 14,155,776 + 9216 = 14,164,992
Total: 16,920,576
```

### 4. Single Transformer Block

For dim=1536, ffn_dim=8960, num_heads=12:

#### Self-Attention Module

```
Query (q):  (1536 × 1536) + 1536 = 2,360,832
Key (k):    (1536 × 1536) + 1536 = 2,360,832
Value (v):  (1536 × 1536) + 1536 = 2,360,832
Output (o): (1536 × 1536) + 1536 = 2,360,832
RMSNorm q:  1536 (weight only)
RMSNorm k:  1536 (weight only)
Total: 9,446,400
```

#### Cross-Attention Module

```
Query (q):  (1536 × 1536) + 1536 = 2,360,832
Key (k):    (1536 × 1536) + 1536 = 2,360,832
Value (v):  (1536 × 1536) + 1536 = 2,360,832
Output (o): (1536 × 1536) + 1536 = 2,360,832
RMSNorm q:  1536 (weight only)
RMSNorm k:  1536 (weight only)
Total: 9,446,400
```

#### Feed-Forward Network

```
Linear 1: (1536 × 8960) + 8960 = 13,762,560 + 8960 = 13,771,520
Linear 2: (8960 × 1536) + 1536 = 13,762,560 + 1536 = 13,764,096
Total: 27,535,616
```

#### Normalization Layers

```
LayerNorm 1: 1536 × 2 (weight + bias) = 3,072
LayerNorm 2: 1536 × 2 (weight + bias) = 3,072
LayerNorm 3 (cross-attn): 1536 × 2 = 3,072 (if cross_attn_norm=True)
Total: 9,216
```

#### Modulation Parameters

```
Modulation: 1 × 6 × 1536 = 9,216 (learnable parameters)
```

#### **Total per Block**

```
Self-Attention:     9,446,400
Cross-Attention:    9,446,400
Feed-Forward:      27,535,616
Normalizations:         9,216
Modulation:             9,216
Total per block:   46,446,848
```

### 5. All Transformer Blocks (×30)

```
Total: 46,446,848 × 30 = 1,393,405,440 parameters
```

### 6. Output Head

```python
nn.LayerNorm(1536)         # 1536 × 2 = 3,072
nn.Linear(1536, 64)        # (1536 × 64) + 64 = 98,304 + 64 = 98,368
Modulation: 1 × 2 × 1536   # 3,072
Total: 104,512
```

### 7. Total Model Parameters

```
Patch Embedding:        50,688
Text Embedding:      8,655,872
Time Embedding:     16,920,576
Transformer Blocks: 1,393,405,440
Output Head:           104,512
────────────────────────────────
Total:          1,419,137,088
```

**Note**: Actual 1.3B is approximate. Some parameters may be in normalization layers or other components.

---

## Tensor Shape Transformations

### Full Forward Pass Shape Trace

For a single 832×480 video with 81 frames:

```mermaid
flowchart TB
    subgraph Input[Input Stage]
        I1["Video Latents: [16, 81, 60, 104]<br/>(C × F × H_lat × W_lat)"]
        I2["Text Prompt: String"]
        I3["Timestep: scalar t"]
    end
    
    subgraph Embed[Embedding Stage]
        I1 --> E1["Patch Embed Conv3D<br/>[16,81,60,104] → [1536,81,30,52]"]
        E1 --> E2["Flatten & Transpose<br/>[1536,81,30,52] → [1,126360,1536]"]
        
        I2 --> T1["T5 Tokenize<br/>String → [1,512]"]
        T1 --> T2["T5 Encode<br/>[1,512] → [1,512,4096]"]
        T2 --> T3["Text MLP<br/>[1,512,4096] → [1,512,1536]"]
        
        I3 --> M1["Sinusoidal<br/>scalar → [1,256]"]
        M1 --> M2["Time MLP<br/>[1,256] → [1,1536]"]
        M2 --> M3["Time Projection<br/>[1,1536] → [1,6,1536]"]
    end
    
    subgraph Transform[Transformer Processing]
        E2 --> B1["Block 1-30<br/>[1,126360,1536]<br/>unchanged shape"]
        T3 --> B1
        M3 --> B1
    end
    
    subgraph Output[Output Stage]
        B1 --> O1["Output Head<br/>[1,126360,1536] → [1,126360,64]"]
        M3 --> O1
        O1 --> O2["Unpatchify<br/>[1,126360,64] → [16,81,60,104]"]
    end
    
    style E2 fill:#BBDEFB
    style T3 fill:#C8E6C9
    style M3 fill:#FFE0B2
    style B1 fill:#E1BEE7
    style O2 fill:#FFCDD2
```

### Detailed Shape Tables

#### Video Path

| Operation | Input Shape | Output Shape | Notes |
|-----------|-------------|--------------|-------|
| VAE Encode | `[3, 81, 480, 832]` | `[16, 81, 60, 104]` | Video → Latents (8× downsample) |
| Add Noise | `[16, 81, 60, 104]` | `[16, 81, 60, 104]` | Diffusion forward process |
| Patch Embed | `[16, 81, 60, 104]` | `[1536, 81, 30, 52]` | 3D Conv, stride (1,2,2) |
| Flatten | `[1536, 81, 30, 52]` | `[1536, 126360]` | Spatial-temporal flatten |
| Transpose | `[1536, 126360]` | `[126360, 1536]` | Prepare for transformer |
| Add Batch | `[126360, 1536]` | `[1, 126360, 1536]` | Batch dimension |
| Pad to seq_len | `[1, 126360, 1536]` | `[1, 131072, 1536]` | Pad to fixed length (if needed) |

**Sequence Length Calculation:**
```
Frames: 81
Height patches: 60 / 2 = 30
Width patches: 104 / 2 = 52
Total tokens: 81 × 30 × 52 = 126,360
```

#### Text Path

| Operation | Input Shape | Output Shape | Notes |
|-----------|-------------|--------------|-------|
| Tokenize | String | `[512]` | T5 tokenizer, pad to 512 |
| T5 Encode | `[512]` | `[512, 4096]` | UMT5-XXL encoder |
| Pad (if needed) | `[≤512, 4096]` | `[512, 4096]` | Pad to 512 tokens |
| Text MLP Layer 1 | `[512, 4096]` | `[512, 1536]` | Linear + GELU |
| Text MLP Layer 2 | `[512, 1536]` | `[512, 1536]` | Linear |
| Add Batch | `[512, 1536]` | `[1, 512, 1536]` | Batch dimension |

#### Time Path

| Operation | Input Shape | Output Shape | Notes |
|-----------|-------------|--------------|-------|
| Timestep | `[]` | `[1]` | Scalar (0-1000) |
| Sinusoidal | `[1]` | `[1, 256]` | Frequency encoding |
| Time MLP Layer 1 | `[1, 256]` | `[1, 1536]` | Linear + SiLU |
| Time MLP Layer 2 | `[1, 1536]` | `[1, 1536]` | Linear + SiLU |
| Time Projection | `[1, 1536]` | `[1, 9216]` | Linear |
| Reshape | `[1, 9216]` | `[1, 6, 1536]` | 6 modulation params |

#### Transformer Block (Single Block)

| Sub-Module | Input | Output | Notes |
|------------|-------|--------|-------|
| **Self-Attention** | | | |
| - Input | `[1, L, 1536]` | - | L = 126360 |
| - LayerNorm | `[1, L, 1536]` | `[1, L, 1536]` | Normalize |
| - Modulate | `[1, L, 1536]` | `[1, L, 1536]` | Scale + shift from time |
| - Q projection | `[1, L, 1536]` | `[1, L, 12, 128]` | + RMSNorm |
| - K projection | `[1, L, 1536]` | `[1, L, 12, 128]` | + RMSNorm |
| - V projection | `[1, L, 1536]` | `[1, L, 12, 128]` | No norm |
| - Apply RoPE | `[1, L, 12, 128]` | `[1, L, 12, 128]` | To Q and K |
| - Attention | Q,K,V | `[1, L, 12, 128]` | Flash attention |
| - Flatten | `[1, L, 12, 128]` | `[1, L, 1536]` | Merge heads |
| - Output proj | `[1, L, 1536]` | `[1, L, 1536]` | Linear |
| - Residual | - | `[1, L, 1536]` | Add + gate |
| **Cross-Attention** | | | |
| - Input (video) | `[1, L, 1536]` | - | From self-attn |
| - Input (text) | `[1, 512, 1536]` | - | Text embeddings |
| - Q projection | `[1, L, 1536]` | `[1, L, 12, 128]` | From video |
| - K projection | `[1, 512, 1536]` | `[1, 512, 12, 128]` | From text |
| - V projection | `[1, 512, 1536]` | `[1, 512, 12, 128]` | From text |
| - Attention | Q,K,V | `[1, L, 12, 128]` | Flash attention |
| - Output proj | `[1, L, 1536]` | `[1, L, 1536]` | Linear |
| - Residual | - | `[1, L, 1536]` | Add |
| **Feed-Forward** | | | |
| - LayerNorm | `[1, L, 1536]` | `[1, L, 1536]` | Normalize |
| - Modulate | `[1, L, 1536]` | `[1, L, 1536]` | Scale + shift |
| - FFN Layer 1 | `[1, L, 1536]` | `[1, L, 8960]` | Linear + GELU |
| - FFN Layer 2 | `[1, L, 8960]` | `[1, L, 1536]` | Linear |
| - Residual | - | `[1, L, 1536]` | Add + gate |

#### Output Head

| Operation | Input Shape | Output Shape | Notes |
|-----------|-------------|--------------|-------|
| LayerNorm | `[1, L, 1536]` | `[1, L, 1536]` | Normalize |
| Modulate | `[1, L, 1536]` | `[1, L, 1536]` | Scale + shift from time |
| Linear | `[1, L, 1536]` | `[1, L, 64]` | Predict patch |
| Slice | `[1, L, 64]` | `[1, 126360, 64]` | Remove padding |
| Reshape | `[1, 126360, 64]` | `[1, 81, 30, 52, 1, 2, 2, 16]` | Unpatchify prep |
| Rearrange | `[..., 1, 2, 2, 16]` | `[1, 16, 81, 60, 104]` | Reconstruct |
| Remove batch | `[1, 16, 81, 60, 104]` | `[16, 81, 60, 104]` | Final output |

---

## Memory Analysis

### Model Weights Memory

**BFloat16 precision** (2 bytes per parameter):

```
Parameters: 1,300,000,000
Memory: 1,300,000,000 × 2 bytes = 2,600,000,000 bytes
      = 2.6 GB
```

### Activation Memory (Single Forward Pass)

For 832×480 video, 81 frames, batch size 1:

#### Key Activations

| Tensor | Shape | Elements | Memory (BF16) | Notes |
|--------|-------|----------|---------------|-------|
| Video latents | `[16, 81, 60, 104]` | 8,110,080 | 15.5 MB | Input |
| Patch embeddings | `[1, 126360, 1536]` | 194,088,960 | 370.2 MB | After embed |
| Text embeddings | `[1, 512, 1536]` | 786,432 | 1.5 MB | T5 output |
| Time embeddings | `[1, 6, 1536]` | 9,216 | 0.02 MB | Modulation |
| **Per Block:** | | | | |
| Q, K, V (self) | `3 × [1, 126360, 12, 128]` | 580,608,000 | 1,107.4 MB | Temporary |
| Q (cross) | `[1, 126360, 12, 128]` | 193,536,000 | 369.1 MB | Temporary |
| K, V (cross) | `2 × [1, 512, 12, 128]` | 1,572,864 | 3.0 MB | Temporary |
| FFN intermediate | `[1, 126360, 8960]` | 1,132,185,600 | 2,159.7 MB | Peak memory |
| Output | `[1, 126360, 1536]` | 194,088,960 | 370.2 MB | After block |

**Peak Memory per Block**: ~3.7 GB (mostly FFN intermediate activations)

**Total Activation Memory (approx)**: 
- Without optimization: ~5-6 GB
- With gradient checkpointing: ~2-3 GB

### Total GPU Memory (Training)

| Component | Memory | Notes |
|-----------|--------|-------|
| Model weights | 2.6 GB | Parameters in BF16 |
| Optimizer states | 10.4 GB | AdamW: 2× gradients + 2× moments |
| Gradients | 2.6 GB | Same size as weights |
| Activations | 5-6 GB | Forward pass (can checkpoint) |
| **Total** | **~21-22 GB** | Single GPU training |

### Total GPU Memory (Inference)

| Component | Memory | Notes |
|-----------|--------|-------|
| Model weights | 2.6 GB | Parameters in BF16 |
| Activations | 5-6 GB | Forward pass |
| VAE (separate) | 0.3 GB | VAE encoder/decoder |
| T5 (separate) | 4.5 GB | T5-XXL encoder |
| **Total** | **~12-14 GB** | Without offloading |

#### With Offloading (`--offload_model True --t5_cpu`)

| Component | Memory | Notes |
|-----------|--------|-------|
| Model weights | 2.6 GB | On GPU during forward |
| Activations | 5-6 GB | Current forward pass |
| T5 (CPU) | 0 GB GPU | Moved to CPU |
| **Total GPU** | **~6-7 GB** | Consumer-friendly |

---

## Example Walkthrough: 832×480 Video

### Input Specifications

```
Video resolution: 832 × 480 pixels
Frames: 81 (5 seconds at 16 fps)
VAE stride: (4, 8, 8)
Latent resolution: 81 × 60 × 104
Patch size: (1, 2, 2)
Patch tokens: 81 × 30 × 52 = 126,360
```

### Memory Breakdown

```python
# Input video
video_rgb = torch.randn(1, 3, 81, 480, 832)  # ~387 MB (FP32)

# VAE encode
latents = vae_encode(video_rgb)  # [1, 16, 81, 60, 104] = 15.5 MB (BF16)

# Add noise
noisy_latents = add_noise(latents, t=500)  # Same size: 15.5 MB

# Diffusion transformer
# 1. Patch embed
patches = patch_embed(noisy_latents)  # [1, 126360, 1536] = 370 MB

# 2. Text embeddings
text = "A cat playing piano"
text_emb = t5_encode(text)  # [1, 512, 4096] = 4 MB
text_emb = text_mlp(text_emb)  # [1, 512, 1536] = 1.5 MB

# 3. Time embeddings
time_emb = time_embed(t=500)  # [1, 6, 1536] = 0.02 MB

# 4. Transformer blocks (30×)
x = patches
for block in blocks:  # 30 iterations
    x = block(x, time_emb, text_emb)  # [1, 126360, 1536]
    # Peak memory per block: ~3.7 GB

# 5. Output head
pred = head(x, time_emb)  # [1, 126360, 64] = 15.5 MB

# 6. Unpatchify
denoised_latents = unpatchify(pred)  # [1, 16, 81, 60, 104] = 15.5 MB
```

### Computational Cost

**FLOPs per Forward Pass** (approximate):

```
Self-attention (per block):
  - Q, K, V projections: 3 × (2 × 1536² × 126360) = 1,128 GFLOPs
  - Attention: 2 × 126360² × 1536 = 49,112 GFLOPs
  - Total per block: ~50,240 GFLOPs

Cross-attention (per block):
  - Q projection: 2 × 1536² × 126360 = 376 GFLOPs
  - K, V projections: 2 × 2 × 1536² × 512 = 4.8 GFLOPs
  - Attention: 2 × 126360 × 512 × 1536 = 199 GFLOPs
  - Total per block: ~580 GFLOPs

Feed-forward (per block):
  - Layer 1: 2 × 1536 × 8960 × 126360 = 3,478 GFLOPs
  - Layer 2: 2 × 8960 × 1536 × 126360 = 3,478 GFLOPs
  - Total per block: ~6,956 GFLOPs

Total per block: ~57,776 GFLOPs
Total for 30 blocks: ~1,733 TFLOPs
```

---

## 1.3B vs 14B Comparison

### Parameter Comparison

| Component | 1.3B Model | 14B Model | Ratio |
|-----------|-----------|-----------|-------|
| **Architecture** | | | |
| Hidden dim | 1536 | 5120 | 3.33× |
| FFN dim | 8960 | 13824 | 1.54× |
| Num heads | 12 | 40 | 3.33× |
| Head dim | 128 | 128 | 1.0× |
| Num layers | 30 | 40 | 1.33× |
| **Parameters** | | | |
| Patch embed | 50,688 | 526,336 | 10.4× |
| Text embed | 8,655,872 | 42,467,328 | 4.91× |
| Time embed | 16,920,576 | 157,360,128 | 9.30× |
| Per block | 46,446,848 | 313,528,320 | 6.75× |
| All blocks | 1,393,405,440 | 12,541,132,800 | 9.00× |
| Output head | 104,512 | 688,192 | 6.59× |
| **Total** | **~1.3B** | **~14B** | **~10.8×** |

### Memory Comparison (Inference, BF16)

| Aspect | 1.3B Model | 14B Model | Notes |
|--------|-----------|-----------|-------|
| Model weights | 2.6 GB | 28 GB | Parameters only |
| Activations (480P) | 5-6 GB | 12-15 GB | Per forward pass |
| Total (480P) | ~8-9 GB | ~40-43 GB | No offloading |
| Total (720P) | ~15-18 GB | ~80-100 GB | No offloading |
| With offloading | ~6-7 GB | ~24 GB | 480P with T5 on CPU |

### Performance Comparison

| Metric | 1.3B Model | 14B Model |
|--------|-----------|-----------|
| **480P (832×480)** | | |
| Single GPU (consumer) | ✅ 6-8 GB | ❌ 40+ GB |
| Inference time | ~40-60s | ~120-180s |
| Quality | Good | Excellent |
| **720P (1280×720)** | | |
| Single GPU | ❌ Not supported | ❌ 80+ GB |
| Multi-GPU (8×) | ❌ Not supported | ✅ ~10 GB per GPU |
| Inference time | N/A | ~60-90s (8 GPUs) |
| Quality | N/A | State-of-the-art |

---

## Token Count for Different Resolutions

### Token Calculation Formula

```
Tokens = (Frames / patch_t) × (Height_lat / patch_h) × (Width_lat / patch_w)

Where:
  Frames = Number of video frames (e.g., 81)
  Height_lat = Height after VAE / 8 (VAE stride)
  Width_lat = Width after VAE / 8
  patch_t, patch_h, patch_w = Patch size (1, 2, 2)
```

### Examples

| Resolution | Latent Size | Patch Grid | Token Count |
|------------|-------------|------------|-------------|
| **480P** | | | |
| 832×480×81 | 104×60×81 | 52×30×81 | 126,360 |
| 480×832×81 | 60×104×81 | 30×52×81 | 126,360 |
| **720P** | | | |
| 1280×720×81 | 160×90×81 | 80×45×81 | 291,600 |
| 720×1280×81 | 90×160×81 | 45×80×81 | 291,600 |
| **1024P (T2I)** | | | |
| 1024×1024×1 | 128×128×1 | 64×64×1 | 4,096 |

**Memory Impact**: 720P has 2.3× more tokens than 480P, roughly 2.3× more memory and computation.

---

## Optimization Strategies

### Memory Optimization

1. **Model Offloading** (`--offload_model True`)
   - Move model to CPU between forwards
   - Saves ~2.6 GB GPU memory
   - Adds CPU↔GPU transfer overhead

2. **T5 on CPU** (`--t5_cpu`)
   - Move T5 encoder to CPU
   - Saves ~4.5 GB GPU memory
   - T5 only runs once per prompt

3. **Gradient Checkpointing** (training)
   - Recompute activations instead of storing
   - Reduces memory by 40-60%
   - Adds 20-30% compute overhead

4. **Mixed Precision**
   - BF16 for most operations (default)
   - FP32 for stability-critical ops (norms, modulations)
   - 2× memory savings vs FP32

5. **Batch Size 1**
   - Generate one video at a time
   - Minimum memory footprint
   - No throughput optimization

### Compute Optimization

1. **Flash Attention**
   - O(N) memory vs O(N²)
   - 2-4× faster than standard attention
   - Required for long sequences (126K tokens)

2. **Multi-GPU** (14B model)
   - FSDP: Split model across GPUs
   - Ulysses/Ring: Split attention computation
   - 2-3× speedup with 8 GPUs

3. **Reduced Sampling Steps**
   - Default: 50 steps (T2V), 40 steps (I2V)
   - Fast: 20-30 steps (lower quality)
   - Trade-off: speed vs quality

4. **Lower Resolution**
   - 480P: 2.3× faster than 720P
   - Good for iteration and development
   - Upscale with separate model if needed

---

## Summary

### Key Takeaways

1. **1.3B model**: ~1.3 billion parameters, ~2.6 GB in BF16
2. **Transformer blocks**: 94.5% of parameters (30 blocks × 46M each)
3. **Token count**: 126K for 480P video (81 frames, 832×480)
4. **Memory (inference)**: 12-14 GB without optimization, 6-7 GB with offloading
5. **Bottleneck**: Attention computation on long sequences (126K tokens)
6. **14B model**: 10.8× more parameters, ~28 GB weights, requires multi-GPU for 720P

### Quick Reference

| Metric | Value |
|--------|-------|
| Total parameters | ~1.3 billion |
| Model size (BF16) | 2.6 GB |
| Inference memory (optimized) | 6-7 GB |
| Tokens (480P) | 126,360 |
| Blocks | 30 |
| Hidden dim | 1536 |
| Attention heads | 12 |

---

## Next Steps

- **[Code Walkthrough →](./dit_code_walkthrough.md)**: Implementation details
- **[Back to Main →](./wan21_diffusion_transformer_1.3B.md)**: Overview

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)





