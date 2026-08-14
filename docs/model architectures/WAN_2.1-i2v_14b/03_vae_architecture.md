# 03 — VAE: Pixel ↔ Latent Space

The WAN 2.1 VAE compresses video from pixel space to a compact latent representation and back. It operates independently from the DiT — its role is to bridge the gap between human-interpretable pixels and the efficient latent space where diffusion happens.

## Compression Ratios

| Dimension | Pixel | Latent | Ratio |
|-----------|-------|--------|-------|
| Channels | 3 (RGB) | 16 | ×5.3 expansion |
| Temporal | 80 frames | 20 frames | ÷4 |
| Height | 720 | 90 | ÷8 |
| Width | 1280 | 160 | ÷8 |
| **Total elements** | **221,184,000** | **4,608,000** | **÷48** |

The VAE achieves a 48× compression in total tensor volume. The channel expansion (3→16) is far offset by the spatial (÷64) and temporal (÷4) reductions.

## Architecture Overview

### Encoder

```mermaid
flowchart TB
    IN["Input Video<br/>[1, 3, 80, 720, 1280]"]
    IN --> CONV1["CausalConv3d(3→96, k=3)<br/>[1, 96, 80, 720, 1280]"]

    CONV1 --> S0["Stage 0: 2× ResBlock(96→192)<br/>+ Downsample2d (spatial ÷2)<br/>[1, 192, 80, 360, 640]"]
    S0 --> S1["Stage 1: 2× ResBlock(192→384)<br/>+ Downsample3d (spatial ÷2, temporal ÷2)<br/>[1, 384, 40, 180, 320]"]
    S1 --> S2["Stage 2: 2× ResBlock(384→384)<br/>+ Downsample3d (spatial ÷2, temporal ÷2)<br/>[1, 384, 20, 90, 160]"]
    S2 --> S3["Stage 3: 2× ResBlock(384→384)<br/>(no downsample)<br/>[1, 384, 20, 90, 160]"]

    S3 --> MID["Middle: ResBlock → Attention → ResBlock<br/>[1, 384, 20, 90, 160]"]
    MID --> HEAD["Head: RMSNorm → SiLU → CausalConv3d(384→32)<br/>[1, 32, 20, 90, 160]"]
    HEAD --> C1["Conv1(32→32, k=1)<br/>[1, 32, 20, 90, 160]"]
    C1 --> SPLIT["Split → μ [1,16,...] + log σ² [1,16,...]<br/>DiagonalGaussianDistribution"]
    SPLIT --> MODE[".mode() → μ<br/>[1, 16, 20, 90, 160]"]

    style S0 fill:#e3f2fd,stroke:#1565C0
    style S1 fill:#e3f2fd,stroke:#1565C0
    style S2 fill:#e3f2fd,stroke:#1565C0
    style S3 fill:#e3f2fd,stroke:#1565C0
    style MID fill:#fff3e0,stroke:#E65100
```

### Decoder

```mermaid
flowchart TB
    LAT["Latent [1, 16, 20, 90, 160]"]
    LAT --> DENORM["Denormalize: z / std + mean"]
    DENORM --> C2["Conv2(16→16, k=1)<br/>[1, 16, 20, 90, 160]"]
    C2 --> CAUSAL["Decoded frame-by-frame<br/>(causal, cached)"]

    CAUSAL --> DS0["Stage 0: 2× ResBlock(384→384)<br/>[1, 384, ...]"]
    DS0 --> DMID["Middle: ResBlock → Attention → ResBlock<br/>[1, 384, ...]"]
    DMID --> DS1["Stage 1: 2× ResBlock(384→384)<br/>+ Upsample3d (temporal ×2, spatial ×2)"]
    DS1 --> DS2["Stage 2: 2× ResBlock(384→192)<br/>+ Upsample3d (temporal ×2, spatial ×2)"]
    DS2 --> DS3["Stage 3: 2× ResBlock(192→96)<br/>(no upsample)"]
    DS3 --> DHEAD["Head: RMSNorm → SiLU → CausalConv3d(96→3)"]
    DHEAD --> OUT["Reconstructed Video<br/>[1, 3, 80, 720, 1280]"]

    style DS1 fill:#e8f5e9,stroke:#2E7D32
    style DS2 fill:#e8f5e9,stroke:#2E7D32
    style DMID fill:#fff3e0,stroke:#E65100
```

## Core Building Blocks

### CausalConv3d

All 3D convolutions in the VAE are **causal** — they can only attend to the current frame and previous frames, never future frames. This enables frame-by-frame decoding with a feature cache.

```
Temporal causal padding:
    pad = (kernel_t - 1, 0, pad_h, pad_h, pad_w, pad_w)
```

The cache (`feat_cache`) stores the temporal boundary features between chunks, enabling the network to process video in chunks of 4 frames during encoding and 1 frame at a time during decoding.

### ResidualBlock

Standard residual block with group normalization:

```mermaid
flowchart LR
    X["x"] --> N1["RMSNorm"] --> A1["SiLU"] --> C1["CausalConv3d"]
    C1 --> N2["RMSNorm"] --> A2["SiLU"] --> C2["CausalConv3d"]
    C2 --> ADD["⊕"]
    X -- "optional 1×1 skip" --> ADD
    ADD --> OUT["output"]
```

### AttentionBlock

Self-attention block used in the middle of encoder and decoder (at the bottleneck resolution). Operates on the spatial dimensions only (flattened H×W).

### Resample (Downsample / Upsample)

- **downsample2d:** CausalConv3d with stride (1, 2, 2) — halves spatial dimensions only
- **downsample3d:** CausalConv3d with stride (2, 2, 2) — halves all three dimensions
- **upsample3d:** Nearest-neighbor interpolation ×2 followed by CausalConv3d

## Encode Path: First Frame → Conditioning Latent

In the I2V pipeline, the VAE encoder is used to encode the conditioning frame:

```python
# Build a video with first frame set, rest zeros
first_vid = first_frame_video_tensor(image, F=80)  # [1, 3, 80, 720, 1280]

# Encode (chunked, 4 frames at a time)
dist = self.vae.encode(first_vid)  # DiagonalGaussianDistribution
cond_lat = dist.mode()             # [1, 16, 20, 90, 160]  (use mean, not sampled)

# Apply VAE normalization
cond_lat = cond_lat * vae.std + vae.mean  # channel-wise normalization
```

The encoder processes the 80-frame video in chunks of 4 frames (20 chunks), maintaining a feature cache across chunks for temporal continuity. Only the first frame contains actual image data; the remaining 79 frames are zeros.

### Latent Normalization

The VAE uses per-channel normalization constants (learned from data statistics):

```python
# 16 channel means and stds
mean = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
         0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
std  = [ 2.8184,  1.4541,  2.3275,  2.6558,  1.2196,  1.7708,  2.6052,  2.0743,
         3.2687,  2.1526,  2.8652,  1.5579,  1.6382,  1.1253,  2.8251,  1.9160]
```

During encoding, the normalization `cond_lat * std + mean` maps latents to a standardized range. During decoding, the inverse `(z - mean) / std` is applied before the decoder.

## Decode Path: Denoised Latent → Video

After the diffusion loop produces clean latents, the VAE decoder reconstructs pixel-space video:

```python
videos = self.vae.decode(latents)  # [1, 16, 20, 90, 160] → [1, 3, 80, 720, 1280]
```

The decoder processes **one latent frame at a time** through the causal network, building up the output video incrementally. This is critical for temporal upsampling — the causal convolutions and feature cache allow each temporal upsample stage to produce 2 output frames per input frame while maintaining temporal coherence.

### Frame-by-Frame Decoding

```python
for i in range(20):  # 20 latent frames
    out_frame = decoder(z[:, :, i:i+1, :, :], feat_cache, feat_idx)
    # Temporal upsample stages expand 1 latent frame → 4 pixel frames
    # (2 stages of ×2 temporal upsample)
    video = cat(video, out_frame)
# Result: 20 latent frames → 80 pixel frames
```

## Summary of Shapes (batch=1, 1280×720, 80 frames)

| Stage | Tensor | Shape |
|-------|--------|-------|
| Input video | Pixels | `[1, 3, 80, 720, 1280]` |
| After Stage 0 | Encoder | `[1, 192, 80, 360, 640]` |
| After Stage 1 | Encoder | `[1, 384, 40, 180, 320]` |
| After Stage 2 | Encoder | `[1, 384, 20, 90, 160]` |
| Bottleneck | Encoder | `[1, 384, 20, 90, 160]` |
| Latent params | Pre-split | `[1, 32, 20, 90, 160]` |
| **Latent** | **μ (mode)** | **`[1, 16, 20, 90, 160]`** |
| Decoder output | Pixels | `[1, 3, 80, 720, 1280]` |
