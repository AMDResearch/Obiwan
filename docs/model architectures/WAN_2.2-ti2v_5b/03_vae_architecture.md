# 03 — VAE: Pixel <-> Latent Space (Wan2.2)

The Wan2.2 VAE compresses video from pixel space into a compact 48-channel latent representation and back. Compared to the Wan2.1 VAE (16 channels, stride `(4, 8, 8)`, symmetric widths, `DiagonalGaussianDistribution`), the 2.2 VAE is:

- **Higher compression** — `(4, 16, 16)` stride (one extra factor of 2 spatially).
- **More channels** — 48 latent channels to preserve information under the harsher compression.
- **Asymmetric** — encoder base width 160, decoder base width 256.
- **Patchified at the pixel edge** — a `patchify(x, 2)` wrapper applies a 2x2 space-to-channel rearrangement before the encoder and is reversed as `unpatchify(x, 2)` after the decoder.
- **Direct `mu`** — `encode` returns a pre-scaled `mu` tensor directly. There is no `DiagonalGaussianDistribution`; the 48-element `[mean, 1/std]` scale is baked into `encode` / `decode`.

## Compression Ratios

Default settings: batch=1, 1280x704 resolution, 121 frames.

| Dimension | Pixel | Latent | Ratio |
|-----------|-------|--------|-------|
| Channels | 3 (RGB) | 48 | x16 expansion |
| Temporal | 121 frames | 31 frames | ÷4 (with a leading single-frame chunk) |
| Height | 704 | 44 | ÷16 |
| Width | 1280 | 80 | ÷16 |
| **Total elements** | **326,922,240** | **5,245,440** | **~÷62** |

The VAE achieves roughly a 62x compression in total tensor volume. The 16x channel expansion is far offset by the spatial (÷256) and temporal (~÷4) reductions. The exact temporal ratio is slightly less than 4 because the first pixel frame becomes its own chunk during encoding (`1 + (F - 1) / 4 = 31` latent frames for `F = 121` pixel frames).

## Patchify / Unpatchify Wrapper

The backbone wraps the encoder call with a pixel-space `patchify(x, 2)` and the decoder call with `unpatchify(x, 2)`. This is what produces the 16x spatial stride (8x from the stage stack, 2x from the patch wrapper).

```mermaid
flowchart LR
    IN["Input video<br/>[B, 3, 121, 704, 1280]"]
    IN --> PATCH["patchify(x, 2)<br/>space-to-channel rearrange<br/>[B, 12, 121, 352, 640]"]
    PATCH --> ENC["Wan22Encoder3d<br/>conv1(12 -> 160) ..."]
    ENC --> LAT["[B, 48, 31, 44, 80]<br/>(scaled mu)"]

    LAT --> DEC["Wan22Decoder3d<br/>... CausalConv3d(-> 12)"]
    DEC --> UNP["unpatchify(x, 2)<br/>channel-to-space rearrange<br/>[B, 3, 121, 704, 1280]"]
    UNP --> OUT["Reconstructed video"]

    style PATCH fill:#e3f2fd,stroke:#1565C0
    style UNP fill:#e8f5e9,stroke:#2E7D32
```

This is why the encoder's first convolution has 12 input channels (`3 * patch_size^2 = 3 * 4`) and the decoder's last convolution has 12 output channels — both sit "inside" the pixel-space patch wrapper.

## Architecture Overview

### Encoder

**Source:** `kenobi/models/wan22/vae/backbone.py` -> `Wan22Encoder3d`.

```mermaid
flowchart TB
    IN["Patchified input<br/>[1, 12, 121, 352, 640]"]
    IN --> CONV1["CausalConv3d(12 -> 160, k=3, pad=1)<br/>[1, 160, 121, 352, 640]"]

    CONV1 --> S0["Stage 0: Down_ResidualBlock(160 -> 160)<br/>mult=2, temperal_downsample=False, down_flag=True<br/>[1, 160, 121, 176, 320]"]
    S0 --> S1["Stage 1: Down_ResidualBlock(160 -> 320)<br/>mult=2, temperal_downsample=True, down_flag=True<br/>[1, 320, 61, 88, 160]"]
    S1 --> S2["Stage 2: Down_ResidualBlock(320 -> 640)<br/>mult=2, temperal_downsample=True, down_flag=True<br/>[1, 640, 31, 44, 80]"]
    S2 --> S3["Stage 3: Down_ResidualBlock(640 -> 640)<br/>mult=2, down_flag=False (no resample)<br/>[1, 640, 31, 44, 80]"]

    S3 --> MID["Middle: ResBlock -> AttentionBlock -> ResBlock<br/>[1, 640, 31, 44, 80]"]
    MID --> HEAD["Head: RMSNorm -> SiLU -> CausalConv3d(640 -> 96)<br/>[1, 96, 31, 44, 80]<br/>(z_dim * 2 = 48 * 2 = 96)"]
    HEAD --> C1["Top-level CausalConv3d(96 -> 96, k=1)<br/>[1, 96, 31, 44, 80]"]
    C1 --> SPLIT["chunk(2, dim=1) -> mu, log_var<br/>log_var discarded"]
    SPLIT --> SCALE["Apply scale:<br/>mu = (mu - mean) * (1/std)<br/>[1, 48, 31, 44, 80]"]

    style S0 fill:#e3f2fd,stroke:#1565C0
    style S1 fill:#e3f2fd,stroke:#1565C0
    style S2 fill:#e3f2fd,stroke:#1565C0
    style S3 fill:#e3f2fd,stroke:#1565C0
    style MID fill:#fff3e0,stroke:#E65100
```

Per-stage temporal behaviour (`temperal_downsample = [False, True, True]`):

| Stage | Temporal | Spatial | In -> Out channels | `down_flag` |
|-------|----------|---------|--------------------|-------------|
| 0 | unchanged | ÷2 | 160 -> 160 | True |
| 1 | ÷2 | ÷2 | 160 -> 320 | True |
| 2 | ÷2 | ÷2 | 320 -> 640 | True |
| 3 | unchanged | unchanged | 640 -> 640 | False (no resample) |

The encoder's head produces `z_dim * 2 = 96` channels (mu + log_var concatenated). The top-level `conv1` is a separate 1x1x1 CausalConv3d over those 96 channels; `log_var` is discarded after the chunk and only `mu` survives.

### Decoder

**Source:** `kenobi/models/wan22/vae/backbone.py` -> `Wan22Decoder3d`.

```mermaid
flowchart TB
    LAT["Scaled latent<br/>[1, 48, 31, 44, 80]"]
    LAT --> INV["Apply inverse scale:<br/>z = z / (1/std) + mean<br/>[1, 48, 31, 44, 80]"]
    INV --> C2["Top-level CausalConv3d(48 -> 48, k=1)<br/>[1, 48, 31, 44, 80]"]

    C2 --> CONV1D["decoder.conv1<br/>CausalConv3d(48 -> 256*4 = 1024, k=3)<br/>[1, 1024, 31, 44, 80]"]
    CONV1D --> DMID["Middle: ResBlock -> AttentionBlock -> ResBlock<br/>[1, 1024, 31, 44, 80]"]

    DMID --> DS0["Stage 0: Up_ResidualBlock(1024 -> 1024)<br/>mult=3, temperal_upsample=True, up_flag=True<br/>[1, 1024, 61, 88, 160]"]
    DS0 --> DS1["Stage 1: Up_ResidualBlock(1024 -> 1024)<br/>mult=3, temperal_upsample=True, up_flag=True<br/>[1, 1024, 121, 176, 320]"]
    DS1 --> DS2["Stage 2: Up_ResidualBlock(1024 -> 512)<br/>mult=3, temperal_upsample=False, up_flag=True<br/>[1, 512, 121, 352, 640]"]
    DS2 --> DS3["Stage 3: Up_ResidualBlock(512 -> 256)<br/>mult=3, up_flag=False (no resample)<br/>[1, 256, 121, 352, 640]"]

    DS3 --> DHEAD["Head: RMSNorm -> SiLU -> CausalConv3d(256 -> 12)<br/>[1, 12, 121, 352, 640]"]
    DHEAD --> UNP["unpatchify(x, 2)<br/>[1, 3, 121, 704, 1280]"]

    style DS0 fill:#e8f5e9,stroke:#2E7D32
    style DS1 fill:#e8f5e9,stroke:#2E7D32
    style DS2 fill:#e8f5e9,stroke:#2E7D32
    style DMID fill:#fff3e0,stroke:#E65100
```

`temperal_upsample = temperal_downsample[::-1] = [True, True, False]`. Decoder stages use `mult = num_res_blocks + 1 = 3` residual blocks each (vs. `mult = 2` on the encoder side), reflecting the asymmetric width (`dec_dim = 256` vs. `enc_dim = 160`). The decoder's dim walk starts at `dim_mult[-1] * dec_dim = 4 * 256 = 1024` at the bottleneck.

## Core Building Blocks

All primitives are reused from `holocron.modules.vae`:

| Block | Role |
|-------|------|
| `CausalConv3d` | 3D convolution with causal temporal padding (`pad = (kernel_t - 1, 0)`) — only attends to current + past frames. Supports a feature cache for chunked processing. |
| `Down_ResidualBlock` | Stack of `ResidualBlock`s plus an optional spatial or spatiotemporal downsampler. Uses `AvgDown3D` (parameter-free) for temporal downsampling. |
| `Up_ResidualBlock` | Stack of `ResidualBlock`s plus an optional upsampler. Uses `DupUp3D` (parameter-free, frame duplication) for temporal upsampling; `first_chunk=True` trims the leading duplicated prefix on the first decoded latent frame. |
| `ResidualBlock` | `RMSNorm -> SiLU -> CausalConv3d -> RMSNorm -> SiLU -> CausalConv3d` with an optional 1x1 residual shortcut. |
| `AttentionBlock` | Self-attention over flattened spatial positions, applied at the bottleneck on both encoder and decoder. |
| `RMSNorm(dim, images=False)` | 3D-aware RMSNorm (over channel dim only). |
| `patchify(x, 2)` / `unpatchify(x, 2)` | Parameter-free 2x2 space-to-channel / channel-to-space rearrangement around encode / decode. |

`AvgDown3D` and `DupUp3D` are parameter-free, which is why the saved checkpoint has no keys for the resampling operations — only for the surrounding `ResidualBlock`s.

## Causal Feature Caching

Both encoder and decoder are **causal** in time — each frame only attends to itself and previous frames. This enables chunked encode / decode with a persistent feature cache:

- **Encode** processes a single leading latent-frame chunk (`x[:, :, :1]`), then 4-frame chunks. The cache `_enc_feat_map` persists temporal boundary features between chunks.
- **Decode** processes **one latent frame at a time** through the causal network. `first_chunk=True` on iteration 0 trims the leading `factor_t - 1` prefix frames introduced by `DupUp3D`'s frame-duplicating upsampler.

```python
def encode(self, x, scale):
    self._clear_cache()
    x = patchify(x, self.patch_size)
    t = x.shape[2]
    num_chunks = 1 + (t - 1) // 4
    outs = []
    for i in range(num_chunks):
        self._enc_conv_idx = [0]
        chunk = x[:, :, :1] if i == 0 else x[:, :, 1 + 4*(i-1) : 1 + 4*i]
        outs.append(self.encoder(chunk, feat_cache=self._enc_feat_map,
                                 feat_idx=self._enc_conv_idx))
    out = torch.cat(outs, dim=2)
    mu, _log_var = self.conv1(out).chunk(2, dim=1)
    # apply scale: mu = (mu - mean) * (1/std)
    ...
```

The cache is cleared before each encode / decode call.

## Latent Scaling: Baked `mu`, Not a Distribution

Unlike Wan2.1's VAE, which returns a `DiagonalGaussianDistribution` and expects the caller to call `.mode()` and then manually normalise, the Wan2.2 VAE returns a scaled `mu` directly:

```python
# kenobi/models/wan22/vae/model.py
@property
def scale(self):
    """Two-element list [mean, 1/std] consumed by the backbone."""
    return [self.mean, 1.0 / self.std]

def encode(self, x: torch.Tensor) -> torch.Tensor:
    """Return scaled latent mu of shape [B, z_channels, Ft, Hl, Wl]."""
    return self.backbone.encode(x, self.scale)

def decode(self, z: torch.Tensor) -> torch.Tensor:
    """Return decoded video [B, 3, F, H, W] in roughly [-1, 1]."""
    return self.backbone.decode(z, self.scale)
```

Inside `Wan22VAEBackbone.encode`:

```python
mu, _log_var = self.conv1(out).chunk(2, dim=1)

if isinstance(scale[0], torch.Tensor):
    mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(
        1, self.z_dim, 1, 1, 1
    )
else:
    mu = (mu - scale[0]) * scale[1]
return mu
```

And the decoder inverts the same scale before its own `conv1`:

```python
if isinstance(scale[0], torch.Tensor):
    z = z / scale[1].view(...) + scale[0].view(...)
else:
    z = z / scale[1] + scale[0]
```

### Why `log_var` is discarded

The reference training pipeline (and the provided checkpoint) always consumes `mu` directly; the `log_var` head exists only because the checkpoint was authored to expose a full Gaussian posterior, not because inference ever samples from it. This is why `encode` can skip constructing a distribution and just multiply by the baked scale.

### Where the 48-element statistics live

`latent_mean` and `latent_std` are **48-element** lists supplied via the Hydra config and registered as non-persistent buffers on the `Wan22VAE` module so `.to(device, dtype)` moves them:

```python
self.register_buffer("mean", torch.tensor(list(mean), dtype=self.dtype, device=self.device),
                     persistent=False)
self.register_buffer("std",  torch.tensor(list(std),  dtype=self.dtype, device=self.device),
                     persistent=False)
```

Both lists must have length `z_channels = 48`; the wrapper raises if not.

## Checkpoint Layout (196 keys)

The Wan2.2 VAE ships as a flat `Wan2.2_VAE.pth` file, loaded with `strict=True` by default. The 196-key layout (verified against `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`) is:

```
conv1.{weight,bias}                          # top-level CausalConv3d(z_dim*2, z_dim*2, 1)
conv2.{weight,bias}                          # top-level CausalConv3d(z_dim, z_dim, 1)
encoder.conv1.{weight,bias}                  # CausalConv3d(12, enc_dim, 3, pad=1)
encoder.downsamples.{0..3}.downsamples.N.*   # ResidualBlock or Wan22Resample
encoder.middle.{0,2}.*                       # ResidualBlock
encoder.middle.1.*                           # AttentionBlock
encoder.head.0.gamma                         # RMSNorm(dim=enc_dim*4, images=False)
encoder.head.2.{weight,bias}                 # CausalConv3d(enc_dim*4, z_dim*2, 3, pad=1)
decoder.conv1.{weight,bias}                  # CausalConv3d(z_dim, dec_dim*4, 3, pad=1)
decoder.middle.{0,2}.*                       # ResidualBlock
decoder.middle.1.*                           # AttentionBlock
decoder.upsamples.{0..3}.upsamples.N.*       # ResidualBlock or Wan22Resample
decoder.head.0.gamma
decoder.head.2.{weight,bias}                 # CausalConv3d(dec_dim, 12, 3, pad=1)
```

`AvgDown3D` / `DupUp3D` are parameter-free so they add no state dict keys. Strict loading is the hard gate (Phase B3 in the project plan): any missing or unexpected key raises unless the caller explicitly sets `strict_checkpoint=False` for debugging.

## Encode / Decode in the TI2V Pipeline

Inside `WanTI2V._i2v`, the encoder is used **only** for the conditioning image (a single-frame clip):

```python
pixel_cond = _pixel_to_latent_image(image, ow, oh, vae_dev)     # [1, 3, 1, oh, ow]
with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
    with torch.no_grad():
        z = self.vae.encode(pixel_cond.to(dtype=self.vae.dtype))
# z shape: [1, 48, 1, oh // 16, ow // 16]
```

And the decoder is called once after the denoising loop completes, on the full `[1, 48, 31, h_lat, w_lat]` latent:

```python
with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
    with torch.no_grad():
        video = self.vae.decode(
            latent.unsqueeze(0).to(device=vae_dev, dtype=self.vae.dtype)
        )
video = video.clamp_(-1.0, 1.0).float()
```

The VAE is parked on CPU after each use (when `offload_model=True`, the default) so HBM can be reclaimed for the next stage.

## Summary of Shapes (batch=1, 1280x704, 121 frames)

| Stage | Tensor | Shape |
|-------|--------|-------|
| Input video | Pixels | `[1, 3, 121, 704, 1280]` |
| After `patchify(x, 2)` | Pixels (channel-packed) | `[1, 12, 121, 352, 640]` |
| After encoder conv1 | Encoder feat | `[1, 160, 121, 352, 640]` |
| After Stage 0 | Encoder feat | `[1, 160, 121, 176, 320]` |
| After Stage 1 | Encoder feat | `[1, 320, 61, 88, 160]` |
| After Stage 2 | Encoder feat | `[1, 640, 31, 44, 80]` |
| After Stage 3 + middle + head | Pre-conv1 | `[1, 96, 31, 44, 80]` |
| After top-level conv1 + chunk | `mu` | `[1, 48, 31, 44, 80]` |
| **Scaled latent** | `mu_scaled` | **`[1, 48, 31, 44, 80]`** |
| Decoder output (pre-unpatchify) | Pixels (channel-packed) | `[1, 12, 121, 352, 640]` |
| After `unpatchify(x, 2)` | Pixels | `[1, 3, 121, 704, 1280]` |

## Next Steps

- [04 — DiT Architecture](04_dit_architecture.md) — how the 48-channel latent is patchified into tokens and denoised.
- [05 — Tensor Shape Trace](05_tensor_shape_trace.md) — the VAE encode / decode shapes wired into the full pipeline trace.
