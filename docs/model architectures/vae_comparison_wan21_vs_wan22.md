# WAN 2.1 vs WAN 2.2 VAE — Architectural Comparison

This document compares the two video VAEs that ship in this repository:

- **WAN 2.1 VAE** — `kenobi.models.wan21.vae.Wan21VAE`, used by `WANT2V` (T2V-1.3B / T2V-14B) and `WANI2V` (I2V-14B).
- **WAN 2.2 VAE** — `kenobi.models.wan22.vae.model.Wan22VAE`, used by `WanTI2V` (TI2V-5B).

It covers:

1. A glossary of the terminology (patchify, `dim_mult`, `temperal_downsample`, `CausalConv3d`, etc.) so the rest of the doc reads cleanly.
2. A side-by-side architectural comparison.
3. A side-by-side **tensor-shape trace** of `encode` and `decode` on the same pixel input.
4. Why each design difference exists.

The values below are pulled from the actual code (`kenobi/models/wan21/vae/backbones/wan_vae_backbone.py`, `kenobi/models/wan22/vae/backbone.py`, `holocron/holocron/modules/vae/`) and the config files (`kenobi/configs/model/vae/wan21_vae.yaml`, `wan22_vae.yaml`, `vae_base.yaml`).

---

## 1. Terminology Primer

Read this section first if any of the terms below feel fuzzy. The rest of the doc uses them densely.

### Tensor layout: `[B, C, T, H, W]`

Both VAEs operate on 5D video tensors:

| Axis | Symbol | Meaning |
|------|--------|---------|
| 0 | `B` | Batch size |
| 1 | `C` | Channels (3 for RGB pixels, 16 or 48 for latents) |
| 2 | `T` (or `F`) | Number of frames (time axis) |
| 3 | `H` | Frame height in pixels (or tokens after compression) |
| 4 | `W` | Frame width in pixels (or tokens after compression) |

### `CausalConv3d`

Standard `nn.Conv3d` with one twist: the temporal padding is **all on the past side** (`pad = (kernel_t - 1, 0, 0)` over `(T, H, W)`), so the output at frame `t` only depends on input frames `≤ t`. This is what makes the network **causal in time** and lets us:

- Encode/decode a long video in chunks while keeping outputs identical to a single forward pass.
- Maintain a small **feature cache** of the last `CACHE_T` frames of intermediate activations.

### `dim_mult` and stage widths

Both VAEs use `dim_mult = [1, 2, 4, 4]`, which means the conv stack has **4 stages** with channel widths multiplying the **base width** `dim`:

```
stage 0: dim * 1
stage 1: dim * 2
stage 2: dim * 4
stage 3: dim * 4
```

For WAN 2.1 with `dim = 96` -> stage widths are `(96, 192, 384, 384)`.
For WAN 2.2 encoder with `enc_dim = 160` -> `(160, 320, 640, 640)`.
For WAN 2.2 decoder with `dec_dim = 256` -> `(256, 512, 1024, 1024)` (and the decoder walks them in reverse).

The `dims` array used inside the encoder is actually `[dim * u for u in [1] + dim_mult]`, i.e. it has 5 entries; each consecutive pair `(in_dim, out_dim)` defines one stage.

### `temperal_downsample` schedule

A 3-element list of booleans (one per **non-final** stage). At stage `i`:

- `temperal_downsample[i] = False` -> spatial-only downsample (`H, W` halved, `T` unchanged).
- `temperal_downsample[i] = True`  -> spatiotemporal downsample (`H, W, T` all halved).
- The **last stage has no resample** (`down_flag = False` in WAN 2.2; the WAN 2.1 encoder loop similarly skips resample on the last iteration).

Both VAEs use `[False, True, True]`. Net effect: temporal `/4`, spatial `/8` from the conv stack.

The decoder mirrors this with `temperal_upsample = temperal_downsample[::-1] = [True, True, False]`.

### `num_res_blocks` and "mult"

`num_res_blocks` is how many `ResidualBlock`s sit in each encoder stage. The decoder uses **`num_res_blocks + 1`** per stage — both VAE families do this; it isn't a 2.1 vs. 2.2 difference. With the default `num_res_blocks = 2`, that means **2 residual blocks per encoder stage and 3 per decoder stage**.

A `ResidualBlock` is `RMSNorm -> SiLU -> CausalConv3d -> RMSNorm -> SiLU -> [Dropout] -> CausalConv3d` plus a 1x1 shortcut conv when in/out channels differ.

### `Resample` (WAN 2.1) vs. `Wan22Resample` (WAN 2.2)

Both are the parameterized resampling modules attached at the end of every non-final stage. They differ in **what they do with channels on upsample**:

| Mode | WAN 2.1 (`Resample`) | WAN 2.2 (`Wan22Resample`) |
|------|----------------------|----------------------------|
| `downsample2d` | `ZeroPad2d -> Conv2d(C->C, stride=2)` (channels preserved) | same |
| `downsample3d` | downsample2d + causal `time_conv(C->C, stride_t=2)` | same |
| `upsample2d` | `nearest-exact x2 -> Conv2d(C -> C/2)` (**channels halved**) | `nearest-exact x2 -> Conv2d(C->C)` (channels preserved) |
| `upsample3d` | upsample2d + causal `time_conv(C -> 2C)` then `[B, 2C, T, ...] -> [B, C, 2T, ...]` (channels halved) | same temporal trick + dim-preserving spatial upsample |

Consequence: in WAN 2.1, the decoder’s stage chain has to compensate for the channel-halving (you’ll see `if i in [1, 2, 3]: in_dim = in_dim // 2` in `Decoder3d`). In WAN 2.2, channel changes happen entirely inside the residual block chain, and the resamplers are pure spatial/temporal ops.

### `AvgDown3D` / `DupUp3D` (WAN 2.2 only)

Each WAN 2.2 stage is wrapped in a `Down_ResidualBlock` / `Up_ResidualBlock` that adds a **parameter-free shortcut path** in parallel to the main residual chain:

- **Down stage**: `AvgDown3D` reshapes `(B, C, T, H, W)` into per-block groups of `factor_t * factor_s * factor_s` voxels and takes a group-average; `factor_t = 2 if temperal_downsample else 1`, `factor_s = 2 if down_flag else 1`. The output of the stage is `main_chain(x) + avg_shortcut(x)`.
- **Up stage**: `DupUp3D` does the symmetric thing — repeat each input channel along the channel axis, then permute / reshape into a `(B, out_channels, T*factor_t, H*factor_s, W*factor_s)` block grid. With `first_chunk=True` it trims the leading `factor_t - 1` prefix frames so the very first decoded latent frame doesn’t produce phantom pre-roll.

Because they have **no trainable parameters**, they add zero state-dict keys — only the surrounding `ResidualBlock`s do.

WAN 2.1 has no such parallel shortcut path; each stage is just the residual chain followed (optionally) by a `Resample`.

### `patchify(x, p)` / `unpatchify(x, p)` (WAN 2.2 only)

A pixel-space, **parameter-free** rearrangement defined in `holocron/modules/vae/patchify.py`:

```python
# 5D (video) form
patchify(x, p):    "b c f (h q) (w r) -> b (c r q) f h w", q=p, r=p
unpatchify(x, p):  inverse
```

In words: take every non-overlapping `p x p` spatial tile and **stack the pixels into the channel axis**. With `p = 2`:

- `H` and `W` are halved.
- `C` is multiplied by `4` (`= p * p`).
- `T` and `B` are unchanged.

For WAN 2.2 with RGB input, `3 -> 12` channels and the encoder’s first conv accepts 12 channels (not 3). After the decoder’s last conv emits 12 channels, `unpatchify(x, 2)` puts them back into `3` channels with double the spatial extent.

This wrapper alone gives the extra 2x spatial compression on top of the conv stack’s 8x — yielding the headline **16x16 spatial stride** for WAN 2.2.

WAN 2.1 has **no such wrapper**: RGB feeds straight into a `CausalConv3d(3 -> dim, k=3, p=1)`.

### Latent normalization & scale

Both checkpoints come with per-channel mean/std for the latent space — these are constants the model expects you to use to map between "raw VAE output" and "normalized latent the DiT expects".

- **WAN 2.1**: the 16-element `latent_mean` / `latent_std` lists live in `wan21_vae.yaml`. The wrapper `Wan21VAE` builds `self.scale = [mean, 1/std]` and **passes it into the backbone**, but the existing `Wan21VAEBackbone.encode` returns a `DiagonalGaussianDistribution` **without** applying the scale (the normalization is done downstream by the pipeline when it consumes `posterior.mode()`).
- **WAN 2.2**: the 48-element lists live in `wan22_vae.yaml` and are registered as **non-persistent buffers** on the module. `Wan22VAEBackbone.encode` applies `mu = (mu - mean) * (1/std)` before returning, and `decode` applies the inverse before its own `conv1`. So callers always see and feed already-normalized latents.

### `DiagonalGaussianDistribution` vs. raw `mu`

In a vanilla VAE, the encoder predicts both a mean (`mu`) and a log-variance (`log_var`) per latent location. In WAN’s VAEs the encoder head emits `2 * z_dim` channels and these are split (`chunk(2, dim=1)`) into `mu` and `log_var`.

- **WAN 2.1** wraps them in a `DiagonalGaussianDistribution(parameters)` and returns the distribution. Inference takes `.mode()` (== `mu`) to get a deterministic latent.
- **WAN 2.2** discards `log_var` entirely inside `encode` and returns just (the scaled) `mu`. The reference checkpoint was trained with a Gaussian posterior head, but the inference pipeline never samples from it, so the 2.2 wrapper bakes the always-`mu` choice into `encode`.

### Causal feature cache and chunked encode

Both backbones expose a list `feat_cache` and a mutable `feat_idx = [0]` that gets passed through every `CausalConv3d`. Each conv stores its last `CACHE_T` input frames in the cache, so when you call the encoder again on the *next* chunk of frames, the conv can reach back into cache to satisfy its temporal kernel.

The actual encode loop is identical between 2.1 and 2.2:

```python
self._clear_cache()
t = x.shape[2]
num_chunks = 1 + (t - 1) // 4
for i in range(num_chunks):
    chunk = x[:, :, :1, :, :] if i == 0 else x[:, :, 1 + 4*(i-1) : 1 + 4*i, :, :]
    out = self.encoder(chunk, feat_cache=..., feat_idx=...)
```

So an input of `T = 121` pixel frames is processed as `1` leading frame + `30` chunks of `4` frames = `31` encoder calls, and produces `31` latent frames (one per encoder call, after the temporal `/4` downsample inside).

The decode loop processes **one latent frame at a time** and concatenates the outputs along the time axis.

---

## 2. Side-by-Side Architectural Comparison

### 2.1 Configuration table

| Aspect | WAN 2.1 VAE | WAN 2.2 VAE |
|---|---|---|
| Class | `Wan21VAE` (`kenobi/models/wan21/vae/model.py`) | `Wan22VAE` (`kenobi/models/wan22/vae/model.py`) |
| Backbone | `Wan21VAEBackbone` | `Wan22VAEBackbone` |
| Checkpoint file | `Wan2.1_VAE.pth` | `Wan2.2_VAE.pth` (196 keys, `strict=True`) |
| Latent channels (`z_dim`) | **16** | **48** (3x) |
| Spatial stride `(H, W)` | **8** | **16** (8x conv + 2x patchify) |
| Temporal stride `T` | **4** | **4** (same) |
| Pixel-edge wrapper | none | `patchify(x, 2)` / `unpatchify(x, 2)` |
| First/last conv I/O channels | `3 / 3` | `12 / 12` (because of patchify) |
| Encoder base width | `hidden_size = 96` | `enc_dim = 160` |
| Decoder base width | `hidden_size = 96` (symmetric) | `dec_dim = 256` (asymmetric, wider) |
| `dim_mult` | `[1, 2, 4, 4]` | `[1, 2, 4, 4]` |
| Encoder res blocks per stage | `num_res_blocks = 2` | `2` |
| Decoder res blocks per stage | `num_res_blocks + 1 = 3` | `num_res_blocks + 1 = 3` |
| `temperal_downsample` | `[False, True, True]` | `[False, True, True]` |
| Bottleneck attention | `Res -> Attn -> Res` (encoder + decoder middle) | same |
| Per-stage shortcut path | none (just the residual chain) | `Down_/Up_ResidualBlock` adds an `AvgDown3D` / `DupUp3D` parallel shortcut |
| Resample channel behavior | `upsample` halves channels (`C -> C/2`) | channel-preserving (`C -> C`) |
| Encoder head output | `2 * z_dim = 32` channels (mu + log_var) | `2 * z_dim = 96` channels (mu + log_var) |
| Top-level `conv1` | `CausalConv3d(32, 32, k=1)` | `CausalConv3d(96, 96, k=1)` |
| Top-level `conv2` | `CausalConv3d(16, 16, k=1)` | `CausalConv3d(48, 48, k=1)` |
| `encode` returns | `DiagonalGaussianDistribution(parameters)` | **scaled `mu` tensor** (log_var dropped) |
| Latent normalization | done **outside** the backbone (caller applies `mean`, `std`) | **baked into** `encode` / `decode` (`mu = (mu - mean) * (1/std)`) |
| Latent stats length | 16 | 48 |
| Causal feature cache | yes | yes |
| Chunked encode (`1 + 4k` frames) | yes | yes |
| Strict checkpoint loading | no (best-effort) | **yes** by default |

### 2.2 Block-level shape: encoder

```mermaid
flowchart LR
    subgraph WAN21["WAN 2.1 Encoder"]
        IN1["Input<br/>[B, 3, T, H, W]"] --> C1A["CausalConv3d<br/>3 -> 96, k=3"]
        C1A --> S0A["Stage 0<br/>96 -> 96<br/>2 ResBlocks +<br/>downsample2d"]
        S0A --> S1A["Stage 1<br/>96 -> 192<br/>2 ResBlocks +<br/>downsample3d"]
        S1A --> S2A["Stage 2<br/>192 -> 384<br/>2 ResBlocks +<br/>downsample3d"]
        S2A --> S3A["Stage 3<br/>384 -> 384<br/>2 ResBlocks<br/>(no resample)"]
        S3A --> MA["Middle<br/>Res -> Attn -> Res"]
        MA --> HA["Head<br/>RMSNorm -> SiLU -><br/>CausalConv3d(384 -> 32)"]
        HA --> CV1A["Top conv1<br/>CausalConv3d(32 -> 32, k=1)"]
        CV1A --> POSTA["chunk(2, dim=1)<br/>+ DiagonalGaussian"]
    end
```

```mermaid
flowchart LR
    subgraph WAN22["WAN 2.2 Encoder"]
        IN2["Input<br/>[B, 3, T, H, W]"] --> PAT["patchify(x, 2)<br/>[B, 12, T, H/2, W/2]"]
        PAT --> C1B["CausalConv3d<br/>12 -> 160, k=3"]
        C1B --> S0B["Stage 0 (Down_Res)<br/>160 -> 160<br/>2 ResBlocks + downsample2d<br/>+ AvgDown3D shortcut"]
        S0B --> S1B["Stage 1 (Down_Res)<br/>160 -> 320<br/>2 ResBlocks + downsample3d<br/>+ AvgDown3D shortcut"]
        S1B --> S2B["Stage 2 (Down_Res)<br/>320 -> 640<br/>2 ResBlocks + downsample3d<br/>+ AvgDown3D shortcut"]
        S2B --> S3B["Stage 3 (Down_Res)<br/>640 -> 640<br/>2 ResBlocks<br/>(no resample)"]
        S3B --> MB["Middle<br/>Res -> Attn -> Res"]
        MB --> HB["Head<br/>RMSNorm -> SiLU -><br/>CausalConv3d(640 -> 96)"]
        HB --> CV1B["Top conv1<br/>CausalConv3d(96 -> 96, k=1)"]
        CV1B --> POSTB["chunk(2, dim=1)<br/>discard log_var,<br/>scale mu"]
    end
```

### 2.3 Block-level shape: decoder

```mermaid
flowchart LR
    subgraph WAN21D["WAN 2.1 Decoder"]
        Z1["Latent<br/>[B, 16, T/4, H/8, W/8]"] --> CV2A["Top conv2<br/>CausalConv3d(16 -> 16, k=1)"]
        CV2A --> DC1A["decoder.conv1<br/>CausalConv3d(16 -> 384, k=3)"]
        DC1A --> DMA["Middle<br/>Res -> Attn -> Res"]
        DMA --> DS0A["Stage 0<br/>384 -> 384<br/>3 ResBlocks +<br/>upsample3d (C halves)"]
        DS0A --> DS1A["Stage 1<br/>192 -> 192<br/>3 ResBlocks +<br/>upsample3d (C halves)"]
        DS1A --> DS2A["Stage 2<br/>96 -> 96<br/>3 ResBlocks +<br/>upsample2d (C halves)"]
        DS2A --> DS3A["Stage 3<br/>48 -> 96<br/>3 ResBlocks<br/>(no resample)"]
        DS3A --> DHA["Head<br/>RMSNorm -> SiLU -><br/>CausalConv3d(96 -> 3)"]
        DHA --> OUT1["Output<br/>[B, 3, T, H, W]"]
    end
```

> Note on WAN 2.1 decoder dim walk: because each `upsample*d` halves channels, the decoder’s residual chain compensates by reading `in_dim // 2` on the post-upsample stages (see the `if i in [1, 2, 3]` branch in `Decoder3d`). The widths above show the per-stage output channels.

```mermaid
flowchart LR
    subgraph WAN22D["WAN 2.2 Decoder"]
        Z2["Latent (scaled)<br/>[B, 48, T/4, H/16, W/16]"] --> CV2B["Top conv2<br/>CausalConv3d(48 -> 48, k=1)"]
        CV2B --> DC1B["decoder.conv1<br/>CausalConv3d(48 -> 1024, k=3)"]
        DC1B --> DMB["Middle<br/>Res -> Attn -> Res"]
        DMB --> DS0B["Stage 0 (Up_Res)<br/>1024 -> 1024<br/>3 ResBlocks + upsample3d<br/>+ DupUp3D shortcut"]
        DS0B --> DS1B["Stage 1 (Up_Res)<br/>1024 -> 1024<br/>3 ResBlocks + upsample3d<br/>+ DupUp3D shortcut"]
        DS1B --> DS2B["Stage 2 (Up_Res)<br/>1024 -> 512<br/>3 ResBlocks + upsample2d<br/>+ DupUp3D shortcut"]
        DS2B --> DS3B["Stage 3 (Up_Res)<br/>512 -> 256<br/>3 ResBlocks<br/>(no resample)"]
        DS3B --> DHB["Head<br/>RMSNorm -> SiLU -><br/>CausalConv3d(256 -> 12)"]
        DHB --> UNP["unpatchify(x, 2)<br/>[B, 3, T, H, W]"]
        UNP --> OUT2["Output"]
    end
```

### 2.4 What actually differs (one-line summary)

```mermaid
flowchart TB
    A["Same family:<br/>3D causal conv VAE,<br/>(False, True, True) downsample,<br/>causal feat cache,<br/>chunked encode (1 + 4k frames),<br/>z_dim*2 head -> mu, log_var"]

    A --> D1["+ patchify/unpatchify wrapper<br/>(2x2 pixel rearrange)"]
    A --> D2["+ Down_/Up_ResidualBlock<br/>with AvgDown3D / DupUp3D shortcut"]
    A --> D3["+ asymmetric widths<br/>(enc=160, dec=256 vs symmetric 96)"]
    A --> D4["+ wider latent (z=48 vs z=16)"]
    A --> D5["+ baked-in scale<br/>(encode returns mu directly)"]
    A --> D6["+ channel-preserving Wan22Resample<br/>(vs channel-halving Resample)"]

    D1 --> W22["WAN 2.2 VAE"]
    D2 --> W22
    D3 --> W22
    D4 --> W22
    D5 --> W22
    D6 --> W22

    style A fill:#fff3e0,stroke:#E65100
    style W22 fill:#e8f5e9,stroke:#2E7D32
```

### 2.5 Diff-style overlay: shared core + WAN 2.2 additions

The diagram below draws the **shared 3D causal-VAE core** as a single pipeline (encode on top, decode on bottom) and **overlays the WAN 2.2 additions/modifications in color**:

- ![#cfd8dc](https://placehold.co/12/cfd8dc/cfd8dc.png) **Core** (gray) — present and behaviorally identical in both 2.1 and 2.2.
- ![#a5d6a7](https://placehold.co/12/a5d6a7/a5d6a7.png) **+ Added in 2.2** (green) — modules / steps that simply do not exist in 2.1.
- ![#ffcc80](https://placehold.co/12/ffcc80/ffcc80.png) **~ Modified in 2.2** (orange) — same role as in 2.1 but different behavior (channels, widths, what gets returned, etc.).

```mermaid
flowchart TB
    classDef core fill:#cfd8dc,stroke:#37474F,color:#000
    classDef add22 fill:#a5d6a7,stroke:#1B5E20,color:#000,stroke-width:2px
    classDef mod22 fill:#ffcc80,stroke:#E65100,color:#000,stroke-width:2px

    %% ============== ENCODE PATH ==============
    subgraph ENC["Encode path"]
        direction TB
        EIN["Input video<br/>[B, 3, T, H, W]"]:::core
        EPATCH["+ patchify x, 2<br/>[B, 12, T, H/2, W/2]<br/><i>2.2 only</i>"]:::add22
        ECONV1["encoder.conv1<br/>~ 2.1: 3 -> 96<br/>~ 2.2: 12 -> 160"]:::mod22
        ESTAGES["Encoder stages 0-3<br/>(2 ResBlocks each, dim_mult=[1,2,4,4],<br/>temperal_downsample=[F,T,T])"]:::core
        ESHORT["+ AvgDown3D shortcut<br/>parallel to each stage<br/>parameter-free<br/><i>2.2 only</i>"]:::add22
        EWIDTH["~ Stage widths<br/>2.1: 96 -> 192 -> 384 -> 384<br/>2.2: 160 -> 320 -> 640 -> 640"]:::mod22
        EMID["Middle: Res -> Attn -> Res<br/>causal feature cache"]:::core
        EHEAD["Head: RMSNorm -> SiLU -><br/>CausalConv3d(out -> 2*z_dim)<br/>~ 2.1: -> 32, 2.2: -> 96"]:::mod22
        ETOP["Top conv1: CausalConv3d(2*z, 2*z, k=1)<br/>chunk(2, dim=1) -> mu, log_var"]:::core
        EDIST["~ 2.1: wrap in DiagonalGaussianDistribution<br/>scale NOT applied (caller's job)"]:::mod22
        EBAKE["+ 2.2: discard log_var,<br/>apply mu = (mu - mean) * (1/std)<br/><i>baked scale</i>"]:::add22
        EOUT["~ encode return<br/>2.1: DiagonalGaussianDistribution<br/>2.2: scaled mu tensor"]:::mod22

        EIN --> EPATCH --> ECONV1 --> ESTAGES
        ESTAGES -.parallel.- ESHORT
        ESTAGES --> EWIDTH --> EMID --> EHEAD --> ETOP
        ETOP --> EDIST
        ETOP --> EBAKE
        EDIST --> EOUT
        EBAKE --> EOUT
    end

    %% ============== LATENT ==============
    LAT["Latent<br/>2.1: [B, 16, T/4, H/8, W/8]<br/>2.2: [B, 48, T/4, H/16, W/16]"]:::mod22
    EOUT --> LAT

    %% ============== DECODE PATH ==============
    subgraph DEC["Decode path"]
        direction TB
        DIN["Latent input"]:::core
        DBAKE["+ 2.2: invert scale<br/>z = z / (1/std) + mean<br/><i>baked unscale</i>"]:::add22
        DCV2["Top conv2: CausalConv3d(z, z, k=1)"]:::core
        DCONV1["decoder.conv1<br/>z -> dim * dim_mult[-1]<br/>~ 2.1: 16 -> 384, 2.2: 48 -> 1024"]:::mod22
        DMID["Middle: Res -> Attn -> Res"]:::core
        DSTAGES["Decoder stages 0-3<br/>(3 ResBlocks each,<br/>temperal_upsample=[T,T,F])"]:::core
        DSHORT["+ DupUp3D shortcut<br/>parallel to each stage<br/>(first_chunk trims prefix)<br/><i>2.2 only</i>"]:::add22
        DRES["~ Resample inside stages<br/>2.1: upsample halves channels (C -> C/2)<br/>2.2: channel-preserving (C -> C)"]:::mod22
        DWIDTH["~ Stage widths<br/>2.1: 384 -> 192 -> 96 -> 96<br/>2.2: 1024 -> 1024 -> 512 -> 256"]:::mod22
        DHEAD["Head: RMSNorm -> SiLU -><br/>CausalConv3d(out -> last_C)<br/>~ 2.1: -> 3, 2.2: -> 12"]:::mod22
        DUNPATCH["+ unpatchify x, 2<br/>[B, 12, T, H/2, W/2] -> [B, 3, T, H, W]<br/><i>2.2 only</i>"]:::add22
        DOUT["Output video<br/>[B, 3, T, H, W]"]:::core

        DIN --> DBAKE --> DCV2 --> DCONV1 --> DMID --> DSTAGES
        DSTAGES -.parallel.- DSHORT
        DSTAGES --> DRES --> DWIDTH --> DHEAD --> DUNPATCH --> DOUT
    end

    LAT --> DIN
```

#### How to read it

- Follow the **gray** boxes top-to-bottom and you have the WAN 2.1 pipeline, end to end.
- Replace each **orange** box with its 2.2 variant (different channels / widths / return type) and **insert** every **green** box in line, and you have the WAN 2.2 pipeline.
- The two `parallel` dashed edges (`ESHORT`, `DSHORT`) represent the parameter-free `AvgDown3D` / `DupUp3D` shortcut paths that run **alongside** each stage’s residual chain, summing back at the stage output. WAN 2.1 has nothing on these dashed edges.

#### Diff cheat sheet

| Change kind | Where it shows up | Net effect |
|---|---|---|
| **Add** `patchify(x, 2)` / `unpatchify(x, 2)` | very first / very last step | extra 2x spatial stride; first/last conv now 12 ch, not 3 |
| **Add** `AvgDown3D` / `DupUp3D` shortcut | parallel to every stage | parameter-free identity-like residual; main chain only learns the *delta* |
| **Add** baked scale apply / invert | end of `encode`, start of `decode` | callers always see normalized latents; no external normalization step |
| **Mod** encoder/decoder base widths | every stage’s channel count | enc 96 -> 160 (+67%), dec 96 -> 256 (+167%); asymmetric |
| **Mod** `Resample` -> `Wan22Resample` | inside every up stage | upsamplers preserve channels; channel changes happen in the residual chain |
| **Mod** head output channels | encoder head and decoder head | 32 vs 96 (`2 * z_dim`), 3 vs 12 (RGB-packed pre-unpatchify) |
| **Mod** `encode` return type | top-level wrapper | `DiagonalGaussianDistribution` -> raw scaled `mu` tensor (`log_var` discarded) |

Everything **not** colored is bit-for-bit shared design: causal 3D conv stack, `dim_mult = [1, 2, 4, 4]`, `temperal_downsample = [False, True, True]`, decoder uses `num_res_blocks + 1 = 3` blocks per stage, `Res -> Attn -> Res` middle, `RMSNorm`, the `1 + (T-1)/4` chunked encode loop, and the per-frame decode loop with causal feature cache.

---

## 3. Side-by-Side Tensor Shape Trace

We use the **same pixel input** for both networks so the only thing that changes is the architecture:

> Input: `x = [B=1, C=3, T=121, H=704, W=1280]`
> (RGB video, 121 frames at 1280x704)

### 3.1 Encode — top-level wrapper

```mermaid
flowchart TB
    INX["Pixel input<br/>[1, 3, 121, 704, 1280]"]

    subgraph W21E["WAN 2.1 encode (Wan21VAE.encode)"]
        INX --> E1A["Wan21VAEBackbone.encode(x, scale=[mean, 1/std])<br/>(scale is passed but not applied here)"]
        E1A --> E2A["return DiagonalGaussianDistribution(parameters)<br/>parameters: [1, 32, 31, 88, 160]<br/>(caller .mode() and external normalize)"]
    end

    subgraph W22E["WAN 2.2 encode (Wan22VAE.encode)"]
        INX --> E1B["patchify(x, 2)<br/>[1, 12, 121, 352, 640]"]
        E1B --> E2B["Wan22VAEBackbone.encode(x, scale=[mean, 1/std])<br/>(scale applied internally)"]
        E2B --> E3B["return scaled mu<br/>[1, 48, 31, 44, 80]"]
    end

    style W21E fill:#e3f2fd,stroke:#1565C0
    style W22E fill:#e8f5e9,stroke:#2E7D32
```

### 3.2 Encode — chunk loop

The chunked encode loop is **identical**: 1 leading frame + `(T - 1) / 4 = 30` blocks of 4 frames -> `1 + 30 = 31` encoder calls -> 31 latent frames.

| iter `i` | input chunk shape (after patchify for 2.2) | output shape (one latent frame) |
|---|---|---|
| | **WAN 2.1** / **WAN 2.2** | **WAN 2.1** / **WAN 2.2** |
| 0 | `[1, 3, 1, 704, 1280]` / `[1, 12, 1, 352, 640]` | `[1, 32, 1, 88, 160]` / `[1, 96, 1, 44, 80]` |
| 1 | `[1, 3, 4, 704, 1280]` / `[1, 12, 4, 352, 640]` | `[1, 32, 1, 88, 160]` / `[1, 96, 1, 44, 80]` |
| 2 | `[1, 3, 4, 704, 1280]` / `[1, 12, 4, 352, 640]` | `[1, 32, 1, 88, 160]` / `[1, 96, 1, 44, 80]` |
| ... | ... | ... |
| 30 | `[1, 3, 4, 704, 1280]` / `[1, 12, 4, 352, 640]` | `[1, 32, 1, 88, 160]` / `[1, 96, 1, 44, 80]` |
| concat | `cat(outs, dim=2)` | `[1, 32, 31, 88, 160]` / `[1, 96, 31, 44, 80]` |

### 3.3 Encode — inside one chunk (per-stage shapes for the 4-frame chunks `i >= 1`)

| Stage | WAN 2.1 — chunk shape | WAN 2.2 — chunk shape |
|-------|------------------------|------------------------|
| Input chunk | `[1, 3, 4, 704, 1280]` | `[1, 12, 4, 352, 640]` (after patchify) |
| `encoder.conv1` | `[1, 96, 4, 704, 1280]` | `[1, 160, 4, 352, 640]` |
| Stage 0 (spatial /2 only) | `[1, 96, 4, 352, 640]` | `[1, 160, 4, 176, 320]` |
| Stage 1 (T /2, spatial /2) | `[1, 192, 2, 176, 320]` | `[1, 320, 2, 88, 160]` |
| Stage 2 (T /2, spatial /2) | `[1, 384, 1, 88, 160]` | `[1, 640, 1, 44, 80]` |
| Stage 3 (no resample) | `[1, 384, 1, 88, 160]` | `[1, 640, 1, 44, 80]` |
| Middle (Res-Attn-Res) | `[1, 384, 1, 88, 160]` | `[1, 640, 1, 44, 80]` |
| Head -> CausalConv3d(`out` -> `2*z`) | `[1, 32, 1, 88, 160]` | `[1, 96, 1, 44, 80]` |

> The `i = 0` chunk is just the leading single pixel frame and produces a single latent frame — same shape for `T = 1` instead of 4 in, 1 out.

### 3.4 After the chunk loop — `mu`/scale

| Step | WAN 2.1 | WAN 2.2 |
|------|---------|---------|
| concat all chunk outputs | `[1, 32, 31, 88, 160]` | `[1, 96, 31, 44, 80]` |
| top-level `conv1(2*z, 2*z, k=1)` | `[1, 32, 31, 88, 160]` | `[1, 96, 31, 44, 80]` |
| `chunk(2, dim=1)` | `mu, log_var` each `[1, 16, 31, 88, 160]` | `mu, log_var` each `[1, 48, 31, 44, 80]` |
| Distribution / scale | wrap in `DiagonalGaussianDistribution`; **no scale applied here** | discard `log_var`; `mu = (mu - mean) * (1/std)` |
| **`encode` return** | `DiagonalGaussianDistribution(parameters=[1,32,31,88,160])` | `mu` tensor `[1, 48, 31, 44, 80]` |

Caller side (the pipeline) for **WAN 2.1** then runs `posterior.mode() -> [1, 16, 31, 88, 160]` and applies `(latent - mean[:, None, None, None]) / std[:, None, None, None]` itself before feeding the DiT.

### 3.5 Decode — top-level wrapper

```mermaid
flowchart TB
    subgraph W21D["WAN 2.1 decode (Wan21VAE.decode)"]
        IN1["Latent input<br/>[1, 16, 31, 88, 160]"] --> D1A["Wan21VAEBackbone.decode(z, scale=[mean, 1/std])<br/>z = z / (1/std) + mean<br/>(inverse scale applied here)"]
        D1A --> D2A["per-frame decode loop<br/>(31 iterations, concat along T)"]
        D2A --> D3A["Output: [1, 3, 121, 704, 1280]"]
    end

    subgraph W22D["WAN 2.2 decode (Wan22VAE.decode)"]
        IN2["Latent input (already scaled)<br/>[1, 48, 31, 44, 80]"] --> D1B["Wan22VAEBackbone.decode(z, scale=[mean, 1/std])<br/>z = z / (1/std) + mean<br/>(inverse scale applied internally)"]
        D1B --> D2B["per-frame decode loop<br/>(31 iterations,<br/>first_chunk=True on i=0)"]
        D2B --> D3B["unpatchify(x, 2)<br/>[1, 3, 121, 704, 1280]"]
        D3B --> D4B["Output"]
    end

    style W21D fill:#e3f2fd,stroke:#1565C0
    style W22D fill:#e8f5e9,stroke:#2E7D32
```

### 3.6 Decode — inside one latent-frame iteration

| Stage | WAN 2.1 — per-iteration shape | WAN 2.2 — per-iteration shape |
|-------|--------------------------------|--------------------------------|
| Latent slice `z[:, :, i:i+1]` | `[1, 16, 1, 88, 160]` | `[1, 48, 1, 44, 80]` |
| `conv2(z, k=1)` (top-level) | `[1, 16, 1, 88, 160]` | `[1, 48, 1, 44, 80]` |
| `decoder.conv1(z -> dim*dim_mult[-1])` | `[1, 384, 1, 88, 160]` | `[1, 1024, 1, 44, 80]` |
| Middle (Res-Attn-Res) | `[1, 384, 1, 88, 160]` | `[1, 1024, 1, 44, 80]` |
| Stage 0 (T x2, spatial x2) | `[1, 192, 2, 176, 320]` (channels halved by `upsample3d`) | `[1, 1024, 2, 88, 160]` (channel-preserving) |
| Stage 1 (T x2, spatial x2) | `[1, 96, 4, 352, 640]` | `[1, 1024, 4, 176, 320]` |
| Stage 2 (spatial x2 only) | `[1, 96, 4, 704, 1280]` | `[1, 512, 4, 352, 640]` |
| Stage 3 (no resample) | `[1, 96, 4, 704, 1280]` | `[1, 256, 4, 352, 640]` |
| Head -> `CausalConv3d(... -> out)` | `[1, 3, 4, 704, 1280]` | `[1, 12, 4, 352, 640]` |
| `first_chunk` trim (i = 0 only) | n/a | `[1, 12, 1, 352, 640]` (drops `factor_t - 1 = 1` prefix frame) |

> Why the per-iteration `T` ratio is "1 in, 4 out" (or 1-in-1-out on the very first iteration): `DupUp3D` (and the `upsample3d` time conv) doubles `T` at two of the three up stages, so a single latent frame fans out to `2 * 2 = 4` pixel frames, except the very first decode where `first_chunk=True` strips the duplicated prefix to yield a single leading pixel frame.

### 3.7 Decode — concatenated output

| Step | WAN 2.1 | WAN 2.2 |
|------|---------|---------|
| concat 31 per-iteration outputs along `T` | `[1, 3, 121, 704, 1280]` | `[1, 12, 121, 352, 640]` |
| `unpatchify(x, 2)` | n/a | `[1, 3, 121, 704, 1280]` |
| **decode return** | `[1, 3, 121, 704, 1280]` | `[1, 3, 121, 704, 1280]` |

> Frame count math for `T = 121`: iter 0 contributes 1 frame, iters 1–30 contribute 4 frames each -> `1 + 30 * 4 = 121`. Matches the input.

### 3.8 Compression accounting (volume in elements)

For the same input volume `1 * 3 * 121 * 704 * 1280 = 326,922,240` elements:

| | WAN 2.1 latent | WAN 2.2 latent |
|---|---|---|
| Shape | `[1, 16, 31, 88, 160]` | `[1, 48, 31, 44, 80]` |
| Elements | `6,991,360` | `5,245,440` |
| Volume ratio (pixel : latent) | `~46.7x` | `~62.3x` |
| Channel expansion | `3 -> 16` (5.3x) | `3 -> 48` (16x) |
| Spatial reduction | `H, W /8 each` (`/64` overall) | `H, W /16 each` (`/256` overall) |
| Temporal reduction | `T /4` (`1 + (T-1)/4` exactly) | same |

The 2.2 design **trades 3x more channels for 4x harder spatial compression**, netting ~33% smaller latent volume.

---

## 4. Why each difference exists

A short rationale for each delta:

- **`patchify(x, 2)` wrapper.** Lets the conv stack stay at 8x spatial stride (3 stages of `/2`) while still producing a 16x16 stride latent. Folding pixels into channels first means the conv stack spends its parameters on the channel axis instead of needing a 4th downsample stage.
- **48 latent channels.** Compensates for the harsher 16x16x4 compression. The latent tensor is still smaller in volume than 2.1’s, but each token carries 3x more information so a single token is a much richer summary of its receptive field.
- **Asymmetric widths (enc 160, dec 256).** Reconstruction is the harder direction under aggressive compression, so 2.2 spends more decoder capacity than encoder capacity. WAN 2.1 is symmetric at 96/96 because its compression is mild enough that a smaller decoder works.
- **`AvgDown3D` / `DupUp3D` shortcut.** A parameter-free, structure-aware identity shortcut at every stage. `AvgDown3D` is essentially "average-pool then channel mix"; `DupUp3D` is the symmetric "channel split then duplicate." This is a residual signal that the main residual chain has to learn to **modify**, not learn to **reconstruct from scratch** — a strong inductive bias for autoencoding.
- **Channel-preserving `Wan22Resample`.** With the `Down_/Up_ResidualBlock` wrapper providing the explicit shortcut, the resample no longer has to also handle channel changes. Channel changes happen entirely inside the residual chain; the resample is now a pure spatial/temporal op. WAN 2.1 didn’t have this wrapper, so its `Resample` had to do double duty (resample + channel halving).
- **Baked latent scale + scaled `mu` return.** The reference 2.2 training/inference pipeline always uses `mu` (not a sample) and always normalizes with the per-channel stats, so 2.2 just compiles those two facts into `encode` / `decode`. This makes the API safer (no caller can forget to normalize) and lets `WanTI2V` write `vae.encode(image)` directly without duplicating the normalization code that lives in `WANT2V`/`WANI2V`.

---

## 5. Pointers to source code

| What | File |
|------|------|
| WAN 2.1 backbone | `kenobi/models/wan21/vae/backbones/wan_vae_backbone.py` |
| WAN 2.1 wrapper | `kenobi/models/wan21/vae/model.py` |
| WAN 2.2 backbone | `kenobi/models/wan22/vae/backbone.py` |
| WAN 2.2 wrapper | `kenobi/models/wan22/vae/model.py` |
| Shared `Encoder3d` / `Decoder3d` (used by 2.1) | `holocron/holocron/modules/vae/encoder_decoder.py` |
| `Resample` (used by 2.1) | `holocron/holocron/modules/vae/resampling.py` |
| `Wan22Resample`, `AvgDown3D`, `DupUp3D`, `Down_/Up_ResidualBlock` (used by 2.2) | `holocron/holocron/modules/vae/down_up_residual.py` |
| `patchify` / `unpatchify` (used by 2.2) | `holocron/holocron/modules/vae/patchify.py` |
| `CausalConv3d`, `CACHE_T`, `RMSNorm`, `ResidualBlock`, `AttentionBlock` | `holocron/holocron/modules/vae/{causal_conv,normalization,residual,attention}.py` |
| WAN 2.1 VAE config | `kenobi/configs/model/vae/wan21_vae.yaml` (+ `vae_base.yaml`) |
| WAN 2.2 VAE config | `kenobi/configs/model/vae/wan22_vae.yaml` |

For the WAN 2.2 VAE in the broader pipeline context, see also [`docs/model architectures/WAN_2.2-ti2v_5b/03_vae_architecture.md`](WAN_2.2-ti2v_5b/03_vae_architecture.md). For the WAN 2.1 VAE see [`docs/model architectures/WAN_2.1-t2v_1.3b/017.5 WAN 1.3B VAE.md`](WAN_2.1-t2v_1.3b/017.5%20WAN%201.3B%20VAE.md) (note: that doc cites `dim = 128`, but the actual config and code use `hidden_size = 96` — the values in the present comparison reflect the code).
