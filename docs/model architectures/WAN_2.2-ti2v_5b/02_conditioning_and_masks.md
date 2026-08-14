# 02 — Conditioning and Masks

This document explains how the two conditioning signals — text and image — are generated and prepared before they enter the DiT backbone of WAN 2.2 TI2V-5B. Unlike WAN 2.1 I2V-14B, which uses a **dual-stream** cross-attention (text + CLIP image tokens), the 2.2 pipeline has a **single-stream** text-only cross-attention, and image conditioning is handled entirely in VAE latent space via a mask-based re-injection step and a mask-derived per-token timestep.

## Overview

```mermaid
flowchart LR
    subgraph TEXT_PATH ["Text Path"]
        T_IN["Positive Prompt"] --> T5a["T5 UMT5-XXL"]
        T5a -- "[L_text, 4096]" --> TXT_MLP["text_embedding MLP"]
        TXT_MLP -- "[L_text, 3072]" --> DIT_T["-> DiT text cross-attn (conditional)"]

        N_IN["WAN22_SAMPLE_NEG_PROMPT"] --> T5b["T5 UMT5-XXL"]
        T5b -- "[L_null, 4096]" --> TXT_MLP2["text_embedding MLP"]
        TXT_MLP2 -- "[L_null, 3072]" --> DIT_N["-> DiT (CFG uncond)"]
    end

    subgraph IMAGE_PATH ["Image Path (I2V only)"]
        I_IN["Input Image<br/>[3, H, W]"] --> PREP["_pixel_to_latent_image<br/>bicubic resize + center crop<br/>[1, 3, 1, oh, ow]"]
        PREP --> VAE_ENC["Wan2.2 VAE.encode<br/>-> z [1, 48, 1, oh/16, ow/16]"]
        VAE_ENC --> CONDL["cond_latent<br/>slot 0 = z; slots 1..T-1 = 0"]
        CONDL --> REINJ["Mask re-injection<br/>latent = (1-mask2)*cond + mask2*latent"]
    end

    subgraph MASK_PATH ["Mask and per-token timestep"]
        NOISE_SH["[noise]"] --> ML["masks_like([noise], zero=use_mask)"]
        ML --> M1["mask1 (unused here)"]
        ML --> M2["mask2: [48, T, H, W]<br/>slot 0 = 0 for I2V, else 1"]
        M2 --> PTS["per-token timestep<br/>mask2[0][:, ::2, ::2] * t -> [1, seq_len]"]
        M2 --> REINJ
    end

    PTS -- "per-token AdaLN-Zero" --> DIT_T

    style TEXT_PATH fill:#e8f5e9,stroke:#2E7D32
    style IMAGE_PATH fill:#fce4ec,stroke:#C62828
    style MASK_PATH fill:#fff3e0,stroke:#E65100
```

---

## 1. Text Encoding: UMT5-XXL

### Architecture

Identical to WAN 2.1. The Wan2.2 TI2V-5B pipeline reuses `kenobi.models.wan21.t5.T5EncoderModel` (no new encoder class); the checkpoint is the same UMT5-XXL encoder-only model:

| Parameter | Value |
|-----------|-------|
| Vocabulary | 256,384 tokens |
| Model dim | 4096 |
| FFN dim | 10,240 |
| Heads | 64 |
| Layers | 24 |
| Positional encoding | T5 relative position bias (bidirectional, 32 buckets) |
| Max tokens | 512 |
| Precision | bfloat16 |

### Encoding Pipeline

**Source:** `kenobi/models/wan22/ti2v.py` -> `WanTI2V.encode_text` and `_t2v` / `_i2v`.

```python
context = self.encode_text([input_prompt])       # [[L_text, 4096]]
context_null = self.encode_text([neg_prompt])    # [[L_null, 4096]]
if offload_model:
    self.text_encoder.model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
context = [t.to(dit_dev) for t in context]
context_null = [t.to(dit_dev) for t in context_null]
```

The encoder returns a list of per-sample tensors trimmed to the actual token count. Padding to `text_len = 512` is added inside the DiT backbone's `forward`:

```python
context = self.text_embedding(
    torch.stack(
        [torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]
    )
)
```

### T5 -> DiT Projection

Inside `Wan22DiTBackbone`, the raw T5 features are projected from 4096 to the DiT hidden dim (3072) via a 2-layer MLP with GELU activation:

```python
# text_embedding: nn.Sequential(Linear(4096, 3072), GELU(approximate="tanh"), Linear(3072, 3072))
context = self.text_embedding(torch.stack([padded contexts]))  # [1, 512, 3072]
```

The projected context enters every DiT layer as the K / V source for a standard **single-stream** cross-attention (see [04 — DiT Architecture](04_dit_architecture.md)). There is no `img_emb` module and no `k_img` / `v_img` / `norm_k_img` projections — the DiT's cross-attention knows only about text.

### Negative Prompt: `WAN22_SAMPLE_NEG_PROMPT`

WAN 2.2 ships a stock Chinese-language negative prompt used whenever the caller passes `neg_prompt=""` (the default). It lives in `kenobi/models/wan22/utils.py`:

```python
WAN22_SAMPLE_NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，"
    "作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
```

Translated roughly: "lurid colour tone, overexposed, static, blurry details, subtitles, style, artwork, painting, picture, still, overall grayish, worst quality, low quality, JPEG compression artifacts, ugly, mutilated, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, still motionless image, cluttered background, three legs, crowded background, walking backwards". This mirrors the reference Wan2.2 repo verbatim so behaviour is identical.

### Classifier-Free Guidance (CFG)

At inference, each denoising step runs the DiT **twice** (when `guide_scale > 1.0`):

1. **Conditional pass:** text = positive prompt context.
2. **Unconditional pass:** text = negative prompt context.

The final prediction is:

```python
noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
```

With `guide_scale = 5.0` (default), the model amplifies the difference between guided and unguided predictions, producing sharper, more prompt-adherent videos. **The image conditioning does not vary between the two passes** — the mask-based re-injection and per-token timestep are identical in both forward calls; only the text context differs.

---

## 2. Image Conditioning (I2V Only)

The I2V pathway is not an extra encoder — it is a combination of:

1. A VAE encode of the input image (one temporal slot).
2. A `cond_latent` tensor that pins that slot in place.
3. A `mask2` tensor that controls both *where* the conditioning is re-applied and *how* the per-token timestep is built.

No CLIP. No channel concatenation on the DiT input.

### 2.1 Image Preprocessing: `_pixel_to_latent_image`

**Source:** `kenobi/models/wan22/ti2v.py` -> `_pixel_to_latent_image`.

```python
def _pixel_to_latent_image(image, ow, oh, device):
    # 1) canonicalise to [3, H, W] float32 in [-1, 1]
    if image.dim() == 4: image = image[0]
    if image.dtype != torch.float32: image = image.float()
    if image.max() > 1.5: image = image / 255.0 * 2.0 - 1.0

    # 2) bicubic resize so the shorter side covers the target, then center-crop
    _, ih, iw = image.shape
    scale = max(ow / iw, oh / ih)
    image = F.interpolate(image.unsqueeze(0), size=(round(ih*scale), round(iw*scale)),
                          mode="bicubic", align_corners=False)[0]
    x1 = (image.shape[2] - ow) // 2
    y1 = (image.shape[1] - oh) // 2
    image = image[:, y1:y1+oh, x1:x1+ow]

    # 3) clamp and shape to [B=1, C=3, F=1, H, W] for the VAE encoder
    return image.clamp_(-1., 1.).unsqueeze(0).unsqueeze(2).to(device=device)
```

The target `(ow, oh)` comes from `best_output_size`, which snaps the output to multiples of `(dw, dh) = (patch_w * vae_stride_w, patch_h * vae_stride_h) = (2*16, 2*16) = (32, 32)` while budgeting `max_area = 1280 * 704` and staying as close as possible to the input aspect ratio.

### 2.2 VAE Encode

The VAE receives a single-frame clip and returns a single-temporal-slot latent:

```python
with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
    with torch.no_grad():
        z = self.vae.encode(pixel_cond.to(dtype=self.vae.dtype))
# z shape: [1, 48, 1, oh/16, ow/16]   (already scaled by [mean, 1/std])
```

The DiT is parked on CPU during this encode (when both live on the same CUDA device) to free HBM for the VAE. See [03 — VAE Architecture](03_vae_architecture.md) for encode-path internals.

### 2.3 Building `cond_latent`

The VAE output is placed at temporal slot 0 of a zero-initialised latent-shape tensor on the **DiT device**:

```python
cond_first = z[:, :, 0, :, :].squeeze(0).to(dit_dev).to(dtype=torch.float32)
cond_latent = torch.zeros_like(noise)          # [48, t_lat, h_lat, w_lat]
cond_latent[:, 0, :, :] = cond_first
```

`cond_latent` is what gets re-injected every step.

### 2.4 `masks_like`: Building the Re-injection Mask

**Source:** `kenobi/models/wan22/utils.py`.

`masks_like` returns a two-mask tuple shaped like the latent. Only `mask2` is used at inference; `mask1` is reserved for the training path (log-normal scaling of `u[:, 0]` under a random `generator`).

```python
def masks_like(tensor, zero=False, generator=None, p=0.2):
    out1 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]
    out2 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]

    if zero:
        if generator is not None:
            # training: 20% chance to scale slot 0 with a lognormal and zero mask2 slot 0
            ...
        else:
            # inference: always zero slot 0
            for u, v in zip(out1, out2):
                u[:, 0] = torch.zeros_like(u[:, 0])
                v[:, 0] = torch.zeros_like(v[:, 0])
    return out1, out2
```

At inference, in I2V mode (`use_mask=True`), every element of `mask2` is `1` **except** the first temporal slot which is `0`:

```
mask2[:, 0, :, :] = 0      # the first latent frame is "clean" and held at z
mask2[:, 1:, :, :] = 1     # all other frames are noisy
```

In T2V mode `use_mask=False` and `mask2` is all ones; no re-injection happens.

### 2.5 The Re-injection Formula

```python
# Before the first step
if use_mask:
    latent = (1.0 - mask2_tensor) * cond_latent + mask2_tensor * latent

# After every scheduler step
latent = scheduler.step(noise_pred, t, latent).squeeze(0)
if use_mask:
    latent = (1.0 - mask2_tensor) * cond_latent + mask2_tensor * latent
```

Because `mask2[:, 0] = 0`, the first temporal slot is *always* replaced by `cond_latent[:, 0]` (i.e. the VAE-encoded image); the remaining slots `1..t_lat-1` are untouched by the re-injection and evolve normally under the scheduler. This is the entire I2V conditioning mechanism.

---

## 3. The Mask-Derived Per-Token Timestep

The 2.2 DiT does not take a single scalar `t`; it takes `[B, seq_len]` per-token timesteps. The pipeline builds those per-token timesteps **directly from `mask2`**, so the DiT is told (token-by-token) which tokens are clean.

**Source:** `kenobi/models/wan22/ti2v.py` -> `_run_denoise`.

```python
patch_h, patch_w = self.dit.patch_size[1], self.dit.patch_size[2]   # (2, 2)

for t in tqdm(timesteps, desc="Wan2.2 TI2V denoise"):
    # mask2_tensor has shape [48, t_lat, h_lat, w_lat].
    # We only need one channel (index 0) and we subsample by (patch_h, patch_w)
    # because the DiT patchifies spatial dims by (2, 2).
    temp_ts = (mask2_tensor[0][:, ::patch_h, ::patch_w] * t).flatten()
    if temp_ts.numel() < seq_len:
        pad = temp_ts.new_ones(seq_len - temp_ts.numel()) * t
        temp_ts = torch.cat([temp_ts, pad])
    timestep = temp_ts.unsqueeze(0)   # [1, seq_len]
    ...
```

### Grid Subsampling

The mask is subsampled to exactly match the DiT's spatiotemporal token grid:

```mermaid
flowchart TB
    M2["mask2[0]<br/>[t_lat, h_lat, w_lat]"]
    M2 --> SUB["[:, ::patch_h, ::patch_w]<br/>= [t_lat, h_lat/2, w_lat/2]"]
    SUB --> MUL["multiply by scalar t"]
    MUL --> FLAT["flatten -> [t_lat * h_lat/2 * w_lat/2]"]
    FLAT --> PAD["right-pad with t to length seq_len"]
    PAD --> UNSQ["unsqueeze(0) -> [1, seq_len]"]
```

At the default 1280x704 / 121 frames:

| Axis | Latent size | Patch stride | Tokens |
|------|-------------|--------------|--------|
| Temporal | 31 | 1 | 31 |
| Height | 44 | 2 | 22 |
| Width | 80 | 2 | 40 |
| **Total (`seq_len`)** | | | **27,280** |

### I2V vs T2V Timestep Tensors

```mermaid
flowchart LR
    subgraph I2V_TS ["I2V: mask-modulated"]
        direction TB
        M2I["mask2[0]<br/>slot 0 = 0, else 1"]
        M2I --> TSI["timestep[t, h, w] = 0 if t==0 else scheduler_t"]
        TSI --> E0I["e0[t, h, w]: clean for first-frame tokens, noisy for rest"]
    end

    subgraph T2V_TS ["T2V: uniform"]
        direction TB
        M2T["mask2 = all ones (unused)"]
        T1D["t: [B]"]
        T1D --> EXP["expand(B, seq_len)<br/>(backbone handles this when t.dim()==1)"]
        EXP --> E0T["e0 uniform across tokens"]
    end

    style I2V_TS fill:#fce4ec,stroke:#C62828
    style T2V_TS fill:#e3f2fd,stroke:#1565C0
```

In T2V mode, `use_mask=False` so `mask2` is all ones. The pipeline still computes `temp_ts = mask2[0][:, ::2, ::2] * t` which yields a uniform `t` across all tokens; the DiT's modulation collapses to the same behaviour as a sample-level timestep.

---

## 4. How Embeddings Enter the DiT

At each denoising step, the DiT backbone receives:

| Input | Shape | How it enters |
|-------|-------|---------------|
| Noisy latent (48-ch) | `[48, 31, 44, 80]` | Patchified via `Conv3d(48, 3072, k=(1,2,2), s=(1,2,2))` -> `[1, 27280, 3072]` |
| Per-token timestep | `[1, 27280]` | `sinusoidal -> time_embedding MLP -> e [1, 27280, 3072]`; then `time_projection -> e0 [1, 27280, 6, 3072]` |
| T5 text context | `[1, 512, 3072]` | Cross-attention K,V via the single `k`, `v` projections |
| No image tokens | — | Image conditioning is already baked into the latent + mask grid |

There is no separate image conditioning input to the DiT forward. The `Wan22DiTBackbone.forward` signature is:

```python
def forward(self, x: List[torch.Tensor], t: torch.Tensor,
            context: List[torch.Tensor], seq_len: int) -> List[torch.Tensor]:
```

Compare with the 2.1 I2V backbone, which additionally takes `context_image_embeddings` (CLIP tokens) — the 2.2 signature does not.

---

## 5. Summary: Conditioning by Mode

| Signal | T2V | I2V |
|--------|-----|-----|
| Positive text (T5) | yes | yes |
| Negative text (T5) | yes (`WAN22_SAMPLE_NEG_PROMPT`) | yes (`WAN22_SAMPLE_NEG_PROMPT`) |
| CLIP image tokens | — | — |
| VAE-encoded first frame | — | `cond_latent[:, 0] = VAE(image)` |
| `mask2` slot 0 | 1 (inactive) | 0 |
| Re-injection every step | no-op | `latent = (1-mask2)*cond + mask2*latent` |
| Per-token timestep | uniform `t` across tokens | `t = 0` on first-frame tokens, else scheduler `t` |
| CFG applies to | text only | text only (image conditioning identical in both passes) |

## Next Steps

- [03 — VAE Architecture](03_vae_architecture.md) — the 48-channel high-compression VAE whose encode output populates `cond_latent[:, 0]`.
- [04 — DiT Architecture](04_dit_architecture.md) — how the `[1, seq_len]` timestep and `[1, 512, 3072]` text context are consumed inside each transformer block.
