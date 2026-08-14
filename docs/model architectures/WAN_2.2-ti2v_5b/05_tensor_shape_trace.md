# 05 — Tensor Shape Trace

End-to-end tensor dimensions for the WAN 2.2 TI2V-5B model at its default settings:

- Batch size: 1
- Resolution: 1280 x 704
- Frame count: 121
- Sampling steps: 50 (UniPC)
- Guide scale: 5.0
- Shift: 5.0

All shapes are shown as `[dim0, dim1, ...]`. Per-sample (unbatched) tensors are written without the leading 1 where the DiT backbone itself treats them as a list of per-sample latents (`x: List[Tensor]` in `Wan22DiTBackbone.forward`).

This trace is split into two parts because the pipeline supports two modes through the same entry point. **Part A** walks the **I2V** path; **Part B** walks the **T2V** path. The two paths differ only in how `cond_latent`, `mask2`, and the per-token timestep are constructed — the DiT forward and VAE decode are identical.

---

## Derived Grid Constants

These fall out of the defaults and are used throughout:

| Quantity | Formula | Value |
|----------|---------|-------|
| `vs` (VAE stride) | constant | `(4, 16, 16)` |
| `t_lat` | `(121 - 1) / 4 + 1` | 31 |
| `h_lat` | `704 / 16` | 44 |
| `w_lat` | `1280 / 16` | 80 |
| `patch_size` (DiT) | constant | `(1, 2, 2)` |
| `seq_len` | `t_lat * (h_lat / 2) * (w_lat / 2)` = `31 * 22 * 40` | 27,280 |
| `(dw, dh)` for I2V output-size picker | `(patch_w * vs_w, patch_h * vs_h) = (2*16, 2*16)` | `(32, 32)` |

---

# Part A: I2V Trace

The caller invokes `WanTI2V.generate(prompt, image=..., frame_num=121, ...)` and the pipeline dispatches to `_i2v`.

## A1. Input Preparation

```
Input image:      [1, 3, 720, 1280]    (RGB, pixel range ~[-1, 1])
Text prompt:      string
Negative prompt:  WAN22_SAMPLE_NEG_PROMPT (default)
```

### Output-size selection

```python
dw = p[2] * vs[2]   # = 2 * 16 = 32
dh = p[1] * vs[1]   # = 2 * 16 = 32
ow, oh = best_output_size(iw=1280, ih=720, dw=32, dh=32, max_area=1280*704)
# For a 16:9 landscape input with max_area = 901,120 this picks
# ow, oh = 1280, 704 (same aspect, snapped to 32-multiples).
```

### Image preprocessing (`_pixel_to_latent_image`)

```mermaid
flowchart LR
    IMG["[1, 3, 720, 1280]<br/>float in [-1, 1]"]
    IMG --> RESIZE["bicubic resize<br/>scale = max(ow/iw, oh/ih) = max(1.0, 0.978) = 1.0<br/>-> [1, 3, 720, 1280]"]
    RESIZE --> CROP["center crop to (oh, ow) = (704, 1280)<br/>-> [3, 704, 1280]"]
    CROP --> CLAMP["clamp [-1, 1]"]
    CLAMP --> SHAPE["unsqueeze(0).unsqueeze(2)<br/>-> [1, 3, 1, 704, 1280]"]
```

## A2. VAE Encode (First Frame -> `cond_first`)

The DiT is parked on CPU (both on CUDA) before the encode.

```mermaid
flowchart TB
    IN["[1, 3, 1, 704, 1280]"] --> PATCH["patchify(x, 2)<br/>-> [1, 12, 1, 352, 640]"]
    PATCH --> ENC["Wan22Encoder3d<br/>conv1(12 -> 160)<br/>4 stages (temperal_downsample=[F,T,T])<br/>middle (Res/Attn/Res)<br/>head: RMSNorm -> SiLU -> CausalConv3d(640 -> 96)<br/>-> [1, 96, 1, 44, 80]"]
    ENC --> TOPC1["Top-level conv1 (1x1x1)<br/>[1, 96, 1, 44, 80]"]
    TOPC1 --> CHUNK["chunk(2) -> mu [1, 48, 1, 44, 80]<br/>log_var discarded"]
    CHUNK --> SCALE["(mu - mean) * (1/std)<br/>-> z: [1, 48, 1, 44, 80] (scaled)"]

    style ENC fill:#e3f2fd,stroke:#1565C0
```

### Post-encode bookkeeping

```python
# VAE moves to CPU, z moves to CPU to free HBM for the next step.
_, z_dim, _, hl, wl = z.shape            # z_dim=48, hl=44, wl=80
t_lat = (frame_num - 1) // vs[0] + 1     # = 31
seq_len = t_lat * hl * wl // (p[1] * p[2])  # = 31 * 44 * 80 / 4 = 27,280
```

## A3. Noise and Conditioning Latent

```
seed_g = torch.Generator(device=dit_dev).manual_seed(seed)
noise = torch.randn(48, 31, 44, 80, dtype=float32, device=dit_dev, generator=seed_g)
# -> noise: [48, 31, 44, 80]

cond_first = z[:, :, 0, :, :].squeeze(0).to(dit_dev).float()   # [48, 44, 80]
cond_latent = torch.zeros_like(noise)                          # [48, 31, 44, 80]
cond_latent[:, 0, :, :] = cond_first                           # slot 0 = encoded image
```

## A4. Text Encoding

Done after the VAE offload, so the T5 and VAE never compete for HBM.

```mermaid
flowchart TB
    P["Positive prompt"] --> T5a["UMT5-XXL encoder<br/>24 layers, 4096 dim"]
    N["WAN22_SAMPLE_NEG_PROMPT"] --> T5b["UMT5-XXL encoder"]
    T5a --> CTX["context: list of [L_text, 4096] (trimmed)"]
    T5b --> CTX_N["context_null: list of [L_null, 4096] (trimmed)"]
    CTX --> DEV["to(dit_dev) (after T5 offload)"]
    CTX_N --> DEV
```

## A5. Mask Construction

```python
_, mask2 = masks_like([noise], zero=True)       # use_mask=True in I2V
mask2_tensor = mask2[0].to(dit_dev)             # [48, 31, 44, 80]
# mask2_tensor[:, 0, :, :] = 0 (first latent frame held clean)
# mask2_tensor[:, 1:, :, :] = 1
```

## A6. Initial Latent (Before First Step)

```python
latent = noise                                       # [48, 31, 44, 80]
latent = (1.0 - mask2_tensor) * cond_latent + mask2_tensor * latent
# -> slot 0 overwritten with cond_first; slots 1..30 unchanged (still pure noise)
```

## A7. Denoising Loop (50 UniPC Steps)

Inside `_run_denoise`, the DiT runs under a `bfloat16` autocast while modulation math is further wrapped in `float32` autocast blocks. One step:

### A7a. Per-token timestep

```python
patch_h, patch_w = 2, 2
temp_ts = (mask2_tensor[0][:, ::patch_h, ::patch_w] * t).flatten()
# subsample mask2[0] -> [31, 22, 40] = 27,280 tokens, multiply by scalar t, flatten.
# numel() == seq_len, so no padding needed.
timestep = temp_ts.unsqueeze(0)                   # [1, 27280]
# timestep[0, token] = 0 if the token belongs to the first latent frame, else t.
```

### A7b. DiT forward (conditional pass)

```mermaid
flowchart TB
    subgraph WanTI2V_step ["One step, conditional pass"]
        X["x: [[48, 31, 44, 80]] (list of per-sample latents)"]
        TS["timestep: [1, 27280]"]
        CTX["text_embeddings: context"]

        subgraph Wan22DiTBackbone ["Wan22DiTBackbone.forward"]
            PATCH["patch_embedding<br/>Conv3d(48 -> 3072, k=(1,2,2), s=(1,2,2))<br/>per-sample [1, 3072, 31, 22, 40]<br/>flatten + transpose + pad -> [1, 27280, 3072]"]

            TIME["Timestep pipeline (fp32 autocast)<br/>sinusoidal(256) -> time_embedding<br/>e: [1, 27280, 3072]<br/>time_projection -> e0: [1, 27280, 6, 3072]"]

            TXT_P["Text projection<br/>pad to 512 + text_embedding MLP<br/>[1, 512, 3072]"]

            BLOCKS["30x Wan22AttentionBlock<br/>[1, 27280, 3072] -> [1, 27280, 3072]<br/>(per-token AdaLN-Zero from e0)"]
            HEAD["Wan22Head<br/>per-token AdaLN (from e) + Linear(3072 -> 192)<br/>[1, 27280, 192]"]
            UNP["unpatchify<br/>-> per-sample [48, 31, 44, 80]"]
        end

        X --> PATCH
        TS --> TIME
        CTX --> TXT_P
        PATCH --> BLOCKS
        TIME --> BLOCKS
        TXT_P --> BLOCKS
        BLOCKS --> HEAD
        TIME --> HEAD
        HEAD --> UNP

        UNP --> OUT["noise_pred_cond: [48, 31, 44, 80] (float32)"]
    end

    style Wan22DiTBackbone fill:#f5f5f5,stroke:#616161
```

### A7c. DiT forward (unconditional pass)

Identical to A7b except `text_embeddings = context_null`. Produces `noise_pred_uncond: [48, 31, 44, 80]`.

### A7d. CFG + scheduler step

```python
if guide_scale > 1.0:
    noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
else:
    noise_pred = noise_pred_cond
# noise_pred: [48, 31, 44, 80]

latent_b = latent.unsqueeze(0)          # [1, 48, 31, 44, 80]
step_out = scheduler.step(
    noise_pred.unsqueeze(0), t, latent_b, return_dict=False, generator=seed_g,
)[0]                                    # [1, 48, 31, 44, 80]
latent = step_out.squeeze(0)            # [48, 31, 44, 80]
```

### A7e. I2V mask re-injection

```python
latent = (1.0 - mask2_tensor) * cond_latent + mask2_tensor * latent
# slot 0 always held at cond_first; other slots keep the scheduler output.
```

## A8. Per-Step Shape Summary

| Tensor | Shape | dtype |
|--------|-------|-------|
| `noise` | `[48, 31, 44, 80]` | float32 |
| `cond_latent` | `[48, 31, 44, 80]` | float32 |
| `mask2_tensor` | `[48, 31, 44, 80]` | float32 |
| `latent` | `[48, 31, 44, 80]` | float32 |
| `timestep` (per-token) | `[1, 27280]` | float |
| DiT patchified tokens | `[1, 27280, 3072]` | bfloat16 (autocast) |
| `e` (time embedding) | `[1, 27280, 3072]` | **float32** |
| `e0` (time projection) | `[1, 27280, 6, 3072]` | **float32** |
| Modulation chunks | 6x `[1, 27280, 3072]` | float32 |
| Self-attn Q / K / V | `[1, 27280, 24, 128]` | bfloat16 |
| Cross-attn K / V (text) | `[1, 512, 24, 128]` | bfloat16 |
| FFN hidden | `[1, 27280, 14336]` | bfloat16 |
| DiT head output | `[1, 27280, 192]` | bfloat16 |
| DiT unpatchified | `[48, 31, 44, 80]` | float32 |
| `noise_pred` (post-CFG) | `[48, 31, 44, 80]` | float32 |
| `latent` after scheduler | `[48, 31, 44, 80]` | float32 |

After 50 steps: `latent: [48, 31, 44, 80]` (clean).

## A9. VAE Decode

```mermaid
flowchart TB
    L["Clean latent<br/>[48, 31, 44, 80]"] --> UNSQ["unsqueeze(0) + to VAE dtype<br/>[1, 48, 31, 44, 80]"]
    UNSQ --> INVSCALE["Inverse scale:<br/>z / (1/std) + mean<br/>[1, 48, 31, 44, 80]"]
    INVSCALE --> TOPC2["Top-level conv2 (1x1x1)<br/>[1, 48, 31, 44, 80]"]
    TOPC2 --> DCONV1["decoder.conv1: CausalConv3d(48 -> 1024)<br/>[1, 1024, 31, 44, 80]"]

    DCONV1 --> LOOP["Frame-by-frame decoding<br/>31 iterations, causal + cached<br/>first_chunk=True on iteration 0"]

    subgraph PER_FRAME ["Per latent frame i in [0..30]"]
        direction TB
        F_IN["[1, 1024, 1, 44, 80]"]
        F_IN --> DMID["middle: ResBlock -> Attn -> ResBlock<br/>[1, 1024, 1, 44, 80]"]
        DMID --> DS0["Stage 0: Up_ResBlock(1024 -> 1024)<br/>temperal_upsample=True<br/>-> [1, 1024, 2, 88, 160]"]
        DS0 --> DS1["Stage 1: Up_ResBlock(1024 -> 1024)<br/>temperal_upsample=True<br/>-> [1, 1024, 4, 176, 320]"]
        DS1 --> DS2["Stage 2: Up_ResBlock(1024 -> 512)<br/>-> [1, 512, 4, 352, 640]"]
        DS2 --> DS3["Stage 3: Up_ResBlock(512 -> 256) (no resample)<br/>-> [1, 256, 4, 352, 640]"]
        DS3 --> DHEAD["Head: RMSNorm -> SiLU -> CausalConv3d(256 -> 12)<br/>-> [1, 12, 4, 352, 640]"]
    end

    LOOP --> PER_FRAME
    PER_FRAME --> CAT["Concat 31 chunks -> [1, 12, 121, 352, 640]<br/>(iter 0 yields 1 pixel-frame; iters 1..30 yield 4 each<br/>via the causal + cached temporal upsample)"]
    CAT --> UNP["unpatchify(x, 2)<br/>-> [1, 3, 121, 704, 1280]"]
    UNP --> OUT["Output video (clamped to [-1, 1], float32)"]

    style PER_FRAME fill:#e8f5e9,stroke:#2E7D32
    style DMID fill:#fff3e0,stroke:#E65100
```

Final output: `video: [1, 3, 121, 704, 1280]`, float32, in `[-1, 1]`.

---

# Part B: T2V Trace

The caller invokes `WanTI2V.generate(prompt, image=None, size=(1280, 704), frame_num=121, ...)` and the pipeline dispatches to `_t2v`.

## B1. Target Shape Derivation

```python
F_num = 121
vs = self.vae.vae_stride                        # (4, 16, 16)
target_shape = (
    self.vae.z_channels,                        # 48
    (F_num - 1) // vs[0] + 1,                   # 31
    size[1] // vs[1],                           # 704 // 16 = 44
    size[0] // vs[2],                           # 1280 // 16 = 80
)
seq_len = math.ceil(
    (target_shape[2] * target_shape[3])
    / (self.dit.patch_size[1] * self.dit.patch_size[2])
    * target_shape[1]
)
# = ceil(44 * 80 / (2 * 2) * 31) = ceil(3520 / 4 * 31) = 27,280
```

## B2. Text Encoding

Identical to A4 — positive and negative prompts encoded via UMT5-XXL.

## B3. Noise

```python
noise = torch.randn(48, 31, 44, 80, dtype=float32, device=dit_dev, generator=seed_g)
```

## B4. Denoise Call

```python
latents = self._run_denoise(
    noise=noise,
    cond_latent=None,     # no conditioning latent
    context_cond=context,
    context_null=context_null,
    seq_len=27280,
    ...
    use_mask=False,       # T2V flag
)
```

## B5. Mask and Timestep (T2V Branch)

Inside `_run_denoise` with `use_mask=False`:

```python
_, mask2 = masks_like([noise], zero=False)      # mask2 is all ones
mask2_tensor = mask2[0].to(dit_dev)             # [48, 31, 44, 80], every entry = 1

latent = noise                                  # no re-injection before first step

# Per-token timestep inside the loop:
temp_ts = (mask2_tensor[0][:, ::2, ::2] * t).flatten()
# -> [27280] of scalar t (since mask2 is ones)
timestep = temp_ts.unsqueeze(0)                 # [1, 27280] of uniform t
```

This is mathematically equivalent to the sample-level timestep Wan2.1 uses: every token sees the same `t`. The DiT's per-token AdaLN-Zero collapses to identical modulation across tokens.

Equivalent branch at the backbone level: if the pipeline had passed `timestep = t.unsqueeze(0)` with shape `[B]`, `Wan22DiTBackbone.forward` would auto-expand it via `t.unsqueeze(1).expand(B, seq_len)` (see the `if t.dim() == 1:` branch). The mask-driven path with `mask2 = ones` produces the same tensor content.

## B6. Denoising Loop

Same as A7 but without the I2V re-injection step — scheduler output is passed straight to the next iteration:

```python
latent = scheduler.step(noise_pred.unsqueeze(0), t, latent_b, ...)[0].squeeze(0)
# NO re-injection (use_mask=False)
```

## B7. VAE Decode

Identical to A9 — decode the `[48, 31, 44, 80]` clean latent through `Wan22VAE.decode` to `[1, 3, 121, 704, 1280]`.

---

# Part C: What Stays the Same vs. What Differs

| Aspect | T2V | I2V |
|--------|-----|-----|
| **Text encoding (T5)** | Same | Same |
| **CFG** | Same (text-only) | Same (text-only; image conditioning identical across both passes) |
| **DiT parameter count** | ~5B | ~5B (same model) |
| **DiT forward cost per step** | Identical | Identical |
| **Number of steps x forward calls** | 50 x 2 (cond + uncond) | 50 x 2 (cond + uncond) |
| **VAE decode cost** | Identical | Identical |
| `cond_latent` | `None` | `[48, 31, 44, 80]` with slot 0 = `VAE(image)` |
| `mask2_tensor` | all ones | slot 0 zeroed, rest ones |
| `use_mask` flag | `False` | `True` |
| Per-token timestep content | Uniform `t` across 27,280 tokens | `t = 0` on first-frame tokens (22 * 40 = 880 tokens), `t` elsewhere |
| Re-injection before step 0 | none | `latent = (1 - mask2) * cond + mask2 * noise` |
| Re-injection after each step | none | `latent = (1 - mask2) * cond + mask2 * scheduler_out` |
| Extra VAE call | none | one encode call on the conditioning image |
| Extra offload dance | T5 + DiT + VAE offload (standard) | plus DiT park on CPU during VAE encode |

---

# Part D: Full Summary Table (defaults)

| Stage | Tensor | Shape | dtype |
|-------|--------|-------|-------|
| Input image (I2V only) | pixel | `[1, 3, 720, 1280]` | float32 |
| Input prompt | string | — | — |
| After `_pixel_to_latent_image` | pixel | `[1, 3, 1, 704, 1280]` | float32 |
| `patchify(x, 2)` | pixel-packed | `[1, 12, 1, 352, 640]` | float16 (VAE autocast) |
| VAE encoder output (`mu` pre-scale) | latent | `[1, 48, 1, 44, 80]` | float16 |
| **VAE scaled latent `z`** | **latent** | **`[1, 48, 1, 44, 80]`** | **float16** |
| T5 context (positive) | features | `[L_text, 4096]` | bfloat16 |
| T5 context_null (negative) | features | `[L_null, 4096]` | bfloat16 |
| Noise | latent | `[48, 31, 44, 80]` | float32 |
| `cond_latent` (I2V) | latent | `[48, 31, 44, 80]` | float32 |
| `mask2_tensor` | mask | `[48, 31, 44, 80]` | float32 |
| Initial `latent` (I2V, post-blend) | latent | `[48, 31, 44, 80]` | float32 |
| Per-token timestep | schedule | `[1, 27280]` | float32 |
| DiT patchified tokens | sequence | `[1, 27280, 3072]` | bfloat16 |
| Time embedding `e` | vector | `[1, 27280, 3072]` | **float32** |
| Time projection `e0` | modulation | `[1, 27280, 6, 3072]` | **float32** |
| Text embedding (padded + projected) | sequence | `[1, 512, 3072]` | bfloat16 |
| Self-attn Q / K / V | attention | `[1, 27280, 24, 128]` | bfloat16 |
| Cross-attn K / V (text) | attention | `[1, 512, 24, 128]` | bfloat16 |
| FFN hidden | hidden | `[1, 27280, 14336]` | bfloat16 |
| Head output (pre-unpatchify) | sequence | `[1, 27280, 192]` | bfloat16 |
| DiT output (per-sample) | latent | `[48, 31, 44, 80]` | float32 |
| CFG noise_pred | latent | `[48, 31, 44, 80]` | float32 |
| Denoised latent (after 50 steps) | latent | `[48, 31, 44, 80]` | float32 |
| VAE decoder output (pre-unpatchify) | pixel-packed | `[1, 12, 121, 352, 640]` | float16 |
| **Decoded video** | **pixel** | **`[1, 3, 121, 704, 1280]`** | **float32** |

---

# Part E: Memory and Compute Notes

## Rough parameter memory (bfloat16, 2 bytes/param)

| Component | Parameters | Memory (BF16) |
|-----------|-----------|---------------|
| DiT backbone | ~5B | ~10 GB |
| T5-XXL encoder | ~4.8B | ~9.6 GB |
| Wan2.2 VAE | ~0.5B | ~1.0 GB |
| **Total (peak, all resident)** | **~10.3B** | **~20.6 GB** |

Because the pipeline aggressively offloads (DiT parked during VAE encode, T5 offloaded before DiT loads, VAE offloaded after decode), peak HBM is much closer to the largest single component plus activations.

## Peak activation memory (DiT forward, bfloat16)

Per-layer activations are dominated by:

- Token tensor `[1, 27280, 3072]` ~ 160 MB
- FFN hidden `[1, 27280, 14336]` ~ 750 MB
- Self-attn scores (flash hides this; vanilla is `O(L^2)`)

With 30 blocks and two passes per step (CFG), the working set stays in the low single-digit GB range under Flash or SDPA attention. Vanilla attention is debugging-only due to its `O(seq_len^2)` memory in the score matrix.

## Compute Per Step

Per step, per pass (dominant terms, all in bfloat16):

- Self-attention: 30 layers * O(27280^2 * 128) ~ 2.9 TFLOPs
- FFN: 30 layers * 2 * 27280 * 3072 * 14336 ~ 72 GFLOPs
- Text cross-attn: 30 layers * O(27280 * 512 * 128) ~ 54 GFLOPs

CFG doubles the step cost (cond + uncond pass). 50 steps * 2 = 100 forward passes total.

---

# End of Trace

For architectural rationale behind these shapes, see:

- [01 — Conceptual Overview](01_conceptual_overview.md) — why the pipeline is unified and why image conditioning is latent-only.
- [02 — Conditioning and Masks](02_conditioning_and_masks.md) — how `mask2` and the per-token timestep are built.
- [03 — VAE Architecture](03_vae_architecture.md) — how the 48-channel latent is produced and decoded.
- [04 — DiT Architecture](04_dit_architecture.md) — how the 30 transformer blocks apply per-token AdaLN-Zero.
