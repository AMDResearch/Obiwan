# 05 — Tensor Shape Trace

End-to-end tensor dimensions for the WAN 2.1 I2V-14B model with:
- Batch size: 1
- Resolution: 1280 × 720
- Frame count: 80
- Sampling steps: 50 (UniPC)
- Guide scale: 5.0

All shapes are shown as `[dim0, dim1, ...]` with batch dimension explicit.

---

## 1. Input Preparation

```
Input image:  [1, 3, 720, 1280]    (RGB, pixel range ~[-1, 1])
Text prompt:  string, e.g. "A cat sitting on a windowsill watching birds fly by"
```

The image is resized to match the target resolution if needed:

```python
image = F.interpolate(image, size=(720, 1280), mode="bicubic")
# → [1, 3, 720, 1280]
```

---

## 2. VAE Encode (First Frame → Conditioning Latent)

```mermaid
flowchart TB
    IMG["image [1, 3, 720, 1280]"] --> FFV["first_frame_video_tensor(F=80)<br/>[1, 3, 80, 720, 1280]<br/>frame 0 = image, frames 1..79 = zeros"]

    FFV --> CHUNK["VAE Encoder<br/>(chunked: 4 frames/chunk, 20 chunks)"]

    subgraph PER_CHUNK ["Per-chunk processing"]
        C1["conv1: [1,3,4,720,1280]→[1,96,4,720,1280]"]
        C1 --> S0["Stage 0: 2× ResBlock(96→192) + Downsample2d<br/>[1,192,4,720,1280]→[1,192,4,360,640]"]
        S0 --> S1["Stage 1: 2× ResBlock(192→384) + Downsample3d<br/>[1,384,4,360,640]→[1,384,2,180,320]"]
        S1 --> S2["Stage 2: 2× ResBlock(384→384) + Downsample3d<br/>[1,384,2,180,320]→[1,384,1,90,160]"]
        S2 --> S3["Stage 3: 2× ResBlock(384→384)<br/>[1,384,1,90,160]"]
        S3 --> MID["Middle: [1,384,1,90,160]"]
        MID --> HD["Head: [1,32,1,90,160]"]
    end

    CHUNK --> PER_CHUNK
    PER_CHUNK --> CAT["Cat 20 chunks → [1,32,20,90,160]"]
    CAT --> CV1["Conv1(1×1×1) → [1,32,20,90,160]"]
    CV1 --> SPLIT["Split → μ [1,16,...] + log σ² [1,16,...]"]
    SPLIT --> MODE["dist.mode() → μ: [1,16,20,90,160]"]
    MODE --> NORM["Normalize: cond_lat = μ×std + mean<br/>[1, 16, 20, 90, 160]"]

    style PER_CHUNK fill:#e3f2fd,stroke:#1565C0
```

**Key latent dimensions:**
- `t_lat = 20` (80 frames ÷ 4 temporal stride)
- `h_lat = 90` (720 pixels ÷ 8 spatial stride)
- `w_lat = 160` (1280 pixels ÷ 8 spatial stride)

---

## 3. Latent Mask

```python
latent_mask_first_frame(batch=1, latent_shape=(20, 90, 160)):
    mask:              [1, 4, 20, 90, 160]
    mask[:, :, 0, :, :] = 1.0    ← first latent frame marked
    mask[:, :, 1:, :, :] = 0.0   ← remaining frames unmarked
```

---

## 4. Text Encoding (T5)

### Positive prompt:

```mermaid
flowchart TB
    P["Prompt string"] --> TOK["Tokenizer<br/>token_ids: [1, 512] (padded)<br/>mask: [1, 512]<br/>actual_len ≈ 15 tokens"]
    TOK --> EMB["Token embedding<br/>[1, 512, 4096]"]
    BIAS["T5 relative position bias<br/>[1, 64, 512, 512]"]
    EMB --> BLK["24× T5SelfAttention blocks<br/>norm → attn(Q,K,V) → res → norm → FFN → res<br/>→ [1, 512, 4096]"]
    BIAS --> BLK
    BLK --> FINAL["Final norm + dropout<br/>→ [1, 512, 4096]"]
    FINAL --> TRIM["Trim to actual length<br/>context[0]: [L_text, 4096]<br/>(e.g. [15, 4096])"]
```

### Negative prompt (CFG):

Same pipeline applied to the negative prompt string, producing `context_null[0]: [L_null, 4096]` (e.g. `[~100, 4096]`).

---

## 5. Image Encoding (CLIP)

```mermaid
flowchart TB
    IN["Input image [1, 3, 720, 1280]"]
    IN --> PRE["Preprocessing<br/>normalize to [0,1] → resize [1,3,224,224]<br/>→ CLIP normalize → cast bfloat16"]

    PRE --> PATCH["Patch embed (Conv2d k=14 s=14)<br/>[1,3,224,224] → [1,1280,16,16]<br/>reshape → [1, 256, 1280]"]
    CLS["CLS token"]
    PATCH --> PREP["Prepend CLS → [1, 257, 1280]"]
    CLS --> PREP
    POS["Positional emb [257, 1280]"]
    PREP --> ADD["Add pos emb → [1, 257, 1280]"]
    POS --> ADD

    ADD --> LN1["ln_pre: [1, 257, 1280]"]
    LN1 --> BLK["32× Transformer blocks<br/>ln_1 → MultiHeadAttn(16 heads, d=80) → ln_2 → MLP<br/>→ [1, 257, 1280]"]
    BLK --> LN2["ln_post: [1, 257, 1280]"]
    LN2 --> OUT["Return all tokens<br/>img_tokens[0]: [257, 1280]"]

    style BLK fill:#fce4ec,stroke:#C62828
```

---

## 6. Noise Generation

```python
noise = torch.randn(1, 16, 20, 90, 160, dtype=float32, generator=seed_g)
# → [1, 16, 20, 90, 160]
```

---

## 7. Sequence Length Calculation

```python
seq_len = ceil((h_lat * w_lat) / (patch_h * patch_w) * t_lat)
        = ceil((90 * 160) / (2 * 2) * 20)
        = ceil(14400 / 4 * 20)
        = ceil(3600 * 20)
        = 72000
```

---

## 8. Diffusion Sampling Loop (50 steps)

### Per-step input construction:

```python
x_cat = cat([latents, mask_latents, cond_latents], dim=1)
# latents:       [1, 16, 20, 90, 160]
# mask_latents:  [1,  4, 20, 90, 160]
# cond_latents:  [1, 16, 20, 90, 160]
# x_cat:         [1, 36, 20, 90, 160]
```

### DiT Forward Pass:

#### Overview flow

```mermaid
flowchart TB
    subgraph WanDiTModel.forward
        X_IN["x: [1, 36, 20, 90, 160]<br/>timesteps: [1]<br/>text_embeddings: list of [L_text, 4096]<br/>context_image_embeddings: list of [257, 1280]<br/>seq_len: 72000"]

        subgraph WanDiTBackbone.forward
            PATCH["Patchify<br/>Conv3d k=(1,2,2) s=(1,2,2)<br/>[36,20,90,160] → [5120,20,45,80]<br/>flatten → [1, 72000, 5120]"]
            TIME["Timestep Embedding<br/>sinusoidal(256) → MLP<br/>e: [1, 5120] (f32)<br/>e0: [1, 6, 5120] (f32)"]
            TXT_P["Text Projection<br/>pad → text_embedding MLP<br/>[1, 512, 5120]"]
            IMG_P["Image Projection<br/>pad → img_emb.proj<br/>[1, 257, 5120]"]

            BLOCKS["40× GenericDiTTransformerBlock<br/>[1, 72000, 5120] → [1, 72000, 5120]"]
            HEAD["Output Head<br/>AdaLN + Linear(5120→64)<br/>[1, 72000, 64]"]
            UNPATCH["Unpatchify<br/>→ [1, 16, 20, 90, 160]"]
        end

        X_IN --> PATCH
        PATCH --> BLOCKS
        TIME --> BLOCKS
        TXT_P --> BLOCKS
        IMG_P --> BLOCKS
        BLOCKS --> HEAD
        HEAD --> UNPATCH
    end

    UNPATCH --> CFG

    subgraph CFG_STEP ["CFG + Scheduler"]
        CFG["noise_pred = uncond + 5.0 × (cond − uncond)<br/>[1, 16, 20, 90, 160]"]
        CFG --> SCHED["UniPC scheduler.step<br/>→ updated latents [1, 16, 20, 90, 160]"]
    end

    SCHED --> DONE["After 50 steps:<br/>denoised_latents [1, 16, 20, 90, 160]"]

    style WanDiTBackbone.forward fill:#f5f5f5,stroke:#616161
    style CFG_STEP fill:#fff3e0,stroke:#E65100
```

#### Patchify shapes

| Step | Shape |
|------|-------|
| Input (per sample) | `[36, 20, 90, 160]` |
| After Conv3d | `[5120, 20, 45, 80]` |
| After flatten + transpose | `[1, 72000, 5120]` |
| grid_sizes | `[[20, 45, 80]]` (torch.long) |
| seq_lens | `[72000]` |

#### Timestep embedding shapes

| Step | Shape | dtype |
|------|-------|-------|
| sinusoidal(freq_dim=256) | `[1, 256]` | float64 |
| time_embedding MLP | e: `[1, 5120]` | float32 |
| time_projection | e0: `[1, 6, 5120]` | float32 |

#### Text embedding projection shapes

| Step | Shape |
|------|-------|
| T5 output (raw) | `[L_text, 4096]` |
| Padded | `[1, 512, 4096]` |
| After text_embedding MLP | `[1, 512, 5120]` |

#### Image embedding projection shapes

| Step | Shape |
|------|-------|
| CLIP output (raw) | `[257, 1280]` |
| Padded + stacked | `[1, 257, 1280]` |
| After img_emb.proj | `[1, 257, 5120]` |

#### Per-block shapes (40× GenericDiTTransformerBlock)

```mermaid
flowchart TB
    subgraph BLOCK_SHAPES ["Per-Block Tensor Shapes"]
        direction TB
        IN["x: [1, 72000, 5120]"]

        subgraph SELF_ATTN_SHAPES ["Self-Attention"]
            SA1["AdaLN modulation params: 6× [1, 1, 5120]"]
            SA2["norm1 → modulate: [1, 72000, 5120]"]
            SA3["Q, K: [1, 72000, 40, 128] (after RMSNorm + RoPE)"]
            SA4["V: [1, 72000, 40, 128]"]
            SA5["attn_out: [1, 72000, 40, 128]"]
            SA6["flatten + W_o + gate₁: [1, 72000, 5120]"]
        end

        subgraph XATTN_SHAPES ["Dual Cross-Attention"]
            XA1["Q: [1, 72000, 40, 128]"]
            XA2["K_text, V_text: [1, 512, 40, 128]"]
            XA3["K_img, V_img: [1, 257, 40, 128]"]
            XA4["attn_text + attn_img: [1, 72000, 40, 128]"]
            XA5["flatten + W_o: [1, 72000, 5120]"]
        end

        subgraph FFN_SHAPES ["FFN"]
            FF1["AdaLN modulate: [1, 72000, 5120]"]
            FF2["Linear → [1, 72000, 13824]"]
            FF3["GELU → Linear + gate₂: [1, 72000, 5120]"]
        end

        OUT["output: [1, 72000, 5120]"]
    end

    style SELF_ATTN_SHAPES fill:#e3f2fd,stroke:#1565C0
    style XATTN_SHAPES fill:#fff3e0,stroke:#FF9800
    style FFN_SHAPES fill:#e8f5e9,stroke:#2E7D32
```

#### Output head shapes

| Step | Shape |
|------|-------|
| WanLayerNorm | `[1, 72000, 5120]` |
| AdaLN modulation (2-param from e) | shift, scale: `[1, 1, 5120]` |
| Linear(5120→64) | `[1, 72000, 64]` (64 = 16 × 1 × 2 × 2) |
| Unpatchify: view | `[20, 45, 80, 1, 2, 2, 16]` |
| Unpatchify: einsum + reshape | `[16, 20, 90, 160]` |
| Cast to float32 | `[1, 16, 20, 90, 160]` |

#### CFG + scheduler shapes

| Step | Shape |
|------|-------|
| noise_pred_cond (DiT pass 1) | `[1, 16, 20, 90, 160]` |
| noise_pred_uncond (DiT pass 2) | `[1, 16, 20, 90, 160]` |
| CFG: uncond + 5.0 × (cond − uncond) | `[1, 16, 20, 90, 160]` |
| scheduler.step → updated latents | `[1, 16, 20, 90, 160]` |
| **After 50 steps: denoised_latents** | **`[1, 16, 20, 90, 160]`** |

---

## 9. VAE Decode

```mermaid
flowchart TB
    IN["Denoised latent<br/>[1, 16, 20, 90, 160]"]
    IN --> DENORM["Denormalize: z/std + mean<br/>[1, 16, 20, 90, 160]"]
    DENORM --> CV2["Conv2 (1×1×1)<br/>[1, 16, 20, 90, 160]"]

    CV2 --> LOOP["Frame-by-frame decoding<br/>(20 iterations, causal + cached)"]

    subgraph PER_FRAME ["Per latent frame i ∈ [0..19]"]
        F_IN["input: [1, 16, 1, 90, 160]"]
        F_IN --> INIT["Initial conv → [1, 384, 1, 90, 160]"]
        INIT --> MID["Middle: [1, 384, 1, 90, 160]"]
        MID --> US0["Stage 0: 2× ResBlock + Upsample3d (×2)<br/>[1, 384, 2, 180, 320]"]
        US0 --> US1["Stage 1: 2× ResBlock(384→192) + Upsample3d<br/>[1, 192, 4, 360, 640]"]
        US1 --> US2["Stage 2: 2× ResBlock(192→96) (no upsample)<br/>[1, 96, 4, 360, 640]"]
        US2 --> HD["Head: RMSNorm → SiLU → CausalConv3d(96→3)<br/>[1, 3, 4, 720, 1280]"]
    end

    LOOP --> PER_FRAME
    PER_FRAME --> CAT["Concat 20 × 4 frames along time<br/>[1, 3, 80, 720, 1280]"]
    CAT --> OUT["Output video<br/>[1, 3, 80, 720, 1280]"]

    style PER_FRAME fill:#e8f5e9,stroke:#2E7D32
```

---

## 10. Summary Table

| Stage | Tensor | Shape | dtype |
|-------|--------|-------|-------|
| Input image | pixel | `[1, 3, 720, 1280]` | float32 |
| Input prompt | string | — | — |
| CLIP preprocessing | pixel | `[1, 3, 224, 224]` | bfloat16 |
| CLIP tokens | features | `[257, 1280]` | bfloat16 |
| T5 context | features | `[L_text, 4096]` | bfloat16 |
| T5 context_null | features | `[L_null, 4096]` | bfloat16 |
| First-frame video | pixel | `[1, 3, 80, 720, 1280]` | float16 |
| VAE latent (cond) | latent | `[1, 16, 20, 90, 160]` | float16 |
| Latent mask | mask | `[1, 4, 20, 90, 160]` | float16 |
| Noise | latent | `[1, 16, 20, 90, 160]` | float32 |
| DiT input (36-ch) | latent | `[1, 36, 20, 90, 160]` | bfloat16 |
| Patchified tokens | sequence | `[1, 72000, 5120]` | bfloat16 |
| Timestep emb (e) | vector | `[1, 5120]` | float32 |
| Timestep proj (e0) | vector | `[1, 6, 5120]` | float32 |
| Text embedding | sequence | `[1, 512, 5120]` | bfloat16 |
| Image embedding | sequence | `[1, 257, 5120]` | bfloat16 |
| Self-attn Q/K/V | attention | `[1, 72000, 40, 128]` | bfloat16 |
| Text cross-attn K | attention | `[1, 512, 40, 128]` | bfloat16 |
| Image cross-attn K | attention | `[1, 257, 40, 128]` | bfloat16 |
| FFN hidden | hidden | `[1, 72000, 13824]` | bfloat16 |
| DiT output | latent | `[1, 16, 20, 90, 160]` | float32 |
| CFG noise_pred | latent | `[1, 16, 20, 90, 160]` | bfloat16 |
| Denoised latent | latent | `[1, 16, 20, 90, 160]` | bfloat16 |
| Decoded video | pixel | `[1, 3, 80, 720, 1280]` | float16 |

---

## 11. Memory Estimates

Rough parameter memory (bfloat16, 2 bytes/param):

| Component | Parameters | Memory (BF16) |
|-----------|-----------|---------------|
| DiT backbone | ~14B | ~28 GB |
| T5-XXL encoder | ~4.8B | ~9.6 GB |
| CLIP ViT-H/14 | ~632M | ~1.3 GB |
| VAE | ~100M | ~0.2 GB |
| **Total** | **~19.5B** | **~39 GB** |

Peak activation memory during DiT forward (bfloat16):
- Sequence of 72,000 tokens × 5120 dim ≈ 737 MB per activation layer
- With 40 blocks, self-attention, cross-attention, FFN → multiple GB
- Managed through gradient checkpointing and model offloading at inference
