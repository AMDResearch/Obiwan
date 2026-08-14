# 01 — Conceptual Overview: WAN 2.2 TI2V-5B

## What the Model Does

The WAN 2.2 TI2V-5B model is a **single unified pipeline** for both text-to-video and image-to-video generation. It exposes one entry point — `WanTI2V.generate(input_prompt, image=...)` — and dispatches on whether a conditioning image was supplied:

- **T2V mode** (`image is None`): takes a text prompt and produces a 121-frame video at 1280x704.
- **I2V mode** (`image is not None`): takes a text prompt **plus** a conditioning image (the desired first frame), and produces a 121-frame video whose first frame matches the input.

The output is a `[3, 121, H, W]` video tensor in roughly `[-1, 1]`, where `H` and `W` are 704 / 1280 in T2V mode and aspect-preserving multiples of 32 chosen by `best_output_size` in I2V mode.

The "5B" refers to roughly 5 billion parameters in the Diffusion Transformer (DiT) backbone — the core neural network that iteratively denoises a 48-channel latent representation into a coherent video.

## High-Level Pipeline

```mermaid
flowchart TB
    subgraph INPUTS ["Inputs"]
        TXT["Text Prompt<br/>(string)"]
        IMG["Conditioning Image (optional)<br/>[3, H, W] or None"]
    end

    subgraph ENCODERS ["Conditioning Encoders"]
        T5["T5 UMT5-XXL<br/>Encoder<br/>(4096-dim)"]
        VAE_ENC["Wan2.2 VAE encode<br/>1st frame -> [1, 48, 1, H_lat, W_lat]"]
    end

    TXT --> T5
    IMG -->|"I2V only"| VAE_ENC

    T5 -- "[L_text, 4096]" --> TXT_EMB["text_embedding MLP<br/>[L_text, 3072]"]

    subgraph LATENT_PREP ["Latent Preparation"]
        NOISE["Gaussian Noise<br/>[48, 31, H_lat, W_lat]"]
        COND["cond_latent<br/>slot 0 = VAE(image)<br/>slots 1..30 = 0"]
        MASK2["mask2 via masks_like(zero=use_mask)<br/>slot 0 = 0, others = 1 (I2V)<br/>all 1 (T2V)"]
    end

    VAE_ENC -->|"I2V"| COND
    NOISE --> MIX["latent = (1-mask2) * cond + mask2 * noise"]
    COND --> MIX
    MASK2 --> MIX

    subgraph DENOISE_LOOP ["Denoising Loop (50 UniPC steps)"]
        TS["Per-token timestep<br/>mask2[0][:, ::2, ::2] * t<br/>-> [1, seq_len]"]
        DIT["DiT Backbone (5B)<br/>30 transformer layers<br/>per-token AdaLN-Zero modulation<br/>predicts velocity"]
        SCHED["UniPC Scheduler<br/>step -> next latent"]
        REINJ["Re-inject (I2V only)<br/>latent = (1-mask2) * cond + mask2 * latent"]

        MIX --> DIT
        TS --> DIT
        DIT --> SCHED
        SCHED --> REINJ
        REINJ -. "next step" .-> DIT
        MASK2 --> TS
    end

    TXT_EMB -- "text cross-attn" --> DIT

    REINJ -- "Denoised latent<br/>[48, 31, H_lat, W_lat]" --> VAE_DEC["Wan2.2 VAE decode<br/>(patchified, 4x16x16 stride)"]
    VAE_DEC --> OUTPUT["Output Video<br/>[3, 121, H_px, W_px]"]

    style INPUTS fill:#e3f2fd,stroke:#1565C0
    style ENCODERS fill:#f3e5f5,stroke:#7B1FA2
    style LATENT_PREP fill:#e8f5e9,stroke:#2E7D32
    style DENOISE_LOOP fill:#fff3e0,stroke:#E65100
```

Both modes flow through the **same** denoising loop and the **same** DiT forward. The only mode-dependent state is:

1. Whether `cond_latent` is populated (I2V) or `None` (T2V).
2. Whether `mask2` has its first temporal slot zeroed (I2V) or is all ones (T2V).
3. Whether the latent is re-blended with `cond_latent` after every scheduler step.

## The Five Stages in Detail

### Stage 1: Conditioning Preparation

Three types of conditioning signals are computed before the denoising loop begins:

| Signal | Source | Raw Shape | Purpose |
|--------|--------|-----------|---------|
| Text embeddings | UMT5-XXL on positive prompt | `[L_text, 4096]` | Semantic guidance via single-stream text cross-attention |
| Null-text embeddings | UMT5-XXL on `WAN22_SAMPLE_NEG_PROMPT` | `[L_null, 4096]` | Unconditional prediction for classifier-free guidance (CFG) |
| First-frame latent (I2V only) | Wan2.2 VAE on `[3, 1, H_px, W_px]` | `[48, 1, H_lat, W_lat]` | Placed at temporal slot 0 of `cond_latent`; held clean across all steps |

Classifier-free guidance (CFG) steers the model by interpolating between the conditional and unconditional predictions:

```
noise_pred = noise_uncond + guide_scale * (noise_cond - noise_uncond)
```

See [02 — Conditioning and Masks](02_conditioning_and_masks.md) for the text encoding and mask construction in detail.

### Stage 2: First-Frame Encoding (I2V Only)

The conditioning image is preprocessed (bicubic resize, center crop, shaped to `[1, 3, 1, oh, ow]`) and encoded by the Wan2.2 VAE:

```python
z = self.vae.encode(pixel_cond.to(dtype=self.vae.dtype))
# z shape: [1, 48, 1, oh // 16, ow // 16]
```

`cond_latent` is then built on the DiT device with the first temporal slot set to this latent and the remaining `(frame_num - 1) / 4 = 30` slots zeroed.

Unlike WAN 2.1 I2V-14B, **there is no channel concatenation**. The DiT input stays at 48 channels (pure noise + re-injected clean frame), not 36 (= 16 noise + 4 mask + 16 cond_lat). Conditioning happens entirely via the mask-based latent blending described in the denoising loop.

### Stage 3: Diffusion Sampling Loop

The DiT backbone operates entirely in latent space. At each of the 50 timesteps `t`:

1. Build the per-token timestep tensor from the mask grid:

   ```python
   temp_ts = (mask2_tensor[0][:, ::patch_h, ::patch_w] * t).flatten()
   # pad to seq_len with t, then: timestep = temp_ts.unsqueeze(0)  # [1, seq_len]
   ```

   In T2V mode `mask2` is all ones so every token sees the same `t`. In I2V mode the first-frame tokens see `t = 0` (clean frame), while the rest see the scheduler's `t`.

2. Patchify: `Conv3d(48, 3072, kernel=(1,2,2), stride=(1,2,2))` converts the latent to a sequence of 3072-dim tokens.

3. Pass through 30 transformer layers (self-attention + single-stream text cross-attention + FFN). Each block receives:
   - **Per-token timestep conditioning** via AdaLN-Zero (`e0 ∈ [B, seq_len, 6, dim]`), with modulation math evaluated in fp32 autocast.
   - **Text conditioning** via cross-attention with projected T5 embeddings.
   - No image cross-attention. No CLIP.

4. Un-patchify: reconstruct a 48-channel latent prediction.

5. UniPC scheduler integrates the prediction into the next latent estimate.

6. **I2V re-injection:** `latent = (1 - mask2) * cond_latent + mask2 * latent`, which restores the first temporal slot to the VAE-encoded image. This happens *both* before the first step and after every step.

### Stage 4: VAE Decoding

After 50 denoising steps, the clean 48-channel latent is decoded through the Wan2.2 VAE decoder back to pixel space. The decoder operates one latent frame at a time with causal 3D convolutions; the final `unpatchify(x, 2)` reverses the pixel-space patchify wrapper applied at encode time, reconstructing the full `[3, 121, H_px, W_px]` video tensor.

### Stage 5: Output

The pixel tensor is clamped to `[-1, 1]` and returned to the caller as float32.

## Design Principles

### Latent-Only Image Conditioning

WAN 2.2 takes a sharp architectural turn: **there is no CLIP vision encoder, and the DiT sees no extra image channels**. Image conditioning is implemented entirely via the VAE latent space and a mask-based re-injection step.

```mermaid
flowchart LR
    subgraph WAN21 ["WAN 2.1 I2V-14B"]
        direction TB
        W21_N["Noise<br/>[16, T, H, W]"]
        W21_M["Mask<br/>[4, T, H, W]"]
        W21_C["VAE(image)<br/>[16, T, H, W]"]
        W21_CAT["Channel concat<br/>-> 36 channels"]
        W21_N --> W21_CAT
        W21_M --> W21_CAT
        W21_C --> W21_CAT
        W21_CAT --> W21_DIT["DiT in=36"]
        W21_CLIP["CLIP ViT-H/14<br/>[257, 1280]"] --> W21_DIT
    end

    subgraph WAN22 ["WAN 2.2 TI2V-5B"]
        direction TB
        W22_N["Noise<br/>[48, T, H, W]"]
        W22_C["cond_latent<br/>slot 0 = VAE(image)<br/>else 0"]
        W22_MIX["latent = (1-mask2)*cond + mask2*latent<br/>(every step)"]
        W22_N --> W22_MIX
        W22_C --> W22_MIX
        W22_MIX --> W22_DIT["DiT in=48"]
    end

    style WAN21 fill:#fce4ec,stroke:#C62828
    style WAN22 fill:#e8f5e9,stroke:#2E7D32
```

Benefits of this design:

- The DiT input channel count is fixed at 48 regardless of mode — the exact same forward path handles T2V and I2V.
- No separate image encoder memory / compute.
- The conditioning signal is always "pinned" at the exact pixel values (via the clean-frame VAE latent), so there is no drift over the 50 steps.

### Per-Token Time Modulation

In WAN 2.1 the DiT timestep is a single scalar per sample (`[B]`), producing a single 6-parameter AdaLN-Zero modulation `e0 ∈ [B, 6, dim]` that is broadcast to **every** spatiotemporal token.

In WAN 2.2, the timestep is a **per-token** tensor `[B, seq_len]`. The token-level AdaLN-Zero modulation is `e0 ∈ [B, seq_len, 6, dim]`. This matters because of the I2V re-injection: the first-frame tokens see `t = 0` (clean), while every other token sees the current scheduler `t`. The DiT is told, token-by-token, which tokens are noisy and which are clean.

```mermaid
flowchart LR
    subgraph W21_T ["WAN 2.1: sample-level t"]
        direction TB
        T21["t: [B]"]
        T21 --> E21["e0: [B, 6, dim]"]
        E21 --> BC21["broadcast over all tokens"]
    end

    subgraph W22_T ["WAN 2.2: token-level t"]
        direction TB
        T22["t: [B, seq_len]<br/>= mask_grid * t_scalar"]
        T22 --> E22["e0: [B, seq_len, 6, dim]"]
        E22 --> APP22["applied per token"]
    end

    style W21_T fill:#fce4ec,stroke:#C62828
    style W22_T fill:#e3f2fd,stroke:#1565C0
```

See [04 — DiT Architecture](04_dit_architecture.md) for the block-level math (and the fp32 autocast that wraps the modulation addition).

### High-Compression 48-Channel VAE

The Wan2.2 VAE reaches a much higher compression ratio than Wan2.1:

- **Temporal stride 4** (unchanged).
- **Spatial stride 16** (vs. 8 in 2.1) = one factor of 2 from a pixel-space `patchify(x, 2)` wrapper applied before the encoder (and reversed as `unpatchify(x, 2)` after the decoder), multiplied by one factor of 8 from the three-stage residual stack (only two of which temporally downsample — `temperal_downsample = [False, True, True]`).
- **48 latent channels** (vs. 16) to compensate for the more aggressive spatial compression.
- **Asymmetric widths**: encoder base `dim = 160`, decoder base `dim = 256`.
- **Direct `mu` scaling**: `encode` returns pre-scaled `mu` (not a `DiagonalGaussianDistribution`); the scale `[mean, 1/std]` is baked into `encode` / `decode` and the 48-element statistics live on the Hydra config.

See [03 — VAE Architecture](03_vae_architecture.md) for encoder and decoder diagrams and the full 196-key checkpoint layout.

### VRAM Choreography

The pipeline implements aggressive single-GPU CPU offloading (no FSDP / Ulysses in v1):

1. **Park DiT during VAE encode** — the DiT is moved to CPU while the VAE encodes the first frame (I2V only).
2. **Offload T5 after text encoding** — the text encoder is moved to CPU before the DiT loads.
3. **Offload VAE after decode** — the VAE is moved back to CPU and the final output is float32-casted for the caller.
4. **Optional full offloading** — `offload_model=True` (default) parks models between usage.

## Configuration Hierarchy (target naming)

The pipeline follows the same Hydra composition pattern as the 2.1 variants:

```mermaid
flowchart TB
    ROOT["config_ti2v_5b.yaml"]
    ROOT --> DEFAULTS["defaults"]
    ROOT --> OVERRIDES["overrides:<br/>prompt, image_path, size, frame_num, etc."]

    DEFAULTS --> MODEL["model/wanti2v_5b"]
    MODEL --> DIT["dit/wan22_5b"]
    MODEL --> VAE["vae/wan22_vae"]
    MODEL --> T5C["t5/umt5_xxl"]

    DIT --> DIT_BASE["dit_base"]
    VAE --> VAE_BASE["vae_base"]
    T5C --> T5_BASE["t5_base"]

    style ROOT fill:#fff9c4,stroke:#F9A825
    style MODEL fill:#e3f2fd,stroke:#1565C0
```

> Config filenames under `kenobi/configs/` are referenced here using the pattern established by `config_i2v_14b.yaml`. The TI2V-5B pipeline reads an already-composed `DictConfig` through `WanTI2V.from_config(...)` and does not hard-require these exact file names.

Key config groups:

- `model/wanti2v_5b.yaml` — composes `dit/wan22_5b` + `vae/wan22_vae` + `t5/umt5_xxl`; `_target_: kenobi.models.wan22.ti2v.WanTI2V`.
- `dit/wan22_5b.yaml` — `dim=3072`, `num_layers=30`, `num_heads=24`, `ffn_dim=14336`, `in_channels=out_channels=48`, `patch_size=[1,2,2]`.
- `vae/wan22_vae.yaml` — `z_channels=48`, `vae_stride=[4,16,16]`, `hidden_size=160`, `decoder_dim=256`, `dim_mult=[1,2,4,4]`, `temperal_downsample=[false, true, true]`, `patch_size=2`, plus 48-element `latent_mean` / `latent_std`.

Unlike the 2.1 I2V-14B DiT config, there is **no** `clip/` subgroup and **no** `i2v: true` flag — the DiT is mode-agnostic.

## Next Steps

- [02 — Conditioning and Masks](02_conditioning_and_masks.md) — deep dive into T5 encoding, the `masks_like` tuple, and the per-token timestep derivation.
- [03 — VAE Architecture](03_vae_architecture.md) — encoder / decoder details with tensor shapes.
- [04 — DiT Architecture](04_dit_architecture.md) — the 30-layer transformer with per-token AdaLN-Zero.
- [05 — Tensor Shape Trace](05_tensor_shape_trace.md) — full numerical walkthrough (both T2V and I2V).
