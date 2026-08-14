# 01 — Conceptual Overview: WAN 2.1 I2V-14B

## What the Model Does

The WAN 2.1 I2V-14B model takes two inputs:

1. **A conditioning image** — the desired first frame of the video (e.g. a photograph)
2. **A text prompt** — a natural-language description of the desired motion / scene

and produces an 80-frame video at 1280 x 720 resolution and 16 fps (5 seconds of footage).

The "14B" refers to roughly 14 billion parameters in the Diffusion Transformer (DiT) backbone — the core neural network that iteratively denoises a latent representation into a coherent video.

## High-Level Pipeline

```mermaid
flowchart TB
    subgraph INPUTS ["Inputs"]
        IMG["Input Image<br/>[1, 3, 720, 1280]"]
        TXT["Text Prompt<br/>(string)"]
    end

    subgraph ENCODERS ["Conditioning Encoders"]
        CLIP["CLIP ViT-H/14<br/>Encoder<br/>(1280-dim)"]
        T5["T5 UMT5-XXL<br/>Encoder<br/>(4096-dim)"]
    end

    IMG --> CLIP
    TXT --> T5

    CLIP -- "257 tokens<br/>[257, 1280]" --> IMG_EMB["img_emb MLP<br/>[257, 5120]"]
    T5 -- "≤512 tokens<br/>[L_text, 4096]" --> TXT_EMB["text_embedding MLP<br/>[L_text, 5120]"]

    subgraph LATENT_PREP ["Latent Preparation"]
        NOISE["Gaussian Noise<br/>[1, 16, T, H, W]"]
        VAE_ENC["VAE Encode 1st frame<br/>→ cond_lat [1, 16, T, H, W]"]
        MASK["Mask<br/>[1, 4, T, H, W]"]
        CAT["Channel concat<br/>x = noise | mask | cond_lat<br/>[1, 36, T, H, W]"]
    end

    IMG --> VAE_ENC
    NOISE --> CAT
    MASK --> CAT
    VAE_ENC --> CAT

    subgraph DENOISE_LOOP ["Denoising Loop (50 steps)"]
        DIT["DiT Backbone (14B)<br/>40 transformer layers<br/>+ AdaLN-Zero timestep<br/>predicts noise / flow"]
        SCHED["UniPC Scheduler<br/>update latents"]
        CAT --> DIT
        DIT --> SCHED
        SCHED -. "next step" .-> CAT
    end

    IMG_EMB -- "image cross-attn" --> DIT
    TXT_EMB -- "text cross-attn" --> DIT

    SCHED -- "Denoised latents<br/>[1, 16, T_lat, H_lat, W_lat]" --> VAE_DEC["VAE Decode<br/>→ pixels"]
    VAE_DEC --> OUTPUT["Output Video<br/>[1, 3, 80, 720, 1280]"]

    style INPUTS fill:#e3f2fd,stroke:#1565C0
    style ENCODERS fill:#f3e5f5,stroke:#7B1FA2
    style LATENT_PREP fill:#e8f5e9,stroke:#2E7D32
    style DENOISE_LOOP fill:#fff3e0,stroke:#E65100
```

## The Five Stages in Detail

### Stage 1: Conditioning Preparation

Three types of conditioning signals are computed before the denoising loop begins:

| Signal | Encoder | Raw Shape | Purpose |
|--------|---------|-----------|---------|
| Text embeddings | UMT5-XXL | `[L_text, 4096]` | Semantic guidance via cross-attention with T5 text context |
| Null-text embeddings | UMT5-XXL | `[L_null, 4096]` | Unconditional prediction for classifier-free guidance (CFG) |
| Image tokens | OpenCLIP ViT-H/14 | `[257, 1280]` | Visual appearance via dual-stream cross-attention |

Classifier-free guidance (CFG) steers the model by interpolating between the conditional and unconditional predictions:

```
noise_pred = noise_uncond + guide_scale * (noise_cond − noise_uncond)
```

### Stage 2: First-Frame Encoding

The conditioning image is placed into a "video" tensor as the first frame (remaining frames are zero-padded), then encoded through the VAE encoder into a 16-channel latent. This latent conditions the DiT through channel concatenation — the DiT sees 36 input channels:

| Channels | Content | Description |
|----------|---------|-------------|
| 0–15 | Noise latent | Gaussian noise to be iteratively denoised |
| 16–19 | Mask | Binary mask marking valid conditioning frames |
| 20–35 | Conditioning latent | VAE-encoded first frame |

### Stage 3: Diffusion Sampling Loop

The DiT backbone operates entirely in latent space. At each of the 50 timesteps:

1. Concatenate current latents with mask + conditioning latent → 36-channel input
2. Patchify: Conv3d with kernel (1, 2, 2) converts to a sequence of 5120-dim tokens
3. Pass through 40 transformer layers (self-attention + dual cross-attention + FFN)
4. Un-patchify: reconstruct 16-channel latent prediction
5. UniPC scheduler integrates the prediction into the next latent estimate

Each transformer layer receives:
- **Timestep conditioning** via AdaLN-Zero (adaptive layer norm with gating)
- **Text conditioning** via cross-attention with T5 embeddings
- **Image conditioning** via a parallel cross-attention with projected CLIP tokens

### Stage 4: VAE Decoding

After 50 denoising steps, the clean 16-channel latent is decoded through the VAE decoder back to pixel space. The decoder operates frame-by-frame with causal 3D convolutions and a temporal upsampling schedule, reconstructing the full `[3, 80, 720, 1280]` video tensor.

### Stage 5: Output

The pixel tensor is saved as an MP4 file at the specified fps.

## Design Principles

### Latent Diffusion

The model never denoises raw pixels. Operating in a compressed latent space (8x spatial, 4x temporal compression) reduces both compute and memory by orders of magnitude. The VAE handles the conversion.

### Flow Matching

WAN 2.1 uses a flow matching formulation (not standard DDPM epsilon-prediction). The DiT predicts the velocity field of a continuous-time flow that transports noise to data. The UniPC scheduler is a multi-step ODE solver adapted for flow matching.

### Dual-Stream Cross-Attention (I2V-Specific)

The T2V model uses a single cross-attention stream (text only). The I2V model adds a second, parallel cross-attention stream for CLIP image tokens. Both streams share the same query from the latent features; their outputs are summed before the output projection:

```mermaid
flowchart LR
    X["Latent Q"] --> A1["Attn(Q, K_text, V_text)"]
    X --> A2["Attn(Q, K_img, V_img)"]
    A1 --> SUM["y = y_text + y_img"]
    A2 --> SUM
    SUM --> OUT["Linear(y) → output"]
```

This preserves the text-conditioning pathway while adding strong visual conditioning.

### VRAM Management

The pipeline implements aggressive VRAM management for the 14B model:

1. **Park DiT during VAE encode** — the DiT is moved to CPU while the VAE encodes the first frame
2. **Offload T5 + CLIP after encoding** — text and image encoders are moved to CPU before DiT loads
3. **Optional full offloading** — `offload_model=True` parks models between usage

## Configuration Hierarchy

```mermaid
flowchart TB
    ROOT["config_i2v_14b.yaml"]
    ROOT --> DEFAULTS["defaults"]
    ROOT --> OVERRIDES["overrides:<br/>prompt, image_path, size, frame_num, etc."]

    DEFAULTS --> MODEL["model/want2v_14b_i2v"]
    MODEL --> DIT_I2V["dit/wan21_14b_i2v"]
    MODEL --> VAE["vae/wan21_vae"]
    MODEL --> T5C["t5/umt5_xxl"]
    MODEL --> CLIPC["clip/wan_i2v_clip"]

    DIT_I2V --> DIT_14B["wan21_14b"]
    DIT_14B --> DIT_BASE["dit_base"]
    VAE --> VAE_BASE["vae_base"]
    T5C --> T5_BASE["t5_base"]

    style ROOT fill:#fff9c4,stroke:#F9A825
    style MODEL fill:#e3f2fd,stroke:#1565C0
```

Each component (DiT, VAE, T5, CLIP) is independently configurable through Hydra composition. The I2V DiT inherits the full T2V-14B architecture and adds `i2v: true`, `in_channels: 36`, and CLIP-specific parameters.

## Next Steps

- [02 — Conditioning: Text & Image Embeddings](02_conditioning_embeddings.md) — deep dive into T5 and CLIP encoding
- [03 — VAE Architecture](03_vae_architecture.md) — encoder/decoder details with tensor shapes
- [04 — DiT Architecture](04_dit_architecture.md) — the 40-layer transformer with Mermaid diagrams
- [05 — Tensor Shape Trace](05_tensor_shape_trace.md) — full numerical walkthrough
