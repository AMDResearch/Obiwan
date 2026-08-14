# 02 — Conditioning: Text & Image Embeddings

This document explains how the two conditioning signals — text and image — are generated and prepared before they enter the DiT backbone.

## Overview

The I2V pipeline produces three embedding streams from two inputs:

```mermaid
flowchart LR
    subgraph IMAGE_PATH ["Image Path"]
        I_IN["Input Image"] --> CLIP["CLIP ViT-H/14"]
        CLIP -- "[257, 1280]" --> IMG_MLP["img_emb MLP"]
        IMG_MLP -- "[257, 5120]" --> DIT_I["→ DiT image cross-attn"]
    end

    subgraph TEXT_PATH ["Text Path"]
        T_IN["Text Prompt"] --> T5a["T5 UMT5-XXL"]
        T5a -- "[L_text, 4096]" --> TXT_MLP["text_embedding MLP"]
        TXT_MLP -- "[L_text, 5120]" --> DIT_T["→ DiT text cross-attn"]

        N_IN["Neg. Prompt"] --> T5b["T5 UMT5-XXL"]
        T5b -- "[L_null, 4096]" --> TXT_MLP2["text_embedding MLP"]
        TXT_MLP2 -- "[L_null, 5120]" --> DIT_N["→ DiT (CFG uncond)"]
    end

    style IMAGE_PATH fill:#fce4ec,stroke:#C62828
    style TEXT_PATH fill:#e8f5e9,stroke:#2E7D32
```

All three streams are projected to the DiT's hidden dimension (5120) before entering the transformer blocks.

---

## 1. Text Encoding: UMT5-XXL

### Architecture

The text encoder is a **UMT5-XXL encoder-only** model — the encoder half of Google's multilingual T5 architecture:

| Parameter | Value |
|-----------|-------|
| Vocabulary | 256,384 tokens |
| Model dim | 4096 |
| Attention dim | 4096 |
| FFN dim | 10,240 |
| Heads | 64 |
| Layers | 24 |
| Positional encoding | T5 relative position bias (bidirectional, 32 buckets) |
| Precision | bfloat16 |

### Encoding Pipeline

**Source:** `kenobi/models/wan21/t5/t5.py` → `T5EncoderModel.__call__`

```mermaid
flowchart TB
    TXT["Text string"] --> TOK["Tokenizer<br/>(HuggingfaceTokenizer, seq_len=512)"]
    TOK --> IDS["token_ids [1, 512]<br/>(padded)"]
    TOK --> MSK["mask [1, 512]<br/>(1=real, 0=pad)"]

    IDS --> EMB["Token Embedding<br/>nn.Embedding(256384, 4096)<br/>→ [1, 512, 4096]"]

    POS["T5RelativeEmbedding<br/>(32 buckets, 64 heads, bidirectional)<br/>→ [1, 64, 512, 512]"]

    EMB --> BLOCKS["24× T5SelfAttention blocks<br/>norm1 → self_attn(Q,K,V; pos_bias) → residual<br/>norm2 → FFN(gate·fc1, fc2) → residual<br/>→ [1, 512, 4096]"]
    POS --> BLOCKS
    MSK --> BLOCKS

    BLOCKS --> NORM["Final LayerNorm + Dropout<br/>→ [1, 512, 4096]"]
    NORM --> TRIM["Trim to actual length<br/>context[i] = output[i, :seq_len_i]<br/>→ [L_text, 4096]"]

    style BLOCKS fill:#e3f2fd,stroke:#1565C0
```

### Key Details

- **No scaling in T5 attention:** Unlike standard attention, T5 omits the `1/√d` scaling factor. The relative position bias serves as the primary positional signal.
- **Variable-length output:** The encoder returns a list of tensors, one per batch item, trimmed to the actual token count. Padding is added later by the DiT backbone.
- **Two calls:** The pipeline encodes both the positive prompt and the negative prompt (for CFG). Both use the identical encoder; only the input text differs.

### T5 → DiT Projection

Inside the DiT backbone (`WanDiTBackbone.forward`), the raw T5 features are projected to DiT dimension:

```python
# text_embedding: nn.Sequential(Linear(4096, 5120), GELU, Linear(5120, 5120))
context = self.text_embedding(torch.stack([padded contexts]))  # [1, 512, 5120]
```

Each T5 token embedding is independently transformed through a 2-layer MLP with GELU activation, projecting from 4096 to 5120 dimensions.

---

## 2. Image Encoding: OpenCLIP ViT-H/14

### Architecture

The vision encoder is a **ViT-H/14** (Vision Transformer - Huge, patch size 14) from the OpenCLIP family:

| Parameter | Value |
|-----------|-------|
| Architecture | ViT-H/14 |
| Input resolution | 224 x 224 |
| Patch size | 14 x 14 |
| Spatial patches | 16 x 16 = 256 |
| Sequence length | 257 (1 CLS + 256 patches) |
| Hidden dim | 1280 |
| Transformer layers | 32 |
| Heads | 16 |
| Head dim | 80 |

### Encoding Pipeline

**Source:** `kenobi/models/wan21/clip/wan_clip_vision.py` → `WanOpenCLIPVisionEncoder.__call__`

```mermaid
flowchart TB
    IN["Input image<br/>[1, 3, 720, 1280]"]
    IN --> PRE["Preprocessing<br/>1. Normalize [-1,1]→[0,1]<br/>2. Bicubic resize → [1, 3, 224, 224]<br/>3. CLIP normalize: (x−mean)/std<br/>→ [1, 3, 224, 224] bfloat16"]

    PRE --> PATCH["Patch Embedding<br/>Conv2d(3, 1280, k=14, s=14)<br/>→ [1, 1280, 16, 16]<br/>reshape → [1, 256, 1280]"]

    CLS["CLS Token<br/>class_embedding: Parameter[1280]"]
    PATCH --> PREPEND["Prepend CLS<br/>→ [1, 257, 1280]"]
    CLS --> PREPEND

    POS["Positional Embedding<br/>Parameter [257, 1280]"]
    PREPEND --> ADD_POS["Add positional embedding<br/>→ [1, 257, 1280]"]
    POS --> ADD_POS

    ADD_POS --> LN_PRE["LayerNorm (ln_pre)<br/>→ [1, 257, 1280]"]
    LN_PRE --> BLOCKS["32× Transformer blocks<br/>ln_1 → MultiHeadAttn(16 heads, d=80) → residual<br/>ln_2 → MLP(c_fc → GELU → c_proj) → residual<br/>→ [1, 257, 1280]"]
    BLOCKS --> LN_POST["LayerNorm (ln_post)<br/>→ [1, 257, 1280]"]
    LN_POST --> OUT["Return all tokens (no pooling)<br/>img_tokens[0] → [257, 1280]"]

    style BLOCKS fill:#fce4ec,stroke:#C62828
```

### Key Differences from Standard CLIP Usage

- **All tokens returned:** Standard CLIP pools to a single vector via the CLS token + projection. Here, **all 257 tokens** (CLS + 256 patches) are returned as raw features. The DiT uses them as a full sequence for cross-attention.
- **No final projection:** The `proj` head that CLIP uses for contrastive learning is not applied. The model produces native transformer features.
- **Wan Hub weight mapping:** The Wan checkpoint uses different tensor names than OpenCLIP. The encoder includes a key-mapping layer (`convert_wan_visual_to_openclip_visual`) that translates between the two naming conventions.

### CLIP → DiT Projection (img_emb)

Inside the DiT backbone, the raw 1280-dim CLIP tokens are projected to 5120-dim via `WanI2VImgEmb`:

```python
# img_emb.proj: LayerNorm(1280) → Linear(1280, 1280) → GELU → Linear(1280, 5120) → LayerNorm(5120)
context_img = self.img_emb(torch.stack([padded img tokens]))  # [1, 257, 5120]
```

This is a 2-layer MLP sandwiched between LayerNorms, projecting from the CLIP dimension (1280) to the DiT dimension (5120).

---

## 3. Timestep Embedding

The diffusion timestep `t` (a scalar in [0, 1000]) is encoded into a conditioning vector that modulates every transformer block via AdaLN-Zero:

```mermaid
flowchart TB
    T["Timestep t (scalar)"]
    T --> SIN["Sinusoidal Embedding<br/>sin/cos at multiple frequencies<br/>→ [1, 256]"]
    SIN --> TE["time_embedding<br/>Linear(256→5120) → SiLU → Linear(5120→5120)<br/>→ e: [1, 5120]"]
    TE --> TP["time_projection<br/>SiLU → Linear(5120→30720)<br/>reshape → e0: [1, 6, 5120]"]
    TP --> PARAMS["6 AdaLN-Zero modulation params:<br/>shift₁, scale₁, gate₁, shift₂, scale₂, gate₂"]
    PARAMS --> BC["Broadcast to all 40<br/>transformer blocks"]

    style PARAMS fill:#e8f4fd,stroke:#2196F3
```

The 6-parameter vector controls how each block adapts its normalization and gating in response to the current noise level. See [04 — DiT Architecture](04_dit_architecture.md) for details on AdaLN-Zero.

---

## 4. How Embeddings Enter the DiT

At each denoising step, the DiT backbone receives:

| Input | Shape | How it enters |
|-------|-------|---------------|
| Noisy latent (36-ch) | `[1, 36, 20, 90, 160]` | Patchified via Conv3d → sequence tokens |
| Timestep | `[1]` | Sinusoidal → MLP → AdaLN-Zero modulation (all layers) |
| T5 text embeddings | `[1, 512, 5120]` | Cross-attention K,V via `k`, `v` projections |
| CLIP image tokens | `[1, 257, 5120]` | Parallel cross-attention K,V via `k_img`, `v_img` projections |

The text and image streams share the same query (computed from the latent tokens) but have separate key/value projections. Their attention outputs are summed — this is the "dual-stream cross-attention" that distinguishes I2V from T2V.

---

## 5. Classifier-Free Guidance (CFG)

At inference, each denoising step runs the DiT **twice**:

1. **Conditional pass:** text = positive prompt, image = CLIP tokens
2. **Unconditional pass:** text = negative prompt, image = same CLIP tokens

The final prediction is:

```
noise_pred = noise_uncond + guide_scale × (noise_cond − noise_uncond)
```

With `guide_scale = 5.0` (default), the model amplifies the difference between guided and unguided predictions, producing sharper, more prompt-adherent videos. Note that the image tokens are the same in both passes — CFG only varies the text conditioning.
