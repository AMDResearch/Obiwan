# 04 — DiT: Diffusion Transformer Architecture (I2V 14B)

This document covers the core of the WAN 2.1 I2V-14B model: the 40-layer Diffusion Transformer (DiT) that iteratively denoises latents conditioned on text and image embeddings.

## Model Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Hidden dim (`dim`) | 5120 | Width of all residual streams |
| Layers | 40 | `GenericDiTTransformerBlock` instances |
| Attention heads | 40 | Head dim = 5120/40 = 128 |
| FFN dim | 13,824 | ≈ 2.7× hidden dim |
| Frequency dim | 256 | Sinusoidal timestep embedding input |
| Patch size | (1, 2, 2) | Temporal × Height × Width |
| In channels | 36 | 16 noise + 4 mask + 16 cond (I2V) |
| Out channels | 16 | Predicted clean latent channels |
| Text dim | 4096 (projected to 5120) | UMT5-XXL output dim |
| Image dim | 1280 (projected to 5120) | CLIP ViT-H/14 output dim |
| Image seq len | 257 | 1 CLS + 256 patches |
| Text max len | 512 | T5 tokenizer limit |
| Window size | (-1, -1) | Global attention (no windowing) |
| QK norm | Yes | RMSNorm on Q, K |
| Cross-attn norm | Yes | LayerNorm before cross-attention |
| Modulation | AdaLN-Zero | 6-param timestep conditioning |
| Positional encoding | 3D RoPE | Separate frequencies for T, H, W |
| Total parameters | ~14B | |

## Conceptual DiT Block Diagram

The following Mermaid diagram shows the high-level structure of a single WAN I2V DiT transformer layer:

```mermaid
flowchart TB
    subgraph INPUT
        X["x: latent tokens<br/>[B, L, 5120]"]
        E["e0: timestep modulation<br/>[B, 6, 5120]"]
        CTX["context: T5 text embeddings<br/>[B, 512, 5120]"]
        IMG["context_image: CLIP image tokens<br/>[B, 257, 5120]"]
    end

    X --> NORM1["LayerNorm<br/>(no affine)"]
    
    subgraph ADALN1 ["AdaLN-Zero: Self-Attention Modulation"]
        E --> CHUNK["chunk(6) → shift₁, scale₁, gate₁, shift₂, scale₂, gate₂"]
        CHUNK --> MOD1["x' = norm(x) × (1 + scale₁) + shift₁"]
    end
    
    NORM1 --> MOD1
    MOD1 --> SA["Self-Attention<br/>+ 3D RoPE"]
    SA --> GATE1["gate₁ × self_attn_out"]
    GATE1 --> RES1["⊕ residual"]
    X --> RES1

    RES1 --> NORM3["LayerNorm<br/>(with affine)"]
    
    subgraph DUAL_XATTN ["Dual-Stream Cross-Attention (I2V)"]
        NORM3 --> Q["Q = norm_q(W_q · x')"]
        
        CTX --> KT["K_text = norm_k(W_k · context)"]
        CTX --> VT["V_text = W_v · context"]
        
        IMG --> KI["K_img = norm_k_img(W_k_img · img)"]
        IMG --> VI["V_img = W_v_img · img"]
        
        Q --> ATTN_T["Attention(Q, K_text, V_text)"]
        KT --> ATTN_T
        VT --> ATTN_T
        
        Q --> ATTN_I["Attention(Q, K_img, V_img)"]
        KI --> ATTN_I
        VI --> ATTN_I
        
        ATTN_T --> SUM["y = y_text + y_image"]
        ATTN_I --> SUM
        SUM --> O["W_o · y"]
    end
    
    O --> RES2["⊕ residual"]
    RES1 --> RES2

    RES2 --> NORM2["LayerNorm<br/>(no affine)"]
    
    subgraph ADALN2 ["AdaLN-Zero: FFN Modulation"]
        CHUNK --> MOD2["x' = norm(x) × (1 + scale₂) + shift₂"]
    end
    
    NORM2 --> MOD2
    MOD2 --> FFN["FFN<br/>Linear(5120→13824) → GELU → Linear(13824→5120)"]
    FFN --> GATE2["gate₂ × ffn_out"]
    GATE2 --> RES3["⊕ residual"]
    RES2 --> RES3

    RES3 --> OUT["Output: [B, L, 5120]"]

    style ADALN1 fill:#e8f4fd,stroke:#2196F3
    style ADALN2 fill:#e8f4fd,stroke:#2196F3
    style DUAL_XATTN fill:#fff3e0,stroke:#FF9800
```

## Detailed Self-Attention Circuit

This diagram zooms into the self-attention mechanism with 3D RoPE:

```mermaid
flowchart TB
    subgraph SELF_ATTN ["Self-Attention with 3D RoPE"]
        X_IN["x_modulated<br/>[B, L, 5120]"]
        
        X_IN --> WQ["W_q: Linear(5120→5120)"]
        X_IN --> WK["W_k: Linear(5120→5120)"]
        X_IN --> WV["W_v: Linear(5120→5120)"]
        
        WQ --> NQ["RMSNorm(q)<br/>(QK-norm)"]
        WK --> NK["RMSNorm(k)<br/>(QK-norm)"]
        
        NQ --> RQ["reshape → [B, L, 40, 128]"]
        NK --> RK["reshape → [B, L, 40, 128]"]
        WV --> RV["reshape → [B, L, 40, 128]"]
        
        subgraph ROPE ["3D RoPE Application"]
            direction TB
            GS["grid_sizes: [F_pat, H_pat, W_pat]"]
            FREQ["freqs: precomputed<br/>[1024, 64] complex"]
            
            GS --> ROPE_SPLIT["Split head_dim=128 → 64 complex pairs<br/>temporal: 22 pairs<br/>height: 21 pairs<br/>width: 21 pairs"]
            FREQ --> ROPE_SPLIT
            
            ROPE_SPLIT --> ROPE_Q["q_rope = q ⊙ e^(iθ)"]
            ROPE_SPLIT --> ROPE_K["k_rope = k ⊙ e^(iθ)"]
        end
        
        RQ --> ROPE_Q
        RK --> ROPE_K
        
        ROPE_Q --> ATTN["Flash/SDPA Attention<br/>softmax(Q·Kᵀ / √d) · V<br/>d=128, 40 heads"]
        ROPE_K --> ATTN
        RV --> ATTN
        
        ATTN --> FLAT["flatten → [B, L, 5120]"]
        FLAT --> WO["W_o: Linear(5120→5120)"]
        WO --> OUT_SA["self_attn output<br/>[B, L, 5120]"]
    end
    
    style ROPE fill:#f3e5f5,stroke:#9C27B0
```

## Detailed Dual-Stream Cross-Attention Circuit (I2V)

This diagram shows the I2V-specific cross-attention with both text and image streams:

```mermaid
flowchart TB
    subgraph I2V_XATTN ["Dual-Stream Cross-Attention (DiTI2VCrossAttention)"]
        X_IN2["x (after norm3)<br/>[B, L, 5120]"]
        T_IN["context (T5 text)<br/>[B, 512, 5120]"]
        I_IN["context_image (CLIP)<br/>[B, 257, 5120]"]
        
        X_IN2 --> WQ2["W_q: Linear(5120→5120)"]
        WQ2 --> NQ2["RMSNorm(q)"]
        NQ2 --> RQ2["→ [B, L, 40, 128]"]
        
        subgraph TEXT_STREAM ["Text Stream"]
            T_IN --> WKT["W_k: Linear(5120→5120)"]
            T_IN --> WVT["W_v: Linear(5120→5120)"]
            WKT --> NKT["RMSNorm(k_text)"]
            NKT --> RKT["→ [B, 512, 40, 128]"]
            WVT --> RVT["→ [B, 512, 40, 128]"]
        end
        
        subgraph IMAGE_STREAM ["Image Stream"]
            I_IN --> WKI["W_k_img: Linear(5120→5120)"]
            I_IN --> WVI["W_v_img: Linear(5120→5120)"]
            WKI --> NKI["RMSNorm(k_img)"]
            NKI --> RKI["→ [B, 257, 40, 128]"]
            WVI --> RVI["→ [B, 257, 40, 128]"]
        end
        
        RQ2 --> ATTN_TEXT["Attention(Q, K_text, V_text)<br/>No RoPE on cross-attn"]
        RKT --> ATTN_TEXT
        RVT --> ATTN_TEXT
        
        RQ2 --> ATTN_IMG["Attention(Q, K_img, V_img)<br/>No RoPE on cross-attn"]
        RKI --> ATTN_IMG
        RVI --> ATTN_IMG
        
        ATTN_TEXT --> Y_T["y_text: [B, L, 40, 128]"]
        ATTN_IMG --> Y_I["y_image: [B, L, 40, 128]"]
        
        Y_T --> ADD["y = y_text + y_image"]
        Y_I --> ADD
        
        ADD --> FLAT2["flatten → [B, L, 5120]"]
        FLAT2 --> WO2["W_o: Linear(5120→5120)"]
        WO2 --> OUT_XA["cross_attn output<br/>[B, L, 5120]"]
    end

    style TEXT_STREAM fill:#e8f5e9,stroke:#4CAF50
    style IMAGE_STREAM fill:#fce4ec,stroke:#E91E63
```

## Full Forward Pass: End to End

### 1. Patchification

The 36-channel latent input is converted to a sequence of tokens via a 3D convolution:

```python
patch_embedding = Conv3d(36, 5120, kernel=(1,2,2), stride=(1,2,2))
```

For input `[1, 36, 20, 90, 160]`:
- Temporal: 20 ÷ 1 = 20 patches
- Height: 90 ÷ 2 = 45 patches
- Width: 160 ÷ 2 = 80 patches
- Sequence length: 20 × 45 × 80 = **72,000 tokens**

```mermaid
flowchart LR
    IN["[1, 36, 20, 90, 160]"] --> CONV["Conv3d<br/>k=(1,2,2) s=(1,2,2)"]
    CONV --> FEAT["[1, 5120, 20, 45, 80]"]
    FEAT --> FLAT["flatten + transpose"]
    FLAT --> SEQ["[1, 72000, 5120]"]
```

### 2. Timestep Embedding

```mermaid
flowchart LR
    T["t (scalar)"] --> SIN["sinusoidal(256)"]
    SIN --> TE["Linear(256→5120)<br/>→ SiLU →<br/>Linear(5120→5120)"]
    TE --> E["e [1, 5120]"]
    E --> TP["SiLU →<br/>Linear(5120→30720)"]
    TP --> E0["e0 [1, 6, 5120]"]
```

### 3. Text Embedding Projection

```mermaid
flowchart LR
    T5["T5 output<br/>[1, L_text, 4096]"] --> PAD["pad to<br/>[1, 512, 4096]"]
    PAD --> MLP["text_embedding:<br/>Linear(4096→5120) → GELU → Linear(5120→5120)"]
    MLP --> OUT["[1, 512, 5120]"]
```

### 4. Image Embedding Projection

```mermaid
flowchart LR
    CLIP["CLIP output<br/>[1, 257, 1280]"] --> PAD["pad to<br/>[1, 257, 1280]"]
    PAD --> MLP["img_emb.proj:<br/>LN(1280) → Linear(1280→1280)<br/>→ GELU → Linear(1280→5120) → LN(5120)"]
    MLP --> OUT["[1, 257, 5120]"]
```

### 5. Transformer Blocks (×40)

Each of the 40 blocks applies the same structure (shown as a detailed data-flow for one block):

```mermaid
flowchart TB
    subgraph BLOCK_I ["Block i (×40)"]
        direction TB

        E0["e0 [B, 6, 5120]"] --> CHUNK["(modulation + e0).chunk(6)<br/>→ shift₁, scale₁, gate₁,<br/>  shift₂, scale₂, gate₂"]

        X_IN["x [B, L, 5120]"] --> LN1["LayerNorm(x)"]
        CHUNK -- "scale₁, shift₁" --> MOD1["x_mod = norm × (1+scale₁) + shift₁"]
        LN1 --> MOD1

        MOD1 --> QKV["Q = RMSNorm(W_q(x_mod)) → [B,L,40,128]<br/>K = RMSNorm(W_k(x_mod)) → [B,L,40,128]<br/>V = W_v(x_mod) → [B,L,40,128]"]
        QKV --> ROPE["RoPE_3D(Q, K, grid=[20,45,80])"]
        ROPE --> FLASH["FlashAttention(q, k, v)"]
        FLASH --> WO1["W_o(y_sa)"]
        CHUNK -- "gate₁" --> GATE1["x = x + gate₁ × W_o(y_sa)"]
        WO1 --> GATE1
        X_IN --> GATE1

        GATE1 --> LN3["LayerNorm(x) (with affine)"]
        LN3 --> Q2["Q = RMSNorm(W_q(x'))"]

        CTX["context [B,512,5120]"] --> KT["K_t = RMSNorm(W_k(ctx))<br/>V_t = W_v(ctx)"]
        IMG["context_img [B,257,5120]"] --> KI["K_i = RMSNorm(W_k_img(img))<br/>V_i = W_v_img(img)"]

        Q2 --> AT["Attn(Q, K_t, V_t)"]
        KT --> AT
        Q2 --> AI["Attn(Q, K_i, V_i)"]
        KI --> AI
        AT --> SUM2["y = y_text + y_image"]
        AI --> SUM2
        SUM2 --> WO2["x = x + W_o(y)"]
        GATE1 --> WO2

        WO2 --> LN2["LayerNorm(x)"]
        CHUNK -- "scale₂, shift₂" --> MOD2["x_mod2 = norm × (1+scale₂) + shift₂"]
        LN2 --> MOD2
        MOD2 --> FFN2["FFN: Linear(5120→13824) → GELU → Linear(13824→5120)"]
        CHUNK -- "gate₂" --> GATE2["x = x + gate₂ × y_ff"]
        FFN2 --> GATE2
        WO2 --> GATE2
        GATE2 --> X_OUT["x_out [B, L, 5120]"]
    end

    style BLOCK_I fill:#f5f5f5,stroke:#616161
```

### 6. Output Head

```mermaid
flowchart LR
    X["x [1, 72000, 5120]"] --> LN["WanLayerNorm"]
    E["e [1, 5120]"] --> ADALN["AdaLN modulation<br/>(2-param: shift + scale)"]
    LN --> ADALN
    ADALN --> PROJ["Linear(5120→64)<br/>64 = 16 × 1 × 2 × 2"]
    PROJ --> OUT["[1, 72000, 64]"]
```

The head uses the base timestep embedding `e` (not the 6-param `e0`) for a final 2-parameter modulation (shift + scale), then projects from 5120 to `out_dim × prod(patch_size) = 16 × 1 × 2 × 2 = 64`.

### 7. Unpatchify

The flat sequence is reshaped back to a 5D latent tensor:

```mermaid
flowchart LR
    IN["[1, 72000, 64]"] --> VIEW["view as<br/>[20, 45, 80, 1, 2, 2, 16]<br/>(grid × patch × channels)"]
    VIEW --> EINSUM["einsum<br/>'fhwpqrc→cfphqwr'"]
    EINSUM --> OUT["[16, 20, 90, 160]<br/>(predicted clean latent)"]
```

## AdaLN-Zero: Timestep Conditioning

AdaLN-Zero (Adaptive Layer Normalization with Zero initialization) is how the DiT injects timestep information. Instead of a simple additive bias, it modulates the normalized activations with learned shift/scale and gates the outputs.

Per block, 6 parameters are derived from the timestep:

| Index | Name | Applied to | Operation |
|-------|------|-----------|-----------|
| 0 | shift₁ | Self-attn pre-norm | `x' = norm(x) + shift₁` |
| 1 | scale₁ | Self-attn pre-norm | `x' = norm(x) × (1 + scale₁)` |
| 2 | gate₁ | Self-attn output | `x = x + gate₁ × y_sa` |
| 3 | shift₂ | FFN pre-norm | `x' = norm(x) + shift₂` |
| 4 | scale₂ | FFN pre-norm | `x' = norm(x) × (1 + scale₂)` |
| 5 | gate₂ | FFN output | `x = x + gate₂ × y_ff` |

Each block has a learnable `modulation` parameter `[1, 6, 5120]` (initialized from `randn / √dim`). The modulation is computed as:

```python
(shift₁, scale₁, gate₁, shift₂, scale₂, gate₂) = (self.modulation + e0).chunk(6, dim=1)
```

At initialization, gate values are near zero, meaning the block initially acts as an identity — this is the "Zero" in AdaLN-Zero and helps training stability.

## 3D RoPE: Positional Encoding

Rotary Position Embeddings encode absolute position by rotating query and key vectors in complex space. For video, the head dimension is split across three spatial axes:

**Head dim = 128 → 64 complex pairs:**

| Axis | Complex pairs | Fraction |
|------|--------------|----------|
| Temporal (F) | 22 | `128/2 - 2*(128/2//3) = 22` |
| Height (H) | 21 | `128/2//3 = 21` |
| Width (W) | 21 | `128/2//3 = 21` |

For a token at position (f, h, w) in the spatiotemporal grid:

```mermaid
flowchart TB
    POS["Token position (f, h, w)"]
    POS --> T_FREQ["θ_temporal = outer(f, 1/10000^(2i/44))<br/>for i ∈ [0..21] → 22 complex freqs"]
    POS --> H_FREQ["θ_height = outer(h, 1/10000^(2i/42))<br/>for i ∈ [0..20] → 21 complex freqs"]
    POS --> W_FREQ["θ_width = outer(w, 1/10000^(2i/42))<br/>for i ∈ [0..20] → 21 complex freqs"]

    T_FREQ --> CONCAT["θ = concat(θ_t, θ_h, θ_w)<br/>→ 64 complex frequencies"]
    H_FREQ --> CONCAT
    W_FREQ --> CONCAT

    CONCAT --> QROT["q_rot = q ⊙ e^(iθ)"]
    CONCAT --> KROT["k_rot = k ⊙ e^(iθ)"]
```

RoPE is applied only to self-attention (not cross-attention), since cross-attention keys come from text/image sequences that have their own positional structure.

## I2V vs T2V: Architectural Differences

| Feature | T2V-14B | I2V-14B |
|---------|---------|---------|
| Input channels | 16 | 36 (16+4+16) |
| `img_emb` module | None | `WanI2VImgEmb(1280→5120)` |
| Cross-attention | `DiTCrossAttention` (text only) | `DiTI2VCrossAttention` (text + image) |
| K/V projections | `k, v` (text) | `k, v` (text) + `k_img, v_img` (image) |
| QK norm | `norm_q, norm_k` | `norm_q, norm_k` + `norm_k_img` |
| Conditioning input | Noise [16,T,H,W] | `cat(noise, mask, cond_lat)` [36,T,H,W] |

The T2V and I2V models share the same backbone architecture — the I2V variant simply adds the image conditioning pathway and expands the input channel count.

## Attention Complexity

For the default configuration with 72,000 tokens:

| Attention Type | Q length | K length | Heads | Complexity per layer |
|---------------|----------|----------|-------|---------------------|
| Self-attention | 72,000 | 72,000 | 40 | O(72000² × 128) ≈ 665 GFLOPs |
| Text cross-attn | 72,000 | 512 | 40 | O(72000 × 512 × 128) ≈ 4.7 GFLOPs |
| Image cross-attn | 72,000 | 257 | 40 | O(72000 × 257 × 128) ≈ 2.4 GFLOPs |

Self-attention dominates compute at ~99% of attention FLOPs. This is why Flash Attention is the default backend — it reduces memory from O(L²) to O(L) and provides significant wall-clock speedup.
