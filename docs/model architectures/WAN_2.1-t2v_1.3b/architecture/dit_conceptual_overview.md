# Conceptual Overview: WAN2.1 Diffusion Transformer

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Introduction

This document provides a high-level conceptual overview of the WAN2.1 Diffusion Transformer architecture. We focus on understanding the overall data flow, key components, and how different parts of the model interact, without diving into mathematical details or implementation specifics.

---

## High-Level Data Flow

The WAN2.1 model follows a standard diffusion model pipeline with transformer-based denoising:

```mermaid
flowchart LR
    A[Noisy Video Latents] --> B[Diffusion Transformer]
    C[Text Prompt] --> B
    D[Timestep] --> B
    B --> E[Denoised Latents]
    
    style B fill:#4CAF50,stroke:#2E7D32,stroke-width:3px,color:#fff
```

### Input Modalities

1. **Video Latents** (noisy): 
   - Shape: `[C, F, H, W]` = `[16, 81, 60, 104]` for 832×480 video
   - From VAE encoding of video frames
   - Contains noise at diffusion timestep `t`

2. **Text Prompt**:
   - Natural language description
   - Processed by T5-XXL encoder
   - Provides semantic guidance

3. **Timestep**:
   - Scalar value `t` ∈ [0, 1000]
   - Indicates noise level
   - Controls denoising process

---

## Architecture Components

```mermaid
graph TB
    subgraph Input["1\. Input Processing"]
        A1[Video Latents<br/>16×F×H×W]
        A2[Text Prompt<br/>String]
        A3[Timestep t<br/>Scalar]
    end
    
    subgraph Encoding["2\. Embedding & Encoding"]
        B1[Patch Embedding<br/>Conv3D]
        B2[T5 Encoder +<br/>MLP Projection]
        B3[Sinusoidal +<br/>Time MLP]
        
        A1 --> B1
        A2 --> B2
        A3 --> B3
    end
    
    subgraph Tokens["3\. Token Representations"]
        C1[Video Tokens<br/>B×L×1536]
        C2[Text Tokens<br/>B×512×1536]
        C3[Time Embedding<br/>B×6×1536]
        
        B1 --> C1
        B2 --> C2
        B3 --> C3
    end
    
    subgraph Transformer["4\. Transformer Backbone"]
        D1[30 Transformer Blocks]
        D2[Self-Attention]
        D3[Cross-Attention]
        D4[Feed-Forward]
        
        C1 --> D1
        C2 --> D1
        C3 --> D1
        D1 -.contains.-> D2
        D1 -.contains.-> D3
        D1 -.contains.-> D4
    end
    
    subgraph Output["5\. Output Generation"]
        E1[Output Head<br/>Linear + Modulation]
        E2[Unpatchify<br/>Rearrange]
        E3[Denoised Latents<br/>16×F×H×W]
        
        D1 --> E1
        E1 --> E2
        E2 --> E3
    end
    
    style Transformer fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
    style D3 fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
```

---

## Component Deep Dive

### 1. Patch Embedding

**Purpose**: Convert 3D video latents into a sequence of tokens for transformer processing.

```mermaid
flowchart LR
    A[Video Latents<br/>16×81×60×104] --> B[3D Convolution<br/>kernel=1,2,2<br/>stride=1,2,2]
    B --> C[Flattened Tokens<br/>B×L×1536]
    C --> D[L = 81×30×52<br/>= 126,360 tokens]
    
    style B fill:#BBDEFB
```

**Key Aspects**:
- Uses 3D convolution with patch size `(1, 2, 2)`
- **Temporal**: No patching (stride=1) - preserves all frames
- **Spatial**: 2×2 patching - reduces H×W by 4×
- Projects from 16 channels to 1536 (hidden dimension)

**Token Count Calculation**:
```
Input:  16 × 81 × 60 × 104  (channels × frames × height × width)
After:  1536 × 81 × 30 × 52  (hidden × frames × H/2 × W/2)
Tokens: 81 × 30 × 52 = 126,360 tokens per video
```

---

### 2. Text Embedding Pipeline

**Purpose**: Convert text prompts into a representation compatible with the transformer.

```mermaid
flowchart TB
    A[Text Prompt<br/>Hello, beautiful sunset...] --> B[T5 Tokenizer]
    B --> C[Token IDs<br/>up to 512 tokens]
    C --> D[T5-XXL Encoder<br/>4096 dim output]
    D --> E[MLP Projection<br/>4096 → 1536 → 1536]
    E --> F[Text Embeddings<br/>B×512×1536]
    
    style D fill:#FFF9C4,stroke:#F57F17,stroke-width:2px
    style E fill:#C8E6C9,stroke:#388E3C,stroke-width:2px
```

**Key Aspects**:
- **T5-XXL**: Large language model encoder (4B parameters)
- Produces contextual embeddings (4096 dim)
- **MLP Projection**: Two-layer network with GELU activation
  - Layer 1: 4096 → 1536 (compression)
  - GELU activation
  - Layer 2: 1536 → 1536 (refinement)
- Fixed sequence length: 512 tokens (padded if shorter)

---

### 3. Time Embedding

**Purpose**: Encode the diffusion timestep to condition the denoising process.

```mermaid
flowchart LR
    A[Timestep t<br/>0 to 1000] --> B[Sinusoidal<br/>Positional Encoding<br/>256 dim]
    B --> C[MLP<br/>256→1536→1536<br/>SiLU activation]
    C --> D[Time Projection<br/>1536→9216<br/>SiLU]
    D --> E[Modulation Params<br/>B×6×1536]
    
    style B fill:#E1BEE7
    style E fill:#FFE0B2
```

**Key Aspects**:
- **Sinusoidal encoding**: Similar to positional encoding in original Transformer
- Two-stage MLP with SiLU (Swish) activation
- **Time projection**: Expands to 9216 = 6 × 1536
- **Creates 6 modulation parameters per timestep**. 3 each for self-attention and FFN:
  1. Shift for self-attention norm
  2. Scale for self-attention norm  
  3. Gate for self-attention output
  4. Shift for FFN norm
  5. Scale for FFN norm
  6. Gate for FFN output

---

### 4. Transformer Block Architecture

Each of the 30 transformer blocks follows this pattern:

```mermaid
flowchart TB
    Input[Input: x<br/>B×L×1536] --> Mod1[Modulation 1<br/>scale + shift]
    Mod1 --> Norm1[LayerNorm]
    Norm1 --> SelfAttn[Self-Attention<br/>with 3D RoPE]
    SelfAttn --> Gate1[Gate 1<br/>modulated residual]
    Gate1 --> Add1[Residual Add]
    Input --> Add1
    
    Add1 --> CrossAttn[Cross-Attention<br/>with Text]
    TextEmb[Text Embeddings<br/>B×512×1536] --> CrossAttn
    CrossAttn --> Add2[Residual Add]
    Add1 --> Add2
    
    Add2 --> Mod2[Modulation 2<br/>scale + shift]
    Mod2 --> Norm2[LayerNorm]
    Norm2 --> FFN[Feed-Forward<br/>1536→8960→1536]
    FFN --> Gate2[Gate 2<br/>modulated residual]
    Gate2 --> Add3[Residual Add]
    Add2 --> Add3
    
    Add3 --> Output[Output: x<br/>B×L×1536]
    
    style SelfAttn fill:#BBDEFB,stroke:#1976D2,stroke-width:2px
    style CrossAttn fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
    style FFN fill:#C8E6C9,stroke:#388E3C,stroke-width:2px
```


**Execution Flow**:
1. **Modulated Self-Attention**
   - Apply modulation (scale/shift from timestep)
   - LayerNorm
   - Multi-head self-attention with RoPE
   - Gated residual connection

2. **Cross-Attention** (Text Conditioning)
   - Video features query text features
   - No modulation on input (optional LayerNorm)
   - Direct residual connection

3. **Modulated Feed-Forward**
   - Apply modulation
   - LayerNorm
   - Two-layer MLP with GELU
   - Gated residual connection

---

### 5. Self-Attention with RoPE

**Purpose**: Allow video tokens to attend to each other while respecting spatial-temporal structure.

```mermaid
flowchart TB
    subgraph Input
        X[Video Tokens<br/>B×L×1536]
    end
    
    subgraph Projections
        X --> Q[Query Projection<br/>B×L×12×128]
        X --> K[Key Projection<br/>B×L×12×128]
        X --> V[Value Projection<br/>B×L×12×128]
    end
    
    subgraph RoPE[3D Rotary Position Embedding]
        Grid[Grid Sizes<br/>F, H, W] --> RopeF[RoPE Freq: Frame]
        Grid --> RopeH[RoPE Freq: Height]
        Grid --> RopeW[RoPE Freq: Width]
        
        Q --> ApplyQ[Apply RoPE to Q]
        K --> ApplyK[Apply RoPE to K]
        RopeF --> ApplyQ
        RopeH --> ApplyQ
        RopeW --> ApplyQ
        RopeF --> ApplyK
        RopeH --> ApplyK
        RopeW --> ApplyK
    end
    
    subgraph Attention
        ApplyQ --> Attn[Flash Attention<br/>Scaled Dot-Product]
        ApplyK --> Attn
        V --> Attn
        Attn --> Out[Output<br/>B×L×1536]
    end
    
    style RoPE fill:#E1BEE7,stroke:#7B1FA2,stroke-width:2px
    style Attn fill:#BBDEFB,stroke:#1976D2,stroke-width:2px
```

**Key Aspects**:
- **12 attention heads**, each with dimension 128
- **3D RoPE**: Encodes position in frame, height, width dimensions
- **Flash Attention**: Memory-efficient attention computation
- **QK Normalization**: RMSNorm on queries and keys for stability

---

### 6. Cross-Attention (Text Conditioning)

**Purpose**: Integrate text information into video generation.

```mermaid
flowchart TB
    subgraph VideoStream[Video Stream]
        V1[Video Tokens<br/>B×L×1536]
    end
    
    subgraph TextStream[Text Stream]
        T1[Text Embeddings<br/>B×512×1536]
    end
    
    subgraph CrossAttention[Cross-Attention Module]
        V1 --> Q[Query<br/>from Video<br/>B×L×12×128]
        T1 --> K[Key<br/>from Text<br/>B×512×12×128]
        T1 --> V[Value<br/>from Text<br/>B×512×12×128]
        
        Q --> Attn[Attention<br/>Video ← Text]
        K --> Attn
        V --> Attn
        
        Attn --> O[Output Projection<br/>B×L×1536]
    end
    
    O --> Res[Residual Add<br/>with Video]
    V1 --> Res
    
    style CrossAttention fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
    style Q fill:#FFCDD2
    style K fill:#C8E6C9
    style V fill:#C8E6C9
```

**Key Aspects**:
- **Query (Q)**: From video tokens (what the video "asks" for)
- **Key (K) & Value (V)**: From text tokens (what text "provides")
- Video tokens can attend to any text token
- **12 heads** with 128 dimensions each
- Applied **30 times** (once per transformer block)

**This is how text conditioning works!**

---

### 7. Feed-Forward Network

**Purpose**: Apply non-linear transformations to each token independently.

```mermaid
flowchart LR
    A[Input<br/>B×L×1536] --> B[LayerNorm +<br/>Modulation]
    B --> C[Linear 1<br/>1536 → 8960]
    C --> D[GELU<br/>Activation]
    D --> E[Linear 2<br/>8960 → 1536]
    E --> F[Gated<br/>Residual]
    F --> G[Output<br/>B×L×1536]
    
    style C fill:#E3F2FD
    style D fill:#FFF9C4
    style E fill:#E3F2FD
```

**Key Aspects**:
- **Expansion ratio**: 8960 / 1536 ≈ 5.83×
- GELU activation (smooth approximation of ReLU)
- Modulated by timestep embedding
- Applied independently to each token

---

## Full Forward Pass Visualization

```mermaid
flowchart TB
    subgraph Inputs[Input Stage]
        I1[Video Latents<br/>16×81×60×104]
        I2[Text: A cat plays piano]
        I3[Timestep: t=500]
    end
    
    subgraph Embed[Embedding Stage]
        I1 --> E1[Patch Embed<br/>Conv3D]
        E1 --> T1[Video Tokens<br/>126360×1536]
        
        I2 --> E2[T5 Encoder]
        E2 --> E3[MLP Proj]
        E3 --> T2[Text Tokens<br/>512×1536]
        
        I3 --> E4[Sin Embed]
        E4 --> E5[Time MLP]
        E5 --> T3[Time Params<br/>6×1536]
    end
    
    subgraph Block1[Transformer Block 1]
        T1 --> B1_1[Self-Attn]
        T3 --> B1_1
        B1_1 --> B1_2[Cross-Attn]
        T2 --> B1_2
        B1_2 --> B1_3[FFN]
        T3 --> B1_3
        B1_3 --> B1_out[Output]
    end
    
    subgraph Block2[Transformer Block 2]
        B1_out --> B2_1[Self-Attn]
        T3 --> B2_1
        B2_1 --> B2_2[Cross-Attn]
        T2 --> B2_2
        B2_2 --> B2_3[FFN]
        T3 --> B2_3
        B2_3 --> B2_out[Output]
    end
    
    B2_out --> Dots[... 28 more blocks ...]
    
    subgraph Block30[Transformer Block 30]
        Dots --> B30_1[Self-Attn]
        T3 --> B30_1
        B30_1 --> B30_2[Cross-Attn]
        T2 --> B30_2
        B30_2 --> B30_3[FFN]
        T3 --> B30_3
        B30_3 --> B30_out[Output]
    end
    
    subgraph Head[Output Head]
        B30_out --> H1[LayerNorm]
        T3 --> H1
        H1 --> H2[Linear<br/>1536→64]
        H2 --> H3[Unpatchify]
        H3 --> H4[Denoised Latents<br/>16×81×60×104]
    end
    
    style Block1 fill:#E3F2FD
    style Block2 fill:#E3F2FD
    style Block30 fill:#E3F2FD
    style B1_2 fill:#FFE0B2
    style B2_2 fill:#FFE0B2
    style B30_2 fill:#FFE0B2
```

---

## Data Format Transformations

### Shape Evolution Through the Network

| Stage | Shape | Description |
|-------|-------|-------------|
| **Input Video** | `[16, 81, 60, 104]` | VAE latents (832×480 → 60×104 after 8× downsampling) |
| **After Patch Embed** | `[126360, 1536]` | Flattened tokens (81×30×52 = 126360) |
| **After Each Block** | `[126360, 1536]` | Unchanged through transformer |
| **After Head** | `[126360, 64]` | 64 = 16 channels × 1×2×2 patch |
| **After Unpatchify** | `[16, 81, 60, 104]` | Reconstructed latent shape |

### Text Embeddings

| Stage | Shape | Description |
|-------|-------|-------------|
| **Text Tokens** | `[512]` | Token IDs from tokenizer |
| **T5 Output** | `[512, 4096]` | Contextual embeddings |
| **After Projection** | `[512, 1536]` | Aligned with video dimension |
| **Usage** | Repeated 30× | Same text emb used in all blocks |

### Time Embeddings

| Stage | Shape | Description |
|-------|-------|-------------|
| **Timestep** | `[1]` | Single scalar value |
| **Sinusoidal** | `[256]` | Frequency encoding |
| **After MLP** | `[1536]` | Base time embedding |
| **After Projection** | `[6, 1536]` | Modulation parameters |
| **Usage** | Repeated 30× | Same params used in all blocks |

---

## Key Design Decisions

### 1. Why Patch Embedding?
- **Efficiency**: Reduces sequence length (60×104 = 6240 → 30×52 = 1560 per frame)
- **Locality**: Captures local spatial patterns in patches
- **Standard Practice**: Used in ViT, Sora, and other vision transformers

### 2. Why Cross-Attention for Text?
- **Flexibility**: Each video token can attend to relevant text tokens
- **Interpretability**: Can visualize which text tokens influence which video regions
- **Effective**: Proven in DALL-E 2, Stable Diffusion, etc.

### 3. Why 3D RoPE?
- **Relative Positions**: Encodes relative positions in 3D space
- **Extrapolation**: Better handles varying video lengths
- **Decomposable**: Separate frequencies for time, height, width

### 4. Why Adaptive Layer Norm (AdaLN)?
- **Timestep Conditioning**: Different noise levels need different processing
- **Efficient**: Single time embedding conditions all layers
- **Effective**: Zero-initialize final layers for stable training

---

## Information Flow Summary

```mermaid
flowchart LR
    Video[Video<br/>Spatial-Temporal<br/>Information] --> Self[Self-Attention<br/>Within Video]
    Text[Text<br/>Semantic<br/>Information] --> Cross[Cross-Attention<br/>Text → Video]
    Time[Timestep<br/>Noise Level<br/>Information] --> Mod[Modulation<br/>Via AdaLN]
    
    Self --> Integrate[Integrated<br/>Representation]
    Cross --> Integrate
    Mod --> Integrate
    
    Integrate --> Output[Denoised<br/>Video Latents]
    
    style Video fill:#BBDEFB
    style Text fill:#FFE0B2
    style Time fill:#C8E6C9
    style Integrate fill:#E1BEE7
```

**Three Parallel Information Streams:**
1. **Video**: Through self-attention (captures video structure)
2. **Text**: Through cross-attention (guides content generation)
3. **Time**: Through modulation (adapts processing to noise level)

All three streams combine in each transformer block to produce the final output.

---

## Next Steps

- **[Detailed Components →](./dit_detailed_components.md)**: Deep dive into each component
- **[Text Conditioning →](./dit_text_conditioning.md)**: Detailed cross-attention analysis
- **[Mathematical Formulations →](./dit_mathematical_formulations.md)**: Equations and math
- **[Parameters & Shapes →](./dit_parameters_and_shapes.md)**: Memory and computation analysis

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)
