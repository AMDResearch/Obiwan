# Text Conditioning Mechanism in WAN2.1

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Overview

**This document answers the key question: How is text conditioning applied to the diffusion transformer? Are features cross-attended with the main activations?**

**Answer: YES!** Text features are integrated via **cross-attention** in every one of the 30 transformer blocks. Video features serve as **queries**, while text features serve as **keys and values**.

---

## Table of Contents

1. [High-Level Text Flow](#high-level-text-flow)
2. [Cross-Attention Architecture](#cross-attention-architecture)
3. [Implementation Details](#implementation-details)
4. [Code Walkthrough](#code-walkthrough)
5. [Execution Trace](#execution-trace)
6. [Why Cross-Attention?](#why-cross-attention)

---

## High-Level Text Flow

```mermaid
flowchart TB
    subgraph User[User Input]
        A[Text Prompt:<br/>A cat playing piano<br/>in a cozy room]
    end
    
    subgraph T5[T5-XXL Encoder]
        A --> B[Tokenization<br/>512 tokens max]
        B --> C[T5 Encoding<br/>Contextual embeddings<br/>512 × 4096]
    end
    
    subgraph Projection[MLP Projection]
        C --> D[Linear 4096 → 1536<br/>with GELU]
        D --> E[Linear 1536 → 1536]
        E --> F[Text Embeddings<br/>512 × 1536]
    end
    
    subgraph CrossAttn[Cross-Attention in Every Block]
        F --> G1[Block 1 Cross-Attn]
        F --> G2[Block 2 Cross-Attn]
        F --> G3[...]
        F --> G4[Block 30 Cross-Attn]
        
        V1[Video Tokens] --> G1
        G1 --> V2[Updated Video]
        V2 --> G2
        G2 --> V3[Updated Video]
        V3 --> G3
        G3 --> V4[...]
        V4 --> G4
        G4 --> V5[Final Video]
    end
    
    subgraph Output[Output]
        V5 --> H[Denoised Video<br/>Conditioned on Text]
    end
    
    style CrossAttn fill:#FFE0B2,stroke:#F57C00,stroke-width:3px
    style F fill:#C8E6C9,stroke:#388E3C,stroke-width:2px
```

**Key Insight**: Text embeddings are computed once and reused in all 30 transformer blocks. Each block updates the video representation by attending to the text.

---

## Cross-Attention Architecture

### Conceptual Diagram

```mermaid
flowchart TB
    subgraph VideoPath[Video Processing Path]
        V1[Video Tokens<br/>from Self-Attention<br/>B × L × 1536]
    end
    
    subgraph TextPath[Text Processing Path]
        T1[Text Embeddings<br/>from T5 + MLP<br/>B × 512 × 1536]
    end
    
    subgraph CrossAttentionModule[WanT2VCrossAttention Module]
        direction TB
        
        V1 --> Q[Query Projection<br/>Linear 1536→1536<br/>+ RMSNorm<br/>→ B×L×12×128]
        
        T1 --> K[Key Projection<br/>Linear 1536→1536<br/>+ RMSNorm<br/>→ B×512×12×128]
        
        T1 --> V[Value Projection<br/>Linear 1536→1536<br/>→ B×512×12×128]
        
        Q --> Attn[Flash Attention<br/>Softmax QK^T / √d<br/>Applied to V]
        K --> Attn
        V --> Attn
        
        Attn --> O[Output Projection<br/>Linear 1536→1536<br/>→ B×L×1536]
    end
    
    subgraph Output[Integration]
        O --> Add[Residual Add]
        V1 --> Add
        Add --> Out[Updated Video Tokens<br/>B × L × 1536]
    end
    
    style Q fill:#FFCDD2,stroke:#C62828,stroke-width:2px
    style K fill:#C8E6C9,stroke:#2E7D32,stroke-width:2px
    style V fill:#C8E6C9,stroke:#2E7D32,stroke-width:2px
    style Attn fill:#BBDEFB,stroke:#1565C0,stroke-width:2px
```

### Query, Key, Value Roles

| Component | Source | Purpose | Shape |
|-----------|--------|---------|-------|
| **Query (Q)** | Video tokens | "What information does the video need?" | `[B, L, 12, 128]` |
| **Key (K)** | Text embeddings | "What information is available in the text?" | `[B, 512, 12, 128]` |
| **Value (V)** | Text embeddings | "The actual text information to retrieve" | `[B, 512, 12, 128]` |

**Attention Interpretation**:
- Each video token (query) computes attention scores with all text tokens (keys)
- High attention score = "this text token is relevant to this video token"
- Attention-weighted sum of text values provides information to video token

---

## Implementation Details

### Class: WanT2VCrossAttention

Located in `wan/modules/model.py` (lines 162-184):

```python
class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]  # Video tokens
            context(Tensor): Shape [B, L2, C]  # Text embeddings (L2=512)
            context_lens(Tensor): Shape [B]  # Length of each text sequence
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        
        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)        # Video → Query
        k = self.norm_k(self.k(context)).view(b, -1, n, d)  # Text → Key
        v = self.v(context).view(b, -1, n, d)               # Text → Value
        
        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)
        
        # output
        x = x.flatten(2)
        x = self.o(x)
        return x
```

### Parameters in Cross-Attention

For the 1.3B model (dim=1536, num_heads=12, head_dim=128):

| Parameter | Shape | Count | Description |
|-----------|-------|-------|-------------|
| `q` (Query linear) | `[1536, 1536]` | 2,359,296 | Video → Query |
| `k` (Key linear) | `[1536, 1536]` | 2,359,296 | Text → Key |
| `v` (Value linear) | `[1536, 1536]` | 2,359,296 | Text → Value |
| `o` (Output linear) | `[1536, 1536]` | 2,359,296 | Attention → Output |
| `norm_q` (RMSNorm) | `[1536]` | 1,536 | Query normalization |
| `norm_k` (RMSNorm) | `[1536]` | 1,536 | Key normalization |
| **Total per block** | | **9,440,256** | ~9.4M parameters |
| **Total (30 blocks)** | | **283,207,680** | ~283M parameters |

**Note**: Cross-attention accounts for ~22% of the model's parameters (283M / 1300M).

---

## Code Walkthrough

### Step 1: Text Embedding Creation

From `WanModel.forward()` (lines 571-577):

```python
# Context processing
context_lens = None
context = self.text_embedding(
    torch.stack([
        torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
        for u in context
    ]))
```

**What happens:**
1. Input: Raw T5 embeddings `[B, ≤512, 4096]`
2. Padding: Pad to exactly 512 tokens
3. MLP projection: `4096 → 1536 → 1536` with GELU
4. Output: `context` tensor `[B, 512, 1536]`

### Step 2: Text Embedding MLP

From `WanModel.__init__()` (lines 476-478):

```python
self.text_embedding = nn.Sequential(
    nn.Linear(text_dim, dim),           # 4096 → 1536
    nn.GELU(approximate='tanh'),
    nn.Linear(dim, dim))                # 1536 → 1536
```

### Step 3: Cross-Attention in Transformer Block

From `WanAttentionBlock.forward()` (lines 278-317):

```python
def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
    # ... (self-attention code) ...
    
    # cross-attention & ffn function
    def cross_attn_ffn(x, context, context_lens, e):
        x = x + self.cross_attn(self.norm3(x), context, context_lens)  # ← HERE
        y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
        return x
    
    x = cross_attn_ffn(x, context, context_lens, e)
    return x
```

**Line 310**: `x = x + self.cross_attn(self.norm3(x), context, context_lens)`

This is where text conditioning happens! Let's break it down:
- `x`: Video tokens `[B, L, 1536]`
- `context`: Text embeddings `[B, 512, 1536]`
- `self.norm3(x)`: Optional LayerNorm on video (if `cross_attn_norm=True`)
- `self.cross_attn(...)`: Cross-attention module
- `x + ...`: Residual connection

### Step 4: Cross-Attention Instantiation

From `WanModel.__init__()` (lines 485-489):

```python
# blocks
cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
self.blocks = nn.ModuleList([
    WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                      window_size, qk_norm, cross_attn_norm, eps)
    for _ in range(num_layers)
])
```

From `WanAttentionBlock.__init__()` (lines 265-269):

```python
self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                              num_heads,
                                                              (-1, -1),
                                                              qk_norm,
                                                              eps)
```

Where `WAN_CROSSATTENTION_CLASSES` (lines 232-235):

```python
WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
}
```

---

## Execution Trace

### Single Transformer Block Processing

```mermaid
sequenceDiagram
    participant V as Video Tokens [B×L×1536]
    participant T as Text Embeddings [B×512×1536]
    participant Block as Transformer Block
    participant SA as Self-Attention
    participant CA as Cross-Attention
    participant FFN as Feed-Forward
    
    V->>Block: Input video tokens
    T->>Block: Input text embeddings
    
    Block->>SA: Video tokens
    SA->>SA: Video attends to itself
    SA-->>Block: Self-attended video
    
    Block->>CA: Self-attended video (Query)
    Block->>CA: Text embeddings (Key, Value)
    CA->>CA: Video queries text
    CA-->>Block: Text-conditioned video
    
    Block->>FFN: Text-conditioned video
    FFN->>FFN: Point-wise transformation
    FFN-->>Block: Output video tokens
    
    Block-->>V: Updated video tokens
    
    Note over V,T: Repeat 30 times
```

### Attention Score Computation

For a single video token at position `i`:

```mermaid
flowchart LR
    subgraph VideoToken[Video Token i]
        Q[Query q_i<br/>128 dim]
    end
    
    subgraph TextTokens[All Text Tokens]
        K1[Key k_1]
        K2[Key k_2]
        K3[...]
        K512[Key k_512]
    end
    
    subgraph Scores[Attention Scores]
        Q --> S1[score_1 = q_i · k_1]
        Q --> S2[score_2 = q_i · k_2]
        Q --> S3[...]
        Q --> S512[score_512 = q_i · k_512]
    end
    
    subgraph Softmax[Normalized Attention]
        S1 --> SM[Softmax<br/>Σ weights = 1]
        S2 --> SM
        S3 --> SM
        S512 --> SM
    end
    
    subgraph Values[Weighted Sum]
        SM --> V1[weight_1 × v_1]
        SM --> V2[weight_2 × v_2]
        SM --> V3[...]
        SM --> V512[weight_512 × v_512]
        
        V1 --> Out[Output for token i]
        V2 --> Out
        V3 --> Out
        V512 --> Out
    end
    
    style Q fill:#FFCDD2
    style K1 fill:#C8E6C9
    style K2 fill:#C8E6C9
    style K512 fill:#C8E6C9
    style Out fill:#BBDEFB
```

**Interpretation**: Each video token "looks at" all text tokens and retrieves a weighted combination of text information based on relevance.

---

## Detailed Shapes Through Cross-Attention

### Input Shapes

```python
x       : [B, L, 1536]      # Video tokens (L = F×H×W, e.g., 126360)
context : [B, 512, 1536]    # Text embeddings
```

### Step-by-Step Shape Transformations

```mermaid
flowchart TB
    A[x: B×L×1536<br/>context: B×512×1536]
    
    A --> B1[Query Projection<br/>q = Linear x<br/>→ B×L×1536]
    A --> B2[Key Projection<br/>k = Linear context<br/>→ B×512×1536]
    A --> B3[Value Projection<br/>v = Linear context<br/>→ B×512×1536]
    
    B1 --> C1[RMSNorm q<br/>→ B×L×1536]
    B2 --> C2[RMSNorm k<br/>→ B×512×1536]
    B3 --> C3[No norm on v<br/>→ B×512×1536]
    
    C1 --> D1[Reshape q<br/>→ B×L×12×128]
    C2 --> D2[Reshape k<br/>→ B×512×12×128]
    C3 --> D3[Reshape v<br/>→ B×512×12×128]
    
    D1 --> E[Flash Attention<br/>q @ k^T @ v]
    D2 --> E
    D3 --> E
    
    E --> F[Output<br/>B×L×12×128]
    F --> G[Flatten<br/>B×L×1536]
    G --> H[Output Projection<br/>Linear<br/>→ B×L×1536]
    H --> I[Residual Add<br/>output + x<br/>→ B×L×1536]
    
    style A fill:#E3F2FD
    style E fill:#FFE0B2
    style I fill:#C8E6C9
```

### Code with Shapes

```python
# Input
x: [B, L, 1536]           # e.g., [1, 126360, 1536] for 832×480×81
context: [B, 512, 1536]   # [1, 512, 1536]

# Projections
q = self.q(x)             # [B, L, 1536]
k = self.k(context)       # [B, 512, 1536]
v = self.v(context)       # [B, 512, 1536]

# Normalization
q = self.norm_q(q)        # [B, L, 1536]
k = self.norm_k(k)        # [B, 512, 1536]

# Reshape for multi-head attention
q = q.view(B, L, 12, 128)     # [B, L, 12, 128]
k = k.view(B, 512, 12, 128)   # [B, 512, 12, 128]
v = v.view(B, 512, 12, 128)   # [B, 512, 12, 128]

# Attention (per head, conceptually)
# For each of 12 heads:
#   scores = q @ k.T / sqrt(128)    # [B, L, 512]
#   weights = softmax(scores)       # [B, L, 512]
#   output = weights @ v            # [B, L, 128]
x = flash_attention(q, k, v)        # [B, L, 12, 128]

# Combine heads and project
x = x.flatten(2)          # [B, L, 1536]
x = self.o(x)             # [B, L, 1536]
```

---

## Example: Text Conditioning in Action

### Scenario

**Prompt**: "A cat playing piano in a cozy room with warm lighting"

**Key text tokens** (simplified):
1. "cat"
2. "playing"
3. "piano"
4. "cozy"
5. "room"
6. "warm"
7. "lighting"

### Attention Pattern (Conceptual)

```mermaid
flowchart TB
    subgraph Video[Video Regions]
        V1[Frame 1, Center<br/>Cat region]
        V2[Frame 40, Hands<br/>Piano keys]
        V3[Frame 81, Background<br/>Room ambience]
    end
    
    subgraph Text[Text Tokens]
        T1[cat]
        T2[playing]
        T3[piano]
        T4[cozy]
        T5[room]
        T6[warm]
        T7[lighting]
    end
    
    V1 -.high attention.-> T1
    V1 -.medium attention.-> T4
    
    V2 -.high attention.-> T2
    V2 -.high attention.-> T3
    
    V3 -.high attention.-> T4
    V3 -.high attention.-> T5
    V3 -.high attention.-> T6
    V3 -.high attention.-> T7
    
    style V1 fill:#FFCDD2
    style V2 fill:#FFCDD2
    style V3 fill:#FFCDD2
    style T1 fill:#C8E6C9
    style T2 fill:#C8E6C9
    style T3 fill:#C8E6C9
    style T4 fill:#C8E6C9
    style T5 fill:#C8E6C9
    style T6 fill:#C8E6C9
    style T7 fill:#C8E6C9
```

**Interpretation**:
- Video regions showing the **cat** attend strongly to "cat" token
- Video regions showing **piano playing action** attend to "playing" and "piano"
- **Background regions** attend to "cozy", "room", "warm", "lighting"

This mechanism allows the model to generate content that matches the text description spatially and temporally.

---

## Why Cross-Attention?

### Alternative Conditioning Methods

| Method | How It Works | Pros | Cons |
|--------|--------------|------|------|
| **Concatenation** | Concat text and video tokens | Simple | Text can't selectively influence different video regions |
| **Addition** | Add text embedding to video | Very simple | Limited expressiveness, fixed influence |
| **Cross-Attention** ✓ | Video queries text | Flexible, interpretable | More parameters, computation |
| **FiLM** | Scale and shift activations | Efficient | Less expressive than attention |

### Advantages of Cross-Attention

1. **Selective Conditioning**: Each video region can attend to relevant text tokens
2. **Interpretability**: Can visualize attention maps to understand text-video correspondence
3. **Flexibility**: Handles variable-length text naturally
4. **Proven Effectiveness**: Used in DALL-E 2, Stable Diffusion, Imagen, etc.
5. **Bidirectional Information Flow**: Text influences video, but video structure preserved

### Cross-Attention vs Self-Attention

| Aspect | Self-Attention | Cross-Attention |
|--------|----------------|-----------------|
| **Query source** | Video tokens | Video tokens |
| **Key source** | Video tokens | Text embeddings |
| **Value source** | Video tokens | Text embeddings |
| **Purpose** | Capture video structure | Integrate text guidance |
| **RoPE** | Yes (3D positional) | No (text has no spatial structure) |
| **Sequence length** | L (video) × L (video) | L (video) × 512 (text) |

---

## Multi-Block Text Integration

### Information Accumulation

```mermaid
flowchart LR
    subgraph Block1[Block 1]
        V1[Initial Video] --> CA1[Cross-Attn]
        T[Text] --> CA1
        CA1 --> V1_out[Slightly text-influenced]
    end
    
    subgraph Block2[Block 2]
        V1_out --> CA2[Cross-Attn]
        T --> CA2
        CA2 --> V2_out[More text-influenced]
    end
    
    subgraph Block30[Block 30]
        V29[...] --> CA30[Cross-Attn]
        T --> CA30
        CA30 --> V30_out[Fully text-conditioned]
    end
    
    Block1 --> Block2
    Block2 -.-> Block30
    
    style CA1 fill:#FFE0B2
    style CA2 fill:#FFE0B2
    style CA30 fill:#FFE0B2
```

**Progressive Refinement**:
- **Early blocks**: Establish coarse text-video correspondence
- **Middle blocks**: Refine details based on text
- **Late blocks**: Fine-tune to match text description precisely

### Depth of Integration

With **30 transformer blocks**, text information is integrated 30 times:
- Each integration can refine the video representation
- Earlier blocks may focus on high-level semantics ("cat", "piano")
- Later blocks may focus on fine details ("warm lighting", "cozy")

This is similar to how deep neural networks progressively refine representations.

---

## Configuration: Cross-Attention Normalization

From `wan/configs/wan_t2v_1_3B.py`:

```python
t2v_1_3B.cross_attn_norm = True
```

When `cross_attn_norm=True` (line 263-264 in `model.py`):

```python
self.norm3 = WanLayerNorm(
    dim, eps,
    elementwise_affine=True) if cross_attn_norm else nn.Identity()
```

**Effect**: Applies LayerNorm to video tokens before cross-attention.

**Purpose**: Stabilizes training by normalizing video features before querying text.

---

## Summary

### Text Conditioning in WAN2.1: Key Facts

1. ✅ **Text features ARE cross-attended with video features**
2. ✅ **Location**: In every one of the 30 transformer blocks
3. ✅ **Mechanism**: Video tokens query text embeddings
4. ✅ **Implementation**: `WanT2VCrossAttention` class
5. ✅ **Frequency**: 30 times per forward pass
6. ✅ **Parameters**: ~283M (22% of 1.3B model)
7. ✅ **Execution order**: Self-Attn → Cross-Attn → FFN

### Critical Code Locations

| What | File | Lines |
|------|------|-------|
| Cross-attention class | `wan/modules/model.py` | 162-184 |
| Cross-attention call | `wan/modules/model.py` | 310 |
| Text embedding MLP | `wan/modules/model.py` | 476-478 |
| Text projection | `wan/modules/model.py` | 571-577 |
| Block initialization | `wan/modules/model.py` | 485-489 |

---

## Next Steps

- **[Mathematical Formulations →](./dit_mathematical_formulations.md)**: Equations for cross-attention
- **[Parameters & Shapes →](./dit_parameters_and_shapes.md)**: Memory analysis
- **[Code Walkthrough →](./dit_code_walkthrough.md)**: Full implementation details

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)





