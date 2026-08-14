# Detailed Components: WAN2.1 Diffusion Transformer

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Introduction

This document provides an in-depth analysis of each component in the WAN2.1 Diffusion Transformer. We examine the architecture, implementation details, and design choices for every module, from patch embedding to the output head.

---

## Table of Contents

1. [WanAttentionBlock](#wanattentionblock)
2. [Self-Attention Module](#self-attention-module)
3. [Cross-Attention Module](#cross-attention-module)
4. [Feed-Forward Network](#feed-forward-network)
5. [Normalization Layers](#normalization-layers)
6. [Modulation Mechanism](#modulation-mechanism)
7. [RoPE (Rotary Position Embedding)](#rope-rotary-position-embedding)
8. [Patch Embedding](#patch-embedding)
9. [Output Head](#output-head)
10. [Flash Attention](#flash-attention)

---

## WanAttentionBlock

The `WanAttentionBlock` is the core building block of the transformer, repeated 30 times in the 1.3B model.

### Architecture Diagram

```mermaid
flowchart TB
    subgraph Inputs[Block Inputs]
        X[x: Video tokens<br/>B×L×1536]
        E[e: Time modulation<br/>B×6×1536]
        SEQ[seq_lens: B]
        GRID[grid_sizes: B×3]
        FREQ[freqs: RoPE params]
        CTX[context: Text tokens<br/>B×512×1536]
        CTX_LEN[context_lens: B]
    end
    
    subgraph SelfAttn[Self-Attention Path]
        X --> N1[LayerNorm<br/>norm1]
        E --> M1{Modulation<br/>scale + shift}
        M1 --> N1
        N1 --> SA[WanSelfAttention<br/>with RoPE]
        SEQ --> SA
        GRID --> SA
        FREQ --> SA
        SA --> G1{Gate<br/>multiply by e<sub>2</sub>}
        E --> G1
        G1 --> R1[Residual Add]
        X --> R1
    end
    
    subgraph CrossAttn[Cross-Attention Path]
        R1 --> N3[LayerNorm<br/>norm3<br/>optional]
        N3 --> CA[WanT2VCrossAttention]
        CTX --> CA
        CTX_LEN --> CA
        CA --> R2[Residual Add]
        R1 --> R2
    end
    
    subgraph FFN[Feed-Forward Path]
        R2 --> N2[LayerNorm<br/>norm2]
        E --> M2{Modulation<br/>scale + shift}
        M2 --> N2
        N2 --> F1[Linear<br/>1536→8960]
        F1 --> GELU[GELU]
        GELU --> F2[Linear<br/>8960→1536]
        F2 --> G2{Gate<br/>multiply by e<sub>5</sub>}
        E --> G2
        G2 --> R3[Residual Add]
        R2 --> R3
    end
    
    R3 --> OUT[Output<br/>B×L×1536]
    
    style SelfAttn fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
    style CrossAttn fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
    style FFN fill:#C8E6C9,stroke:#388E3C,stroke-width:2px
```

### Component Breakdown

```python
# From wan/modules/model.py lines 238-317
class WanAttentionBlock(nn.Module):
    def __init__(self,
                 cross_attn_type,      # 't2v_cross_attn' or 'i2v_cross_attn'
                 dim,                  # 1536 for 1.3B
                 ffn_dim,              # 8960 for 1.3B
                 num_heads,            # 12 for 1.3B
                 window_size=(-1, -1), # Global attention
                 qk_norm=True,         # RMSNorm on Q/K
                 cross_attn_norm=False,# LayerNorm before cross-attn
                 eps=1e-6):            # Epsilon for numerical stability
```

### Key Parameters (1.3B Model)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `dim` | 1536 | Hidden dimension |
| `ffn_dim` | 8960 | FFN intermediate dimension |
| `num_heads` | 12 | Number of attention heads |
| `window_size` | (-1, -1) | Global attention (no window) |
| `qk_norm` | True | Apply RMSNorm to queries and keys |
| `cross_attn_norm` | True | Apply LayerNorm before cross-attention |
| `eps` | 1e-6 | Epsilon for normalization |

### Modulation Parameters

Each block receives 6 modulation parameters from the time embedding:

```python
# Lines 298-299: Split time embedding into 6 modulation params
e = (self.modulation + e).chunk(6, dim=1)
# e[0]: shift for self-attention norm
# e[1]: scale for self-attention norm  
# e[2]: gate for self-attention output
# e[3]: shift for FFN norm
# e[4]: scale for FFN norm
# e[5]: gate for FFN output
```

**Modulation Base Parameter**:
- Shape: `[1, 6, 1536]`
- Initialized: `torch.randn(1, 6, dim) / dim**0.5`
- Learned during training
- Combined with time-dependent modulation

---

## Self-Attention Module

### Architecture

```mermaid
flowchart TB
    subgraph Input
        X[Input: x<br/>B×L×1536]
    end
    
    subgraph Projections[Linear Projections]
        X --> Q_proj[Query Linear<br/>1536→1536]
        X --> K_proj[Key Linear<br/>1536→1536]
        X --> V_proj[Value Linear<br/>1536→1536]
    end
    
    subgraph Reshape[Reshape to Multi-Head]
        Q_proj --> Q_head[Q<br/>B×L×12×128]
        K_proj --> K_head[K<br/>B×L×12×128]
        V_proj --> V_head[V<br/>B×L×12×128]
    end
    
    subgraph Norm[QK Normalization]
        Q_head --> Q_norm[RMSNorm<br/>per head]
        K_head --> K_norm[RMSNorm<br/>per head]
    end
    
    subgraph RoPE[3D Rotary Position Embedding]
        Q_norm --> Q_rope[Apply RoPE<br/>to Q]
        K_norm --> K_rope[Apply RoPE<br/>to K]
        FREQS[RoPE freqs<br/>per dimension] --> Q_rope
        FREQS --> K_rope
        GRID[Grid sizes<br/>F, H, W] --> Q_rope
        GRID --> K_rope
    end
    
    subgraph Attention[Flash Attention]
        Q_rope --> Attn[Scaled Dot-Product<br/>+ Softmax]
        K_rope --> Attn
        V_head --> Attn
        SEQ_LEN[Sequence lengths] --> Attn
        Attn --> Out_multi[Output<br/>B×L×12×128]
    end
    
    subgraph Output
        Out_multi --> Flatten[Flatten<br/>B×L×1536]
        Flatten --> O_proj[Output Linear<br/>1536→1536]
        O_proj --> Final[Final Output<br/>B×L×1536]
    end
    
    style Norm fill:#E1BEE7,stroke:#7B1FA2,stroke-width:2px
    style RoPE fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
    style Attention fill:#BBDEFB,stroke:#1976D2,stroke-width:2px
```

### Implementation Details

```python
# From wan/modules/model.py lines 105-159
class WanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        # For 1.3B: dim=1536, num_heads=12, head_dim=128
        self.dim = dim                    # 1536
        self.num_heads = num_heads        # 12
        self.head_dim = dim // num_heads  # 128
        
        # Linear layers
        self.q = nn.Linear(dim, dim)      # 1536 → 1536
        self.k = nn.Linear(dim, dim)      # 1536 → 1536
        self.v = nn.Linear(dim, dim)      # 1536 → 1536
        self.o = nn.Linear(dim, dim)      # 1536 → 1536 (output projection)
        
        # QK normalization
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
```

### Multi-Head Attention Visualization

```mermaid
graph TB
    subgraph Head1[Head 1: dim=128]
        Q1[Q₁]
        K1[K₁]
        V1[V₁]
        Q1 --> A1[Attention₁]
        K1 --> A1
        V1 --> A1
        A1 --> O1[Output₁]
    end
    
    subgraph Head2[Head 2: dim=128]
        Q2[Q₂]
        K2[K₂]
        V2[V₂]
        Q2 --> A2[Attention₂]
        K2 --> A2
        V2 --> A2
        A2 --> O2[Output₂]
    end
    
    subgraph Head12[Head 12: dim=128]
        Q12[Q₁₂]
        K12[K₁₂]
        V12[V₁₂]
        Q12 --> A12[Attention₁₂]
        K12 --> A12
        V12 --> A12
        A12 --> O12[Output₁₂]
    end
    
    O1 --> Concat[Concatenate<br/>12 × 128 = 1536]
    O2 --> Concat
    Dots[...] --> Concat
    O12 --> Concat
    
    Concat --> Output[Output Projection<br/>1536 → 1536]
```

### Parameter Count

| Component | Shape | Parameters |
|-----------|-------|------------|
| Query Linear | 1536 × 1536 | 2,359,296 |
| Key Linear | 1536 × 1536 | 2,359,296 |
| Value Linear | 1536 × 1536 | 2,359,296 |
| Output Linear | 1536 × 1536 | 2,359,296 |
| RMSNorm Q | 1536 | 1,536 |
| RMSNorm K | 1536 | 1,536 |
| **Total** | | **9,440,256** |

---

## Cross-Attention Module

### T2V Cross-Attention Architecture

```mermaid
flowchart TB
    subgraph VideoInput[Video Stream]
        VID[Video tokens<br/>B×L×1536]
    end
    
    subgraph TextInput[Text Stream]
        TXT[Text embeddings<br/>B×512×1536]
    end
    
    subgraph QueryPath[Query from Video]
        VID --> Q_proj[Query Linear<br/>1536→1536]
        Q_proj --> Q_norm[RMSNorm]
        Q_norm --> Q_head[Reshape<br/>B×L×12×128]
    end
    
    subgraph KeyPath[Key from Text]
        TXT --> K_proj[Key Linear<br/>1536→1536]
        K_proj --> K_norm[RMSNorm]
        K_norm --> K_head[Reshape<br/>B×512×12×128]
    end
    
    subgraph ValuePath[Value from Text]
        TXT --> V_proj[Value Linear<br/>1536→1536]
        V_proj --> V_head[Reshape<br/>B×512×12×128]
    end
    
    subgraph CrossAttn[Cross-Attention Computation]
        Q_head --> Attn[Video attends to Text<br/>Flash Attention]
        K_head --> Attn
        V_head --> Attn
        CTX_LEN[context_lens] --> Attn
        Attn --> Out[Output<br/>B×L×1536]
    end
    
    subgraph OutputProj[Output]
        Out --> O_proj[Output Linear<br/>1536→1536]
        O_proj --> Final[Final Output<br/>B×L×1536]
    end
    
    style VideoInput fill:#FFCDD2
    style TextInput fill:#C8E6C9
    style CrossAttn fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
```

### Code Implementation

```python
# From wan/modules/model.py lines 162-184
class WanT2VCrossAttention(WanSelfAttention):
    def forward(self, x, context, context_lens):
        """
        Args:
            x: Video tokens [B, L1, 1536] - queries come from here
            context: Text tokens [B, 512, 1536] - keys/values come from here
            context_lens: Actual text lengths [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim  # 12 heads, 128 dim
        
        # Project query from video
        q = self.norm_q(self.q(x)).view(b, -1, n, d)  # [B, L1, 12, 128]
        
        # Project key and value from text
        k = self.norm_k(self.k(context)).view(b, -1, n, d)  # [B, 512, 12, 128]
        v = self.v(context).view(b, -1, n, d)               # [B, 512, 12, 128]
        
        # Compute attention: video queries attend to text keys/values
        x = flash_attention(q, k, v, k_lens=context_lens)
        
        # Output projection
        x = x.flatten(2)  # [B, L1, 1536]
        x = self.o(x)
        return x
```

### Attention Pattern Visualization

```mermaid
graph LR
    subgraph VideoTokens[Video Tokens L=126360]
        V1[Token 1<br/>Frame 0, Pos 0,0]
        V2[Token 2<br/>Frame 0, Pos 0,1]
        V3[...]
        VL[Token L<br/>Frame 80, Pos 29,51]
    end
    
    subgraph TextTokens[Text Tokens 512]
        T1[A]
        T2[cat]
        T3[plays]
        T4[piano]
        T5[...]
        T512[padding]
    end
    
    V1 -.attends to.-> T1
    V1 -.attends to.-> T2
    V1 -.attends to.-> T3
    V1 -.attends to.-> T4
    
    V2 -.attends to.-> T1
    V2 -.attends to.-> T2
    V2 -.attends to.-> T4
    
    VL -.attends to.-> T2
    VL -.attends to.-> T3
    
    style VideoTokens fill:#FFCDD2
    style TextTokens fill:#C8E6C9
```

**Key Insight**: Each video token can attend to ALL text tokens, allowing flexible semantic guidance.

### I2V Cross-Attention (with Image Conditioning)

For Image-to-Video tasks, there's an extended cross-attention:

```python
# From wan/modules/model.py lines 187-229
class WanI2VCrossAttention(WanSelfAttention):
    def __init__(self, ...):
        super().__init__(...)
        # Additional projections for image features
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = WanRMSNorm(dim, eps=eps)
    
    def forward(self, x, context, context_lens):
        # Split context into image and text parts
        image_context_length = context.shape[1] - T5_CONTEXT_TOKEN_NUMBER  # 257*2=514 or 257
        context_img = context[:, :image_context_length]    # Image features
        context = context[:, image_context_length:]         # Text features (512 tokens)
        
        # Query from video
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        
        # Keys/values from text
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        
        # Keys/values from image
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
        
        # Two attention operations
        img_x = flash_attention(q, k_img, v_img, k_lens=None)  # Attend to image
        x = flash_attention(q, k, v, k_lens=context_lens)       # Attend to text
        
        # Combine both
        x = x.flatten(2) + img_x.flatten(2)
        x = self.o(x)
        return x
```

---

## Feed-Forward Network

### Architecture

```mermaid
flowchart LR
    Input[Input<br/>B×L×1536] --> L1[Linear Layer 1<br/>1536 → 8960]
    L1 --> Act[GELU<br/>Activation]
    Act --> L2[Linear Layer 2<br/>8960 → 1536]
    L2 --> Output[Output<br/>B×L×1536]
    
    style L1 fill:#E3F2FD,stroke:#1976D2
    style Act fill:#FFF9C4,stroke:#F57F17
    style L2 fill:#E3F2FD,stroke:#1976D2
```

### Implementation

```python
# From wan/modules/model.py lines 271-273
self.ffn = nn.Sequential(
    nn.Linear(dim, ffn_dim),          # 1536 → 8960
    nn.GELU(approximate='tanh'),      # Smooth activation
    nn.Linear(ffn_dim, dim)           # 8960 → 1536
)
```

### GELU Activation

GELU (Gaussian Error Linear Unit) is a smooth activation function:

```mermaid
graph LR
    X[Input x] --> G[GELU x ≈<br/>x · Φ x<br/>Φ: CDF of Normal]
    G --> Y[Output]
    
    style G fill:#FFF9C4
```

**Properties**:
- Smooth (differentiable everywhere)
- Non-monotonic (slightly negative for negative inputs)
- Used in BERT, GPT, and modern transformers

### Expansion Ratio

```
Expansion Ratio = FFN_dim / Hidden_dim = 8960 / 1536 ≈ 5.83×
```

This is slightly higher than the typical 4× ratio in standard transformers.

### Parameter Count

| Component | Shape | Parameters |
|-----------|-------|------------|
| Linear 1 | 1536 × 8960 | 13,762,560 |
| Linear 2 | 8960 × 1536 | 13,762,560 |
| **Total** | | **27,525,120** |

---

## Normalization Layers

### RMSNorm (Root Mean Square Normalization)

Used for Query/Key normalization in attention.

```mermaid
flowchart LR
    X[Input x<br/>B×L×C] --> RMS[Compute RMS<br/>√mean x²]
    RMS --> Div[Divide<br/>x / RMS]
    Div --> Scale[Scale<br/>× learned weight]
    Scale --> Out[Output<br/>B×L×C]
    
    style RMS fill:#E1BEE7
```

**Formula**:
\[
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \cdot \gamma
\]

Where:
- \(d\): Hidden dimension (1536)
- \(\epsilon\): Small constant (1e-6) for numerical stability
- \(\gamma\): Learned scale parameter (shape: [1536])

```python
# From wan/modules/model.py lines 73-89
class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # Learnable scale
    
    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight
    
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

**Advantages over LayerNorm**:
- Simpler (no mean subtraction, no bias)
- Faster computation
- Similar performance in practice

### LayerNorm

Used for pre-normalization in transformer blocks.

```mermaid
flowchart LR
    X[Input x<br/>B×L×C] --> Mean[Compute Mean<br/>μ]
    X --> Var[Compute Variance<br/>σ²]
    X --> Sub[Subtract Mean<br/>x - μ]
    Var --> Div[Divide<br/> / √σ² + ε]
    Sub --> Div
    Div --> Affine[Affine Transform<br/>× γ + β]
    Affine --> Out[Output<br/>B×L×C]
    
    style Mean fill:#C8E6C9
    style Var fill:#C8E6C9
```

**Formula**:
\[
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta
\]

Where:
- \(\mu\): Mean across hidden dimension
- \(\sigma^2\): Variance across hidden dimension
- \(\gamma\), \(\beta\): Learned scale and shift (optional)

```python
# From wan/modules/model.py lines 92-102
class WanLayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)
    
    def forward(self, x):
        # Convert to float32 for numerical stability
        return super().forward(x.float()).type_as(x)
```

**Note**: In many places, `elementwise_affine=False`, meaning no learnable γ and β.

---

## Modulation Mechanism

### Adaptive Layer Normalization (AdaLN)

AdaLN modulates the normalization layers based on the timestep.

```mermaid
flowchart TB
    subgraph TimeEmb[Time Embedding Processing]
        T[Timestep t] --> Sin[Sinusoidal<br/>Encoding 256]
        Sin --> MLP1[MLP<br/>256→1536]
        MLP1 --> Proj[Projection<br/>1536→9216]
        Proj --> Split[Split into<br/>6 × 1536]
    end
    
    subgraph Modulation[Modulation Parameters]
        Split --> S0[e[0]: Self-attn shift]
        Split --> S1[e[1]: Self-attn scale]
        Split --> S2[e[2]: Self-attn gate]
        Split --> S3[e[3]: FFN shift]
        Split --> S4[e[4]: FFN scale]
        Split --> S5[e[5]: FFN gate]
    end
    
    subgraph Application[Applied to Block]
        X[Input x] --> N1[LayerNorm]
        S1 --> Scale1[Scale: × 1 + e[1]]
        S0 --> Shift1[Shift: + e[0]]
        N1 --> Scale1
        Scale1 --> Shift1
        Shift1 --> Attn[Self-Attention]
        Attn --> Gate1[Gate: × e[2]]
        S2 --> Gate1
        Gate1 --> Res1[+ residual]
    end
    
    style TimeEmb fill:#E1BEE7
    style Modulation fill:#FFE0B2
    style Application fill:#C8E6C9
```

### Code Implementation

```python
# From wan/modules/model.py lines 276
self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

# Forward pass (lines 296-306)
# Combine learned base modulation with time-dependent modulation
e = (self.modulation + e).chunk(6, dim=1)  # Split into 6 params

# Self-attention with modulation
y = self.self_attn(
    self.norm1(x).float() * (1 + e[1]) + e[0],  # Scale then shift
    seq_lens, grid_sizes, freqs
)
with amp.autocast(dtype=torch.float32):
    x = x + y * e[2]  # Gated residual

# FFN with modulation (lines 311-313)
y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])  # Scale then shift
with amp.autocast(dtype=torch.float32):
    x = x + y * e[5]  # Gated residual
```

### Modulation Effects

```mermaid
graph TB
    subgraph EarlySteps[Early Timesteps t ≈ 1000]
        E1[High noise level]
        E1 --> M1[Large scale/shift]
        M1 --> R1[Aggressive denoising]
    end
    
    subgraph MidSteps[Middle Timesteps t ≈ 500]
        E2[Medium noise level]
        E2 --> M2[Moderate scale/shift]
        M2 --> R2[Balanced processing]
    end
    
    subgraph LateSteps[Late Timesteps t ≈ 0]
        E3[Low noise level]
        E3 --> M3[Small scale/shift]
        M3 --> R3[Fine-tuning details]
    end
```

**Key Insight**: Different timesteps require different processing strategies. AdaLN allows the network to adapt dynamically.

---

## RoPE (Rotary Position Embedding)

### 3D RoPE for Video

RoPE encodes positional information by rotating query and key vectors.

```mermaid
flowchart TB
    subgraph VideoGrid[Video Grid]
        G[Grid: F × H × W<br/>81 × 30 × 52]
    end
    
    subgraph FreqComputation[Frequency Computation]
        G --> F_freq[Frame freqs<br/>81 positions]
        G --> H_freq[Height freqs<br/>30 positions]
        G --> W_freq[Width freqs<br/>52 positions]
    end
    
    subgraph HeadDimSplit[Split Head Dimension 128]
        HD[Head dim: 128] --> Split[Split into 3 parts]
        Split --> F_dim[Frame: 64 dim]
        Split --> H_dim[Height: 32 dim]
        Split --> W_dim[Width: 32 dim]
    end
    
    subgraph RoPEApplication[Apply Rotations]
        QK[Q or K<br/>B×L×12×128] --> Complex[View as complex<br/>B×L×12×64]
        F_freq --> Rot_F[Rotate frame dims]
        H_freq --> Rot_H[Rotate height dims]
        W_freq --> Rot_W[Rotate width dims]
        Complex --> Rot_F
        Complex --> Rot_H
        Complex --> Rot_W
        Rot_F --> Combine[Combine rotations]
        Rot_H --> Combine
        Rot_W --> Combine
        Combine --> Out[Rotated Q or K<br/>B×L×12×128]
    end
    
    style RoPEApplication fill:#E1BEE7,stroke:#7B1FA2,stroke-width:2px
```

### Head Dimension Split

For head dimension 128:
```
Total: 128 dimensions
├─ Frame (temporal): 64 dims  (128 - 2×(128/3)) = 64
├─ Height (spatial): 32 dims  (128/3) = 32
└─ Width (spatial):  32 dims  (128/3) = 32
```

### Frequency Computation

```python
# From wan/modules/model.py lines 32-39
def rope_params(max_seq_len, dim, theta=10000):
    """Compute RoPE frequency parameters."""
    freqs = torch.outer(
        torch.arange(max_seq_len),  # Position indices
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).float() / dim)
    )
    freqs = torch.polar(torch.ones_like(freqs), freqs)  # Convert to complex
    return freqs
```

### Rotation Application

```python
# From wan/modules/model.py lines 42-70 (simplified)
def rope_apply(x, grid_sizes, freqs):
    """
    Apply 3D RoPE to queries or keys.
    
    Args:
        x: [B, L, num_heads, head_dim]
        grid_sizes: [B, 3] - (F, H, W) for each sample
        freqs: Precomputed rotation parameters
    """
    # Split freqs into frame, height, width components
    freqs_frame, freqs_h, freqs_w = freqs.split([64, 32, 32], dim=1)
    
    for i, (f, h, w) in enumerate(grid_sizes):
        # Convert to complex representation
        x_complex = torch.view_as_complex(x[i].float().reshape(..., 2))
        
        # Build 3D frequency grid
        freqs_3d = torch.cat([
            freqs_frame[:f].expand(f, h, w, -1),  # Frame dimension
            freqs_h[:h].expand(f, h, w, -1),      # Height dimension
            freqs_w[:w].expand(f, h, w, -1)       # Width dimension
        ], dim=-1)
        
        # Apply rotation (complex multiplication)
        x_rotated = x_complex * freqs_3d
        
    return x_rotated.float()
```

### Visualization of Rotation

```mermaid
graph LR
    subgraph Position1[Position i]
        Q1[Query at pos i] --> R1[Rotate by θ×i]
        K1[Key at pos i] --> R1_k[Rotate by θ×i]
    end
    
    subgraph Position2[Position j]
        Q2[Query at pos j] --> R2[Rotate by θ×j]
        K2[Key at pos j] --> R2_k[Rotate by θ×j]
    end
    
    subgraph DotProduct[Attention Score]
        R1 --> Dot[Q·K^T]
        R2_k --> Dot
        Dot --> Rel[Depends on<br/>relative position<br/>i - j]
    end
    
    style Rel fill:#FFE0B2
```

**Key Property**: After rotation, \(Q_i \cdot K_j^T\) only depends on the relative position \((i-j)\), not absolute positions.

---

## Patch Embedding

### 3D Convolution

```mermaid
flowchart LR
    Input[Video Latents<br/>16×81×60×104] --> Conv[3D Convolution<br/>kernel=1,2,2<br/>stride=1,2,2<br/>16→1536 channels]
    Conv --> Output[Embedded<br/>1536×81×30×52]
    Output --> Flatten[Flatten spatial<br/>transpose]
    Flatten --> Tokens[Tokens<br/>B×126360×1536]
    
    style Conv fill:#BBDEFB,stroke:#1976D2,stroke-width:2px
```

### Implementation

```python
# From wan/modules/model.py line 474
self.patch_embedding = nn.Conv3d(
    in_dim,        # 16 (VAE latent channels)
    dim,           # 1536 (hidden dimension)
    kernel_size=patch_size,  # (1, 2, 2)
    stride=patch_size        # (1, 2, 2)
)
```

### Dimension Reduction

```
Input:  [16, 81, 60, 104]
        ↓ Conv3D (kernel=stride=(1,2,2))
Output: [1536, 81, 30, 52]
        ↓ Flatten and transpose
Tokens: [126360, 1536]  where 126360 = 81 × 30 × 52
```

### Parameter Count

| Component | Calculation | Parameters |
|-----------|-------------|------------|
| Conv3D weights | 16 × 1536 × 1 × 2 × 2 | 98,304 |
| Conv3D bias | 1536 | 1,536 |
| **Total** | | **99,840** |

---

## Output Head

### Architecture

```mermaid
flowchart LR
    Input[Tokens<br/>B×L×1536] --> Mod[Modulation<br/>scale + shift]
    Time[Time embedding<br/>B×1536] --> Mod
    Mod --> Norm[LayerNorm]
    Norm --> Linear[Linear<br/>1536 → 64]
    Linear --> Reshape[Unpatchify<br/>Reshape to video]
    Reshape --> Output[Latents<br/>B×16×F×H×W]
    
    style Linear fill:#BBDEFB,stroke:#1976D2,stroke-width:2px
```

### Implementation

```python
# From wan/modules/model.py lines 320-347
class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        # dim=1536, out_dim=16, patch_size=(1,2,2)
        super().__init__()
        
        # Output dimension = 16 channels × 1×2×2 patch = 64
        out_dim = math.prod(patch_size) * out_dim  # 1×2×2×16 = 64
        
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)  # 1536 → 64
        
        # Modulation parameters (2: scale and shift)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
    
    def forward(self, x, e):
        # e: time embedding [B, 1536]
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        x = self.head(self.norm(x) * (1 + e[1]) + e[0])
        return x
```

### Unpatchify Operation

Converts flattened tokens back to 3D video structure:

```python
# From wan/modules/model.py lines 602-625
def unpatchify(self, x, grid_sizes):
    """
    x: [B, L, 64] - flattened tokens
    grid_sizes: [B, 3] - (F, H, W) dimensions
    
    Returns: List of [16, F, H, W] tensors
    """
    c = self.out_dim  # 16
    out = []
    for u, v in zip(x, grid_sizes.tolist()):
        # Reshape: [F×H×W, 64] → [F, H, W, 1, 2, 2, 16]
        u = u[:math.prod(v)].view(*v, *self.patch_size, c)
        
        # Rearrange: [F,H,W,1,2,2,16] → [16,F,H,W]
        u = torch.einsum('fhwpqrc->cfphqwr', u)
        u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
        out.append(u)
    return out
```

**Visualization**:
```
Tokens:    [126360, 64]
Reshape:   [81, 30, 52, 1, 2, 2, 16]
Einsum:    [16, 81, 30, 52, 1, 2, 2]  (rearrange dimensions)
Reshape:   [16, 81×1, 30×2, 52×2]
Final:     [16, 81, 60, 104]
```

---

## Flash Attention

### Standard Attention vs Flash Attention

```mermaid
graph TB
    subgraph Standard[Standard Attention]
        S1[Compute QK^T<br/>O L² memory] --> S2[Softmax<br/>O L² memory]
        S2 --> S3[Multiply by V<br/>O L memory]
        S3 --> S4[Output]
    end
    
    subgraph Flash[Flash Attention]
        F1[Chunked computation<br/>O L memory] --> F2[Fused kernel<br/>O L memory]
        F2 --> F3[Online softmax<br/>O L memory]
        F3 --> F4[Output]
    end
    
    style Standard fill:#FFCDD2
    style Flash fill:#C8E6C9
```

### Implementation

```python
# From wan/modules/attention.py lines 24-130
def flash_attention(q, k, v, q_lens=None, k_lens=None, ...):
    """
    Flash Attention with variable sequence lengths.
    
    Args:
        q: [B, Lq, Nq, C1] - queries
        k: [B, Lk, Nk, C1] - keys
        v: [B, Lk, Nk, C2] - values
        q_lens: [B] - actual query lengths (for padding)
        k_lens: [B] - actual key lengths (for padding)
    
    Uses Flash Attention 2 or 3 for efficient computation.
    """
    # Convert to variable-length format
    q = torch.cat([u[:v] for u, v in zip(q, q_lens)])  # Remove padding
    k = torch.cat([u[:v] for u, v in zip(k, k_lens)])
    v = torch.cat([u[:v] for u, v in zip(v, k_lens)])
    
    # Call optimized Flash Attention kernel
    if FLASH_ATTN_3_AVAILABLE:
        x = flash_attn_interface.flash_attn_varlen_func(...)
    else:
        x = flash_attn.flash_attn_varlen_func(...)
    
    return x
```

### Memory Comparison

For L=126,360 tokens, hidden dim=1536:

| Operation | Standard | Flash |
|-----------|----------|-------|
| QK^T | ~60 GB | ~1 GB |
| Attention weights | ~60 GB | ~1 GB |
| Peak memory | ~60 GB | ~2 GB |
| Speed | 1× | ~2-3× |

**Flash Attention is essential for long video sequences!**

---

## Summary: Component Interconnections

```mermaid
graph TB
    PE[Patch Embedding<br/>99K params] --> TB1
    
    subgraph TB1[Transformer Block ×30]
        SA[Self-Attention<br/>9.4M params]
        CA[Cross-Attention<br/>9.4M params]
        FFN[Feed-Forward<br/>27.5M params]
        
        SA --> CA
        CA --> FFN
    end
    
    TB1 --> TB2[Next Block...]
    TB2 --> TBN[Block 30]
    
    TBN --> HEAD[Output Head<br/>98K params]
    
    TE[Text Embedding<br/>18.9M params] --> CA
    TIME[Time Embedding<br/>6.3M params] --> SA
    TIME --> FFN
    TIME --> HEAD
    
    style TB1 fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
```

### Per-Block Parameter Count (30 blocks)

| Component | Parameters | Percentage |
|-----------|------------|------------|
| Self-Attention | 9,440,256 | ~20% |
| Cross-Attention | 9,440,256 | ~20% |
| Feed-Forward | 27,525,120 | ~59% |
| Modulation | 9,216 | ~0.02% |
| Normalization | 6,144 | ~0.01% |
| **Per Block Total** | ~46.4M | 100% |
| **All 30 Blocks** | ~1.39B | ~99% of model |

---

## Next Steps

- **[Text Conditioning →](./dit_text_conditioning.md)**: Deep dive into cross-attention
- **[Mathematical Formulations →](./dit_mathematical_formulations.md)**: Equations and derivations
- **[Parameters & Shapes →](./dit_parameters_and_shapes.md)**: Complete parameter analysis

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)





