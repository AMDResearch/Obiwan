# Mathematical Formulations: WAN2.1 Diffusion Transformer

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Introduction

This document provides detailed mathematical formulations for all components of the WAN2.1 Diffusion Transformer. We use standard notation and include derivations where helpful for understanding.

---

## Table of Contents

1. [Notation](#notation)
2. [Self-Attention with RoPE](#self-attention-with-rope)
3. [Cross-Attention](#cross-attention)
4. [Normalization Layers](#normalization-layers)
5. [Adaptive Layer Normalization (AdaLN)](#adaptive-layer-normalization-adaln)
6. [Time Embeddings](#time-embeddings)
7. [3D Rotary Position Embeddings](#3d-rotary-position-embeddings)
8. [Feed-Forward Network](#feed-forward-network)
9. [Complete Transformer Block](#complete-transformer-block)

---

## Notation

### General Notation

| Symbol | Meaning | Example Value |
|--------|---------|---------------|
| $ B $ | Batch size | 1 |
| $ L $ | Sequence length (video tokens) | 126,360 |
| $ N $ | Text sequence length | 512 |
| $ d $ | Hidden dimension | 1536 |
| $ d_h $ | Head dimension | 128 |
| $ h $ | Number of attention heads | 12 |
| $ d_{ff} $ | FFN intermediate dimension | 8960 |
| $ F $ | Number of frames | 81 |
| $ H $ | Height in patches | 30 |
| $ W $ | Width in patches | 52 |

### Tensor Notation

- **Bold lowercase** (e.g., $\mathbf{x}$): Vectors
- **Bold uppercase** (e.g., $\mathbf{X}$): Matrices
- $ \mathbf{X}_{i,:} $: Row $ i $ of matrix $ \mathbf{X} $
- $ \mathbf{X}_{:,j} $: Column $ j $ of matrix $ \mathbf{X} $

---

## Self-Attention with RoPE

### Standard Multi-Head Attention

Given input $ \mathbf{X} \in \mathbb{R}^{B \times L \times d} $, multi-head self-attention computes:

$$
\text{MultiHead}(\mathbf{X}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \mathbf{W}^O
$$

where each head is computed as:

$$
\text{head}_i = \text{Attention}(\mathbf{X}\mathbf{W}_i^Q, \mathbf{X}\mathbf{W}_i^K, \mathbf{X}\mathbf{W}_i^V)
$$

### Attention Function

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_h}}\right)\mathbf{V}
$$

where:
- $ \mathbf{Q} \in \mathbb{R}^{B \times L \times d} $: Queries
- $ \mathbf{K} \in \mathbb{R}^{B \times L \times d} $: Keys
- $ \mathbf{V} \in \mathbb{R}^{B \times L \times d} $: Values

### Projection Matrices

For the 1.3B model ($ d = 1536 $, $ h = 12 $, $ d_h = 128 $):

$$
\begin{align}
\mathbf{W}_i^Q &\in \mathbb{R}^{d \times d_h} = \mathbb{R}^{1536 \times 128} \\
\mathbf{W}_i^K &\in \mathbb{R}^{d \times d_h} = \mathbb{R}^{1536 \times 128} \\
\mathbf{W}_i^V &\in \mathbb{R}^{d \times d_h} = \mathbb{R}^{1536 \times 128} \\
\mathbf{W}^O &\in \mathbb{R}^{d \times d} = \mathbb{R}^{1536 \times 1536}
\end{align}
$$

### With RoPE (Rotary Position Embeddings)

RoPE modifies queries and keys before computing attention:

$$
\text{Attention}_{\text{RoPE}}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\text{RoPE}(\mathbf{Q})\text{RoPE}(\mathbf{K})^T}{\sqrt{d_h}}\right)\mathbf{V}
$$

See [3D Rotary Position Embeddings](#3d-rotary-position-embeddings) for details on $ \text{RoPE}(\cdot) $.

### Query/Key Normalization

Before computing attention, WAN2.1 applies RMSNorm to queries and keys:

$$
\begin{align}
\mathbf{Q}' &= \text{RMSNorm}(\mathbf{Q}) \\
\mathbf{K}' &= \text{RMSNorm}(\mathbf{K})
\end{align}
$$

This improves training stability and is enabled by default (`qk_norm=True`).

### Complete Self-Attention Formula

$$
\text{SelfAttn}(\mathbf{X}) = \text{Concat}\left(\text{head}_1, \ldots, \text{head}_{12}\right) \mathbf{W}^O
$$

where:

$$
\text{head}_i = \text{softmax}\left(\frac{\text{RoPE}(\text{RMSNorm}(\mathbf{X}\mathbf{W}_i^Q))\text{RoPE}(\text{RMSNorm}(\mathbf{X}\mathbf{W}_i^K))^T}{\sqrt{128}}\right)(\mathbf{X}\mathbf{W}_i^V)
$$

---

## Cross-Attention

Cross-attention allows video tokens to query text embeddings.

### Mathematical Definition

Given:
- Video tokens: $ \mathbf{X}_v \in \mathbb{R}^{B \times L \times d} $
- Text embeddings: $ \mathbf{X}_t \in \mathbb{R}^{B \times N \times d} $

Cross-attention computes:

$$
\text{CrossAttn}(\mathbf{X}_v, \mathbf{X}_t) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \mathbf{W}^O
$$

where:

$$
\text{head}_i = \text{Attention}(\mathbf{X}_v\mathbf{W}_i^Q, \mathbf{X}_t\mathbf{W}_i^K, \mathbf{X}_t\mathbf{W}_i^V)
$$

### Key Difference from Self-Attention

| Component | Self-Attention | Cross-Attention |
|-----------|----------------|-----------------|
| **Query source** | $ \mathbf{X}_v $ (video) | $ \mathbf{X}_v $ (video) |
| **Key source** | $ \mathbf{X}_v $ (video) | $ \mathbf{X}_t $ (text) |
| **Value source** | $ \mathbf{X}_v $ (video) | $ \mathbf{X}_t $ (text) |

### Attention Scores

For video token $ i $ and text token $ j $:

$$
\alpha_{ij} = \frac{\exp\left(\frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_h}}\right)}{\sum_{j'=1}^{N} \exp\left(\frac{\mathbf{q}_i \cdot \mathbf{k}_{j'}}{\sqrt{d_h}}\right)}
$$

where:
- $ \mathbf{q}_i = \text{RMSNorm}(\mathbf{X}_{v,i,:}\mathbf{W}^Q) $: Query for video token $ i $
- $ \mathbf{k}_j = \text{RMSNorm}(\mathbf{X}_{t,j,:}\mathbf{W}^K) $: Key for text token $ j $

### Output for Video Token $ i $

$$
\mathbf{o}_i = \sum_{j=1}^{N} \alpha_{ij} \mathbf{v}_j
$$

where $ \mathbf{v}_j = \mathbf{X}_{t,j,:}\mathbf{W}^V $ is the value for text token $ j $.

### Complete Formula with Multi-Head

$$
\text{CrossAttn}(\mathbf{X}_v, \mathbf{X}_t) = \text{Concat}\left(\bigoplus_{i=1}^{h} \text{head}_i\right) \mathbf{W}^O
$$

where:

$$
\text{head}_i = \text{softmax}\left(\frac{\text{RMSNorm}(\mathbf{X}_v\mathbf{W}_i^Q)\text{RMSNorm}(\mathbf{X}_t\mathbf{W}_i^K)^T}{\sqrt{d_h}}\right)(\mathbf{X}_t\mathbf{W}_i^V)
$$

**Note**: No RoPE in cross-attention because text doesn't have spatial structure.

---

## Normalization Layers

### RMSNorm (Root Mean Square Normalization)

Used for query/key normalization in attention.

$$
\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \mathbf{g}
$$

where:

$$
\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}
$$

- $ \mathbf{g} \in \mathbb{R}^d $: Learnable gain parameter (initialized to 1)
- $ \epsilon = 10^{-5} $: Small constant for numerical stability
- $ \odot $: Element-wise multiplication

**Properties**:
- Simpler than LayerNorm (no mean centering)
- Computationally efficient
- Effective for attention normalization

**Code reference** (`model.py` lines 73-89):

```python
class WanRMSNorm(nn.Module):
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

### LayerNorm

Used for pre-normalization in transformer blocks.

$$
\text{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sigma} \odot \mathbf{g} + \mathbf{b}
$$

where:

$$
\begin{align}
\mu &= \frac{1}{d}\sum_{i=1}^{d} x_i \\
\sigma &= \sqrt{\frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2 + \epsilon}
\end{align}
$$

- $ \mathbf{g} \in \mathbb{R}^d $: Learnable scale parameter
- $ \mathbf{b} \in \mathbb{R}^d $: Learnable bias parameter
- $ \epsilon = 10^{-6} $: Numerical stability constant

**WAN2.1 Configuration**:
- For self-attention and FFN: `elementwise_affine=False` (no $ \mathbf{g}, \mathbf{b} $)
- For cross-attention (if `cross_attn_norm=True`): `elementwise_affine=True`

---

## Adaptive Layer Normalization (AdaLN)

AdaLN modulates normalization with timestep information.

### Modulation Function

Given:
- Input: $ \mathbf{x} \in \mathbb{R}^{B \times L \times d} $
- Time embedding: $ \mathbf{e} \in \mathbb{R}^{B \times d} $
- Modulation parameters: $ \mathbf{s}, \mathbf{t} \in \mathbb{R}^{B \times d} $ (scale and shift)

Modulated normalization:

$$
\text{AdaLN}(\mathbf{x}, \mathbf{s}, \mathbf{t}) = \text{LayerNorm}(\mathbf{x}) \odot (1 + \mathbf{s}) + \mathbf{t}
$$

### Full AdaLN Process

1. **Compute time embedding**:
   $$
   \mathbf{e} = \text{MLP}_{\text{time}}(\text{SinEmbed}(t))
   $$

2. **Project to modulation parameters**:
   $$
   [\mathbf{s}_1, \mathbf{t}_1, \mathbf{g}_1, \mathbf{s}_2, \mathbf{t}_2, \mathbf{g}_2] = \text{Linear}_{d \to 6d}(\mathbf{e})
   $$
   
   Reshape to: $ \mathbf{e}' \in \mathbb{R}^{B \times 6 \times d} $

3. **Apply to self-attention**:
   $$
   \mathbf{x}_{\text{attn}} = \text{SelfAttn}(\text{AdaLN}(\mathbf{x}, \mathbf{s}_1, \mathbf{t}_1))
   $$

4. **Modulated residual**:
   $$
   \mathbf{x}' = \mathbf{x} + \mathbf{g}_1 \odot \mathbf{x}_{\text{attn}}
   $$

5. **Apply to FFN**:
   $$
   \mathbf{x}_{\text{ffn}} = \text{FFN}(\text{AdaLN}(\mathbf{x}', \mathbf{s}_2, \mathbf{t}_2))
   $$

6. **Modulated residual**:
   $$
   \mathbf{x}'' = \mathbf{x}' + \mathbf{g}_2 \odot \mathbf{x}_{\text{ffn}}
   $$

### Learnable Modulation Bias

Each transformer block has a learnable modulation bias:

$$
\mathbf{m} \in \mathbb{R}^{1 \times 6 \times d}
$$

Applied as:

$$
\mathbf{e}' = \mathbf{m} + \text{Linear}_{d \to 6d}(\mathbf{e})
$$

Initialized from $ \mathcal{N}(0, d^{-0.5}) $.

---

## Time Embeddings

### Sinusoidal Positional Encoding

For timestep $ t \in [0, 1000] $:

$$
\text{SinEmbed}(t)_i = \begin{cases}
\cos\left(\frac{t}{10000^{2i/d_{\text{freq}}}}\right) & \text{if } i < d_{\text{freq}}/2 \\
\sin\left(\frac{t}{10000^{2(i-d_{\text{freq}}/2)/d_{\text{freq}}}}\right) & \text{if } i \geq d_{\text{freq}}/2
\end{cases}
$$

where $ d_{\text{freq}} = 256 $.

**Properties**:
- Unique encoding for each timestep
- Smooth transitions between timesteps
- Captures multi-scale temporal information

### Time MLP

Two-layer MLP with SiLU activation:

$$
\mathbf{e} = \text{Linear}_{d_{\text{freq}} \to d}(\text{SiLU}(\text{Linear}_{d_{\text{freq}} \to d}(\text{SinEmbed}(t))))
$$

For 1.3B model: $ 256 \to 1536 \to 1536 $

### Time Projection

Expands to 6 modulation parameters:

$$
\mathbf{e}' = \text{Linear}_{d \to 6d}(\text{SiLU}(\mathbf{e}))
$$

For 1.3B model: $ 1536 \to 9216 $, then reshaped to $ [B, 6, 1536] $

---

## 3D Rotary Position Embeddings

### RoPE Overview

Rotary Position Embedding (RoPE) applies rotation to query and key vectors based on their position.

For 1D sequence at position $ p $:

$$
\text{RoPE}(\mathbf{x}, p) = \begin{bmatrix}
x_1 \cos(p\theta_1) - x_2 \sin(p\theta_1) \\
x_1 \sin(p\theta_1) + x_2 \cos(p\theta_1) \\
x_3 \cos(p\theta_2) - x_4 \sin(p\theta_2) \\
x_3 \sin(p\theta_2) + x_4 \cos(p\theta_2) \\
\vdots
\end{bmatrix}
$$

where $ \theta_i = 10000^{-2i/d_h} $.

### 3D Extension for Video

For video at position $ (f, h, w) $ (frame, height, width):

Split $ d_h = 128 $ into three parts:
- Temporal: $ d_t = 42 $ dimensions
- Height: $ d_h = 43 $ dimensions  
- Width: $ d_w = 43 $ dimensions

*Note: $ 42 + 43 + 43 = 128 $, with 42 = 128 - 2×43*

Apply RoPE separately to each part:

$$
\text{RoPE}_{3D}(\mathbf{x}, f, h, w) = \begin{bmatrix}
\text{RoPE}(\mathbf{x}_{1:42}, f) \\
\text{RoPE}(\mathbf{x}_{43:85}, h) \\
\text{RoPE}(\mathbf{x}_{86:128}, w)
\end{bmatrix}
$$

### Frequency Computation

Precompute complex frequencies for each dimension:

$$
\mathbf{F}_{\text{freq}} = e^{i \cdot \text{pos} \cdot \theta} = \cos(\text{pos} \cdot \theta) + i \sin(\text{pos} \cdot \theta)
$$

where:
- $ \text{pos} \in [0, 1023] $: Maximum position
- $ \theta_j = \frac{1}{10000^{2j/d}} $: Frequency for dimension $ j $

**Code reference** (`model.py` lines 32-39):

```python
def rope_params(max_seq_len, dim, theta=10000):
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs
```

### Application to Q/K

For each video token at position $ (f, h, w) $:

1. View Q/K as complex numbers: $ \mathbf{q} \in \mathbb{C}^{d_h/2} $
2. Multiply by precomputed frequencies:
   $$
   \mathbf{q}'_{(f,h,w)} = \mathbf{q} \odot \mathbf{F}_{f, h, w}
   $$
3. Convert back to real representation

**Properties**:
- Encodes relative positions in 3D
- No additional parameters
- Computationally efficient (precomputed)

---

## Feed-Forward Network

### Architecture

Two-layer MLP with expansion:

$$
\text{FFN}(\mathbf{x}) = \mathbf{W}_2 \cdot \text{GELU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
$$

where:
- $ \mathbf{W}_1 \in \mathbb{R}^{d \times d_{ff}} = \mathbb{R}^{1536 \times 8960} $
- $ \mathbf{W}_2 \in \mathbb{R}^{d_{ff} \times d} = \mathbb{R}^{8960 \times 1536} $
- $ \mathbf{b}_1 \in \mathbb{R}^{d_{ff}} $, $ \mathbf{b}_2 \in \mathbb{R}^{d} $

### GELU Activation

Gaussian Error Linear Unit (approximation):

$$
\text{GELU}(x) \approx x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right)\right]
$$

where $ \Phi(x) $ is the cumulative distribution function of the standard normal distribution.

**Properties**:
- Smooth, non-monotonic
- Probabilistic interpretation
- Better than ReLU for transformers

### Expansion Ratio

$$
r = \frac{d_{ff}}{d} = \frac{8960}{1536} \approx 5.83
$$

Typical range: 4-8× (WAN2.1 uses ~5.83×)

---

## Complete Transformer Block

### Mathematical Formulation

Given:
- Input: $ \mathbf{X} \in \mathbb{R}^{B \times L \times d} $
- Text: $ \mathbf{T} \in \mathbb{R}^{B \times N \times d} $
- Time params: $ [\mathbf{s}_1, \mathbf{t}_1, \mathbf{g}_1, \mathbf{s}_2, \mathbf{t}_2, \mathbf{g}_2] \in \mathbb{R}^{B \times 6 \times d} $

**Step 1: Self-Attention**

$$
\begin{align}
\tilde{\mathbf{X}}_1 &= \text{LayerNorm}(\mathbf{X}) \odot (1 + \mathbf{s}_1) + \mathbf{t}_1 \\
\mathbf{A}_1 &= \text{SelfAttn}_{\text{RoPE}}(\tilde{\mathbf{X}}_1) \\
\mathbf{X}_1 &= \mathbf{X} + \mathbf{g}_1 \odot \mathbf{A}_1
\end{align}
$$

**Step 2: Cross-Attention**

$$
\begin{align}
\tilde{\mathbf{X}}_2 &= \text{LayerNorm}(\mathbf{X}_1) \quad \text{(if cross\_attn\_norm=True)} \\
\mathbf{A}_2 &= \text{CrossAttn}(\tilde{\mathbf{X}}_2, \mathbf{T}) \\
\mathbf{X}_2 &= \mathbf{X}_1 + \mathbf{A}_2
\end{align}
$$

**Step 3: Feed-Forward**

$$
\begin{align}
\tilde{\mathbf{X}}_3 &= \text{LayerNorm}(\mathbf{X}_2) \odot (1 + \mathbf{s}_2) + \mathbf{t}_2 \\
\mathbf{A}_3 &= \text{FFN}(\tilde{\mathbf{X}}_3) \\
\mathbf{X}_3 &= \mathbf{X}_2 + \mathbf{g}_2 \odot \mathbf{A}_3
\end{align}
$$

**Output**: $ \mathbf{X}_3 $

### Expanded Form

Combining all equations:

$$
\begin{align}
\mathbf{X}_{out} = \mathbf{X} &+ \mathbf{g}_1 \odot \text{SelfAttn}(\text{LN}(\mathbf{X}) \odot (1 + \mathbf{s}_1) + \mathbf{t}_1) \\
&+ \text{CrossAttn}(\text{LN}(\mathbf{X}'), \mathbf{T}) \\
&+ \mathbf{g}_2 \odot \text{FFN}(\text{LN}(\mathbf{X}'') \odot (1 + \mathbf{s}_2) + \mathbf{t}_2)
\end{align}
$$

where $ \mathbf{X}' $ and $ \mathbf{X}'' $ are intermediate values.

---

## Output Head

### Formulation

After 30 transformer blocks, output head predicts the denoised latent:

$$
\mathbf{Y} = \text{Linear}_{d \to C \cdot P}(\text{LayerNorm}(\mathbf{X}_{30}) \odot (1 + \mathbf{s}_{\text{head}}) + \mathbf{t}_{\text{head}}))
$$

where:
- $ C = 16 $: Output channels
- $ P = 1 \times 2 \times 2 = 4 $: Patch size volume
- $ C \cdot P = 64 $: Total output dimension per token

### Unpatchify

Reshape $ \mathbf{Y} \in \mathbb{R}^{B \times L \times 64} $ back to video:

1. Reshape: $ [B, F \times H \times W, 16 \times 1 \times 2 \times 2] \to [B, F, H, W, 1, 2, 2, 16] $
2. Rearrange: $ [B, 16, F \times 1, H \times 2, W \times 2] $
3. Output: $ [B, 16, F, 2H, 2W] $

For 832×480 video:
- Input to head: $ [1, 126360, 1536] $
- After head: $ [1, 126360, 64] $
- After unpatchify: $ [1, 16, 81, 60, 104] $

---

## Parameter Count Formulas

### Self-Attention

$$
\begin{align}
N_{\text{self-attn}} &= 4d^2 + 2d \\
&= 4 \times 1536^2 + 2 \times 1536 \\
&= 9,440,256 + 3,072 \\
&= 9,443,328
\end{align}
$$

Breakdown:
- Q, K, V projections: $ 3 \times d \times d = 3 \times 1536^2 $
- Output projection: $ d \times d = 1536^2 $
- RMSNorm (Q, K): $ 2 \times d = 2 \times 1536 $

### Cross-Attention

$$
N_{\text{cross-attn}} = 4d^2 + 2d = 9,443,328
$$

Same as self-attention (same dimensions).

### Feed-Forward Network

$$
\begin{align}
N_{\text{ffn}} &= 2 \times d \times d_{ff} \\
&= 2 \times 1536 \times 8960 \\
&= 27,525,120
\end{align}
$$

### Single Transformer Block

$$
\begin{align}
N_{\text{block}} &= N_{\text{self-attn}} + N_{\text{cross-attn}} + N_{\text{ffn}} + N_{\text{norms}} \\
&\approx 9.4M + 9.4M + 27.5M + 0.1M \\
&\approx 46.4M
\end{align}
$$

### Total Model

$$
\begin{align}
N_{\text{total}} &\approx 30 \times N_{\text{block}} + N_{\text{embed}} + N_{\text{head}} \\
&\approx 30 \times 46.4M + 50M + 10M \\
&\approx 1,392M + 60M \\
&\approx 1,450M
\end{align}
$$

Actual: **~1.3 billion parameters** (slight variations due to additional components).

---

## Computational Complexity

### Self-Attention

$$
\mathcal{O}(L^2 d + Ld^2)
$$

- $ L^2 d $: Computing attention scores
- $ Ld^2 $: Linear projections

For $ L = 126,360 $, $ d = 1536 $:
- Attention: $ 126,360^2 \times 1536 \approx 2.45 \times 10^{13} $ FLOPs
- Projections: $ 126,360 \times 1536^2 \approx 2.98 \times 10^{11} $ FLOPs

**Bottleneck**: Attention computation is $ O(L^2) $!

### Cross-Attention

$$
\mathcal{O}(LNd + Ld^2 + Nd^2)
$$

- $ LNd $: Computing attention scores (video × text)
- $ Ld^2 + Nd^2 $: Linear projections

For $ L = 126,360 $, $ N = 512 $, $ d = 1536 $:
- Attention: $ 126,360 \times 512 \times 1536 \approx 9.93 \times 10^{10} $ FLOPs
- Much cheaper than self-attention (linear in $ L $ instead of quadratic)

### Feed-Forward Network

$$
\mathcal{O}(Ld \cdot d_{ff})
$$

For $ L = 126,360 $, $ d = 1536 $, $ d_{ff} = 8960 $:
- FFN: $ 2 \times 126,360 \times 1536 \times 8960 \approx 3.48 \times 10^{12} $ FLOPs

### Total per Forward Pass

$$
\begin{align}
\text{FLOPs} &\approx 30 \times (\mathcal{O}_{\text{self}} + \mathcal{O}_{\text{cross}} + \mathcal{O}_{\text{ffn}}) \\
&\approx 30 \times (2.45 \times 10^{13} + 9.93 \times 10^{10} + 3.48 \times 10^{12}) \\
&\approx 8.4 \times 10^{14} \text{ FLOPs}
\end{align}
$$

**~840 TFLOPs per inference** (832×480, 81 frames)

---

## Summary

### Key Mathematical Components

1. **Self-Attention with RoPE**: Captures video structure with 3D positional encoding
2. **Cross-Attention**: Integrates text guidance via Query-Key-Value mechanism
3. **AdaLN**: Timestep conditioning through modulated normalization
4. **FFN**: Non-linear transformation with GELU activation

### Critical Parameters (1.3B Model)

| Component | Dimension | Value |
|-----------|-----------|-------|
| Hidden dim | $ d $ | 1536 |
| Heads | $ h $ | 12 |
| Head dim | $ d_h $ | 128 |
| FFN dim | $ d_{ff} $ | 8960 |
| Layers | $ L_{\text{blocks}} $ | 30 |

### Complexity Hierarchy

1. **Self-Attention**: $ O(L^2 d) $ - Most expensive
2. **FFN**: $ O(Ld \cdot d_{ff}) $ - Second most expensive
3. **Cross-Attention**: $ O(LNd) $ - Relatively cheap (linear in $ L $)

---

## Next Steps

- **[Parameters & Shapes →](./dit_parameters_and_shapes.md)**: Detailed parameter analysis
- **[Code Walkthrough →](./dit_code_walkthrough.md)**: Implementation details

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)





