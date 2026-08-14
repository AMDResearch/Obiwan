# 04 — DiT: Diffusion Transformer Architecture (TI2V-5B)

This document covers the core of the WAN 2.2 TI2V-5B model: the 30-layer Diffusion Transformer (DiT) that iteratively denoises 48-channel latents conditioned on text embeddings and a **per-token timestep**.

Structurally the backbone is close to the Wan2.1 T2V DiT, but with three important differences:

1. **Per-token time modulation** — the timestep tensor is `[B, seq_len]` rather than `[B]`, producing `e0 ∈ [B, seq_len, 6, dim]` instead of `e0 ∈ [B, 6, dim]`.
2. **No CLIP / no dual-stream cross-attention** — the cross-attention is single-stream (text only). No `img_emb`, no `k_img` / `v_img` / `norm_k_img`.
3. **48-channel in/out** — the DiT sees pure noise (no mask / cond-lat channel concatenation).

## Model Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Hidden dim (`dim`) | 3072 | Width of all residual streams |
| Layers | 30 | `Wan22AttentionBlock` instances |
| Attention heads | 24 | Head dim = 3072 / 24 = 128 |
| FFN dim | 14336 | ~4.67x hidden dim |
| Frequency dim | 256 | Sinusoidal timestep embedding input |
| Patch size | (1, 2, 2) | Temporal x Height x Width |
| In channels | 48 | Pure noise (no channel concat) |
| Out channels | 48 | Predicted clean latent channels |
| Text dim | 4096 (projected to 3072) | UMT5-XXL output dim |
| Text max len | 512 | T5 tokenizer limit |
| Window size | (-1, -1) | Global attention (no windowing) |
| QK norm | Yes | RMSNorm on Q, K |
| Cross-attn norm | Yes | Affine LayerNorm before cross-attention (norm3) |
| Modulation | AdaLN-Zero, **per-token** | 6-param for blocks, 2-param for head |
| Positional encoding | 3D RoPE | Separate frequencies for T, H, W |
| `num_train_timesteps` | 1000 | Schedule reference |
| `eps` | 1e-6 | Normalization epsilon |
| Total parameters | ~5B | |

## High-Level Block Diagram

```mermaid
flowchart TB
    subgraph INPUT ["Inputs"]
        X["x: per-sample latent<br/>[48, 31, 44, 80]<br/>(packed into batch + right-pad to seq_len)"]
        T["t: [B, seq_len] per-token timestep"]
        CTX["context: per-sample T5 embeddings<br/>[L_text, 4096]"]
    end

    X --> PATCH["patch_embedding<br/>Conv3d(48 -> 3072, k=(1,2,2), s=(1,2,2))<br/>-> [B, 3072, 31, 22, 40]<br/>flatten + right-pad -> [B, 27280, 3072]"]
    T --> TE["Sinusoidal(256) -> time_embedding MLP -> time_projection<br/>e:  [B, 27280, 3072]<br/>e0: [B, 27280, 6, 3072]"]
    CTX --> TXT_MLP["text_embedding MLP<br/>Linear(4096 -> 3072) -> GELU(tanh) -> Linear(3072 -> 3072)<br/>-> [B, 512, 3072]"]

    PATCH --> BLOCKS["30x Wan22AttentionBlock<br/>per-token AdaLN-Zero (e0)<br/>single-stream text cross-attn<br/>[B, 27280, 3072] -> [B, 27280, 3072]"]
    TE --> BLOCKS
    TXT_MLP --> BLOCKS

    BLOCKS --> HEAD["Wan22Head<br/>2-param per-token AdaLN (from e)<br/>Linear(3072 -> 192)<br/>192 = 1 * 2 * 2 * 48"]
    TE --> HEAD

    HEAD --> UNP["unpatchify<br/>view [31, 22, 40, 1, 2, 2, 48]<br/>einsum 'fhwpqrc->cfphqwr'<br/>-> [48, 31, 44, 80]"]
    UNP --> OUT["Predicted clean latent<br/>per-sample list"]

    style BLOCKS fill:#f5f5f5,stroke:#616161
    style TE fill:#e8f4fd,stroke:#2196F3
```

## Per-Token Timestep Pipeline

The single biggest architectural delta vs. WAN 2.1. The pipeline hands the DiT a `[B, seq_len]` timestep tensor; the DiT expands it into a per-token 6-parameter AdaLN-Zero modulation.

```mermaid
flowchart TB
    subgraph INPUT_T ["Input"]
      TS["t: [B, seq_len]<br/>(expanded from [B] in T2V via t.unsqueeze(1).expand)"]
    end

    TS --> FLAT["t_flat = t.flatten()<br/>[B*seq_len]"]
    FLAT --> SIN["sinusoidal_embedding_1d(256)<br/>-> [B*seq_len, 256] (fp64 internals)"]
    SIN --> TE["time_embedding MLP<br/>Linear(256 -> 3072) -> SiLU -> Linear(3072 -> 3072)"]
    TE --> UNFLAT["unflatten(0, (B, seq_len))<br/>-> e: [B, seq_len, 3072] (fp32)"]
    UNFLAT --> TP["time_projection<br/>SiLU -> Linear(3072 -> 18432)"]
    TP --> E0["unflatten(2, (6, 3072))<br/>-> e0: [B, seq_len, 6, 3072] (fp32)"]
    E0 --> BCAST["to every Wan22AttentionBlock"]
    UNFLAT --> HEAD_E["to Wan22Head as e"]

    style UNFLAT fill:#e8f4fd,stroke:#2196F3
    style E0 fill:#e8f4fd,stroke:#2196F3
```

All the timestep math is computed **in fp32 autocast**, and asserted to be fp32 inside each block and the head — parity with the reference pipeline depends on this.

**Source:** `kenobi/models/wan22/dit/backbone.py` -> `Wan22DiTBackbone.forward`:

```python
# Per-token time embedding: expand [B] -> [B, seq_len] if needed.
if t.dim() == 1:
    t = t.unsqueeze(1).expand(t.size(0), seq_len)
bt = t.size(0)
t_flat = t.flatten()
with amp.autocast(device_type=dev_type, dtype=torch.float32):
    e = self.time_embedding(
        sinusoidal_embedding_1d(self.freq_dim, t_flat).to(device=device).float()
    )
    e = e.unflatten(0, (bt, seq_len))                 # [B, seq_len, dim]
    e0 = self.time_projection(e).unflatten(2, (6, self.dim))  # [B, seq_len, 6, dim]
    assert e.dtype == torch.float32 and e0.dtype == torch.float32
```

## Single Transformer Block: `Wan22AttentionBlock`

Each of the 30 blocks has three parameterised modules plus a learnable `modulation` parameter:

| Submodule | Role | Affine? |
|-----------|------|---------|
| `norm1` | Pre-self-attention LayerNorm | `elementwise_affine=False` (no keys) |
| `self_attn` (`Wan22SelfAttention`) | Self-attention with 3D RoPE, QK-norm | `q`, `k`, `v`, `o`, `norm_q`, `norm_k` |
| `norm3` | Pre-cross-attention LayerNorm | `elementwise_affine=True` (when `cross_attn_norm=True`) |
| `cross_attn` (`Wan22CrossAttention`) | Cross-attention over text (no RoPE) | `q`, `k`, `v`, `o`, `norm_q`, `norm_k` |
| `norm2` | Pre-FFN LayerNorm | `elementwise_affine=False` (no keys) |
| `ffn` | `Linear(3072 -> 14336) -> GELU(tanh) -> Linear(14336 -> 3072)` | — |
| `modulation` | Learnable `[1, 6, 3072]` parameter | — |

```mermaid
flowchart TB
    subgraph BLOCK_I ["Wan22AttentionBlock (x30)"]
        direction TB

        subgraph MOD_MATH ["fp32 autocast: per-token modulation"]
            MODP["self.modulation<br/>[1, 6, 3072]"] --> ADD["modulation.unsqueeze(0) + e0<br/>[B, seq_len, 6, 3072]"]
            E0_IN["e0: [B, seq_len, 6, 3072]"] --> ADD
            ADD --> CH["chunk(6, dim=2) + squeeze<br/>-> shift_msa, scale_msa, gate_msa,<br/>  shift_mlp, scale_mlp, gate_mlp<br/>each [B, seq_len, 3072]"]
        end

        X_IN["x: [B, 27280, 3072]"] --> LN1["norm1: LayerNorm (no affine)"]
        LN1 --> MUL1["norm1(x).float() * (1 + scale_msa) + shift_msa"]
        CH --> MUL1
        MUL1 --> SA["Wan22SelfAttention<br/>+ 3D RoPE on Q, K"]
        SA --> GATE1["y * gate_msa (fp32 autocast)<br/>x = x + that"]
        CH --> GATE1
        X_IN --> GATE1

        GATE1 --> LN3["norm3: LayerNorm(affine)"]
        LN3 --> CA["Wan22CrossAttention<br/>K, V = projected T5 context (no RoPE)"]
        CA --> RES2["x = x + cross_attn_out"]
        GATE1 --> RES2

        RES2 --> LN2["norm2: LayerNorm (no affine)"]
        LN2 --> MUL2["norm2(x).float() * (1 + scale_mlp) + shift_mlp"]
        CH --> MUL2
        MUL2 --> FFN["ffn: Linear(3072 -> 14336) -> GELU(tanh) -> Linear(14336 -> 3072)"]
        FFN --> GATE2["y * gate_mlp (fp32 autocast)<br/>x = x + that"]
        CH --> GATE2
        RES2 --> GATE2

        GATE2 --> X_OUT["x_out: [B, 27280, 3072]"]
    end

    style MOD_MATH fill:#e8f4fd,stroke:#2196F3
    style BLOCK_I fill:#f5f5f5,stroke:#616161
```

### fp32 Modulation Math

The reference expects **every** modulation operation to be evaluated in fp32, even under a bfloat16 autocast context. The backbone uses nested `amp.autocast(device_type=..., dtype=torch.float32)` blocks around the modulation additions and gate multiplications:

```python
def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
    assert e.dtype == torch.float32, "Per-token modulation must be fp32 for parity"

    dev_type = "cuda" if x.is_cuda else "cpu"
    with amp.autocast(device_type=dev_type, dtype=torch.float32):
        mod = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        m.squeeze(2) for m in mod
    )

    # Self-attention with per-token shift/scale modulation
    y = self.self_attn(
        self.norm1(x).float() * (1 + scale_msa) + shift_msa,
        seq_lens, grid_sizes, freqs,
    )
    with amp.autocast(device_type=dev_type, dtype=torch.float32):
        x = x + y * gate_msa

    # Cross-attention (no modulation on the cross-attn path in Wan2.2)
    x = x + self.cross_attn(self.norm3(x), context, context_lens)

    y = self.ffn(self.norm2(x).float() * (1 + scale_mlp) + shift_mlp)
    with amp.autocast(device_type=dev_type, dtype=torch.float32):
        x = x + y * gate_mlp
    return x
```

Two details worth calling out:

- **Cross-attention receives no modulation.** Shift / scale / gate are applied around self-attention and FFN only — the cross-attn path goes `norm3 -> cross_attn -> residual-add` with no per-token modulation. This matches the Wan2.1 T2V backbone.
- **`norm1` / `norm2` are affine-free.** They contribute zero keys to the state dict; the affine-like behaviour comes entirely from `modulation + e0`.

## Self-Attention Circuit (with 3D RoPE)

```mermaid
flowchart TB
    subgraph SELF_ATTN ["Wan22SelfAttention"]
        X_IN["x_modulated: [B, 27280, 3072]"]

        X_IN --> WQ["q: Linear(3072 -> 3072)"]
        X_IN --> WK["k: Linear(3072 -> 3072)"]
        X_IN --> WV["v: Linear(3072 -> 3072)"]

        WQ --> NQ["norm_q: RMSNorm(3072) (QK-norm)"]
        WK --> NK["norm_k: RMSNorm(3072) (QK-norm)"]

        NQ --> RQ["view -> [B, 27280, 24, 128]"]
        NK --> RK["view -> [B, 27280, 24, 128]"]
        WV --> RV["view -> [B, 27280, 24, 128]"]

        subgraph ROPE ["3D RoPE on Q, K"]
            direction TB
            GS["grid_sizes: [[31, 22, 40]]"]
            FREQ["self.freqs<br/>precomputed concat for T, H, W"]
            GS --> ROPE_APPLY["rope_apply(q, grid, freqs)<br/>rope_apply(k, grid, freqs)"]
            FREQ --> ROPE_APPLY
        end

        RQ --> ROPE_APPLY
        RK --> ROPE_APPLY
        ROPE_APPLY --> ATTN["attention plugin<br/>flash / sdpa / vanilla<br/>(selected by cfg.attention_type)"]
        RV --> ATTN

        ATTN --> FLAT["flatten(2) -> [B, 27280, 3072]"]
        FLAT --> WO["o: Linear(3072 -> 3072)"]
        WO --> OUT_SA["self_attn output: [B, 27280, 3072]"]
    end

    style ROPE fill:#f3e5f5,stroke:#9C27B0
```

### Attention Plugins

The self-attention and cross-attention pick their backend from `holocron.modules.attention`:

```python
def _build_attention_plugin(attention_type, dim, num_heads, dropout,
                            window_size, qk_norm, eps):
    if attention_type == "flash":   return FlashAttentionPlugin(...)
    if attention_type == "sdpa":    return SDPAttentionPlugin(...)   # default
    if attention_type == "vanilla": return VanillaAttentionPlugin(...)
    raise ValueError(...)
```

Note that the plugin is stored as `self._attn` (a private attribute, not `attn_plugin`). This is deliberate: the checkpoint has no `attn_plugin.*` keys, so the attention instance is nested inside `Wan22SelfAttention` / `Wan22CrossAttention` rather than living as a sibling attribute. The module math is otherwise identical to `holocron.modules.transformer.dit_attention.DiTSelfAttention`.

### 3D RoPE

Rotary Position Embeddings encode absolute position by rotating Q and K in complex space. For video, the head dimension 128 is split across three spatial axes (same split as Wan2.1, since `head_dim = 128` matches):

| Axis | Head-dim slice | Complex pairs |
|------|----------------|---------------|
| Temporal (F) | `d - 4 * (d // 6) = 44` | 22 |
| Height (H) | `2 * (d // 6) = 42` | 21 |
| Width (W) | `2 * (d // 6) = 42` | 21 |
| **Total** | **128** | **64** |

```python
# kenobi/models/wan22/dit/backbone.py, Wan22DiTBackbone.__init__
assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
d = dim // num_heads
self.freqs = torch.cat([
    rope_params(1024, d - 4 * (d // 6)),
    rope_params(1024, 2 * (d // 6)),
    rope_params(1024, 2 * (d // 6)),
], dim=1)
```

RoPE is applied only to self-attention (not to cross-attention) — cross-attention K comes from the text sequence, which has its own positional structure (T5 relative position bias).

## Cross-Attention Circuit (Single Stream)

`Wan22CrossAttention` subclasses `Wan22SelfAttention` but takes a separate `context` tensor for K and V, skips RoPE, and shares all the same parameter names. There is only one K / V pair — no parallel image stream.

```mermaid
flowchart TB
    subgraph XATTN ["Wan22CrossAttention (text-only)"]
        X_IN2["x (after norm3): [B, 27280, 3072]"]
        CTX_IN["context (T5 text, projected): [B, 512, 3072]"]

        X_IN2 --> WQ2["q: Linear(3072 -> 3072)"]
        WQ2 --> NQ2["norm_q: RMSNorm(3072)"]
        NQ2 --> RQ2["view -> [B, 27280, 24, 128]"]

        CTX_IN --> WKC["k: Linear(3072 -> 3072)"]
        CTX_IN --> WVC["v: Linear(3072 -> 3072)"]
        WKC --> NKC["norm_k: RMSNorm(3072)"]
        NKC --> RKC["view -> [B, 512, 24, 128]"]
        WVC --> RVC["view -> [B, 512, 24, 128]"]

        RQ2 --> ATTN2["attention plugin<br/>(no RoPE)"]
        RKC --> ATTN2
        RVC --> ATTN2

        ATTN2 --> FLAT2["flatten(2) -> [B, 27280, 3072]"]
        FLAT2 --> WO2["o: Linear(3072 -> 3072)"]
        WO2 --> OUT_XA["cross_attn output: [B, 27280, 3072]"]
    end

    style XATTN fill:#e8f5e9,stroke:#2E7D32
```

`context_lens` is always `None` for Wan2.2 — the backbone passes the full 512-token padded context and lets the attention plugin attend to all of it (no masking).

## The Output Head: `Wan22Head`

The head applies one more per-token AdaLN (this time **2-parameter**: shift + scale, no gate) and then a linear projection to the unpatchified output channel count.

```mermaid
flowchart LR
    X["x: [B, 27280, 3072]"] --> LNH["norm: LayerNorm (no affine)"]
    E_IN["e: [B, 27280, 3072]"] --> SQZ["e.unsqueeze(2) -> [B, 27280, 1, 3072]"]
    MODH["self.modulation: [1, 2, 3072]"] --> ADD_H["modulation.unsqueeze(0) + e.unsqueeze(2)<br/>[B, 27280, 2, 3072]<br/>(fp32 autocast)"]
    SQZ --> ADD_H
    ADD_H --> CHUNK_H["chunk(2, dim=2) -> shift, scale<br/>each [B, 27280, 3072]"]

    LNH --> MODH_MUL["norm(x) * (1 + scale) + shift"]
    CHUNK_H --> MODH_MUL
    MODH_MUL --> PROJ["head: Linear(3072 -> 192)<br/>192 = 1 * 2 * 2 * 48"]
    PROJ --> OUT["[B, 27280, 192]"]

    style ADD_H fill:#e8f4fd,stroke:#2196F3
```

The head takes `e` (the rank-3 pre-projection time embedding) rather than `e0`. The `modulation` parameter is `[1, 2, dim]`, not `[1, 6, dim]` — there is no gate on the head.

## Unpatchify

The flat `[B, 27280, 192]` output is reshaped back to a 5D latent tensor:

```mermaid
flowchart LR
    IN["[B=1, 27280, 192]"] --> SLICE["take first prod(grid) = 27280 tokens<br/>(right-padding dropped)"]
    SLICE --> VIEW["view as<br/>[31, 22, 40, 1, 2, 2, 48]<br/>(grid x patch x channels)"]
    VIEW --> EIN["einsum<br/>'fhwpqrc->cfphqwr'"]
    EIN --> RESHAPE["reshape to<br/>[48, 31, 44, 80]"]
    RESHAPE --> FLOAT["cast to float32 (per-sample)"]
```

```python
def unpatchify(self, x, grid_sizes):
    c = self.out_dim
    out = []
    for u, v in zip(x, grid_sizes.tolist()):
        u = u[: math.prod(v)].view(*v, *self.patch_size, c)
        u = torch.einsum("fhwpqrc->cfphqwr", u)
        u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
        out.append(u)
    return out
```

## What Is NOT Here (vs. Wan2.1 I2V-14B)

The 2.2 TI2V-5B backbone intentionally drops several modules that exist in the 2.1 I2V DiT:

| Dropped module / key | Why |
|----------------------|-----|
| `img_emb.*` (`WanI2VImgEmb` MLP) | No CLIP input |
| Per-block `k_img`, `v_img`, `norm_k_img` | No image cross-attention stream |
| `DiTI2VCrossAttention` dual-KV path | Cross-attention is single-stream text-only |
| `attn_plugin.*` | Attention plugin is nested as `self._attn`, matching the checkpoint layout |
| `in_channels = 36` with mask + cond-lat concat | Input is pure 48-channel noise |

## Checkpoint Layout (825 keys)

The DiT ships as **sharded safetensors** (loaded via `load_diffusion_pytorch_state_dict` from `kenobi.models.wan21.dit.model`), with strict=True by default. Any missing or unexpected key is a hard load gate (per Phase C3 in the project plan).

Verified against `Wan-AI/Wan2.2-TI2V-5B`:

```
patch_embedding.{weight,bias}            # Conv3d(48, 3072, (1,2,2), (1,2,2))
text_embedding.{0,2}.{weight,bias}       # Linear(4096->3072), Linear(3072->3072)
time_embedding.{0,2}.{weight,bias}       # Linear(256->3072), Linear(3072->3072)
time_projection.1.{weight,bias}          # Linear(3072->18432)
blocks.N.self_attn.{q,k,v,o}.{weight,bias}
blocks.N.self_attn.{norm_q,norm_k}.weight
blocks.N.cross_attn.{q,k,v,o}.{weight,bias}
blocks.N.cross_attn.{norm_q,norm_k}.weight
blocks.N.norm3.{weight,bias}             # LayerNorm(elementwise_affine=True)
blocks.N.ffn.{0,2}.{weight,bias}         # Linear(3072->14336), Linear(14336->3072)
blocks.N.modulation                      # [1, 6, 3072]
head.head.{weight,bias}                  # Linear(3072, 192)  (192 = patch^3 * out_dim)
head.modulation                          # [1, 2, 3072]
```

`norm1` / `norm2` (per-block pre-attention / pre-FFN) and `head.norm` use `elementwise_affine=False` so they contribute zero keys. With 30 blocks this totals 825 keys.

The wrapper in `kenobi/models/wan22/dit/model.py` audits keys and shapes before loading:

```python
our_keys = set(self.backbone.state_dict().keys())
ckpt_keys = set(state_dict.keys())
missing = our_keys - ckpt_keys
unexpected = ckpt_keys - our_keys

if missing or unexpected:
    ...
    if self.strict_checkpoint:
        raise RuntimeError("Wan22DiTModel strict checkpoint load failed (see logs).")

# Shape audit for common keys.
shape_mismatch = [(k, tuple(our_sd[k].shape), tuple(state_dict[k].shape))
                  for k in our_keys & ckpt_keys
                  if our_sd[k].shape != state_dict[k].shape]
if shape_mismatch:
    raise RuntimeError(f"Wan22DiTModel shape mismatch in {len(shape_mismatch)} keys")
```

## Attention Complexity

For the default configuration with 27,280 tokens:

| Attention | Q length | K length | Heads | Dominant term |
|-----------|----------|----------|-------|---------------|
| Self-attention | 27,280 | 27,280 | 24 | `O(L^2 * d_head)` per layer ~ 95 GFLOPs |
| Text cross-attn | 27,280 | 512 | 24 | `O(L * L_text * d_head)` ~ 1.8 GFLOPs |

Self-attention dominates compute at ~98% of attention FLOPs. Flash Attention is the default for large-sequence inference; `sdpa` is the code default in the config for broad CUDA / ROCm compatibility. The plugin choice is controlled by `cfg.attention_type` and wired into both `Wan22SelfAttention` and `Wan22CrossAttention` at construction time.

## Summary of Forward Shapes (default config)

| Stage | Tensor | Shape |
|-------|--------|-------|
| Input latent (per-sample) | `[48, 31, 44, 80]` |
| patch_embedding output | `[1, 3072, 31, 22, 40]` |
| Flattened + padded tokens | `[B, 27280, 3072]` |
| Per-token `e` (fp32) | `[B, 27280, 3072]` |
| Per-token `e0` (fp32) | `[B, 27280, 6, 3072]` |
| T5 context (padded + projected) | `[B, 512, 3072]` |
| Self-attn Q / K / V | `[B, 27280, 24, 128]` |
| Cross-attn K / V | `[B, 512, 24, 128]` |
| FFN hidden | `[B, 27280, 14336]` |
| Head output | `[B, 27280, 192]` |
| Unpatchified (per-sample) | `[48, 31, 44, 80]` |

## Next Steps

- [05 — Tensor Shape Trace](05_tensor_shape_trace.md) — the full numerical walkthrough, including both T2V and I2V modes.
