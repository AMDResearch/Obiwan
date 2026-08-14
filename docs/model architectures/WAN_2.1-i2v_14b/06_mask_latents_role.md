# 06 — The Role of `mask_latents` in the I2V DiT

This document answers two closely-related questions about the WAN 2.1 I2V-14B model:

1. **What does `mask_latents` do during a token's journey through the DiT?** What is it masking, and how?
2. **Of the 36 input channels, which ones are extracted from the DiT output and sent to the VAE decoder?**

The short version:

- `mask_latents` is **not** an attention mask. It is a 4-channel conditioning feature, concatenated with the noise and the VAE-encoded first frame on the channel axis, that tells the DiT **which latent spatiotemporal positions are pinned by the conditioning frame** and which are free to generate.
- It enters the DiT exactly **once**, through the input patch-embedding `Conv3d(36 → 5120)`. After that point the transformer operates on fused 5120-dim tokens — there is no further "masking" inside the 40 layers.
- The DiT output head emits only **16 channels** (the predicted clean-latent prediction for the noise half). The mask and conditioning-latent channels are never reproduced at the output; they are re-concatenated fresh at every denoising step.

The rest of this document walks through each of these points with diagrams and code references.

---

## 1. What `mask_latents` is and how it is built

At the start of inference, `kenobi.models.wan21.wani2v.WanI2V` builds three latent tensors of matching spatial shape `[B, C, T_lat, H_lat, W_lat]`:

| Tensor | Channels | Meaning |
|--------|----------|---------|
| `noise` | 16 | Gaussian noise (the unknown, to be denoised) |
| `mask_latents` | 4 | Per-position indicator: "is this latent position anchored to the conditioning frame?" |
| `cond_latents` | 16 | VAE-encoded first-frame video (first frame set, other frames zero), in normalised latent space |

The mask is constructed by `latent_mask_first_frame`:

```68:85:kenobi/models/wan21/i2v_utils.py
def latent_mask_first_frame(
    batch: int,
    latent_shape: Tuple[int, int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Simple latent-space mask: mark the first latent time index on all 4 mask channels.

    This is a minimal stand-in for the full Wan I2V mask schedule; replace with the exact
    schedule from the reference implementation when bit-matching outputs.
    """
    t, h, w = latent_shape
    m = torch.zeros(batch, 4, t, h, w, device=device, dtype=dtype)
    m[:, :, 0, :, :] = 1.0
    return m
```

For the 1280x720, 80-frame default configuration, `mask_latents` has shape `[1, 4, 20, 90, 160]` with:

- `mask_latents[:, :, 0, :, :] = 1.0` — the first latent temporal slot (which corresponds to the conditioning frame after VAE temporal compression)
- `mask_latents[:, :, 1:, :, :] = 0.0` — every other latent temporal slot

### Why 4 channels?

The WAN VAE has a temporal stride of 4. In the reference WAN I2V schedule, a per-pixel-frame binary mask `[B, 1, F, H, W]` is grouped into 4 "temporal sub-slots" per latent frame, producing `[B, 4, T_lat, H_lat, W_lat]` that survives the VAE's temporal compression. That is where the 4 comes from. The obiwan implementation uses a simplified version (all 4 channels set to 1 on the first latent position), but the channel layout is identical to the reference so that the pretrained DiT weights apply unchanged.

### Visualising the mask

```mermaid
flowchart LR
    subgraph LATENT_GRID ["mask_latents : [1, 4, 20, 90, 160]"]
        direction LR
        T0["t=0<br/>all 4 ch = 1.0<br/>(conditioning frame)"]
        T1["t=1<br/>all 4 ch = 0.0"]
        T2["t=2<br/>all 4 ch = 0.0"]
        TD["..."]
        T19["t=19<br/>all 4 ch = 0.0"]
    end

    T0 --> T1 --> T2 --> TD --> T19

    style T0 fill:#c8e6c9,stroke:#2E7D32
    style T1 fill:#ffebee,stroke:#B71C1C
    style T2 fill:#ffebee,stroke:#B71C1C
    style TD fill:#ffebee,stroke:#B71C1C
    style T19 fill:#ffebee,stroke:#B71C1C
```

Green = observed/anchored; red = free-to-generate.

---

## 2. Assembling the 36-channel DiT input

At every denoising step, the three tensors are concatenated on the channel axis to form the DiT's 36-channel input:

```292:293:kenobi/models/wan21/wani2v.py
for t in tqdm(timesteps, desc="I2V denoise"):
    x_cat = build_wan_i2v_latent_input(latents, mask_latents, cond_latents)
```

```15:46:kenobi/models/wan21/i2v_utils.py
def build_wan_i2v_latent_input(
    noise_16: torch.Tensor,
    mask_latents: torch.Tensor,
    video_cond_latents: torch.Tensor,
) -> torch.Tensor:
    """
    Concatenate I2V latent planes along the channel dimension.

    Args:
        noise_16: Gaussian noise [B, 16, T, H, W]
        mask_latents: Mask / control channels [B, 4, T, H, W]
        video_cond_latents: Encoded conditioning video [B, 16, T, H, W]

    Returns:
        Tensor [B, 36, T, H, W]
    """
    ...
    return torch.cat([noise_16, mask_latents, video_cond_latents], dim=1)
```

Channel layout of the resulting `[B, 36, T, H, W]` tensor:

| Channels | Content | Updated each step? |
|----------|---------|---------------------|
| 0–15 | Current noisy latent being denoised | **Yes** (scheduler updates it) |
| 16–19 | `mask_latents` | No — reused unchanged |
| 20–35 | `cond_latents` (VAE of first frame) | No — reused unchanged |

```mermaid
flowchart TB
    subgraph CAT ["torch.cat along channel dim → [B, 36, T, H, W]"]
        direction TB
        NOISE["Channels 0–15<br/>noise_t (updated by scheduler each step)"]
        MASK["Channels 16–19<br/>mask_latents (fixed for the whole run)"]
        COND["Channels 20–35<br/>cond_latents = VAE(first_frame_video) (fixed)"]
    end

    NOISE --> CAT_OUT["x_cat : [B, 36, T_lat, H_lat, W_lat]"]
    MASK --> CAT_OUT
    COND --> CAT_OUT

    style NOISE fill:#fff3e0,stroke:#E65100
    style MASK fill:#c8e6c9,stroke:#2E7D32
    style COND fill:#e3f2fd,stroke:#1565C0
```

The important invariant: **only channels 0–15 change between denoising steps.** The mask and conditioning-latent channels are computed once (before the loop) and re-concatenated unchanged on every step.

---

## 3. The mask's journey through the DiT

Here is the crux: `mask_latents` enters the DiT **exactly once**, through the patch-embedding `Conv3d`, and is then baked into the 5120-dim token representation. From that point onward, there is no attention masking, no gating, and no separate pathway — the 40 transformer layers see only fused tokens.

### 3.1 Step A — Patchify (the only place the raw mask is touched)

The DiT's input convolution maps all 36 channels jointly into the 5120-dim token space:

```175:175:kenobi/models/wan21/dit/backbones/wan_dit_backbone.py
self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
```

With `in_dim = 36`, `dim = 5120`, and `patch_size = (1, 2, 2)`, this single `Conv3d` reads a `(1, 2, 2)` block from **all 36 channels at once** and emits a 5120-dim token. Concretely, the projection matrix has shape `[5120, 36, 1, 2, 2]` — it is a learned linear combination over (noise channels) + (4 mask channels) + (16 cond channels), per spatial patch.

```mermaid
flowchart TB
    X36["x_cat<br/>[B, 36, 20, 90, 160]"] --> SPLIT{"Channel split"}

    SPLIT --> N16["Channels 0–15<br/>noise_t"]
    SPLIT --> M4["Channels 16–19<br/>mask_latents"]
    SPLIT --> C16["Channels 20–35<br/>cond_latents"]

    N16 --> CONV["Conv3d(36 → 5120)<br/>kernel=(1,2,2) stride=(1,2,2)<br/>weights: [5120, 36, 1, 2, 2]"]
    M4 --> CONV
    C16 --> CONV

    CONV --> FEAT["[B, 5120, 20, 45, 80]"]
    FEAT --> FLAT["flatten + transpose"]
    FLAT --> TOKENS["tokens : [B, 72000, 5120]<br/>each token = learned mixture of<br/>noise + mask + cond at that patch"]

    style M4 fill:#c8e6c9,stroke:#2E7D32
    style CONV fill:#fff9c4,stroke:#F9A825
    style TOKENS fill:#e1f5fe,stroke:#0277BD
```

After this conv:

- Each of the ~72,000 tokens is a single 5120-dim vector.
- The "mask = 1" signal at the first temporal slot is encoded as a **bias-like direction** in that vector, learned during training.
- There is no longer a "mask channel" that the rest of the network can read separately — the mask has been **fused** into the token.

Think of the mask as a per-position binary tag that the `Conv3d` stamps into each token's representation, labelling that token as "observed" or "free-to-generate."

### 3.2 Step B — Through the 40 transformer layers (no further masking)

Every one of the 40 `GenericDiTTransformerBlock` layers applies:

1. AdaLN-Zero modulation from the timestep embedding
2. Self-attention with 3D RoPE (global attention over all 72,000 tokens)
3. Dual-stream cross-attention to T5 text tokens and CLIP image tokens
4. FFN (5120 → 13824 → 5120)

None of these operations look at the original 36 channels. None of them apply an attention mask derived from `mask_latents`. The signal the mask carries has already been transformed into part of each token's 5120-dim content vector.

```mermaid
flowchart LR
    TOK_IN["tokens_i<br/>[B, 72000, 5120]<br/>(mask info fused in)"]
    TOK_IN --> LAYER["Transformer block i<br/>(AdaLN + self-attn + dual xattn + FFN)"]
    LAYER --> TOK_OUT["tokens_{i+1}<br/>[B, 72000, 5120]"]

    NOTE["No attention masking<br/>No gating from mask channels<br/>No separate mask pathway"]
    LAYER -.- NOTE

    style NOTE fill:#fff3e0,stroke:#E65100,stroke-dasharray: 5 5
```

Repeated 40 times, this produces the final token stream `[B, 72000, 5120]`.

### 3.3 Step C — What the mask effectively accomplishes

Because the `Conv3d` at the input sees all 36 channels jointly, and because the DiT was trained on data where `mask = 1` positions always had `cond_latents` matching ground-truth first-frame latents, the network learns to:

- **Respect the pinned positions.** Where `mask = 1`, the token is initialised with a strong, informative conditioning signal; the DiT learns to produce predictions that, after the scheduler update, keep those latent positions close to the conditioning frame.
- **Freely denoise elsewhere.** Where `mask = 0`, the token is initialised primarily from the noise channels (cond_latents is zero there, since the conditioning video only has the first frame set), so the DiT uses its self-attention + cross-attention context to synthesise plausible content.

So the "masking" is semantic, not mechanical:

| "Masking" idea | Not this | But this |
|---|---|---|
| Attention mask? | No — attention is global over all 72k tokens | — |
| Feature zeroing? | No — nothing is zeroed out | — |
| Gating? | No — no gate uses mask channels | — |
| Learned conditioning tag | — | Yes — a per-position label baked into each token telling the DiT "this location is anchored" |

---

## 4. Which channels come out of the DiT?

The DiT predicts only **16 channels**, not 36. The head and unpatchify stages are configured with `out_dim = 16`:

```140:141:kenobi/models/wan21/dit/backbones/wan_dit_backbone.py
in_dim: int = 16,
out_dim: int = 16,
```

```82:92:kenobi/models/wan21/dit/backbones/wan_dit_backbone.py
def __init__(self, dim, out_dim, patch_size, eps=1e-6):
    ...
    self.out_dim = out_dim
    ...
    out_dim_total = math.prod(patch_size) * out_dim
    ...
    self.head = nn.Linear(dim, out_dim_total)
```

### 4.1 Output head

Each 5120-dim token is AdaLN-modulated one final time and projected to `prod(patch_size) * out_dim = 1 * 2 * 2 * 16 = 64` scalars:

```mermaid
flowchart LR
    TOK["tokens<br/>[B, 72000, 5120]"] --> LN["WanLayerNorm"]
    E["e<br/>[B, 5120]"] --> ADALN["AdaLN (2-param: shift + scale)"]
    LN --> ADALN
    ADALN --> PROJ["Linear(5120 → 64)<br/>64 = 16 × 1 × 2 × 2"]
    PROJ --> OUT["[B, 72000, 64]"]
```

### 4.2 Unpatchify

Those 64 scalars per token are reshaped back into a 16-channel 5D latent:

```289:296:kenobi/models/wan21/dit/backbones/wan_dit_backbone.py
c = self.out_dim
out = []
for u, v in zip(x, grid_sizes.tolist()):
    u = u[:math.prod(v)].view(*v, *self.patch_size, c)
    u = torch.einsum('fhwpqrc->cfphqwr', u)
    u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
    out.append(u)
```

```mermaid
flowchart LR
    IN["[B, 72000, 64]"] --> VIEW["view as<br/>[20, 45, 80, 1, 2, 2, 16]"]
    VIEW --> EINSUM["einsum<br/>'fhwpqrc→cfphqwr'"]
    EINSUM --> OUT["pred : [B, 16, 20, 90, 160]<br/>(16 channels, not 36)"]

    style OUT fill:#fff3e0,stroke:#E65100
```

### 4.3 No channels are "extracted"

A common misconception is that the model "extracts" 16 channels out of its 36 input channels. That is not what happens. The asymmetry is architectural:

- **Input side (36 ch):** noise ⧺ mask ⧺ cond_lat — conditioning signals for the network.
- **Output side (16 ch):** a learned prediction (flow/velocity) aligned with the **noise channels only**.

The mask and cond_lat channels exist only to tell the DiT what to predict; they are never reproduced at the output because the model does not need to predict them — they are already known inputs, fixed for the whole run.

---

## 5. Putting it together: one full denoising step

```mermaid
flowchart TB
    subgraph PREP ["Before the loop (computed once)"]
        IMG["Input image<br/>[B, 3, 720, 1280]"] --> FFVID["first_frame_video_tensor<br/>→ [B, 3, 80, 720, 1280]"]
        FFVID --> VAE["VAE encode"]
        VAE --> COND["cond_latents<br/>[B, 16, 20, 90, 160]"]
        COND --> MASKGEN["latent_mask_first_frame"]
        MASKGEN --> MASK["mask_latents<br/>[B, 4, 20, 90, 160]"]
    end

    subgraph STEP ["Per denoising step t"]
        direction TB
        NOISE_T["noise_t<br/>[B, 16, 20, 90, 160]"]
        NOISE_T --> CATOP["torch.cat along C<br/>[noise_t | mask | cond]"]
        MASK --> CATOP
        COND --> CATOP
        CATOP --> X36["x_cat : [B, 36, 20, 90, 160]"]

        X36 --> CONV["Conv3d(36 → 5120)<br/>(patch embed — only place mask is read)"]
        CONV --> TOKENS["tokens : [B, 72000, 5120]"]

        TOKENS --> LAYERS["40× DiT blocks<br/>(self-attn + dual cross-attn + FFN)<br/>AdaLN-Zero timestep modulation"]
        LAYERS --> TOKENS_OUT["tokens_out : [B, 72000, 5120]"]

        TOKENS_OUT --> HEAD["Output head<br/>Linear(5120 → 64)"]
        HEAD --> UNPATCH["unpatchify"]
        UNPATCH --> PRED["noise_pred<br/>[B, 16, 20, 90, 160]<br/>(16 channels only)"]

        PRED --> SCHED["UniPC scheduler.step"]
        SCHED --> NEXT["noise_{t-1}<br/>[B, 16, 20, 90, 160]"]
    end

    NEXT -. "feeds next step" .-> NOISE_T

    subgraph POST ["After the loop"]
        FINAL["noise_0 (clean latent)<br/>[B, 16, 20, 90, 160]"] --> VAEDEC["VAE decode<br/>(16-channel latent only)"]
        VAEDEC --> VIDEO["Video pixels<br/>[B, 3, 80, 720, 1280]"]
    end

    NEXT -. "after 50 steps" .-> FINAL

    style MASK fill:#c8e6c9,stroke:#2E7D32
    style COND fill:#e3f2fd,stroke:#1565C0
    style PRED fill:#fff3e0,stroke:#E65100
    style CONV fill:#fff9c4,stroke:#F9A825
```

Key observations from the diagram:

- `mask_latents` and `cond_latents` are **computed once** and then wired into every step's concatenation unchanged.
- The **only** place either of them is ever read is the input `Conv3d`. Everything after that is pure token-space work.
- The DiT output is **16 channels**, not 36. The scheduler consumes those 16 channels to update the noise-only tensor, and after the final step the 16-channel clean latent is what the VAE decoder sees.
- The mask channels and the conditioning-latent channels **never reach the VAE decoder** — they are inference-time conditioning scaffolding, not part of the image.

---

## 6. TL;DR

- `mask_latents` is a **4-channel conditioning signal** of shape `[B, 4, T_lat, H_lat, W_lat]`, equal to 1 on the first latent temporal slot and 0 elsewhere.
- It is **not an attention mask**. It enters the network through the input `Conv3d(36 → 5120)` and is then **fused into each token's 5120-dim representation**. The 40 transformer layers never see it as a separate channel again.
- Semantically, it tags each latent spatiotemporal position as either "anchored to the conditioning frame" (mask = 1) or "free to generate" (mask = 0). The DiT learns, during training, to respect that tag.
- The DiT outputs only **16 channels** (the denoising prediction for the noise half). The mask and conditioning-latent channels are never reproduced at the output — they are reused unchanged at every step, and the VAE decoder sees only the 16-channel clean latent.
