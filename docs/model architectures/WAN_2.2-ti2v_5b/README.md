# WAN 2.2 TI2V-5B: Architecture Documentation

This documentation provides a comprehensive walkthrough of the WAN 2.2 **TI2V-5B** model — a single unified pipeline that handles both **text-to-video (T2V)** and **image-to-video (I2V)** generation at 1280x704 resolution and 121 frames (~5 s at 24 fps).

The "5B" refers to roughly 5 billion parameters in the Diffusion Transformer (DiT) backbone. Compared to WAN 2.1 I2V-14B, the TI2V-5B model is structurally smaller but introduces three significant architectural changes: **latent-only image conditioning** (no CLIP vision encoder), **per-token time modulation** (timestep is `[B, seq_len]` rather than `[B]`), and a **48-channel high-compression VAE** (4x temporal, 16x16 spatial after a pixel-space patch=2 wrapper).

## Documentation Index

| Document | Description |
|----------|-------------|
| [01 — Conceptual Overview](01_conceptual_overview.md) | Unified T2V+I2V pipeline stages, design philosophy, and the role of each component |
| [02 — Conditioning and Masks](02_conditioning_and_masks.md) | T5 text encoding, CFG, mask-based I2V latent re-injection, and the mask-grid-derived per-token timestep |
| [03 — VAE Architecture](03_vae_architecture.md) | 48-channel high-compression VAE with pixel-space patchify wrapper and asymmetric encoder/decoder widths |
| [04 — DiT Architecture](04_dit_architecture.md) | 30-layer transformer backbone with per-token time modulation, single-stream cross-attention, and 3D RoPE — includes Mermaid diagrams |
| [05 — Tensor Shape Trace](05_tensor_shape_trace.md) | End-to-end tensor dimensions for batch=1, 1280x704, 121 frames through both T2V and I2V paths |
| [06 — Model Characteristics](06_model_characteristics.md) | **Parameter counts, checkpoint/disk footprint, VRAM guidance, FLOPs, latency** (measured + config-sourced) |

## Quick Reference: TI2V-5B Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Model ID | `Wan-AI/Wan2.2-TI2V-5B` | `kenobi/models/wan22/ti2v.py` |
| DiT dim | 3072 | `kenobi/models/wan22/dit/model.py` |
| DiT layers | 30 | `kenobi/models/wan22/dit/model.py` |
| DiT heads | 24 (head dim 128) | `kenobi/models/wan22/dit/model.py` |
| DiT FFN dim | 14336 | `kenobi/models/wan22/dit/model.py` |
| DiT in / out channels | 48 / 48 | `kenobi/models/wan22/dit/backbone.py` |
| Patch size (t, h, w) | (1, 2, 2) | `kenobi/models/wan22/dit/backbone.py` |
| DiT precision | bfloat16 (modulation math in fp32) | `kenobi/models/wan22/dit/model.py` |
| VAE z_channels | 48 | `kenobi/models/wan22/vae/model.py` |
| VAE stride (t, h, w) | (4, 16, 16) | `kenobi/models/wan22/vae/model.py` |
| VAE enc / dec base dim | 160 / 256 | `kenobi/models/wan22/vae/model.py` |
| VAE dim_mult | [1, 2, 4, 4] | `kenobi/models/wan22/vae/model.py` |
| Temporal downsample | [False, True, True] | `kenobi/models/wan22/vae/model.py` |
| Pixel patch wrap | 2 | `kenobi/models/wan22/vae/backbone.py` |
| Latent scaling | baked into `encode` / `decode` via `[mean, 1/std]` (48-dim) | `kenobi/models/wan22/vae/model.py` |
| T5 encoder | UMT5-XXL (4096-dim) | `kenobi/models/wan21/t5` |
| T5 max tokens | 512 | `kenobi/models/wan22/dit/model.py` |
| CLIP vision encoder | **not used** | — |
| Image conditioning | mask-based latent re-injection | `kenobi/models/wan22/ti2v.py` |
| Target resolution (I2V) | aspect-preserving, budgeted by `max_area = 1280 * 704` | `kenobi/models/wan22/utils.py` |
| Target resolution (T2V) | (1280, 704) | `WanTI2V.generate` |
| Frame count | 121 → `t_lat = 31` | `WanTI2V.generate` |
| Sampling steps | 50 | `WanTI2V.generate` |
| Solver | UniPC (default) or DPM++ | `holocron.solvers.*` |
| Guidance scale | 5.0 | `WanTI2V.generate` |
| Shift | 5.0 | `WanTI2V.generate` |

## How WAN 2.2 TI2V-5B Differs from WAN 2.1 I2V-14B

| Aspect | WAN 2.1 I2V-14B | WAN 2.2 TI2V-5B |
|--------|-----------------|-----------------|
| Supported modes | I2V only (separate T2V class) | **Unified T2V + I2V** in one pipeline |
| Image conditioning | CLIP ViT-H/14 + 36-ch channel-concat input (`noise | mask | cond_lat`) | **No CLIP**; VAE-encoded first frame re-injected every step via a two-mask tuple |
| Cross-attention | **Dual-stream** (text + image) with `k_img, v_img, norm_k_img` | **Single-stream** (text only) |
| Timestep | `[B]` scalar per sample | **`[B, seq_len]` per token**, built from the I2V mask grid |
| Modulation tensor | `e0 ∈ [B, 6, dim]` | `e0 ∈ [B, seq_len, 6, dim]` |
| DiT width / depth / heads | 5120 / 40 / 40 | 3072 / 30 / 24 |
| DiT in channels | 36 | 48 |
| DiT params | ~14B | ~5B (full stack ~11.4B with T5+VAE — see [06](06_model_characteristics.md)) |
| VAE latent channels | 16 | **48** |
| VAE stride | (4, 8, 8) | **(4, 16, 16)** |
| VAE latent type | `DiagonalGaussianDistribution`, caller calls `.mode()` | **Scaled `mu` returned directly** from `encode()` |
| VAE enc/dec widths | symmetric (96) | **asymmetric (160 / 256)** |
| Pixel patch wrapper | none | **patchify(x, 2)** before encoder |
| DiT / VAE training precision | bfloat16 | bfloat16 (DiT), float16 (VAE); per-token modulation in **fp32 autocast** |

## Next Steps

- [01 — Conceptual Overview](01_conceptual_overview.md) — the unified T2V+I2V pipeline, end to end.
