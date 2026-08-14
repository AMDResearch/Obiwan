# WAN 2.1 Image-to-Video 14B: Architecture Documentation

This documentation provides a comprehensive walkthrough of the WAN 2.1 I2V-14B model — how a single image and a text prompt are transformed into a 1280x720 video at 16 fps.

## Documentation Index

| Document | Description |
|----------|-------------|
| [01 — Conceptual Overview](01_conceptual_overview.md) | High-level pipeline stages, design philosophy, and the role of each component |
| [02 — Conditioning: Text & Image Embeddings](02_conditioning_embeddings.md) | How T5 and CLIP encoders produce the conditioning signals that guide generation |
| [03 — VAE: Pixel ↔ Latent Space](03_vae_architecture.md) | The 3D causal VAE that compresses video to/from 16-channel latents |
| [04 — DiT: Diffusion Transformer Architecture](04_dit_architecture.md) | 40-layer transformer backbone with dual-stream cross-attention (I2V), AdaLN-Zero, and RoPE — includes Mermaid diagrams |
| [05 — Tensor Shape Trace](05_tensor_shape_trace.md) | End-to-end tensor dimensions for batch=1, 1280x720, 80 frames through every stage |
| [06 — The Role of `mask_latents`](06_mask_latents_role.md) | What the 4 mask channels do inside the DiT, and which 16 channels come out for VAE decoding |

## Quick Reference: I2V 14B Parameters

| Parameter | Value | Source Config |
|-----------|-------|---------------|
| Model ID | `Wan-AI/Wan2.1-I2V-14B-720P` | `config_i2v_14b.yaml` |
| DiT dim | 5120 | `wan21_14b.yaml` |
| DiT layers | 40 | `wan21_14b.yaml` |
| DiT heads | 40 | `wan21_14b.yaml` |
| DiT FFN dim | 13824 | `wan21_14b.yaml` |
| DiT in_channels | 36 (16 noise + 4 mask + 16 cond) | `wan21_14b_i2v.yaml` |
| DiT out_channels | 16 | `wan21_14b_i2v.yaml` |
| Patch size | (1, 2, 2) | `dit_base.yaml` |
| VAE z_channels | 16 | `vae_base.yaml` |
| VAE stride | (4, 8, 8) | `vae_base.yaml` |
| T5 model | UMT5-XXL (4096-dim) | `umt5_xxl.yaml` |
| T5 max tokens | 512 | `t5_base.yaml` |
| CLIP model | ViT-H/14 (1280-dim) | `wan_i2v_clip.yaml` |
| CLIP seq len | 257 (1 CLS + 256 patches) | `wan_i2v_clip.yaml` |
| Target resolution | 1280 x 720 | `config_i2v_14b.yaml` |
| Frame count | 80 | `config_i2v_14b.yaml` |
| Sampling steps | 50 (UniPC) | `config_i2v_14b.yaml` |
| Guidance scale | 5.0 | `config_i2v_14b.yaml` |
