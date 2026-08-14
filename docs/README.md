# Obiwan documentation

Project-level deep-dive material for the Obiwan monorepo.

## Documentation map

| Area | Location |
|------|----------|
| Design notes (diffusion forcing, parity investigations, LoRA decisions) | [`design/`](design/) |
| Developer (versioning, release, holocron↔kenobi architecture) | [`developer/`](developer/) |
| Per-model architecture walkthroughs | [`model architectures/`](model%20architectures/) |
| Agent onboarding and conventions | [`agents/`](agents/) |
| Kenobi package | [`../kenobi/docs/`](../kenobi/docs/) |
| Yoda package | [`../yoda/docs/`](../yoda/docs/) |
| Hyperdrive | [`../hyperdrive/docs/`](../hyperdrive/docs/) |
| Experiments & runs | [`../experiments/README.md`](../experiments/README.md), [`../runs/README.md`](../runs/README.md) |

## Model architecture walkthroughs

- [`model architectures/WAN_2.1-t2v_1.3b/`](model%20architectures/WAN_2.1-t2v_1.3b/) — T2V-1.3B DiT, VAE, and UMT5 text encoder.
- [`model architectures/WAN_2.1-i2v_14b/`](model%20architectures/WAN_2.1-i2v_14b/) — I2V-14B-720P end-to-end breakdown plus a tensor shape trace.
- [`model architectures/WAN_2.2-ti2v_5b/`](model%20architectures/WAN_2.2-ti2v_5b/) — WAN2.2 TI2V-5B unified text+image-to-video: mask-based latent re-injection, per-token time modulation, 48-channel VAE.
- [`model architectures/vae_comparison_wan21_vs_wan22.md`](model%20architectures/vae_comparison_wan21_vs_wan22.md) — side-by-side comparison of the 16-channel and 48-channel VAEs.
