# Guide 05: Extending the Implementation

This guide points you to the right places and patterns when extending Yoda’s diffusion-forcing implementation. For full design details, see **[DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md)**.

## Where to extend

| Goal | Where | Design doc section |
|------|--------|--------------------|
| New dataset | New `Dataset` + `DataModule`; wire in `train_yoda.py` | §4.1 |
| New loss / SNR weighting | `yoda/training/losses.py`; add mode and config | §4.2 |
| New noise schedule | `yoda/models/diffusion.py` (NoiseSchedule, ForwardDiffusion) | §4.3 |
| New history guidance | `yoda/models/history_guidance.py`; new Manager subclass | §4.4 |
| Different backbone/adapter | New backbone with `[B, T_latent]` support; new adapter API | §4.5 |

## Conventions to keep

1. **Per-frame `k`**: Training must use a backbone that conditions on `k [B, T_latent]` per frame (e.g. `WanDiTBackboneDF`). The Lightning module already builds the DF backbone and passes it to the adapter; don’t replace it with the non-DF backbone for training.
2. **Adapter API**: The adapter must expose `forward(z, k, text_embeds)`, `q_sample(z0, k)`, and `get_snr(k)` so the training step and history guidance can stay unchanged.
3. **Flow target**: Keep the velocity target `v = noise - z0` if you want compatibility with WAN2.1 flow matching; only change weighting or auxiliary terms if needed.
4. **Data contract**: Batches must provide `video [B, 3, T, H, W]` in `[-1, 1]` and text; the rest (encoding, noising, loss) is handled by the Lightning module.

## Quick extension checklist

- **New dataset**: Implement `Dataset` (video + text), `DataModule`, add config and script branch.
- **New loss/SNR**: Add branch in `DiffusionLoss`; add config key; override in YAML or CLI.
- **New schedule**: Add `schedule_type` in `NoiseSchedule` and use it in `ForwardDiffusion`; pass through adapter and model config.
- **New history guidance**: Subclass `HistoryGuidanceManager`, implement `prepare`/`compose` (and any shared interface); use in inference script.
- **New backbone**: Implement forward with `(x_list, t, context_list, seq_len)` and `t [B, T_latent]` support; build adapter that wraps it and keeps the same public API.

## Reference docs

- **Design**: [DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md) — architecture, data flow, extension points, file map.
- **Audit**: [AUDIT_FINETUNING.md](../AUDIT_FINETUNING.md) — what’s implemented and what was fixed.
- **Architecture**: [ARCHITECTURE.md](../ARCHITECTURE.md) — high-level diagrams and data flow.
- **Learning path**: [learning-path/](../learning-path/) — step-by-step conceptual and code walkthroughs.

Starting from the simplest change (e.g. new SNR mode or new dataset) and then touching schedules or history guidance will make it easier to stay consistent with the design.
