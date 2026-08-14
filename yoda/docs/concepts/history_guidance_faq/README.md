# History Guidance FAQ (Yoda × WAN2.2 TI2V-5B)

> [!NOTE]
> **API rename (May 2026).** This FAQ references the legacy
> `HistoryGuidance` / `HistoryGuidanceManager` API. The Wan2.1 and
> Wan2.2 unified pipelines now expose history-axis CFG via
> :class:`yoda.models.history_renoiser.HistoryRenoiser` plus
> :class:`yoda.models.additive_cfg.AdditiveCFG`, with the YAML kwargs
> renamed to `(text_cfg_scale, history_cfg_scale,
> history_renoising_mode, stagger)`. The concepts below (CFG on the
> history axis, branch tagging, streaming handoff) are unchanged —
> only the class names and YAML keys moved. See
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../../docs/design/diffusion_forcing_unification_audit.md)
> and
> [`docs/design/diffusion_forcing_unification.md`](../../../../docs/design/diffusion_forcing_unification.md)
> for the mapping table.

This FAQ captures a session of design / mental-model questions about how **history-guided diffusion forcing** is implemented for WAN2.2 in `yoda/`. Each file groups related questions and answers; cross-references to source files use `path:line` citations.

For a polished narrative on **streaming**, see also: [`../streaming_handoff_and_history_guidance.md`](../streaming_handoff_and_history_guidance.md).

## Files

1. [`01_basics_and_text_interaction.md`](01_basics_and_text_interaction.md) — Is history conditioning CFG? How does it interact with text guidance? Stage 0 vs Stage 1 routing.
2. [`02_branches_and_intuition.md`](02_branches_and_intuition.md) — How history slots are tagged as “clean” vs “fully noisy.” Why noisy-history ≈ unconditional. What gets denoised at context slots in each branch.
3. [`03_attention_and_depth.md`](03_attention_and_depth.md) — Why context isn’t routed via cross-attention. Why we can’t skip self-attention or freeze depth at context tokens.
4. [`04_streaming.md`](04_streaming.md) — From single-window HG to multi-window streaming, overlap semantics, stitching, alternatives, and causality.
5. [`05_training_vs_inference.md`](05_training_vs_inference.md) — HG is sampling-only; what fine-tuning changes; relation to WAN2.2’s native per-token timestep input.
6. [`06_multi_keyframe_thought_experiment.md`](06_multi_keyframe_thought_experiment.md) — Kenobi WAN2.2 I2V masking parity with DF, and a thought experiment on multi-keyframe (multi-slot held context) inference.

## Pointers into the code

- `yoda/models/history_guidance.py` — `HistoryGuidance` factory (`vanilla`, `fractional`, `temporal`), `HistoryGuidanceManager` (`prepare`, `compose`).
- `yoda/models/pipeline_wan22.py` — `_run_denoise` (Stage 0, full-sequence + text CFG), `_run_denoise_autoregressive` (Stage 1, pyramid + HG), `stream_generate`, `_get_cond_for_window`, `_generate_window_latent`.
- `yoda/models/wan22_dfot.py` — `Wan22TI2VDFAdapter` (per-frame `k` → per-token timestep, `q_sample`, `get_snr`).
- `yoda/models/scheduling.py` — `generate_scheduling_matrix` (full-sequence and autoregressive pyramid).
- `yoda/training/lightning_module_wan22.py` — DF training step (no HG).
