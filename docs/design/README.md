# Design notes

Durable write-ups of the non-obvious engineering decisions in this repository:
why a component is shaped the way it is, what alternatives were rejected, and
which investigations produced the current tolerances and defaults.

These are reference documents, not changelogs. When behaviour changes, update
the relevant note rather than appending to it.

## Diffusion forcing

| Document | What it covers |
|---|---|
| [diffusion_forcing_unification.md](diffusion_forcing_unification.md) | The unified denoise loop shared by both WAN families: stagger-parameterized scheduling matrices, additive multi-axis CFG, the vectorized UniPC solver, the DiT adapter contract, and a checklist for porting diffusion forcing to a new model. |
| [diffusion_forcing_unification_audit.md](diffusion_forcing_unification_audit.md) | The "simulate before you cut" audit that validated the unification: structural comparison, simulated diff, disruption budget, and where the shared primitives ended up living. |

## Numerical parity

| Document | What it covers |
|---|---|
| [wan21_parity_drift_analysis.md](wan21_parity_drift_analysis.md) | Why the diffusion-forcing pipeline and the reference pipeline diverge at the bit level, which hypotheses were falsified, and the kernel-reduction-order floor that bounds the remaining drift. |
| [float_sigma_parity.md](float_sigma_parity.md) | The integer-quantization drift in the scheduling matrix, the continuous-sigma fix, and how flow-shift amplifies small sigma errors. |

## WAN2.2 TI2V-5B

| Document | What it covers |
|---|---|
| [wan22_ti2v_5b_feasibility.md](wan22_ti2v_5b_feasibility.md) | Design rationale for the WAN2.2 integration: what transferred from WAN2.1 unchanged, and the three genuinely new pieces (48-channel VAE at 4x16x16 compression, per-token time modulation, mask-based latent re-injection with no CLIP encoder). |
| [wan22_v2_lora_decisions.md](wan22_v2_lora_decisions.md) | Decision log D1-D11 for the history-guidance-aware LoRA recipe: why the first-generation adapter could not use `history_cfg_scale > 0`, and what the augmented recipe changes. Cited from the live training configs and dataset adapter. |

## Negative results

Recorded deliberately. Knowing which approaches were tried and failed, and how
the failures presented, is often more useful than the successes.

| Document | What it covers |
|---|---|
| [history_guidance_tuning_results.md](history_guidance_tuning_results.md) | A history-guidance parameter sweep that failed, the two collapse modes it produced, and the metric trap where low Laplacian variance indicates blur rather than a clean frame. |
| [wan22_v3_lora_negative_result.md](wan22_v3_lora_negative_result.md) | The autoregressive-rollout LoRA that improved training loss while producing black output, and the base-model controls that reframed it as a train-to-rollout gap. |

## Related documentation

- Architecture walkthroughs per model variant: [`../model architectures/`](../model%20architectures/)
- Diffusion-forcing concepts and learning path: [`../../yoda/docs/`](../../yoda/docs/)
- Captioned dataset schema for the LoRA recipes: [`../../yoda/docs/CAPTIONED_DATASET_SCHEMA.md`](../../yoda/docs/CAPTIONED_DATASET_SCHEMA.md)
