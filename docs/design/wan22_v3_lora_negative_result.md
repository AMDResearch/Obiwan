# Rollout-Aware LoRA and the Autoregressive Pyramid: A Negative Result

## Summary

Diffusion-forcing inference on WAN2.2 TI2V-5B has one mode that works and one that does not. With a
column-uniform noise schedule (`stagger = 0.0`), where every generation frame shares a noise level
and diffusion forcing degenerates to ordinary video diffusion, output is coherent. With a full
pyramid (`stagger = 1.0`), where each frame trails the previous one by one step and generation is
genuinely autoregressive, output collapses to black within a single window.

This document records an attempt to close that gap by fine-tuning, and why it failed. The
hypothesis was that the pyramid fails because training never exposes the model to pyramid-shaped
noise trajectories or to model-generated context, so an adapter trained with a **stagger curriculum**
(annealing the training-time noise schedule toward the inference-time pyramid) and a
**rollout-aware handoff** (conditioning on synthetically advanced history rather than clean ground
truth), at four times the capacity of the shipped recipe, should learn the missing behavior.

It does not. The adapter collapses in the pyramid mode exactly as its predecessors do: coherent at
the conditioning frame, colored noise by frame 10, and identically zero — brightness 0, Laplacian
variance 0, pure black — from frame 24 to the end of the window. In sliding-window streaming, window
two inherits a black context and stays entirely black.

The decisive evidence is not the adapter's failure but a control run. With the same code and **no
adapter loaded**, the base WAN2.2 diffusion-forcing pipeline also collapses to black in pyramid and
streaming modes, while remaining coherent in column-uniform mode. Pyramid collapse is therefore a
property of the base pipeline at these settings, not something the adapter introduces or could
plausibly have removed. The fine-tuning was being asked to repair a train-to-rollout gap through
teacher-forced supervision, which is the one thing teacher forcing cannot do.

**The shipped recipe is `stagger = 0.0`** — column-uniform denoising within each window, with
sliding windows providing the autoregressive structure at the window level rather than the frame
level. Frame-level pyramid autoregression should be treated as not viable with any LoRA of this
kind. The remaining lever is online self-rollout training, sketched in section 7 and not attempted.

The companion negative result on the other guidance axis is
[History Guidance on WAN2.2 TI2V-5B](history_guidance_tuning_results.md); it reaches the same
conclusion from an independent direction.

---

## 1. The failure being targeted

The `stagger` parameter of `generate_scheduling_matrix`
(`holocron/holocron/diffusion_forcing/scheduling.py`) controls the per-frame delay in the
`[S+1, T_lat]` noise-level schedule that drives the unified denoise loop:

| `stagger` | Schedule shape | Semantics |
|---|---|---|
| 0.0 | Column-uniform | Every generation frame holds the same noise level at every step. Diffusion forcing reduces to ordinary diffusion over the whole window. |
| 1.0 | Full pyramid | Frame `f` is delayed by `f` steps, so earlier frames finish denoising first and later frames condition on nearly-clean predecessors. |
| (0, 1) | Interpolated | `delay(f) = round(stagger * f)`. |

The pyramid is the point of diffusion forcing. It is what makes true frame-level autoregression
possible: because frame `f-1` is closer to clean than frame `f` at every step, the model is
effectively conditioning on its own partially-generated past. It is also what fails. The failure is
resolution-independent — it reproduces both at the 256-pixel resolution the adapters are trained at
and at the model's native 1280×704 — which rules out the most common confound, evaluating an adapter
outside its training distribution.

The rest of the machinery, including the vectorized UniPC solver that integrates a per-frame sigma
trajectory, is described in
[Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md).

---

## 2. Hypothesis and design

Two properties of the earlier training recipes plausibly explain a pyramid failure:

1. **Schedule mismatch.** Training samples a noise level per frame, but not from the trajectory the
   pyramid actually traverses. The model never sees the specific joint configuration — frame `f-1`
   at level `k-1` while frame `f` sits at level `k` — that dominates pyramid inference.
2. **Context mismatch.** The context slot at training time holds ground-truth latents, optionally
   corrupted by the history renoiser. At inference time in a pyramid it holds the model's own
   partially-denoised output, which has a different error structure than renoised ground truth.

The adapter under test addresses both, plus capacity:

| Change | Implementation |
|---|---|
| Stagger curriculum | Anneal the training-time per-frame noise sampling toward the `stagger = 1.0` pyramid, so late training matches the inference schedule. Extends the `k_sampling_mode = "stagger"` sampling already present in `yoda/models/wan22/lightning_module.py`. |
| Rollout-aware handoff | Condition on synthetically advanced history, so the window boundary sees context that resembles model output rather than clean ground truth. |
| Capacity | LoRA `r = 64`, alpha 128, targeting attention **and** FFN projections (`q`, `k`, `v`, `o`, `ffn.0`, `ffn.2`) — four times the rank and two more matrices per block versus the shipped `r = 16` attention-only recipe. |

The recipe extends `yoda/config/training/finetune_dfot_wan22_lora_v2.yaml`, whose augmentation knobs
(`k_sampling_mode`, `stagger_zero_frac`, `history_renoising_prob`, `freq_noise_level`,
`text_dropout_prob`) are the ones the curriculum builds on. It is not part of the shipped
configuration set, because it did not work.

Training ran for 12 epochs over a full source-level split of a captioned indoor-walkthrough video
dataset; the record layout is specified in `yoda/docs/CAPTIONED_DATASET_SCHEMA.md`. The LoRA
wrapping itself is `yoda/training/lora.py`, a thin layer over `peft` that also freezes the modules
that must stay full-rank (the patch embedding, text and time embeddings, the time projection, the
output head, all norms, and the learned `modulation` parameter, which is not a linear layer and so
has no LoRA form).

---

## 3. What the loss said, and why it did not matter

Validation flow-matching loss improved from 1.198 at epoch 0 to a best of 1.120 at epoch 9, ending
around 1.124 — a modest but real descent, and enough to make the training job look successful under
a loss-threshold gate.

The decoded output from that same adapter is black. This is the single most useful piece of
methodology in this line of work: **validation flow-matching loss is a weak proxy for
autoregressive rollout coherence, and the two can move in opposite directions.** Loss is computed on
teacher-forced single-step denoising of ground-truth latents at sampled noise levels. Rollout
coherence is a property of a 50-step trajectory in which every step conditions on the output of the
previous one. A model can be measurably better at the former while being unusable at the latter,
because nothing in the loss penalizes compounding error.

Every quality claim below therefore rests on decoded frames, never on loss, exit status, output file
size, or the boundary-handoff artifact. That last one deserves an explicit warning: the streaming
implementation hard-clamps the leading context slots of each window to the trailing slots of the
previous window, so the handoff L2 metric is zero by construction in every run, coherent or black.

---

## 4. Evaluation method

Two evaluations are decisive, both at the adapter's native 256×256 with `stagger = 1.0`,
`context_frames = 1`, `text_cfg_scale = 5.0`, `history_cfg_scale = 0.0`, 50 sampling steps, and a
fixed seed:

- **Single-window autoregressive**: one 81-frame window, `sliding_window = false`. This isolates
  the pyramid from the window-handoff logic.
- **Streaming**: two 81-frame windows, `total_frames = 161`, `sliding_window = true`.

Each output MP4 is decoded to RGB frames, and per-frame mean brightness, spatial variance, and
Laplacian variance are computed alongside a rendered frame strip. Laplacian variance is the
high-frequency-energy proxy; a value of exactly 0 alongside brightness 0 means a literally black
frame, which is unambiguous.

---

## 5. Results

### 5.1 Single-window autoregressive

| Pixel frame | 0 | 8 | 16 | 24 | 32 | 40+ |
|---|---|---|---|---|---|---|
| Mean brightness | 168.9 | 80.0 | 109.0 | **0.0** | **0.0** | **0.0** |
| Laplacian variance | 1272 | 515 | 461 | **0** | **0** | **0** |

Frame 0 is the photorealistic conditioning frame, which is expected — it is the encoded input image,
re-injected into the clean latent slot at every step and never denoised. Frame 8 has already lost
most of its structure. By frame 10 the output is colored noise, and from frame 24 to the end of the
window it is identically black. The pyramid never produces a single coherent *generated* frame.

### 5.2 Streaming

| | Window 1 (frames 0–80) | Window 2 (frames 81–160) |
|---|---|---|
| Mean brightness | 21.7 (frame 0 only) | **0.0** |
| Mean spatial variance | 1941 | **0.0** |
| Mean Laplacian variance | 147 | **0.0** |

Window 1 reproduces the single-window result. Window 2 conditions on the trailing latent slots of
window 1, which are black, and stays entirely black. This is the expected consequence rather than an
additional failure: the streaming handoff faithfully propagates whatever window 1 produced.

---

## 6. The decisive control: the base pipeline fails the same way

The regression gates for the WAN2.2 diffusion-forcing pipeline were run in the same code state with
all new behavior default-off, so no adapter is loaded and the runs exercise the **base** pipeline.
These use the native 1280×704 resolution, 121-frame windows, and 50 steps.

| Gate | Configuration | Frame-decode result |
|---|---|---|
| Latent parity | `stagger = 0.0`, 21 frames, 10 steps, against the reference `kenobi` pipeline | `allclose` true at the gate's configured tolerance; maximum absolute latent difference 4.51, mean 0.14. The base latent path is intact. |
| Full-sequence visual | `stagger = 0.0` | **Coherent.** Brightness stable at 115–125, Laplacian variance around 475. |
| Single-window autoregressive | `stagger = 1.0` | **Collapses to black** by roughly frame 85. |
| Streaming | `stagger = 1.0`, sliding | **Collapses to black** after roughly frame 68. |

The parity tolerance looks alarming out of context; it is loose for reasons that have nothing to do
with this result, principally per-node kernel reduction-order nondeterminism. See
[WAN2.1 Latent Parity Between the Diffusion-Forcing and Standard Pipelines](wan21_parity_drift_analysis.md)
and [Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity](float_sigma_parity.md).

The reading is straightforward. The only gate whose pass criterion includes visual coherence is the
column-uniform one, and it passes: the base pipeline, the solver, the adapter plumbing, and the
latent path are all working. The pyramid and streaming gates pass their mechanical criteria — the job
succeeds and the artifacts are written — but their decoded frames are black **on the base model with
no adapter at all**.

So the adapter did not break the pyramid; the pyramid was already broken, and the adapter was being
asked to fix it. That reframes the negative result: it is not evidence that the curriculum or the
rollout-aware handoff are bad ideas, but evidence that no amount of *teacher-forced* fine-tuning
addresses this particular gap. The training signal never contains the failure mode it is supposed to
correct.

---

## 7. The remaining lever: online self-rollout

Every training recipe in this line is teacher-forced. The history the model conditions on at
training time is ground truth, or ground truth degraded by a hand-specified corruption. It is never
the model's own accumulated rollout error, which is precisely the distribution that dominates
pyramid inference and the one where the output goes black.

Closing that gap requires putting sampling inside the training loop:

1. **In-loop rollout sampling.** Periodically run the diffusion-forcing pipeline forward in pyramid
   mode for two or more windows from a real conditioning frame, under the current adapter weights,
   without gradients.
2. **Self-conditioned supervision.** Use the model's own rolled-out context — the part that goes
   black today — as the conditioning for a standard flow-matching denoising target against the next
   ground-truth window. This forces the model to denoise correctly given context it actually
   produces, rather than context it wishes it produced.
3. **Annealed mixing.** Start mostly teacher-forced and raise the fraction of self-rollout-conditioned
   steps over training, in the manner of DAgger-style imitation learning, so early training stays
   stable and late training matches inference. The stagger curriculum is complementary and should be
   retained.
4. **Cost.** Sampling is the expensive part of a diffusion pipeline, and this puts it inside the
   training step. Budget substantially more than a LoRA proof run, and expect to trade rank or epochs
   to compensate.
5. **Gate.** The same two decoded evaluations from section 4. Success is a window that stays coherent
   past frame 24 and a second streaming window that is not black. Loss remains a weak proxy;
   decode frames.

The natural starting point is the stagger-curriculum and handoff scaffolding in
`yoda/models/wan22/lightning_module.py`, extended with a self-rollout sampler hook.

---

## 8. Conclusion and shipped recipe

Two conclusions generalize past this particular adapter. **Validation loss is not a gate for this
class of change**: it improved while decoded output quality was exactly zero, because teacher-forced
single-step loss cannot see compounding rollout error. And **capacity is not the bottleneck**, which
the companion history-guidance result confirms from the other direction — two adapters differing by
roughly a factor of seven in trainable parameters fail identically there too.

The supported configuration for WAN2.2 diffusion-forcing inference is therefore column-uniform
denoising per window with sliding windows for length:

```
stagger              = 0.0
history_cfg_scale    = 0.0
text_cfg_scale       = 5.0
context_frames       = 1
sliding_window       = true    # for outputs longer than one window
```

Frame-level pyramid autoregression (`stagger = 1.0`) should be revisited only with online
self-rollout training.

---

## 9. Related documents

- [History Guidance on WAN2.2 TI2V-5B](history_guidance_tuning_results.md) — the companion negative
  result on the `history_cfg_scale` axis.
- [Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md) — `stagger`, the
  three primitives, and the unified denoise loop.
- [WAN2.2 TI2V-5B: Integration and Diffusion-Forcing Design Rationale](wan22_ti2v_5b_feasibility.md)
  — how the WAN2.2 stack is built and why.
- [Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity](float_sigma_parity.md) and
  [WAN2.1 Latent Parity Between the Diffusion-Forcing and Standard Pipelines](wan21_parity_drift_analysis.md)
  — why the parity tolerances are what they are.
