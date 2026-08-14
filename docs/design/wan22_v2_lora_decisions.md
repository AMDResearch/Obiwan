# WAN2.2 v2 LoRA: History-Guidance-Aware Fine-Tuning Decisions

## Summary

The WAN2.2 TI2V-5B diffusion-forcing pipeline supports **additive multi-axis classifier-free
guidance**: the guided prediction is composed from a text-axis term and a history-axis term,
weighted by `text_cfg_scale` and `history_cfg_scale` respectively. The first-generation ("v1")
LoRA fine-tune could only be used at `history_cfg_scale = 0`. Turning the history axis on
collapsed the output, because activating it changes the *input distribution* the model is asked
to predict from, and v1 never trained that distribution.

The v2 LoRA recipe closes that gap. It trains the model on the same corrupted-context inputs
that history guidance produces at inference, on the same per-frame noise-level trajectories the
inference scheduler produces, and with text dropout so the two guidance axes can be used
together. This document is the decision log for that recipe: eleven decisions, labelled **D1**
through **D11**, each recorded with the alternatives that were considered and the reason one was
chosen.

The recipe is defined by `yoda/config/training/finetune_dfot_wan22_lora_v2.yaml` and implemented
in `yoda/models/wan22/lightning_module.py`, `yoda/training/lora.py`, and
`yoda/data/realestate10k_captioned.py`. Decisions D1 through D5 are referenced from
[`yoda/docs/CAPTIONED_DATASET_SCHEMA.md`](../../yoda/docs/CAPTIONED_DATASET_SCHEMA.md), which
describes the dataset layout this recipe expects.

---

## 1. Background: the three diffusion-forcing primitives

Diffusion forcing gives every latent frame its own noise level, rather than sharing one scalar
noise level across the clip. That single change is what makes autoregressive and sliding-window
generation possible, and it is the reason the inference loop needs primitives that an ordinary
video-diffusion sampler does not. Three of them live in `holocron/holocron/diffusion_forcing/`
and are shared by the WAN2.1 and WAN2.2 pipelines.

**The stagger-parameterised schedule** (`scheduling.py`) builds a `[sampling_steps + 1, T_lat]`
matrix whose entry `[s, f]` is the noise level of frame `f` at step `s`. The `stagger` parameter
interpolates the shape of that matrix: `stagger = 0.0` is column-uniform, so all generation
frames advance together and the schedule degenerates to the familiar scalar trajectory;
`stagger = 1.0` is a full pyramid, where each frame's trajectory is delayed by one row relative
to its predecessor; intermediate values apply `delay(f) = round(stagger * f)`. Frames that are
clean or finished carry a `-1` sentinel.

**The history renoiser** (`history_renoiser.py`) corrupts the context slot of a latent. In
`vanilla` mode it lifts the context slot's noise level to `T - 1` (effectively full noise) and
re-samples; in `fractional` mode it lifts to a configurable `freq_noise_level`, default 500.
Both modes then apply the adapter's `q_sample`.

**The additive CFG composer** (`additive_cfg.py`) combines three forward passes:

```
eps = eps_uncond
    + w_text * (eps_text - eps_uncond)
    + w_hist * (eps_hist - eps_uncond)
```

where `eps_uncond` and `eps_text` see a **renoised** history slot and `eps_hist` sees the
**clean** one. Isolating the history contribution requires exactly this asymmetry: the
difference `eps_hist - eps_uncond` measures what the intact context contributes, which is only
meaningful if the baseline branch has had that context destroyed.

The composer renoises lazily, gated on a single line:

```python
needs_renoise = self.w_hist > 0
```

This gate is the hinge of the entire v2 problem. At `history_cfg_scale = 0` no renoising happens
on any branch, every forward pass sees a clean context, and the pipeline reduces exactly to the
reference `WanTI2V` text-CFG path. The moment `history_cfg_scale` rises above zero, two of the
three branches begin evaluating the model on latents whose first slot is at `k = T - 1`.

---

## 2. The problem: a disjoint training distribution

The v1 training step conditions on an image by encoding it as a single-frame latent,
hard-replacing latent slot 0 with it, and pinning `k[:, 0] = 0` so the forward diffusion leaves
that slot clean. With probability `image_dropout_prob` the replace is skipped and the update is
text-to-video style. That covers two input distributions for the context slot.

| Setting | Context slot 0 | Noise level of slot 0 |
|---|---|---|
| v1 training, image conditioning applied | clean encoded conditioning frame | 0 |
| v1 training, image conditioning dropped | noisy slot of the source clip | uniform in `[0, T-1]` |

At inference with `history_cfg_scale > 0`, the three branches ask for this instead:

| Branch | Context slot 0 | Noise level of slot 0 | Text |
|---|---|---|---|
| `eps_uncond` | conditioning latent renoised to full noise | `T - 1` | null |
| `eps_text` | same renoised latent, shared noise draw | `T - 1` | real |
| `eps_hist` | clean conditioning latent | 0 | null |

Only `eps_hist` falls inside the v1 training distribution. The other two branches are evaluated
on an input the model has never been shown, so their predictions are unreliable, and since they
supply both the baseline and the text-axis term of the composition, the whole guided prediction
inherits that unreliability. This is the mechanism behind the observed collapse: it is a
train/inference distribution mismatch, not a bug in the guidance math.

A second, milder version of the same mismatch applies to the *generation* frames. v1 samples
per-frame noise levels independently and uniformly, whereas the inference schedule produces
highly structured rows — a staircase under a pyramid schedule, a flat row under a column-uniform
one. Uniform sampling does cover those rows in principle, but assigns them vanishing probability
as `T_lat` grows.

Closing both mismatches is the entire purpose of the v2 recipe.

---

## 3. Decision log

### 3.1 Data and clip geometry

#### D1 — Train and evaluate at 256×256

**Decision.** Train and evaluate at 256×256 square, and treat the resulting adapter as a
validation of the recipe rather than a quality bar.

**Alternatives.** Re-process the corpus at the model's native 1280×704, or train at an
intermediate resolution.

**Rationale.** The available captioned corpus was 256px square, and re-processing at native
resolution is a substantial data-engineering effort that would have serialised ahead of any
evidence that the augmentation works at all. Separating the two questions — "does
history-guidance-aware training make the history axis usable?" from "how good can this model
get?" — lets the first be answered cheaply. The cost is real and worth stating plainly: the base
model is out of distribution at 256px, so absolute quality is capped regardless of how well the
adapter trains. Native-resolution data remains the single largest untapped quality lever.

#### D2 — Condition on the chunk's own first frame

**Decision.** Use the clip chunk's first frame, `video[:, 0]`, as the image-to-video conditioning
signal. Where a corpus also ships extracted keyframes, those are caption-provenance artifacts and
are not read at training time.

**Alternatives.** Use the shipped keyframe image, or sample a random frame as the conditioning
signal.

**Rationale.** Keyframes in a captioning pipeline are typically extracted at a small time offset
(around half a second in) so the frame is representative of the clip for a vision-language
captioner — deliberately *not* frame 0. Conditioning on such a frame would teach the model that
slot 0 of the latent corresponds to a moment that is actually several frames into the clip,
introducing a systematic temporal offset between the conditioning signal and the sequence the
model is asked to continue. At inference the conditioning image is by construction the first
frame of what gets generated, so training must match. `YodaCaptionedDataset.__getitem__` returns
`video[:, 0]` as `batch["image"]` for this reason.

#### D3 — Split train and validation by source clip, not by chunk

**Decision.** Assign the 90/10 train/validation split at the level of the *source* video, using a
deterministic md5 hash of the source id, so that every chunk derived from one source lands on the
same side of the split.

**Alternatives.** Split at the chunk level (simpler, and what a naive `random_split` gives), or
split by manifest line index.

**Rationale.** The corpus is pre-chunked, so several chunks typically derive from a single source
video. Chunks from one source share a location, lighting, camera, and often overlapping content;
a chunk-level split therefore puts near-duplicates of training samples into validation and makes
validation loss an optimistic, leaky estimate. Splitting by source removes that leakage.

Determinism matters independently: the split is computed inside each dataset instance, so it must
agree across dataloader workers, across processes in a distributed run, and across machines.
Python's builtin `hash` is salted per process and would silently disagree, so `assign_split` uses
md5 of `f"{split_seed}:{source_id}"` and compares the result against `val_fraction`.

The source id is derived by taking the chunk filename stem up to the first `_chunk` marker. This
is a naming convention imposed on the data, and it fails open rather than loudly: a corpus whose
filenames lack the marker gets every chunk treated as its own source, and the split silently
leaks. That caveat is documented in
[`yoda/docs/CAPTIONED_DATASET_SCHEMA.md`](../../yoda/docs/CAPTIONED_DATASET_SCHEMA.md).

#### D4 — 81 pixel frames per chunk, giving latent depth 21

**Decision.** Use 81-frame chunks for both training and evaluation.

**Alternatives.** Shorter chunks to fit more samples per unit of memory, or longer chunks for
more temporal context per update.

**Rationale.** The WAN2.2 VAE compresses time by a factor of four with a causal first frame, so
the latent depth is `T_lat = (T_pixel - 1) / 4 + 1`. At 81 pixel frames that is exactly 21 latent
frames, with no remainder. Frame counts should follow the `4k + 1` pattern for this reason;
anything else leaves a partial temporal group. 81 frames is also the standard generation length
for this model family, so training and inference operate on the same latent geometry — which
matters more than usual here, because the pyramid schedules of D5 have a shape that depends on
`T_lat`.

The loader takes the leading `num_frames` frames with no random temporal crop, and pads by
repeating the final frame if a clip is short. Chunking is therefore the corpus builder's
responsibility, not the loader's.

### 3.2 The history-guidance-aware augmentation

These three decisions are the substance of v2. Each is implemented as a helper on
`YodaWan22LightningModule` and each defaults to off, so a config without the v2 block reproduces
the v1 recipe exactly.

#### D5 — Sample per-frame noise levels from the inference schedule

**Decision.** Replace uniform per-frame sampling of `k` with sampling from the diffusion-forcing
schedule itself: draw `stagger ~ U[0, 1]`, build a scheduling matrix, and read a random row as
the per-frame noise-level vector. Reserve a fraction of draws (`stagger_zero_frac`, set to 0.2)
for `stagger = 0` so column-uniform competence is retained.

**Alternatives.** Three readings of the requirement were on the table. (A) Keep uniform sampling —
per-frame independent noise levels already satisfy the diffusion-forcing forward-process
contract, so arguably nothing needed to change. (B) Sample from the schedule, as chosen.
(C) Move the training-time `q_sample` onto the continuous-sigma path so its noise grid matches
the inference solver element-wise.

**Rationale.** Option A is correct in the narrow sense that the model is trained to denoise given
*any* per-frame noise vector, but it makes the structured vectors that inference actually uses
vanishingly rare in training. Option B spends the same number of gradient steps on the
trajectories the model will really be asked to follow, so it unblocks pyramid-mode quality on top
of the history-guidance goal, at essentially no extra cost. Option C is a numerical parity concern
that is orthogonal to this recipe's quality goal; it is addressed separately in
[`float_sigma_parity.md`](float_sigma_parity.md).

The `stagger_zero_frac` reservation exists because a `U[0, 1]` draw almost never yields exactly
zero, and column-uniform (`stagger = 0`) generation is the mode that produces the best output
today. Without pinned mass at zero, the recipe would optimise for pyramid trajectories at the
expense of the mode actually in use.

Two implementation details were settled during implementation rather than up front: the stagger
value is drawn **per sample** rather than per batch, and the row index within the schedule is
drawn uniformly. The schedule's clean sentinel `-1` is mapped to `0` before use, since the
downstream forward diffusion expects a valid noise level.

#### D6 — Renoise the context slot during training, in `vanilla` mode, half the time

**Decision.** With probability `history_renoising_prob = 0.5`, and only when image conditioning is
applied, corrupt the context slot using the same `HistoryRenoiser` the inference pipeline uses, in
`vanilla` mode. Do not use `fractional` mode in this recipe.

**Alternatives.** Match only `fractional` mode; sample uniformly from both modes; or use a lower
probability in the 0.1–0.2 range typical of conditioning-dropout schemes.

**Rationale.** This is the decision that directly closes the gap described in section 2. Training
on the renoised context makes `(renoised context, k = T-1)` an in-distribution input, which is
precisely what `eps_uncond` and `eps_text` are evaluated on when the history axis is active.

`vanilla` is chosen because it is what the inference pipeline's default configuration uses; there
is no benefit to training a corruption mode nothing invokes. A probability of 0.5 rather than the
usual 0.1–0.2 reflects that this is not conditioning dropout — the model must be *equally* fluent
on clean and corrupted context, because both appear within a single guided denoising step, not
across separate runs.

Two properties of the implementation are worth calling out, because getting either wrong would
quietly break the recipe. First, the renoiser is imported from `holocron.diffusion_forcing` and
called with the adapter's own `q_sample`, so the training-time and inference-time corruption are
literally the same code path rather than two implementations that must be kept in agreement.
Second, the **loss target is unchanged**: it remains `v = noise - z0` against the original clean
latent and the same noise draw that was passed into the renoiser. Only the model's *input*
changes. The per-frame `k` vector is updated to the renoised levels so that both the model's
timestep conditioning and the SNR loss weighting reflect what the model was actually shown.

#### D7 — Add independent text dropout

**Decision.** Independently, with probability 0.1, replace a sample's caption with the empty
string before text encoding.

**Alternatives.** Leave text conditioning always on (the v1 behaviour), or couple the text-drop
draw to the context-renoise draw so the two corruptions fire together.

**Rationale.** With D6 alone, the history axis becomes usable but the *joint* setting —
`text_cfg_scale > 0` and `history_cfg_scale > 0` at once — still contains an untrained
combination, since `eps_uncond` sees null text *and* a renoised context simultaneously. Dropping
text independently makes the full additive-CFG cube in-distribution rather than just one of its
faces.

The draws are kept independent rather than coupled because the guidance branches themselves are
not coupled: `eps_uncond` combines null text with renoised history, `eps_text` combines real text
with renoised history, and `eps_hist` combines null text with clean history. Independent
Bernoulli draws cover all four corners of that space in proportion to their probabilities;
coupling would leave two corners empty.

Dropout is applied by substituting the empty string *before* the encoder runs, rather than by
zeroing the embedding afterwards. This lets the text encoder produce its own natural
representation of an empty prompt, including its own padding behaviour, which is what the
inference-time null embedding is.

### 3.3 Capacity and budget

#### D8 — Keep v1 capacity: rank 16, attention modules only

**Decision.** Train the same LoRA configuration as v1 — rank 16, alpha 32, targeting the
attention projections `q`, `k`, `v`, `o` in both self-attention and cross-attention — so that the
v2 result isolates the effect of the augmentation.

**Alternatives.** Escalate to rank 64 attention-only; keep rank 16 but add the FFN linears
(`ffn.0`, `ffn.2`); or fine-tune the full DiT.

**Rationale.** v2 changes the training distribution and the augmentation policy simultaneously.
Changing capacity in the same step would make any quality difference unattributable. Holding
capacity at v1 parity means a difference in the history axis becoming usable can only come from
the augmentation.

The target-module choice is worth a note of its own, since it is what `yoda/training/lora.py`
encodes as its default. The wrapper relies on substring matching, so listing `q`, `k`, `v`, `o`
reaches the attention projections inside every transformer block without enumerating them. The
patch embedding, text and time embeddings, time projection, modulation parameters, output head,
and all normalisation layers are deliberately left out and additionally force-frozen by
`_freeze_backbone_reserved`. That belt-and-braces freeze exists because those modules are small
enough that low-rank adaptation rarely helps, and because the checkpoint loader expects several
of them unmodified — a future misconfiguration such as `bias: "all"` should not be able to unfreeze
them silently.

An escalation path was left open and later exercised: a higher-capacity variant at rank 64 with
FFN modules included brings the trainable parameter count to roughly 161 M, about 3% of the model.
That variant produced a visibly better adapter and a smoother validation descent, which suggests
capacity — not augmentation — is the binding quality constraint once the history axis works. It
also required a learning-rate warmup to train stably, which is why `configure_optimizers`
supports an optional linear warmup ahead of the cosine decay (`warmup_epochs`, default 0, which
preserves the original cosine-only behaviour).

#### D9 — Roughly eight epochs at a 5e-5 cosine schedule

**Decision.** Budget on the order of six to ten epochs at `lr = 5e-5` with cosine decay,
micro-batch size 1 with gradient accumulation 4 (effective batch 4), in bf16 with gradient
clipping at norm 1.0, on a single MI300X GPU within a wall-clock limit of about six hours.

**Alternatives.** A short bounded proof run only, or a substantially longer schedule.

**Rationale.** The budget is set by the practical constraint that a full pass over the training
split takes on the order of an hour at this clip geometry, and by the observation that a LoRA at
this rank saturates well before the loss stops moving. Micro-batch 1 is forced by activation
memory at 21 latent frames; accumulation recovers a usable effective batch. Validation runs once
per epoch (`val_check_interval: 1.0`) so each epoch contributes exactly one point to the descent
curve.

One operational lesson is worth recording alongside the numbers: a long training job that saves
its adapter only at the end loses everything to a wall-clock timeout. The adapter is therefore
saved every epoch, so an interrupted run still leaves the most recent adapter on disk.

### 3.4 Validation and code hygiene

#### D10 — Gate on a history-guidance-on versus -off render, not on loss alone

**Decision.** Add a dedicated evaluation experiment that renders the same prompt twice with the
trained adapter — once at `history_cfg_scale > 0` and once at `history_cfg_scale = 0` — and
require both to produce valid, materially different output. Keep loss descent as a secondary
sanity check rather than the acceptance criterion.

**Alternatives.** Gate purely on validation-loss descent, as the v1 proof did.

**Rationale.** The stated goal of v2 is that the history axis becomes usable. Loss descent does
not measure that; a model can improve its denoising loss while still collapsing under history
guidance, and in practice clean validation loss barely moved even between adapters whose rendered
output differed enormously. The gate has to exercise the axis the work was about.

This decision also shaped how validation is computed. `_shared_step` runs a *deterministic,
non-augmented* measurement when `training=False`: per-batch RNG is seeded from the batch index so
the same noise and noise levels are drawn every epoch, image conditioning is always applied, `k`
is sampled uniformly, and the D6/D7 augmentations are disabled. Applying the stochastic
augmentation during validation made the loss a high-variance estimator that spiked on unlucky
epochs, which is a false signal about the weights. Isolating validation from the augmentation
makes the metric a function of the weights alone.

Two related pitfalls are worth stating for anyone building a similar gate. Comparing first epoch
against *best* rather than first against last is necessary, because a cosine tail can produce a
late-epoch bounce that masks a genuine descent. And numeric proxies for output health need care:
a boundary-continuity metric computed between two collapsed black frames reports a perfect score,
and differing output file sizes can indicate two different *degrees* of collapse rather than
success. Decoding frames and checking per-frame brightness and variance is a cheap and far more
honest collapse detector.

#### D11 — Add sibling artifacts rather than mutating v1

**Decision.** Introduce a new dataset adapter and config, a new training config, a new root
recipe, and forked experiment definitions, leaving every v1 artifact untouched.

**Alternatives.** Extend the v1 dataset adapter and config in place with flags selecting the new
behaviour.

**Rationale.** The v1 proof configuration is a regression artifact: it is the reference point
against which the v2 result is read. Mutating it in place would destroy the comparison and would
also make the v1 recipe unreproducible. The two adapters genuinely differ in kind, too — the v2
adapter reads real captions from a manifest instead of synthesising placeholder text, consumes
pre-chunked clips instead of applying a random temporal crop, and builds separate train and
validation datasets from a source-level split instead of reusing one dataset for both. Folding
those differences into one class behind flags would have produced a worse abstraction than two
siblings.

The one place where sharing was preferred over duplication is the augmentation itself. The
training step imports `HistoryRenoiser` and `generate_scheduling_matrix` from
`holocron.diffusion_forcing` — the same objects the inference pipeline constructs — precisely so
the two paths cannot drift apart. Duplicating that math in the training module would reintroduce
the class of bug the whole recipe exists to fix.

---

## 4. Where the decisions live in code

| Decision | Primary implementation |
|---|---|
| D1, D4 | `yoda/config/dataset/realestate10k_captioned.yaml` (`resolution`, `num_frames`) |
| D2 | `YodaCaptionedDataset.__getitem__` returns `video[:, 0]` as `batch["image"]` |
| D3 | `source_id_from_video` and `assign_split` in `yoda/data/realestate10k_captioned.py` |
| D5 | `YodaWan22LightningModule._sample_k` |
| D6 | `YodaWan22LightningModule._maybe_renoise_context` |
| D7 | `YodaWan22LightningModule._apply_text_dropout` |
| D8 | `build_lora_config` and `default_attn_target_modules` in `yoda/training/lora.py` |
| D9 | Optimizer block of `yoda/config/training/finetune_dfot_wan22_lora_v2.yaml` |
| D10 | `YodaWan22LightningModule._shared_step` under `training=False` |
| D11 | `yoda/data/realestate10k_captioned.py` and the `*_v2` configs and experiments |

The corresponding configuration keys are `k_sampling_mode`, `stagger_zero_frac`, and
`k_schedule_steps` for D5; `history_renoising_prob`, `history_renoising_mode`, and
`freq_noise_level` for D6; and `text_dropout_prob` for D7. All default to the v1-equivalent
values in the Lightning module, so omitting the v2 block yields the v1 recipe.

At inference, a trained adapter is overlaid by passing `lora_checkpoint` to `YodaWan22TI2V`,
which calls `yoda.training.lora.load_lora` on the DiT backbone. When the argument is absent the
overlay is a no-op and the base-weight inference path is unchanged, which keeps the recipe from
perturbing baseline generation.

---

## 5. Limitations

Three limits of this recipe are known and are not addressed by any of the decisions above.

**History guidance is enabled, not yet tuned.** The v2 adapter removes the collapse, so
`history_cfg_scale > 0` produces coherent output — but at higher weights it introduces its own
artifacts, and the best quality currently comes from leaving the history axis at zero and using
text guidance alone. Finding the weight at which history guidance improves cross-window
consistency without introducing artifacts is open work.

**The autoregressive pyramid remains unstable.** Generation at `stagger = 1.0` degrades within a
window at both 256px and native resolution, which rules out resolution and adapter capacity as
causes and points at the autoregressive dynamics themselves. Stable sliding-window streaming
currently works by running each window column-uniform (`stagger = 0`) and chaining windows
through the single-frame context handoff, not by true per-frame autoregression. D5's schedule-aware
sampling did not resolve this.

**Resolution caps absolute quality.** Per D1, the base model is out of distribution at 256px. The
adapter compensates for that — a side-by-side at 256px shows the base model degrading into
incoherence where the adapted model produces a clean, stable clip — but the ceiling is set by the
data, and native-resolution training data is the largest remaining lever.

---

## 6. Decision index

| # | Decision | Value |
|---|---|---|
| D1 | Training and evaluation resolution | 256×256 native, framed as recipe validation |
| D2 | Image-conditioning frame | The chunk's own first frame; keyframes unused at train time |
| D3 | Train/validation split | By source clip, 90/10, deterministic md5 hash |
| D4 | Frames per chunk | 81 pixel frames, giving latent depth 21 |
| D5 | Per-frame noise-level sampling | Schedule rows at `stagger ~ U[0,1]`, 20% pinned at 0 |
| D6 | Renoised-history augmentation | `vanilla` mode at probability 0.5 |
| D7 | Text dropout | Independent, probability 0.1, empty string pre-encode |
| D8 | LoRA capacity | Rank 16, attention modules only (v1 parity) |
| D9 | Training budget | 6–10 epochs, `lr = 5e-5` cosine, effective batch 4, bf16 |
| D10 | Acceptance gate | History-guidance on/off render comparison, loss descent secondary |
| D11 | Code hygiene | New sibling adapter, configs, and experiments; v1 left intact |

## See also

- [`yoda/docs/CAPTIONED_DATASET_SCHEMA.md`](../../yoda/docs/CAPTIONED_DATASET_SCHEMA.md) — the
  dataset layout and manifest schema this recipe expects, and how to build a conforming corpus.
- [`diffusion_forcing_unification.md`](diffusion_forcing_unification.md) — the unified denoise
  loop and the primitives shared by the WAN2.1 and WAN2.2 pipelines.
- [`float_sigma_parity.md`](float_sigma_parity.md) — continuous-sigma scheduling, the parity
  concern that option C of D5 refers to.
