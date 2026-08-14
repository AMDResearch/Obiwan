# History Guidance on WAN2.2 TI2V-5B: A Negative Result

## Summary

Diffusion-forcing inference in this repository exposes a second classifier-free-guidance axis
alongside the usual text axis: a *history* axis that pushes the prediction away from what the model
would produce if its context frames carried no information. The parameter is
`history_cfg_scale` (written `hg` below), and the motivating hypothesis is that a positive value
should improve consistency across window boundaries during sliding-window streaming, because it
strengthens the influence of the carried-over context latents.

It does not. Two independent nine-cell parameter sweeps, run against two LoRA adapters of
deliberately different capacity, show that **every `hg > 0` setting degrades output relative to
`hg = 0`**, and that the degradation takes two distinct and reproducible forms:

- `hg ≤ 0.5` collapses the scene into blurry colored mush within the first window, around pixel
  frame 20. Laplacian variance *drops* far below the baseline because blur destroys
  high-frequency energy.
- `hg ≥ 0.75` collapses *and* superimposes a periodic orange grid — a "dot carpet". Laplacian
  variance *spikes* to several times the baseline.

Fractional history renoising, the alternative context-corruption mode, collapses identically to
vanilla renoising at matched `hg`. It buys nothing.

The second sweep exists specifically to test a hypothesis about *why* the first one failed — that
the history axis was unusable because training gave it too little coverage (too few renoised-history
examples, only a single context frame). An adapter trained with three times the context and with
both renoising modes mixed into the training distribution fails in exactly the same way. The
hypothesis is falsified, and the two adapters differ in capacity by roughly a factor of seven, so
capacity is not the discriminating variable either.

**The shipped recipe is therefore `history_cfg_scale = 0.0`.** This is not a cosmetic default: at
`hg = 0` the guidance combination reduces to the text axis alone, skipping both the history branch
and the context renoiser entirely, so the setting also removes a forward pass per denoising step.

This document is one of a pair of negative results on WAN2.2 diffusion forcing. The companion,
[Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md), covers the
other axis (`stagger`) and reaches a structurally similar conclusion: the limitation lives in the
train-to-rollout gap, not in the inference knobs or the adapter capacity.

---

## 1. What the history axis is supposed to do

Diffusion forcing replaces a single global timestep with a per-frame noise-level schedule, which is
what makes autoregressive and streaming generation possible on a DiT trained with one global
timestep. The mechanism and its three primitives are described in
[Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md); only two of them
matter here.

`AdditiveCFG` (`holocron/holocron/diffusion_forcing/additive_cfg.py`) composes guidance branches
additively rather than as a single interpolation:

```
eps = eps_uncond
    + w_text * (eps_text - eps_uncond)
    + w_hist * (eps_hist - eps_uncond)
```

`w_text` is the familiar text guidance scale. `w_hist` is `history_cfg_scale`. The `eps_hist`
branch is evaluated with the *same* text conditioning as `eps_text` but with the context slot
corrupted, so the difference `eps_hist - eps_uncond` isolates the contribution of the history.

The corruption is applied by `HistoryRenoiser`
(`holocron/holocron/diffusion_forcing/history_renoiser.py`), which supports three modes. Two are
exercised here:

| Mode | Corruption applied to the context slot |
|---|---|
| `vanilla` | Renoise the context to the maximum level, `k_ctx = T - 1`, so the history branch sees an essentially uninformative context. |
| `fractional` | Renoise to a fixed intermediate level (500 of 1000 in the configuration used), so the history branch sees a partially-degraded context. |

Two properties of this design matter when reading the results. First, the renoiser is *gated*: it
runs only when `w_hist > 0`, so `history_renoising_mode` has no effect whatsoever at `hg = 0` and
the mode column collapses to a single cell there. Second, the number of DiT forward passes per
denoising step is one plus the number of active axes — one at `w_text = w_hist = 0`, two at text-only
guidance, three when the history axis is active. Turning on `hg` costs 50% more compute per step
on top of whatever it does to quality.

---

## 2. Sweep design

Both sweeps use the same inference configuration and vary only `(hg, mode)`. The configuration is
the one the adapters were trained at, which matters: rendering a 256-pixel-trained adapter at the
model's native 1280×704 is spatially out-of-distribution and confounds the measurement.

| Setting | Value |
|---|---|
| `stagger` | 0.0 (column-uniform per window; the pyramid is a separate, also-failing axis) |
| `context_frames` | 1 |
| `text_cfg_scale` | 5.0 |
| `history_cfg_scale` | 0.0, 0.25, 0.5, 0.75, 1.0 |
| `history_renoising_mode` | `vanilla`, `fractional` (level 500) |
| `sampling_steps` | 50 |
| `window_frames` / `total_frames` | 81 / 161, i.e. two sliding windows |
| `sliding_window` | true |
| Resolution | 256×256 |
| `sample_solver` | UniPC (vectorized) |
| `flow_shift` | 5.0 |
| `seed` | 42 |
| `offload_model` | true |

The grid is nine cells rather than ten because `hg = 0` needs only one run. The entry point is
`yoda/scripts/generate_yoda_wan22.py` over `yoda/config/wan22/inference.yaml`; the knobs map
one-to-one onto the arguments of `YodaWan22TI2V.stream_generate` in
`yoda/models/wan22/pipeline.py`.

The two adapters:

| Adapter | Capacity | Training augmentation |
|---|---|---|
| A | LoRA `r = 64`, alpha 128, attention **and** FFN projections | Vanilla history renoising at probability 0.5, fractional level 500, `stagger_zero_frac = 0.2`, single context frame |
| B | LoRA `r = 16`, alpha 32, attention-only | Multi-context (`n_ctx ~ U[1, 3]`) and *mixed* renoising (vanilla and fractional@500) at probability 0.8, six epochs |

Adapter A is the higher-capacity production adapter; adapter B was trained specifically to test the
coverage hypothesis at the baseline capacity of the shipped recipe
(`yoda/config/training/finetune_dfot_wan22_lora_v2.yaml`), so that the augmentation change would be
the only variable. The training knobs referenced above are the `k_sampling_mode`,
`stagger_zero_frac`, `history_renoising_prob`, `history_renoising_mode`, `freq_noise_level`, and
`text_dropout_prob` fields consumed by `yoda/models/wan22/lightning_module.py`.

---

## 3. How the outputs are judged

**Exit codes, MP4 file size, and boundary handoff L2 are all useless as quality signals here, and
one of them is actively misleading.** Every cell in both sweeps exits successfully and writes a
plausibly-sized MP4, including the cells that produce colored confetti. The boundary check
artifact reports a handoff L2 of exactly 0.0 for every run, because the streaming implementation
hard-clamps the first `context_frames` latent slots of window *i+1* to the last slots of window *i*
— the quantity is zero by construction and carries no information about whether the video is
coherent.

The judging procedure is therefore:

1. Decode every MP4 to RGB frames.
2. Compute three per-frame scalars: mean brightness, spatial variance, and **Laplacian variance**
   as a proxy for high-frequency energy.
3. Render a frame grid across all cells at fixed frame indices, including two frames straddling the
   window boundary (frames 78 and 82 for an 81-frame window).
4. Treat the grid as the source of truth and the scalars as a summary.

Step 4 is not a stylistic preference. Laplacian variance is non-monotonic in output quality: it
falls when the image blurs and rises when the image acquires periodic high-frequency structure, and
both of those are failures. A low Laplacian variance in the tables below means *blur from scene
collapse*, not cleanliness.

---

## 4. Results

### 4.1 Sweep 1 — adapter A (`r = 64` + FFN)

Laplacian variance is reported as overall mean, then the window-1 and window-2 means.

| `hg` | Renoise mode | Laplacian variance (mean / w1 / w2) | Verdict |
|---|---|---|---|
| 0.0 | — | 1215 / 1178 / 1253 | **Coherent scene in both windows** |
| 0.25 | vanilla | 177 / 202 / 152 | Collapse to mush |
| 0.25 | fractional | 143 / 153 / 133 | Collapse to mush |
| 0.5 | vanilla | 594 / 696 / 491 | Collapse to mush |
| 0.5 | fractional | 438 / 322 / 556 | Collapse to mush |
| 0.75 | vanilla | 5620 / 5564 / 5676 | Collapse plus dot carpet |
| 0.75 | fractional | 1896 / 1544 / 2253 | Collapse plus emerging dot carpet |
| 1.0 | vanilla | 5783 / 4940 / 6636 | Collapse plus heavy dot carpet |
| 1.0 | fractional | 6301 / 3715 / 8920 | Collapse plus dot carpet, worse in window 2 |

The `hg = 0` baseline is a photorealistic interior with a slow backward dolly that survives both
windows intact, including at frames 80, 120, and 160. It is not perfect: brightness drifts
gradually downward across window 1 (roughly 165 to 120) and there is a mild discontinuity at the
boundary. Neither defect is in the same category as what the other eight cells produce.

### 4.2 Sweep 2 — adapter B (`r = 16` attention-only, multi-context, mixed renoising)

| `hg` | Renoise mode | Laplacian variance (mean / w1 / w2) | Brightness (mean) | Verdict |
|---|---|---|---|---|
| 0.0 | — | 1340 / 1150 / 1533 | 153.6 | **Coherent scene in both windows** |
| 0.25 | vanilla | 116 / 122 / 110 | 110.2 | Collapse to mush |
| 0.25 | fractional | 95 / 94 / 95 | 114.8 | Collapse to mush |
| 0.5 | vanilla | 325 / 239 / 411 | 111.4 | Collapse to mush |
| 0.5 | fractional | 192 / 148 / 236 | 123.9 | Collapse to mush |
| 0.75 | vanilla | 2218 / 1583 / 2862 | 102.7 | Collapse plus dot carpet |
| 0.75 | fractional | 2246 / 751 / 3760 | 133.9 | Collapse plus emerging dot carpet |
| 1.0 | vanilla | 5611 / 5460 / 5763 | 132.2 | Collapse plus heavy dot carpet |
| 1.0 | fractional | 2946 / 1788 / 4120 | 158.8 | Collapse plus dot carpet, worse in window 2 |

The pattern is the same as sweep 1, cell for cell. The frame grid shows the `hg = 0` row holding a
photorealistic scene across both windows; the four low-`hg` rows are colored confetti by frame 20;
the four high-`hg` rows add the grid overlay on top of the confetti.

---

## 5. The two failure signatures

Both signatures are worth recognizing on sight, because they recur whenever the diffusion-forcing
latent trajectory is driven off-distribution.

**Blur collapse.** The scene loses structure and becomes a smear of the right colors in roughly the
right places. Onset is early — around frame 20 of an 81-frame window — and it is monotonic; the
output never recovers. Numerically it is a *drop* in Laplacian variance to somewhere between 5% and
50% of the coherent baseline, with brightness sagging 20 to 40 points. This is what small positive
`hg` produces.

**Dot carpet.** A periodic orange grid, spatially regular at roughly the latent-patch pitch, laid
over an already-collapsed image. Numerically it is a *spike* in Laplacian variance to two to six
times baseline. This is what large positive `hg` produces.

The relationship between them is the important part. The dot carpet is not a separate problem to be
tuned away; it is the same instability at a larger amplitude, ringing into a periodic mode once the
guidance term is large enough. This is why the search never had an interior optimum to find: by the
time `hg` is large enough for the history axis to measurably influence cross-window consistency, the
image is already destroyed, and the first visible symptom at `hg = 0.25` is the same one that
becomes the carpet at `hg = 1.0`.

Fractional renoising was the most promising remaining variable, on the theory that a partially
degraded context produces a smaller, better-conditioned `eps_hist - eps_uncond` difference than a
fully renoised one. It does not: at every matched `hg`, fractional collapses at the same frame
index and in the same way as vanilla. There is no partial win to chase by making the renoising level
configurable, which is why it remains a fixed value in the code.

---

## 6. What the second sweep rules out

Sweep 2 is a hypothesis test, not a repetition. After sweep 1, the leading explanation for the
failure was insufficient training coverage of the distribution the history branch actually
encounters:

1. **Renoising coverage.** Adapter A saw a renoised context on only half of its training steps, and
   always in vanilla mode, so the fractional inference path had no matching training distribution
   at all.
2. **Context degeneracy.** Training and inference both used a single context frame, which is the
   weakest possible history signal — one latent slot to carry an entire window's worth of continuity.
3. **Capacity.** Possibly the adapter simply lacked the parameters to represent both the clean and
   the renoised-context conditionals.

Adapter B addresses (1) and (2) directly: renoising probability raised to 0.8 with vanilla and
fractional mixed, and context frames sampled from `U[1, 3]`. It holds (3) fixed at the smaller
`r = 16` attention-only configuration precisely so that the augmentation change is the only
variable. The result is unchanged, cell for cell.

That combination also settles (3) by elimination. Adapter A has roughly seven times the trainable
parameters of adapter B and includes the FFN projections; adapter B has the better augmentation.
Both fail identically. Neither axis — augmentation coverage nor capacity — is what stands between
this pipeline and a usable history-guidance axis.

The remaining explanation is that the history-CFG term itself drives the latent off the manifold the
base model was trained on, and that the LoRA is being asked to repair a property of the base
pipeline through teacher-forced fine-tuning. That reading is corroborated independently by the
`stagger` axis, where the base model with no adapter loaded collapses in exactly the mode the
adapter was trained to fix; see
[Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md).

---

## 7. Shipped recipe

For sliding-window streaming on WAN2.2 TI2V-5B with a diffusion-forcing LoRA:

```
stagger              = 0.0    # column-uniform per window
history_cfg_scale    = 0.0    # history axis off
text_cfg_scale       = 5.0
context_frames       = 1
sample_solver        = unipc
```

`history_renoising_mode` is inert at this setting and can be left at its default. The residual
defects at this recipe are the within-window brightness drift and the mild boundary discontinuity
noted in section 4.1 — both far milder than anything `hg > 0` produces, and neither addressed by
guidance tuning.

The public regression gates use the same knobs at the model's native resolution:
`experiments/yoda/yoda_wan22_full_sequence.yaml` for full-sequence rendering and
`experiments/yoda/yoda_wan22_streaming.yaml` for multi-window streaming.

To re-derive the result, sweep `history_cfg_scale` and `history_renoising_mode` over the
configuration table in section 2 against a trained adapter, and judge by frame decode per section 3.
Two things will waste time if skipped: rendering at the adapter's training resolution, and ignoring
the handoff-L2 artifact.

---

## 8. What would still be worth trying

Nothing in the inference-knob space. The sweeps cover the useful range of `hg` at the two available
renoising modes, and the failure is monotonic in `hg` rather than having an interior optimum, so
finer sampling of the same interval will not find one.

Two directions remain open, in increasing order of cost:

**Stronger, non-degenerate context at inference time.** Adapter B was trained with up to three
context frames, but the streaming path in `yoda/models/wan22/pipeline.py` was swept at
`context_frames = 1`. A sweep over `context_frames` at `hg = 0` is cheap and would at least
quantify how much of the residual boundary discontinuity is attributable to the single-slot handoff,
independent of the guidance question.

**Online self-rollout fine-tuning.** All training in this line is teacher-forced: the context the
model conditions on during training is either ground truth or a synthetically corrupted version of
it, never the model's own accumulated error. That is the same root cause identified on the `stagger`
axis, and the design sketch for closing it is in
[Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md#7-the-remaining-lever-online-self-rollout).
It is substantially more expensive than any LoRA run described here, because it puts sampling inside
the training loop.

---

## 9. Related documents

- [Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md) — the denoise loop,
  the three primitives, and the `stagger` parameterization.
- [Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md) — the
  companion negative result on the `stagger` axis.
- [WAN2.2 TI2V-5B: Integration and Diffusion-Forcing Design Rationale](wan22_ti2v_5b_feasibility.md)
  — why the WAN2.2 diffusion-forcing stack is shaped the way it is.
- [Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity](float_sigma_parity.md) — why the
  end-to-end parity tolerances are looser than the primitive-level ones.
