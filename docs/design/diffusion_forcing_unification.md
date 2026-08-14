# Diffusion Forcing: A Unified Denoise Loop

## Summary

Diffusion forcing lets each frame of a video carry its own noise level, which is what makes
autoregressive and streaming video generation possible on top of a diffusion transformer that was
trained with a single global timestep. The obvious way to implement it — one code path for
"denoise every frame together" and a second code path for "denoise frames on a staircase" — turns
out to be a trap: the two paths drift apart in their schedule construction, their guidance
composition, and their integrator, and the divergence shows up as silently broken output in the
autoregressive path only.

This document describes the alternative: a **single denoise loop** whose behaviour is fully
determined by three independently parameterized primitives.

| Primitive | Question it answers | Where it lives |
|---|---|---|
| Scheduling matrix | Which noise level does frame `f` hold at step `s`? | `holocron/holocron/diffusion_forcing/scheduling.py` |
| Additive multi-axis CFG | How are the guidance branches combined into one prediction? | `holocron/holocron/diffusion_forcing/additive_cfg.py` |
| History renoiser | How is the context slot corrupted so the history axis carries signal? | `holocron/holocron/diffusion_forcing/history_renoiser.py` |
| Vectorized UniPC | How does a per-frame sigma trajectory get integrated? | `holocron/holocron/solvers/fm_solvers_unipc_vectorized.py` |

Full-sequence generation, single-window autoregression, and sliding-window streaming are then not
separate implementations but points in a continuous parameter space: `stagger = 0` for
column-uniform denoising, `stagger = 1` for a full pyramid, and anything in between. Two pipelines
in this repository consume the primitives unchanged — `yoda/models/wan21/pipeline.py` (text-to-video)
and `yoda/models/wan22/pipeline.py` (unified text-and-image-to-video) — which is the practical proof
that the abstraction boundary is in the right place.

The companion document
[Auditing a Pipeline Rewrite Before Writing It](diffusion_forcing_unification_audit.md) covers how
the second pipeline was migrated onto these primitives without disturbing the first, and what the
validation gates measured.

---

## 1. Background: why one loop instead of two

A diffusion-forcing pipeline needs to support at least three generation regimes:

- **Full sequence.** Every frame is denoised in lockstep. This is ordinary video diffusion, and it
  is the regime in which a base model checkpoint is guaranteed to behave, because every frame
  carries the same noise level the model saw during training.
- **Single-window autoregression.** Frame `f` starts denoising `f` steps after frame 0, so early
  frames are nearly clean while late frames are still noise. This "pyramid" arrangement is what
  makes a window self-conditioning.
- **Streaming.** Windows are generated in sequence, each conditioned on the tail of the previous
  one, producing video longer than the model's native window.

Implementing these as separate denoise functions produces four independent divergence surfaces:

1. **Schedule generation** — a distinct matrix builder per regime.
2. **Guidance composition** — plain text classifier-free guidance in one path, a joint text-and-history
   composition in the other, with no shared vocabulary between them.
3. **Integrator** — a multistep solver in one path, per-frame Euler in the other, because a scalar
   solver cannot express per-frame sigmas.
4. **Sigma curve** — the multistep solver walks a flow-shift-warped sigma trajectory while the
   hand-rolled loop walks raw linear levels.

In this repository the divergence produced a concrete failure: autoregressive and streaming
generation collapsed to uniform colour on a base checkpoint, while full-sequence generation was
fine. Root-causing that collapse surfaced four contributing causes, and only one of them was the
expected one:

- The history-guidance implementation renoised the conditioning slot all the way to maximum noise on
  the unconditional branch. The base model was never trained on "history at sigma ≈ 1" inputs, so
  its unconditional prediction was garbage, and every guidance term computed against that anchor
  inherited the garbage.
- The autoregressive path had no plain text-CFG primitive at all. The text guidance scale was
  silently ignored whenever history guidance was enabled, so the run was not doing what its
  configuration said it was doing.
- Heterogeneous per-frame noise is genuinely out of distribution for a base checkpoint. This one is
  expected and is what diffusion-forcing fine-tuning exists to fix.
- Per-frame Euler on an unwarped sigma curve is a lower-quality integrator than warped multistep,
  a secondary but real contributor.

Only the third cause is intrinsic. The other three are consequences of having two code paths that
nobody diffed against each other. The unification removes them by construction: there is one loop,
so there is nothing to diverge.

---

## 2. Architecture overview

```mermaid
flowchart TB
    subgraph config["Configuration"]
        stagger["stagger in 0..1"]
        wtext["text_cfg_scale"]
        whist["history_cfg_scale"]
        rmode["history_renoising_mode"]
    end

    subgraph prims["holocron.diffusion_forcing"]
        sched["generate_scheduling_matrix"]
        cfg["AdditiveCFG"]
        renoise["HistoryRenoiser"]
    end

    subgraph solver["holocron.solvers"]
        unipc["FlowUniPCMultistepSchedulerVectorized"]
    end

    subgraph pipe["Pipeline: _run_denoise_unified"]
        loop["per-step loop"]
    end

    adapter["DiT adapter: forward + q_sample"]
    dit["DiT backbone"]

    stagger --> sched
    wtext --> cfg
    whist --> cfg
    rmode --> renoise
    sched --> unipc
    sched --> loop
    unipc --> loop
    cfg --> loop
    renoise --> cfg
    loop --> adapter
    adapter --> dit
```

The pipeline owns latent preparation, text encoding, offload choreography, and video decoding. It
owns no scheduling, guidance, or integration logic — all four of those are supplied by primitives
that know nothing about any particular model.

---

## 3. Primitive 1: the stagger-parameterized scheduling matrix

### 3.1 Formulation

Let `T` be the number of diffusion timesteps the model was trained with (1000 throughout), `S` the
number of sampling steps, `n_frames` the number of latent frames, and `context_frames` the number of
leading frames that are already clean. Define `n_gen = n_frames - context_frames`.

All frames share one per-step noise-level vector:

```
levels = round(linspace(T - 1, -1, S + 1))
```

so `levels[0] = T - 1` is pure noise, `levels[S] = -1` is the clean sentinel, and the intermediate
entries are evenly spaced.

Each generation frame `f` receives an integer **delay**:

```
delay(f) = round(stagger * f),    stagger in [0, 1]
```

and, on the full (un-subsampled) matrix with row index `r`, the trajectory

```
full(r, f) = levels[r - delay(f)]   if delay(f) <= r <= delay(f) + S
             T - 1                  if r < delay(f)
             -1                     if r > delay(f) + S
```

The full matrix therefore needs `total_rows = S + max_f delay(f)` rows plus one. Because the loop
must run in exactly `S` steps regardless of stagger, the matrix is then subsampled to `S + 1` rows at

```
indices = round(linspace(0, total_rows, S + 1))
```

Finally, `context_frames` columns of the clean sentinel are prepended. The result is
`[S + 1, n_frames]`.

### 3.2 The two extremes, and everything between

At `stagger = 0` every delay is zero, `total_rows = S`, the subsampling indices are the identity,
and every row is one entry of `levels` broadcast across all generation columns. This is exactly
column-uniform denoising — ordinary video diffusion, bit-for-bit.

At `stagger = 1` the delay equals the frame index, giving a full pyramid in which frame `f` enters
at row `f` holding maximum noise and finishes `S` rows later.

Fractional stagger interpolates the delays by integer rounding. Nothing else in the construction is
special-cased, and every intermediate value produces a valid schedule: the per-frame trajectory is
always drawn from the same `levels` vector, and is always monotonically non-increasing once
sentinels are excluded. Those two properties are what the rest of the system relies on.

The single scalar knob matters more than it looks. It means "run the full-sequence regime" and "run
the autoregressive regime" are the same call with a different float, so a regression in one is a
regression in both — there is no configuration under which one path is exercised by tests and the
other is not.

### 3.3 Integer levels versus continuous sigmas

`generate_scheduling_matrix` emits either dtype, selected by `float_sigma`:

- **Integer (`float_sigma=False`, the default).** `torch.long` levels in `[0, T-1]`, sentinel `-1`.
  The solver maps a level to a raw sigma with `sigma = level / T`. This is the natural
  representation: in pyramid mode, frame `f` at step `s` holds a specific discrete training
  timestep, not a continuous value.
- **Continuous (`float_sigma=True`).** `torch.float32` raw sigmas in `[0, sigma_max]`, sentinel
  `-1.0`, produced by `torch.linspace((T-1)/T, 0, S+1)`. This matches the sigma linspace of the
  scalar reference solver exactly, which removes an integer-rounding drift worth roughly `3.7`
  latent absolute difference over ten steps at a flow shift of 5.

The rounding drift is worth understanding because it is a good example of a discrepancy that is
invisible at the primitive level and material end-to-end. At column-uniform settings the two
representations give

```
scalar reference raw[s] = (T-1)/T * (1 - s/S)
integer schedule raw[s]  = (T-1)/T - s/S
difference               = s / (S * T)
```

A difference of `1e-4` in raw sigma at `T = 1000, S = 10` becomes about `5e-4` after the flow-shift
warp and about half a timestep unit at the model's input — and the timestep embedding is a
sinusoidal amplifier, so half a unit at the input is not half a unit at the output. Both production
pipelines therefore pass `float_sigma=True`.

The float path preserves one subtlety deliberately. Its final entry is overwritten with the sentinel
`-1.0` rather than left at its natural `0.0`, so that the "is this cell clean?" predicate (`< 0`)
selects exactly the same cells as on the integer path. This costs nothing numerically, because the
solver maps both `-1.0` and `0.0` to a shifted sigma of `0.0`.

### 3.4 Edge cases

**No generation work.** When `context_frames == n_frames`, the function returns an all-sentinel
matrix of the correct shape rather than raising. The loop then performs `S` no-op steps, which is
the behaviour a caller wants at a window boundary.

**Subsampling can skip rows.** Whenever `max_f delay(f) > 0`, the subsampling stride exceeds one and
`round` may skip individual rows of the full matrix, so a given frame's visible trajectory need not
contain every entry of `levels`. This is a property of the reference diffusion-forcing construction
and is preserved intentionally: the trajectory remains a monotone subsequence of `levels`, which is
the invariant the solver depends on.

**Row budget.** `total_rows = S + max_f delay(f)` is the smallest number of rows in which every
frame's trajectory completes. A construction that instead allocates `S + n_gen` rows pads one
gratuitous all-clean tail row that the subsampler then has to step over; the effect is a roughly
one-step phase shift in *when* each frame reaches each level, with no change to the trajectory
itself. Neither variant is more correct, but the tighter budget is the one that follows from the
definition, so it is the one implemented.

---

## 4. Primitive 2: additive multi-axis CFG and history renoising

### 4.1 Composition

Classifier-free guidance normally has one axis: text. Diffusion forcing adds a second, because the
conditioning history is also something the model can be guided toward or away from. The composition
is additive:

```
eps = eps_uncond
    + w_text * (eps_text - eps_uncond)
    + w_hist * (eps_hist - eps_uncond)
```

with the three branches defined as

- `eps_uncond = forward(z, k, text=null,  history=renoised)`
- `eps_text   = forward(z, k, text=real,  history=renoised)`
- `eps_hist   = forward(z, k, text=null,  history=clean)`

Evaluation is lazy: a branch whose weight is zero is never computed.

| `w_text` | `w_hist` | Forward passes per step | Meaning |
|---|---|---|---|
| 0 | 0 | 1 | Unguided |
| > 0 | 0 | 2 | Standard text CFG |
| 0 | > 0 | 2 | History-axis guidance only |
| > 0 | > 0 | 3 | Both axes |

The degenerate case that matters most is `(w_text = W, w_hist = 0)`, which collapses to exactly the
text-CFG formula used by the non-diffusion-forcing reference pipelines. That collapse is what makes
latent-level parity testing against a reference implementation possible at all.

Branches are evaluated sequentially rather than batched along the batch dimension. Three sequential
passes cost three times the wall clock at constant memory, whereas batching costs three times the
activation memory; at production resolutions (a 5B-parameter model at 1280x704) the memory budget is
the binding constraint even on an MI300X, so sequential wins.

### 4.2 Three correctness invariants

The implementation in `holocron/holocron/diffusion_forcing/additive_cfg.py` is written in explicit form — compute each branch, cache the
unconditional prediction, then build the weighted sum — rather than accumulating in place. Three
things go wrong if you write it the natural way:

**Cache the unconditional prediction.** Both additive terms are differences against `eps_uncond`.
The incremental form `eps += w * (branch - eps)` aliases the second term to the *already modified*
`eps`, double-counting the first term's contribution. Explicit composition against a cached
`eps_uncond` sidesteps this.

**The history branch must see clean inputs.** The history-axis term contrasts *real history* against
*renoised history* with text held at null. Reusing the renoised latent for `eps_hist` would give
both operands the same history, collapsing the term to zero and silently disabling the axis while
still paying for the forward pass. The implementation passes the original `(z, k)` to that branch
explicitly.

**Share the renoising noise across the text and unconditional branches.** Those two branches must
differ *only* in text, so they receive the same corrupted history from a single renoise call.

### 4.3 The renoise gate

`HistoryRenoiser` is invoked only when `w_hist > 0`.

This one-line condition is the fix for the collapse described in section 1, and it is worth stating
why. A gate of `w_text > 0 or w_hist > 0` looks equivalent — after all, if `w_hist = 0` the history
term contributes nothing. But it is not equivalent, because the *anchor* changes: with the broader
gate, `eps_uncond` and `eps_text` are both evaluated on a renoised, out-of-distribution input, so
text-only guidance is computed as a difference between two garbage predictions. Narrowing the gate
restores the property that at `history_cfg_scale = 0` the loop is doing plain text CFG on clean
inputs, identical to the reference pipeline.

`HistoryRenoiser` also returns its inputs untouched when the context mask is empty, so a pure
text-to-video run with zero context frames never invokes `q_sample` at all.

### 4.4 Renoiser modes

| Mode | Context slot treatment |
|---|---|
| `vanilla` | Set the slot's level to `T - 1` (full noise), then `q_sample` |
| `fractional` | Set the slot's level to a configured intermediate level (default 500), then `q_sample` |
| `temporal` | Per-segment renoising driven by a segment configuration |

Only `vanilla` is exercised end to end. `fractional` and `temporal` have unit tests and a stable API
but no end-to-end validation, and `temporal` currently behaves like `vanilla`. They are documented
here as API surface, not as validated features.

---

## 5. Primitive 3: the vectorized UniPC solver

A scalar multistep solver cannot integrate a staircase schedule, because it holds one sigma per
step. Rather than fall back to per-frame Euler — which is what forced the two-path split in the
first place — the solver itself is generalized to a per-frame sigma trajectory.

### 5.1 State generalization

`FlowUniPCMultistepSchedulerVectorized` generalizes the scalar scheduler as follows:

| Scalar state | Vectorized state | Purpose |
|---|---|---|
| `sigmas: [S+1]` | `sigmas: [S+1, T_lat]` | Per-frame sigma trajectory |
| — | `is_done: [S+1, T_lat]` bool | Mirrors the schedule's clean-sentinel mask |
| `lower_order_nums: int` | retained, plus `step_count: [T_lat]` | Global multistep warmup, plus per-frame warmup |
| `model_outputs: list[Tensor]` | unchanged, full `[B, C, T_lat, H, W]` | Multistep ring buffer |
| `step_index: int` | unchanged | All frames share the global outer step |

Sigmas are computed in float64 and stored as float32. The flow-shift warp
`shifted = shift * raw / (1 + (shift - 1) * raw)` is applied element-wise, so each frame walks its
own warped curve with no special-casing per stagger value. The raw sigma denominator is `T`, not
`T - 1`, which is what makes the maximum sigma `(T-1)/T ≈ 0.999` rather than `1.0` — matching the
scalar reference convention exactly. Getting that denominator wrong is an easy and very quiet bug.

### 5.2 Three classes of frame

At every step each frame is classified by

```
active = (sigma_from > eps) & (sigma_from < 1 - eps) & (sigma_from != sigma_to)
```

- **Active.** The frame is denoising. The full predictor-corrector update applies.
- **Done.** `sigma_from == sigma_to == 0`. The latent slot is written back unchanged via
  `torch.where`.
- **Not started.** `sigma_from == sigma_to >= 1 - eps`. Held at its current value, same as done.

The distinction between "done" and "not started" matters for interpretation but not for arithmetic:
both are inactive and both are held.

### 5.3 Per-frame multistep warmup

A multistep solver cannot use its order-2 correction on a frame's first step, because there is no
previous prediction for that frame. In the scalar case this is a single global counter. In the
pyramid case, frames enter the schedule at different steps, so the warmup must be per frame:
`step_count[f]` counts how many non-trivial transitions frame `f` has taken, and both the predictor's
order-2 correction and the corrector are gated on `(step_count >= 1) & active`. A frame taking its
first non-trivial step receives the order-1 update only, then joins the global order on subsequent
steps.

This is what lets the multistep ring buffer be updated in full every step without per-frame
validity tracking. Inactive slots in the buffer may hold stale predictions, but the gating
guarantees an active frame never reads them.

### 5.4 Numerical hygiene

Two helpers keep intermediates finite on inactive frames, where sigma sits exactly at 0 or 1:

- `_safe_log_alpha_sigma` clamps both `sigma` and `1 - sigma` into `[eps, 1 - eps]` before taking
  logarithms.
- `_safe_div` floors near-zero divisors to `±eps`, preserving sign, for the `rk` ratio.

Neither clamp ever fires on an active frame — active sigmas are bounded away from the endpoints by
construction — and the active mask discards inactive results before they reach the latent. The
clamps exist so that a `NaN` on an inactive frame cannot propagate through a later broadcast.

The order-2 corrector solves its 2x2 system in closed form
(`rhos_c[0] = (b0 - b1) / (1 - rk)`, `rhos_c[1] = (b1 - rk * b0) / (1 - rk)`) rather than calling a
linear solver per frame. At column-uniform settings this produces the same coefficients the scalar
implementation obtains from `torch.linalg.solve`.

### 5.5 Reduction to the scalar solver

The load-bearing invariant is that a column-uniform schedule must reduce the vectorized solver to
the scalar one. When every column is equal:

- All per-frame intermediates (`sigma_from`, `sigma_to`, `lambda`, `h`, `B_h`, `rk`, `rhos_c`) are
  constant along the temporal axis.
- The active mask is true everywhere, with no done or not-started frames.
- `step_count` advances uniformly, so the per-frame warmup fires simultaneously for all frames,
  matching the scalar warmup.
- The predictor and corrector formulas are the per-frame broadcast of the scalar formulas.

This is enforced by a regression test rather than by inspection
(`tests/holocron/test_unipc_vectorized.py`), including a case that pins the continuous-sigma path to
the scalar reference at `1e-4`. Only orders 1 and 2 are implemented; higher orders raise
`NotImplementedError` rather than silently degrading.

---

## 6. The unified denoise loop

### 6.1 Structure

```python
def _run_denoise_unified(noise, cond_latent, text_real, text_null,
                         sampling_steps, text_cfg_scale, history_cfg_scale,
                         history_renoising_mode, stagger, sample_solver,
                         shift, context_frames, ...):
    sched = generate_scheduling_matrix(
        n_frames=T_lat, sampling_steps=sampling_steps, timesteps=T,
        context_frames=context_frames, stagger=stagger, float_sigma=True,
    )

    scheduler = FlowUniPCMultistepSchedulerVectorized(...)
    scheduler.set_timesteps_vectorized(sched, device=dit_dev, shift=shift)
    t_per_frame = scheduler.sigmas * T            # [S+1, T_lat] model-facing timesteps

    cfg      = AdditiveCFG(w_text=text_cfg_scale, w_hist=history_cfg_scale)
    renoiser = HistoryRenoiser(mode=history_renoising_mode, timesteps=T)

    z = noise.unsqueeze(0)
    if context_frames > 0:
        z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)
    context_mask = build_context_mask(T_lat, context_frames)

    for s in range(sampling_steps):
        eps = cfg(forward_fn, z=z, k=t_per_frame[s].unsqueeze(0),
                  text_real=text_real, text_null=text_null,
                  renoiser=renoiser, context_mask=context_mask,
                  q_sample=adapter.q_sample)
        z = scheduler.step(eps, s, z).prev_sample
        if context_frames > 0:
            z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)
    return z.squeeze(0)
```

Three details in that skeleton are easy to get wrong.

**The model receives timesteps, not schedule levels.** The schedule carries raw sigmas; the DiT was
trained on timestep values. The conversion is `t = shifted_sigma * T`, taken from the solver's own
warped trajectory *after* `set_timesteps_vectorized` has applied the flow shift. Passing raw levels
instead puts the model's time embedding several units off per step, which the embedding then
amplifies.

**Text embeddings are passed at their native lengths.** Because the branches are evaluated
sequentially, there is no reason to pad the conditional and unconditional embeddings to a common
length — and padding them puts zero-vector tokens into the cross-attention input, which the model
attends to. Each branch passes its own embedding at its own length; the DiT applies whatever padding
it requires on its own.

**Context slots are re-clamped after every step.** The solver holds inactive frames rather than
updating them, but the guidance composition and the renoiser both operate on the full latent, so the
clean context is written back explicitly at the end of each step. This makes the invariant "context
slots equal the conditioning latent, always" true by construction rather than by argument.

### 6.2 Per-step dataflow

```mermaid
sequenceDiagram
    participant L as "Denoise loop"
    participant C as "AdditiveCFG"
    participant R as "HistoryRenoiser"
    participant A as "DiT adapter"
    participant S as "Vectorized UniPC"

    L->>C: "z, k = sigmas[s] * T, text_real, text_null"
    alt "w_hist > 0"
        C->>R: "renoise(z, context_mask, k, q_sample)"
        R-->>C: "z_renoised, k_renoised"
    end
    C->>A: "forward(z_renoised, k_renoised, text_null)"
    A-->>C: eps_uncond
    opt "w_text > 0"
        C->>A: "forward(z_renoised, k_renoised, text_real)"
        A-->>C: eps_text
    end
    opt "w_hist > 0"
        C->>A: "forward(z, k, text_null)"
        A-->>C: eps_hist
    end
    C-->>L: "eps composed"
    L->>S: "step(eps, s, z)"
    S-->>L: "z_next"
    L->>L: "re-clamp context slots"
```

### 6.3 Streaming

Streaming reuses the loop verbatim. `stream_generate` calls `_run_denoise_unified` once per window
and, between windows, sets the next window's conditioning latent from the tail of the previous
window's result. The inner loop has no streaming awareness whatsoever — no window index, no overlap
handling, no boundary logic. Everything sliding-window lives in the outer function.

This is the strongest structural argument for the unification. Under the two-path design, streaming
was a third variant with its own renoising behaviour; under the unified design it is a loop around
an unmodified single-window call.

---

## 7. The DiT adapter contract

The primitives never touch a model. A pipeline supplies an **adapter** exposing four things:

| Member | Signature | Purpose |
|---|---|---|
| `forward` | `(z, k, text_embeds) -> eps` | Velocity prediction with per-frame noise levels |
| `q_sample` | `(z0, k, noise=None) -> z_noised` | Forward diffusion at per-frame sigma, used by the renoiser |
| `timesteps` | `int` | Training timestep count `T` |
| `num_train_timesteps` | `int` | Same quantity as the solver sees |

`z` is `[B, C, T_lat, H, W]` and `k` is `[B, T_lat]` in both cases. What differs between models is
how `k` reaches the transformer's modulation path, and this is the single most model-specific part
of a port.

**Per-frame conditioning by backbone subclass.** The text-to-video model's stock backbone accepts a
scalar timestep `[B]` only. The adapter in `yoda/models/wan21/dit_adapter.py` therefore drives a
backbone subclass (`yoda/models/wan21/dit_backbone_df.py`) that accepts `[B, T_lat]` and performs
the expansion to the token grid itself. The adapter passes `k` straight through.

**Per-token conditioning natively.** The unified text-and-image model's transformer already
modulates per token, so no subclass is needed. Instead `yoda/models/wan22/dit_adapter.py` expands
`[B, T_lat]` to `[B, seq_len]` itself: map the clean sentinel to zero, broadcast each frame's value
across its spatial extent, stride by the patch size to land on the token grid, flatten, then
right-pad with the last column's value to the padded sequence length.

Two smaller conventions are worth pinning down when porting:

- **Clean sentinel handling.** Negative entries mean "this frame is clean" and must map to a
  timestep of 0 at the model input, matching how the reference pipeline zeroes conditioning
  positions. Keep the sentinel intact all the way to the adapter rather than clamping it early —
  the adapter is the correct place to interpret it.
- **Integer timestep dtype.** The scalar reference solver stores timesteps as int64, truncating the
  warped float value. A model trained on integer timesteps is mildly out of distribution when fed
  `999.7998` instead of `999.0`. The text-to-video pipeline therefore truncates
  `sigmas * T` to integer before the adapter call. This single-element difference was measurable in
  end-to-end latent comparison, which is a good illustration of how little it takes to move a
  diffusion trajectory.

---

## 8. Where the primitives live, and why

The three primitives and the solver live in `holocron`, the repository's model-agnostic library,
rather than in `yoda`, the diffusion-forcing application package:

```
holocron/holocron/
├── diffusion_forcing/
│   ├── scheduling.py         # generate_scheduling_matrix
│   ├── additive_cfg.py       # AdditiveCFG
│   └── history_renoiser.py   # HistoryRenoiser
└── solvers/
    └── fm_solvers_unipc_vectorized.py
```

`yoda/models/__init__.py` re-exports all three, so `from yoda.models import AdditiveCFG` continues
to work; the canonical import is `from holocron.diffusion_forcing import ...`.

The reasoning, in short: none of the four modules mentions a model. The scheduling matrix is
arithmetic over integers and sigmas. The guidance composition is three calls to an opaque callable
and a weighted sum. The renoiser is parameterized by a caller-supplied `q_sample`. The solver is a
flow-matching integrator, and its siblings already live in `holocron/solvers/`. Placing them beside
model-specific pipeline code would make them look like implementation details of one pipeline, which
is precisely the misreading that produced the two-path problem in the first place.

The counter-argument — that this widens a neural-network building-block library to also carry an
inference paradigm — is real, and the decision was deliberately deferred until there were two
independent consumers rather than made up front. The full option analysis, including the two
alternatives that were rejected, is in
[the audit document, section on primitive placement](diffusion_forcing_unification_audit.md#7-where-do-the-shared-primitives-belong).

---

## 9. Configuration surface

The loop exposes four orthogonal knobs plus two solver settings:

| Key | Type | Meaning |
|---|---|---|
| `stagger` | float in `[0, 1]` | `0` column-uniform, `1` full pyramid, fractional interpolates |
| `text_cfg_scale` | float | Weight on the text axis; `0` skips the text branch |
| `history_cfg_scale` | float | Weight on the history axis; `0` skips the branch *and* the renoise |
| `history_renoising_mode` | `vanilla` \| `fractional` \| `temporal` | Context-slot corruption strategy |
| `sample_solver` | `unipc` \| `dpm++` | Integrator; `dpm++` is scalar and rejected at `stagger > 0` |
| `shift` | float | Flow-shift warp strength, broadcast per frame |

If you are migrating from a two-mode design, the mapping is mechanical. A `full_sequence` mode
becomes `stagger: 0.0` and an `autoregressive` mode becomes `stagger: 1.0`. A guidance scale that
previously meant "text CFG in one path" becomes `text_cfg_scale`. A history-guidance selector of
`none` becomes `history_cfg_scale: 0.0`, and a `vanilla` selector with a scale becomes that scale on
`history_cfg_scale` plus `history_renoising_mode: vanilla`.

The important property of the new surface is that the knobs are independent. Under the old
vocabulary, choosing a scheduling mode also chose an integrator and a guidance formula; a user who
wanted pyramid scheduling with plain text CFG could not express it. Every combination is now
reachable, and combinations that genuinely cannot work — a scalar solver on a staggered schedule —
raise rather than silently falling back.

---

## 10. Known limitations

**History-axis guidance needs matching training.** The architecture supports `history_cfg_scale > 0`
natively, but a model fine-tuned without history-dropout augmentation has never seen a renoised
conditioning slot, so the `eps_uncond` and `eps_text` branches are out of distribution the moment
the axis is enabled. Adapters trained with the baseline diffusion-forcing recipe should run at
`history_cfg_scale = 0.0`. Unlocking the axis requires a training recipe that randomly corrupts or
drops the conditioning frame, so the renoised distribution is in-distribution at inference time.

**`fractional` and `temporal` renoising are unvalidated.** Unit-tested, stable API, no end-to-end
evidence.

**The scalar `dpm++` solver is soft-deprecated.** Retained as an escape hatch at `stagger = 0` only.
The vectorized solver is the recommended default everywhere.

**End-to-end parity against a non-diffusion-forcing reference is bounded by the adapter, not the
primitives.** At column-uniform settings the primitives match a scalar reference to `1e-4`, but a
full pipeline comparison on real weights drifts further, because the diffusion-forcing adapter's
per-frame timestep embedding path is architecturally different from the reference model's scalar
path. Measured values and the reasoning are in the
[audit document](diffusion_forcing_unification_audit.md#10-what-the-gates-measured-after-the-rewrite).

---

## 11. Porting to a new model

The primitives are model-agnostic; a port is essentially "write an adapter, then prove the reduction".

1. **Write the adapter.** Implement `forward(z, k, text_embeds)` and `q_sample(z0, k, noise=None)`
   with `k` shaped `[B, T_lat]`. Decide where per-frame conditioning enters the transformer: if the
   backbone already modulates per token, expand inside the adapter; if it takes a scalar timestep,
   subclass the backbone. Map the negative sentinel to timestep 0.
2. **Check the timestep convention.** Determine whether the reference implementation feeds integer
   or float timesteps and match it, including any truncation.
3. **Build the loop from the skeleton in section 6.1.** Do not add a second loop for the
   autoregressive case — that is the entire point.
4. **Prove the reduction first.** Before touching staggered schedules, verify that
   `(stagger=0, history_cfg_scale=0, sample_solver=unipc)` reproduces the model's ordinary
   text-CFG generation. If it does not, nothing built on top will be interpretable.
5. **Then walk up the stagger axis.** Column-uniform, then single-window pyramid, then multi-window
   streaming. Each stage exercises a code path the previous one did not: pyramid first exercises the
   per-frame warmup and the inactive-frame masking; streaming first exercises the window handoff.
6. **Expect base-checkpoint collapse at stagger > 0.** Heterogeneous per-frame noise is out of
   distribution for a model that has not been fine-tuned for it. That is a training gap, not an
   inference bug — but only conclude that after step 4 passes, or you will be debugging two problems
   at once.

The staged validation methodology, including what each gate proves and what a failure at each stage
implicates, is in the [audit document](diffusion_forcing_unification_audit.md).

---

## Reference

**Primitives**

- `holocron/holocron/diffusion_forcing/scheduling.py` — `generate_scheduling_matrix`
- `holocron/holocron/diffusion_forcing/additive_cfg.py` — `AdditiveCFG`
- `holocron/holocron/diffusion_forcing/history_renoiser.py` — `HistoryRenoiser`
- `holocron/holocron/solvers/fm_solvers_unipc_vectorized.py` — `FlowUniPCMultistepSchedulerVectorized`
- `holocron/holocron/solvers/fm_solvers_unipc.py` — the scalar reference solver

**Consumers**

- `yoda/models/wan21/pipeline.py` — text-to-video pipeline
- `yoda/models/wan21/dit_adapter.py`, `yoda/models/wan21/dit_backbone_df.py` — per-frame backbone subclass
- `yoda/models/wan22/pipeline.py` — unified text-and-image-to-video pipeline
- `yoda/models/wan22/dit_adapter.py` — per-token expansion adapter

**Tests**

- `tests/holocron/test_stagger_schedule.py` — schedule shape, monotonicity, trajectory membership, edge cases
- `tests/holocron/test_additive_cfg.py` — forward-pass counts, branch input distributions, composition algebra
- `tests/holocron/test_history_renoiser.py` — mode behaviour, empty-mask no-op
- `tests/holocron/test_unipc_vectorized.py` — reduction to the scalar solver, including the `1e-4` continuous-sigma case
- `tests/yoda/test_pipeline_wan21_unified.py`, `tests/yoda/test_pipeline_wan22_unified.py` — loop-level integration on small shapes
