---
name: diffusion-forcing-architecture
description: >-
  Mental model + math + primitive contracts for adding diffusion-forcing
  (DF) inference to any DiT-based video diffusion pipeline. Use when
  designing a DF integration for a new model, reviewing a DF design,
  drawing dataflow diagrams, or onboarding to the unified
  (stagger / additive-CFG / vector-UniPC) architecture. Read before
  invoking diffusion-forcing-inference or diffusion-forcing-training.
---

# Diffusion-Forcing Inference: Architecture and Primitives

## What this skill is for

Diffusion forcing (DF) is a sampling-time augmentation of a standard
diffusion-transformer (DiT) pipeline. It does **not** change the model
architecture or the training objective by itself; it changes:

1. **Which noise level each frame sees at each sampling step** (the
   "schedule" axis).
2. **How classifier-free guidance composes contributions from the
   text axis and the history axis** (the "CFG" axis).
3. **How the integrator advances a latent whose per-frame sigmas are
   no longer column-uniform** (the "integrator" axis).

This skill is the design reference for those three changes plus the
"adapter" contract the underlying DiT must satisfy. After reading it
you should be able to:

- Name the four primitives, their interfaces, and their reduction
  invariants.
- Draw the dataflow for a DF inference step.
- Decide what knobs to expose in the public `generate()` API.
- Recognize whether a candidate DiT can support DF as-is or needs an
  adapter wrapper.

The companion skills `diffusion-forcing-inference`,
`diffusion-forcing-training`, and `diffusion-forcing-validation`
operationalize this design.

## The four primitives

```mermaid
flowchart TB
  subgraph denoise_step [One denoise step]
    sched["1. generate_scheduling_matrix(stagger)"]
    renoiser["2. HistoryRenoiser (vanilla / fractional / temporal)"]
    cfg["3. AdditiveCFG composer"]
    integrator["4. FlowUniPCMultistepSchedulerVectorized"]
    adapter["DiT adapter (model-specific)"]
    dit["DiT backbone (frozen)"]

    sched --> integrator
    cfg -->|"forward_fn (1-3 calls/step)"| adapter
    cfg -->|"renoise (only when w_hist > 0)"| renoiser
    renoiser -->|"q_sample"| adapter
    adapter --> dit
    integrator -->|"step() per global s"| cfg
  end
```

| Primitive | Role | State |
|---|---|---|
| **Schedule** | Build `[S+1, T_lat]` per-frame noise-level matrix from a single `stagger ∈ [0, 1]` knob. Reduces to column-uniform at `stagger=0`, full pyramid at `stagger=1`. | Stateless function. |
| **HistoryRenoiser** | Corrupt the context/history slot of a latent so CFG can isolate the history-axis contribution. Three modes for *how* to corrupt: `vanilla` (max noise), `fractional` (intermediate level), `temporal` (per-segment). | Stateless, constructed once per pipeline. |
| **AdditiveCFG** | Compose 1-3 forward passes into `ε = ε_uncond + w_text·(ε_text - ε_uncond) + w_hist·(ε_hist - ε_uncond)`. Lazy: skip a forward when its weight is 0. | Stateless, constructed once per pipeline. |
| **Vector UniPC** | Per-frame multistep flow-matching integrator. Sigmas are `[S+1, T_lat]`; per-frame `step_count` enables `lower_order_initial` for staggered schedules. | Stateful within one `generate()` call. |

Plus one model-specific component:

| Adapter | Wraps the DiT to expose `forward(z, k, text_embeds)`, `q_sample(z, k, noise=None)`, `num_train_timesteps`, `patch_size`. | Stateless wrapper. |

## Mathematical formulation

### Stagger schedule

Let `T` = total diffusion timesteps (typically 1000), `S` = number of
sampling steps, `n_frames` = number of latent frames,
`context_frames` = number of leading clean ("held") frames. Let
`n_gen = n_frames - context_frames`.

The shared per-step noise-level vector is

```
levels = round(linspace(T-1, -1, S+1))    ∈ ℤ^{S+1}
```

with `levels[0] = T-1` (pure noise), `levels[S] = -1` (clean
sentinel).

For a generation-frame index `f ∈ [0, n_gen)` and a *full-matrix*
row `r`, define the per-frame **delay**

```
delay(f) = round(stagger · f)       with stagger ∈ [0, 1]
```

and the per-frame trajectory

```
                 levels[r - delay(f)]   if delay(f) ≤ r ≤ delay(f) + S
full(r, f) =    T - 1                  if r < delay(f)
                -1                     if r > delay(f) + S
```

The schedule is `full` evaluated on rows
`r = round(linspace(0, total_rows, S+1))` where
`total_rows = S + max_f delay(f)`. The `context_frames` columns are
prepended as all-`-1`.

Two extremes:

- **`stagger = 0`**: `delay(f) = 0` for all f → column-uniform schedule
  (all gen frames share the same noise level at each step). Recovers
  the "full_sequence" / standard video diffusion behavior.
- **`stagger = 1`**: `delay(f) = f` → full pyramid (each frame's
  trajectory delayed by f rows; earlier frames finish first).
  Recovers the DFoT autoregressive pyramid behavior.
- **`stagger ∈ (0, 1)`**: linearly interpolated delays. Useful for
  characterizing how much OOD heterogeneous noise the model
  tolerates without fine-tuning.

### Additive multi-axis CFG

```
ε = ε_uncond
    + w_text · (ε_text - ε_uncond)
    + w_hist · (ε_hist - ε_uncond)
```

where:

| Branch | Inputs |
|---|---|
| `ε_uncond` | `forward(z, k, text=null, history=renoised)` |
| `ε_text`   | `forward(z, k, text=real, history=renoised)` |
| `ε_hist`   | `forward(z, k, text=null, history=clean)` |

Two non-negotiable correctness invariants:

1. **Renoise gate**: only renoise when `w_hist > 0`. When the history
   axis is inactive, `ε_uncond` and `ε_text` use the **clean** input
   distribution (which the base DiT is trained on). Otherwise both
   branches see OOD-renoised inputs and the model produces garbage.
2. **`ε_hist` uses clean z and k**: the history-axis term contrasts
   `(real history, null text)` against `(renoised history, null
   text)`. If you reuse the renoised inputs for `ε_hist`, the term
   collapses to zero (no signal on the history axis).

Lazy evaluation skips forward passes whose weight is 0:

| `w_text` | `w_hist` | Forward passes / step | Equivalent to |
|---|---|---|---|
| 0 | 0 | 1 | No guidance |
| > 0 | 0 | 2 | Plain text-CFG (matches standard inference) |
| 0 | > 0 | 2 | History-axis-only |
| > 0 | > 0 | 3 | Full additive composition |

### HistoryRenoiser modes

The renoiser writes a new `from_k` for context slots, then calls the
adapter's `q_sample` to corrupt the latent there:

| Mode | Context slot `from_k` | Use case |
|---|---|---|
| `vanilla` | `T - 1` (pure noise) | DFoT default; the most aggressive contrast |
| `fractional` | `freq_noise_level` (default 500) | Softer contrast; reduces OOD shock |
| `temporal` | Per-segment levels per `temporal_segments` config | Multi-keyframe / pyramid-mixed |

Only `vanilla` is end-to-end validated in obiwan today; `fractional`
and `temporal` ship as API-complete primitives for future
experimentation.

### Vector UniPC: reduction to scalar

A `[S+1, T_lat]` sigma matrix replaces the scalar `[S+1]` vector. Each
frame walks its own trajectory; the per-frame `step_count` tracks how
many non-trivial steps each frame has taken (enables per-frame
`lower_order_initial` when staggered).

Three frame classes at every step:

```
active_mask = (sigma_from > eps) & (sigma_from < 1 - eps) & (sigma_from != sigma_to)
```

- **Active**: full UniPC update (predictor + optional corrector).
- **Done** (`sigma_from == sigma_to == 0`): zero delta; held at current
  value.
- **Not started** (`sigma_from == sigma_to ≈ 1`): zero delta; held at
  pure noise.

**Reduction invariant**: at column-uniform sigmas (stagger=0), the
algorithm degenerates to the scalar UniPC math broadcast across the
temporal axis. Per-step `rhos_c`, `lambda`, `h`, `B_h` collapse to
constants; the predictor / corrector formulas are bit-identical to
scalar UniPC. The only numerical drift comes from the integer-level
vs float-linspace sigma mapping (~1e-3 raw sigma diff per step,
compounding to ~5 latent atol over 50 steps). See section "Known
parity ceilings" below.

### flow_shift broadcast

Both scalar and vector UniPC support the SD3/SVD shift trick:

```
shifted_sigma = shift * raw_sigma / (1 + (shift - 1) * raw_sigma)
```

For vector UniPC the shift is broadcast element-wise across the
temporal axis — each frame walks its own shifted sigma trajectory.
`shift = 5.0` is the WAN default; biases more sampling steps toward
high sigma so the model resolves global structure first.

## DiT adapter contract

To DF-enable a DiT backbone, the adapter must expose **four things**:

```python
class DFAdapter:
    @property
    def device(self) -> torch.device: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def num_train_timesteps(self) -> int:        # typically 1000
        ...

    @property
    def patch_size(self) -> Tuple[int, int, int]:  # (pt, ph, pw); pt=1 in WAN2.x
        ...

    def forward(
        self,
        z: Union[Tensor, List[Tensor]],            # [B, C, T_lat, H, W] or list
        k: Tensor,                                  # [B, T_lat] per-frame noise level OR
                                                    # [B, seq_len] per-token (model-dependent)
        text_embeds: Union[Tensor, List[Tensor]],   # [B, L, D] T5/CLIP/etc
    ) -> Union[Tensor, List[Tensor]]:               # velocity prediction, same shape as z
        ...

    def q_sample(
        self,
        z0: Tensor,                                 # [B, C, T_lat, H, W] clean latent
        k: Tensor,                                  # [B, T_lat] per-frame noise level
        noise: Optional[Tensor] = None,             # optional pre-sampled noise
    ) -> Tensor:                                    # noisy z at level k
        ...
```

The adapter is responsible for **mapping per-frame `k` to whatever
timestep representation the underlying DiT consumes**. Two common
patterns:

### Pattern A: per-frame `k`, backbone does internal expansion

The backbone accepts `t: [B]` or `t: [B, T_lat]` and does its own
per-token spatial broadcast (e.g. via a positional embedding + sigma
modulation per latent frame).

- The adapter passes the per-frame `k` tensor `[B, T_lat]` directly
  to the backbone.
- The backbone does the expansion via its time-embedding layer.
- The DF backbone may be a *subclass* of the stock backbone that
  reimplements `forward()` to accept the per-frame `t`.

**Example**: Wan2.1 yoda uses `WanDiTBackboneDF` (subclass of
`WanDiTBackbone`) wrapped in `WanDiTDiffusionForcingAdapter`. The
stock `WanDiTBackbone` only accepts scalar `t: [B]`; the subclass
generalizes to `t: [B, T_lat]`.

See: [`yoda/models/wan21/dit_adapter.py`](../../../yoda/models/wan21/dit_adapter.py),
[`yoda/models/wan21/dit_backbone_df.py`](../../../yoda/models/wan21/dit_backbone_df.py).

### Pattern B: per-token `k`, native model support

The backbone natively accepts per-token timesteps
`t: [B, seq_len]`. The adapter computes the per-token tensor from
the per-frame `k` via spatial stride:

```
k_strided = k_grid[:, ::pt, ::ph, ::pw]   # [B, T_tok, H_tok, W_tok]
timestep = k_strided.reshape(B, -1)        # [B, seq_len]
```

No backbone subclass needed. Pure adapter logic.

**Example**: Wan2.2 yoda uses `Wan22TI2VDFAdapter` over a stock
`Wan22DiTModel`. The Wan2.2 DiT already applies per-token modulation
via `time_projection.unflatten(2, (6, dim))`.

See: [`yoda/models/wan22/dit_adapter.py`](../../../yoda/models/wan22/dit_adapter.py).

### Choosing a pattern for a new model

| Question | If yes → Pattern |
|---|---|
| Does the stock backbone accept `t: [B, T_lat]` or `t: [B, seq_len]` natively? | B (adapter-only) |
| Does it only accept scalar `t: [B]`? | A (subclass + adapter) |
| Are the model weights frozen but the time embedding is a trivial layer? | A (subclass is cheap) |
| Is the backbone deeply integrated with the time signal across blocks? | Check carefully; Pattern A may need more surgical changes |

## The unified denoise loop

```python
def _run_denoise_unified(
    noise, cond_latent, context_cond, context_null,
    sampling_steps, text_cfg_scale, history_cfg_scale,
    history_renoising_mode, stagger,
    sample_solver, shift,
    seed_g, offload_model, context_frames,
):
    # 1. Build per-frame schedule
    schedule = generate_scheduling_matrix(
        n_frames=T_lat, sampling_steps=sampling_steps,
        timesteps=adapter.num_train_timesteps,
        context_frames=context_frames, stagger=stagger,
    )

    # 2. Initialize vector UniPC with the schedule + flow_shift
    scheduler = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=adapter.num_train_timesteps, solver_order=2,
    )
    scheduler.set_timesteps_vectorized(schedule, shift=shift)

    # 3. Pre-compute per-frame TIMESTEP tensor for the DiT
    #    (CRITICAL: t = shifted_sigma * T, NOT raw level. See gotcha 1.)
    t_per_frame_full = scheduler.sigmas * adapter.num_train_timesteps  # [S+1, T_lat]

    # 4. Build composer + renoiser
    cfg = AdditiveCFG(w_text=text_cfg_scale, w_hist=history_cfg_scale)
    renoiser = HistoryRenoiser(mode=history_renoising_mode,
                               timesteps=adapter.num_train_timesteps)

    # 5. Initial latent: clean cond at context slots, noise elsewhere
    z = init_latent_with_clean_context_slot(noise, cond_latent, context_frames)

    # 6. Per-step loop
    for s in range(sampling_steps):
        t_per_frame = t_per_frame_full[s].unsqueeze(0)   # [1, T_lat]
        eps = cfg(
            forward_fn=adapter.forward,
            z=z, k=t_per_frame,
            text_real=context_cond, text_null=context_null,
            renoiser=renoiser, context_mask=context_mask,
            q_sample=adapter.q_sample,
        )
        z = scheduler.step(eps, s, z).prev_sample
        z = reinject_clean_context_slot(z, cond_latent, context_frames)

    return z
```

Streaming (for clips longer than one window) is a thin outer loop
that calls `_run_denoise_unified` once per window with `cond_latent`
inherited from the previous window's last latent slot. See the
inference skill for the streaming pattern.

## Decision tree: what to expose in `generate()`

| Knob | Type | Default | When to expose |
|---|---|---|---|
| `stagger` | `float ∈ [0, 1]` | 0.0 (full_sequence) or 1.0 (pyramid) per use case | Always |
| `text_cfg_scale` | `float` | 5.0 | Always (replaces legacy `guide_scale`) |
| `history_cfg_scale` | `float` | 0.0 | Always; gate v1-LoRA support at 0.0 |
| `history_renoising_mode` | str enum | `"vanilla"` | Always (other modes are API-complete) |
| `sample_solver` | str enum | `"unipc"` | Optional; keep `"dpm++"` as escape hatch |
| `shift` (flow_shift) | `float` | 5.0 (WAN convention) | Always |
| `sampling_steps` | int | 50 | Always |
| `context_frames` | int | 0 (T2V) or 1 (I2V) per model | Always |
| `sliding_window` + `total_frames` + `window_frames` | bool, int, int | False, frame_num, frame_num | Whenever streaming is desired |

The legacy `scheduling_mode: "full_sequence" | "autoregressive"`
enum and the legacy `history_guidance: "none" | "vanilla" | ...`
enum should be retired. The unified knobs above subsume both.

## Known parity ceilings

When validating against a scalar-UniPC baseline at column-uniform
(`stagger=0, w_text=W, w_hist=0`), expect the following floor on
latent diff:

| Parameter | Value | Latent atol over the full denoise loop |
|---|---|---|
| T=1000, S=10, shift=5 | small smoke | ~3.7 |
| T=1000, S=50, shift=5 | production setting | ~5.0 |

Source: integer-level vs float-linspace sigma mapping. The
vector-UniPC schedule reads integer levels from the schedule matrix
(matching DFoT convention); scalar UniPC walks
`linspace(sigma_max, 0, S+1)` directly. Per-step raw sigma diff is
`s/(S*T)`, compounding through the time embedding and the integrator
to the values above. The algorithm itself is bit-equivalent; the
diff is a numerical artifact of integer scheduling. See
[`docs/design/float_sigma_parity.md`](../../../docs/design/float_sigma_parity.md)
for the full derivation.

If bit-exact parity is required, the fix is a float-typed schedule
(`generate_scheduling_matrix` returns float sigmas directly, and the
renoiser / q_sample accept floats). This is tracked as future work
under "vectorized UniPC drop-in replacement" in
[`TODO.md`](../../../TODO.md).

## Glossary

| Term | Meaning |
|---|---|
| **DF** | Diffusion forcing (Song et al., ICML 2025). Heterogeneous per-frame noise levels at inference. |
| **DFoT** | The DF Transformer reference implementation. The pyramid schedule comes from there. |
| **stagger** | The single knob controlling per-frame delay in the schedule matrix. |
| **HG** | History guidance. CFG on the "history present vs renoised" axis. |
| **w_text** / **w_hist** | Additive CFG weights for the text and history axes. |
| **`from_k`** | The integer noise level a frame is currently at. |
| **`q_sample(z, k, noise)`** | Forward diffusion: corrupt clean `z` to noise level `k`. |
| **context_frames** | Leading slots that are held clean (I2V image, or inherited streaming handoff). |
| **stream_generate** | Outer loop calling `_run_denoise_unified` once per window. |

## Reference implementation pointers

The obiwan repo is the canonical worked example. Both WAN2.1 (T2V,
text-only) and WAN2.2 (TI2V-5B, image+text) pipelines were unified
onto this architecture.

| Component | obiwan file |
|---|---|
| Schedule | [`holocron/holocron/diffusion_forcing/scheduling.py`](../../../holocron/holocron/diffusion_forcing/scheduling.py) |
| HistoryRenoiser | [`holocron/holocron/diffusion_forcing/history_renoiser.py`](../../../holocron/holocron/diffusion_forcing/history_renoiser.py) |
| AdditiveCFG | [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../../../holocron/holocron/diffusion_forcing/additive_cfg.py) |
| Vector UniPC | [`holocron/holocron/solvers/fm_solvers_unipc_vectorized.py`](../../../holocron/holocron/solvers/fm_solvers_unipc_vectorized.py) |
| Wan2.1 adapter (Pattern A) | [`yoda/models/wan21/dit_adapter.py`](../../../yoda/models/wan21/dit_adapter.py), [`yoda/models/wan21/dit_backbone_df.py`](../../../yoda/models/wan21/dit_backbone_df.py) |
| Wan2.2 adapter (Pattern B) | [`yoda/models/wan22/dit_adapter.py`](../../../yoda/models/wan22/dit_adapter.py) |
| Wan2.1 pipeline | [`yoda/models/wan21/pipeline.py`](../../../yoda/models/wan21/pipeline.py) |
| Wan2.2 pipeline | [`yoda/models/wan22/pipeline.py`](../../../yoda/models/wan22/pipeline.py) |
| Design doc | [`docs/design/diffusion_forcing_unification.md`](../../../docs/design/diffusion_forcing_unification.md) |
| Cross-model unification audit | [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md) |

The design rationale (locked decisions, decision log, rejected
alternatives) lives in the unification design doc. The audit captures
the cross-model unification pattern (how to apply the architecture to a
second pipeline with zero disruption to the first).

## Next steps

After internalizing this architecture:

- Building a new DF inference pipeline? → invoke
  `diffusion-forcing-inference`.
- Training a DF-aware LoRA or full fine-tune? → invoke
  `diffusion-forcing-training`.
- Validating a DF pipeline you have built? → invoke
  `diffusion-forcing-validation`.

## Quality checks

- [ ] You can name the four primitives, their stateful/stateless
      nature, and their reduction invariants.
- [ ] You can draw the dataflow for a step of the unified loop.
- [ ] You can decide whether a candidate DiT needs Pattern A
      (subclass + adapter) or Pattern B (adapter only) by inspecting
      its time-embedding layer.
- [ ] You know the two non-negotiable AdditiveCFG correctness
      invariants (renoise gate; `ε_hist` uses clean inputs).
- [ ] You know the known column-uniform parity ceiling (~5.0 latent
      atol) is a numerical artifact of integer scheduling, not an
      algorithmic mismatch.
