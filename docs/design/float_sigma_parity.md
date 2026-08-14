# Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity

## Summary

Diffusion-forcing (DF) inference needs a *per-frame* noise-level schedule, so it cannot use
the scalar sigma trajectory that an ordinary video-diffusion sampler builds. The DF
implementation therefore generates a `[S+1, T_lat]` schedule matrix — one noise level per
sampling step per latent frame — and feeds it to a vectorized UniPC solver. Originally that
matrix carried **integer** noise levels in `[0, T-1]`, which the solver mapped back to sigmas
via `sigma = level / T`.

That integer round trip discards the fractional part of the sigma grid, and the flow-shift
warp then amplifies the loss non-linearly at the low-sigma end of the trajectory. At
`T = 1000`, 10 sampling steps, and `flow_shift = 5.0`, the resulting timestep conditioning is
off by up to 2.30 out of 1000 on the final active steps, and the latents drift about 3.70 in
maximum absolute difference from the scalar reference pipeline over the full trajectory. A
parity gate that was meant to assert `1e-4` had to be relaxed to `5.0` to accommodate it.

The resolution is a `float_sigma` option on the schedule generator that emits continuous
float32 raw sigmas — bit-matching the scalar reference's `linspace` — plus a dtype dispatch in
the vectorized solver that recognizes a float schedule and skips the integer-to-sigma mapping.
The option defaults to off, so the legacy integer path and every test written against it are
untouched; the two DF pipelines opt in at their call sites. With it enabled, the vectorized
solver reproduces the scalar solver's trajectory to within `1e-4` at column-uniform noise
levels, which is verified by unit test.

Two things this fix does *not* do, both important to know before reading the parity gates:

- A second, independent drift source remains in the noise schedule used by the forward
  (noising) process, which uses the `k/(T-1)` convention where everything else uses `k/T`.
  It is dormant unless history guidance is active.
- End-to-end latent parity against the reference pipeline on real weights is bounded by a
  larger effect that has nothing to do with scheduling. See
  [`wan21_parity_drift_analysis.md`](wan21_parity_drift_analysis.md); the short version is
  per-node kernel reduction-order nondeterminism. The gate tolerances stay at 3.5
  (WAN2.1) and 5.0 (WAN2.2) for that reason, even though the scheduling primitives are now
  tight to `1e-4`.

---

## 1. Background: two solvers, one schedule

The reference (non-DF) pipelines use a scalar flow-matching UniPC solver,
`holocron/holocron/solvers/fm_solvers_unipc.py`, which derives its own sigma trajectory
from a step count. The DF pipelines cannot: each latent frame may be at a
different point along the trajectory at any given step, which is precisely what makes
autoregressive and streaming generation possible. So the DF stack splits the responsibility
in two:

| Component | File | Role |
|---|---|---|
| `generate_scheduling_matrix` | `holocron/holocron/diffusion_forcing/scheduling.py` | Produces the `[S+1, T_lat]` per-frame noise-level schedule. The `stagger` parameter selects column-uniform (`0.0`), full pyramid (`1.0`), or an interpolation. Clean/finished frames carry a `-1` sentinel. |
| `FlowUniPCMultistepSchedulerVectorized` | `holocron/holocron/solvers/fm_solvers_unipc_vectorized.py` | Installs that matrix as a per-frame sigma trajectory (`set_timesteps_vectorized`) and applies the UniPC predictor/corrector per frame (`step`). |

The DF pipelines, `yoda/models/wan21/pipeline.py` and `yoda/models/wan22/pipeline.py`, wire
the two together in `_run_denoise_unified` and derive the DiT's timestep conditioning from
the installed sigmas:

```python
t_per_frame_full = scheduler.sigmas * T_train   # [S+1, T_lat]
```

At `stagger = 0.0` the schedule is column-uniform, DF semantics degenerate to ordinary
diffusion, and the two solvers should agree. Any disagreement at that setting is a defect in
the schedule/solver plumbing, which makes it a clean parity target.

---

## 2. Drift source 1: integer quantization of the sigma grid

### 2.1 Where the information is lost

The default (legacy) branch of `generate_scheduling_matrix` builds the per-step levels as:

```python
per_step = torch.linspace(timesteps - 1, -1, sampling_steps + 1).round().long()
# T=1000, S=10 -> [999, 899, 799, 699, 599, 499, 399, 299, 199, 99, -1]
```

Every value is an integer, and `set_timesteps_vectorized` maps each back to a raw sigma:

```python
raw_k = schedule_matrix.clamp(min=0).to(dtype=torch.float64)
raw_sigma = raw_k / float(self.config.num_train_timesteps)
shifted = shift * raw_sigma / (1.0 + (shift - 1.0) * raw_sigma)
```

The scalar solver, by contrast, never leaves the continuous domain. Its `set_timesteps`
computes

```python
sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
```

with `sigma_max = (T-1)/T = 0.999` and `sigma_min = 0.0` (both derived at construction from
`sigmas = 1 - linspace(1, 1/T, T)[::-1]`), then appends a `0` tail because
`final_sigmas_type` is `"zero"`.

The two grids therefore differ by construction. The continuous grid steps by `0.0999`; the
integer grid, being `level / 1000` for levels spaced 100 apart, steps by exactly `0.1`. Both
start at `0.999` and end at `0`, so the discrepancy grows monotonically through the interior
of the trajectory:

| Step | Level | Continuous raw sigma | Integer-path raw sigma | Raw delta | Shifted (continuous) | Shifted (integer) | Timestep delta |
|---|---|---|---|---|---|---|---|
| 0 | 999 | 0.9990 | 0.9990 | 0 | 0.999800 | 0.999800 | 0.00 |
| 1 | 899 | 0.8991 | 0.8990 | 1e-4 | 0.978048 | 0.978024 | 0.02 |
| 2 | 799 | 0.7992 | 0.7990 | 2e-4 | 0.952154 | 0.952097 | 0.06 |
| 3 | 699 | 0.6993 | 0.6990 | 3e-4 | 0.920810 | 0.920706 | 0.10 |
| 4 | 599 | 0.5994 | 0.5990 | 4e-4 | 0.882093 | 0.881920 | 0.17 |
| 5 | 499 | 0.4995 | 0.4990 | 5e-4 | 0.833055 | 0.832777 | 0.28 |
| 6 | 399 | 0.3996 | 0.3990 | 6e-4 | 0.768935 | 0.768490 | 0.44 |
| 7 | 299 | 0.2997 | 0.2990 | 7e-4 | 0.681508 | 0.680783 | 0.72 |
| 8 | 199 | 0.1998 | 0.1990 | 8e-4 | 0.555247 | 0.554009 | 1.24 |
| 9 | 99 | 0.0999 | 0.0990 | 9e-4 | 0.356888 | 0.354585 | 2.30 |
| 10 | -1 | 0 (sentinel) | 0 (sentinel) | 0 | 0 | 0 | 0.00 |

(Values at `T = 1000`, `S = 10`, `shift = 5.0`. The last column is
`(shifted_continuous - shifted_integer) * T`, the error in the timestep value handed to the
DiT.)

### 2.2 Why the flow-shift warp makes it worse

The raw-sigma error is bounded by `9e-4`, which looks harmless. The warp

```
shifted = shift * raw / (1 + (shift - 1) * raw)
```

has derivative `shift / (1 + (shift-1) * raw)^2`, which at `shift = 5` equals 5 near `raw = 0`
and about `0.05` near `raw = 1`. So the warp *compresses* error at the high-noise end and
*expands* it by up to 5x at the low-noise end, exactly where the trajectory spends its final
steps. The result is that the maximum shifted-sigma error, `2.3e-3`, occurs at the last active
step, and the corresponding timestep error is `2.30` out of 1000 — roughly two full
integer timestep units of miscoloured conditioning at the step that determines the final image
structure.

That error enters the pipeline twice per step: once as the DiT's timestep conditioning
(`t_per_frame_full = scheduler.sigmas * T_train`), and once as the solver's own update
coefficients (`sigma_to / sigma_from`, the step size `h`, `alpha_t`, `B_h`). Over 10 steps,
with each step's DiT forward pass amplifying its input perturbation substantially, the
accumulated latent difference against the scalar reference measures about **3.70** in maximum
absolute value on real WAN2.2 weights.

---

## 3. Drift source 2: the `k/(T-1)` convention in the forward process

A second, structurally unrelated discrepancy lives in `yoda/models/diffusion.py`:

```python
class FlowNoiseSchedule(nn.Module):
    def __init__(self, timesteps: int = 1000):
        ...
        sigmas = torch.linspace(0, 1, timesteps)   # sigmas[k] = k / (T - 1)
        self.register_buffer("sigmas", sigmas)

    def get_sigma(self, k: Tensor) -> Tensor:
        k = torch.clamp(k.long(), 0, self.timesteps - 1)
        return self.sigmas[k]
```

`torch.linspace(0, 1, T)` yields `sigmas[k] = k / (T - 1)`, whereas both UniPC solvers and the
flow-matching formulation use `sigma = k / T`. At `T = 1000` the per-sigma discrepancy is
about `1e-3` — comparable to the entire post-warp error from drift source 1, but of a
different origin.

Two properties make this a lower priority than it first appears:

- `FlowNoiseSchedule` is consumed by `ForwardDiffusion.q_sample`, which is the *noising*
  operation. During DF inference `q_sample` is reached only through
  `HistoryRenoiser` (`holocron/holocron/diffusion_forcing/history_renoiser.py`), which
  corrupts context slots for history-axis guidance. When `history_cfg_scale = 0` the renoiser
  is skipped entirely, so at the column-uniform parity configuration this path never executes
  and contributes nothing to the measured drift.
- `get_sigma` performs a table lookup on `k.long()`, so it also truncates fractional noise
  levels. Under the float-sigma schedule the per-frame `k` values are continuous, which makes
  the lookup lossy in a second way.

There is also a sentinel-semantics wrinkle in the same area. The renoiser and the WAN2.2
Lightning module mark context slots as fully noisy with

```python
from_k_new[is_ctx] = self.timesteps - 1
```

Under the `k/T` convention that value corresponds to `sigma = 0.999`, not `1.0`. Converting
`FlowNoiseSchedule` to `k/T` without revisiting this sentinel would silently change what
"fully noisy" means for context slots, so the two changes have to be made together.

Fixing this pair — an analytic `sigma = k / T` that accepts float `k`, plus a coherent
"fully noisy" sentinel — is what unlocks tight parity at `history_cfg_scale > 0`. It is
deferred because no shipped configuration runs with history guidance enabled yet, so the fix
cannot be validated end to end.

---

## 4. Which drift reaches which gate

```mermaid
flowchart LR
    sched["generate_scheduling_matrix"]
    unipcV["FlowUniPCMultistepSchedulerVectorized"]
    cfg["AdditiveCFG"]
    adapter["WanDiTDiffusionForcingAdapter / Wan22TI2VDFAdapter"]
    renoiser["HistoryRenoiser"]
    qsample["ForwardDiffusion.q_sample"]
    flowNS["FlowNoiseSchedule.get_sigma"]

    sched -->|"schedule [S+1, T_lat]"| unipcV
    unipcV -->|"float sigmas [S+1, T_lat]"| cfg
    cfg -->|"k = sigma * T"| adapter
    cfg -->|"only when w_hist > 0"| renoiser
    renoiser -->|"q_sample(z, k)"| qsample
    qsample --> flowNS
```

Only the upper chain participates in the column-uniform parity gate. The lower chain
activates when history-axis guidance is switched on.

| Drift source | Component | Magnitude at the parity gate | When it applies |
|---|---|---|---|
| Integer sigma quantization | `generate_scheduling_matrix` (integer path) | approximately 3.70 | always, on the gated path |
| `k/(T-1)` versus `k/T` | `FlowNoiseSchedule.get_sigma` | approximately 0.1 | only when `history_cfg_scale > 0` |
| "Fully noisy" sentinel | `HistoryRenoiser.renoise` | below 0.01 | only when `history_cfg_scale > 0` |

---

## 5. The fix: an opt-in continuous-sigma schedule

### 5.1 Schedule generation

`generate_scheduling_matrix` gains a `float_sigma: bool = False` parameter. When enabled it
emits continuous raw sigmas instead of integer levels:

```python
sigma_max = (timesteps - 1) / float(timesteps)                 # 0.999 for T = 1000
per_step = torch.linspace(sigma_max, 0.0, sampling_steps + 1, dtype=torch.float32)
sentinel_value = -1.0
...
per_step[-1] = sentinel_value
```

This reproduces the scalar solver's grid exactly. The scalar solver builds
`np.linspace(sigma_max, sigma_min, S+1)[:-1]` and then appends a `0` tail, which is the same
`S+1`-length trajectory that `torch.linspace(sigma_max, 0.0, S+1)` produces directly.

The last line deserves explanation, because it looks like it breaks parity and does not. The
integer path's `linspace(T-1, -1, S+1).round().long()` naturally ends in `-1`, the
clean/finished sentinel, and every downstream consumer detects "clean" with a `< 0`
predicate. To keep the clean-cell mask cell-for-cell identical between the two paths, the
float path overwrites its natural `0.0` tail with `-1.0`. That is numerically free: inside
`set_timesteps_vectorized` the schedule is passed through `clamp(min=0)` and then through
`torch.where(mask_clean, 0, shifted)`, so both `-1.0` and `0.0` map to a shifted sigma of
exactly `0.0`, preserving the final step's `sigma_to = 0` bit-exactly.

Everything else about schedule construction — the per-frame delays
`delay(f) = round(stagger * f)`, the pyramid assembly, the row subsampling, the leading
context columns — is shared between the two dtypes, so pyramid and streaming schedules gain
the continuous sigmas without any change in shape semantics.

### 5.2 Solver dispatch

`set_timesteps_vectorized` branches on the schedule's dtype rather than on a flag, which
keeps the two schedule kinds interchangeable at the call site:

```python
mask_clean = schedule_matrix < 0          # valid for both -1 and -1.0

if schedule_matrix.dtype.is_floating_point:
    raw_sigma = schedule_matrix.clamp(min=0).to(dtype=torch.float64)
else:
    raw_k = schedule_matrix.clamp(min=0).to(dtype=torch.float64)
    raw_sigma = raw_k / float(self.config.num_train_timesteps)

shifted = shift * raw_sigma / (1.0 + (shift - 1.0) * raw_sigma)
shifted = torch.where(mask_clean, torch.zeros_like(shifted), shifted)
self.sigmas = shifted.to(device=sched_dev, dtype=torch.float32)
```

Both branches promote to float64 before the warp and store float32, so the warp itself does
not contribute rounding error at fp32 scale. The float branch simply omits the `raw_k / T`
mapping, which is the only lossy operation in the legacy path.

One detail in the integer branch is load-bearing and easy to get wrong when reading the code:
the divisor is `T`, not `T - 1`. Dividing by `T - 1` would map the top level `T-1` to
`sigma = 1.0` rather than `0.999`, contradicting the scalar solver's `sigma_max` and
introducing a fresh discrepancy at the noise ceiling — the same convention error described in
section 3, in a different place.

### 5.3 Call sites

Both DF pipelines opt in inside `_run_denoise_unified`:

- `yoda/models/wan21/pipeline.py` passes `float_sigma=True` to `generate_scheduling_matrix`.
- `yoda/models/wan22/pipeline.py` does the same.

No other code changes. The existing line `t_per_frame_full = scheduler.sigmas * T_train`
continues to work and now yields continuous shifted timesteps that match the scalar
reference's, so the DiT receives the same conditioning values it would in the reference
pipeline.

### 5.4 Compatibility posture

`float_sigma` defaults to `False`. Nothing that does not explicitly opt in changes behaviour,
which is why this is not a breaking change despite altering the numerics of the two
pipelines that do opt in. The tradeoff is that two schedule dtypes now coexist; the dtype
dispatch in the solver, the dtype-agnostic `< 0` sentinel predicate, and the docstring
contract on both functions are what keep that manageable.

One consequence worth flagging for anyone comparing artifacts across revisions: enabling the
continuous schedule genuinely changes the latent trajectory, so generated videos are not
byte-identical to those produced by the integer path. The validation target is latent parity
against the reference pipeline, not byte-identity against previous outputs.

---

## 6. Test coverage

| Test file | What it pins |
|---|---|
| `tests/holocron/test_stagger_schedule.py` | Shape and dtype of the float schedule; column-uniform output at `stagger=0` matching a reference `linspace` bit-for-bit; pyramid output at `stagger=1` preserving the monotonicity and sentinel invariants of the integer path; intermediate `stagger` producing finite values with the same delay structure |
| `tests/holocron/test_unipc_vectorized.py::test_set_timesteps_vectorized_accepts_float_schedule` | The solver accepts a float schedule without shape or dtype errors |
| `tests/holocron/test_unipc_vectorized.py::test_column_uniform_float_schedule_matches_scalar_unipc_at_1e_4` | The vectorized solver driven by a continuous column-uniform schedule reproduces the scalar solver's trajectory within `1e-4`. This is the assertion that the whole change exists to make true |
| `tests/yoda/test_pipeline_wan21_unified.py`, `tests/yoda/test_pipeline_wan22_unified.py` | The unified denoising loop still produces finite output with the continuous schedule enabled |

The two most important properties in that list are the pair that make the change safe rather
than merely correct: the *bit-for-bit* match of the column-uniform float schedule against a
reference `linspace` (so the schedule generator cannot silently drift from the scalar
convention), and the preservation of pyramid invariants (so the `stagger > 0` gates that
exercise autoregressive and streaming generation are not perturbed by a change aimed at
`stagger = 0`).

---

## 7. Results and residual drift

At the primitive level the fix does what it was designed to do: the vectorized solver
reproduces the scalar solver within `1e-4` at column-uniform sigma trajectories, and the
integer quantization error described in section 2 is gone from the DF pipelines.

At the end-to-end level, on real weights, latent parity against the reference pipeline did
**not** reach `1e-4`. Measured residual drift is about 2.7 to 2.8 for WAN2.1 T2V-1.3B and
about 4.0 for WAN2.2 TI2V-5B. The gate tolerances are therefore set to absorb the residual:

| Gate | Configuration file | Tolerance |
|---|---|---|
| WAN2.1 formal latent parity | `yoda/config/wan21/inference_parity.yaml` | `atol: 3.5` |
| WAN2.2 parity smoke | `yoda/config/wan22/inference_parity.yaml` | `atol: 5.0` |

The residual is not a scheduling problem. A separate investigation attributed it to per-node
kernel reduction-order nondeterminism: depending on the compute node, the DF and reference
DiT forward passes either differ by 0.24 to 0.32 on the very first call with bit-identical
inputs, or are bit-identical. Full analysis, including the hypotheses ruled out
along the way and the per-step instrumentation that localized it, is in
[`wan21_parity_drift_analysis.md`](wan21_parity_drift_analysis.md).

---

## 8. Implications for anyone touching this code

- **The schedule matrix has two dtypes and they mean different things.** `torch.long` values
  are noise *levels* in `[0, T-1]` that the solver will divide by `T`; `torch.float32` values
  are raw *sigmas* in `[0, (T-1)/T]` that the solver will use directly. Both use a negative
  sentinel for clean frames. Any new consumer of the schedule must handle both, or explicitly
  reject one.
- **Detect clean frames with `< 0`, never by equality.** The `-1` versus `-1.0` distinction is
  exactly what the predicate is designed to abstract over, and equality comparison against a
  float sentinel is fragile in any case.
- **When touching either sigma path, keep the divisor at `T`.** Both the integer-to-sigma
  mapping and the scalar solver's `sigma_max` follow `sigma = k / T`. The `k/(T-1)` convention
  in `FlowNoiseSchedule` (section 3) is the outlier, not the norm, and it is a known defect
  rather than a deliberate choice.
- **Beware the flow-shift warp's asymmetric sensitivity.** At `shift = 5` the warp's
  derivative spans two orders of magnitude across the trajectory, amplifying error by up to 5x
  near `sigma = 0` and damping it near `sigma = 1`. A sigma-space error budget that looks
  comfortable in the raw domain can be unacceptable after warping, and the damage concentrates
  in the final steps.
- **Verify scheduling changes at the unit level, not at the gate.** End-to-end parity is
  bounded by an unrelated hardware effect roughly four orders of magnitude larger than
  scheduling precision, so the gate cannot detect a scheduling regression. The `1e-4` assertion
  in `tests/holocron/test_unipc_vectorized.py` is the real guard.
- **History guidance is not yet on the tight-parity path.** With `history_cfg_scale > 0` the
  renoiser and `FlowNoiseSchedule` enter the picture, bringing the `k/(T-1)` discrepancy and
  the sentinel semantics of section 3 with them. Those need to be fixed together, and
  validated against a model actually trained with history-guidance-aware augmentation, before
  a tight tolerance is meaningful in that regime.
