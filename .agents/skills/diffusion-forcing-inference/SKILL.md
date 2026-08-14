---
name: diffusion-forcing-inference
description: >-
  Step-by-step playbook for building a diffusion-forcing (DF) inference
  pipeline for a new DiT model. Covers the file layout, the unified
  denoise loop pseudocode, the DiT adapter contract, the four
  must-avoid gotchas (timestep convention, renoise gate, T5 padding,
  environment fallback), unit-test patterns per primitive, and a CPU
  integration test pattern with a fake DiT adapter. Use when
  implementing or refactoring DF inference. Read
  diffusion-forcing-architecture first for the design rationale.
---

# Diffusion-Forcing Inference: Implementation Playbook

## When to invoke

- Adding DF inference to a new DiT model (e.g. a new WAN family
  member, or a non-WAN video diffusion model).
- Refactoring a legacy two-mode pipeline (`scheduling_mode` enum,
  separate Euler / UniPC denoise paths) onto the unified primitives.
- Porting the four primitives into a new repo.
- Implementing streaming on top of a single-window DF pipeline.

This skill assumes you have internalized the architecture (invoke
`diffusion-forcing-architecture` first if you haven't). It is the
hands-on counterpart: contracts, pseudocode, gotchas, tests.

## Prerequisites

- A working **standard inference pipeline** for the target DiT
  model: text encoder, VAE, DiT, sampler, image preamble (for I2V).
  This is what gets refactored onto DF — DF does not replace it,
  only generalizes its denoise loop.
- A **DF adapter** wrapping the DiT. See architecture skill
  "Pattern A vs Pattern B" for the two flavors.
- The four primitives, importable from `holocron.diffusion_forcing`
  and `holocron.solvers` (or wherever you've located them in your
  repo).

If any of those are missing, build them first. The obiwan worked
examples for the WAN family are:

- Wan2.1 Pattern A adapter:
  [`yoda/models/wan21/dit_adapter.py`](../../../yoda/models/wan21/dit_adapter.py)
- Wan2.2 Pattern B adapter:
  [`yoda/models/wan22/dit_adapter.py`](../../../yoda/models/wan22/dit_adapter.py)
- Primitives:
  [`holocron/holocron/diffusion_forcing/`](../../../holocron/holocron/diffusion_forcing/),
  [`holocron/holocron/solvers/fm_solvers_unipc_vectorized.py`](../../../holocron/holocron/solvers/fm_solvers_unipc_vectorized.py)

## File layout convention

For a model family with N variants (e.g. T2V, I2V, TI2V, or
A14B/5B), use one pipeline file per variant. Share the primitives.

```
{repo}/
├── models/
│   ├── pipeline_{model}_{variant_a}.py   # e.g. pipeline_wan22.py (Wan2.2 TI2V-5B)
│   ├── pipeline_{model}_{variant_b}.py   # e.g. pipeline.py (Wan2.1 T2V)
│   ├── {model}_dfot.py                    # DF adapter for {model} variant_a
│   └── {model}_other_dfot.py              # DF adapter for variant_b (if structurally different)
├── scripts/
│   ├── generate_{model}_{variant}.py     # Hydra entry point per variant
│   └── parity_smoke.py                    # cross-pipeline parity (see validation skill)
└── configs/
    ├── inference_{model}_{variant}.yaml
    └── inference_parity_{model}_{variant}.yaml  # locked-down config for parity gate
```

Two non-obvious choices:

- **One pipeline file per variant**, not per model. T2V and I2V have
  different conditioning preambles (image encode vs no-image), and a
  single file with a `mode` branch gets tangled. Two pipeline files
  with shared primitives stays clean.
- **DF adapter per backbone, not per pipeline**. Two pipelines that
  use the same DiT backbone can share an adapter. Two pipelines on
  different backbones need separate adapters.

## The unified denoise loop

The single function `_run_denoise_unified` replaces all legacy
denoise paths. Copy this template directly:

```python
def _run_denoise_unified(
    self,
    noise: Tensor,                       # [C, T_lat, H_lat, W_lat]
    cond_latent: Optional[Tensor],       # [C, T_lat, H_lat, W_lat]; None for T2V
    context_cond: List[Tensor],          # T5 cond embeddings (list-of-one)
    context_null: List[Tensor],          # T5 null embeddings (list-of-one)
    sampling_steps: int,
    text_cfg_scale: float,
    history_cfg_scale: float,
    history_renoising_mode: str,
    stagger: float,
    sample_solver: str,                  # "unipc" (default) | "dpm++" (soft-deprecated)
    shift: float,                        # flow_shift; 5.0 for WAN
    seed_g: torch.Generator,
    offload_model: bool,
    context_frames: int,                 # 0 = T2V; 1 = I2V; >1 = multi-context
) -> Tensor:
    dit_dev = self.dit_adapter.device
    C, T_lat, H_lat, W_lat = noise.shape

    # 1. Build per-frame schedule matrix
    sched = generate_scheduling_matrix(
        n_frames=T_lat,
        sampling_steps=sampling_steps,
        timesteps=self.dit_adapter.num_train_timesteps,
        context_frames=context_frames,
        stagger=stagger,
    ).to(dit_dev)   # [S+1, T_lat]

    # 2. Initialize vector UniPC integrator
    if sample_solver == "unipc":
        scheduler = FlowUniPCMultistepSchedulerVectorized(
            num_train_timesteps=self.dit_adapter.num_train_timesteps,
            solver_order=2,
        )
        scheduler.set_timesteps_vectorized(sched, device=dit_dev, shift=shift)
    elif sample_solver == "dpm++":
        if stagger != 0.0:
            raise NotImplementedError(
                "sample_solver='dpm++' is supported only at stagger=0.0 "
                "(column-uniform schedule). Use sample_solver='unipc' "
                "for stagger > 0."
            )
        # Fall back to scalar DPM++ at column-uniform; same as legacy
        # path. See gotcha #5 for why we soft-deprecate this.
        scheduler = scalar_dpm_pp_init(sample_solver, sampling_steps, shift)
    else:
        raise NotImplementedError(f"Unsupported solver: {sample_solver}")

    # 3. Pre-compute per-frame TIMESTEP tensor for the DiT
    #    (CRITICAL: t = shifted_sigma * T, NOT raw integer level. See gotcha #1.)
    T_train = float(self.dit_adapter.num_train_timesteps)
    t_per_frame_full = scheduler.sigmas * T_train   # [S+1, T_lat]

    # 4. Build composer + renoiser
    cfg = AdditiveCFG(
        w_text=text_cfg_scale,
        w_hist=history_cfg_scale,
    )
    renoiser = HistoryRenoiser(
        mode=history_renoising_mode,
        timesteps=self.dit_adapter.num_train_timesteps,
    )

    # 5. forward_fn: wrap the adapter for the composer
    def forward_fn(z_in: Tensor, k_in: Tensor, text_in: Tensor) -> Tensor:
        out = self.dit_adapter(z=z_in, k=k_in, text_embeds=text_in)
        if isinstance(out, list):
            return out[0]
        return out

    # 6. Initial latent: clean cond at context slots, noise elsewhere
    z = noise.clone()
    if context_frames > 0 and cond_latent is not None:
        z[:, :context_frames] = cond_latent[:, :context_frames]
    z = z.unsqueeze(0)   # [1, C, T_lat, H_lat, W_lat]

    # 7. context_mask: which temporal slots are "history" for the renoiser
    context_mask = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.long)
    if context_frames > 0:
        context_mask[:, :context_frames] = 1

    # 8. T5 embeddings at NATIVE length (NOT padded to L_max; see gotcha #3)
    text_real = context_cond[0].unsqueeze(0).to(dit_dev)   # [1, L_real, D]
    text_null = context_null[0].unsqueeze(0).to(dit_dev)   # [1, L_null, D]

    q_sample = self.dit_adapter.q_sample
    if offload_model:
        self.dit_adapter.dit_model.to(dit_dev)

    dev_type = "cuda" if dit_dev.type == "cuda" else "cpu"

    # 9. Main per-step loop
    with amp.autocast(device_type=dev_type, dtype=self.dit_adapter.dtype), torch.no_grad():
        for s in tqdm(range(sampling_steps), desc="DF denoise"):
            # CRITICAL: pass timestep values (= shifted_sigma * T), not raw levels
            if sample_solver == "unipc":
                t_per_frame = t_per_frame_full[s].unsqueeze(0)   # [1, T_lat]
            else:
                # dpm++ falls back to scalar timestep; broadcast to all gen frames
                scalar_t = float(scalar_dpm_timesteps[s].item())
                t_per_frame = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.float32)
                if context_frames < T_lat:
                    t_per_frame[:, context_frames:] = scalar_t

            # AdditiveCFG emits 1-3 sequential forward passes
            eps = cfg(
                forward_fn=forward_fn,
                z=z,
                k=t_per_frame,
                text_real=text_real,
                text_null=text_null,
                renoiser=renoiser,
                context_mask=context_mask,
                q_sample=q_sample,
            )

            # Vector UniPC step
            if sample_solver == "unipc":
                z = scheduler.step(eps, s, z).prev_sample
            else:
                step_out = scheduler.step(eps, scalar_t, z,
                                          return_dict=False, generator=seed_g)[0]
                z = step_out

            # Re-inject the clean cond on context slots every step
            if context_frames > 0 and cond_latent is not None:
                z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)

            if offload_model and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if offload_model:
        self.dit_adapter.dit_model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return z.squeeze(0)
```

A copy-paste-ready, runnable template (with the `scalar_dpm_pp_init`
stub filled in) is at
[`templates/reference_denoise_loop.py`](templates/reference_denoise_loop.py).

## The four must-avoid gotchas

All four were discovered during obiwan's Wan2.2 unification (Phase 6
of PR #56) and fixed in flight. They are not optional — get them
wrong and your pipeline produces collapsed video.

### Gotcha 1: Timestep convention (**most important**)

**The DiT expects timestep values, not raw schedule levels.**

The schedule matrix is integer-valued in `[0, T-1]` (these are *sigma
indices*, matching DFoT convention). The vector UniPC scheduler
internally maps them via `sigma = level / T` then applies the
flow_shift warp. The DiT, however, expects the actual *timestep
value* per token: `t_per_token = shifted_sigma * T` (matches what the
scalar scheduler exposes via `scheduler.timesteps[s]`).

**Wrong**:

```python
from_k = sched[s].unsqueeze(0)   # raw integer level, e.g. 999
# ...
eps = cfg(forward_fn, z, from_k, ...)   # DiT sees t=999 instead of 997.5
```

**Right**:

```python
t_per_frame_full = scheduler.sigmas * num_train_timesteps   # [S+1, T_lat]
# ...
t_per_frame = t_per_frame_full[s].unsqueeze(0)   # e.g. 997.5
eps = cfg(forward_fn, z, t_per_frame, ...)
```

**Why it matters**: at `T=1000, S=10, shift=5`, the raw level vs
shifted timestep differ by ~1.5-4.5 units. The sinusoidal time
embedding amplifies this through the entire model; over 10 UniPC
steps the latent diverges by ~8.3 vs the kenobi baseline (vs ~3.7
with the fix). See
[`yoda/models/wan22/pipeline.py:_run_denoise_unified`](../../../yoda/models/wan22/pipeline.py),
fix commit `526beb6` in PR #56.

### Gotcha 2: Renoise gate scope

**Only renoise when `w_hist > 0`.** When the history axis is
inactive, both `ε_uncond` and `ε_text` must use the **clean** input
distribution.

**Wrong**:

```python
needs_renoise = (self.w_text > 0 or self.w_hist > 0)   # WRONG: includes text-only case
if needs_renoise:
    z_renoised, k_renoised = renoiser.renoise(z, context_mask, k, q_sample, ...)
else:
    z_renoised, k_renoised = z, k
eps_uncond = forward_fn(z_renoised, k_renoised, text_null)
```

**Right**:

```python
needs_renoise = (self.w_hist > 0)   # gate ONLY on history axis
if needs_renoise:
    z_renoised, k_renoised = renoiser.renoise(z, context_mask, k, q_sample, ...)
else:
    z_renoised, k_renoised = z, k
eps_uncond = forward_fn(z_renoised, k_renoised, text_null)
```

**Why it matters**: at `(text_cfg_scale=5, history_cfg_scale=0)`
(the safe v1-LoRA setting and the parity-smoke setting), the wrong
gate puts both CFG branches on a renoised-context input distribution
that the base DiT was never trained on. CFG amplifies the garbage.
This is the single most impactful correctness fix in the obiwan
refactor. See
[`holocron/holocron/diffusion_forcing/additive_cfg.py`](../../../holocron/holocron/diffusion_forcing/additive_cfg.py),
fix commit `b317154` in PR #56.

### Gotcha 3: T5 embeddings at native length

**Pass each text embedding at its native sequence length. Do NOT pad
to L_max.**

**Wrong**:

```python
text_real = context_cond[0].unsqueeze(0)   # [1, L_real, D]
text_null = context_null[0].unsqueeze(0)   # [1, L_null, D]
L_max = max(text_real.shape[1], text_null.shape[1])
if text_real.shape[1] < L_max:
    text_real = F.pad(text_real, (0, 0, 0, L_max - text_real.shape[1]))
if text_null.shape[1] < L_max:
    text_null = F.pad(text_null, (0, 0, 0, L_max - text_null.shape[1]))
```

**Right**:

```python
text_real = context_cond[0].unsqueeze(0).to(dit_dev)   # [1, L_real, D]
text_null = context_null[0].unsqueeze(0).to(dit_dev)   # [1, L_null, D]
# No padding. The DiT handles its own internal max_seq_len padding.
```

**Why it matters**: padding with zeros produces zero-vector "tokens"
that the DiT cross-attention attends to. This changes the prediction
relative to the kenobi-style baseline which calls the DiT separately
for cond and uncond, each at its native L5 length. Effect was masked
in obiwan's Wan2.2 test because both T5 outputs happened to be the
same length for the test prompt, but it's a structural correctness
fix. See
[`yoda/models/wan22/pipeline.py:_run_denoise_unified`](../../../yoda/models/wan22/pipeline.py),
fix commit `6aac83e` in PR #56.

### Gotcha 4: Environment fallback for image loading

**Some ROCm / CUDA torchvision builds ship without libjpeg/libpng.**
The default `torchvision.io.read_image` will throw
`RuntimeError: decode_jpeg: torchvision not compiled with libjpeg
support` and your entire job fails before the unified pipeline even
runs.

```python
def _load_i2v_image(path: str) -> torch.Tensor:
    try:
        img = torchvision.io.read_image(
            str(path), mode=torchvision.io.ImageReadMode.RGB
        )
    except RuntimeError as exc:
        if "libjpeg" not in str(exc) and "libpng" not in str(exc):
            raise
        from PIL import Image
        import numpy as np
        with Image.open(str(path)) as pil_img:
            arr = np.asarray(pil_img.convert("RGB"))
        img = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    x = img.float() / 255.0
    x = x * 2.0 - 1.0
    return x.unsqueeze(0)
```

See
[`yoda/scripts/generate_yoda_wan22.py`](../../../yoda/scripts/generate_yoda_wan22.py),
fix commit `75601b9` in PR #56.

## Streaming pattern

For clips longer than one window, wrap the unified loop in a
sliding-window outer loop:

```python
def stream_generate(
    self,
    input_prompt: str,
    image: Tensor,
    total_frames: int,
    window_frames: int = 121,
    **denoise_kwargs,   # all the same kwargs as generate()
) -> Tensor:
    # Compute number of windows from total_frames + window_frames + context_frames
    num_windows = compute_num_windows(total_frames, window_frames,
                                      context_frames=denoise_kwargs["context_frames"])

    all_latents = []
    prev_last_latent = None

    for widx in range(num_windows):
        # Build per-window cond latent: image at window 0, inherited handoff thereafter
        cond_latent = self._get_cond_for_window(
            window_idx=widx,
            prev_last_latent=prev_last_latent,
            image=image if widx == 0 else None,
        )

        # Advance the seed per window so each window has independent noise
        window_seed = denoise_kwargs["seed"] + widx

        # Run the unified inner loop on this window
        win_latent = self._run_denoise_unified(
            noise=sample_noise_for_window(...),
            cond_latent=cond_latent,
            **denoise_kwargs_for_window,
        )

        # Drop the leading context slots since they duplicate prev window's tail
        if widx == 0:
            all_latents.append(win_latent)
        else:
            all_latents.append(win_latent[:, denoise_kwargs["context_frames"]:])

        # Carry the last context_frames slots forward for next window
        prev_last_latent = win_latent[:, -denoise_kwargs["context_frames"]:].detach().cpu().clone()

    # Concatenate along the temporal axis and VAE decode once
    full_latent = torch.cat(all_latents, dim=1)
    full_latent = full_latent[:, :target_t_lat]
    return self._decode_to_video(full_latent, ...)
```

The streaming inner loop is structurally identical to single-window
generation — the only new logic is `_get_cond_for_window` and the
latent stitching. See
[`yoda/models/wan22/pipeline.py::stream_generate`](../../../yoda/models/wan22/pipeline.py)
for a complete worked implementation with boundary diagnostic JSON.

**Boundary check artifact**: dump
`runs/<id>/output/boundary_frames_check.json` with per-window
handoff L2 distances. At `context_frames=1` with the unified
pipeline, `handoff_l2 = 0.0` (bit-exact) because the inherited
latent slot is identical to what the previous window's last step
produced. Non-zero values indicate a streaming bug, NOT a quality
issue (continuity vs quality are independent — see validation skill).

## Unit-test patterns

Each primitive gets its own CPU test file. Six total per pipeline.

### Stagger schedule tests

Cover:

- `stagger=0.0` produces a column-uniform matrix bit-identical to
  the legacy `full_sequence` construction.
- `stagger=1.0` produces a pyramid matrix matching the legacy
  pyramid (modulo a documented off-by-one in `total_rows`).
- For `stagger ∈ {0, 0.25, 0.5, 0.75, 1.0}`: every column is
  monotonically non-increasing (ignoring `-1` sentinels).
- Context columns are all `-1`.
- Final row is all `-1` (the loop's "terminal clean" state).
- `n_gen = 0` (i.e. `context_frames == n_frames`) returns all `-1`.
- Legacy `mode="full_sequence" | "autoregressive"` kwarg raises
  `DeprecationWarning` and dispatches to the equivalent stagger.

Example assertion:

```python
def test_monotonicity_at_each_stagger():
    for stagger in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = generate_scheduling_matrix(
            n_frames=8, sampling_steps=10, timesteps=1000,
            context_frames=1, stagger=stagger,
        )
        for col in range(1, m.shape[1]):
            seq = m[:, col].tolist()
            cleaned = [x for x in seq if x >= 0]
            assert all(cleaned[i] >= cleaned[i+1] for i in range(len(cleaned) - 1)), \
                f"stagger={stagger} col={col}: not monotonic: {seq}"
```

Reference:
[`tests/holocron/test_stagger_schedule.py`](../../../tests/holocron/test_stagger_schedule.py)
(23 tests).

### HistoryRenoiser tests

Cover:

- Each mode (`vanilla`, `fractional`, `temporal`) writes the correct
  `from_k` to context slots.
- `q_sample` is invoked only when context slots exist; with
  `context_mask` all-zero, no-op.
- The noise tensor passed in is deterministic (same input → same
  output).
- Invalid mode raises `ValueError`.

Reference:
[`tests/holocron/test_history_renoiser.py`](../../../tests/holocron/test_history_renoiser.py)
(7 tests).

### AdditiveCFG tests

Cover **the two non-negotiable correctness invariants**:

```python
def test_renoise_gated_on_w_hist_only():
    """Gotcha 2: text-CFG-only must NOT renoise."""
    cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)
    forward_fn = MagicMock(return_value=torch.zeros(1, 4, 6, 4, 4))
    renoiser = MagicMock()
    cfg(forward_fn, z, k, text_real, text_null, renoiser,
        context_mask, q_sample=mock_q_sample)
    renoiser.renoise.assert_not_called()   # renoiser MUST NOT be invoked

def test_eps_hist_uses_clean_inputs():
    """ε_hist must contrast against the CLEAN z and k."""
    cfg = AdditiveCFG(w_text=0.0, w_hist=2.0)
    seen_args = []
    def forward_fn(z, k, text):
        seen_args.append((z.clone(), k.clone(), text.clone()))
        return torch.zeros(1, 4, 6, 4, 4)
    cfg(forward_fn, z, k, text_real, text_null, renoiser,
        context_mask, q_sample=q_sample)
    # First call is ε_uncond on renoised inputs
    # Second call is ε_hist on the ORIGINAL z, k
    assert torch.equal(seen_args[1][0], z), "ε_hist must see original z"
    assert torch.equal(seen_args[1][1], k), "ε_hist must see original k"
```

Cover lazy evaluation (forward-pass count):

- `(0, 0)` → 1 forward call (single `ε_uncond` pass).
- `(W, 0)` → 2 forward calls.
- `(0, W)` → 2 forward calls.
- `(W, W)` → 3 forward calls.

Reference:
[`tests/holocron/test_additive_cfg.py`](../../../tests/holocron/test_additive_cfg.py)
(7 tests).

### Vector UniPC tests

Cover the **reduction-to-scalar invariant** (the most critical):

```python
def test_column_uniform_matches_scalar_unipc():
    """At column-uniform sigmas, vector UniPC must produce bit-equivalent
    output to scalar UniPC (modulo float32 noise)."""
    scalar = FlowUniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2)
    scalar.set_timesteps(num_inference_steps=10, device="cpu", shift=5.0)

    vector = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=1000, solver_order=2,
    )
    # Construct a column-uniform schedule matching scalar's curve
    schedule = build_column_uniform_schedule_from_scalar(scalar.sigmas, T_lat=4)
    vector.set_timesteps_vectorized(schedule, device="cpu", shift=5.0)

    z_scalar = torch.randn(1, 4, 4, 8, 8)
    z_vector = z_scalar.clone()
    for s in range(10):
        eps = synthetic_velocity(z_scalar, s)   # any deterministic function
        z_scalar = scalar.step(eps[:, :, 0:1], s, z_scalar[:, :, 0:1]).prev_sample
        z_vector = vector.step(eps, s, z_vector).prev_sample
    diff = (z_scalar - z_vector).abs().max().item()
    assert diff < 5e-2, f"Vector vs scalar diverged: {diff}"
```

Plus edge cases:

- Done frames (`sigma_from == sigma_to == 0`): zero delta, held at
  current value.
- Not-started frames (`sigma_from ≈ 1`): zero delta.
- Pyramid trajectories reach `sigma = 0` at the correct step per
  frame.
- `flow_shift` broadcast: each frame walks its own shifted curve.
- Order validation: `solver_order >= 3` raises `NotImplementedError`.

Reference:
[`tests/holocron/test_unipc_vectorized.py`](../../../tests/holocron/test_unipc_vectorized.py)
(9 tests).

## CPU integration test pattern (fake DiT adapter)

The most useful test in the whole suite. Exercises the unified loop
end-to-end without loading real DiT weights — runs in <1 minute on
CPU. Catches integration bugs that unit tests miss.

```python
class _FakeDiTAdapter(nn.Module):
    """Stub matching the adapter contract from
    diffusion-forcing-architecture skill. Returns a deterministic
    function of (z, k, text) so the integrator has signal to chew on
    but no real model weights are needed."""

    def __init__(self, device="cpu", dtype=torch.float32):
        super().__init__()
        self._device = torch.device(device)
        self._dtype = dtype
        # Tiny "DiT" that returns z * scale + offset
        self.scale = nn.Parameter(torch.ones(1), requires_grad=False)

    @property
    def device(self): return self._device

    @property
    def dtype(self): return self._dtype

    @property
    def num_train_timesteps(self): return 1000

    @property
    def patch_size(self): return (1, 2, 2)

    @property
    def dit_model(self):
        return self   # for the offload choreography in the pipeline

    def to(self, dev): self._device = torch.device(dev); return self

    def cpu(self): return self.to("cpu")

    def forward(self, z, k, text_embeds):
        # Make velocity depend on text_embeds so cond/uncond differ
        text_sig = text_embeds.float().mean(dim=(-2, -1), keepdim=True)
        text_sig = text_sig.view(*text_sig.shape, 1, 1, 1)
        return z * 0.1 + text_sig * 0.01

    def q_sample(self, z0, k, noise=None):
        if noise is None:
            noise = torch.randn_like(z0)
        sigma = (k.float() / (self.num_train_timesteps - 1)).clamp(0, 1)
        # Broadcast sigma per-frame
        sigma = sigma.view(*sigma.shape, 1, 1, 1)
        return (1 - sigma) * z0 + sigma * noise


def test_unified_loop_text_cfg_only():
    """Stagger=0, w_text=5, w_hist=0 produces a finite output."""
    pipeline = YourPipeline(adapter=_FakeDiTAdapter())
    out = pipeline._run_denoise_unified(
        noise=torch.randn(4, 6, 8, 8),
        cond_latent=torch.zeros(4, 6, 8, 8),
        context_cond=[torch.randn(8, 16)],
        context_null=[torch.randn(8, 16)],
        sampling_steps=10,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
        history_renoising_mode="vanilla",
        stagger=0.0,
        sample_solver="unipc",
        shift=5.0,
        seed_g=torch.Generator().manual_seed(42),
        offload_model=False,
        context_frames=1,
    )
    assert torch.isfinite(out).all(), "Unified loop produced non-finite output"
    assert out.shape == (4, 6, 8, 8)
```

Suite-level coverage:

- `(stagger=0, w_text=5, w_hist=0)`: text-CFG, 2 forwards/step.
- `(stagger=1, w_text=5, w_hist=0)`: pyramid AR, 2 forwards/step,
  context slot preserved across steps.
- `(stagger=0, w_text=5, w_hist=2)`: 3 forwards/step, renoiser
  invoked once per step.
- Schedule per-frame divergence at `stagger=1` (every row has at
  least 2 distinct values).
- Schedule column-uniformity at `stagger=0` (every row has 1 value
  for all gen frames).
- Finite output at intermediate `stagger ∈ {0.25, 0.5, 0.75}`.

Reference:
[`tests/yoda/test_pipeline_wan22_unified.py`](../../../tests/yoda/test_pipeline_wan22_unified.py)
(8 tests), copy-paste-ready template at
[`templates/fake_dit_adapter.py`](templates/fake_dit_adapter.py).

## YAML / kwarg migration

When refactoring a legacy two-mode pipeline (`scheduling_mode` enum
+ separate Euler/UniPC paths) to the unified primitives, apply this
**hard deprecation** (no shim):

| Legacy key | New key |
|---|---|
| `scheduling_mode: "full_sequence"` | `stagger: 0.0` |
| `scheduling_mode: "autoregressive"` | `stagger: 1.0` |
| `guide_scale: <X>` | `text_cfg_scale: <X>` |
| `history_guidance: "none"` | `history_cfg_scale: 0.0` |
| `history_guidance: "vanilla"` + `history_guidance_scale: <X>` | `history_cfg_scale: <X>` + `history_renoising_mode: "vanilla"` |
| `sampler: "euler"` | (removed; vector UniPC subsumes) |
| `sampler: "unipc"` | `sample_solver: "unipc"` |
| `flow_shift: <X>` | `shift: <X>` |

The kwarg renames on `generate()` and `stream_generate()` mirror the
YAML keys. Maintain a one-release deprecation warning on the
**function** (not the YAML) if you have many downstream callers.

## Multi-pipeline disruption budget

When adding DF inference to a second model in the same repo (e.g.
WAN2.1 after WAN2.2), follow this discipline to keep the first
pipeline at zero runtime impact:

1. **Reuse the primitives unchanged.** No edits to
   `scheduling.py`, `additive_cfg.py`, `history_renoiser.py`, or
   `fm_solvers_unipc_vectorized.py`.
2. **Drop legacy imports only.** If the second model previously
   imported `HistoryGuidance` (the legacy class), delete those
   imports as part of its unification PR. The first model's
   pipeline doesn't import them, so nothing breaks.
3. **Public namespace cleanup.** Drop deprecated symbol exports from
   the top-level `__init__.py`. Verify by grep that no other code
   path imports them.
4. **Verify with the first pipeline's gates.** Re-run the first
   pipeline's gate suite (G0/G0-visual/G1/G2) to confirm bit-equivalent
   output. If anything drifts, you accidentally modified a shared
   primitive.

See
[`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
for the file-by-file disruption-budget table from the obiwan
Wan2.1 case.

## Reference implementation pointers

Two complete worked examples in obiwan, on different DiT patterns:

| Pipeline | File | Adapter pattern | Context frames | Key callouts |
|---|---|---|---|---|
| **Wan2.1 YodaT2V** (T2V, text-only) | [`yoda/models/wan21/pipeline.py`](../../../yoda/models/wan21/pipeline.py) | A (backbone subclass) | 0 | Per-frame `k`; no I2V; `stream_generate` supports multi-window with sliding context |
| **Wan2.2 YodaWan22TI2V** (TI2V-5B, image+text) | [`yoda/models/wan22/pipeline.py`](../../../yoda/models/wan22/pipeline.py) | B (adapter-only) | 1 | Per-token `k` via spatial stride; I2V context held clean every step; same `stream_generate` API |

Both pipelines import the **same primitives** from
[`holocron.diffusion_forcing`](../../../holocron/holocron/diffusion_forcing/)
and
[`holocron.solvers.fm_solvers_unipc_vectorized`](../../../holocron/holocron/solvers/fm_solvers_unipc_vectorized.py).

The **design rationale** for every decision in this skill is in
[`docs/design/diffusion_forcing_unification.md`](../../../docs/design/diffusion_forcing_unification.md).
The **multi-pipeline pattern** and the **promotion to holocron** (shared
library) are in
[`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md).

## Quality checks

- [ ] All four gotchas pinned by named unit tests (or equivalent
      assertions inside the integration test).
- [ ] `_run_denoise_unified` accepts the unified kwargs only; no
      legacy `scheduling_mode` / `guide_scale` / `history_guidance`
      branches.
- [ ] Forward-pass count per step is verifiable from the test
      output (use a counting wrapper around `forward_fn`).
- [ ] `t_per_frame_full = scheduler.sigmas * num_train_timesteps`
      computed ONCE outside the loop (not per step).
- [ ] T5 embeddings passed at native length to `forward_fn`.
- [ ] Renoiser is gated on `w_hist > 0` (not `w_text > 0 or w_hist > 0`).
- [ ] Context slot re-injection happens every step, after the
      scheduler.step() call.
- [ ] Image loading has the PIL fallback when running on
      torchvision-without-libjpeg environments.
- [ ] Integration test runs on CPU in <1 minute with a fake DiT
      adapter.
