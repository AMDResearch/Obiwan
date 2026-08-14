# Plan: T2V Inference Forward Pass with History Guidance

**Date**: 2026-03-16
**Branch**: `feature/yoda-t2v-inference` (from `dev`)
**Status**: Historical — superseded by the unified pipeline (May 2026)

> [!NOTE]
> **Superseded (May 2026).** The Wan2.1 T2V inference path was unified
> onto the same `stagger` + `AdditiveCFG` + vector UniPC primitives as
> the Wan2.2 pipeline. The `HistoryGuidance` / `HistoryGuidanceManager`
> classes referenced throughout this plan no longer exist. See
> [`docs/design/diffusion_forcing_unification_audit.md`](../../docs/design/diffusion_forcing_unification_audit.md)
> for the unification design and the kwarg / class mapping.
> Use this document only as a historical record of the original
> T2V inference design.
**Reference**: [Diffusion Forcing Transformer (DFoT)](https://github.com/kwsong0113/diffusion-forcing-transformer) — ICML 2025

---

## Table of Contents

1. [Discussion Summary](#discussion-summary)
2. [Background](#background)
3. [Current State of Yoda](#current-state-of-yoda)
4. [Reference Algorithm (DFoT)](#reference-algorithm-dfot)
5. [Impact Assessment](#impact-assessment)
6. [Implementation Plan](#implementation-plan)
7. [Architecture](#architecture)
8. [Component Details](#component-details)
9. [Branch Strategy](#branch-strategy)
10. [Execution Steps](#execution-steps)

---

## Discussion Summary

### Goal

Implement a text-to-video (T2V) inference forward pass for the yoda package with
history guidance, following the approach described in "History-Guided Video
Diffusion" (Song et al., ICML 2025) and its reference implementation at
`kwsong0113/diffusion-forcing-transformer`.

### Key Findings from Analysis

1. **Yoda has a complete training pipeline but no inference path.** All core
   building blocks (DiT adapter, per-frame noise scheduling, forward diffusion,
   history guidance manager) exist, but they are not wired into a generation
   pipeline.

2. **The existing `HistoryGuidanceManager` has an API mismatch.** The current
   implementation's `prepare()` / `compose()` signatures don't align with the
   reference DFoT pattern or with the existing integration test, which is already
   broken. A refactor is needed.

3. **Training will NOT be affected.** The training pipeline (`lightning_module.py`)
   imports `VanillaHistoryGuidance` but never uses it — the import is dead code.
   The `training_step` and `validation_step` rely only on `ForwardDiffusion`,
   `WanDiTDiffusionForcingAdapter`, and `DiffusionLoss`, none of which are being
   modified.

4. **The integration test needs fixing regardless.** The `test_history_guidance()`
   test calls the API incorrectly (wrong arg types, wrong arg count) and would
   fail even before our changes.

5. **All work will happen on a feature branch** (`feature/yoda-t2v-inference`)
   to isolate risk. A PR back to `dev` will be created when ready.

### Decisions Made

- **Flow matching throughout**: WAN2.1 uses velocity prediction, not DDPM/DDIM.
  The scheduling matrix and Euler stepping are adapted for flow matching:
  `z_next = z + (sigma_to - sigma_from) * v`.

- **Combined text + history CFG**: Following the reference, the `cond_mask` from
  history guidance controls both text and history conditioning in a single batch
  expansion, keeping NFE at 2 for vanilla HG (not 4).

- **Backward-compatible refactor**: Old class names will be preserved as aliases
  where possible; new classes added alongside.

---

## Background

### Diffusion Forcing

Standard video diffusion applies the **same** noise level to all frames:

```
Standard:  k = [500, 500, 500, 500, 500, 500, 500, 500]
```

Diffusion forcing applies **independent** noise levels per frame:

```
DFoT:      k = [0, 0, 347, 892, 123, 456, 789, 234]
                ^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
             Context    Independent noise levels
```

This enables flexible conditioning on variable-length history, autoregressive-like
generation, and history guidance.

### History Guidance

History Guidance (HG) is a family of guidance methods that compose conditional
scores from different "history conditions":

- **Vanilla HG (NFE=2)**: Compare unconditional (history = noise) vs conditional
  (history = clean). Formula: `guided = w * cond - (w-1) * uncond`.
- **Fractional HG (NFE=3)**: Add a third condition with partially noised history
  for finer frequency-domain control.
- **Temporal HG (variable NFE)**: Different temporal subsets of history, enabling
  compositional generalization.

### Flow Matching (WAN2.1)

WAN2.1 uses flow matching with velocity prediction:

- Forward: `z_t = (1 - sigma) * z_0 + sigma * noise`, where `sigma = k / (T-1)`
- Target: `v = noise - z_0` (velocity)
- Reverse (Euler): `z_next = z + (sigma_to - sigma_from) * v`
- Schedulers: `FlowUniPCMultistepScheduler` or `FlowDPMSolverMultistepScheduler`

---

## Current State of Yoda

### What Exists

| Component | File | Status |
|-----------|------|--------|
| Forward diffusion (per-frame) | `yoda/models/diffusion.py` | Complete |
| Reverse diffusion (single step) | `yoda/models/diffusion.py` | Basic Euler only |
| History guidance manager | `yoda/models/history_guidance.py` | API broken, needs refactor |
| WAN DiT adapter (per-frame k) | `yoda/models/wan_dit_dfot.py` | Complete |
| DF backbone (per-frame conditioning) | `yoda/models/wan_dit_backbone_df.py` | Complete |
| Training lightning module | `yoda/training/lightning_module.py` | Complete |
| Loss functions (SNR-weighted) | `yoda/training/losses.py` | Complete |
| Dataset adapter | `yoda/data/realestate10k_mini.py` | Complete |
| Hydra configs | `yoda/config/` | Complete |
| Training script | `yoda/scripts/train_yoda.py` | Complete |

### What's Missing

| Component | Status |
|-----------|--------|
| Scheduling matrix (per-frame noise schedule for inference) | Not implemented |
| T2V inference pipeline | Not implemented |
| Denoising loop with history guidance | Not implemented |
| Sliding window rollout for long videos | Not implemented |
| CLI generation script | Not implemented |

---

## Reference Algorithm (DFoT)

Source: `kwsong0113/diffusion-forcing-transformer` (ICML 2025)

### Scheduling Matrix

A 2D matrix `[S+1, T_frames]` that defines the noise level of each frame at each
sampling step. Two modes:

**full_sequence**: All frames share the same noise level at each step (recovers
standard video diffusion).

```
Step 0:   [999, 999, 999, 999, 999, 999]   # Pure noise
Step 1:   [950, 950, 950, 950, 950, 950]
...
Step S:   [ -1,  -1,  -1,  -1,  -1,  -1]   # Clean (-1 = done)
```

**autoregressive** (pyramid): Context frames stay clean; generation frames
denoise at staggered rates.

```
Step 0:   [ -1,  -1, 999, 999, 999, 999]   # Context clean, rest noise
Step 1:   [ -1,  -1, 950, 999, 999, 999]   # Frame 2 starts denoising
Step 2:   [ -1,  -1, 900, 950, 999, 999]   # Frame 3 starts
...
Step S:   [ -1,  -1,  -1,  -1,  -1,  -1]   # All clean
```

### Core Sampling Loop (`_sample_sequence`)

```python
for step in range(len(scheduling_matrix) - 1):
    from_k = scheduling_matrix[step]       # [T] current noise levels
    to_k   = scheduling_matrix[step + 1]   # [T] target noise levels

    # History guidance: expand batch, set conditions
    with history_guidance(mask) as hg_mgr:
        z_exp, from_k_exp, to_k_exp, cond_mask = hg_mgr.prepare(
            z, from_k, to_k, replacement_fn=q_sample
        )

        # Model forward (cond_mask controls text dropout)
        pred = model(z_exp, from_k_exp, text_embeds, cond_mask)

        # Compose: weighted combination
        pred_guided = hg_mgr.compose(pred)

    # Euler step
    z = z + (sigma_to - sigma_from) * pred_guided

    # Keep context frames clean
    z[:, :, context] = context_latents
```

### History Guidance Manager

Key API from the reference:

```python
class HistoryGuidanceManager:
    def prepare(self, x, from_k, to_k, replacement_fn):
        """
        Expand batch B -> B * num_hist.
        For each condition, set history noise levels differently.
        Returns (x_exp, from_k_exp, to_k_exp, cond_mask).
        cond_mask: which items should have text masked (for combined text+history CFG).
        """

    def compose(self, pred):
        """
        Weighted combination: guided = w * cond - (w-1) * uncond
        Returns prediction with original batch size B.
        """
```

### Sliding Window Rollout

For videos longer than the model's max token window:

1. Generate first window of frames.
2. Slide window forward; previously generated frames become "generated history"
   (mask=2 instead of mask=1 for ground truth).
3. History guidance treats generated history differently from ground truth
   (optional stabilization via partial noising).

---

## Impact Assessment

### Will the Refactor Affect Training?

| Component | Impact | Risk |
|-----------|--------|------|
| Training (`lightning_module.py`) | None — `VanillaHistoryGuidance` imported but never used | **Zero** |
| Validation step | None — doesn't use history guidance | **Zero** |
| `diffusion.py` | No changes planned | **Zero** |
| `wan_dit_dfot.py` | No changes planned | **Zero** |
| `wan_dit_backbone_df.py` | No changes planned | **Zero** |
| Integration test (`test_integration.py`) | Will need update (already broken) | **Low** |
| `__init__.py` exports | Additive changes only | **Low** |

**Conclusion**: The refactor will NOT break training. The only affected code is
the integration test, which is already non-functional against the current API.

### Integration Test Issues (Pre-existing)

The existing `test_history_guidance()` in `tests/yoda/test_integration.py` has
API mismatches:

1. `VanillaHistoryGuidance(timesteps=1000)` — `context_mask` is a required
   positional arg (would raise TypeError).
2. `HistoryGuidanceManager(hg, guidance_scale=2.0)` — first arg should be
   `context_mask` (a Tensor), not a guidance object.
3. `manager.prepare(z, k, context_mask)` — actual signature is
   `prepare(self, z, from_k, to_k, replacement_fn)` (arg count mismatch).

---

## Implementation Plan

### New Files

| File | Purpose |
|------|---------|
| `yoda/models/scheduling.py` | Scheduling matrix generation for per-frame noise levels |
| `yoda/models/pipeline.py` | `YodaT2V` — main T2V inference pipeline class |
| `yoda/scripts/generate_yoda.py` | CLI entry point for generation |

### Modified Files

| File | Change |
|------|--------|
| `yoda/models/history_guidance.py` | Refactor to match reference DFoT API |
| `yoda/models/__init__.py` | Add new exports |
| `yoda/__init__.py` | Add pipeline export |
| `tests/yoda/test_integration.py` | Fix broken test + add inference regression tests |

---

## Architecture

### Pipeline Diagram

```
Text Prompt ──→ T5 Encoder ──→ text_embeds [B, L, D]
                                      │
                                      ▼
                            ┌─────────────────────┐
                            │   Scheduling Matrix  │
                            │  [S+1, T_frames]     │
                            │  (per-frame noise)   │
                            └────────┬────────────┘
                                     │
              ┌──────────────────────▼──────────────────────┐
              │           Denoising Loop (S steps)          │
              │                                             │
              │  ┌─────────────────────────────────────┐    │
              │  │  History Guidance Manager            │    │
              │  │  prepare(): B → B×num_hist          │    │
              │  │  - cond 0: history=noise + no text   │    │
              │  │  - cond 1: history=clean + text      │    │
              │  └──────────────┬──────────────────────┘    │
              │                 │                            │
              │                 ▼                            │
              │  ┌─────────────────────────────────────┐    │
              │  │  WanDiTDiffusionForcingAdapter      │    │
              │  │  (per-frame k [B×nh, T])            │    │
              │  │  → velocity prediction v            │    │
              │  └──────────────┬──────────────────────┘    │
              │                 │                            │
              │                 ▼                            │
              │  ┌─────────────────────────────────────┐    │
              │  │  compose(): weighted combination     │    │
              │  │  guided = w·cond - (w-1)·uncond     │    │
              │  └──────────────┬──────────────────────┘    │
              │                 │                            │
              │                 ▼                            │
              │  ┌─────────────────────────────────────┐    │
              │  │  Euler Step (flow matching)          │    │
              │  │  z = z + (σ_to - σ_from) × v        │    │
              │  └─────────────────────────────────────┘    │
              └─────────────────────────────────────────────┘
                                     │
                                     ▼
                           WAN VAE Decoder
                                     │
                                     ▼
                            Video [B, 3, T, H, W]
```

### Data Flow

```
1. Text Encoding
   prompt → T5 → text_embeds [B, L, D]
   neg_prompt → T5 → text_null [B, L, D]

2. Latent Initialization
   noise ~ N(0, I) → z [B, C, T_lat, H_lat, W_lat]
   (Optional) context frames: z[:, :, :n_ctx] = VAE.encode(context_video)

3. Context Mask
   mask [B, T_lat]: 0=generate, 1=GT history, 2=generated history

4. Scheduling Matrix
   S = generate_scheduling_matrix(T_lat, sampling_steps, mode)
   S: [sampling_steps+1, T_lat] — per-frame noise levels at each step

5. Denoising Loop (for each step s):
   a. from_k = S[s], to_k = S[s+1]          — per-frame noise levels
   b. Skip frames where from_k == to_k       — no change needed
   c. HG.prepare() → expand batch, set conditions, get cond_mask
   d. Select text: text_embeds where cond_mask=False, text_null where True
   e. DiT forward: pred = adapter(z_exp, from_k_exp, text_selected)
   f. HG.compose() → weighted combination → pred_guided [B, C, T, H, W]
   g. Euler step: σ_from, σ_to = from_k/(T-1), to_k/(T-1)
      z = z + (σ_to - σ_from) * pred_guided
   h. Clamp context: z[:, :, ctx] = context_latents

6. VAE Decode
   z → VAE.decode() → video [B, 3, T, H, W]
```

---

## Component Details

### 1. Scheduling Matrix (`yoda/models/scheduling.py`)

```python
def generate_scheduling_matrix(
    n_frames: int,
    sampling_steps: int,
    mode: str = "full_sequence",  # or "autoregressive"
    timesteps: int = 1000,
    context_frames: int = 0,
) -> Tensor:
    """
    Generate per-frame noise level schedule for the denoising loop.

    Returns [S+1, T] matrix where entry [s, t] is the noise level
    of frame t at sampling step s.
    """
```

**full_sequence mode**: All frames denoise together.

```python
# Evenly spaced noise levels from timesteps-1 down to -1
levels = linspace(timesteps-1, -1, sampling_steps+1)
matrix = levels[:, None].repeat(1, n_frames)
matrix[:, :context_frames] = -1  # context always clean
```

**autoregressive mode**: Pyramid scheduling from the reference. Frames denoise
at staggered rates — earlier frames finish first.

```python
# Adapted from _generate_pyramid_scheduling_matrix in DFoT
# Each frame starts denoising `sampling_steps` steps after the previous
# Context frames are always at -1 (clean)
```

### 2. Refactored History Guidance (`yoda/models/history_guidance.py`)

**New classes** (alongside preserved old names):

```python
class HistoryGuidance:
    """Configuration class for history guidance schemes."""

    @classmethod
    def conditional(cls, timesteps=1000) -> "HistoryGuidance":
        """No guidance — just conditional sampling (NFE=1)."""

    @classmethod
    def vanilla(cls, guidance_scale, timesteps=1000) -> "HistoryGuidance":
        """Vanilla history guidance (NFE=2)."""

    @classmethod
    def fractional(cls, guidance_scale, freq_scale, timesteps=1000):
        """Fractional history guidance (NFE=3)."""

    @classmethod
    def temporal(cls, segments, weights, timesteps=1000):
        """Temporal history guidance (variable NFE)."""

    def __call__(self, mask: Tensor) -> "HistoryGuidanceManager":
        """Create a manager for one denoising step."""


class HistoryGuidanceManager:
    """Context manager for a single denoising step."""

    def prepare(self, z, from_k, to_k, replacement_fn):
        """Expand batch, set history conditions.
        Returns (z_exp, from_k_exp, to_k_exp, cond_mask)."""

    def compose(self, pred):
        """Weighted combination → guided prediction."""
```

**Backward compatibility**: `VanillaHistoryGuidance`, `FractionalHistoryGuidance`,
and `TemporalHistoryGuidance` preserved as aliases or thin wrappers.

### 3. YodaT2V Pipeline (`yoda/models/pipeline.py`)

```python
class YodaT2V:
    """T2V generation with diffusion forcing + history guidance."""

    def __init__(self, dit_adapter, vae, text_encoder, config):
        ...

    @classmethod
    def from_pretrained(cls, model_id, checkpoint=None, device="cuda"):
        """Load pretrained WAN2.1 + optional yoda finetuned weights."""

    def generate(
        self,
        prompt: str,
        size: Tuple[int, int] = (832, 480),
        frame_num: int = 81,
        sampling_steps: int = 50,
        guide_scale: float = 5.0,
        scheduling_mode: str = "full_sequence",
        history_guidance: str = "vanilla",
        history_guidance_scale: float = 2.0,
        context_frames: int = 0,
        seed: int = 42,
        offload_model: bool = True,
    ) -> Tensor:
        """Generate video from text prompt with history guidance."""

    def _encode_text(self, prompt, neg_prompt) -> Tuple[Tensor, Tensor]:
        """Encode prompts via T5."""

    def _sample_sequence(
        self, noise, text_embeds, text_null,
        context, context_mask, scheduling_matrix,
        history_guidance, guide_scale,
    ) -> Tensor:
        """Core denoising loop with scheduling matrix + history guidance."""

    def _predict_sequence(
        self, context, length, conditions,
        history_guidance, sliding_context_len,
    ) -> Tensor:
        """Sliding window rollout for long videos."""
```

### 4. CLI Script (`yoda/scripts/generate_yoda.py`)

```bash
# Basic usage (autoregressive scheduling, vanilla history guidance)
python yoda/scripts/generate_yoda.py \
    --prompt "A cat watching birds on a windowsill" \
    --total_frames 81 --sampling_steps 50 --seed 42

# With vanilla history guidance (explicit)
python yoda/scripts/generate_yoda.py \
    --prompt "A sunset over the ocean" \
    --history_guidance vanilla \
    --history_guidance_scale 2.0

# Sliding-window streaming for long videos
python yoda/scripts/generate_yoda.py \
    --prompt "A rocket launching" \
    --sliding_window --total_frames 81 \
    --scheduling_mode autoregressive \
    --context_frames 2
```

---

## Branch Strategy

```
dev (stable)
 └── feature/yoda-t2v-inference (this work)
      ├── New files (scheduling, pipeline, CLI)
      ├── Refactored history_guidance.py
      ├── Fixed integration test (regression)
      └── PR back to dev when ready
```

All work is isolated on the feature branch. No changes to `dev` until the
implementation is tested and reviewed.

---

## Execution Steps

### Step 0: Create feature branch ✅

```bash
git checkout dev
git checkout -b feature/yoda-t2v-inference
```

### Step 1: New files (no breaking changes)

1. `yoda/models/scheduling.py` — Scheduling matrix generation
2. `yoda/models/pipeline.py` — `YodaT2V` inference pipeline
3. `yoda/scripts/generate_yoda.py` — CLI entry point

### Step 2: Refactor history guidance

- Refactor `yoda/models/history_guidance.py`
- Add `HistoryGuidance` config class with factory methods
- New `HistoryGuidanceManager` with proper prepare/compose
- Preserve old class names as backward-compatible aliases

### Step 3: Fix integration test

- Update `test_history_guidance()` to match new API
- Add `test_scheduling_matrix()` for scheduling component
- Add `test_inference_pipeline_smoke()` for pipeline smoke test
- Ensure all previously-passing tests still pass

### Step 4: Update exports

- `yoda/models/__init__.py` — add new exports
- `yoda/__init__.py` — add pipeline export

### Step 5: Verify regression

- Run full integration test suite
- Confirm training module still imports cleanly
- Confirm no import errors across the codebase

### Step 6: PR to dev

- Push feature branch
- Create PR with summary of changes
- Review and merge

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Flow matching (not DDPM/DDIM) | Matches WAN2.1 native approach |
| Combined text + history CFG | 2 NFE for vanilla HG (not 4); follows reference |
| Scheduling matrix decoupled from loop | Easy to experiment with different strategies |
| Reuse kenobi T5/VAE | No duplication; yoda adds only DiT adapter + diffusion forcing |
| Feature branch | Isolates risk; training pipeline untouched on dev |
| Backward-compatible aliases | Old class names still importable |

---

## References

- **Paper**: [History-Guided Video Diffusion](https://arxiv.org/abs/2502.06764) (ICML 2025)
- **Reference Code**: [kwsong0113/diffusion-forcing-transformer](https://github.com/kwsong0113/diffusion-forcing-transformer)
- **Project Website**: [boyuan.space/history-guidance](https://boyuan.space/history-guidance/)
- **Kenobi Pipeline**: `kenobi/models/want2v.py` (WANT2V class)
- **Yoda Architecture**: `yoda/docs/ARCHITECTURE.md`
- **Yoda Design Doc**: `yoda/docs/DESIGN_DIFFUSION_FORCING.md`
