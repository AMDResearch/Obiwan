# Baseline Yoda inference vs Kenobi WANT2V

This document explains how to run **Yoda** in a mode that approximates the standard **Kenobi** WAN2.1 text-to-video pipeline (`main.py` / `WANT2V`), what will **not** match exactly, and a **step-by-step checklist** to debug when baseline outputs look wrong.

The canonical Hydra config for the baseline run is [`yoda/config/wan21/inference_baseline.yaml`](../config/wan21/inference_baseline.yaml). Its header comments are the source of truth for the intended match; this guide expands them with verification steps.

---

## 0. Known failure: noise-only baseline (fixed)

**Symptom:** `wan21/inference_baseline.yaml` produced TV-static / noise-like video even with correct WAN2.1 weights.

**Cause:** `HistoryGuidanceManager.prepare()` always called `q_sample` on the full expanded batch. That (1) re-mixed **already-noisy** latents using the forward-flow formula `z_t = (1-σ)z_0 + σ·noise` as if `z` were clean `z_0`, and (2) sampled **independent** noise per expanded row, so vanilla CFG’s cond/uncond branches saw **different** `x_t` (unlike Kenobi, which uses the same `latents` for both forwards).

**Fix:** `q_sample` runs only on expanded rows where `from_k` actually changed **after** history-guidance overrides. With `context_frames=0` there is no context, so `from_k` is unchanged → **no** `q_sample` → `z_exp` rows stay copies of `z` (correct text-only CFG). When context is present, rows that need resampling share one `noise` tensor per original batch index so generation slots stay aligned across branches.

Code: [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../../holocron/holocron/diffusion_forcing/additive_cfg.py), which replaced `HistoryGuidanceManager.prepare`.

Regression tests: [`tests/yoda/test_pipeline_wan21_unified.py`](../../tests/yoda/test_pipeline_wan21_unified.py).

---

## 0b. Known failure: modulation broadcast bug in DiT block (fixed)

**Symptom:** Baseline inference produced noise/static video despite correct weights, CFG, scheduling, and history guidance. The backbone's per-step predictions were near-zero deltas, meaning the DiT was not generating meaningful content.

**Cause:** A 5-D tensor broadcasting bug in `GenericDiTTransformerBlock.forward()` (`holocron/holocron/modules/transformer/dit_block.py`). The learnable `self.modulation` parameter (shape `[1, 6, dim]`) was unsqueezed **twice** (`.unsqueeze(0).unsqueeze(0)`) producing a 5-D tensor `[1, 1, 1, 6, dim]`. When added to the 4-D per-position time embedding `e` (shape `[B, L, 6, dim]`), PyTorch broadcasting yielded `[1, 1, L, 6, dim]`. The subsequent `.chunk(num_chunks, dim=chunk_dim)` then split the **sequence-length** axis (`L`) instead of the **modulation** axis (`6`), scrambling all six AdaLN-Zero modulation parameters (shift, scale, gate for self-attn and FFN) across every transformer block.

**Fix:** Single unsqueeze: `mod = self.modulation.unsqueeze(0).to(e.dtype)` produces `[1, 1, 6, dim]` (4-D), which correctly broadcasts with `e` along `B` and `L` while preserving the modulation axis for chunking.

Code: [`holocron/holocron/modules/transformer/dit_block.py`](../../holocron/holocron/modules/transformer/dit_block.py) (line ~213).

Regression tests: [`tests/yoda/test_backbone_parity.py`](../../tests/yoda/test_backbone_parity.py) — verifies bit-identical output between `WanDiTBackbone` and `WanDiTBackboneDF` when all frames share the same timestep.

---

## 1. Purpose

- Validate that the **diffusion-forcing backbone** (`WanDiTBackboneDF` + adapter) and **full-sequence scheduling** behave sensibly when **no Yoda fine-tuned checkpoint** is loaded (`yoda_checkpoint: null`).
- Establish a **reference run** before comparing against **Kenobi** outputs for the same prompt, resolution, frames, steps, and seed.

**Run baseline Yoda:**

```bash
# From repository root
python yoda/scripts/generate_yoda.py --config-name=wan21/inference_baseline
```

**Matching Kenobi run (same defaults as `kenobi/configs/config_t2v_1.3b.yaml`):**

```bash
python main.py prompt="A cat sitting on a windowsill watching birds fly by" \
  sampling_steps=50 frame_num=81 seed=42 size="832*480"
```

Outputs: Yoda writes under `output/yoda_baseline/` (see `output_dir` in the baseline config). Kenobi writes under `output/` with a filename like `video_s42_steps50_f81.mp4`.

---

## 2. What the baseline config is doing

| Setting | Value | Why |
|--------|--------|-----|
| `checkpoint.yoda_checkpoint` | `null` | Base WAN2.1 only; DiT weights come from the standard checkpoint after copying into `WanDiTBackboneDF`. |
| `inference.scheduling_mode` | `full_sequence` | All latent frames share the same noise level each step (standard video diffusion). |
| `inference.history_guidance` | `vanilla` | Two forward passes per step (cond / uncond text) when `num_hist=2`. |
| `inference.history_guidance_scale` | `5.0` | Must match Kenobi’s effective CFG; see §3.3. |
| `inference.context_frames` | `0` | No context/history frames; vanilla HG reduces to **text-only** CFG (no history-specific branches). |
| Resolution / frames / seed | 832×480, 81, 42 | Align with Kenobi defaults for apples-to-apples comparison. |

---

## 3. Known differences vs Kenobi (do not expect bit-identical video)

### 3.1 ODE / sampler

- **Kenobi** (`kenobi/models/wan21/want2v.py`): `FlowUniPCMultistepScheduler` by default (`sample_solver='unipc'`), multi-step update of latents.
- **Yoda** (`yoda/models/wan21/pipeline.py`):
  - **`inference.sampler=unipc`** (default): same `FlowUniPCMultistepScheduler` setup as Kenobi (`set_timesteps(..., shift=inference.flow_shift)`, default `flow_shift=5.0`), **only** when `scheduling_mode=full_sequence` and there are **no** context/history latent columns (`context_mask` all zeros). Otherwise the pipeline **logs a warning** and falls back to Euler.
  - **`inference.sampler=euler`**: uniform Euler steps from the scheduling matrix (flow-matching convention in the pipeline docstring).

**Fast debug:** the legacy `inference_baseline_fast.yaml` preset was removed. For a quick smoke, run the canonical baseline with override flags, e.g.: `python yoda/scripts/generate_yoda.py --config-name=wan21/inference_baseline inference.width=416 inference.height=240 inference.total_frames=17` (`sampler: unipc` is already the default).

**Implication:** With the default `sampler=unipc`, the **solver** is aligned with Kenobi; outputs can still differ from `main.py` due to backbone per-frame timestep embedding path. With `sampler=euler`, pixel-level tensors will **not** match Kenobi even if the DiT forward were identical.

**If results are garbage:** First rule out backbone/CFG/schedule bugs (§4) before blaming the solver.

### 3.2 Backbone forward: scalar vs per-frame timestep

- **Kenobi DiT:** single timestep per batch step (`timestep` shaped for one global noise level).
- **Yoda:** `WanDiTBackboneDF` takes **per-frame** noise indices `[B, T_latent]` (or expanded batch).

In **full_sequence** mode, every frame should receive the **same** `from_k` / `to_k` at each step. Equivalence to Kenobi requires that **embedding and modulation** for “all frames equal to scalar *k*” match the standard backbone’s scalar path.

> **Historical note:** A modulation broadcasting bug (§0b) caused the per-position path to scramble AdaLN-Zero parameters, producing noise-only output even with correct weights. This has been fixed; the parity test [`tests/yoda/test_backbone_parity.py`](../../tests/yoda/test_backbone_parity.py) now confirms bit-identical outputs.

**If results are garbage:** Compare a **single forward** under identical latents, text, and timestep (§4.5).

### 3.3 CFG scale: `guide_scale` vs `history_guidance_scale`

- Kenobi uses `guide_scale` in `WANT2V.generate()` → `_apply_classifier_free_guidance`.
- Yoda’s `_sample_sequence` receives `guide_scale` from `generate()` but **does not use it** for composition; the effective weight is **`history_guidance_scale`** inside `HistoryGuidance.vanilla(...)` → `HistoryGuidanceManager.compose()`.

For vanilla HG with `w = history_guidance_scale`, the implementation uses:

`guided = w * cond - (w - 1) * uncond` = `uncond + w * (cond - uncond)`,

which matches Kenobi’s `uncond + guide_scale * (cond - uncond)` when **`history_guidance_scale == guide_scale`**.

**Baseline config sets both to 5.0** for documentation clarity; only `history_guidance_scale` matters today.

### 3.6 Autocast and finite checks

- **`inference.autocast`:** `null`, `bf16`, or `fp16` wraps denoising in `torch.amp.autocast` when **CUDA** is available; on CPU-only hosts autocast is skipped with a warning.
- **Euler updates** use an FP32 delta then cast back to the latent dtype (`_euler_flow_matching_step`) to reduce AMP drift.
- **`inference.debug_finite_check=true`:** raises if latents or predictions become NaN/Inf during denoising (both Euler and UniPC paths).

**If CFG looks wrong (no prompt adherence or washed-out):** Confirm `history_guidance_scale` is what you intend; do not tune `inference.guide_scale` alone until the pipeline wires it through.

### 3.4 Text and negative prompt

- Yoda `generate()` uses `neg_prompt or self.sample_neg_prompt` when the user passes an empty string; the merged Kenobi pipeline config may supply a **non-empty default negative prompt** in `sample_neg_prompt`.

**If colors/style differ:** Compare `text_null` sources (empty vs default Chinese negative prompt in `want2v_t2v_1.3b.yaml`).

### 3.5 VAE and T5

Both paths load the same WAN2.1 directory for VAE/T5 in the baseline case. **If video decodes but is wrong:** Problem is almost certainly in **latents** (DiT / schedule / CFG), not VAE decode.

---

## 4. Debugging playbook (when baseline output is not meaningful)

Work **top-down**: confirm inputs, then schedule, then one DiT step, then optional backbone parity with Kenobi.

### Step 0 — `prepare()` latent identity (fastest signal)

Baseline uses **vanilla** HG with **no** context (`context_mask` all zeros). After `prepare`, you must have:

- [ ] `z_exp[0]` and `z_exp[1]` both **exactly** match the input `z[0]` (same tensor, expanded batch) — no extra `q_sample` on those rows.
- [ ] `torch.allclose(z_exp[0], z_exp[1])` is true.

Run unit tests: `pytest tests/yoda/test_pipeline_wan21_unified.py -q` (requires PyTorch).

**If cond/uncond rows differ with zero context:** The `prepare` / `q_sample` path is wrong; see §0.

### Step 1 — Confirm config and checkpoint

- [ ] `yoda_checkpoint` is `null` (or unset) so you are not loading a broken fine-tuned adapter.
- [ ] `wan21_dir` points at a **verified** WAN2.1 tree (same as Kenobi `checkpoint_dir`).
- [ ] `scheduling_mode=full_sequence`, `context_frames=0`, `history_guidance=vanilla`, `history_guidance_scale=5.0`.

**Quick test:** Temporarily set `inference.total_frames=17`, `inference.sampling_steps=10`, smaller resolution — faster iteration.

### Step 2 — Reproducibility

- [ ] Fixed `seed` (Yoda uses a generator on the DiT device for initial noise).
- [ ] Disable non-deterministic CUDA paths if you need step-by-step comparison (`cudnn.deterministic`, etc.).

### Step 3 — Scheduling matrix sanity

Inspect `generate_scheduling_matrix` in [`holocron/holocron/diffusion_forcing/scheduling.py`](../../holocron/holocron/diffusion_forcing/scheduling.py) for `full_sequence`:

- With `context_frames=0`, every column (frame) should show the **same** sequence of levels from `timesteps-1` down toward clean.
- [ ] Log or assert: `sched[step].unique().numel() == 1` for rows where all frames are generative (no context columns forced to `-1`).

**If rows differ per frame when context is 0:** Bug in matrix generation or wrong `context_frames` / mask.

### Step 4 — History guidance with zero context

In the history-axis CFG composer, now [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../../holocron/holocron/diffusion_forcing/additive_cfg.py), the legacy `HistoryGuidanceManager.prepare` only rewrote `from_k` on **context** positions when `num_hist >= 2`. With `context_mask` all zeros, **no position is context**, so `from_k` should be **unchanged** across the two conditions except for batch duplication.

- [ ] After `prepare`, check `from_k_exp[0]` equals `from_k_exp[1]` element-wise for context_frames=0 (same for `to_k_exp`).

**If they differ:** Unexpected `context_mask` or bug in prepare.

### Step 5 — CFG composition

- [ ] With vanilla HG, `compose` should implement `w * cond - (w-1) * uncond`. Log one step’s `pred[0::2]` (uncond rows) vs `pred[1::2]` (cond rows) and the combined result.

**If prompt is ignored:** Often `history_guidance=none` was used (single forward, no CFG) or `history_guidance_scale` is 1.0.

### Step 6 — Single DiT forward parity (optional, strong test)

Goal: same latent `z`, same **global** timestep as Kenobi, same text — **WanDiTModel.backbone** vs **WanDiTBackboneDF** outputs should be close (allow small float noise).

1. Load Kenobi `WanDiTModel` and Yoda pipeline’s adapter backbone path from the **same** `diffusion_pytorch_model` weights.
2. Build `z` with shape `[1, C, T_lat, H_lat, W_lat]`, pick integer `k` in `[0, timesteps-1]`.
3. Kenobi: call `dit(x, timesteps=t_tensor, ...)` with scalar timestep.
4. Yoda: call adapter with `from_k` = `k` broadcast to `[1, T_lat]` (and matching `to_k` / training convention used in `forward`).

- [ ] Compare outputs with `torch.allclose(..., rtol=..., atol=...)`.

**Large divergence:** Bug in `WanDiTBackboneDF.forward` vs standard backbone (time embedding, modulation, or patchify).

### Step 7 — Euler step vs UniPC (expect mismatch)

Even if Step 6 passes, **full trajectories** will differ from Kenobi because of UniPC vs Euler.

**Possible follow-up:** Add an optional code path in Yoda to call the same scheduler as Kenobi for baseline validation only (feature work, not required for this doc).

### Step 8 — VAE round-trip (sanity)

Encode a real video with the same VAE, decode — should look normal. If only generated latents fail, keep focus on DiT side.

---

## 5. Automated tests

| Location | What it covers |
|----------|----------------|
| [`tests/yoda/test_pipeline_wan21_unified.py`](../../tests/yoda/test_pipeline_wan21_unified.py) | Baseline composition preserves `z`; cond/uncond match with no context; context path resamples; conditional mode skips `q_sample`. |
| [`tests/yoda/test_integration.py`](../../tests/yoda/test_integration.py) | End-to-end integration including `prepare` + short denoise loop. |
| [`tests/yoda/test_backbone_parity.py`](../../tests/yoda/test_backbone_parity.py) | Single forward parity: `WanDiTBackbone` vs `WanDiTBackboneDF` with shared weights and identical inputs (requires GPU + pretrained weights). |

**Future additions:**

| Test | Idea |
|------|------|
| `test_scheduling_full_sequence_uniform` | For `context_frames=0`, all frames equal per row in the matrix. |
| `test_compose_matches_cfg_formula` | Random tensors: `compose` equals `uncond + w*(cond-uncond)`. |

---

## 6. Related files

| File | Role |
|------|------|
| [`yoda/config/wan21/inference_baseline.yaml`](../config/wan21/inference_baseline.yaml) | Baseline Hydra config |
| [`yoda/scripts/generate_yoda.py`](../scripts/generate_yoda.py) | CLI entry |
| [`yoda/models/wan21/pipeline.py`](../models/wan21/pipeline.py) | `YodaT2V.generate`, `_run_denoise_unified` |
| [`holocron/holocron/diffusion_forcing/scheduling.py`](../../holocron/holocron/diffusion_forcing/scheduling.py) | `generate_scheduling_matrix` |
| [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../../holocron/holocron/diffusion_forcing/additive_cfg.py) | `AdditiveCFG` (replaces `prepare` / `compose`) |
| [`holocron/holocron/modules/transformer/dit_block.py`](../../holocron/holocron/modules/transformer/dit_block.py) | `GenericDiTTransformerBlock` modulation (§0b fix) |
| [`kenobi/models/wan21/want2v.py`](../../kenobi/models/wan21/want2v.py) | Reference sampling loop |
| [`main.py`](../../main.py) | Kenobi CLI |

---

## 7. Changelog note

If `inference.guide_scale` is later wired into `_sample_sequence` (or merged with history guidance), update §3.3 and the baseline YAML comments so a single knob controls text CFG for the baseline case.
