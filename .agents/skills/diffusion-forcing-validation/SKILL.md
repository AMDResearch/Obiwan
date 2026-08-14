---
name: diffusion-forcing-validation
description: >-
  Staged-gate methodology for validating a diffusion-forcing (DF)
  inference pipeline. Covers the four canonical gates (G0 latent parity,
  G0-visual MP4, G1 single-window pyramid AR, G2 multi-window
  streaming), parity-smoke script templates, acceptance criteria
  templates, and a debug playbook mapping observed symptoms (collapsed
  video, huge latent diff, NaN/Inf, missing renoise) to the four
  inference-skill gotchas. Use when validating a DF pipeline, debugging
  collapsed output, deciding whether a LoRA is ready to ship, or
  comparing against a kenobi-style baseline. Read
  diffusion-forcing-inference for the implementation context first.
---

# Diffusion-Forcing Validation: Staged Gates, Parity Smoke, Debug Playbook

## When to invoke

- A DF inference pipeline (per the `diffusion-forcing-inference`
  skill) is built and you need to prove it works.
- A LoRA is trained and you need to decide if it's shippable
  (v1 = text-CFG only; v2 = with HG-aware augmentation).
- Inference output is collapsed / NaN / visibly worse than baseline
  and you need a structured debug path.
- You're refactoring an existing DF pipeline and need a regression
  gate (e.g. "does the new unified loop match the old two-mode
  loop's output?").

This skill assumes the pipeline + adapter exist. It is the empirical
counterpart to the design + implementation skills: gates, scripts,
playbooks.

## The four-gate methodology

DF pipelines have **four canonical gates**, each exercising a
different code path and answering a different question. Run them in
order; later gates depend on earlier ones passing.

```mermaid
flowchart LR
  G0["G0: Latent parity<br/>(10 steps, small)<br/><br/>vs scalar-UniPC baseline"]
  G0v["G0-visual: Column-uniform MP4<br/>(50 steps, full size)<br/><br/>End-to-end at stagger=0"]
  G1["G1: Single-window pyramid AR<br/>(50 steps, full size)<br/><br/>End-to-end at stagger=1"]
  G2["G2: Multi-window streaming<br/>(50 steps × N windows)<br/><br/>Sliding window at stagger=1"]

  G0 --> G0v
  G0v --> G1
  G1 --> G2
```

| Gate | Settings | Pass criteria | Wall-clock |
|---|---|---|---|
| **G0** parity smoke | `stagger=0, w_text=5, w_hist=0`, 10 steps, small (e.g. 21 frames @ 480×272) | `parity_diff.json: max_abs_diff < atol` AND exit 0 | ~3-15 min |
| **G0-visual** | Same as G0, but production size + steps (e.g. 81-121 frames @ full res, 50 steps) | Valid MP4; visual check shows coherent output | ~3-5 min |
| **G1** single-window AR | `stagger=1, w_text=5, w_hist=0`, production size + steps | Valid MP4 (no NaN/Inf, no uniform-color collapse); visually similar to G0-visual | ~3-5 min |
| **G2** multi-window streaming | `stagger=1, w_text=5, w_hist=0, sliding_window=true, total_frames>>window_frames` | Valid MP4 across all windows; `boundary_frames_check.json` shows acceptable handoff | ~10-30 min |

If your pipeline uses `history_cfg_scale > 0` (requires v2 LoRA per
the training skill), add a fifth gate:

| Gate | Settings | Pass criteria |
|---|---|---|
| **G3** HG-axis | `stagger=1, w_text=5, w_hist=2`, production size + steps, **with v2 LoRA loaded** | Valid MP4 that visibly differs from G1's output (proves the HG-axis is contributing); no collapse |

## Gate G0: Latent parity smoke

**Question this gate answers**: does my unified pipeline at
`(stagger=0, w_text=W, w_hist=0)` reduce to the kenobi-style scalar
baseline within the documented parity ceiling?

### Setup

Run two pipelines side-by-side with identical seed, prompt, image,
and config:

- **Yoda side**: your unified pipeline at `stagger=0,
  w_text=5, w_hist=0, sample_solver="unipc"`.
- **Kenobi side**: the reference scalar-UniPC + plain text-CFG
  pipeline (the "before" of your refactor).

Monkey-patch `_decode_to_video` on both to return the pre-VAE-decode
latent instead. Compare element-wise.

### Expected parity ceiling

The unified pipeline cannot match scalar UniPC bit-for-bit at
`stagger=0` because of the integer-level vs float-linspace schedule
mismatch (see architecture skill §"Known parity ceilings"). The
ceiling scales with `S` (sampling steps):

| T | S | shift | Expected `max_abs_diff` |
|---|---|---|---|
| 1000 | 10 | 5 | ~3.7 |
| 1000 | 50 | 5 | ~5.0 |
| 1000 | 100 | 5 | ~6-8 |

**Set `parity.atol` to absorb this**. For the obiwan Wan2.2 case,
`atol=5.0` works for both 10-step and 50-step runs. For tighter
parity, the "float-typed schedule" refactor is required (future
work).

### Parity smoke script

A complete copy-paste-ready template is at
[`templates/parity_smoke.py`](templates/parity_smoke.py). Skeleton:

```python
@hydra.main(config_path="../config", config_name="inference_parity")
def main(cfg: DictConfig):
    parity = cfg.parity
    atol = float(parity.atol)
    rtol = float(parity.rtol)

    image = _load_i2v_image(cfg.inference.image_path)

    yoda_latent = _run_yoda(cfg, image)
    kenobi_latent = _run_kenobi(cfg, image)

    diff = _diff_tensors(yoda_latent, kenobi_latent, atol, rtol)
    out_path = Path(cfg.output_dir) / "parity_diff.json"
    out_path.write_text(json.dumps({**diff, "atol": atol}, indent=2))

    if not diff["shape_match"]:
        logger.error("SHAPE MISMATCH"); sys.exit(2)
    if not diff["allclose_at_atol"]:
        logger.error("PARITY FAILED: max_abs_diff=%g > atol=%g",
                     diff["max_abs_diff"], atol)
        sys.exit(3)
    logger.info("PARITY PASSED")
```

### Acceptance criterion (one JSON line)

```json
{
  "max_abs_diff": 3.6997,
  "mean_abs_diff": 0.1440,
  "allclose_at_atol": true,
  "atol": 5.0,
  "rtol": 0.001,
  "shape_match": true
}
```

The crucial flag is `allclose_at_atol: true`. The diff numbers are
diagnostic; the gate is the boolean.

## Gate G0-visual: Column-uniform MP4

**Question**: does the unified pipeline at production settings
(`stagger=0`, 50+ steps, full resolution) produce coherent video?

This gate exists because G0 only tests 10 steps at small
resolution. At production scale, you might hit issues that the smoke
doesn't surface: VAE decode artifacts, memory pressure causing
silent OOM-fallback, etc.

### Setup

Same `stagger=0, w_text=5, w_hist=0` settings as G0, but:

- `frame_num` = production value (e.g. 81 for Wan2.1, 121 for
  Wan2.2)
- `size` = production resolution (e.g. 832×480 for Wan2.1,
  1280×704 for Wan2.2)
- `sampling_steps` = production value (e.g. 50)

### Acceptance

Job exit 0, MP4 written, visual check passes:

- No NaN/Inf (auto-checked by the pipeline's `debug_finite_check` if
  enabled).
- Pixel range within `[-1.05, 1.05]` (slight overshoot is fine).
- Video shows scene matching the prompt; not uniform color; motion
  is plausible (subjective).

For obiwan Wan2.2, the canonical G0-visual run is produced by
[`experiments/yoda/yoda_wan22_full_sequence.yaml`](../../../experiments/yoda/yoda_wan22_full_sequence.yaml).

## Gate G1: Single-window pyramid AR

**Question**: does the pyramid schedule (`stagger=1.0`) work
end-to-end? This is the "new code path" gate — the
`stagger > 0` code path is structurally different from the
column-uniform path (per-frame `step_count`,
`lower_order_initial`, etc.) and only exercised at this gate.

### Setup

Same as G0-visual but with `stagger=1.0`. CFG stays at
`w_text=5, w_hist=0` so the path doesn't depend on a v2 LoRA.

### Acceptance

- Job exit 0, MP4 written.
- No NaN/Inf, pixel range OK.
- Visually similar to G0-visual at the same prompt/seed (no
  uniform-color collapse; motion is plausible).

**Critical**: G1's output is not expected to be tensor-equivalent
to G0-visual. The pyramid schedule produces a different per-frame
denoising trajectory. What you're checking is that "different but
coherent" — not collapsed, not crashed.

For obiwan Wan2.2, the canonical G1 run is produced by
[`experiments/yoda/yoda_wan22_single_window_ar.yaml`](../../../experiments/yoda/yoda_wan22_single_window_ar.yaml).

## Gate G2: Multi-window streaming

**Question**: does sliding-window streaming work? The streaming
outer loop reuses the unified inner loop per window, but adds the
cond_latent inheritance pattern. This is the gate that catches
streaming-specific bugs.

### Setup

`stagger=1.0`, `sliding_window=true`, `total_frames >>
window_frames`. For Wan2.2: `total_frames=241, window_frames=121,
context_frames=1` (2 windows). For Wan2.1: `total_frames=81,
window_frames=17, context_frames=2, overlap_frames=5` (7 windows).

### Acceptance

- Job exit 0, MP4 written.
- `boundary_frames_check.json` shows acceptable handoff (typically
  `handoff_l2 = 0.0` at `context_frames=1` because the inherited
  latent is identical; nonzero values indicate a streaming bug).
- Visually: no discontinuity at window seams; no drift across
  windows; not collapsed.

**A non-obvious quality check**: `handoff_l2 = 0.0` proves
*latent continuity* at the seam, NOT *video quality*. If your output
is collapsed-uniform-color across all windows, handoff_l2 can still
be 0 (since two collapsed-uniform-color latents have zero distance).
Always inspect the MP4 visually; don't ship on handoff_l2 alone.

For obiwan Wan2.2, the canonical G2 run reference was pruned along
with the rest of the pre-May-22 historical run artifacts. The
streaming gate still produces ``output/boundary_frames_check.json``
with ``{"handoff_l2": 0.0, "context_frames": 1}`` on a clean run;
the next time the gate is submitted (via
``hyperdrive run experiments/yoda/yoda_wan22_streaming.yaml``), link
its run directory here as the new canonical reference.

## Multi-pipeline regression

When your DF inference is integrated into a repo with multiple
pipelines (e.g. WAN2.1 + WAN2.2), and you do a refactor that touches
the shared primitives, you need to verify the **other** pipelines
still pass their gates. The strongest possible regression evidence
is **bit-equivalent MP4 output** at fixed seeds.

Pattern from the obiwan holocron-lift PR (Phase 2):

1. Before the refactor: run all gates, archive the output MP4s.
2. After the refactor: re-run all gates with identical seeds.
3. Verify the resulting MP4s are **byte-identical**
   (`sha256sum a.mp4 b.mp4` matches), or for parity gates verify
   `parity_diff.json: max_abs_diff` matches the prior baseline
   bit-for-bit.

If you can't get bit-equivalent outputs but the visual quality is
unchanged, document the rationale (e.g. "the refactor changed
internal float64 → float32 in step X; the latent diff is 1e-6 vs
the prior baseline, MP4 is visually identical").

The obiwan holocron-lift example: all 4 Wan2.1 MP4s were
byte-identical to the pre-lift outputs, and Wan2.2's
`max_abs_diff = 3.6997` matched the pre-lift baseline bit-for-bit.

## v1 LoRA vs v2 LoRA: which gate to run

Critical decision matrix:

| LoRA recipe | Run G0, G0-visual, G1, G2 at... | Skip... |
|---|---|---|
| **No LoRA** (base model + adapter) | `text_cfg_scale=5, history_cfg_scale=0` | G3 (HG-axis); base model never works at `w_hist > 0` |
| **v1 LoRA** (per-frame independent noise only) | Same as above | G3 (HG-axis); v1 was not trained for renoised-context inputs |
| **v2 LoRA** (with HG-aware augmentation) | Same as above **plus** G3 at `text_cfg_scale=5, history_cfg_scale=2` | Nothing |

Why this matters: if you run G3 on a v1 LoRA, the gate will fail
(collapsed output) and you'll think something is broken — when in
fact the v1 LoRA was correctly trained without HG-aware
augmentation and should not be expected to support `w_hist > 0`.
This is a documented design constraint, not a bug. See the
training skill's "v1 vs v2 LoRA recipe" comparison.

## Debug playbook

When a gate fails, the symptom usually maps to one of the four
inference-skill gotchas (or one of the training-skill gotchas).

### Symptom: G0 parity diff is wildly larger than expected (>10 latent atol)

Likely cause: **Gotcha 1 (timestep convention)**. The DiT is
receiving raw integer schedule levels instead of shifted-sigma
timesteps.

Fix: verify the unified loop computes
`t_per_frame_full = scheduler.sigmas * num_train_timesteps` **once**
after `set_timesteps_vectorized`, and passes `t_per_frame_full[s]`
(not `sched[s]`) to `forward_fn` inside the loop.

Worked example: obiwan PR #56 commit
`526beb6` reduced parity diff from 8.33 → 3.70.

### Symptom: G1 or G2 output is collapsed-uniform-color on base Wan 2.2 (or your equivalent base model)

Likely cause: **Gotcha 2 (renoise gate)**. The AdditiveCFG is
renoising the context slot even at `w_hist=0`, putting both
`eps_uncond` and `eps_text` on an OOD input distribution. CFG
amplifies the garbage.

Fix: verify `AdditiveCFG.__call__` gates renoising on
`w_hist > 0` only, NOT on `(w_text > 0 or w_hist > 0)`.

Worked example: obiwan PR #56 commit
`b317154`. This single fix turned Stage 1 / Stage 2 from collapsed
to coherent (after Gotcha 1 was also fixed).

### Symptom: Output differs from kenobi baseline at column-uniform when prompt has unusual length

Likely cause: **Gotcha 3 (T5 padding)**. The unified loop is padding
T5 embeddings to L_max before passing to the DiT, putting zero-vector
tokens in the cross-attention input.

Fix: pass `context_cond[0].unsqueeze(0).to(dit_dev)` directly
without any padding. The DiT handles its own max_seq_len padding
internally.

Worked example: obiwan PR #56 commit `6aac83e`.

### Symptom: Job exits 1 at image-loading time with `decode_jpeg: torchvision not compiled with libjpeg support`

Likely cause: **Gotcha 4 (env fallback)**. The cluster's
torchvision was built without libjpeg.

Fix: add a PIL fallback in `_load_i2v_image`. See
[`templates/parity_smoke.py`](templates/parity_smoke.py) for the
canonical pattern. Worked example: obiwan PR #56 commit `75601b9`.

### Symptom: Training job exits 1 with `RuntimeError: Expected all tensors to be on the same device` from inside text encoder

Likely cause: **Training Gotcha A (T5 device mismatch)**. The text
encoder is on CPU but you're passing the DiT device.

Fix: call `text_encoder(prompts, device=text_encoder.device)`
(its own CPU device), then move embeddings to DiT device after the
encode call. Worked example: obiwan PR #57 commit `8b04208`.

### Symptom: G0 passes but G1 fails

If G0 passes (`stagger=0` works) but G1 fails (`stagger=1` fails),
the bug is in the **vector UniPC pyramid path** specifically.
Common causes:

- Per-frame `step_count` not tracked correctly; some frames hit the
  order-2 corrector with stale ring-buffer state.
- `active_mask` computation is buggy; done or not-started frames
  are getting updates.
- Per-frame `lower_order_initial` not triggering on first step.

Run the vector UniPC unit tests
([`tests/holocron/test_unipc_vectorized.py`](../../../tests/holocron/test_unipc_vectorized.py))
in isolation. If those pass, the bug is in the pipeline integration
(probably how `step_count` is initialized or passed in).

### Symptom: G2 streaming passes per-window but visible discontinuity at the seam

Likely cause: **`_get_cond_for_window` returns the wrong slot**.
You're handing window N+1 a fresh image latent or zero latent
instead of `prev_window.latent[:, -context_frames:]`.

Fix: see the inference skill's "Streaming pattern" section. The
inherited cond_latent must be the **last** temporal slot of the
previous window, not anything derived from the original input image.

If the handoff is correct but the visible discontinuity remains, the
issue is that the model is not trained for streaming-aware handoffs.
Consider:

- Lowering `text_cfg_scale` (high CFG amplifies window boundaries).
- Increasing window overlap (`overlap_frames`).
- Training a v2 LoRA with streaming-aware augmentation (see the
  training skill's "streaming-aware training" section).

### Symptom: G3 (HG-axis) fails on v1 LoRA

Likely cause: **You're trying to use HG on a v1 LoRA**. This is a
known limitation, not a bug. See "v1 LoRA vs v2 LoRA" above.

Fix: either (a) accept that v1 LoRA supports text-CFG only and drop
G3 from your gate suite, or (b) train a v2 LoRA with HG-aware
augmentation per the training skill.

## Cluster orchestration

For obiwan, gates are submitted via Hyperdrive:

```bash
# Submit all gates in parallel when the cluster has the nodes for it
hyperdrive run experiments/yoda/yoda_wan22_parity_smoke.yaml
hyperdrive run experiments/yoda/yoda_wan22_full_sequence.yaml
hyperdrive run experiments/yoda/yoda_wan22_single_window_ar.yaml
hyperdrive run experiments/yoda/yoda_wan22_streaming.yaml -t 2:00:00
```

For a different cluster (SLURM-based or otherwise), the experiment
YAML structure is:

```yaml
# experiments/your_model/your_pipeline_g0_parity_smoke.yaml
experiment:
  name: "your-pipeline-parity-smoke"
  description: "G0: 10-step parity vs reference baseline"
  tags: [validation, df, parity]

task:
  script: "your_repo/scripts/parity_smoke.py"
  config_name: "inference_parity_yourpipeline"
  overrides:
    # Gate-specific overrides; defaults come from the config.

cluster: your_cluster_name
resources:
  partition: "your_gpu_partition"
  time_limit: "0:30:00"
```

If you don't have a cluster orchestrator, just call the script
directly:

```bash
python your_repo/scripts/parity_smoke.py --config-name=inference_parity_yourpipeline
```

## Acceptance criteria template

Use this as the "Definition of Done" checklist when shipping a DF
pipeline:

```markdown
## Acceptance criteria

All of:

1. **G0 PASS**: `parity_diff.json: allclose_at_atol = true` with
   the documented atol ceiling.
2. **G0-visual PASS**: production-scale MP4 at `stagger=0` is
   coherent (visual check + finite-value automation).
3. **G1 PASS**: production-scale MP4 at `stagger=1` is coherent
   (visually similar to G0-visual at the same prompt).
4. **G2 PASS**: streaming MP4 across multiple windows is continuous
   (no visible seam, no collapse, `boundary_frames_check.json`
   acceptable).
5. **G3 PASS** (v2 LoRA only): production-scale MP4 at
   `(stagger=1, w_text=5, w_hist=2)` with v2 LoRA loaded is
   meaningfully different from G1 output (proves HG-axis is
   contributing) and not collapsed.
6. **Unit tests PASS**: `pytest tests/your_pipeline/ tests/holocron/`
   green (~100 tests after adding the primitive + integration suites).
7. **Bit-equivalent regression** (multi-pipeline repos): pre-existing
   gate outputs are byte-identical to the post-refactor outputs.
```

## Reference implementation pointers

| Component | obiwan file |
|---|---|
| Parity smoke script (Wan2.2) | [`yoda/scripts/parity_smoke.py`](../../../yoda/scripts/parity_smoke.py) |
| Parity smoke config | [`yoda/config/wan22/inference_parity.yaml`](../../../yoda/config/wan22/inference_parity.yaml) |
| G0 experiment YAML | [`experiments/yoda/yoda_wan22_parity_smoke.yaml`](../../../experiments/yoda/yoda_wan22_parity_smoke.yaml) |
| G0-visual experiment YAML | [`experiments/yoda/yoda_wan22_full_sequence.yaml`](../../../experiments/yoda/yoda_wan22_full_sequence.yaml) |
| G1 experiment YAML | [`experiments/yoda/yoda_wan22_single_window_ar.yaml`](../../../experiments/yoda/yoda_wan22_single_window_ar.yaml) |
| G2 experiment YAML | [`experiments/yoda/yoda_wan22_streaming.yaml`](../../../experiments/yoda/yoda_wan22_streaming.yaml) |
| Wan2.1 equivalents | [`experiments/yoda/yoda_wan21_*.yaml`](../../../experiments/yoda/) |
| DF unification design + gate rationale | [`docs/design/diffusion_forcing_unification.md`](../../../docs/design/diffusion_forcing_unification.md) |
| Cross-model unification audit (gate replay, bit-equivalent regression) | [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md) |

A copy-paste-ready parity smoke template is at
[`templates/parity_smoke.py`](templates/parity_smoke.py); a sample
staged-gate experiment YAML is at
[`templates/staged_gates_template.yaml`](templates/staged_gates_template.yaml).

## Quality checks

- [ ] G0 atol is set above the documented integer-level parity
      ceiling for your `T, S, shift` combination (not the original
      `1e-4` aspirational value).
- [ ] G0 exit code, JSON `allclose_at_atol` flag, and JSON
      `max_abs_diff` value all written to the run dir for forensics.
- [ ] G0-visual / G1 / G2 MP4s inspected by a human before declaring
      pass (visual gates are not automatable on quality alone).
- [ ] G2 `boundary_frames_check.json` inspected; `handoff_l2`
      reported but not the sole quality gate.
- [ ] If running G3: the loaded LoRA is documented as v2 (HG-aware
      augmentation), not v1.
- [ ] Failed gate output kept in `runs/` for forensic value, named
      so it's distinguishable from canonical PASS runs.
- [ ] In multi-pipeline repos: pre-existing gates re-run after any
      refactor touching shared primitives; bit-equivalent outputs
      confirmed.
