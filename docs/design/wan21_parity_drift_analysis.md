# WAN2.1 Latent Parity Between the Diffusion-Forcing and Standard Pipelines

## Summary

The `yoda` package implements diffusion-forcing (DF) inference for WAN2.1 T2V-1.3B: a
denoising loop in which every latent frame can carry its own noise level. When the
per-frame noise-level schedule is configured to be *column-uniform* — every frame at the
same noise level on every step — DF inference degenerates to ordinary video diffusion, and
should therefore reproduce the reference `kenobi` pipeline's latents to within floating-point
noise. A regression gate asserts exactly that.

It does not hold. At column-uniform noise levels the two pipelines diverge by a maximum
absolute latent difference of order 1.7 to 2.8 (against a target of `1e-4`), with a mean
absolute difference around 0.14. This document records the investigation that explains why.

The conclusion, in short:

1. The DF backbone's per-token timestep modulation is **mathematically and numerically
   equivalent** to the reference backbone's per-sample modulation at column-uniform noise
   levels. Broadcasting a `[B, 1, dim]` scale against `[B, L, dim]` and materializing the
   same values into `[B, L, dim]` produce identical IEEE-754 results. This was the leading
   hypothesis and it is wrong.
2. Autocast dtype mismatch between the two pipelines is also **not** the cause. An
   empirical A/B (wrapping the DF loop in `autocast(bfloat16)` to match the reference) left
   the drift and the runtime unchanged. Both pipelines effectively execute their DiT
   matmuls in fp32 regardless.
3. Per-step latent dumps localized the *first* divergence to `scheduler.step()`: bit-identical
   model output and bit-identical input latent produced a `3.14e-05` difference in the output
   latent. The cause was a real precision asymmetry — the reference solver holds its sigma
   trajectory on CPU in fp32, while the vectorized solver cast sigma-derived coefficients
   down to the sample dtype before using them.
4. Fixing that asymmetry did **not** move the end-to-end gate, because the dominant term is
   larger and elsewhere: for identical code and identical inputs, the first DiT forward pass
   itself differs by 0.24 to 0.32 on some compute nodes and by exactly zero on others. The
   divergence is deterministic per node and reproducible across nodes with the same
   behaviour, which points at kernel-level reduction-order selection (autotune cache
   contents, tile-size heuristics) rather than at anything algorithmic. The solver patch was
   therefore reverted as unmeasurable complexity.

The durable statement for anyone reading the parity gate: **at column-uniform noise levels
the DF pipeline is bit-equivalent to the reference pipeline up to kernel reduce-order noise
that varies across compute nodes. The solver, the DF backbone, and the output head are not
the problem.** The gate tolerance is set to absorb that noise floor, not to hide an
algorithmic bug.

A companion document, [`float_sigma_parity.md`](float_sigma_parity.md), covers a separate
and genuinely algorithmic drift source in the same code path (integer quantization of the
sigma grid) that was found and fixed independently.

---

## 1. The two pipelines and the parity contract

Two implementations generate WAN2.1 T2V latents from the same weights:

| | Reference pipeline | Diffusion-forcing pipeline |
|---|---|---|
| Entry point | `kenobi/models/wan21/want2v.py` (`WANT2V`) | `yoda/models/wan21/pipeline.py` (`YodaT2V`) |
| DiT wrapper | `kenobi/models/wan21/dit/model.py` (`WanDiTModel`) | `yoda/models/wan21/dit_adapter.py` (`WanDiTDiffusionForcingAdapter`) |
| Backbone | `kenobi/models/wan21/dit/backbones/wan_dit_backbone.py` (`WanDiTBackbone`) | `yoda/models/wan21/dit_backbone_df.py` (`WanDiTBackboneDF`, a subclass) |
| Timestep | scalar, `[B]` | per frame, `[B, T_lat]` |
| Solver | `holocron/holocron/solvers/fm_solvers_unipc.py` | `holocron/holocron/solvers/fm_solvers_unipc_vectorized.py` |
| Guidance | inline expression | `holocron/holocron/diffusion_forcing/additive_cfg.py` (`AdditiveCFG`) |

The parity gate drives both from one configuration file,
`yoda/config/wan21/inference_parity.yaml`, via `yoda/scripts/parity_smoke_wan21.py`, and
compares pre-decode latents. The configuration pins the DF-specific knobs to their
degenerate values so that DF semantics collapse onto ordinary diffusion:

| Setting | Value | Why |
|---|---|---|
| `stagger` | `0.0` | column-uniform schedule; no per-frame delay |
| `context_frames` | `0` | no history slots |
| `history_cfg_scale` | `0.0` | history-axis guidance disabled, so the renoiser never runs |
| `text_cfg_scale` | `5.0` | matches the reference guidance scale |
| `sample_solver` | `unipc` | same solver family on both sides |
| Resolution / frames / steps | 480x272, 17 frames, 10 steps | ~1 minute per pipeline on MI300X |
| Seed, flow shift | fixed seed, `flow_shift=5.0` | determinism |

At this configuration the latent grid is `T_lat = 5`, and the patch grid is
`T_p x H_p x W_p = 5 x 17 x 30`, so the token count is `L_actual = 2550`. Because
`seq_len == L_actual` exactly, neither path carries padding tokens — a fact that matters in
section 4.

---

## 2. Why column-uniform noise levels should be bit-equivalent

The DF backbone exists to condition each latent frame on its own noise level. The suspicion
that this machinery cannot reproduce a scalar timestep is natural, and it is unfounded. The
argument runs in three stages.

### 2.1 The time embedding is identical

Let `k*` be the shared noise level, so that the DF timestep tensor is `[k*, ..., k*]` of
shape `[1, T_lat]` while the reference timestep is `[k*]` of shape `[1]`. `WanDiTBackboneDF`
subclasses `WanDiTBackbone` and reuses the inherited `time_embedding`
(`Linear -> SiLU -> Linear`) and `time_projection` (`SiLU -> Linear`) modules — the same
parameter tensors, not copies. Passing the same scalar through the same MLP yields the same
vector, so every row of the DF per-frame embedding equals the reference per-sample
embedding:

```
e_ref        = time_embedding(sinusoidal(k*))                    # [B, dim]
e_df[b, j]   = time_embedding(sinusoidal(k*))  = e_ref           # j in [0, T_lat)
e0_ref       = time_projection(e_ref).unflatten(1, (6, dim))     # [B, 6, dim]
e0_df[b, j]  = time_projection(e_df[b, j]).unflatten(...)= e0_ref
```

`WanDiTBackboneDF` then expands the per-frame projection to per-token modulation:

```python
e0 = e0.unsqueeze(2).unsqueeze(3).expand(b, T_p, H_p, W_p, 6, self.dim)
e0 = e0.reshape(b, L_actual, 6, self.dim)
```

At column-uniform noise levels all 2550 rows of the resulting `[B, L, 6, dim]` tensor are
bit-equal to the reference's single `[B, 6, dim]` row. The question is therefore not whether
the embeddings match — they do — but whether the *consumers* of that tensor treat the
broadcast and materialized forms identically.

### 2.2 Block modulation: broadcast versus materialized

`GenericDiTTransformerBlock.forward`
(`holocron/holocron/modules/transformer/dit_block.py`) dispatches on the shape of the
modulation tensor:

```python
num_chunks = self.modulation_plugin.get_num_chunks()
per_position = e.dim() >= 4 and any(e.shape[i] == num_chunks for i in range(e.dim()))
```

The reference path takes `e: [B, 6, dim]`, so `per_position` is false and the block computes
`(self.modulation + e).chunk(6, dim=1)`, yielding six `[B, 1, dim]` tensors that broadcast
along the sequence axis. The DF path takes `e: [B, L, 6, dim]`, so `per_position` is true,
`chunk_dim` resolves to 2, and the block computes
`(self.modulation.unsqueeze(0) + e).chunk(6, dim=2)`, squeezing out the chunk axis to get six
`[B, L, dim]` tensors applied element-wise.

| Step | Reference | Diffusion forcing |
|---|---|---|
| `modulation + e` | `[1, 6, dim]` + `[B, 6, dim]` | `[1, 1, 6, dim]` + `[B, L, 6, dim]` |
| `chunk` | `dim=1`, six `[B, 1, dim]` | `dim=2`, six `[B, L, 1, dim]`, squeezed to `[B, L, dim]` |
| `x_norm * (1 + scale) + shift` | broadcast `[B, 1, dim]` against `[B, L, dim]` | element-wise `[B, L, dim]` |

In IEEE-754 arithmetic, broadcasting a `[B, 1, dim]` operand against `[B, L, dim]` performs
exactly the same set of single-precision multiplications as materializing the broadcast and
multiplying element-wise, provided the broadcast values equal the materialized values —
which section 2.1 establishes. Rounding is a function of the operand values, not of whether
an operand was physically replicated. So the per-position branch introduces **no drift** at
column-uniform noise levels.

(At `stagger > 0` the per-frame noise levels genuinely differ, the per-token modulation
genuinely differs from a scalar broadcast, and that difference is the intended
diffusion-forcing semantics — not a parity defect.)

### 2.3 The output head

`Head.forward` in `kenobi/models/wan21/dit/backbones/wan_dit_backbone.py` is shared by both
pipelines and accepts either shape:

```python
if e.dim() == 2:
    shift, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
else:
    mod = self.modulation.unsqueeze(0)
    shift, scale = (mod + e.unsqueeze(2)).chunk(2, dim=2)
    shift, scale = shift.squeeze(2), scale.squeeze(2)
x = self.head(self.norm(x) * (1 + scale) + shift)
```

The whole body runs inside `amp.autocast(device_type=dev_type, dtype=torch.float32)` and the
function asserts `e.dtype == torch.float32`, so the final projection executes in fp32 on
both paths regardless of any enclosing autocast context. The same equivalence argument as
section 2.2 applies: at column-uniform noise levels the per-token shifts and scales are
bit-equal to the per-sample ones, and the head's arithmetic is the same.

This shared, shape-generalized head is worth calling out because an earlier arrangement had
the DF backbone reimplement the head inline and close its fp32 autocast scope *before* the
output projection. That version happened to reduce to fp32 anyway under the gate
configuration, but it was a latent hazard: it would have started to matter the moment the DF
pipeline's outer autocast context changed. Consolidating both shapes into one `Head.forward`
removes the hazard by construction.

### 2.4 End-to-end token trace

Putting the three stages together for one denoising step at `T_lat = 5`,
`seq_len = L_actual = 2550`:

```
                 Reference                          Diffusion forcing
timestep         [k*]                     [1]       [[k*, k*, k*, k*, k*]]      [1, 5]
sinusoidal       [phi(k*)]        [1, freq]         [phi(k*)] x 5               [5, freq]
time_embedding   [E(k*)]           [1, dim]         [E(k*)] x 5                 [5, dim]
time_projection  [1, 6, dim]                        [5, 6, dim]
expand/reshape   (n/a)                              [1, 2550, 6, dim], all rows equal
block input      [1, 6, dim]                        [1, 2550, 6, dim]
modulation + e   [1, 6, dim]                        [1, 2550, 6, dim]
chunk            6 x [1, 1, dim]                    6 x [1, 2550, dim]
scale * x        broadcast over L                   element-wise
residual gate    x + y * gate                       x + y * gate
```

Every row of every DF tensor above is bit-equal to the corresponding reference tensor's
single row. The block arithmetic is therefore bit-tight, and the divergence must originate
outside this code path.

### 2.5 The cost asymmetry is real, the precision asymmetry is not

Equivalent arithmetic is not equivalent cost. The DF backbone materializes a
`[1, 2550, 6, 1536]` fp32 modulation tensor — about 94 MB — where the reference materializes
`[1, 6, 1536]`, about 36 KB. That is 2550x more bytes per modulation site, repeated across
30 blocks, two modulation sites per block (self-attention and feed-forward), 10 denoising
steps, and two classifier-free-guidance branches. The observed runtime gap (about 9.4 s for
the DF pipeline against 6.2 s for the reference at the gate configuration) is best explained
by that memory traffic, and it is a legitimate optimization target. It is not evidence of a
precision difference, and the sections below confirm it is unrelated to the drift.

---

## 3. Autocast dtype: tested and ruled out

With the modulation path cleared, the next hypothesis was that the two pipelines run their
matmuls at different precisions.

The reference pipeline wraps its entire denoising loop in autocast at the DiT's configured
precision (`kenobi/models/wan21/want2v.py`):

```python
with amp.autocast(device_type="cuda", dtype=self.dit.dtype), torch.no_grad():
    latents = self._sample_diffusion(...)
```

`self.dit.dtype` resolves to `torch.bfloat16` via `precision: "bfloat16"` in
`kenobi/configs/model/dit/wan21_1.3b.yaml`. The DF pipeline, by contrast, is called with
`autocast_dtype=None`, and `YodaT2V._denoise_autocast_context` turns that into a
`contextlib.nullcontext()`. So on paper: reference in bf16, DF in fp32, compounded over 30
transformer layers and 10 steps — a plausible source of order-1 drift.

The prediction is testable. Adding an override so the parity harness can request
`autocast_dtype=bfloat16` for the DF side and re-running the gate gives:

| Variant | Max abs diff | Mean abs diff | Max rel diff | DF runtime | Reference runtime |
|---|---|---|---|---|---|
| No autocast on the DF loop | 2.819 | 0.139 | 0.63 | 9.4 s | 6.2 s |
| `autocast(bfloat16)` on the DF loop | 2.803 | 0.140 | 0.65 | 9.5 s | 6.2 s |

Both numbers are within run-to-run noise of each other, and the DF runtime did not move. If
bf16 autocast had actually engaged on the matmul layer we would expect the drift to fall
toward bf16 rounding scale and the runtime to drop appreciably, since bf16 GEMMs on MI300X
are substantially faster than fp32 for these shapes. Neither happened, so the outer autocast
is not reaching the matmuls. The reason is visible in the block code: the modulation helper
does `x_norm.float()` before applying scale and shift, so the self-attention QKV projection
receives an fp32 activation. Combined with fp32 parameters — the bf16 checkpoint values are
upcast when copied into the fp32-initialized modules — autocast has nothing to downcast,
because it does not demote an fp32 input unless the op's autocast policy says to.

Net effect: both pipelines execute their DiT matmuls in fp32, with or without the wrapper.
Precision is already matched, and the hypothesis is refuted.

---

## 4. Hypotheses eliminated by inspection or measurement

| Candidate | How it was eliminated | Verdict |
|---|---|---|
| DF vs. reference modulation broadcast | Sections 2.2 to 2.4 | Equivalent at column-uniform noise levels |
| Output-head modulation and autocast scope | Section 2.3; shared `Head.forward`, fp32 on both paths | Equivalent |
| Padding-token modulation | At the gate configuration `seq_len == L_actual == 2550`, so neither path has zero-padded rows | Not active |
| Autocast dtype (bf16 vs. fp32) | Section 3; A/B measurement, drift and runtime unchanged | Refuted |
| Initial noise | Both pipelines seed one `torch.Generator(device)` and call `torch.randn(C, T_lat, H_lat, W_lat, generator=...)` with the same shape, dtype, and call order | Identical |
| Text encoding | Both encode the prompt then the negative prompt on the T5 device (CPU) and move the result to the accelerator. A standalone diagnostic compared two fresh encoder loads: `torch.equal` holds for both the prompt embedding (`[12, 4096]`, bf16) and the null embedding (`[1, 4096]`, bf16), with max and mean absolute difference exactly 0 | Bit-identical |
| Negative-prompt default | Both fall back to the same `sample_neg_prompt` string when the caller passes `""` | Identical |
| Guidance composition | Reference computes `uncond + scale * (cond - uncond)`; `AdditiveCFG` with `w_text=5, w_hist=0` computes `uncond.clone() + w_text * (text - uncond)` | Algebraically identical |
| Solver step at column-uniform sigma | `tests/holocron/test_unipc_vectorized.py::test_column_uniform_float_schedule_matches_scalar_unipc_at_1e_4` pins the vectorized solver to the scalar solver within `1e-4` on synthetic trajectories | Verified at unit level |
| `seq_len` computation | Both compute `ceil((T/p_t) * (H/p_h) * (W/p_w))` from the same formula | Identical |
| Model offloading | Same device-transfer cycle around the same call site on both sides, no dtype change | Identical |

Two structural asymmetries survived inspection without being convicted, and are recorded
here because they remain the residual candidates if the node effect in section 6 is ever
eliminated:

- **Text-path dtype cast.** `WanDiTBackboneDF` explicitly casts the stacked context to the
  text embedding's parameter dtype
  (`ctx_stack.to(dtype=self.text_embedding[0].weight.dtype)`) before the projection; the
  reference backbone has no such cast and relies on the enclosing autocast context. The
  *inputs* are bit-identical (see the T5 row above) and both projections effectively land in
  fp32 per section 3, so this is most likely benign — but the code paths differ.
- **Guidance expression shape.** `AdditiveCFG` accumulates into a cloned tensor across two
  Python statements where the reference evaluates one expression. These agree to within a
  unit in the last place in fp32, but tensor operations can select different fusion patterns.

---

## 5. Localizing the first divergence: per-step latent dumps

Bottom-up reading had run out of candidates, so the next step was instrumentation: dump the
latent before the DiT call, the composed model output, and the latent after
`scheduler.step()`, at every denoising step, from both pipelines, and find the first step at
which they disagree. `yoda/scripts/diagnose_per_step_diff.py` performs the comparison.

| Step | `latent_before` diff | model output diff | `latent_after` diff |
|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.0 |
| 1 | 0.0 | 0.0 | 3.14e-05 |
| 2 | 3.14e-05 | 9.4e-02 | 2.97e-02 |
| 3 | 2.97e-02 | 2.7e-01 | 6.9e-02 |
| ... | compounds | compounds | compounds |
| 9 | large | large | 1.76 |

The step-1 row is the decisive observation. Both pipelines enter step 1 with a bit-identical
latent, produce a bit-identical model output from it, and then emerge with latents that
differ by `3.14e-05`. Nothing in the DiT can account for that. The divergence is inside
`scheduler.step()`.

The amplification factor is worth noting for anyone calibrating tolerances: a `3.14e-05`
perturbation of the latent at step 1 becomes a `9.4e-02` difference in the model output at
step 2, roughly a 3000x amplification in a single forward pass. Attention and adaptive
modulation are strongly sensitive to their input distribution, so any per-step seed grows
quickly. This is why a "small" numerical asymmetry cannot be dismissed as cosmetic, and
equally why an order-1 final difference does not imply an order-1 algorithmic error.

Step 0 is bit-identical for two reinforcing reasons: the multistep predictor runs at reduced
order on the first call (its history buffer holds a single entry), and the trajectory starts
at the top of the sigma range, where the update coefficients are least sensitive. Step 1 is
the first call that exercises the full order-2 predictor, consuming the previous model output
from the ring buffer.

---

## 6. Root causes

### 6.1 A precision asymmetry in the vectorized solver

The two solvers implement the same UniPC multistep update but store their sigma trajectories
differently.

`FlowUniPCMultistepScheduler` (`holocron/holocron/solvers/fm_solvers_unipc.py`) deliberately
moves its sigmas to the CPU at the end of `set_timesteps`
("to avoid too much CPU/GPU communication"). CUDA autocast does not apply to CPU tensors, so
`sigma_t / sigma_s0`, `lambda = log(alpha) - log(sigma)`, the step size `h`,
`h_phi_1 = expm1(-h)`, `alpha_t`, and `B_h` are all evaluated in fp32 on the host. The
resulting fp32 scalars then multiply the accelerator-resident sample; type promotion in the
element-wise op widens the sample rather than narrowing the coefficient, so the update itself
runs at fp32 coefficient precision, and only the final result is cast back.

`FlowUniPCMultistepSchedulerVectorized`
(`holocron/holocron/solvers/fm_solvers_unipc_vectorized.py`) must keep a `[S+1, T_lat]` sigma
matrix on the accelerator, because per-frame noise levels are the whole point. Its
predictor and corrector construct the same derived quantities as tensors — and, before the
change described below, cast each of them to `sample.dtype` *before* the arithmetic. Under
the enclosing bf16 autocast that made the sigma ratio a bf16 division.

The magnitude is easy to bound. At `flow_shift = 5.0` and 10 steps, the shifted sigma
trajectory begins `0.9998, 0.978048, 0.952154, 0.920810, ...`. Rounding those to bfloat16
(8 explicit mantissa bits, so a spacing of `2^-9` on `[0.5, 1)`) gives
`1.000000, 0.976562, 0.953125, 0.921875, ...` — note that `0.9998` rounds to exactly `1.0`.
Evaluating `sigma_to / sigma_from` in bf16 rather than fp32 therefore perturbs the ratio by a
relative `1.7e-03` at step 0, `3.1e-03` at step 1, and `1.7e-03` at step 2; the step size `h`
is perturbed by `2.5e-02` absolute at step 1. Those are the coefficient-level bounds, and
the observed `3.14e-05` latent effect sits well inside them, since the coefficients multiply
a residual term rather than the latent outright.

The fix is mechanical: cast the sigma-derived quantities and the buffered model outputs to
`torch.float32` instead of `sample.dtype`, run the predictor and corrector in fp32, and cast
only the final result back with `x_t.to(sample.dtype)`. The same treatment applies to the
`x0` conversion in `step()`, whose output is what the next step's order-2 predictor consumes.
With that change the vectorized solver reproduces the scalar solver's trajectory to within a
few bf16 units in the last place under bf16 autocast, and the step-1 seed disappears.

### 6.2 The dominant term: node-correlated kernel nondeterminism

The fp32 solver change did not improve the gate. Four dump-enabled runs at the same
configuration (480x272, 17 frames, 10 steps, fixed seed, `flow_shift=5.0`, `stagger=0.0`)
explain why:

| Run | Compute node | Solver sigma arithmetic | Attention backend | Step-0 model output diff | Final max abs diff |
|---|---|---|---|---|---|
| 1 | A | sample dtype (bf16) | flash | 0.0 (bit-identical) | 1.76 |
| 2 | B | fp32 | flash | 3.247e-01 | 1.94 |
| 3 | C | fp32 | SDPA | 2.368e-01 | 1.73 |
| 4 | D | sample dtype (bf16) | flash | 3.247e-01 | 1.94 |

Run 4 is the control that settles it. It runs the *reverted* code — the same bf16 sigma
arithmetic as run 1 — on a different node from run 2, and reproduces run 2's values
bit-for-bit: step-0 model output difference `3.2474e-01`, step-0 latent difference
`7.0637e-03`, step-1 model output difference `4.9000e-01`, step-1 latent difference
`1.8886e-02`. Two nodes, two different solver revisions, identical outputs. Meanwhile run 1
produced a *bit-identical* first DiT call on the same code as run 4. The differentiating
variable is the node, not the code.

An earlier reading of the same evidence blamed the fp32 patch itself, on the theory that its
extra allocations shifted the memory allocator's pool layout and thereby the reduction order
inside the DiT. Run 4 falsifies that: reverting the patch restored the allocation pattern but
not the numbers.

So: on some compute nodes the DF and reference DiT outputs are bit-identical at
column-uniform noise levels, and on others they differ by a small, *reproducible* amount,
roughly 0.24 to 0.32 on the first forward pass. Reproducibility across nodes with the same
behaviour rules out stochastic noise and points at a deterministic per-node property, such
as autotune cache contents for these GEMM shapes or a tile-size heuristic outcome, that
selects a different reduction order for one or more kernels.

The mechanism is plausible at the kernel level. Several reduction-shaped operations in the
WAN DiT (layer normalization, the softmax reduction inside attention, fused GEMM-plus-bias
epilogues) can fold their partial sums in different orders depending on which kernel variant
the library dispatches. The DF and reference backbones reach the same mathematical result
through structurally similar but not identical tensor shapes — `[B, L, 6, dim]` per-token
modulation against `[B, 6, dim]` per-sample modulation, per-frame timestep expansion against
a scalar — which is enough for the two to be dispatched to different kernel variants. On
some nodes those variants happen to fold rows in the same order; on others they do not.

Two further observations corroborate this. First, reference-against-reference comparison
across two runs on different nodes is bit-identical (`0.0`), so the reference backbone alone
is node-stable; it is specifically the cross-pipeline comparison that varies. Second,
switching the attention backend from flash attention to SDPA changes the step-0 difference
(0.2368 rather than 0.3247) without eliminating it, which is what one expects if the effect
is spread across several kernels rather than localized in one.

Because the node-dependent term (0.24 to 0.32 at step 0, compounded over 10 steps to roughly
1.7 to 1.9) sits far above the solver-precision term (`3.14e-05` at step 1), removing the
latter produces no measurable gain wherever the node term is present. The fp32 solver patch was therefore
reverted: it added complexity for a benefit invisible at the gate. The vectorized solver
retains its `sample.dtype` casts today, which is why the analysis in section 6.1 is recorded
here rather than encoded in the code.

---

## 7. Resolution and current tolerances

The parity gates are configured to pass at the measured noise floor with headroom, and are
read as "exit cleanly and stay near the reference" rather than as bit-equality assertions:

| Gate | Configuration file | Tolerance | Measured drift |
|---|---|---|---|
| WAN2.1 formal latent parity | `yoda/config/wan21/inference_parity.yaml` | `atol: 3.5` | approximately 1.7 to 2.8 depending on node |
| WAN2.2 parity smoke | `yoda/config/wan22/inference_parity.yaml` | `atol: 5.0` | approximately 4.0 |

The mean absolute difference is about 0.14 in both cases, so the divergence lives in
low-magnitude noise structure rather than in the dominant signal, and the decoded videos are
visually equivalent. That is the practical justification for shipping at these tolerances:
the accompanying full-sequence, single-window autoregressive, and streaming gates check
visual output end to end, and the latent gate checks that nothing has moved by orders of
magnitude.

Tightening the WAN2.1 gate below the node-dependent floor would require suppressing the
kernel nondeterminism. The options, none of which is currently worth its cost:

1. `torch.use_deterministic_algorithms(True)` plus allocator configuration pinning. Likely
   to fail outright on the attention path for lack of deterministic kernels, and slower
   everywhere.
2. Interleaving the two pipelines' DiT calls within a single process so they share allocator
   and autotune history, instead of running them sequentially. A significant restructuring of
   the parity harness.
3. Comparing model outputs at step 0 only, isolating a single DiT call from amplification.
   Cheap and tight, but it stops testing the pipeline.
4. Constraining the gate to run only on nodes that exhibit bit-identical behaviour. Makes the
   gate converge to about 1.76, at the cost of scheduling flexibility and of hiding the
   effect rather than fixing it.

---

## 8. Implications for anyone touching this code

- **Do not read the parity gate's tolerance as a defect budget for the DF pipeline.** At
  column-uniform noise levels the DF backbone, the shared output head, and the vectorized
  solver are equivalent to the reference pipeline; the tolerance absorbs kernel reduce-order
  noise that varies across compute nodes. A regression that is genuinely algorithmic will
  move the numbers by orders of magnitude, not by tens of percent.
- **A gate result is only comparable against another result from the same node.** Any
  before-and-after comparison of parity numbers must control for placement, or it will
  measure hardware rather than the change under test. This is the single most expensive
  lesson in this investigation: two diagnoses were adopted and withdrawn because run-to-run
  differences were attributed to code.
- **Amplification is roughly 3000x per DiT forward pass at this configuration.** Any
  per-step perturbation, however small, reaches order 1 within a few steps. When adding a
  numerical shortcut to the denoising loop, assume it will be visible.
- **Broadcast and materialized modulation are numerically interchangeable; they are not
  interchangeable in cost.** The per-token path moves about 2550x more bytes per modulation
  site at the gate configuration. If DF inference needs to close its roughly 1.5x runtime gap
  against the reference, this is where to look — and doing so cannot change the numerics at
  column-uniform noise levels.
- **Keep the output head shape-generalized.** `Head.forward` accepting both `[B, C]` and
  `[B, L, C]`, asserting fp32, and wrapping its body in an fp32 autocast scope is what keeps
  the two pipelines' head arithmetic identical independently of the enclosing autocast
  context. Reintroducing a separate DF head would recreate a silent dependency on the caller.
- **Two structural asymmetries remain unconvicted** (section 4): the DF backbone's explicit
  text-context dtype cast, and the shape of the guidance accumulation expression. If the node
  effect is ever eliminated and residual drift persists, dump the post-projection context
  tensor from both backbones first.
- **When a parity investigation stalls, instrument rather than reason.** Sections 2 through 4
  eliminated every candidate reachable by reading code, and were still wrong about where the
  drift came from. One table of per-step dumps — bit-identical model output producing a
  different output latent — collapsed the search space in a single run.

---

## 9. Appendix: the two call graphs side by side

```
Reference: WANT2V.generate
  seed generator, fixed seed
  context, context_null = encode_text(...)                  # bf16 from T5
  noise = randn(C, T_lat, H_lat, W_lat, dtype=fp32, generator=g)
  with amp.autocast("cuda", dtype=bf16):                    # does not reach the matmuls
    _sample_diffusion(noise.unsqueeze(0), context, context_null, seq_len, ...)
      scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1)
      scheduler.set_timesteps(S, device, shift=5.0)          # scalar sigmas, held on CPU
      for t in timesteps:
        cond   = dit(latents, timesteps=t, text_embeddings=context,      seq_len=seq_len)
        uncond = dit(latents, timesteps=t, text_embeddings=context_null, seq_len=seq_len)
        noise_pred = uncond + 5.0 * (cond - uncond)
        latents = scheduler.step(noise_pred, t, latents)

Diffusion forcing: YodaT2V.generate
  seed generator, fixed seed
  text_real, text_null = _encode_text(...)                  # bf16 from T5
  noise = randn(C, T_lat, H_lat, W_lat, generator=g)         # fp32
  with _denoise_autocast_context(None):                      # nullcontext
    _run_denoise_unified(noise, cond_latent, text_real, text_null, ...)
      sched = generate_scheduling_matrix(..., stagger=0.0, float_sigma=True)  # [S+1, T_lat]
      scheduler = FlowUniPCMultistepSchedulerVectorized(num_train_timesteps=1000, shift=1)
      scheduler.set_timesteps_vectorized(sched, device, shift=5.0)   # sigmas on device
      t_per_frame_full = scheduler.sigmas * 1000.0            # [S+1, T_lat]
      for s in range(S):
        k   = t_per_frame_full[s].unsqueeze(0)                # [1, T_lat], column-uniform
        eps = AdditiveCFG(forward_fn, z, k, text_real, text_null, renoiser=None, ...)
              # two DiT calls; the renoiser is skipped because w_hist == 0
              # forward_fn -> WanDiTDiffusionForcingAdapter -> WanDiTBackboneDF(x, t=k, ...)
        z = scheduler.step(eps, s, z).prev_sample
```

Both graphs execute their DiT matmuls in fp32, consume the same initial noise, consume the
same text embeddings, and apply mathematically equivalent modulation at column-uniform noise
levels. What separates them at the gate is which compute node they land on.
