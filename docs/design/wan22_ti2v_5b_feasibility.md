# WAN2.2 TI2V-5B: Integration and Diffusion-Forcing Design Rationale

## Summary

This document explains why the WAN2.2 TI2V-5B support in this repository is shaped the way it is. It
merges two assessments that were written before the code existed — one for base inference, one for
adding diffusion forcing on top — and is presented here as design rationale, since both have since
shipped.

The short version of the base integration: most of what a second WAN family needs was already
present. The text encoder is byte-identical to WAN2.1's, the flow-matching solvers, attention
plugins, RoPE recipe, patch embedding, QK normalization, and most of the causal-3D VAE primitives
transfer without modification, and the pipeline orchestration patterns (Hydra `from_config`
construction, device and precision handling, CPU-offload choreography) transfer as templates. Three
things were genuinely new and had to be written:

1. **A 48-channel high-compression VAE** with a 4×16×16 stride, asymmetric encoder and decoder
   widths, a pixel-space patchify wrapper, averaging shortcut blocks, and latent normalization baked
   into `encode` and `decode` rather than applied by the pipeline.
2. **Per-token time modulation in the DiT** — the timestep conditioning tensor is `[B, seq_len]`
   rather than `[B]`, producing modulation of shape `[B, seq_len, 6, dim]` instead of
   `[B, 6, dim]`.
3. **Mask-based latent re-injection for image conditioning**, with no CLIP vision encoder and no
   dual-KV cross-attention — a materially different conditioning mechanism from the WAN2.1
   image-to-video path, and simpler.

The short version of the diffusion-forcing layer: the one architectural feature that looked like the
hard part turned out to be the reason the port was easy. WAN2.1 needs a DiT backbone *subclass* to
carry per-frame timesteps, because its modulation is per-sample. WAN2.2's per-token modulation is
strictly more general than per-frame, so the diffusion-forcing adapter needs no backbone subclass at
all — it expands a per-frame noise level into the per-token tensor the base model already accepts.
Everything else in the diffusion-forcing stack is channel-agnostic and transferred unchanged.

Two of the four validation gates behind that layer do not pass, and the reasons are documented
separately in [History Guidance on WAN2.2 TI2V-5B](history_guidance_tuning_results.md) and
[Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md). The
supported inference recipe is column-uniform denoising per window with sliding windows for length.

---

## 1. The model, in one page

WAN2.2 TI2V-5B is a unified text-and-image-to-video model: a single checkpoint and a single forward
path serve both modes, with the image conditioning being optional rather than a separate pipeline.
The pipeline is `kenobi/models/wan22/ti2v.py` (`WanTI2V`), reachable as
`python main.py --config-name=config_ti2v_5b [image_path=...]`.

| Component | Configuration |
|---|---|
| VAE | 48 latent channels, stride `(4, 16, 16)`, encoder width 160, decoder width 256, `dim_mult [1, 2, 4, 4]`, pixel-space patch size 2 |
| DiT | `dim = 3072`, 30 layers, 24 heads, `ffn_dim = 14336`, `patch_size = (1, 2, 2)`, `in_dim = out_dim = 48`, `freq_dim = 256`, `text_len = 512`, `text_dim = 4096`, QK norm on, cross-attention norm on |
| Text encoder | UMT5-XXL, 4096-dimensional, 512 tokens — the same weights file and tokenizer as WAN2.1 |
| Image conditioning | Mask-based latent re-injection; no CLIP vision encoder |
| Solver | Flow-matching UniPC or DPM++ multistep, `num_train_timesteps = 1000` |

The latent geometry follows from the strides. Pixel frame counts must satisfy `4n + 1`, and the
16× spatial stride already includes the 2× pixel patchify; the DiT's patch embedding then halves each
spatial dimension again.

| Output | Latent tensor | DiT token count |
|---|---|---|
| 1280×704, 121 frames | `[1, 48, 31, 44, 80]` | 31 × 22 × 40 = 27,280 |
| 256×256, 81 frames | `[1, 48, 21, 16, 16]` | 21 × 8 × 8 = 1,344 |

The token count matters more than the channel count for memory, which is the key observation in
section 5.2.

---

## 2. What transferred unchanged

From `holocron`, the reusable-primitive library, everything below was verified against the reference
WAN2.2 modules and used as-is:

| Component | Role in WAN2.2 |
|---|---|
| `holocron.solvers.FlowUniPCMultistepScheduler`, `FlowDPMSolverMultistepScheduler` | Sampling. Same `num_train_timesteps`, same `shift` parameter, same sigma machinery. |
| `holocron.modules.attention.{Flash,SDPA,Vanilla}AttentionPlugin` | Self- and cross-attention. The reference `flash_attention(q, k, v, k_lens, window_size)` interface matches the plugin contract exactly. |
| `holocron.modules.positional.rope` | The RoPE frequency split is the identical recipe to WAN2.1: one `rope_params(1024, d - 4*(d//6))` concatenated with two `rope_params(1024, 2*(d//6))`. |
| `holocron.modules.transformer.{LayerNorm, QKNorm, FeedForward}` | Affine-free layer norm, RMS-norm on Q and K, and `Linear → GELU(tanh) → Linear`. Same math as WAN2.1. |
| `holocron.modules.vae.{CausalConv3d, ResidualBlock, AttentionBlock, Resample, RMSNorm}` | VAE building blocks. `CausalConv3d` including its `CACHE_T = 2` feature-cache protocol is equivalent line for line. |

From `kenobi`, the WAN model layer:

| Component | Reuse |
|---|---|
| `kenobi/models/wan21/t5/` | Unchanged. WAN2.2 ships the same `models_t5_umt5-xxl-enc-bf16.pth` and the same tokenizer directory. |
| The `from_config` / checkpoint-loading / device-and-dtype wrapper pattern in the WAN2.1 DiT and VAE models | Reused as the shape of `Wan22DiTModel` and `Wan22VAE`, with different backbones inside. |
| `WANT2V`'s offload choreography | Reused as the template for `WanTI2V`: text encoder on or off GPU, DiT parked during VAE decode, explicit CPU-GPU transfers. |
| `kenobi/utils/config_utils.py` and the Hydra config tree | Reused directly; WAN2.2 adds four config files that compose exactly like the WAN2.1 ones. |

The WAN2.1 image-to-video pipeline (`kenobi/models/wan21/wani2v.py`) is a deliberate non-reuse. Its
*orchestration* is instructive, but its conditioning path — CLIP image tokens, channel concatenation,
dual-KV cross-attention — has no counterpart in TI2V-5B. Copying it would have been the single
biggest available mistake.

---

## 3. What was genuinely new

### 3.1 The 48-channel high-compression VAE

`kenobi/models/wan22/vae/model.py` and its backbone are new code, though assembled largely from
existing primitives. The differences from the WAN2.1 VAE are systematic rather than incidental:

| Aspect | WAN2.1 VAE | WAN2.2 TI2V-5B VAE |
|---|---|---|
| Latent channels | 16 | **48** |
| Stride | `(4, 8, 8)` | **`(4, 16, 16)`** |
| Encoder base width | 96 | 160 |
| Decoder base width | 96 (symmetric) | **256 (asymmetric)** |
| `dim_mult` | `[1, 2, 4, 4]` | `[1, 2, 4, 4]` (same) |
| Pixel-space wrapper | none | **`patchify(x, 2)` before the encoder, `unpatchify(x, 2)` after the decoder head** |
| Decoder head output channels | 3 (RGB) | **12** (3 × 2², unpatchified back to 3) |
| Stage shortcut | plain residual | **averaging shortcut** (`AvgDown3D` / `DupUp3D` inside `Down_ResidualBlock` / `Up_ResidualBlock`) |
| Latent normalization | pipeline applies `mean` / `std` around the VAE | **baked into `encode` / `decode`** |
| Normalization vector length | 16 | 48 |

Two consequences shaped where code went. First, the four new blocks and the patchify pair are
genuinely reusable by any future high-compression video VAE, so they live in `holocron`, not in
`kenobi`: `holocron/holocron/modules/vae/patchify.py` and
`holocron/holocron/modules/vae/down_up_residual.py`. Second, because the encoder emits `z_dim * 2`
channels (mu and log-variance concatenated) while the pipeline only ever consumes a scaled `mu`, the
diagonal-Gaussian sampling wrapper used by the WAN2.1 VAE is unnecessary here and is not used.

The pre-implementation assessment named VAE checkpoint parity as the single largest risk in the whole
integration, specifically the submodule ordering inside the new down/up residual blocks and the
decoder's `first_chunk` flag. That judgment held. `first_chunk=True` is threaded into each
`Up_ResidualBlock` on the first latent-frame iteration so the temporal prefix introduced by causal
padding is dropped exactly once; getting the count wrong here produces output that decodes without
error and is subtly misaligned in time, which is much harder to debug than a shape mismatch. The
recommended mitigation — a round-trip encode/decode statistics check against reference numbers before
trusting the pipeline — is what made the parity debugging tractable.

One prediction was wrong in detail and right in effect: the assessment expected a temporal downsample
schedule of `[True, True, True]`. The shipped configuration uses `[False, True, True]`
(`kenobi/configs/model/vae/wan22_vae.yaml`), which still yields the 4× temporal compression the
stride advertises, because two temporal downsample stages give 2² = 4.

A side-by-side treatment of both VAEs is in
[`docs/model architectures/vae_comparison_wan21_vs_wan22.md`](../model%20architectures/vae_comparison_wan21_vs_wan22.md).

### 3.2 Per-token time modulation

This is the one architectural difference that touches the transformer. WAN2.1's DiT computes AdaLN-Zero
modulation once per sample:

```python
# WAN2.1: t is [B]
e  = time_embedding(sinusoidal_embedding_1d(freq_dim, t).float())   # [B, dim]
e0 = time_projection(e).unflatten(1, (6, dim))                      # [B, 6, dim]
```

WAN2.2 computes it once per latent token:

```python
# WAN2.2: t is [B, seq_len]
e  = time_embedding(sinusoidal_embedding_1d(freq_dim, t.flatten()).unflatten(0, (B, seq_len)).float())
e0 = time_projection(e).unflatten(2, (6, dim))                      # [B, seq_len, 6, dim]
```

The attention block then broadcasts `modulation.unsqueeze(0) + e0` and applies the six chunks with an
extra squeeze, all in float32 under an explicit autocast guard.

The *reason* for the generalization is the conditioning design: image-to-video zeroes the timestep on
the clean image-prefix tokens while the noisy tokens carry the scheduler's current `t`, so modulation
must vary along the sequence dimension. Per-token modulation is not an optimization; it is what makes
mask-based conditioning work.

The implementation choice was between extending the shared generic DiT block used by WAN2.1 with a
per-token flag, and writing a standalone WAN2.2 backbone that composes the holocron attention, RoPE,
feed-forward, and norm primitives directly. The second was chosen and shipped
(`kenobi/models/wan22/dit/backbone.py`): slightly more code, but zero regression surface on the
WAN2.1 inference path, which is the path with the most existing validation behind it. The backbone
accepts `[B]` as well as `[B, seq_len]` and expands the former itself, so callers that do not
need per-token conditioning are unaffected.

### 3.3 Mask-based image conditioning, without CLIP

`WanTI2V._run_denoise` implements a conditioning scheme that has no analog elsewhere in the
repository:

1. Choose an output size with `best_output_size(iw, ih, dw, dh, max_area)`, resize with Lanczos, and
   center-crop the input image.
2. Convert to a single-frame video tensor `[3, 1, H, W]` in `[-1, 1]`.
3. VAE-encode that one-frame clip to a conditioning latent `[1, 48, 1, H/16, W/16]`.
4. Sample noise of shape `[1, 48, (F-1)/4 + 1, H/16, W/16]`.
5. Build masks with `masks_like`, where `mask2` is zero at the first temporal latent slot and one
   elsewhere.
6. Initialize `latent = (1 - mask2) * cond + mask2 * noise` — clean first slot, noisy remainder.
7. At every denoising step, build the per-token timestep from the mask,
   `temp_ts = (mask2[0][:, ::patch_h, ::patch_w] * t).flatten()`, padding to `seq_len` with the
   scalar `t` if the token count is short.
8. After every solver step, re-inject the clean slot: `latent = (1 - mask2) * cond + mask2 * latent`.

Steps 6 through 8 are the whole mechanism. The clean first latent slot is not something the model
denoises toward; it is held fixed and re-imposed, with the timestep conditioning telling the model
which tokens are already clean. Text-to-video mode is the same code path with the mask left all-ones,
which is why one pipeline serves both modes.

The two helpers this needs (`best_output_size`, `masks_like`) plus the stock negative prompt live in
`kenobi/models/wan22/utils.py`. Nothing about this required changes to `holocron`.

### 3.4 Checkpoint layout and loading

WAN2.2 ships a single checkpoint directory holding the VAE as one `.pth` file, the text encoder
weights and tokenizer in the WAN2.1 layout, and the DiT as a diffusers-style `config.json` plus
sharded safetensors with an index. `kenobi/utils/wan22_utils.py` provides download and strict
verification for that layout.

Rather than depending on the diffusers `from_pretrained` path, the shipped `Wan22DiTModel` reuses
kenobi's own sharded-safetensors loader with `strict_checkpoint: true`, so a renamed or missing key
is a load-time failure rather than a silently randomly-initialized submodule. The tensor names map
one-to-one onto the backbone's parameters, so no key translation is needed.

---

## 4. Where the code lives, and why

The base integration lives entirely in `kenobi/models/wan22/`, a sibling subpackage to
`kenobi/models/wan21/`, with the reusable neural primitives pushed down into `holocron`. No new
top-level package was created. The reasoning:

- WAN2.2 TI2V-5B shares most of its module graph with WAN2.1 — the text encoder, RoPE, attention,
  flow-matching solvers, and the majority of VAE primitives. A separate package would have duplicated
  the Hydra config tree, the download utilities, and the `from_config` glue for no architectural
  benefit.
- `kenobi` is defined as the home for WAN model implementations built from `holocron` components.
  TI2V-5B is a WAN model.
- `holocron` stays a pure library. The new blocks earned their place there by being reusable, not by
  being new.

Within that decision, one thing changed between assessment and implementation. The first assessment
proposed flat files alongside the existing ones (`kenobi/models/wanti2v.py`,
`vae/backbones/wan22_vae_backbone.py`, and so on) and raised the per-family subpackage as an open
question, contingent on whether the larger mixture-of-experts A14B variants were on the horizon. The
subpackage layout won: `kenobi/models/wan21/` and `kenobi/models/wan22/` are now siblings, each with
its own `dit/`, `vae/`, pipeline module, and utilities, and both use lazy re-exports in
`__init__.py` so that importing one family's VAE does not drag in the other's DiT. That leaves room
for an A14B sibling without renaming anything.

---

## 5. Adding diffusion forcing

Diffusion forcing gives each latent frame its own noise level, which is what enables autoregressive
and streaming generation on a DiT trained with a single global timestep. The mechanism and its
primitives are documented in
[Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md). This section covers
what adding it to WAN2.2 required.

### 5.1 The anticipated hard problem was already solved by the architecture

The obvious worry was that per-token modulation would have to be *generalized* to per-frame. It is
the other way around: **per-token modulation is strictly more general than per-frame.** Any per-frame
schedule is a per-token schedule in which every `(t, h, w)` position within frame `t` carries the
same value.

For WAN2.1 this generalization does not exist in the base model, so `yoda` carries a backbone
subclass, `yoda/models/wan21/dit_backbone_df.py`, whose entire purpose is to build a
`[B, L, 6, dim]` modulation tensor from per-frame noise levels and to keep it consistent with the
parent class's weights. WAN2.2 needs no such class. The adapter
(`yoda/models/wan22/dit_adapter.py`) expands the per-frame noise level `k` into the tensor the base
backbone already accepts:

```python
# k: [B, T_lat] — per-frame diffusion-forcing noise level
k_map   = k.view(B, 1, T_lat, 1, 1).expand(B, 1, T_lat, H_lat, W_lat)
k_tok   = k_map[:, 0, :, ::patch_h, ::patch_w]     # [B, T_lat, H_lat/2, W_lat/2]
timestep = k_tok.reshape(B, -1)                    # [B, seq_len]
```

with the same pad-to-`seq_len` convention the base pipeline uses. That is the whole adaptation: the
adapter is a thin wrapper providing `forward`, `q_sample`, `get_snr`, and LoRA save/load, holding no
model surgery at all. It also removes a step the WAN2.1 path needs — there is no
construct-subclass-then-copy-state-dict round trip, so the WAN2.2 DiT is loaded once, strictly, and
called directly.

### 5.2 Forty-eight channels change nothing that matters

The diffusion-forcing math is channel-agnostic by construction. `ForwardDiffusion.q_sample` is
`(1 - sigma) * z0 + sigma * noise` over `randn_like`; the scheduling matrix indexes frames, not
channels; the SNR-weighted loss reduces over every non-batch dimension; the additive-CFG combination
manipulates the batch and time axes and passes channels through untouched. The channel count appears
in docstrings and example shapes, never in the arithmetic.

The memory arithmetic is more interesting than it first looks. Forty-eight channels is three times
WAN2.1's sixteen per latent position, but the 16× spatial stride is twice WAN2.1's 8×, so at equal
output resolution there are four times fewer spatial latent positions. The token count, not the
channel count, drives activation memory in a transformer, and the net effect is that WAN2.2's 5B DiT
is comfortable on a single MI300X without model sharding, and workable on MI250 with the same
CPU-offload choreography the pipelines already implement.

### 5.3 Image conditioning is `context_frames = 1`

Diffusion forcing already has a concept for "these leading latent frames are clean and stay clean
throughout denoising": `context_frames`, which pins those slots to the clean sentinel in the
scheduling matrix. Image conditioning is exactly that concept with the clean slot sourced from an
encoded image rather than from a previous window. The pipeline therefore needs an image-to-latent
preamble and the same per-step mask re-injection the base pipeline already performs — no new
conditioning abstraction.

### 5.4 Streaming is window-level autoregression

`YodaWan22TI2V.stream_generate` in `yoda/models/wan22/pipeline.py` generates a long video as a
sequence of windows in which window *i+1* takes the trailing `context_frames` latent slots of window
*i* as its clean context. Only the source of the conditioning changes across windows — the input
image on window 0, the previous window's tail afterwards — which is a small hook, not a redesign. The
handoff is a hard clamp, which has an important consequence for evaluation: the boundary L2 metric is
zero by construction and must never be treated as a quality signal. Both negative-result documents
elaborate.

### 5.5 What is shared, and what is duplicated

The two WAN families' diffusion-forcing pipelines share the flow-matching math, the loss, and all
three inference primitives, but each has its own pipeline module, adapter, and Lightning module. The
duplication is deliberate: roughly 60% of the pipeline logic is common, and the differing 40% (text
encoding details, DiT invocation, mask-based re-injection) is exactly the part where a single
over-parameterized class would become hard to reason about.

The assessment proposed parallel `*_wan22.py` files next to the WAN2.1 ones. The shipped layout goes
further, mirroring kenobi's per-family split: `yoda/models/wan21/` and `yoda/models/wan22/`, each
holding `pipeline.py`, `dit_adapter.py`, and `lightning_module.py`, with the model-agnostic pieces
(`diffusion.py`, `training/losses.py`, `training/lora.py`) at the top level. A subsequent refactor
also moved the three inference primitives out of `yoda` entirely and into
`holocron/holocron/diffusion_forcing/`, on the grounds that they are model-agnostic and both
pipelines consume them identically — a stronger version of the same "shared code has exactly one
home" argument the assessment used to justify not forking the package.

### 5.6 Why LoRA rather than full fine-tuning

Fine-tuning was scoped as LoRA-first from the start, with full-parameter training as an escalation
that never became necessary to reach a verdict. The reasoning generalizes to any similar port:

| Factor | Why LoRA is the right first move |
|---|---|
| Corpus size | A few hundred source clips, sampled into a few tens of thousands of windows. That is LoRA scale, not full-fine-tuning scale. |
| Memory | `r = 16` on attention projections is roughly 24M trainable parameters against a 5B base, under 1%. It fits with offload and leaves accelerators free for concurrent inference experiments. |
| Iteration speed | Hours per epoch rather than most of a day, which is what makes an eight-cell hypothesis sweep affordable. |
| Overfitting | Lower capacity means less risk of absorbing a single dataset's camera-motion bias into the base model. |
| Falsifiability | If a small adapter cannot move the metric, the next step is unambiguous: raise capacity. Starting at full fine-tuning conflates "the objective does not help" with "capacity was the bottleneck". |
| Deployment | A ~100 MB adapter is versionable and A/B-testable against a ~10 GB checkpoint. |

The one question worth answering explicitly is whether diffusion forcing can be learned by a LoRA at
all. It can: diffusion forcing changes the training objective (independent per-frame noise) and the
inference schedule (a per-frame pyramid), not the architecture. The model still maps
`(noisy latent, timestep, text) → velocity`, and LoRA adapts the linear projections that compute that
map. Per-token time modulation is already in the base forward pass, and the adapters sit in attention
and feed-forward layers, not in the modulation path.

`yoda/training/lora.py` implements the wrapping over `peft` and, importantly, freezes the modules
that must stay full-rank: patch embedding, text and time embeddings, time projection, output head,
all norms, and the learned `modulation` parameter, which is not a linear layer and therefore has no
LoRA form at all.

---

## 6. Staged gating, and what the gates found

The diffusion-forcing work was staged with an explicit gate per stage, on the principle that a
correctness bug found after fine-tuning is indistinguishable from a fine-tuning failure.

| Stage | Gate |
|---|---|
| Latent parity | At `stagger = 0.0` with `context_frames = 1`, diffusion-forcing inference should reproduce `WanTI2V`'s latents, because column-uniform diffusion forcing *is* ordinary diffusion. The timestep tensors are provably equal: the base pipeline computes `(mask2 * t)` per token while diffusion forcing sets the context slot to the clean sentinel and all generation frames to a shared level. |
| Full-sequence visual | Same schedule, production resolution and step count. Coherent decoded video. |
| Single-window autoregressive | `stagger = 1.0`. Output should differ from the column-uniform result — a pyramid denoises frames at different rates — but stay visually reasonable, in range, and free of NaN or Inf. |
| Multi-window streaming | Sliding windows, several hundred frames. No boundary discontinuity, no color drift across windows, memory within budget. |

The first gate was placed first deliberately: it is a uniquely strong smoke test, because it has a
provably exact expected answer rather than a subjective one. It also turned out to be the gate that
taught the most. End-to-end latent parity does not reach the `1e-4` originally specified, for two
reasons that are documented in their own right — integer quantization of the sigma grid, since fixed,
and per-node kernel reduction-order nondeterminism, which cannot be. See
[Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity](float_sigma_parity.md) and
[WAN2.1 Latent Parity Between the Diffusion-Forcing and Standard Pipelines](wan21_parity_drift_analysis.md).
The primitives are tight to `1e-4` in unit tests; the end-to-end gates carry a looser tolerance for
reasons external to the pipeline.

The outcome across the four gates is the honest headline of this work: **the first two pass and the
last two do not.** Parity holds, full-sequence rendering at 1280×704 is coherent, and both
`stagger = 1.0` modes collapse to black — on the base model, with no adapter loaded. Fine-tuning at
four times the shipped adapter capacity, with a stagger curriculum and rollout-aware handoff, does
not change that. Separately, the history-guidance axis degrades output at every positive setting on
every adapter tested. Both investigations are written up in full:

- [History Guidance on WAN2.2 TI2V-5B](history_guidance_tuning_results.md)
- [Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md)

The supported recipe is therefore `stagger = 0.0`, `history_cfg_scale = 0.0`, `context_frames = 1`,
with `sliding_window = true` for outputs longer than one window: window-level autoregression with
column-uniform denoising inside each window.

Training data for the fine-tuning stages is a captioned indoor-walkthrough video corpus; the record
layout and adapter contract are specified in `yoda/docs/CAPTIONED_DATASET_SCHEMA.md`, and the loaders
live in `yoda/data/`.

---

## 7. Where the shipped result diverged from the assessments

| Assessment | Shipped |
|---|---|
| Flat files in `kenobi/models/` for the pipeline, DiT, and VAE, with the per-family subpackage raised as an open question | Per-family subpackages, `kenobi/models/wan21/` and `kenobi/models/wan22/`, with lazy re-exports |
| Parallel `*_wan22.py` files inside a flat `yoda/models/` | Per-family subpackages in `yoda` as well, with model-agnostic code at the top level |
| Diffusion-forcing primitives owned by `yoda` | Extracted to `holocron/holocron/diffusion_forcing/`, consumed identically by both pipelines |
| VAE temporal downsample `[True, True, True]` | `[False, True, True]`, which delivers the same 4× temporal compression |
| Load the DiT through the diffusers `from_pretrained` path | Kenobi's own strict sharded-safetensors loader, so a key mismatch fails loudly |
| End-to-end latent parity at `atol = 1e-4` as the first gate | Primitives verified at `1e-4` in unit tests; end-to-end gates carry looser tolerances for documented numerical reasons |

Two judgments from the assessments are worth keeping for the next port of this kind. First, naming
the largest risk correctly (VAE checkpoint parity, specifically block child ordering and the
`first_chunk` prefix trim) concentrated the debugging effort where it paid off. Second, the effort
estimate — roughly a focused week for each half, with one to two of those days reserved purely for
checkpoint-parity debugging rather than feature work — was the right shape, and the reserved
debugging budget was not slack.

---

## 8. File map

| Path | Contents |
|---|---|
| `kenobi/models/wan22/ti2v.py` | `WanTI2V` — unified text-and-image-to-video pipeline, mask-based re-injection, per-token timestep construction |
| `kenobi/models/wan22/dit/model.py`, `dit/backbone.py` | `Wan22DiTModel` and its standalone per-token-modulation backbone |
| `kenobi/models/wan22/vae/model.py`, `vae/backbone.py` | `Wan22VAE` — 48 channels, asymmetric widths, patchify wrapper, baked-in latent scaling |
| `kenobi/models/wan22/utils.py` | `best_output_size`, `masks_like`, stock negative prompt |
| `kenobi/utils/wan22_utils.py` | Checkpoint download and strict verification |
| `kenobi/configs/config_ti2v_5b.yaml`, `model/wanti2v_5b.yaml`, `model/dit/wan22_5b.yaml`, `model/vae/wan22_vae.yaml` | Hydra composition for the four-variant entry point |
| `holocron/holocron/modules/vae/patchify.py`, `down_up_residual.py` | The primitives WAN2.2's VAE contributed back to the library |
| `holocron/holocron/diffusion_forcing/` | Scheduling matrix, additive multi-axis CFG, history renoiser |
| `yoda/models/wan22/dit_adapter.py` | `Wan22TI2VDFAdapter` — per-frame to per-token expansion, `q_sample`, LoRA hooks |
| `yoda/models/wan22/pipeline.py` | `YodaWan22TI2V` — `generate` and `stream_generate` over the unified denoise loop |
| `yoda/models/wan22/lightning_module.py` | Diffusion-forcing fine-tuning, including the augmentation knobs |
| `yoda/training/lora.py` | `peft` wrapping, reserved-module freezing, adapter save and load |

---

## 9. Related documents

- [Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md) — the denoise loop and
  its three primitives.
- [Auditing a Pipeline Rewrite Before Writing It](diffusion_forcing_unification_audit.md) — how the
  WAN2.2 pipeline was migrated onto those primitives.
- [History Guidance on WAN2.2 TI2V-5B](history_guidance_tuning_results.md) and
  [Rollout-Aware LoRA and the Autoregressive Pyramid](wan22_v3_lora_negative_result.md) — the two
  negative results that fix the supported inference recipe.
- [Continuous-Sigma Scheduling for Diffusion-Forcing Latent Parity](float_sigma_parity.md) and
  [WAN2.1 Latent Parity Between the Diffusion-Forcing and Standard Pipelines](wan21_parity_drift_analysis.md)
  — the numerics behind the parity gates.
- [`docs/model architectures/WAN_2.2-ti2v_5b/`](../model%20architectures/WAN_2.2-ti2v_5b/) — per-topic
  architecture walkthroughs and a tensor-shape trace for both modes.
