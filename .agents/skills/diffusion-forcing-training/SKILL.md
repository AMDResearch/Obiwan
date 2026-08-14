---
name: diffusion-forcing-training
description: >-
  Playbook for fine-tuning a DiT model so the unified diffusion-forcing
  inference pipeline produces good output. Covers the per-frame
  independent noise sampling, the SNR-weighted flow-matching loss, the
  LoRA wrapping strategy (attention-only r=16 as default), I2V image
  conditioning during training, and the HG-aware augmentation needed to
  unlock history_cfg_scale > 0 at inference time (v1 vs v2 LoRA
  recipes). Use when adding DF fine-tuning to a new model, deciding
  what to train, or designing a v2 LoRA. Read
  diffusion-forcing-architecture for the inference math first.
---

# Diffusion-Forcing Training: LoRA Recipes and HG-Aware Augmentation

## When to invoke

- Adding DF fine-tuning to a new DiT model (e.g. a new WAN family
  member or a different video-diffusion backbone).
- Deciding between v1 LoRA (text-CFG only) and v2 LoRA (HG-aware) for
  a specific use case.
- Implementing the HG-aware augmentation that unlocks
  `history_cfg_scale > 0` at inference.
- Designing the training step for a streaming-aware pipeline.
- Building a LoRA wrapping strategy on top of a frozen DiT.

This skill assumes the **inference** pipeline is already built or
being built (invoke `diffusion-forcing-inference` for that). Training
on its own produces weights that only matter once the inference loop
exists to consume them.

## The fundamental training shift

Standard diffusion training samples **one noise level per
training sample** and adds noise homogeneously across the temporal
axis. DF training samples **one noise level per latent frame
independently**:

```python
# Standard diffusion: one t per sample
t = torch.randint(0, T, (B,))                     # [B]
z_t = q_sample(z0, t)                              # all frames at same noise

# DF: one t per frame
k = torch.randint(0, T, (B, T_lat))                # [B, T_lat]
z_t = q_sample(z0, k)                              # each frame at its own noise
```

That's the whole training shift. The DiT consumes per-token (or
per-frame, depending on the backbone) timesteps already exposed via
the inference adapter — training reuses the same `q_sample` and
`forward` paths.

Everything downstream — the loss, the optimizer, the LoRA wrapping
— is standard. Only the noise sampling changes.

## Training step structure

A typical PyTorch Lightning `training_step` for DF, simplified:

```python
def training_step(self, batch, batch_idx):
    # ---------------------------------------------------------------
    # 1. Build inputs
    # ---------------------------------------------------------------
    z0 = self._encode_video(batch["video"])          # [B, C, T_lat, H, W]
    text_embeds = self._encode_text(batch["text"])   # [B, L, D]
    B, C, T_lat, H, W = z0.shape

    # ---------------------------------------------------------------
    # 2. I2V image hard-replace (optional, with dropout)
    # ---------------------------------------------------------------
    image = batch.get("image", None)                 # [B, 3, H_px, W_px] or None
    if image is not None and torch.rand(1).item() > self.image_dropout_prob:
        # With prob (1 - image_dropout_prob): replace z0[:, :, 0] with VAE(image)
        z_image_slot = self._encode_image_to_latent_slot(image)
        z0 = z0.clone()
        z0[:, :, 0:1] = z_image_slot

    # ---------------------------------------------------------------
    # 3. Sample per-frame independent noise levels
    # ---------------------------------------------------------------
    k = torch.randint(
        0, self.dit_adapter.num_train_timesteps,
        (B, T_lat), device=z0.device,
    )
    # If image-replaced, pin the image slot at k=0 (clean during training).
    if image is not None:
        k[:, 0] = 0

    # ---------------------------------------------------------------
    # 4. (v2 LoRA only) HG-aware augmentation — see "v2 recipe" below
    # ---------------------------------------------------------------
    # k = self._maybe_apply_hg_augmentation(k, B, T_lat)

    # ---------------------------------------------------------------
    # 5. Forward diffusion + DiT forward
    # ---------------------------------------------------------------
    noise = torch.randn_like(z0)
    z_t = self.dit_adapter.q_sample(z0, k, noise=noise)
    velocity_pred = self.dit_adapter(z=z_t, k=k, text_embeds=text_embeds)

    # ---------------------------------------------------------------
    # 6. Flow-matching loss with optional SNR weighting
    # ---------------------------------------------------------------
    # Target velocity: noise - z0 (standard flow-matching parameterization)
    target = noise - z0
    loss = self.loss_fn(velocity_pred, target, k=k)   # min-SNR weighted

    self.log("train/loss", loss, on_step=True)
    return loss
```

The full obiwan worked example (with EMA, validation, LoRA hooks,
metric logging) is at
[`yoda/models/wan22/lightning_module.py`](../../../yoda/models/wan22/lightning_module.py)
(Wan2.2) and
[`yoda/models/wan21/lightning_module.py`](../../../yoda/models/wan21/lightning_module.py)
(Wan2.1).

## v1 LoRA recipe: text-CFG only

The default DF fine-tune recipe. **Trains the DiT to handle per-frame
heterogeneous noise** but does **not** train it on
renoised-context inputs. As a result, the resulting LoRA supports
`history_cfg_scale = 0.0` only (text-CFG) at inference; setting
`history_cfg_scale > 0` produces collapsed output.

This is the cheaper, lower-risk training path. Use it when:

- You just need pyramid-AR inference to produce coherent video (not
  the history-axis CFG).
- You're proving the DF inference pipeline works on a new model
  before investing in v2-LoRA training.
- The dataset doesn't have a clear notion of "history context" to
  guide against.

### Training data

For T2V: just video clips (no special structure required).

For I2V: `(video, text, image)` triples where `image` is the first
pixel frame of `video`. Common pattern: load the video, set
`image = video[:, 0]`. With probability `image_dropout_prob` (default
0.1), the LightningModule reverts to T2V mode (just video + text, no
hard-replace at slot 0). This preserves T2V capability even when
fine-tuning on an I2V-shaped dataset.

### Loss: flow-matching with min-SNR weighting

```python
class DiffusionLoss(nn.Module):
    """SNR-weighted MSE on the velocity prediction."""

    def __init__(self, weighting: str = "min_snr", min_snr_gamma: float = 5.0):
        super().__init__()
        self.weighting = weighting
        self.min_snr_gamma = min_snr_gamma

    def forward(
        self,
        pred: Tensor,       # [B, C, T_lat, H, W]
        target: Tensor,     # [B, C, T_lat, H, W]
        k: Tensor,          # [B, T_lat] per-frame noise level
    ) -> Tensor:
        per_element = (pred - target).pow(2)         # MSE
        if self.weighting == "min_snr":
            # SNR(k) = (1 - sigma(k)) / sigma(k); weight = min(snr, gamma) / snr
            snr = self._snr_per_frame(k)              # [B, T_lat]
            weight = (snr.clamp(max=self.min_snr_gamma) / snr).view(
                k.shape[0], 1, k.shape[1], 1, 1
            )
            per_element = per_element * weight
        return per_element.mean()
```

Min-SNR (Hang et al. 2023) caps the loss weight at low-noise
timesteps where the model is already near-perfect, preventing the
loss from being dominated by those easy samples. `gamma=5` is a
standard default.

### LoRA target modules (the "attention-only r=16" default)

Apply LoRA to the attention projection layers in every DiT block:

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    # Attention only: q/k/v/o substrings; matches both self-attn and cross-attn
    target_modules=["q", "k", "v", "o"],
    # Reserve these from being wrapped (they should stay frozen):
    modules_to_save=[],
    lora_dropout=0.05,
    bias="none",
)

# Explicitly re-freeze the reserved modules post-wrap (defensive).
RESERVED = [
    "patch_embedding",     # input projection
    "text_embedding",      # text MLP (cross-attn input projection)
    "time_embedding",      # timestep MLP
    "time_projection",     # per-frame / per-token modulation projection
    "head",                # output projection
    "modulation",          # AdaLN modulation parameters
    # plus any *.norm or *.norm_* module
]
```

Why attention-only:

- Q/K/V/O are by far the most parameter-dense per-block modules and
  the most expressive for adapting attention patterns.
- FFN LoRA is the obvious next step if attention-only is insufficient
  (gates ~2x trainable parameters). Try this in v1 LoRA escalation
  if attention-only converges too slowly.
- Patch / text / time embeddings and norms should **never** be
  LoRA-wrapped: they're the input/output projections, and adapting
  them drifts the model away from its training distribution in ways
  the LoRA can't recover from.

Reference implementation:
[`yoda/training/lora.py`](../../../yoda/training/lora.py).

### Acceptance criteria

A v1 LoRA passes when:

1. Validation loss descends ≥10% from epoch 0 to the final epoch on
   a held-out subset.
2. The saved LoRA round-trips: `save_pretrained` then
   `PeftModel.from_pretrained` produces identical forward outputs.
3. Loading the LoRA into the inference pipeline at
   `(text_cfg_scale=5.0, history_cfg_scale=0.0)` produces a
   meaningful MP4 (not collapsed, not crashed) on a fixed prompt.

The obiwan Wan2.2 v1 LoRA proof landed `val_loss 3.056 → 1.739
(43% drop)` over 2 epochs on RealEstate10K-mini at 256² resolution
with `r=16`, attention-only, 4-step gradient accumulation.

## v2 LoRA recipe: HG-aware augmentation

**The required upgrade to unlock `history_cfg_scale > 0` at
inference.** Trains the DiT to handle not just per-frame
heterogeneous noise but also the **renoised-context input
distribution** that vanilla / fractional HG produces at inference.

Without this, the inference-time history-axis CFG branch feeds the
model an OOD input (context slot at `k = T-1` plus gen frames at
varying levels) that the v1 LoRA never saw during training. The
result is collapsed video.

### The augmentation

Insert just before step 5 in the training_step:

```python
def _apply_hg_aware_augmentation(self, k, image_was_used, B, T_lat):
    """Random history-axis dropout in the InstructPix2Pix style.

    With probability ``hg_dropout_prob`` (default 0.5), corrupt the
    image / context slot's noise level to a high value (T-1 by default;
    optionally a random level from a fractional distribution).

    This exposes the model to inputs where the context slot is at
    high noise while the gen frames are at varying noise — exactly
    the distribution vanilla HG produces at inference. Without this
    exposure, the model produces garbage at inference under
    history_cfg_scale > 0.
    """
    if not image_was_used or self.hg_dropout_prob == 0.0:
        return k

    # Per-sample dropout decision (independent across batch)
    do_drop = torch.rand(B, device=k.device) < self.hg_dropout_prob
    if not do_drop.any():
        return k

    # Pick a renoising level per dropped sample.
    # Vanilla: k = T - 1 (always max noise)
    # Fractional (more diverse): k ~ Uniform([T/2, T-1])
    if self.hg_dropout_mode == "vanilla":
        new_k0 = torch.full((B,), self.dit_adapter.num_train_timesteps - 1,
                             device=k.device, dtype=k.dtype)
    elif self.hg_dropout_mode == "fractional":
        low = self.dit_adapter.num_train_timesteps // 2
        high = self.dit_adapter.num_train_timesteps - 1
        new_k0 = torch.randint(low, high + 1, (B,),
                                device=k.device, dtype=k.dtype)
    else:
        raise ValueError(f"hg_dropout_mode={self.hg_dropout_mode!r}")

    # Overwrite k[:, 0] for dropped samples
    k = k.clone()
    k[do_drop, 0] = new_k0[do_drop]
    return k
```

Add the corresponding config:

```yaml
# yoda/config/training/finetune_dfot_wan22_lora_v2.yaml
training:
  # ... v1 keys preserved ...

  # v2 LoRA additions:
  hg_dropout_prob: 0.5            # P(corrupt image slot per sample)
  hg_dropout_mode: "vanilla"      # "vanilla" (k=T-1) | "fractional" (k~U[T/2, T-1])
```

### Why this works

At training time:

- 50% of I2V samples have a clean image slot (`k[:, 0] = 0`); model
  learns "given clean image, predict velocity for the rest."
- 50% of I2V samples have a max-noise image slot (`k[:, 0] = T-1`);
  model learns "given pure-noise image, predict velocity for the
  rest."

At inference time with `history_cfg_scale > 0`:

- The `eps_uncond` branch passes a renoised image slot (`k=T-1`) →
  matches one of the two training distributions.
- The `eps_text` branch passes a renoised image slot (`k=T-1`) →
  matches.
- The `eps_hist` branch passes a clean image slot (`k=0`) → matches
  the other training distribution.

All three branches now receive in-distribution inputs. The model
produces sensible predictions; CFG amplifies meaningfully.

### Comparing v1 vs v2 at inference

| Inference setting | v1 LoRA | v2 LoRA |
|---|---|---|
| `text_cfg_scale=5, history_cfg_scale=0` | ✓ Works (text-CFG, no history axis) | ✓ Works (same path) |
| `text_cfg_scale=5, history_cfg_scale=2` | ✗ Collapses (OOD on eps_uncond/eps_text) | ✓ Works (history-axis active) |
| `text_cfg_scale=0, history_cfg_scale=2` | ✗ Collapses (same reason) | ✓ Works (history-axis only) |

v2 is strictly more capable. Train it if your use case needs the
history axis (e.g. streaming with cross-window history-axis CFG, or
keyframe-anchored generation). Otherwise v1 is cheaper and
sufficient.

### Acceptance criteria

A v2 LoRA passes when:

1. All v1 criteria above (loss descent, ckpt round-trip,
   `history_cfg_scale=0` MP4).
2. **New gate**: at `(text_cfg_scale=5, history_cfg_scale=2)`,
   produces a meaningful MP4 (not collapsed).
3. **New gate**: at `(text_cfg_scale=5, history_cfg_scale=0)`,
   output is qualitatively similar to the v1 LoRA at the same setting
   (no regression on the standard text-CFG path).

The third gate guards against the v2 augmentation degrading
text-CFG quality. If you see degradation, the dropout probability
is too high; try `hg_dropout_prob=0.3` or `0.25`.

## Streaming-aware training (optional, advanced)

For pipelines where streaming is a primary use case, you can extend
v2 LoRA training to also see **inherited-handoff** inputs:

- Standard v2: corrupts the I2V image slot.
- Streaming-aware v2: 33% clean image, 33% pure-noise image, 33%
  "previous window's last latent" (sampled from an earlier
  pre-trained checkpoint or from `q_sample(image_latent, k_low)` as
  a proxy).

This is currently future work in obiwan; no canonical
implementation exists. The v2 augmentation above is enough for
streaming with the standard "I2V handoff" pattern; the
streaming-aware extension would help when the handoff is
substantially OOD (e.g. very long-horizon generation, distribution
shift across windows).

## Common training gotchas

### Gotcha A: T5 device mismatch

The text encoder is typically loaded on CPU (saves VRAM) while the
DiT lives on GPU. The encoder moves input IDs to its own device but
not its weights. So calling
`text_encoder(prompts, device=self.dit.device)` raises
`RuntimeError: Expected all tensors to be on the same device`.

```python
# Wrong:
context = self.text_encoder(prompts, self.dit.device)   # cuda

# Right:
context = self.text_encoder(prompts, self.text_encoder.device)   # cpu
context = [c.to(self.dit.device) for c in context]
```

The kenobi pattern is at
[`kenobi/models/wan21/want2v.py:107`](../../../kenobi/models/wan21/want2v.py).
This was the in-flight fix `8b04208` during the Wan2.1 unification.

### Gotcha B: `k=0` for the image slot

If using I2V image hard-replace, **pin** `k[:, 0] = 0` for that slot.
The model sees a clean image; if you let `k[:, 0]` be a random
value (per the independent sampling), the q_sample call adds noise
to the already-replaced image slot and confuses the supervision
signal.

### Gotcha C: Gradient accumulation interacts with global_step

Lightning's `global_step` counts **optimizer steps** (post-grad-accum),
not raw forward passes. So if `accumulate_grad_batches=4` and you
train for 200 batches with `limit_train_batches=200`, you get
~50 global steps per epoch, not 200. Plan your `val_check_interval`
and learning-rate schedule accordingly.

### Gotcha D: SNR weighting at low-sigma

Min-SNR caps the weight at `gamma=5` to prevent low-noise
timesteps from dominating. Without it, training disproportionately
optimizes the easy "almost denoised" regime and underfits the hard
"start of denoising" regime. This is a meaningful quality regression
if you skip min-SNR weighting.

### Gotcha E: Validation must use the inference pipeline

The training step computes loss against the velocity target. That
loss can go down while inference quality goes down. Always run a
periodic **inference smoke** during training:

```yaml
trainer:
  val_check_interval: 50          # every 50 optimizer steps
  # In validation_step: pull a single image, run pipeline.generate(),
  # log to TB / W&B as a video. Doesn't replace the test gate, but
  # catches "loss-down, quality-down" early.
```

The smoke runs the unified inference loop at v1 settings
(`history_cfg_scale=0`). At v2 you can additionally smoke at
`history_cfg_scale=2` to catch HG-axis regressions.

## Effort estimates

Based on the obiwan worked examples:

| Item | Effort |
|---|---|
| v1 LoRA training scaffold (Lightning module, configs, scripts) | ~2 days |
| v1 LoRA proof training run (~200 steps, RealEstate10K-mini, MI300X) | ~4 hours wall-clock |
| v2 LoRA augmentation insertion + config + tests | ~0.5 day |
| v2 LoRA proof training run (same dataset, same compute) | ~4 hours wall-clock |
| Streaming-aware augmentation (future) | ~1-2 days design + 4-8 hours training |

The big cost is the training run itself, not the code. Plan for
~24-48 hours of MI300X-equivalent compute per LoRA iteration in
production-scale fine-tuning (not just proof runs).

## Reference implementation pointers

| Component | obiwan file |
|---|---|
| Wan2.2 LightningModule | [`yoda/models/wan22/lightning_module.py`](../../../yoda/models/wan22/lightning_module.py) |
| Wan2.1 LightningModule | [`yoda/models/wan21/lightning_module.py`](../../../yoda/models/wan21/lightning_module.py) |
| LoRA wrapper | [`yoda/training/lora.py`](../../../yoda/training/lora.py) |
| DiffusionLoss + SNR | [`yoda/training/losses.py`](../../../yoda/training/losses.py) |
| RealEstate10K-mini dataset (with `return_image=True`) | [`yoda/data/realestate10k_mini.py`](../../../yoda/data/realestate10k_mini.py) |
| v1 training config | [`yoda/config/training/finetune_dfot_wan22_lora.yaml`](../../../yoda/config/training/finetune_dfot_wan22_lora.yaml) |
| v1 proof experiment YAML | [`experiments/yoda/yoda_wan22_lora_proof_training.yaml`](../../../experiments/yoda/yoda_wan22_lora_proof_training.yaml) |

The v2 LoRA recipe is **not yet implemented** in obiwan — it's
tracked as future work in
[`TODO.md`](../../../TODO.md) under "v2 LoRA with HG-aware
augmentation". This skill captures the design; the implementation
is the natural next PR for any DF-enabled pipeline.

A copy-paste-ready training_step augmentation snippet is at
[`templates/hg_aware_training_step.py`](templates/hg_aware_training_step.py).

## Quality checks

- [ ] Per-frame `k` sampled independently across the temporal axis
      (not one `k` per sample broadcast).
- [ ] If using I2V image hard-replace: `k[:, 0] = 0` pinned for the
      replaced slot.
- [ ] Image-dropout probability set (default 0.1) so T2V capability
      is preserved.
- [ ] T5 encoded on its own device, then moved to DiT device.
- [ ] LoRA wraps **only** attention projections (q/k/v/o); norms
      and embeddings explicitly excluded.
- [ ] Validation smoke runs the inference pipeline periodically
      (not just the loss).
- [ ] LoRA ckpt round-trip verified by unit test.
- [ ] For v2 LoRA: HG-aware augmentation inserted with
      `hg_dropout_prob ∈ [0.3, 0.5]`.
- [ ] For v2 LoRA: validation includes both
      `history_cfg_scale=0` and `history_cfg_scale=2` settings.
