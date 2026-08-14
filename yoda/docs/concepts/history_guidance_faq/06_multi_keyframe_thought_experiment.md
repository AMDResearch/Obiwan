# 06 — WAN2.2 I2V masking parity and multi-keyframe thought experiment

## Q1. In the WAN2.2 I2V model (kenobi), is the context image treated the same way as in diffusion forcing — i.e. is the slot containing the image-context pushed through the DiT layers like any other slot, and reset back to the input image at each denoising step?

**Yes — same mechanics.** Kenobi’s `WanTI2V._run_denoise` uses exactly the mask + per-token timestep + re-inject discipline that Yoda’s Stage 0 path inherits. The only difference is *per-frame `k`*; the image-context handling itself is identical.

Relevant code (paraphrased; see `kenobi/models/wan22/ti2v.py`):

```text
mask2 = masks_like([noise], zero=use_mask)  # zero at the first temporal slot
mask2_tensor = mask2[0]                      # [C, T, H, W]

# Initial latent: clean image at slot 0, noise elsewhere.
latent = (1 - mask2) * cond_latent + mask2 * latent

# Per-token timestep tensor for DiT (slot 0 → t=0, others → scheduler t).
temp_ts = (mask2_tensor[0][:, ::patch_h, ::patch_w] * t).flatten()
timestep = temp_ts.unsqueeze(0)

# Inside each scheduler step:
noise_pred = dit(latent, timestep, text)
latent     = scheduler.step(noise_pred, t, latent)
latent     = (1 - mask2) * cond_latent + mask2 * latent   # re-inject
```

Mapping to your two sub-questions:

1. **Is the image-context slot pushed through DiT layers like any other slot?**
   **Yes.** The first temporal slot stays in the same latent tensor `x` and is patchified, attended to, modulated, and cross-attended to text exactly like every other token. The only thing that differs is its **per-token timestep**: `mask2 * t` clamps the clean slot’s timestep to `0`; other tokens get the scheduler’s current `t`. Architectural treatment is identical.

2. **Is the context slot “reset” to the input image at each denoising step?**
   **Yes.** Every step ends with `(1 - mask2) * cond_latent + mask2 * latent`, which overwrites the first temporal slot back to the VAE-encoded image regardless of what the scheduler step did there.

### Comparison table

| Aspect | Kenobi WAN2.2 TI2V (`ti2v.py`) | Yoda Stage 0 (`pipeline_wan22._run_denoise`) | Yoda Stage 1 (`_run_denoise_autoregressive`) |
|--------|--------------------------------|----------------------------------------------|-----------------------------------------------|
| Held-clean slot mechanism | `mask2` + per-token timestep + re-inject | Same (`mask2` + `k = -1` mapped to `0` in adapter + re-inject) | Same idea via `context_mask` + `cond_latent` re-inject |
| Per-frame `k` | Effectively `[0, t, t, …, t]` (mask × scalar `t`) | Same `[-1, t, t, …, t]`, sentinel mapped to `0` inside adapter | Full pyramid `k[B, T]` with HG branches |
| HG | No | No (text CFG only) | Yes (vanilla / fractional / temporal) |

So the image slot is **mask-held + reinjected**, not architecturally special inside the DiT — just timestep-clamped and forced back to `cond_latent` after every scheduler step.

---

## Q2. Thought experiment: if one were to provide multiple images as context slots across the temporal dimension (like keyframes), would both kenobi WAN2.2 I2V and the HF version of that model still work — inference-only?

**Short answer:** mechanically **yes** in kenobi’s pipeline (with one helper edit). Stock HF wrappers usually don’t expose multi-keyframe inputs today, even with the same checkpoint. Either way, **the model was never trained on this distribution**, so it will run but quality is the open question.

### Why it runs mechanically

The mask + reinject machinery is **already general across temporal slots**. Nothing in `_run_denoise` is hard-coded to “index 0 only”; everything per-token timestep and reinject is just `mask2_tensor * (…)`. Concretely, if `mask2_tensor` is zero at `t = 0`, that slot is held clean. If it’s zero at `t = 0, 30, 60`, all three are held clean — same machinery, different mask.

The only piece that hard-codes “first slot only” is the helper:

```text
kenobi/models/wan22/utils.py: masks_like(zero=True)
  → zeroes only mask2[..., 0, ...]
```

So a custom multi-slot mask + multi-slot `cond_latent` (each held slot filled with its VAE-encoded keyframe latent) feeds `_run_denoise` unchanged. **Inference-only**, no retraining.

The same point applies to Yoda’s Stage 1 path: `context_mask[:, :context_frames] = 1` is already a general N-slot construct, just contiguous from the front. A non-contiguous keyframe layout would extend the same idea (zero at arbitrary indices of `mask2`, or `1` at arbitrary indices of `context_mask`).

### “HF version” — two cases

| HF interpretation | Will it run multi-keyframe? | Why |
|--------------------|-----------------------------|-----|
| Same `Wan-AI/Wan2.2-TI2V-5B` checkpoint, stock `diffusers` / HF Space pipeline wrapper | **Usually not as-is** | The wrapper typically only exposes first-frame I2V because that is what the model card documents and the reference scripts ship. |
| Manual call into the same transformer with your own mask + `cond_latent` | **Yes** | The transformer doesn’t care about slot identity; it only sees per-token timestep. |
| Different WAN variant designed for keyframes (e.g. FLF2V-style first-last-frame, or a future “keyframe” checkpoint) | **Yes, purpose-built** | Trained for that conditioning channel. Best-case quality. |

The **weights** in kenobi vs HF are identical (same Hugging Face hub checkpoint). The asymmetry is in the **pipeline wrapper**, not the model.

### What might break quality

Even though it runs, the model was trained only with **first-frame** held clean. Multi-keyframe inference is **zero-shot extrapolation** for TI2V-5B. Expect some / all of:

1. **Inter-keyframe interpolation** — closer keyframes (small content / appearance change) work better; large jumps risk morphing or stale-motion artifacts.
2. **Seams at non-first keyframes** — those slots are deterministically reinjected, but the model never trained to *respect* a future keyframe and may not satisfy it smoothly.
3. **Per-token timestep math is fine** — `temp_ts = mask2 * t` cleanly clamps every zeroed slot to `t = 0` without architectural mismatch.
4. **VAE temporal compression alignment** — keyframes in pixel time land on integer latent indices only at multiples of the VAE’s temporal stride; off-grid keyframes round to the nearest latent slot.
5. **Text CFG still applies normally**, and HG (if you also run Stage 1) would treat all your held slots as `context_mask >= 1` and run the usual two-branch composition; mechanics unchanged, quality unknown.
6. **Latent prior mismatch** — the model has a learned “clean ≈ index 0” bias; multi-clean violates it, so early-step artifacts at the other keyframes are plausible.

### Reality-check matrix

| Variant | Will it run? | Will it look right? | Why |
|---------|--------------|----------------------|-----|
| Kenobi `WanTI2V` with custom multi-slot `mask2` | Yes (1 helper edit to `masks_like`) | Maybe; depends on keyframe spacing and content drift | All machinery is per-token; not first-frame-specific |
| Yoda Stage 1 with non-contiguous `context_mask` and multi-slot `cond_latent` | Yes (already general) | Same caveat; HG was tuned for tail/handoff context, not arbitrary keyframes | `context_mask[:, :context_frames] = 1` is just one shape of mask |
| HF stock WAN2.2 TI2V pipeline | Likely not as-is | n/a | Wrapper doesn’t expose multi-keyframe inputs; needs a fork or low-level call |
| HF + manual transformer call with custom mask | Yes | Same quality caveats | Transformer is mask-agnostic |
| HF “keyframe / FLF” WAN variant (different checkpoint) | Yes, designed for it | Best-case | Trained for that |

### Practical recommendation

- For **prototyping** the idea: kenobi `WanTI2V` is the cleanest place — extend `masks_like` to accept a multi-index zero mask (or build the mask outside and pass it in), write all your VAE-encoded keyframe latents into `cond_latent`, and call `_run_denoise` as usual.
- For **best quality**: a purpose-trained keyframe checkpoint (FLF2V-style) is the right path. TI2V-5B can produce useful-looking videos with multi-keyframe input zero-shot, but it is not what the supervised training optimized for.

### Tie back to the FAQ

The reason this thought experiment works at all is the principle laid out in `05_training_vs_inference.md`: WAN2.2 already accepts **per-token timesteps**, and the I2V “held image” is just a special case of that. Multi-keyframe is the **same** mechanism applied to more than one temporal index — no architectural change required. Whether the *trained behaviour* generalizes to that input distribution is a separate, empirical question.
