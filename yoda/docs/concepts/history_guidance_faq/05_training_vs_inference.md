# 05 — Image slot vs HG; training vs inference

## Q1. Is the image input at the first temporal slot treated the same way as a history-guidance slot? Or does it receive special treatment?

In `YodaWan22TI2V`’s autoregressive + HG path, the image-conditioned first latent slot(s) are **not** handled by a separate HG mode. They are exactly the leading `context_frames` slots: same `context_mask`, same HG `prepare` / `compose`, same re-inject `cond_latent` each step.

So for HG mechanics the first temporal slot is treated like any other context slot. With default `context_frames = 1`, that means only that slot exists as context, and it happens to be filled from the encoded image.

```text
yoda/models/pipeline_wan22.py: _run_denoise_autoregressive
context_mask = torch.zeros(1, T_lat, ...)
context_mask[:, :context_frames] = 1
...
if context_frames > 0:
    z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)
```

Where the image **does** get special treatment is **outside HG**: in how `cond_latent[:, :context_frames]` is **constructed**.

- First window: `cond_latent` comes from VAE-encoding the input image (zeros elsewhere if multi-slot).
- Streaming later windows: those leading slots can come from the previous chunk’s tail (`pre_encoded_cond_latent`).

Once `cond_latent` is fixed, HG treats slot 0 like slot `context_frames - 1`. There is no special HG branch for “image vs history.”

### Optional nuance

`HistoryGuidance` distinguishes `1 = GT history` vs `2 = generated history` in its docstring, used by other pipelines. **`pipeline_wan22`** always uses `1` for `[:context_frames]` — no extra distinction for image vs handoff.

---

## Q2. If HG is a sampling-time trick, why fine-tune WAN2.2? Are we changing the objective? WAN2.2 already supports per-token timestep conditioning.

### HG does not require fine-tuning

History guidance is purely how you sample at inference (extra forwards + blend). The base WAN2.2 checkpoint can be run with HG without any Yoda fine-tune — same as text CFG on a frozen model. So you do not fine-tune **for** HG.

### What fine-tuning actually changes

In this stack, fine-tuning targets **diffusion forcing** — per-frame `k`, flow-matching loss, dataset, optional LoRA — **not** HG.

| Piece | Role |
|-------|------|
| HG | Inference-only sampler trick; no gradient through HG in this repo. |
| DF fine-tune | Changes what the DiT predicts under random per-frame `k`, with SNR weighting, on your data, with optional first-frame I2V trick. **Does** change the optimization objective for trainable params (here, mostly LoRA). |

WAN2.2 supports per-token / per-frame timestep **inputs** — that’s architecture. It does **not** mean the released weights were already optimized for **your** DF training recipe (your `k` distribution, your SNR weighting, RealEstate10K mini, image dropout, etc.).

### Confirming HG is inference-only in this repo

`yoda/training/lightning_module_wan22.py` does **not** import or use `HistoryGuidance`. The training step is one noise sample, one `dit_adapter` forward, flow-matching loss — no doubled batch, no noisy-history branch. HG appears only in `_run_denoise_autoregressive` on the inference side.

### Intuition

- **HG:** at sample time, how do we combine “trust history” vs “ignore history” predictions? Frozen weights are enough to run that.
- **DF fine-tune:** should the velocity field be **better** when noise levels differ per frame, on **our** clips and prompts? Base WAN2.2 was trained for the original task and distribution; DF LoRA nudges the denoiser toward your DF signal without retraining the full 5B.

### One sentence

HG is orthogonal to fine-tuning: you do not need LoRA for HG; you might still want DF LoRA to adapt the model to per-frame noise supervision and your data, even though the backbone already accepts per-token timesteps.
