# 01 — HG basics and interaction with text guidance

## Q1. How are history frames being used to “condition” denoising in the WAN2.2 implementation? Is it CFG? If so, how does it interact with text guidance — are they layered independently?

There are **two different mechanisms** in `YodaWan22TI2V`; do not conflate them.

### A. Held-clean context frames (I2V conditioning) — not CFG

For the first `context_frames` latent time steps, the pipeline **fixes** the VAE-encoded image (or the streaming context tail) and **does not** denoise those slots: per-frame `k` is the sentinel **`-1`**, which the adapter maps to a clean timestep (`0`), and the mask **re-injects** `cond_latent` after every scheduler step.

```text
yoda/models/pipeline_wan22.py: _run_denoise (Stage 0)
- k_template[:, :context_frames] = -1.0
- inside the step loop: latent = (1 - mask2) * cond_latent + mask2 * latent
```

So “first-frame / image / handoff” conditioning is **hard conditioning** via mask + `k = -1` + re-injection, not via a guidance formula.

### B. History guidance (HG) — yes, CFG-style, but joint with text

**Only on the autoregressive path** (`scheduling="autoregressive"`), Yoda uses `HistoryGuidance` from `yoda/models/history_guidance.py`. For vanilla HG (`num_hist=2`) `prepare` does:

- **Unconditional row:** for temporal slots in `context_mask >= 1`, set `from_k = timesteps - 1` (max noise) and mark `cond_mask = True` so the caller swaps in **null text**.
- **Conditional row:** same slots get `from_k = 0` (clean history) and prompt text is kept.

Then `compose` mixes per a single guidance scale `w`:

```text
pred_guided = w * pred_cond - (w - 1) * pred_uncond
```

**Therefore:** history bias is **CFG-shaped** (two predictions, linear blend), but it is **not** “text-CFG × history-CFG” with two independent scales. The unconditional branch is `noisy history + null text`; the conditional branch is `clean history + prompt text`. One scale `w` mixes those two **joint** predictions. The file header in `yoda/models/history_guidance.py` is explicit about this.

### Stage 0 vs Stage 1 routing

| Path | Function | Guidance |
|------|----------|---------|
| `scheduling="full_sequence"` | `_run_denoise` | Plain text CFG when `guide_scale > 1` |
| `scheduling="autoregressive"` | `_run_denoise_autoregressive` | HG (`history_guidance` / `history_guidance_scale`) |

```mermaid
flowchart LR
  Q["generate / _generate_window_latent"]
  Q --> C{"scheduling?"}
  C -->|"full_sequence"| S0["_run_denoise — text CFG only"]
  C -->|"autoregressive"| S1["_run_denoise_autoregressive — HG optional"]
```

### Diagram: AR step with vanilla HG

```mermaid
flowchart TB
  subgraph held["Held-clean I2V (every step)"]
    M["mask2 + k=-1 on context_frames + re-inject cond_latent"]
  end
  subgraph hg["History guidance (one DiT batch, nh=2)"]
    P["prepare: expand z, k; uncond: history slots → max noise + cond_mask; cond: history → k=0"]
    T["text_selected: uncond rows → T5 null; cond rows → T5 prompt"]
    F["dit_adapter(z_exp, from_k_exp, text_selected)"]
    C["compose: pred_guided = w * pred_cond - (w-1) * pred_uncond"]
    P --> T --> F --> C
  end
  held --> hg
```

---

## Q2. Are stage 0 and stage 1 run together during forward inference with HG?

**No.** You pick one denoise path via `scheduling`:

- `scheduling="full_sequence"` → `_run_denoise`: UniPC (or DPM++), per-step text CFG when `guide_scale > 1`, **no** `HistoryGuidanceManager`.
- `scheduling="autoregressive"` → `_run_denoise_autoregressive`: pyramid + Euler steps + **HG**.

If you want both behaviors you run **two separate invocations**, not one combined forward. **Streaming** still calls `_generate_window_latent` per window; each window uses the chosen `scheduling` for that call.
