# 02 — Branches: clean vs noisy history; intuition for the “unconditional”

## Q1. For the conditional row in HG, how are temporal slots tagged as “clean history”? Does this imply that the slots being denoised are implicitly causal?

Nothing is labeled with the word “clean.” HG slots are whatever **`context_mask`** marks as context: `0 = generate`, `1 = GT history`, `2 = generated history`. The manager turns that into a boolean region:

```text
yoda/models/history_guidance.py
self.is_context = (context_mask >= 1)  # [B, T]
```

For **vanilla** HG, on each expanded row only `from_k` is rewritten on those slots:

- Conditional row (`cond_rows`): on `is_context`, set `from_k = 0` → treated as clean for that step (flow matching: σ ≈ 0).
- Unconditional row: same indices get `from_k = timesteps - 1`, then `q_sample` rebuilds `z` there so history looks maximally noisy.

In WAN2.2 autoregressive I2V, only the leading slots are tagged:

```text
yoda/models/pipeline_wan22.py: _run_denoise_autoregressive
context_mask = torch.zeros(1, T_lat, ...)
context_mask[:, :context_frames] = 1
```

Default `context_frames = 1` → only latent time index 0 is HG history. Generation slots (`context_mask == 0`) are not overwritten by HG; they keep `from_k` from the pyramid schedule on both branches.

### Is it causal?

Two different notions:

1. **Schedule causality (yes, in DF sense).** Autoregressive mode uses a **pyramid** schedule where earlier latent frames finish denoising before later ones (`yoda/models/scheduling.py: _generate_autoregressive_matrix`).
2. **Attention causality (not implied).** HG does **not** install causal attention. Token-level masking is the backbone’s concern, not HG’s. HG only reshapes the **noise level / latent** at history slots between the two branches.

```mermaid
flowchart TB
  subgraph tag["Who counts as history for HG?"]
    CM["context_mask[t] in {1, 2} ⟺ is_context[t]"]
    CM --> HK["cond row: from_k[t]=0 on is_context\nuncond row: from_k[t]=T-1, then q_sample"]
  end
  subgraph gen["Generation slots context_mask[t]==0"]
    PY["from_k[t] from pyramid only;\nHG does not flip k on these"]
  end
  subgraph stagger["Autoregressive pyramid"]
    PYR["Earlier gen frames reach -1 before later ones (scheduling.py)"]
  end
```

---

## Q2. In the unconditional branch, the history frames tagged as history have full noise, yes?

Yes. In vanilla HG the unconditional expanded row is the one where `cond_mask` is True (text dropped to null). For every history slot (`context_mask >= 1`), `from_k` is set to `timesteps - 1` — the top discrete noise index. After that, `prepare` runs `q_sample` on rows where `from_k` changed, so those history slots in `z` are re-drawn at that high-noise level (shared `noise` per batch index keeps generation slots aligned).

“Full noise” means **maximum schedule noise (`k = T-1`) plus `q_sample`**, not random pixels disconnected from the forward process.

---

## Q3. Are the slots held as context in HG denoised in either branch?

**Outer state update:** No. After Euler, leading context slots are **overwritten** with `cond_latent`:

```text
yoda/models/pipeline_wan22.py: _run_denoise_autoregressive
if context_frames > 0:
    z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)
```

So context slots do **not** follow an independent denoise trajectory across steps.

**Inside one DiT forward:** The model still produces predictions at those positions in **both** branches with different `k` and (after `q_sample`) different `z`. That participation is what makes HG meaningful. But the per-step **state** at those slots is reset, not carried.

So: not denoised in the saved-state sense; still computed inside the forward; reset every step.

---

## Q4. Intuition — how does “conditioning with full noise” equate to unconditional prediction (set text aside)?

For HG, history slots are **conditioning variables**: they tell the denoiser “this is what the past looks like in latent space.”

| Axis | Conditional | Unconditional |
|------|--------------|----------------|
| Text CFG | Prompt embeddings | Null/dropped embeddings |
| History guidance | Clean history latents (`k → 0`) | Max-noise history (`k → T-1`, then `q_sample`) |

If those slots are replaced with maximum-noise latents, you’ve **destroyed** the information the model could use to lock motion, appearance, or continuity. From the model’s point of view the history region no longer says “this is the previous frame”; it says “random draw at high σ.” The network still produces some velocity (it must denoise somewhere), but it cannot use history as a consistent constraint — that is the **history-ablated** prediction.

Then `compose` mixes those two predictions so the **delta** attributed to “having real history” is explicit — same logic as `pred_cond - pred_uncond` for text. You are not asking the model to literally “generate from nothing”; you are giving it a counterfactual where the conditioning channel is uninformative, and combining.

**One-line intuition:** Max noise on context slots is not “unconditional generation from scratch”; it is **“conditional generation where the past is intentionally made uninformative,”** which plays the same negative-term role that null text plays for semantics.
