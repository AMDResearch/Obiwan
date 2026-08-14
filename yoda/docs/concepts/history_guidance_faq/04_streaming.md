# 04 — Streaming inference with HG

## Q1. How is HG composed into streaming generation during inference? Step by step from what we already understand. Does HG use overlapping windows?

### What stays the same each window

Every window still runs the single-window recipe:

1. Build `cond_latent`: the first `context_frames` latent time steps are held clean (image on window 0; tail of previous window on later windows).
2. Initialize `z` from noise + inject cond on those slots.
3. Run `scheduling="autoregressive"` → pyramid `sched`, loop over steps.
4. Each step: `HistoryGuidance.prepare` → two (vanilla) branches → `dit_adapter` → `compose` → Euler update `z` → re-inject `cond_latent` on context slots.

HG does not change meaning in streaming; it still contrasts clean history vs max-noise history on whatever slots `context_mask` marks (`>= 1`), and text null on the uncond row. Streaming only changes **what those context latents are** after window 0.

### Streaming-specific bookkeeping

Source: `yoda/models/pipeline_wan22.py: stream_generate / _get_cond_for_window / _generate_window_latent`.

1. **Plan windows** from `total_frames`, `window_frames`, VAE stride. Compute `t_lat_win`, `new_lat_per_win = t_lat_win - context_frames`, and `num_windows`.
2. **Window 0:** `_get_cond_for_window(0, ...)` VAE-encodes the input image; `image` is used; run the full single-window AR + HG. Save `prev_last_latent = win_latent[:, -context_frames:]`.
3. **Window i ≥ 1:** `_get_cond_for_window` returns `prev_last_latent`. That tensor is passed as `pre_encoded_cond_latent` and fills `cond_latent[:, :context_frames]` from the previous window’s end. Same denoise loop + HG inside this window.
4. **Stitching:** Window 0 contributes the full `win_latent`. Later windows contribute `win_latent[:, context_frames:]` only — the leading slots are duplicates of the previous window’s tail and are dropped.
5. **Concat + decode:** Concatenate along latent time, trim to `target_t_lat`, then a **single** VAE decode.

Optional `boundary_frames_check.json` records L2 distance between `prev_last_latent` and the new window’s reconstruction of those slots — diagnostic only.

### Does HG use overlapping windows?

- **HG itself** does not define windows. **Streaming** does.
- **Overlap:** Yes — each new window starts with `context_frames` latent slots copied from the previous window’s end. That is the handoff overlap.
- Those overlapping slots are conditioning only; when stitching the final timeline they are dropped from later windows so frames are not counted twice.
- **HG runs separately inside each window;** there is no batch-expanded HG across two windows at once.

**Overlap in conditioning, no overlap in the stitched timeline.**

```mermaid
flowchart TB
  subgraph w0["Window 0"]
    I["Image → cond_latent[:, :cf]"]
    D0["Autoregressive denoise + HG per step + reinject cond"]
    O0["win_latent [C, T_win, H, W]"]
    I --> D0 --> O0
  end
  subgraph w1["Window 1+"]
    H["prev_last_latent = O0[:, -cf:]"]
    C["cond_latent[:, :cf] = H"]
    D1["Same inner loop: HG + pyramid + reinject"]
    O1["win_latent"]
    H --> C --> D1 --> O1
  end
  subgraph stitch["Stitch"]
    S["full = cat(O0, O1[:, cf:], O2[:, cf:], ...)"]
  end
  O0 --> stitch
  O1 --> stitch
```

---

## Q2. Disentangle the streaming explanation from references to code; intuition only.

### Single-window HG (recap)

Inside one chunk of time, some latent-time slices are held context (e.g. first latent frames coming from an encoded image): they are treated as given, not freely hallucinated. History guidance contrasts two fictions per step (trust that context vs replace it with uninformative noise) and combines the two model predictions.

### Why streaming exists

A single forward only scales to finite latent length. Streaming generates a long timeline as a sequence of chunks, reusing the same local recipe per chunk.

### Core idea: each new chunk inherits the end of the previous chunk

After chunk **A** finishes, its last few latent-time slices encode “what just happened.” For chunk **B**:

- Treat those slices like held-clean context in the single-window story; re-anchor them every inner step.
- HG inside B still contrasts trusting that inherited tail vs noisy tail, then blends.

So the meaning of HG does not change; the source of “given history” changes — image only on the first chunk, previous chunk’s ending after that.

### Overlap vs stitching

Neighboring chunks share a short stretch of time. At the start of B, that stretch must match the end of A (it is the conditioner). When concatenating into one timeline, we keep A’s version of those frames and append only B’s genuinely new content. Otherwise we would double-count and produce wrong duration / repeated content.

### Alternatives

| Approach | Continuity | Stitching | Complexity |
|----------|------------|-----------|------------|
| Handoff: tail of A conditions B; drop duplicate prefix | Strong at boundaries | Correct length | Low |
| Image-only each window | Weak across chunks | Trivial merge | Low |
| Full chunks concatenated without removing overlap | Broken / duplicated | Wrong unless deduped | Misleadingly “simple” |
| Richer context (blend several pasts, decode→re-encode) | Can help hard transitions | More bookkeeping | Higher cost / drift |

### One sentence

Single-window HG teaches the model to respect local held history; streaming repeats that recipe chunk by chunk, handing the previous chunk’s ending forward as the next chunk’s beginning, and stitches so boundary frames exist exactly once in the final timeline.

---

## Q3. Is streaming causal across windows?

**Yes (across windows).** Window 0 only sees the input image. Window `i > 0` only sees `prev_last_latent` (tail of window `i − 1`). Nothing reads a future chunk. The handoff chain is strictly past → future.

**Inside one window:** mixed.

- **Schedule:** the pyramid stage advances earlier latent frames first — “causal” in the diffusion-forcing schedule sense.
- **Attention:** the WAN2.2 DiT runs self-attention over all tokens in the window. Streaming does not add token-level causal masking; whether the backbone enforces it is a separate matter.

| Scope | Causal? |
|-------|---------|
| Chunk `i` depends only on chunks `≤ i` | Yes |
| Inside chunk: attention only past → future | Not guaranteed |
