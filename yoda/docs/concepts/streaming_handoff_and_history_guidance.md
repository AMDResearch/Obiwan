# Streaming handoff and history guidance — intuition

This note explains **conceptually** how **single-window history-guided diffusion forcing** relates to **streaming** long videos in Yoda’s WAN2.2 pipeline. It avoids implementation detail; for code entry points see `yoda/models/pipeline_wan22.py` (`stream_generate`, `_get_cond_for_window`, `_generate_window_latent`).

---

## 1. What single-window HG already does

Inside **one** latent-time chunk:

- Some temporal slots are **held context** (e.g. the first latent frames coming from an encoded image): they are treated as **given**, not freely hallucinated.
- **History guidance** contrasts two fictions each denoising step: **trust that context** versus **replace it with uninformative noise**, then **combine** the two model predictions. That sharpens how strongly the model **respects** that context versus exploring alternatives.

Everything below assumes that picture is already acceptable.

---

## 2. Why streaming exists

One forward pass only scales to **finite** latent length (compute, memory, stable scheduling). **Streaming** means: generate a **long** timeline as a **sequence of chunks**, without inventing a separate “streaming architecture” — reuse the **same** local recipe chunk by chunk.

---

## 3. Core idea: each new chunk **inherits** the end of the previous chunk

After chunk **A** is finished, its **last few latent-time slices** are **real outputs** — they encode **what just happened** at the end of A.

For the **next** chunk **B**:

- Treat those slices exactly like **held-clean context** in the single-window story: they are **inputs**, not targets to invent from scratch.
- During **B**, each inner step **re-anchors** those slots to that inherited truth (same discipline as re-injecting the image-derived latents in shorter I2V).

**History guidance inside B** still does the same job: contrast **trusting** that inherited tail versus **pretending** it is meaningless noise, then blend. That keeps behavior inside **B** consistent while **respecting agreement with A** at the boundary.

So streaming does **not** change what HG *means*; it changes **where** the “given history” comes from — from the **still image** only on the first chunk, and from the **previous chunk’s ending** on later chunks.

---

## 4. Overlap vs stitching

Neighboring chunks **share** a short stretch of time at the boundary:

- At the **start** of **B**, that stretch **must match** the **end** of **A** (it is the conditioner).
- While denoising **B**, those slices behave like **fixed context**, not like free generation.

When you **concatenate** chunks into one timeline, you **must not paste that boundary twice**. Chunk **A** already **owns** those frames; chunk **B** **used them as anchors** to produce **what comes after**. The usual stitch rule is: **append only B’s genuinely new timeline** after the shared prefix, so overlap is **shared conditioning**, not **two copies** in the final video.

If you concatenated **full** chunks without dropping the duplicated prefix, you would **double-count** time at every boundary — wrong duration and repeated or inconsistent content.

---

## 5. Does HG “span” windows?

**No**, in the usual sense: history guidance runs **inside each chunk** — same pyramid + HG loop **per window**. There is **not** one giant batch-expanded HG across two chunks at once.

Streaming is **composition in time**: repeated **local** HG + held context, with context **handed forward** between chunks.

---

## 6. Alternatives (conceptual tradeoffs)

| Idea | Continuity across chunks | Stitch | Complexity |
|------|---------------------------|--------|------------|
| **Handoff:** tail of A conditions B; drop duplicate prefix when merging | Strong at boundaries | Correct single timeline | Low |
| **Every chunk conditions only on the image** | Weak — chunks need not agree with how the previous chunk ended | Trivial merge | Low |
| **Merge full chunks without removing overlap** | Broken — duplicated or inconsistent boundary frames | Wrong length / duplicated segments | Misleadingly “simple” |
| **Richer context** (e.g. blend several past chunks, or decode→re-encode) | Can help hard transitions | More bookkeeping | Higher cost / possible drift |

---

## 7. One-sentence summary

**Single-window HG** teaches how to respect **local** held history inside one generation; **streaming** repeats that recipe **chunk after chunk**, passing **the previous chunk’s ending forward as the next chunk’s beginning**, and **stitching** so boundary frames exist **once** in the final timeline.

---

## See also

- Learning path: `yoda/docs/learning-path/stage3-history-guidance.md`, `stage4-manager-mechanics.md`
- Design extension guide: `yoda/docs/DESIGN_DIFFUSION_FORCING.md` §4.4 (history guidance)
