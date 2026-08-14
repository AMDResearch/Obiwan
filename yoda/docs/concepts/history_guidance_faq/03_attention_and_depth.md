# 03 — Why context isn’t cross-attention; why we can’t skip self-attention or freeze depth at context

## Q1. Why can’t slots tagged as “context” be used as conditioning via the cross-attention circuit? Wouldn’t that be more efficient? Intuitively this looks like in-context conditioning happening here.

### Intuition

1. **Context here is not an outside prompt — it is part of the video state.** Held-context slots are the same kind of object as the frames you generate: noisy (or clean) latents on the same space–time grid. They are patchified into video tokens that sit in the main sequence `x`. They are already conditioned in the LLM “in-context” sense — earlier tokens talking to later tokens via self-attention.
2. **Cross-attention in this DiT is reserved for another modality.** In WAN2.2, cross-attention queries video tokens against **T5** embeddings. That separation exists because text lives in a different representation than the latent grid.
3. **“More efficient” via cross-attention is usually misleading here.** If history stays in `z` as tokens (as required by DF / HG), self-attention already connects every pair, including context → future. Adding a second attention path that re-feeds the same information is **redundant compute** unless you also remove history from `z`.
4. **HG is about state, not about a missing attention path.** HG compares two latent states (trust tail vs destroy tail) and blends predictions. It does not need a separate cross-attention to history.

### Architectural / mathematical reasons

Let video tokens be `x^{(i)} ∈ R^d`, `i = 1..L`. Each block does (roughly):

- Self-attention: `SA^{(i)} = Σ_j α_{ij} V(x^{(j)})`. Any future `i` aggregates context `j ∈ C` when `α_{ij} > 0`.
- Cross-attention to text: `CA_text^{(i)} = Σ_k β_{ik} V'(c^{(k)})`, where `c^{(k)}` are T5 tokens.

There is **no** `CA_hist` in pretrained WAN2.2; `context` in the backbone is **text only** (see `Wan22AttentionBlock` in kenobi). Context slots are conditioned onto future slots via `α_{ij}` — that is attention-based mixing; it is **self-attention**, not cross-attention.

If you keep history in `z` and also add a cross-attention bank for history, you double-represent the same signal. If you remove history from `z` and inject only via cross-attention, those positions stop existing as DF tokens with their own `(z_t, k)` — different problem, plus the pretrained checkpoint expects the full spatial–temporal latent grid.

DF couples conditioning to `(z_t, k)` per token. Replacing latent-held context with “only cross-attn” severs the link between **noise schedule** and those positions, unless the model is redesigned and retrained.

Attention cost already scales as `O(L^2)` including context tokens; adding cross-attention from history adds `O(L · L_h)` per layer **on top**, unless you shrink `L` — a major change, not a free lunch.

| Mechanism | Role for text | Role for history slots |
|-----------|----------------|------------------------|
| Cross-attention | External modality, language prior | **Not used** in WAN2.2 for history |
| Self-attention | Mixes all video tokens | Context ↔ future within one sequence |
| Latent + `k` | n/a | Defines who is noisy vs clean for diffusion |

---

## Q2. During the forward diffusion of a single block of spatio-temporal latents with HG, are context slots also denoised in the conditional branch? If we throw away those results anyway, why not avoid the calculation in self-attention itself?

### What happens

- **Outer Euler / state update:** Context slots are overwritten with `cond_latent` each step — they don’t accumulate a learned trajectory.
- **Inside one DiT forward:** The network still outputs velocity at every token, including context. That velocity feeds `delta` at those positions for one step, but that slice is discarded by the re-inject.

### Why we can’t cheaply skip self-attention there

- **Future tokens need context as keys / values.** Generation tokens must attend to context positions to “see the past.” Context must remain on the K/V side.
- **Skipping only queries at context is subtle.** In a stack of blocks, hidden states at context still participate in how information is packed before being read by later positions. Freezing or zeroing updates at context tokens layer-wise changes the function unless the model was trained that way; WAN checkpoints assume a standard full-token forward.
- **HG needs branch-consistent behavior.** Any pruning has to be branch- and step-consistent or you change the meaning of `pred_cond − pred_uncond`-style composition.
- **Real savings need sparse / block-attention kernels** or structured pruning that preserves behavior — not just masking some rows.

| Question | Answer |
|----------|--------|
| Are context tokens denoised in the conditional HG branch in the saved state? | No — replaced each outer step. |
| Does the net still compute outputs at those tokens? | Yes — full grid forward. |
| Can we skip self-attention there to save work trivially? | Not without tradeoffs (K/V still needed; deep behavior changes; training mismatch). |

---

## Q3. Explain the “depth” argument more — intuitively first, then architecturally.

### Intuition

Each video token is a note that gets rewritten every time it passes through another floor of the building (one transformer block). Context tokens are not labels glued to the side of the grid; they are full participants on every floor. Each floor does roughly: talk to neighbors (self-attention), read the prompt (cross-attention to text), small MLP. After each floor, the note at every position — including context — says something richer than “raw patch of latent.”

When a future token looks back at a past token, it usually attends to **whatever representation that past token has become after several floors of rewriting**. That packs local consistency, interaction with the prompt, and how this patch relates to nearby patches.

If you freeze or zero updates at context tokens after floor 1:

- The past stops evolving the way the network was trained to evolve it.
- Future tokens still query those positions as K/V on later floors.

You’ve changed what “past” means inside the stack. The model assumes context tokens get the **same** block recipe as everyone else. Freezing breaks that contract unless you also trained with freezing.

**Analogy:** Outer reinjection is gluing anchors to the timeline between Euler steps; inside one forward pass, context tokens are speakers in a meeting. If you gag some speakers after their first sentence, others still try to listen — but now they’re hearing frozen first sentences instead of fully developed contributions. The conversation is no longer the same function.

### Architectural detail (WAN2.2-style block)

Each block does:

1. Self-attention — every token queries all tokens (incl. context).
2. Cross-attention to text — each token pulls from T5.
3. FFN — per-token nonlinearity.

After block `ℓ`, hidden state at a context position `h_j^(ℓ)` is generally not `h_j^(ℓ-1)` plus something trivial; it has been mixed with neighbors and text.

At block `ℓ+1`, when a generation token `i` computes attention scores `α_{ij}`, it uses **current** queries `Q_i` against **current** keys `K_j` built from `h_j^(ℓ)`. Those `K_j` for `j` in context carry text-conditioned, neighbor-mixed information.

If you stop updating `h_j` at some `ℓ` but continue updating `h_i`:

- Queries `Q_i` evolve.
- Keys/values at `j` stay stuck at older geometry.

That is **not** the same map `v_θ` the checkpoint learned, which assumed symmetric depth updates for all positions in the tensor.

### Tie-back

Outer reinjection resets `z` between Euler steps; inner depth is where pretrained WAN defines how past and future representations co-evolve. Skipping Euler updates at context ≠ skipping internal block computations at those positions.
