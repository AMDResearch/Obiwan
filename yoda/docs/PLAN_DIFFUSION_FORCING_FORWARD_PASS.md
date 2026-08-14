# Plan: Fix Diffusion Forcing Forward Pass (Yoda)

**Date:** 2026-02-23  
**Branch:** `feature/yoda-df-forward-pass` (fork of `feature/yoda`)  
**Scope:** Fix and extend the forward pass in `yoda` so that per-frame noise levels (k) are used correctly for diffusion forcing, without modifying the original WAN backbone and without adding dependencies on SkyReels-V2.

---

## 1. Problem Summary

The current Yoda implementation in `yoda/models/wan_dit_dfot.py` **averages** per-frame noise levels before calling the WAN DiT backbone:

```python
# Current (incorrect) approach in WanDiTDiffusionForcingAdapter.forward()
k_mean = k.float().mean(dim=1)  # [B, T] -> [B]
t_emb = self._get_timestep_embedding(k_mean, self.backbone.hidden_size)
pred = self.backbone(z=z, timestep=t_emb, encoder_hidden_states=text_embeds)
```

**Why this is wrong:** Diffusion forcing requires **independent noise levels per frame**. Each latent frame should be conditioned on its **own** timestep embedding. Averaging k over time collapses that to a single timestep per sample and loses the "partial masking" semantics (clean vs noisy frames in the same forward pass).

**Reference (concept only, no code dependency):** SkyReels-V2 and its doc `ARCHITECTURE_DIFFUSION_FORCING.md` describe the correct design: when `t` has shape `[B, F]`, time embeddings are computed per frame and then expanded to **per-position** (each (frame, h, w) token gets its frame's embedding). The same WAN backbone is used; only the conditioning (shape of `t` and how `e`/`e0` are built and passed to blocks) changes.

---

## 2. Design Principles (Obiwan Philosophy)

- **Do not modify** `kenobi/models/wan21/dit/backbones/wan_dit_backbone.py`. Any change for diffusion forcing must be done by **subclassing or extending** in the yoda package.
- **No dependencies** on SkyReels-V2 paths or imports; use it only as a reference for the algorithm.
- **Reuse** holocron and kenobi building blocks where possible; extend only where necessary for per-position timestep conditioning.
- **Keep** the existing Yoda APIs: `WanDiTDiffusionForcingAdapter.forward(z, k, text_embeds, ...)`, `q_sample`, `get_snr`, and the training loop that samples `k` of shape `[B, T_latent]`.

---

## 3. Target Behavior

- **Input:** `k` of shape `[B, T_latent]` (independent noise level per frame).
- **Conditioning:** Each (batch, frame, height, width) position in the patchified sequence should receive the **timestep embedding for its frame**, not a single global or averaged timestep.
- **Output:** Same as today: predicted noise/velocity `[B, C, T_latent, H, W]`.
- **Backward compatibility:** When a single timestep per sample is desired (e.g. for tests), the implementation can accept `k` of shape `[B]` and treat it as broadcast to all frames, or keep a single-t path that uses the original backbone behavior.

---

## 4. Implementation Plan

### 4.1 Per-frame time embedding and per-position modulation (reference)

Conceptually (no SkyReels code dependency):

1. **Time embedding:** For `k` of shape `[B, T_latent]`, flatten to `[B*T_latent]`, compute sinusoidal embedding, then MLP → `e` of shape `[B*T_latent, dim]`. Project to modulation form → `e0` of shape `[B*T_latent, 6, dim]`.
2. **Per-position expansion:** Map frame index to sequence positions. After patchify, the sequence has length `L = T_patches * H_patches * W_patches`. Each token belongs to one frame. Reshape `e0` to `[B, T_latent, 1, 1, 6, dim]`, expand to `[B, T_latent, H_patches, W_patches, 6, dim]`, then flatten to `[B, L, 6, dim]` (with correct ordering so token `l` gets the embedding of its frame). Pass this as the modulation input to the transformer blocks.
3. **Blocks:** They must accept modulation of shape `[B, L, 6, dim]` (per-position) and apply it per token. Today holocron's `GenericDiTTransformerBlock` and AdaLN-Zero expect `e` of shape `[B, 6, dim]` (one per batch element). So we need a path where `e` can be per-position.

### 4.2 Option A: Extend holocron (preferred if minimal and backward compatible)

- **Where:** `holocron/modules/transformer/dit_block.py`, `holocron/modules/transformer/modulation.py`.
- **What:**
  - In the DiT block's `forward`, when `e.dim() == 4` (e.g. `[B, L, 6, dim]`), treat as per-position modulation: chunk along the "6" dimension per position and apply modulation per token. When `e.dim() == 3` (e.g. `[B, 6, dim]`), keep current behavior (broadcast per batch).
  - In AdaLN-Zero (and any other modulation used by WAN), support the same: when `(self.modulation + e)` has an extra sequence dimension, chunk and apply per position so that `apply_self_attn_modulation`, `apply_self_attn_gate`, and FFN modulation/gate all receive per-token parameters.
- **Constraint:** No change to checkpoint naming or to the existing `[B, 6, dim]` behavior; only add a branch for the 4D case.

### 4.3 Option B: Yoda-only extension (if holocron changes are undesirable)

- **Where:** `yoda/models/` (new or existing module).
- **What:**
  - **WanDiTBackboneDF:** A subclass of `WanDiTBackbone` (from kenobi) that overrides `forward` only. It accepts `t` of shape `[B]` or `[B, T_latent]`. When `t.dim() == 2`, compute per-frame time embedding and expand to per-position `e0` of shape `[B, L, 6, dim]`. Then call the same `self.blocks` and `self.head` with this `e0`. For this to work, the **blocks** must accept per-position `e`. So either:
    - Use Option A (extend holocron blocks to accept 4D `e`), or
    - Define in yoda a **DF-specific block** that subclasses `GenericDiTTransformerBlock` and overrides the part that chunks and applies modulation so it supports `e` of shape `[B, L, 6, dim]`. Then `WanDiTBackboneDF` would need to use these DF blocks instead of the base blocks (e.g. by building its own `nn.ModuleList` of DF blocks and copying weights from the pretrained backbone).
- **Recommendation:** Prefer Option A for a single, maintainable path; Option B only if the repo policy forbids holocron changes for this feature.

### 4.4 Adapter and backbone API alignment

- **Current adapter** calls `self.backbone(z=z, timestep=t_emb, encoder_hidden_states=text_embeds)`. The WAN backbone's `forward` signature is `(x, t, context, seq_len)` and expects `x` as a **list** of tensors `[C, T, H, W]` (one per batch item), `t` as `[B]`, and `context` as a list of text embeddings. So the adapter must be updated to:
  - Convert `z` `[B, C, T, H, W]` to list of `B` tensors of shape `[C, T, H, W]`.
  - Pass `t` (or the per-frame `t` for the DF path) and `context` in the form the backbone expects (list of text embeddings, possibly stacked/padded to match kenobi's expectations).
  - Pass `seq_len` (derived from patchified size or a config).
- **DF path:** When using `WanDiTBackboneDF`, the adapter should pass `k` (or a 2D timestep tensor) so the backbone can compute per-frame time embedding and per-position modulation internally. The adapter continues to own `q_sample`, `get_snr`, and `_get_timestep_embedding` only for any single-t fallback or for head conditioning if needed.

### 4.5 Concrete steps (summary)

1. **Fork and branch**
   - Done: `feature/yoda-df-forward-pass` created from `feature/yoda`.

2. **Decide extension point (Option A vs B)**
   - Prefer Option A: extend holocron's `GenericDiTTransformerBlock` and AdaLN-Zero modulation to support per-position `e` when `e.dim() == 4`, without changing behavior for `e.dim() == 3`.

3. **Implement per-frame time embedding and per-position conditioning**
   - In yoda: add `WanDiTBackboneDF` (subclass of `WanDiTBackbone`) that:
     - Overrides `forward(x, t, context, seq_len)`.
     - When `t.dim() == 2` (`[B, T_latent]`): compute sinusoidal + MLP time embedding per frame; form `e0` and expand to per-position shape `[B, L, 6, dim]` (matching patchified sequence layout). Call `self.blocks` and `self.head` with this `e0` (and same `e` for head if needed). When `t.dim() == 1`, keep current behavior (single timestep per sample).
   - Reuse `sinusoidal_embedding_1d` and the backbone's `time_embedding` / `time_projection` so that DF path uses the same weights as the original backbone.

4. **Wire the adapter to the DF backbone**
   - `WanDiTDiffusionForcingAdapter` should use `WanDiTBackboneDF` (or a factory that returns it when loading for diffusion forcing).
   - Adapter's `forward(z, k, text_embeds, ...)` should:
     - Convert `z` and `text_embeds` into the format expected by the backbone (list form, etc.).
     - Pass `k` as `t` when `k` is `[B, T_latent]` (no averaging).
   - Fix backbone call to use the correct API: `(x_list, t, context, seq_len)`.

5. **Tests and regression**
   - Add or extend tests so that:
     - With `k` of shape `[B, T_latent]`, the forward pass runs and returns the expected shape; optionally check that changing one frame's `k` changes the output for that frame.
     - With a single timestep (e.g. `k` broadcast or `t` of shape `[B]`), behavior matches or is consistent with the original backbone.
   - No new dependencies on SkyReels-V2; all code and tests live under the obiwan repo.

---

## 5. Files to Touch (expected)

| Location | Change |
|----------|--------|
| `holocron/.../transformer/dit_block.py` | Optional: support `e` with `dim() == 4` for per-position modulation. |
| `holocron/.../transformer/modulation.py` | Optional: AdaLN-Zero (and others if used) support 4D `e` and per-position apply. |
| `yoda/models/wan_dit_dfot.py` | Use DF backbone when available; pass `k` as `t`; fix backbone call to `(x_list, t, context, seq_len)`; remove `k_mean` averaging. |
| New (e.g. `yoda/models/wan_dit_backbone_df.py`) | `WanDiTBackboneDF` subclass of `WanDiTBackbone` with per-frame `t` and per-position `e0` in `forward`. |
| `yoda/training/lightning_module.py` | No change to training loop if adapter API is unchanged; only ensure it passes `k` and that the adapter uses it. |
| Tests (e.g. `tests/yoda/`) | Add or update integration/unit tests for DF forward with `k` shape `[B, T_latent]`. |

---

## 6. Out of Scope (this plan)

- Causal or block-causal attention for AR inference.
- FoPP / non-decreasing schedules or AD scheduler (can be a follow-up).
- History overlap or long-video chunking.
- Any change inside `kenobi/models/wan21/dit/backbones/wan_dit_backbone.py` (only subclassing in yoda).

---

## 7. Success Criteria

- Forward pass uses **per-frame** noise levels: no averaging of `k` over time.
- Each latent frame's tokens receive timestep conditioning corresponding to that frame's `k`.
- Original WAN backbone code is unchanged; diffusion forcing is implemented by subclassing and optional holocron extension.
- No imports or paths from SkyReels-V2.
- Existing Yoda training script and configs continue to work; tests pass.
