# Stage 4: History Guidance Manager Mechanics

> [!NOTE]
> **API rename (May 2026).** This stage walks through the legacy
> `HistoryGuidanceManager.prepare()` / `compose()` flow. The unified
> Wan2.1 and Wan2.2 pipelines now compose history-axis CFG via
> :class:`yoda.models.additive_cfg.AdditiveCFG` (sequential 1-3
> forward passes) plus :class:`yoda.models.history_renoiser.HistoryRenoiser`
> (context-slot corruption). The batch-expand + `compose()` pattern
> below is *no longer the runtime implementation*, but the mental
> model of "uncond / cond / fractional branches with independent
> noise levels on the context slot" carries over unchanged. See
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
> for the API mapping.

**Inside the HistoryGuidanceManager**

⏱️ **Time**: 1 hour  
📊 **Difficulty**: ⭐⭐⭐⭐ Intermediate  
📋 **Prerequisites**: Stages 1-3  
🏗️ **Obiwan Components**: Batch processing, DiT forward passes

---

## 🎯 Learning Objectives

- ✅ Understand `HistoryGuidanceManager` architecture
- ✅ See how batch expansion works
- ✅ Trace through `prepare()` method
- ✅ Understand `compose()` method
- ✅ Master context mask states

---

## 📖 The Manager's Role

The manager orchestrates:
1. **Batch Expansion**: Multiple conditions in single batch
2. **History Modification**: Apply varying noise to history
3. **Model Execution**: Coordinate forward passes
4. **Result Composition**: Combine with weights

---

## 🔑 Context Mask States

| Value | Meaning | Example |
|-------|---------|---------|
| `-1` | Padding | Beyond sequence length |
| `0` | To be generated | Future frames |
| `1` | Ground truth | Original clean frames |
| `2` | Generated | Previously generated |

---

## 📊 Batch Expansion

### The Problem
Need multiple forward passes with different history states.

### The Solution
```python
# Expand batch dimension
x_expanded = repeat(x, "b t ... -> b h t ...", h=num_hist)
# Now: [B, num_hist, T, ...]

# Flatten for model
x_flat = rearrange(x_expanded, "b h t ... -> (b h) t ...")
# Now: [B*num_hist, T, ...]

# Single forward pass!
output = model(x_flat, ...)
```

**Benefit**: Leverages GPU parallelism

---

## 🔍 The `prepare()` Method

Steps:
1. Expand batch for history conditions
2. Modify noise levels for unconditional
3. Replace history frames with noise
4. Flatten for model forward

---

## 🔧 The `compose()` Method

Steps:
1. Reshape output: `(B*H*G, T, ...) → (B, H, G, T, ...)`
2. Zero out excluded gen tokens
3. Weight and sum history conditions
4. Average across gen segments

---

## 💻 Code Example

See: `yoda/scripts/learning/stage4_manager_mechanics.py`

---

## 🏗️ WAN DiT Integration

```python
# Using manager with WAN DiT
with history_guidance(context_mask) as manager:
    # Prepare inputs
    z_prep, k_prep, _, cond_mask = manager.prepare(
        z, from_k, to_k, replacement_fn
    )
    
    # Forward through WAN DiT
    pred_prep = dit(z_prep, k_prep, text, cond_mask)
    
    # Compose results
    pred = manager.compose(pred_prep)
```

---

## ✅ Knowledge Check

1. **Why use batch expansion?**
   - Run multiple conditions in parallel on GPU

2. **What does `prepare()` return?**
   - Expanded/modified inputs ready for model

3. **What does `compose()` do?**
   - Combines multiple condition outputs with weights

---

## ➡️ Next Steps

**Next:** [**Stage 5: WAN2.1 Integration**](stage5-wan-integration.md)  
Map Diffusion Forcing to Obiwan's architecture.

---

**Implementation Notes**:
- Expand using `stage4-manager-mechanics.md` from reference
- Add WAN DiT-specific batch processing
- Include einops reshape examples
- Demonstrate with actual WAN forward passes

*Last updated: 2026-01-18*
