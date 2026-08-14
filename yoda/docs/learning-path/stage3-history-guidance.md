# Stage 3: History Guidance

> [!NOTE]
> **API rename (May 2026).** This stage describes the legacy
> `HistoryGuidance` / `HistoryGuidanceManager` API, which was retired
> for the Wan2.1 and Wan2.2 unified pipelines. The same semantics now
> live in :class:`yoda.models.history_renoiser.HistoryRenoiser` plus
> :class:`yoda.models.additive_cfg.AdditiveCFG`. The conceptual
> material below remains valid; see
> [`docs/design/diffusion_forcing_unification.md`](../../../docs/design/diffusion_forcing_unification.md)
> and
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
> for the mapping between the old API names and the unified
> `(text_cfg_scale, history_cfg_scale, history_renoising_mode, stagger)`
> kwargs.

**Classifier-Free Guidance on the History Dimension**

⏱️ **Time**: 1 hour  
📊 **Difficulty**: ⭐⭐⭐ Intermediate  
📋 **Prerequisites**: Stages 1-2, understanding of CFG  
🏗️ **Obiwan Components**: `WanDiTBackbone`, history conditioning

---

## 🎯 Learning Objectives

- ✅ Understand classifier-free guidance (CFG)
- ✅ Extend CFG to history dimension
- ✅ Implement Vanilla History Guidance (HG-v)
- ✅ Understand Fractional and Temporal guidance
- ✅ Calculate Number of Function Evaluations (NFE)

---

## 📖 CFG Background

### Standard CFG Formula

```python
score_guided = score_uncond + w * (score_cond - score_uncond)
             = (1 - w) * score_uncond + w * score_cond
```

### History Guidance Extension

| Aspect | Text-to-Image CFG | History Guidance |
|--------|-------------------|------------------|
| **Conditioning** | Text prompt | Past latent frames |
| **Unconditional** | Empty prompt | History masked with noise |
| **Conditional** | With prompt | With clean history |
| **Guidance on** | Semantic content | Temporal consistency |

---

## 🌟 Vanilla History Guidance (HG-v)

### Process

1. **Identify context frames** (k=0 or already generated)

2. **Unconditional forward**:
   ```python
   # Replace context with noise
   z_uncond = z.clone()
   z_uncond[:, :, :context_frames] = torch.randn_like(...)
   pred_uncond = dit(z_uncond, k, text)
   ```

3. **Conditional forward**:
   ```python
   # Keep context clean
   pred_cond = dit(z, k, text)
   ```

4. **Compose**:
   ```python
   pred_guided = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
   ```

---

## 🎨 Guidance Variants

### Vanilla (HG-v)
- Replace all history with noise
- Simple, effective
- NFE = 2 (uncond + cond)

### Fractional (HG-f)
- Partial history noise replacement
- Fine-grained control
- Better quality-diversity trade-off

### Temporal (HG-t)
- Different guidance per time step
- Most flexible
- Higher NFE

---

## 💻 Code Example

See: `yoda/scripts/learning/stage3_history_guidance.py`

---

## 🔧 WAN DiT Integration

```python
from kenobi.models.wan21.dit.backbones import WanDiTBackbone

dit = WanDiTBackbone(
    dim=2048,
    num_layers=32,
    attention_type='flash'  # Holocron attention plugin
)

# Apply history guidance
pred = history_guided_sampling(dit, z_noisy, k, text, guidance_scale=2.0)
```

---

## 📊 NFE Analysis

- **No guidance**: NFE = 1
- **Vanilla (HG-v)**: NFE = 2
- **Fractional (HG-f)**: NFE = 2-3
- **Temporal (HG-t)**: NFE = varies

Higher NFE = Better quality, slower sampling

---

## ✅ Knowledge Check

1. **What does guidance scale control?**
   - Strength of history conditioning vs. unconditional generation

2. **Why is NFE important?**
   - Determines sampling speed (more forward passes = slower)

---

## ➡️ Next Steps

**Next:** [**Stage 4: Manager Mechanics**](stage4-manager-mechanics.md)  
Learn how HistoryGuidanceManager orchestrates everything.

---

**Implementation Notes**:
- Expand using `stage3-history-guidance.md` from reference repo
- Add WAN DiT-specific guidance examples
- Include NFE calculations for different strategies
- Demonstrate cross-attention with history

*Last updated: 2026-01-18*
