# Stage 5: WAN2.1 Integration Plan

> [!NOTE]
> **API rename (May 2026).** Code examples below reference the legacy
> `HistoryGuidance` API. The Wan2.1 inference path now uses the
> unified primitives (`AdditiveCFG` + `HistoryRenoiser`); see
> :mod:`yoda.models.pipeline` (`YodaT2V._run_denoise_unified`) for
> the production implementation, and
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
> for the kwarg mapping
> (`scheduling_mode` -> `stagger`, `guide_scale` -> `text_cfg_scale`,
> `history_guidance` -> `history_renoising_mode`,
> `history_guidance_scale` -> `history_cfg_scale`).

**Mapping Diffusion Forcing to Obiwan's Architecture**

⏱️ **Time**: 1 hour  
📊 **Difficulty**: ⭐⭐⭐⭐ Advanced  
📋 **Prerequisites**: Stages 1-4, [ARCHITECTURE.md](../../../docs/developer/ARCHITECTURE.md)  
🏗️ **Obiwan Components**: Holocron, Kenobi, full architecture

---

## 🎯 Learning Objectives

- ✅ Understand Obiwan's Holocron + Kenobi structure
- ✅ Map DFoT concepts to WAN2.1 components
- ✅ Identify integration points
- ✅ Plan minimal viable adaptation
- ✅ Maintain checkpoint compatibility

---

## 📖 Obiwan Architecture Overview

### Two-Tier Structure

```
Obiwan
├── Holocron (Reusable Components)
│   ├── modules/vae/          # Encoder3d, Decoder3d, CausalConv3d
│   ├── modules/transformer/  # DiT blocks, attention, modulation
│   ├── modules/attention/    # Flash, SDPA, Vanilla plugins
│   └── solvers/              # Flow matching solvers
│
└── Kenobi (WAN2.1 Implementation)
    ├── models/vae/           # Wan21VAEBackbone
    ├── models/dit/           # WanDiTBackbone
    └── models/want2v.py      # Complete pipeline
```

---

## 🗺️ Component Mapping

### DFoT → Obiwan

| DFoT Component | Obiwan Component | Location |
|----------------|------------------|----------|
| Video Encoder | `Wan21VAEBackbone` | `kenobi/models/wan21/vae/` |
| DiT Transformer | `WanDiTBackbone` | `kenobi/models/wan21/dit/` |
| DiT Block | `GenericDiTTransformerBlock` | `holocron/modules/transformer/` |
| Attention | Attention Plugins | `holocron/modules/attention/` |
| Noise Scheduler | Per-frame k generation | New: noise scheduling |
| History Guidance | `HistoryGuidanceManager` | New: guidance manager |

---

## 🔧 Integration Points

### 1. VAE Layer
**Current**: Encodes/decodes entire video at once  
**Needed**: Support per-frame latent manipulation

### 2. DiT Layer
**Current**: Single noise level per batch  
**Needed**: Per-frame noise levels (B, T) instead of (B, 1)

### 3. Training Loop
**Current**: Standard diffusion training  
**Needed**: Independent noise sampling per frame

### 4. Sampling Loop
**Current**: Standard denoising  
**Needed**: History-guided denoising with manager

---

## 🎯 MVP Strategy

### Phase 1: Noise Scheduling
```python
# Change from:
k = torch.randint(0, 1000, (B, 1)).repeat(1, T)

# To:
k = torch.randint(0, 1000, (B, T))  # Independent per frame!
```

### Phase 2: History Guidance
```python
# Add guidance manager
history_guidance = HistoryGuidance.vanilla(guidance_scale=2.0)

with history_guidance(context_mask) as manager:
    z_prep, k_prep, _, cond_mask = manager.prepare(...)
    pred = dit(z_prep, k_prep, text, cond_mask)
    pred = manager.compose(pred)
```

### Phase 3: Training Integration
- Modify training step to sample independent k
- Add context dropout for guidance training
- Maintain all other training logic

---

## 🏗️ Checkpoint Compatibility

**Critical**: Must maintain compatibility with pretrained WAN2.1 weights!

**Strategy**:
- No changes to model architecture
- Changes only to data preparation and scheduling
- Same forward pass signature
- Load existing checkpoints seamlessly

---

## 💻 Code Example

See: `yoda/scripts/learning/stage5_wan_integration.py`

---

## ✅ Knowledge Check

1. **What's the difference between Holocron and Kenobi?**
   - Holocron: Reusable components; Kenobi: WAN2.1-specific

2. **What needs to change in WAN DiT?**
   - Input noise levels from (B, 1) to (B, T)

3. **How do we maintain checkpoint compatibility?**
   - Only change data/scheduling, not model architecture

---

## ➡️ Next Steps

**Next:** [**Stage 6: Concrete Adapters**](stage6-concrete-adapter.md)  
Build complete working implementation.

---

**Implementation Notes**:
- Expand using `stage5-wan-integration.md` from reference
- Add detailed Obiwan component diagrams
- Include actual file paths and code references
- Show exact integration points with line numbers

*Last updated: 2026-01-18*
