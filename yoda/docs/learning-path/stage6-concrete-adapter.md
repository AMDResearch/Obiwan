# Stage 6: Concrete Adapter Implementation

> [!NOTE]
> **API rename (May 2026).** The "concrete adapter" code shown below
> wires the legacy `HistoryGuidance` API into the Wan2.1 DiT
> backbone. The production Wan2.1 pipeline now composes
> :class:`yoda.models.additive_cfg.AdditiveCFG` +
> :class:`yoda.models.history_renoiser.HistoryRenoiser` +
> :class:`holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`
> inside :class:`yoda.models.pipeline.YodaT2V`. See
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
> for the unified design.

**Building Complete WAN2.1 Diffusion Forcing Adapters**

⏱️ **Time**: 2 hours  
📊 **Difficulty**: ⭐⭐⭐⭐⭐ Advanced  
📋 **Prerequisites**: Stages 1-5, Python/PyTorch proficiency  
🏗️ **Obiwan Components**: Full stack - Holocron + Kenobi

---

## 🎯 Learning Objectives

- ✅ Build `WANVAEAdapter` for latent encoding
- ✅ Build `WANDiTAdapter` for diffusion transformer
- ✅ Create `DFoTWAN` Lightning module
- ✅ Configure Hydra configs
- ✅ Set up training and inference pipelines

---

## 📖 Adapter Pattern

### Why Adapters?

**Goal**: Enable Diffusion Forcing without modifying WAN2.1 models

**Strategy**: Wrap existing models with adapters that:
- Handle per-frame noise scheduling
- Manage history guidance
- Maintain checkpoint compatibility

---

## 🔧 Component Overview

### 1. WANVAEAdapter

```python
class WANVAEAdapter(nn.Module):
    """Wraps Wan21VAEBackbone for Diffusion Forcing."""
    
    def __init__(self, vae_backbone):
        self.vae = vae_backbone
    
    def encode_per_frame(self, video):
        # Handle per-frame latent encoding
        pass
    
    def decode_per_frame(self, latents):
        # Handle per-frame latent decoding
        pass
```

### 2. WANDiTAdapter

```python
class WANDiTAdapter(nn.Module):
    """Wraps WanDiTBackbone for Diffusion Forcing."""
    
    def __init__(self, dit_backbone):
        self.dit = dit_backbone
    
    def forward_with_history_guidance(
        self, z, k, text, history_guidance
    ):
        # Handle per-frame k and history guidance
        pass
```

### 3. DFoTWAN Lightning Module

```python
class DFoTWAN(pl.LightningModule):
    """Complete Diffusion Forcing + WAN2.1 training module."""
    
    def __init__(self, config):
        self.vae_adapter = WANVAEAdapter(...)
        self.dit_adapter = WANDiTAdapter(...)
        self.history_guidance = HistoryGuidance.vanilla(...)
    
    def training_step(self, batch, batch_idx):
        # Sample independent k per frame
        # Apply forward diffusion
        # Train DiT
        pass
    
    def validation_step(self, batch, batch_idx):
        # Generate with history guidance
        pass
```

---

## 📝 Hydra Configuration

### `configs/algorithm/dfot_wan.yaml`

```yaml
algorithm:
  _target_: algorithms.dfot.DFoTWAN
  
  vae:
    _target_: kenobi.models.wan21.vae.Wan21VAEBackbone
    z_channels: 16
    hidden_size: 96
  
  dit:
    _target_: kenobi.models.wan21.dit.WanDiTBackbone
    dim: 2048
    num_layers: 32
    attention_type: flash
  
  noise_schedule:
    type: "random_independent"  # Key change!
    timesteps: 1000
  
  history_guidance:
    name: "vanilla"
    guidance_scale: 2.0
```

---

## 💻 Training Script

```python
# train_dfot_wan.py

import pytorch_lightning as pl
from algorithms.dfot import DFoTWAN
from hydra import compose, initialize

# Load config
with initialize(config_path="configs"):
    cfg = compose(config_name="train_dfot_wan")

# Create model
model = DFoTWAN(cfg.algorithm)

# Load pretrained WAN weights
model.load_pretrained_wan("path/to/checkpoint.pth")

# Train
trainer = pl.Trainer(**cfg.trainer)
trainer.fit(model, datamodule=datamodule)
```

---

## 🎬 Inference Script

```python
# generate_dfot_wan.py

# Load trained model
model = DFoTWAN.load_from_checkpoint("checkpoint.ckpt")

# Generate with history guidance
video = model.generate(
    text_prompt="a cat playing with a ball",
    num_frames=32,
    context_frames=4,  # First 4 frames as context
    guidance_scale=2.0
)
```

---

## 🏗️ Directory Structure

```
obiwan/
├── algorithms/
│   └── dfot/
│       ├── __init__.py
│       ├── dfot_wan.py          # DFoTWAN module
│       ├── history_guidance.py  # From reference repo
│       └── adapters/
│           ├── wan_vae.py       # VAE adapter
│           └── wan_dit.py       # DiT adapter
│
├── configs/
│   ├── algorithm/
│   │   └── dfot_wan.yaml
│   └── experiment/
│       └── train_dfot_wan.yaml
│
└── scripts/
    ├── train_dfot_wan.py
    └── generate_dfot_wan.py
```

---

## ✅ Implementation Checklist

### Phase 1: Setup
- [ ] Copy `history_guidance.py` from reference repo
- [ ] Create adapter directory structure
- [ ] Set up Hydra configs

### Phase 2: Adapters
- [ ] Implement `WANVAEAdapter`
- [ ] Implement `WANDiTAdapter`
- [ ] Test with dummy data

### Phase 3: Training
- [ ] Create `DFoTWAN` module
- [ ] Implement training step with independent k
- [ ] Test on small dataset

### Phase 4: Inference
- [ ] Implement history-guided sampling
- [ ] Test generation quality
- [ ] Optimize sampling speed

---

## 🐛 Debugging Tips

1. **Shape mismatches**: Check k shape is (B, T) not (B, 1)
2. **Slow sampling**: Verify batch expansion is working
3. **Poor quality**: Tune guidance scale (try 1.5-3.0)
4. **Memory issues**: Reduce batch size or use gradient checkpointing

---

## 📊 Success Metrics

- [ ] Training loss decreases
- [ ] Validation videos look coherent
- [ ] History conditioning improves quality
- [ ] Checkpoint compatibility maintained
- [ ] Sampling time reasonable (<5min per 32-frame video)

---

## ➡️ Next Steps

**Congratulations!** You've completed the learning path.

**Now you can**:
1. Fine-tune on your own datasets
2. Experiment with guidance strategies
3. Optimize for your use case
4. Contribute improvements back to Obiwan

---

## 📚 Complete Code Example

See: `yoda/scripts/learning/stage6_concrete_adapter.py`

For full implementation templates:
- `algorithms/dfot/adapters/wan_vae.py`
- `algorithms/dfot/adapters/wan_dit.py`
- `algorithms/dfot/dfot_wan.py`

---

**Implementation Notes**:
- Expand using `stage6-concrete-adapter.md` from reference
- Add complete adapter code
- Include full training script
- Provide working Hydra configs
- Add inference examples with visualizations

*Last updated: 2026-01-18*
