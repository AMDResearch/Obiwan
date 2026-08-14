# Diffusion Forcing with WAN2.1: A Learning Journey

**A structured, hands-on path from understanding Diffusion Forcing fundamentals to implementing it with Obiwan's WAN2.1 models**

> [!NOTE]
> **API rename (May 2026).** Stages 3-6 below describe the legacy
> `HistoryGuidance` / `HistoryGuidanceManager` API. The Wan2.1 and
> Wan2.2 inference pipelines now share a unified denoise loop driven
> by :class:`yoda.models.additive_cfg.AdditiveCFG` +
> :class:`yoda.models.history_renoiser.HistoryRenoiser` + the vectorized
> :class:`holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`.
> Each affected stage has a top-of-file callout pointing at the
> corresponding section of
> [`docs/design/diffusion_forcing_unification_audit.md`](../../../docs/design/diffusion_forcing_unification_audit.md)
> for the API mapping. The conceptual material is still valid — only
> the class names and YAML kwargs moved.

---

## 🎯 What You'll Learn

This learning path bridges the gap between standard video diffusion models and the novel **Diffusion Forcing** approach, specifically designed for **Obiwan's WAN2.1 (Wan2.1-T2V-1.3B)** implementation. By the end, you'll be able to fine-tune WAN2.1 with history-guided diffusion forcing for improved video generation.

## 📚 Prerequisites

- Basic understanding of diffusion models (forward/reverse process)
- Familiarity with PyTorch and PyTorch Lightning
- Knowledge of video generation concepts
- Understanding of the Obiwan architecture (see [ARCHITECTURE.md](../../../docs/developer/ARCHITECTURE.md))
- Optional: Experience with transformer architectures and VAEs

## 🗺️ Learning Path Structure

This journey is divided into **6 progressive stages**, each building on the previous:

| Stage | Topic | Focus | Time | Difficulty |
|-------|-------|-------|------|------------|
| [**Stage 1**](stage1-noise-independence.md) | Core Concept | Independent noise levels per frame | 30 min | ⭐ Beginner |
| [**Stage 2**](stage2-forward-process.md) | Forward Process | How noise is applied with WAN VAE | 45 min | ⭐⭐ Beginner |
| [**Stage 3**](stage3-history-guidance.md) | History Guidance | CFG-style guidance on history | 1 hour | ⭐⭐⭐ Intermediate |
| [**Stage 4**](stage4-manager-mechanics.md) | Manager Mechanics | Orchestrating guidance internally | 1 hour | ⭐⭐⭐⭐ Intermediate |
| [**Stage 5**](stage5-wan-integration.md) | WAN2.1 Integration | Mapping DFoT → WAN2.1 | 1 hour | ⭐⭐⭐⭐ Advanced |
| [**Stage 6**](stage6-concrete-adapter.md) | Concrete Implementation | Building WAN2.1 adapters | 2 hours | ⭐⭐⭐⭐⭐ Advanced |

**Total estimated time**: 6-7 hours

---

## 🚀 Quick Start

### Option 1: Sequential Learning (Recommended)
Start at Stage 1 and work through each stage in order:

```bash
# Read the documentation
cd docs/learning-path
cat stage1-noise-independence.md

# Run the code examples
cd ../../yoda/scripts/learning
python stage1_noise_comparison.py
```

### Option 2: Jump to Specific Stage
If you're already familiar with diffusion models:

- **Know diffusion basics?** → Start at Stage 2
- **Familiar with CFG?** → Jump to Stage 3
- **Ready to integrate WAN2.1?** → Go to Stage 5

### Option 3: Hands-On First
Prefer code-first learning?

```bash
# Run all stage examples sequentially
cd yoda/scripts/learning
for script in stage*.py; do python $script; done
```

---

## 🎯 Learning Outcomes

After completing this path, you will be able to:

✅ **Explain** the core innovation of Diffusion Forcing  
✅ **Implement** per-token independent noise scheduling in latent space  
✅ **Configure** various history guidance schemes  
✅ **Understand** the internal mechanics of guidance managers  
✅ **Integrate** Obiwan's WAN2.1 models with Diffusion Forcing  
✅ **Leverage** Holocron's modular components for custom implementations  
✅ **Fine-tune** WAN2.1 on custom datasets with history guidance  
✅ **Debug** and optimize the training/sampling pipeline  

---

## 🔗 Related Resources

### Within Obiwan Repository
- [Architecture Guide](../../../docs/developer/ARCHITECTURE.md) - Obiwan's Holocron + Kenobi structure
- [Main README](../../../README.md) - Repository overview
- [Kenobi Attention Plugins](../../../kenobi/docs/attention_plugins.md) - Pluggable attention mechanisms
- [Configuration Guide](../guides/02-configuration.md) - Hydra configuration system
- [Holocron README](../../../holocron/README.md) - Reusable components
- [Kenobi README](../../../kenobi/README.md) - WAN2.1 implementation

### External Resources
- [History-Guided Video Diffusion Paper](https://arxiv.org/pdf/2502.06764) - Original research
- [WAN2.1 Repository](https://github.com/Wan-Video/Wan2.1) - Official WAN2.1 code
- [WAN2.1 Model Hub](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) - Pretrained models
- [Diffusion Forcing Paper](https://arxiv.org/abs/2407.01392) - Original Diffusion Forcing work

---

## 💡 Tips for Success

1. **Understand Obiwan's structure**: Review [ARCHITECTURE.md](../../../docs/developer/ARCHITECTURE.md) first
2. **Follow the order**: Each stage builds on previous knowledge
3. **Run the code**: Hands-on experience cements understanding
4. **Experiment**: Modify the examples, see what breaks and why
5. **Leverage Holocron**: Understand which components are reusable
6. **Take notes**: Document your "aha!" moments
7. **Ask questions**: Use the insights to explore edge cases

---

## 🏁 Ready to Begin?

Start your journey with [**Stage 1: Independent Noise Levels**](stage1-noise-independence.md) →

Happy learning! 🚀

---

*This learning path is designed specifically for Obiwan's WAN2.1 implementation. It adapts concepts from the diffusion-forcing-transformer repository for Obiwan's unique Holocron + Kenobi architecture.*

**Version**: 1.0 | **Last Updated**: 2026-01-18
