# Yoda onboarding guides

These guides take you from a single training run to custom datasets and extending the diffusion-forcing implementation.

| Guide | Purpose |
|-------|--------|
| [01-quickstart](01-quickstart.md) | Run your first Yoda training with one command |
| [02-configuration](02-configuration.md) | Understand and override Hydra config |
| [03-custom-dataset](03-custom-dataset.md) | Use local data or add a new dataset |
| [04-advanced-training](04-advanced-training.md) | Multi-GPU, long runs, checkpointing, logging |
| [05-extending](05-extending.md) | Extend the implementation (loss, schedule, history guidance, adapter) |

For the **design** of the diffusion-forcing implementation and extension points, see [DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md).  
For an **audit** of the fine-tuning pipeline, see [AUDIT_FINETUNING.md](../AUDIT_FINETUNING.md).  
For **baseline inference vs Kenobi WANT2V** (validation and debugging), see [BASELINE_VALIDATION_KENOBI.md](../BASELINE_VALIDATION_KENOBI.md).
