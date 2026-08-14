# `kenobi/scripts/`

This directory only hosts **training scaffolding** for Kenobi. Video generation is done through the repository-root [`main.py`](../../main.py) entry point; any stand-alone generation scripts that existed previously were removed in favor of that single Hydra-based path.

For end-to-end usage see:

- [`../../README.md`](../../README.md) — repo quickstart for WAN2.1 T2V-1.3B / T2V-14B / I2V-14B.
- [`../README.md`](../README.md) — Kenobi package overview and Hydra config tree.
- [`../docs/configuration.md`](../docs/configuration.md) — Hydra inheritance diagram.

## DiT training — `training/train_dit.py`

PyTorch Lightning scaffolding for WAN DiT fine-tuning. Uses [`kenobi.training`](../training/) modules and the Hydra config at [`../configs/training/dit_finetune.yaml`](../configs/training/dit_finetune.yaml).

Run from the **repository root** so imports and Hydra config paths resolve correctly:

```bash
python kenobi/scripts/training/train_dit.py
python kenobi/scripts/training/train_dit.py batch_size=4 num_epochs=200
python kenobi/scripts/training/train_dit.py --config-name custom_config
```

### Customizing

- **Dataset**: subclass `kenobi.training.data.BaseVideoDataModule` and point `data._target_` at your subclass.
- **Loss**: swap `loss._target_` in `dit_finetune.yaml`; implementations live in `kenobi.training.losses`.
- **Attention plugin**: `python ... model.dit.attention_type=sdpa`.
- **Model variant**: the training config composes `model/dit/wan21_1.3b` by default. Override to train against the 14B DiT via `defaults` in your own config file.

For **diffusion-forcing fine-tuning** (per-frame noise, history guidance, sliding-window streaming) use [`yoda`](../../yoda/README.md) instead — `yoda/scripts/train_yoda.py` inherits its DiT/VAE/T5 configs from this package via Hydra's search path.

## Loading Kenobi models from Python

`WANT2V` / `WANI2V` are normal Python classes. When a test or notebook needs an in-process pipeline, use `from_config()`:

```python
from kenobi.models import WANT2V

model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",     # or want2v_t2v_14b
    config_dir="kenobi/configs",        # MUST point at the config root
    dit=dict(attention_type="sdpa"),    # merged via OmegaConf.merge
)
```

`config_dir` has to be the config root (`kenobi/configs`), not a subdirectory, because pipeline configs reference other groups via absolute paths (`/model/dit/...`, `/model/vae/...`, `/model/t5/...`). Device and precision live inside the `dit` / `vae` / `t5` / `clip` sub-sections — not at the pipeline level.

## Tests

```bash
python -m pytest kenobi/tests/
```

See [`../README.md`](../README.md#tests) for the active test inventory.
