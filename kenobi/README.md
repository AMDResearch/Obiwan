# Kenobi — WAN2.1 inference for obiwan

Kenobi implements the three [WAN2.1](https://github.com/Wan-Video/Wan2.1) variants that obiwan supports, behind a single Hydra config tree and the repo-root [`main.py`](../main.py) entry point. Architecture building blocks (attention plugins, DiT blocks, 3D VAE, RoPE, flow-matching solvers) come from the [`holocron`](../holocron/README.md) package.

## Supported variants

| Variant | Pipeline class | App config (`main.py --config-name=...`) | Pipeline config | Default resolution |
|---|---|---|---|---|
| **WAN2.1 T2V-1.3B** | `kenobi.models.wan21.want2v.WANT2V` | `config_t2v_1.3b` (default) | [`model/want2v_t2v_1.3b`](configs/model/want2v_t2v_1.3b.yaml) | 832×480 |
| **WAN2.1 T2V-14B** | `kenobi.models.wan21.want2v.WANT2V` | `config_t2v_14b` | [`model/want2v_t2v_14b`](configs/model/want2v_t2v_14b.yaml) | 1280×720 |
| **WAN2.1 I2V-14B** | `kenobi.models.wan21.wani2v.WANI2V` | `config_i2v_14b` | [`model/want2v_14b_i2v`](configs/model/want2v_14b_i2v.yaml) | 1280×720 |

Checkpoints auto-download from Hugging Face into `models/wan21/<repo-tail>/` on first use via `kenobi.utils.wan21_utils.download_wan21_model`.

## Quick start (the single supported path)

From the repository root:

```bash
# T2V-1.3B (default)
python main.py
python main.py prompt="Ocean waves" sampling_steps=50 frame_num=81

# T2V-14B
python main.py --config-name=config_t2v_14b
python main.py --config-name=config_t2v_14b frame_num=49 sampling_steps=30

# I2V-14B (image_path is required unless the Hub example frame is present)
python main.py --config-name=config_i2v_14b
python main.py --config-name=config_i2v_14b image_path=my_frames/start.png
```

All app configs expose the same generation keys (`prompt`, `size`, `frame_num`, `sampling_steps`, `seed`, `guide_scale`, `neg_prompt`, `offload_model`, `output_dir`, `fps`). Override at the CLI as `key=value`.

For cluster submission use Hyperdrive:

```bash
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml   # T2V-14B
hyperdrive run experiments/kenobi/kenobi_wan21_i2v_14b.yaml   # I2V-14B
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml    # T2V-1.3B
```

## Hydra config tree

Configs are rooted at `kenobi/configs/`:

```
kenobi/configs/
├── config_t2v_1.3b.yaml         # App config, @hydra.main default for main.py
├── config_t2v_14b.yaml          # App config for T2V-14B
├── config_i2v_14b.yaml          # App config for I2V-14B (adds image_path)
├── model/
│   ├── want2v_t2v_1.3b.yaml     # Pipeline: composes dit + vae + t5
│   ├── want2v_t2v_14b.yaml      # Pipeline: 14B DiT + overridden VAE/T5 paths
│   ├── want2v_14b_i2v.yaml      # Pipeline: 14B I2V DiT + VAE + T5 + CLIP
│   ├── dit/
│   │   ├── dit_base.yaml        # Shared DiT base
│   │   ├── wan21_1.3b.yaml
│   │   ├── wan21_14b.yaml
│   │   └── wan21_14b_i2v.yaml   # 36-channel DiT, dual-KV cross-attention
│   ├── vae/
│   │   ├── vae_base.yaml
│   │   └── wan21_vae.yaml
│   ├── t5/
│   │   ├── t5_base.yaml
│   │   └── umt5_xxl.yaml
│   └── clip/
│       └── wan_i2v_clip.yaml    # OpenCLIP vision encoder for I2V
└── training/
    └── dit_finetune.yaml        # Kenobi DiT Lightning training
```

See [`docs/configuration.md`](docs/configuration.md) for the full **Hydra config inheritance diagram** and `defaults:` list semantics (including how 14B overrides VAE/T5 paths and how I2V adds the CLIP group).

## Overriding configuration

From the CLI (Hydra syntax):

```bash
python main.py size="480*272" frame_num=17 sampling_steps=10          # lightweight smoke test
python main.py model.dit.attention_type=sdpa                          # swap attention plugin
python main.py --config-name=config_t2v_14b model.t5.device=cpu       # keep T5 off-GPU
python main.py --config-name=config_i2v_14b image_path=... offload_model=true
```

From Python (e.g. tests, notebooks) use `from_config()`:

```python
from kenobi.models import WANT2V

model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
    dit=dict(attention_type="sdpa"),  # merged into the loaded config
)
video = model.generate(
    input_prompt="A cat on a windowsill",
    size=(832, 480),
    frame_num=49,
    sampling_steps=50,
    seed=42,
)
```

`from_config` accepts a config path (str), a `DictConfig`, or a plain `dict`. Keyword arguments are merged via `OmegaConf.merge`. Device/precision live in the sub-model sections (`dit`, `vae`, `t5`, `clip`), not at the pipeline level.

## Attention plugins (from holocron)

Three swappable backends, selected via `model.dit.attention_type` (or `dit.attention_type` when overriding inside `from_config`):

| Plugin | When to use |
|---|---|
| `flash` | Fastest on ROCm/CUDA with `flash-attn` installed. Default for all three variants. |
| `sdpa` | Portable fallback using `torch.nn.functional.scaled_dot_product_attention`. |
| `vanilla` | Reference implementation for debugging / compatibility. |

Details: [`docs/attention_plugins.md`](docs/attention_plugins.md).

## DiT training scaffolding

Kenobi ships PyTorch Lightning scaffolding for DiT fine-tuning under [`scripts/training/`](scripts/README.md). Hydra config: [`configs/training/dit_finetune.yaml`](configs/training/dit_finetune.yaml).

```bash
python kenobi/scripts/training/train_dit.py
python kenobi/scripts/training/train_dit.py batch_size=4 num_epochs=200
python kenobi/scripts/training/train_dit.py --config-name=custom_config
```

Data pipeline and loss module are package-internal (`kenobi.training.data`, `kenobi.training.losses`); plug in your own dataset by subclassing `kenobi.training.data.BaseVideoDataModule`.

For **diffusion-forcing fine-tuning** (history guidance, per-frame noise), use the [`yoda`](../yoda/README.md) package instead.

## Tests

```bash
python -m pytest kenobi/tests/
```

Active tests cover config loading (`test_phase1_config.py`, `test_*_config.py`), model structure (`test_phase3_structure.py`, `test_dit_integration.py`), I2V checkpoint loading (`test_wan_i2v_clip_hub_load.py`, `test_wan_i2v_hub_key_alignment.py`, `test_wan_i2v_shapes.py`), and sharded safetensors loading (`test_dit_sharded_safetensors.py`, `test_holocron_dit_i2v.py`).

## Documentation

- **Config system + inheritance diagram**: [`docs/configuration.md`](docs/configuration.md)
- **Attention plugins**: [`docs/attention_plugins.md`](docs/attention_plugins.md)
- **API reference**: [`docs/api_reference.md`](docs/api_reference.md)
- **Installation details**: [`docs/installation.md`](docs/installation.md)
- **Scripts**: [`scripts/README.md`](scripts/README.md)
- **Repo-level quickstart**: [`../README.md`](../README.md)
- **Developer / versioning**: [`../docs/developer/`](../docs/developer/)

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Third-party attributions are in the repository-root [`NOTICE`](../NOTICE).
