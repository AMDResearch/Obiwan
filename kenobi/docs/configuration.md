# Kenobi Configuration Guide

Kenobi uses [Hydra](https://hydra.cc/) for all configuration, with three **app configs** under [`kenobi/configs/`](../configs/) — one per supported WAN2.1 variant — composed out of shared `model/dit`, `model/vae`, `model/t5`, and `model/clip` groups.

## Contents

- [Hydra config inheritance diagram](#hydra-config-inheritance-diagram)
- [App configs and supported variants](#app-configs-and-supported-variants)
- [Config tree layout](#config-tree-layout)
- [Overriding configuration](#overriding-configuration)
- [Composition rules (how `defaults:` works here)](#composition-rules)
- [Loading configs from Python (`from_config`)](#loading-configs-from-python)
- [Creating a custom variant](#creating-a-custom-variant)
- [Troubleshooting](#troubleshooting)

---

## Hydra config inheritance diagram

Kenobi's config tree is a directed composition: each **app config** pulls in exactly one **pipeline config** (`model/want2v_*`), which in turn pulls in one **DiT**, one **VAE**, one **T5**, and (for I2V) one **CLIP** group entry. Each group entry may itself inherit from a shared base (`dit_base`, `vae_base`, `t5_base`).

```mermaid
flowchart LR
    %% App configs — the three main.py entry points
    subgraph App["App configs (kenobi/configs/&lt;name&gt;.yaml)"]
        A1["config_t2v_1.3b.yaml<br/>(main.py default)"]
        A2["config_t2v_14b.yaml"]
        A3["config_i2v_14b.yaml"]
    end

    %% Pipeline configs
    subgraph Pipeline["Pipeline configs (kenobi/configs/model/want2v_*.yaml)"]
        P1["want2v_t2v_1.3b<br/>_target_: WANT2V"]
        P2["want2v_t2v_14b<br/>_target_: WANT2V<br/>(overrides vae.*, t5.*)"]
        P3["want2v_14b_i2v<br/>_target_: WANI2V<br/>(overrides vae.*, t5.*, clip.*)"]
    end

    %% DiT group
    subgraph DiT["model/dit/"]
        D0["dit_base.yaml"]
        D1["wan21_1.3b.yaml"]
        D2["wan21_14b.yaml"]
        D3["wan21_14b_i2v.yaml<br/>(in_channels=36, i2v=true)"]
        D1 --> D0
        D2 --> D0
        D3 --> D0
    end

    %% VAE / T5 groups
    subgraph VAE["model/vae/"]
        V0["vae_base.yaml"]
        V1["wan21_vae.yaml"]
        V1 --> V0
    end
    subgraph T5["model/t5/"]
        T0["t5_base.yaml"]
        T1["umt5_xxl.yaml"]
        T1 --> T0
    end
    subgraph CLIP["model/clip/"]
        C1["wan_i2v_clip.yaml"]
    end

    %% Edges app → pipeline
    A1 --> P1
    A2 --> P2
    A3 --> P3

    %% Edges pipeline → sub-groups
    P1 --> D1
    P1 --> V1
    P1 --> T1

    P2 --> D2
    P2 --> V1
    P2 --> T1

    P3 --> D3
    P3 --> V1
    P3 --> T1
    P3 --> C1
```

Arrow direction reads as **"inherits / composes from"**: the downstream node loads the upstream node and layers its own overrides on top.

Key points that the diagram makes explicit:

- **`main.py` is the only entry point.** It is `@hydra.main(config_path="kenobi/configs", config_name="config_t2v_1.3b")`; `--config-name=...` switches which app config is used. No CLI flags — only Hydra `key=value` overrides.
- **Pipeline configs own the `_target_`.** `want2v_t2v_1.3b` / `want2v_t2v_14b` instantiate `kenobi.models.wan21.want2v.WANT2V`; `want2v_14b_i2v` instantiates `kenobi.models.wan21.wani2v.WANI2V`.
- **14B pipelines override VAE/T5 paths**, because `wan21_vae` and `umt5_xxl` default to the 1.3B Hub tree. See the `vae:` / `t5:` blocks in [`want2v_t2v_14b.yaml`](../configs/model/want2v_t2v_14b.yaml) and [`want2v_14b_i2v.yaml`](../configs/model/want2v_14b_i2v.yaml).
- **I2V adds the CLIP group.** [`want2v_14b_i2v.yaml`](../configs/model/want2v_14b_i2v.yaml) is the only pipeline that composes `model/clip/wan_i2v_clip`. The I2V DiT (`dit/wan21_14b_i2v`) also sets `in_channels: 36` (16 noise + 4 mask + 16 VAE-conditioned latent) and `i2v: true` so the `WanDiTModel` uses dual-KV cross-attention plus the `img_emb.proj.*` projection (Wan `MLPProj`).
- **Yoda reuses this same tree.** `yoda/config/model/yoda_1.3b.yaml` registers `kenobi/configs/` as an additional Hydra search path and pulls `/model/dit@dit: wan21_1.3b`, `/model/vae@vae: wan21_vae`, `/model/t5@text_encoder: umt5_xxl` directly. See [`yoda/docs/HYDRA_CONFIG_INHERITANCE.md`](../../yoda/docs/HYDRA_CONFIG_INHERITANCE.md) for the Yoda-side diagram.

---

## App configs and supported variants

| App config | `main.py` invocation | Pipeline class | Pipeline config | Default size / frames |
|---|---|---|---|---|
| `config_t2v_1.3b` (default) | `python main.py` | `WANT2V` | `model/want2v_t2v_1.3b` | 832×480 / 81 |
| `config_t2v_14b` | `python main.py --config-name=config_t2v_14b` | `WANT2V` | `model/want2v_t2v_14b` | 1280×720 / 81 (`offload_model=true`) |
| `config_i2v_14b` | `python main.py --config-name=config_i2v_14b image_path=...` | `WANI2V` | `model/want2v_14b_i2v` | 1280×720 / 81 (`offload_model=true`) |

Every app config exposes the same runtime keys (`prompt`, `size`, `frame_num`, `sampling_steps`, `seed`, `guide_scale`, `neg_prompt`, `offload_model`, `output_dir`, `fps`). I2V adds `image_path`.

### WAN2.1 T2V-14B notes

The 14B T2V checkpoint ships sharded safetensors (`diffusion_pytorch_model-*.safetensors`) which are loaded automatically by `kenobi.models.wan21.dit.model.load_diffusion_pytorch_state_dict`. 14B officially supports both 480P and 720P; `config_t2v_14b.yaml` defaults to **1280×720** to match the upstream `Wan-Video/Wan2.1 generate.py` example and the Hugging Face model card. Inference is **HBM-bound**; `offload_model: true` is on by default.

### WAN2.1 I2V-14B notes

`WANI2V` (`kenobi.models.wan21.wani2v`) uses:

- A **36-channel** DiT input (`dit/wan21_14b_i2v.yaml`: `in_channels: 36`, `i2v: true`, `strict_checkpoint: true` so a clean Wan Hub tree loads with no missing/unexpected keys).
- **Dual-KV cross-attention** (`holocron.DiTI2VCrossAttention`) with Wan-native names `k_img` / `v_img` / `norm_k_img`.
- An OpenCLIP vision encoder that returns **raw** patch tokens; the DiT backbone projects them via `img_emb.proj.*` (Wan `MLPProj`, structurally mirroring `text_embedding`).

Install the I2V extras before running real inference:

```bash
pip install -e ".[i2v]"      # pulls open-clip-torch
```

Then `main.py` with `config_i2v_14b` will auto-download `Wan-AI/Wan2.1-I2V-14B-720P` on first use. Set `image_path` to a first-frame image (relative to repo root or absolute); the default points at the Hub example `examples/i2v_input.JPG`.

```bash
python main.py --config-name=config_i2v_14b
python main.py --config-name=config_i2v_14b image_path=my_frames/start.png offload_model=true
```

On the cluster, [`experiments/kenobi/kenobi_wan21_i2v_14b.yaml`](../../experiments/kenobi/kenobi_wan21_i2v_14b.yaml) runs the same entry point via Hyperdrive.

> The repo targets the **Wan-AI** PyTorch checkpoint layout. Diffusers-style naming (e.g. `condition_embedder.*`, `attn2.add_k_proj`) is **not** supported.

---

## Config tree layout

```
kenobi/configs/
├── config_t2v_1.3b.yaml        # App config — main.py default
├── config_t2v_14b.yaml         # App config — T2V-14B
├── config_i2v_14b.yaml         # App config — I2V-14B (adds image_path)
├── model/
│   ├── want2v_t2v_1.3b.yaml    # Pipeline: composes dit + vae + t5
│   ├── want2v_t2v_14b.yaml     # Pipeline: 14B DiT + VAE/T5 path overrides
│   ├── want2v_14b_i2v.yaml     # Pipeline: 14B I2V DiT + VAE + T5 + CLIP
│   ├── dit/
│   │   ├── dit_base.yaml       # Shared DiT base
│   │   ├── wan21_1.3b.yaml
│   │   ├── wan21_14b.yaml
│   │   └── wan21_14b_i2v.yaml  # in_channels=36, i2v=true, dual-KV cross-attn
│   ├── vae/
│   │   ├── vae_base.yaml
│   │   └── wan21_vae.yaml
│   ├── t5/
│   │   ├── t5_base.yaml
│   │   └── umt5_xxl.yaml
│   └── clip/
│       └── wan_i2v_clip.yaml
└── training/
    └── dit_finetune.yaml       # Kenobi DiT Lightning training
```

---

## Overriding configuration

All overrides go through Hydra's `key=value` syntax. There is no `--flag` style.

### Common runtime overrides

```bash
# T2V-1.3B: smoke test
python main.py size="480*272" frame_num=17 sampling_steps=10

# Swap attention plugin (applies to any variant)
python main.py model.dit.attention_type=sdpa

# T2V-14B: move T5 off-GPU to free HBM
python main.py --config-name=config_t2v_14b model.t5.device=cpu

# I2V-14B: custom first frame + offload
python main.py --config-name=config_i2v_14b image_path=my_frames/start.png offload_model=true

# Override inside a composed sub-config (nested key)
python main.py model.dit.precision=float32
```

Note the **dot path** to nested values: `model.dit.attention_type`, not `dit.attention_type`, because in the app config the pipeline is composed under the `model` group.

### Hyperdrive overrides

Hyperdrive experiment YAMLs pass the same Hydra overrides via the `-o` flag:

```bash
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml -o 'prompt="Ocean waves"' -o seed=123
hyperdrive run experiments/kenobi/kenobi_wan21_i2v_14b.yaml -o image_path=my_frames/start.png
```

---

## Composition rules

Hydra's `defaults:` list inside each config behaves as "include this group entry first, then apply my own overrides (`_self_`)". In this repo:

1. **App config** `defaults:` contains exactly one pipeline entry (`model/want2v_*`) plus `_self_`. App-level keys (`prompt`, `size`, …) live alongside, not inside `model:`.
2. **Pipeline config** `defaults:` contains one `dit/...`, one `vae/...`, one `t5/...`, optionally one `clip/...`, plus `_self_`. Each entry becomes a sub-dict under the matching key (`dit`, `vae`, `t5`, `clip`).
3. **Group entries** (e.g. `dit/wan21_1.3b.yaml`) start with `defaults: [dit_base, _self_]` to inherit the shared base and layer their overrides.
4. `_self_` is placed **last** in every `defaults:` list so local overrides beat anything pulled in from `defaults`.

Because the pipeline config is pulled in under `model:`, an app-level override looks like:

```yaml
# equivalent to python main.py model.dit.attention_type=sdpa
model:
  dit:
    attention_type: sdpa
```

---

## Loading configs from Python

`from_config()` is the canonical way to instantiate Kenobi pipelines/models in-process (tests, notebooks, integration code). It accepts a config path (str), a `DictConfig`, or a `dict`, and merges keyword arguments via `OmegaConf.merge`.

```python
from kenobi.models import WANT2V, WANI2V
from kenobi.models.wan21.dit import WanDiTModel
from kenobi.models.wan21.vae import Wan21VAE
from kenobi.models.wan21.t5 import T5EncoderModel

# Full T2V-1.3B pipeline
model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
    dit=dict(attention_type="sdpa"),        # merged override
)

# Full T2V-14B pipeline
model = WANT2V.from_config("model/want2v_t2v_14b", config_dir="kenobi/configs")

# Full I2V-14B pipeline
model = WANI2V.from_config("model/want2v_14b_i2v", config_dir="kenobi/configs")

# Individual components (tests / notebooks)
dit = WanDiTModel.from_config(config="model/dit/wan21_1.3b", config_dir="kenobi/configs")
vae = Wan21VAE.from_config(config="model/vae/wan21_vae", config_dir="kenobi/configs")
t5  = T5EncoderModel.from_config(config="model/t5/umt5_xxl", config_dir="kenobi/configs")
```

Rules for `from_config()`:

- `config_dir` must point at the **config root** (`kenobi/configs`) — not a subdirectory — because pipeline configs use absolute paths (`/model/dit/...`, `/model/vae/...`) to reference sibling groups.
- Do not include the `.yaml` extension in `config`.
- Device and precision live inside sub-sections (`dit`, `vae`, `t5`, `clip`), not at the pipeline level. Override via nested dicts (e.g. `dit=dict(device="cuda", precision="bfloat16")`).

---

## Creating a custom variant

1. Duplicate the closest DiT config and edit it:

   ```bash
   cp kenobi/configs/model/dit/wan21_1.3b.yaml \
      kenobi/configs/model/dit/my_variant.yaml
   ```

2. Keep the `defaults: [dit_base, _self_]` line and change only the fields you need (e.g. `num_layers`, `attention_type`, `model_path`).
3. Either point a pipeline config at it:

   ```yaml
   # kenobi/configs/model/want2v_my_variant.yaml
   defaults:
     - dit/my_variant
     - vae/wan21_vae
     - t5/umt5_xxl
     - _self_
   _target_: kenobi.models.wan21.want2v.WANT2V
   model_id: "..."
   checkpoint_dir: "..."
   ```

   …and add an app config alongside it (`config_my_variant.yaml` with `defaults: [model/want2v_my_variant, _self_]`), or
4. Load it directly from Python:

   ```python
   model = WanDiTModel.from_config(config="model/dit/my_variant", config_dir="kenobi/configs")
   ```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ConfigKeyError: Missing key 'model'` | `config_dir` points at a subdirectory. It must be `kenobi/configs`. |
| Override ignored | Use full dotted path (`model.dit.attention_type=...`, not `dit.attention_type`) when overriding through `main.py`. From Python, pass nested dicts to `from_config(..., dit=dict(...))`. |
| 14B run loads 1.3B VAE/T5 | Your pipeline config is missing the `vae:` / `t5:` override block — see `want2v_t2v_14b.yaml` as reference. |
| I2V missing CLIP keys | `pip install -e ".[i2v]"`, then make sure `clip.stub_mode=false` and `clip.checkpoint_path` points at `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth`. |
| `strict_checkpoint=true` fails on a custom Wan tree | Temporarily set `model.dit.strict_checkpoint=false` to surface missing/unexpected keys; fix the tree, then turn it back on. |
| `--flag` style not recognised | `main.py` is pure Hydra. Use `key=value` (`prompt="..."`, `size="480*272"`, `seed=42`). |

---

## Resources

- [Hydra docs](https://hydra.cc/)
- [OmegaConf docs](https://omegaconf.readthedocs.io/)
- Kenobi configs: [`kenobi/configs/`](../configs/)
- Yoda-side config inheritance diagram: [`yoda/docs/HYDRA_CONFIG_INHERITANCE.md`](../../yoda/docs/HYDRA_CONFIG_INHERITANCE.md)
