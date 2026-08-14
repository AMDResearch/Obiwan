# Yoda Hydra Config Inheritance

Yoda's Hydra config tree is layered **on top of Kenobi's**. Architecture (DiT, VAE, T5) is single-sourced from [`kenobi/configs/model/`](../../kenobi/configs/model/); Yoda only adds diffusion-forcing, training, loss, dataset, and inference configuration. This keeps WAN2.1 T2V-1.3B and WAN2.2 TI2V-5B architectural parameters defined in exactly one place for both Kenobi inference and Yoda fine-tuning / inference.

## Layout

App configs are organized by WAN family under `yoda/config/`:

```
yoda/config/
├── wan21/
│   ├── train.yaml            # full-training entry point (WAN2.1 1.3B)
│   ├── proof_run.yaml        # short proof run (inherits wan21/train.yaml)
│   ├── inference.yaml        # diffusion-forcing T2V inference
│   ├── inference_baseline.yaml  # column-uniform, kenobi-parity inference
│   └── inference_parity.yaml    # formal latent parity gate vs kenobi WANT2V
├── wan22/
│   ├── train.yaml            # full-training entry point (WAN2.2 TI2V-5B + LoRA)
│   ├── inference.yaml        # diffusion-forcing TI2V inference
│   └── inference_parity.yaml # formal latent parity gate vs kenobi WanTI2V
├── model/
│   ├── yoda_1.3b.yaml        # WAN2.1 bridge into kenobi/configs/model/
│   └── yoda_wan22_5b.yaml    # WAN2.2 bridge into kenobi/configs/model/
├── training/
│   ├── finetune_dfot.yaml             # WAN2.1 DF fine-tune
│   └── finetune_dfot_wan22_lora.yaml  # WAN2.2 LoRA DF fine-tune
├── loss/dfot_loss.yaml
└── dataset/realestate10k_mini.yaml
```

App configs reference shared subgroups (`model`, `training`, `loss`, `dataset`) via **absolute defaults** (`- /model: yoda_1.3b`) so they resolve from the config root regardless of which subdirectory the recipe lives in.

## WAN2.1 inheritance at a glance

```mermaid
flowchart LR
    subgraph WAN21Apps["WAN2.1 app configs (yoda/config/wan21/)"]
        Tn["train.yaml"]
        Tp["proof_run.yaml<br/>(overrides train.yaml)"]
        If["inference.yaml"]
        Ib["inference_baseline.yaml"]
        Ip["inference_parity.yaml"]
    end

    subgraph YodaGroups21["Yoda groups (shared subgroups)"]
        YM["model/yoda_1.3b.yaml<br/>(DF knobs, model_id=Wan-AI/Wan2.1-T2V-1.3B)"]
        YT["training/finetune_dfot.yaml"]
        YL["loss/dfot_loss.yaml"]
        YD["dataset/realestate10k_mini.yaml"]
    end

    subgraph KenobiGroups21["Kenobi groups (via Hydra search path)"]
        KD["/model/dit/wan21_1.3b"]
        KV["/model/vae/wan21_vae"]
        KT["/model/t5/umt5_xxl"]
    end

    Tn --> YM
    Tn --> YT
    Tn --> YL
    Tn --> YD

    Tp --> Tn

    If --> YM
    Ib --> YM
    Ip --> YM

    YM --> KD
    YM --> KV
    YM --> KT
```

## WAN2.2 inheritance at a glance

```mermaid
flowchart LR
    subgraph WAN22Apps["WAN2.2 app configs (yoda/config/wan22/)"]
        T22["train.yaml<br/>(LoRA fine-tune)"]
        If22["inference.yaml"]
        Ip22["inference_parity.yaml"]
    end

    subgraph YodaGroups22["Yoda groups (shared subgroups)"]
        YM22["model/yoda_wan22_5b.yaml<br/>(DF knobs, LoRA targets,<br/>model_id=Wan-AI/Wan2.2-TI2V-5B)"]
        YT22["training/finetune_dfot_wan22_lora.yaml"]
        YL22["loss/dfot_loss.yaml"]
        YD22["dataset/realestate10k_mini.yaml"]
    end

    subgraph KenobiGroups22["Kenobi groups (via Hydra search path)"]
        KD22["/model/dit/wan22_5b"]
        KV22["/model/vae/wan22_vae"]
        KT22["/model/t5/umt5_xxl"]
    end

    T22 --> YM22
    T22 --> YT22
    T22 --> YL22
    T22 --> YD22

    If22 --> YM22
    Ip22 --> YM22

    YM22 --> KD22
    YM22 --> KV22
    YM22 --> KT22
```

**How to read this:**

- **Solid arrows** read as "inherits / composes from".
- `wan21/train.yaml` (and `wan22/train.yaml`) are the canonical entry points for full training. `wan21/proof_run.yaml` inherits `wan21/train.yaml` (sibling default) and clamps to a short CI-friendly run.
- All inference configs compose only `model: …` (no `training` / `loss` / `dataset`).
- `model/yoda_1.3b.yaml` and `model/yoda_wan22_5b.yaml` are the bridges into Kenobi: they reference Kenobi's DiT/VAE/T5 groups by absolute path, so `dit.*`, `vae.*`, and `text_encoder.*` values come from `kenobi/configs/` and stay in sync.

## The key mechanism: Kenobi as an additional search path

Yoda's entrypoint scripts (`yoda/scripts/train_yoda.py`, `train_yoda_wan22.py`, `generate_yoda.py`, `generate_yoda_wan22.py`, `parity_smoke.py`, `parity_smoke_wan21.py`) register `kenobi/configs/` as an additional Hydra search path. That lets `model/yoda_1.3b.yaml` and `model/yoda_wan22_5b.yaml` reference Kenobi's groups with absolute paths:

```yaml
# yoda/config/model/yoda_1.3b.yaml
defaults:
  - /model/dit@dit: wan21_1.3b         # from kenobi/configs/model/dit/
  - /model/vae@vae: wan21_vae          # from kenobi/configs/model/vae/
  - /model/t5@text_encoder: umt5_xxl   # from kenobi/configs/model/t5/
  - _self_

model_id: "Wan-AI/Wan2.1-T2V-1.3B"
```

```yaml
# yoda/config/model/yoda_wan22_5b.yaml
defaults:
  - /model/dit@dit: wan22_5b           # from kenobi/configs/model/dit/
  - /model/vae@vae: wan22_vae          # from kenobi/configs/model/vae/
  - /model/t5@text_encoder: umt5_xxl   # from kenobi/configs/model/t5/
  - _self_

model_id: "Wan-AI/Wan2.2-TI2V-5B"
```

The `@dit`, `@vae`, and `@text_encoder` annotations tell Hydra which package (sub-dict) to mount each group under, so the resolved config ends up with `model.dit.*`, `model.vae.*`, and `model.text_encoder.*` — matching Kenobi's layout while allowing Yoda to add its own top-level keys.

### What this buys us

- **Zero duplication** of architectural parameters. If Kenobi's `wan21_1.3b.yaml` or `wan22_5b.yaml` changes, Yoda picks it up automatically on next load.
- **Single-source overrides.** `model.dit.attention_type=sdpa` is the correct override for both `python main.py` (Kenobi) and `python yoda/scripts/train_yoda.py` (Yoda).
- **Yoda-only additions** (DF knobs, history guidance, LoRA targets) live in `model/yoda_*.yaml` and don't pollute Kenobi.

## The app configs

### WAN2.1: `wan21/train.yaml`

Full-training entry point. Composes `/model: yoda_1.3b`, `/training: finetune_dfot`, `/loss: dfot_loss`, `/dataset: realestate10k_mini`, plus a top-level Lightning `trainer:` block whose fields reference `${training.*}` for single-source-of-truth semantics.

### WAN2.1: `wan21/proof_run.yaml`

Short validation run. Inherits sibling `wan21/train.yaml` via `defaults: [train, _self_]` and clamps `training.max_epochs=10`, `trainer.limit_train_batches=120`, `run_proof_validation=true` — after each epoch, metrics are written to JSON; if train/val loss does not decrease, the script exits 1 (CI-friendly).

### WAN2.1 inference configs

`wan21/inference.yaml` is the default (diffusion-forcing T2V at 480×272). `wan21/inference_baseline.yaml` matches Kenobi's WAN2.1 full-sequence inference (column-uniform `stagger=0.0`) for kenobi parity. `wan21/inference_parity.yaml` is the formal latent-parity gate driven by `yoda/scripts/parity_smoke_wan21.py`.

All inference configs also disable Hydra's run-directory behavior:

```yaml
hydra:
  run:
    dir: .
  output_subdir: null
```

so that all runtime artifacts go to the user-specified `output_dir` without Hydra's timestamped subfolder.

### WAN2.2: `wan22/train.yaml`

Full-training entry point for WAN2.2 TI2V-5B (LoRA fine-tune). Composes `/model: yoda_wan22_5b`, `/training: finetune_dfot_wan22_lora`, `/loss: dfot_loss`, `/dataset: realestate10k_mini`.

### WAN2.2 inference configs

`wan22/inference.yaml` is the default diffusion-forcing TI2V inference recipe (unified text+image-to-video pipeline mirroring kenobi's `WanTI2V`). `wan22/inference_parity.yaml` is the formal latent-parity gate driven by `yoda/scripts/parity_smoke.py`.

## Overriding Yoda configs

Architecture is inherited from Kenobi, so the same dotted paths work across both packages:

```bash
# WAN2.1 training
python yoda/scripts/train_yoda.py training.max_epochs=20
python yoda/scripts/train_yoda.py model.dit.attention_type=sdpa        # inherits from kenobi/configs/model/dit/

# WAN2.1 proof run
python yoda/scripts/train_yoda.py --config-name=wan21/proof_run training.max_epochs=3

# WAN2.1 inference
python yoda/scripts/generate_yoda.py inference.total_frames=17
python yoda/scripts/generate_yoda.py --config-name=wan21/inference_baseline
python yoda/scripts/generate_yoda.py checkpoint.yoda_checkpoint=null   # base WAN2.1 only

# WAN2.2 inference
python yoda/scripts/generate_yoda_wan22.py
python yoda/scripts/generate_yoda_wan22.py --config-name=wan22/inference_parity

# WAN2.2 LoRA training
python yoda/scripts/train_yoda_wan22.py
```

Via Hyperdrive (all experiment yamls under `experiments/yoda/` set the correct `task.config_name`):

```bash
hyperdrive run experiments/yoda/yoda_proof_training.yaml -o 'training.max_epochs=5'
hyperdrive run experiments/yoda/yoda_wan21_parity_formal.yaml
hyperdrive run experiments/yoda/yoda_wan21_full_sequence.yaml
hyperdrive run experiments/yoda/yoda_wan21_single_window_ar.yaml
hyperdrive run experiments/yoda/yoda_wan21_streaming.yaml
hyperdrive run experiments/yoda/yoda_wan22_parity_smoke.yaml
hyperdrive run experiments/yoda/yoda_wan22_full_sequence.yaml
hyperdrive run experiments/yoda/yoda_wan22_single_window_ar.yaml
hyperdrive run experiments/yoda/yoda_wan22_streaming.yaml
hyperdrive run experiments/yoda/yoda_wan22_lora_proof_training.yaml
```

## Relationship to Kenobi's diagram

Kenobi's own inheritance diagram lives at [`kenobi/docs/configuration.md`](../../kenobi/docs/configuration.md#hydra-config-inheritance-diagram). Think of Yoda's `model/yoda_1.3b.yaml` and `model/yoda_wan22_5b.yaml` as nodes that attach to the *T2V-1.3B branch* and the *TI2V-5B branch* of the Kenobi diagram respectively — specifically the corresponding `dit/…`, `vae/…`, `t5/umt5_xxl` leaves — and add their own diffusion-forcing subtrees above them.

## See also

- [`yoda/README.md`](../README.md) — feature overview, quickstart.
- [`yoda/docs/ARCHITECTURE.md`](ARCHITECTURE.md) — runtime architecture (pipeline, scheduling, history guidance).
- [`yoda/docs/DESIGN_DIFFUSION_FORCING.md`](DESIGN_DIFFUSION_FORCING.md) — extension guide.
- [`yoda/docs/BASELINE_VALIDATION_KENOBI.md`](BASELINE_VALIDATION_KENOBI.md) — how `wan21/inference_baseline.yaml` stays in parity with Kenobi WAN2.1 inference.
- [`kenobi/docs/configuration.md`](../../kenobi/docs/configuration.md) — upstream Hydra config inheritance for all four WAN variants.
