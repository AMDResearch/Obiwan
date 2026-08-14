# Obiwan

![Version](https://img.shields.io/badge/version-0.3.0-blue.svg)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![ROCm 7.0+](https://img.shields.io/badge/ROCm-7.0+-red.svg)](https://rocm.docs.amd.com/)

Obiwan is an **opinionated** implementation of four [WAN](https://github.com/Wan-Video/Wan2.1) video-generation variants — three from WAN2.1 and the unified WAN2.2 TI2V-5B — wrapped in a single Hydra configuration tree and an experiment-centric Hyperdrive runner (SLURM / local subprocess). There is exactly one supported entry point — [`main.py`](main.py) — and exactly one supported cluster submission path — `hyperdrive run experiments/<file>.yaml`. Everything below is scoped to that workflow.

## Supported variants

| Variant | Hydra app config | `main.py` invocation | Hyperdrive experiment |
|---|---|---|---|
| **WAN2.1 T2V-1.3B** (default) | [`kenobi/configs/config_t2v_1.3b.yaml`](kenobi/configs/config_t2v_1.3b.yaml) | `python main.py` | [`experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml`](experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml) |
| **WAN2.1 T2V-14B** | [`kenobi/configs/config_t2v_14b.yaml`](kenobi/configs/config_t2v_14b.yaml) | `python main.py --config-name=config_t2v_14b` | [`experiments/kenobi/kenobi_wan21_t2v_14b.yaml`](experiments/kenobi/kenobi_wan21_t2v_14b.yaml) |
| **WAN2.1 I2V-14B** | [`kenobi/configs/config_i2v_14b.yaml`](kenobi/configs/config_i2v_14b.yaml) | `python main.py --config-name=config_i2v_14b image_path=<path>` | [`experiments/kenobi/kenobi_wan21_i2v_14b.yaml`](experiments/kenobi/kenobi_wan21_i2v_14b.yaml) |
| **WAN2.2 TI2V-5B** (unified T2V + I2V) | [`kenobi/configs/config_ti2v_5b.yaml`](kenobi/configs/config_ti2v_5b.yaml) | `python main.py --config-name=config_ti2v_5b [image_path=<path>]` | [`experiments/kenobi/kenobi_wan22_ti2v_5b.yaml`](experiments/kenobi/kenobi_wan22_ti2v_5b.yaml) |

Each app config composes a pipeline config (`model/want2v_t2v_1.3b`, `model/want2v_t2v_14b`, `model/want2v_14b_i2v`, `model/wanti2v_5b`) which in turn composes the DiT / VAE / T5 sub-configs, plus CLIP for WAN2.1 I2V. WAN2.2 has no CLIP encoder — image conditioning is done by mask-based latent re-injection. See [`kenobi/docs/configuration.md`](kenobi/docs/configuration.md) for the full inheritance diagram.

## Install

```bash
git clone https://github.com/ORG/obiwan.git
cd obiwan
make venv
source venv/bin/activate
```

`make venv` installs the four packages in editable mode (`holocron`, `kenobi`, `yoda`, `hyperdrive`), plus PyTorch, Hydra, PyTorch Lightning, and the WAN runtime dependencies.

For **ROCm/AMD** GPUs, `main.py` already sets `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` and `BUILD_TYPE=rocm` at startup. If you need them in the shell (e.g. for `pytest`):

```bash
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export BUILD_TYPE=rocm
```

If PyTorch reports `CUDA available: False` on an AMD GPU, your user is almost certainly missing DRM access; add yourself to the `render` and `video` groups and re-login (`sudo usermod -a -G render,video $LOGNAME`).

## Quick start

All four variants auto-download checkpoints from Hugging Face into `models/wan21/` or `models/wan22/` on first run. To pre-fetch everything up front with verification, run `python scripts/download_wan_models.py`. All Hydra overrides are `key=value` (no `--flag` style).

**T2V-1.3B** (default):

```bash
python main.py
python main.py prompt="A rocket launching into space" sampling_steps=50
python main.py frame_num=17 sampling_steps=10   # smoke test
```

**T2V-14B** (1280×720 default, needs large HBM; `offload_model=true` is on by default in the config):

```bash
python main.py --config-name=config_t2v_14b
python main.py --config-name=config_t2v_14b prompt="Ocean waves" sampling_steps=30 frame_num=49
```

**I2V-14B** (1280×720, conditioning image required):

```bash
python main.py --config-name=config_i2v_14b                                 # uses Hub example frame
python main.py --config-name=config_i2v_14b image_path=my_frames/start.png
python main.py --config-name=config_i2v_14b image_path=... prompt="A cat surfing a wave"
```

**TI2V-5B** (WAN2.2, unified — `image_path` is optional and selects T2V or I2V mode):

```bash
python main.py --config-name=config_ti2v_5b                                 # I2V from the Hub example frame
python main.py --config-name=config_ti2v_5b image_path=""                   # pure text-to-video
python main.py --config-name=config_ti2v_5b frame_num=17 sampling_steps=10  # smoke test
```

Generated MP4s land in `output/video_s<seed>_steps<N>_f<frames>.mp4`.

### Running on a cluster (Hyperdrive)

Every real run should go through Hyperdrive: it snapshots the current git state, templates the SLURM script, and writes all artifacts (`experiment.yaml`, `job.slurm`, SLURM logs, `output/`) under `runs/<run_id>/`.

```bash
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml     # T2V-1.3B
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml      # T2V-14B
hyperdrive run experiments/kenobi/kenobi_wan21_i2v_14b.yaml      # I2V-14B
hyperdrive run experiments/kenobi/kenobi_wan22_ti2v_5b.yaml      # WAN2.2 TI2V-5B
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml -o 'prompt="Ocean waves"' -o seed=123
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml --dry-run  # render SLURM without submitting
```

Experiment YAMLs do not name a cluster. Hyperdrive resolves it from `-c/--cluster`, then the job's recorded binding, then `HYPERDRIVE_DEFAULT_CLUSTER`, then `default_cluster:` in `~/.hyperdrive/config.yaml` — so set your default once:

```bash
export HYPERDRIVE_DEFAULT_CLUSTER=my_cluster    # or set default_cluster: in ~/.hyperdrive/config.yaml
```

Copy [`hyperdrive/configs/clusters/example_slurm_gpu.yaml`](hyperdrive/configs/clusters/example_slurm_gpu.yaml) and [`hyperdrive/configs/projects/example_project.yaml`](hyperdrive/configs/projects/example_project.yaml) to describe your own site, or use `cluster.mode: subprocess` (see [`hyperdrive/configs/local_workstation.yaml`](hyperdrive/configs/local_workstation.yaml)) to run the same experiment locally without SLURM. Full CLI: [`hyperdrive/README.md`](hyperdrive/README.md).

## Directory structure

```
obiwan/
├── main.py                 # Single Hydra entry point for all four WAN variants
├── AGENTS.md               # Conventions for AI coding agents (see also .agents/skills/)
├── holocron/               # Reusable neural-net building blocks (library package)
├── kenobi/                 # WAN2.1 + WAN2.2 inference pipelines + Lightning scaffolding
│   ├── configs/            # Hydra configs (app-level + model/ sub-tree)
│   ├── models/wan21/       # WANT2V, WANI2V, DiT, VAE, T5, CLIP
│   ├── models/wan22/       # WanTI2V, 48-ch VAE, per-token-modulation DiT
│   ├── scripts/training/   # DiT Lightning training scaffolding
│   ├── tests/
│   └── docs/               # configuration.md (inheritance diagram), api_reference.md, ...
├── yoda/                   # Diffusion-forcing fine-tuning (WAN2.1 T2V-1.3B + WAN2.2 TI2V-5B)
│   ├── config/             # Hydra configs (wan21/, wan22/, training/, dataset/)
│   ├── models/             # YodaT2V, YodaWan22TI2V, DF adapters, Lightning modules
│   ├── scripts/            # train_yoda.py, generate_yoda.py, and WAN2.2 equivalents
│   └── docs/               # ARCHITECTURE.md, HYDRA_CONFIG_INHERITANCE.md, learning-path/
├── hyperdrive/             # Experiment-centric SLURM / subprocess runner
│   ├── configs/            # clusters/ machine profiles, projects/ overlays, combos
│   ├── templates/          # SLURM Jinja2 templates
│   └── docs/
├── experiments/            # Hyperdrive YAMLs: kenobi/, yoda/
├── runs/                   # Per-run artifacts, created at run time
├── tests/                  # holocron/ and yoda/ CPU test suites
├── docs/
│   ├── design/             # Design notes and investigation write-ups
│   ├── developer/          # Versioning + release workflow
│   ├── agents/             # Agent onboarding
│   └── model architectures/ # Per-variant walkthroughs (WAN_2.1-t2v_1.3b/, WAN_2.1-i2v_14b/, WAN_2.2-ti2v_5b/)
└── scripts/                # download_wan_models.py, github/ helpers
```

## Package roles

- **`holocron/`** — pure, versioned library of reusable neural-net components used by both `kenobi` and `yoda`: pluggable attention (Flash / SDPA / Vanilla), DiT transformer blocks, 3D causal VAE modules, RoPE, flow-matching solvers (`FlowDPMSolverMultistepScheduler`, `FlowUniPCMultistepScheduler`), and the shared diffusion-forcing primitives. No application logic, no configs.
- **`kenobi/`** — WAN inference implementation: `WANT2V` (T2V-1.3B, T2V-14B), `WANI2V` (I2V-14B), and `WanTI2V` (WAN2.2 TI2V-5B), plus DiT / VAE / T5 / CLIP sub-models and a Hydra config tree. Also hosts the DiT PyTorch Lightning training scaffolding under `kenobi/scripts/training/`.
- **`yoda/`** — diffusion-forcing fine-tuning on top of **WAN2.1 T2V-1.3B** and **WAN2.2 TI2V-5B**: independent per-frame noise schedules, history-guided CFG, sliding-window streaming, and Lightning training pipelines including LoRA for the 5B variant. Yoda pulls its DiT / VAE / T5 configs directly from `kenobi/configs/` via Hydra's search path. See [`yoda/docs/HYDRA_CONFIG_INHERITANCE.md`](yoda/docs/HYDRA_CONFIG_INHERITANCE.md).
- **`hyperdrive/`** — the single supported way to submit jobs. Experiments are YAML (`script`, `config_name`, `resources`, overrides); `hyperdrive run` handles git sync, SLURM templating, monitoring, and result fetching. Cluster profiles compose machine facts with project overlays via `extends`. Supports a local **subprocess** mode for non-SLURM environments.

## Documentation pointers

- **Docs index**: [`docs/README.md`](docs/README.md) · **design notes**: [`docs/design/`](docs/design/) · **agent conventions**: [`AGENTS.md`](AGENTS.md), [`docs/agents/ONBOARDING.md`](docs/agents/ONBOARDING.md)
- **Kenobi**: [`kenobi/README.md`](kenobi/README.md) · **config inheritance diagram**: [`kenobi/docs/configuration.md`](kenobi/docs/configuration.md) · [`kenobi/docs/api_reference.md`](kenobi/docs/api_reference.md) · [`kenobi/docs/attention_plugins.md`](kenobi/docs/attention_plugins.md) · [`kenobi/docs/installation.md`](kenobi/docs/installation.md)
- **Yoda**: [`yoda/README.md`](yoda/README.md) · **config inheritance diagram**: [`yoda/docs/HYDRA_CONFIG_INHERITANCE.md`](yoda/docs/HYDRA_CONFIG_INHERITANCE.md) · [`yoda/docs/ARCHITECTURE.md`](yoda/docs/ARCHITECTURE.md) · [`yoda/docs/guides/`](yoda/docs/guides/) · [`yoda/docs/learning-path/`](yoda/docs/learning-path/)
- **Hyperdrive**: [`hyperdrive/README.md`](hyperdrive/README.md) · [`hyperdrive/docs/workflow.md`](hyperdrive/docs/workflow.md) · [`experiments/README.md`](experiments/README.md)
- **Holocron**: [`holocron/README.md`](holocron/README.md)
- **Model architectures**: [`docs/model architectures/WAN_2.1-t2v_1.3b/`](docs/model%20architectures/WAN_2.1-t2v_1.3b/) (T2V-1.3B DiT / VAE / T5 walkthroughs) · [`docs/model architectures/WAN_2.1-i2v_14b/`](docs/model%20architectures/WAN_2.1-i2v_14b/) (I2V-14B-720P end-to-end breakdown + tensor shape trace) · [`docs/model architectures/WAN_2.2-ti2v_5b/`](docs/model%20architectures/WAN_2.2-ti2v_5b/) (WAN2.2 TI2V-5B unified T2V+I2V: mask-based latent re-injection, per-token time modulation, 48-ch VAE)
- **Developer**: [`docs/developer/`](docs/developer/) (versioning, release workflow) · [`scripts/github/README.md`](scripts/github/README.md)

## Hardware

| Variant | Typical VRAM (FP16/BF16) | Notes |
|---|---|---|
| T2V-1.3B @ 832×480, 81 frames, 50 steps | **12 GB+** | Recommended baseline. |
| T2V-1.3B @ 480×272, 17 frames, 10 steps | **8 GB+** | Smoke-test config. |
| T2V-14B @ 1280×720, 81 frames, 50 steps | **~80 GB+** | Default in `config_t2v_14b.yaml` (`offload_model: true`). Drop to `416×240` with `offload_model=true` on smaller cards. |
| I2V-14B @ 1280×720, 81 frames, 50 steps | **~80 GB+** | Default in `config_i2v_14b.yaml` (`offload_model: true`). |
| TI2V-5B @ 1280×704, 121 frames, 50 steps | **~48 GB+** | Default in `config_ti2v_5b.yaml` (`offload_model: true`). The 48-channel VAE compresses 4×16×16, so latents are smaller than WAN2.1 at the same resolution. |

14B inference is HBM-bound: lower `frame_num`, `sampling_steps`, and `size` are your primary knobs, with `offload_model=true` as the memory-vs-speed tradeoff.

## Troubleshooting

- **OOM** → drop `size`, `frame_num`, `sampling_steps`, set `offload_model=true`.
- **Flash Attention unavailable** → set `model.dit.attention_type=sdpa` at the CLI (works on all four variants).
- **Model download fails** → check Hugging Face access; manual download into `models/wan21/<repo-tail>/` or `models/wan22/<repo-tail>/` is picked up on the next run. `python scripts/download_wan_models.py` pre-fetches with verification.
- **ROCm can't see the GPU** → add user to `render` / `video` groups (see Install).
- **Hydra composition errors** → almost always a wrong `--config-name` or a missing `image_path` for I2V.

Deeper guidance: [`kenobi/docs/configuration.md`](kenobi/docs/configuration.md) and [`hyperdrive/docs/troubleshooting.md`](hyperdrive/docs/troubleshooting.md).

## Citation

This repository reimplements and refactors the WAN models released by the Alibaba WAN team under the Apache License 2.0. Cite the upstream work:

```bibtex
@misc{wan,
  title = {Wan: Open and Advanced Large-Scale Video Generative Models},
  author = {Wan Team, Alibaba Group},
  year = {2025},
  howpublished = {\url{https://github.com/Wan-Video/Wan2.1}},
}
```

The diffusion-forcing work in `yoda/` builds on History-Guided Video Diffusion (Song et al., ICML 2025) and its [reference implementation](https://github.com/kwsong0113/diffusion-forcing-transformer).

## License

Apache-2.0 — see [LICENSE](LICENSE). Third-party attributions are recorded in [NOTICE](NOTICE), with full third-party license texts in [`LICENSES/`](LICENSES/).

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, you must keep this sentence in `README.md` and the `LICENSE` file to credit the author.
