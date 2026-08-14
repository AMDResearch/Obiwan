# AGENTS.md

Conventions for AI coding agents working in this repository. Human contributors
should read [CONTRIBUTING.md](CONTRIBUTING.md); most of what follows applies to
them too.

This file is the entry point. Deeper, task-specific guidance lives in
[`.agents/skills/`](.agents/skills/) — read the relevant skill before starting
work in its area rather than inferring the design from the code.

## What this repository is

Four Python packages implementing four WAN video-generation variants behind one
entry point:

- `holocron` — reusable building blocks: pluggable attention, DiT transformer
  blocks, 3D causal VAE modules, RoPE, flow-matching solvers, and the shared
  diffusion-forcing primitives. A pure library: no application logic, no configs.
- `kenobi` — the inference pipelines (`WANT2V`, `WANI2V`, `WanTI2V`) and the
  Hydra config tree.
- `yoda` — diffusion-forcing fine-tuning on top of the WAN backbones.
- `hyperdrive` — a project-agnostic SLURM / subprocess experiment runner.

## Rules that are easy to get wrong

**One entry point.** `main.py` plus Hydra overrides is the only supported way to
generate video. Do not add per-variant generation scripts; they existed once and
were deliberately removed. Select a variant with `--config-name`:

```bash
python main.py                                   # WAN2.1 T2V-1.3B (default)
python main.py --config-name=config_t2v_14b
python main.py --config-name=config_i2v_14b image_path=<path>
python main.py --config-name=config_ti2v_5b     # WAN2.2, image_path optional
```

Hydra overrides are `key=value`, never `--flag`.

**Import from `holocron`, never from `kenobi.common`.** That namespace was
removed. Reusable components come from `holocron.*`; only WAN-specific pipeline
code lives in `kenobi.*`. Always use absolute imports across package boundaries.

**Never commit environment-specific data.** No absolute paths, hostnames,
cluster or partition names, usernames, IP addresses, or credentials — including
in comments, docstrings, test fixtures, and config defaults. Experiment YAMLs
deliberately do not name a cluster; hyperdrive resolves that at submit time from
`HYPERDRIVE_DEFAULT_CLUSTER` or your user config. CI enforces this.

**Tests must not download model weights.** Any test needing a checkpoint has to
skip when it is absent. Follow the pattern in
`kenobi/tests/test_wan_i2v_clip_hub_load.py`: a module-level path constant plus
`@pytest.mark.skipif`. A test that silently pulls several gigabytes is a bug.

**Assert, do not print.** Several tests in this repository used to catch every
exception and return a boolean, which meant they could never fail. If you touch
a test, make sure it can actually go red.

## Running the tests

```bash
pytest tests/ kenobi/tests/ hyperdrive/tests/ -m "not integration"
```

That suite is CPU-only, needs no checkpoints, and makes no network calls. It is
what CI runs. Tests marked `integration` need substantially more memory (the
1.3B DiT alone is about 5 GB in float32) and are deselected by default.

## Where to look before changing things

| Area | Read first |
|---|---|
| Diffusion forcing (any change) | [`.agents/skills/diffusion-forcing-architecture/`](.agents/skills/diffusion-forcing-architecture/) |
| Building a DF pipeline for a new model | [`.agents/skills/diffusion-forcing-inference/`](.agents/skills/diffusion-forcing-inference/) |
| Fine-tuning / LoRA | [`.agents/skills/diffusion-forcing-training/`](.agents/skills/diffusion-forcing-training/) |
| Validating a pipeline, debugging collapsed output | [`.agents/skills/diffusion-forcing-validation/`](.agents/skills/diffusion-forcing-validation/) |
| Submitting a regression gate | [`.agents/skills/run-regression-gate/`](.agents/skills/run-regression-gate/) |
| Reporting on a completed run | [`.agents/skills/experiment-report/`](.agents/skills/experiment-report/) |
| Why a component is shaped this way | [`docs/design/`](docs/design/) |
| Model internals, shapes, math | [`docs/model architectures/`](docs/model%20architectures/) |
| Hydra composition | [`kenobi/docs/configuration.md`](kenobi/docs/configuration.md) |

`docs/design/` is worth checking before proposing a change to the diffusion
forcing or parity code: several plausible approaches are recorded there as
already-tried negative results.

## Conventions

- Match the surrounding code's style, naming, and comment density.
- Comment on constraints and intent, not on what the next line does.
- New source files carry an SPDX header. Files derived from an upstream project
  also name that project, its copyright holder, and its license; record the
  derivation in [NOTICE](NOTICE).
- Prefer editing an existing document over adding a new one.
