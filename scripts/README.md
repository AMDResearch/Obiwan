# scripts/

Top-level scripts for the obiwan repository. This directory only hosts **repository tooling**, not model entry points.

- Video generation: use `python main.py` from the repo root. See [`../README.md`](../README.md).
- Cluster submission: use `hyperdrive run experiments/<file>.yaml`. See [`../hyperdrive/README.md`](../hyperdrive/README.md).
- Kenobi DiT training scaffolding: `kenobi/scripts/training/train_dit.py` — see [`../kenobi/scripts/README.md`](../kenobi/scripts/README.md).
- Yoda training / inference: `yoda/scripts/train_yoda.py`, `yoda/scripts/generate_yoda.py` — see [`../yoda/README.md`](../yoda/README.md).

## Directory structure

```
scripts/
└── github/             # GitHub CLI helpers (see github/README.md)
    ├── gh-standup.sh
    ├── gh-create-pr.sh
    ├── gh-triage.sh
    └── gh-setup-labels.sh
```

## GitHub CLI helpers

| Script | Purpose |
|---|---|
| [`github/gh-standup.sh`](github/gh-standup.sh) | Daily standup report. |
| [`github/gh-create-pr.sh`](github/gh-create-pr.sh) | Quick PR creation wrapper. |
| [`github/gh-triage.sh`](github/gh-triage.sh) | Issue triage helper. |
| [`github/gh-setup-labels.sh`](github/gh-setup-labels.sh) | Label setup for this repo. |

See [`github/README.md`](github/README.md) for the GitHub CLI workflow conventions.

## Cursor commands

Project-specific slash commands live under `.cursor/commands/`. Notably, `/audit-rules` audits `.cursor/rules/*.mdc` against the current project layout.

## Environment setup

Before running Python scripts:

```bash
source venv/bin/activate

# ROCm / AMD only (main.py sets these at startup; export them in your shell for pytest etc.):
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export BUILD_TYPE=rocm
```

## Documentation pointers

- [`../README.md`](../README.md) — repo quickstart (three WAN2.1 variants via `main.py` + Hyperdrive).
- [`../kenobi/README.md`](../kenobi/README.md) — Kenobi package and Hydra config tree.
- [`../kenobi/scripts/README.md`](../kenobi/scripts/README.md) — DiT training scaffolding.
- [`../yoda/README.md`](../yoda/README.md) — Yoda diffusion-forcing fine-tuning.
- [`../hyperdrive/README.md`](../hyperdrive/README.md) — experiment-centric cluster submission.
- [`../docs/developer/`](../docs/developer/) — versioning and release workflow.
