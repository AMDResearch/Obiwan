# Experiment runs (`runs/`)

This directory holds **Hyperdrive** and other local experiment outputs: one folder per run (for example `YYYYMMDD_HHMMSS_<name>_<hash>/`).

For a staged gate suite, keep only the run folders that recorded a PASS; other attempts can be deleted after review.

## What to commit

Version control is for **lightweight, reproducible metadata**, not training weights.

| Track | Examples |
|--------|-----------|
| Experiment definition | `experiment.yaml` |
| Job scripts & logs | `job.slurm`, `submission.log`, `slurm-*.out`, `slurm-*.err` |
| Human-readable reports & figures | `*_REPORT.md`, `README.md`, `figures/*.png` (or similar) per run |
| Small metrics / config snapshots | `output/proof_run_metrics.json`, `output/logs/**/hparams.yaml` |

## What stays out of git

Large or regenerable artifacts are ignored via root `.gitignore`:

- `output/checkpoints/` (and common checkpoint extensions under `output/`)
- TensorBoard event files (`*.tfevents.*` under `output/logs/`)
- Large binaries: `*.mp4`, extra `*.pt` under run `output/`

**Pretrained / project checkpoints** elsewhere remain covered by existing rules (e.g. `/models/`).

## Workflow

1. After a run finishes, add or update a short markdown report in the run folder.
2. From repo root: `git add runs/<run_id>/` and review `git status` / `git diff --cached` to ensure no huge files are staged.
3. Optional: link the run from a dated note under `reports/` if you use that index.

## TensorBoard

Point at the run’s log root (example):

```bash
tensorboard --logdir=runs/<run_id>/output/logs
```

Event files are not committed; reproduce or keep them on cluster storage if needed.
