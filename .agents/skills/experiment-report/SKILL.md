---
name: experiment-report
description: >-
  Builds a markdown experiment report and matplotlib figures for a Hyperdrive or
  local run under obiwan/runs/<run_id>/. Ingests experiment.yaml, SLURM logs,
  submission.log, proof/metrics JSON, TensorBoard scalars, and hparams. Use when
  the user asks for an experiment report, slide update, run summary, or figures
  for a specific runs/ directory; or invokes "experiment-report" / experiment report skill.
---

# Experiment report (Obiwan `runs/`)

## When the user invokes this skill

1. **Resolve the run directory** (ask if missing):
   - Accept: `runs/<timestamp>_<name>_<hash>/`, repo-relative path, or `@runs/...` reference.
   - Verify the folder exists under the Obiwan repo root.

2. **Discover artifacts** (read what exists; do not invent paths):

   | Artifact | Typical path | Use |
   |----------|----------------|-----|
   | Experiment spec | `experiment.yaml` | Name, task script, overrides, cluster, resources |
   | SLURM script | `job.slurm` | `#SBATCH` time, CPUs, partition, env vars |
   | Submit metadata | `submission.log` | Branch, commit, cluster |
   | Job stdout/stderr | `slurm-<jobid>.out`, `.err` | Config echo, training log, **Omnistat** report card, exit code |
   | Proof metrics | `output/proof_run_metrics.json` | Yoda proof-run val/train rows (if present) |
   | Resolved Hydra | `output/logs/**/hparams.yaml` | Full training config snapshot |
   | TensorBoard | `output/logs/` | Scalars for plots (`val/loss`, etc.) |
   | User outputs | `output/*.png`, `figures/` | Inference grids, existing plots |

3. **Figures (matplotlib)**  
   - Prefer TensorBoard **`val/loss`** (or the tag the user names) vs **global step** for training runs.  
   - Execute the helper script from repo root (venv recommended). Pass **`--run-dir runs/<run_id>/`** so the script builds a **polished two-line title** from `output/logs/**/hparams.yaml` (model id, dataset name, `max_epochs`, run hash from the folder suffix) and uses **Title Case** axis labels (**Global Step**, **Validation Loss**). Override pieces with `--epochs`, `--dataset`, `--model`, `--job-hash`, or set a full **`--title "..."`** to replace auto-title.

   ```bash
   python .agents/skills/experiment-report/scripts/plot_tb_scalar.py \
     --logdir runs/<run_id>/output/logs \
     --run-dir runs/<run_id> \
     --tag val/loss \
     --output runs/<run_id>/figures/<short_name>_val_loss.png
   ```

   - Requires **PyYAML** for auto-title (usually already in the venv).  
   - If `tensorboard` fails (`pkg_resources`, etc.), `pip install setuptools matplotlib` in the project venv and retry.  
   - If no TB events exist (e.g. inference-only run), skip the loss plot or plot another available metric / skip with a note in the report.  
   - **House figures under the run:** `runs/<run_id>/figures/*.png` (see `runs/README.md`). Reference them in the report as **`figures/<file>.png`** (relative to the run directory).

4. **Write the report** in the run folder as **`EXPERIMENT_REPORT.md`** unless the user names a file (e.g. `YODA_PROOF_SLIDE_REPORT.md` for proof slides). Use today’s date in the header.  
   - When the report includes a **loss vs step** figure from TensorBoard, add **`## Global step and training configuration`** (or place it under Results) using **`output/logs/**/hparams.yaml`** as the source of truth. See **Training steps vs config** below.

## Training steps vs config (for reports)

Loss curves use the **x-axis = PyTorch Lightning `global_step`**, which counts **optimizer steps** (after gradient accumulation), not raw dataloader indices.

When writing the section, read resolved values from **`hparams.yaml`** (`training.*`, `trainer.*`, `dataset.*`):

| Idea | Typical keys | What to state |
|------|----------------|---------------|
| **Global step** | (concept) | One step ≈ one `optimizer.step()`; increments after every **`training.gradient_accumulation_steps`** micro-batches (see **`trainer.accumulate_grad_batches`**). |
| **Micro-batch / step** | `training.batch_size`, `trainer.accumulate_grad_batches` | Samples per forward pass and how many forwards per optimizer step; effective batch ≈ product (per device). |
| **Epoch length in steps** | `trainer.limit_train_batches`, accumulation | If `limit_train_batches` is set: **optimizer steps per epoch** ≈ `limit_train_batches / accumulate_grad_batches` (integer division matches Lightning behavior). |
| **Run length** | `trainer.max_epochs` or `training.max_epochs` | Total epochs × steps/epoch bounds the **maximum `global_step`** in the figure. |
| **Validation tick marks** | `training.val_check_interval` → **`trainer.val_check_interval`** | For an **integer** interval, Lightning validates every **N training batches** (micro-batches), **not** every N global steps—so `val/loss` points can sit at **uneven** x positions. |
| **Training log density** | `training.log_every_n_steps` | How often **training** scalars are logged vs `global_step`; independent of validation. |

**Config chain:** Hydra YAML on disk (e.g. `yoda/config/wan21/proof_run.yaml`) may differ from **resolved** values in **`hparams.yaml`** (what actually ran). Prefer **`hparams.yaml`** for the report; mention the logical config name (from `experiment.yaml` / slurm) as context.

**Optional:** One short numeric check (e.g. “120 limit batches ÷ 8 accumulation ≈ 15 steps/epoch; 10 epochs → ~150 steps”) when the numbers are clean.

## Report structure (template)

Adapt sections to the run type (training vs inference); omit missing data.

```markdown
# <Short title> (run `<hash>`)

**Date:** YYYY-MM-DD
**Experiment folder:** `runs/<run_id>/`
**Entry:** `<command from experiment.yaml / slurm.out>`
**Hyperdrive recipe:** `experiments/<file>.yaml` (if applicable)

---

## One-slide summary

- **Goal:** …
- **Outcome:** … (PASS/FAIL, key metrics, pointer to figure)
- **Run:** SLURM job **&lt;id&gt;**, partition, wall time, energy headline → detail below

---

## Compute resources, duration, and energy

Sources: Omnistat block in `slurm-*.out`, `job.slurm`, `submission.log`.

- Wall time table (Omnistat start/end, duration seconds, requested `--time`)
- SLURM allocation (nodes, CPUs, partition)
- GPU table: active GPU vs idle siblings (from Omnistat)
- Energy (total GPU kWh, sampling interval, Omnistat version if present)
- Host CPU/memory (Omnistat)
- Software (Python version from log, git branch/commit from `submission.log`, notable env vars from `job.slurm`)

---

## Settings & context

Table: config source (`wan21/proof_run.yaml`, `wan21/inference.yaml`, `wan22/inference.yaml`, etc.), model IDs, data split, batching, precision, limits (`limit_train_batches`, …).

---

## Results & metrics

- **Training:** TB `val/loss` first/last step and count; reconcile with `proof_run_metrics.json` if present (note TB is canonical for step-aligned curves).
- **Inference / other:** describe outputs under `output/` or `figures/`.

**Plot:** `figures/<name>.png`

---

## Global step and training configuration

*(Include when a TB loss-vs-step figure is present.)*

- **Axis:** X is Lightning **`global_step`** (optimizer steps after **`gradient_accumulation_steps`** / `accumulate_grad_batches`).
- **From `hparams.yaml`:** quote `batch_size`, `gradient_accumulation_steps`, `limit_train_batches`, `max_epochs`, `val_check_interval`, and note validation is scheduled in **training batches**, not global steps.
- **Reconcile:** relate observed max step / number of `val/loss` points to those settings.

---

## Artifacts

Table: paths relative to run dir (`output/proof_run_metrics.json`, `output/logs/`, `slurm-*.out`, …).
```

## Obiwan conventions

- **`runs/` git policy:** Everything under `runs/` except `runs/README.md` is gitignored, because run scripts, logs, and these reports name site paths, partitions, and nodes. Reports and figures stay in the run directory, locally; anything meant for the repository has to be rewritten without site details.
- **Run families:** Both WAN2.1 (`kenobi-wan21-t2v-*`, `kenobi-wan21-i2v-*`, `yoda-streaming-t2v_*`, …) and WAN2.2 / Yoda-Wan22 (`kenobi-wan22-ti2v-5b_*`, `yoda-wan22-full-sequence_*`, `yoda-wan22-streaming_*`, `yoda-wan22-parity-smoke_*`, `yoda-wan22-ar-single-window_*`, …) live under `runs/` and follow the same artifact and git-policy conventions.
- **Sharing a result:** Summarize it in the pull request or a note under `docs/design/`, in terms of hardware class rather than site (see `runs/README.md`).

## Quality checks

- [ ] Run path and job ID in the report match the files you read.  
- [ ] Numbers in the summary match tables (loss, duration, energy).  
- [ ] Figure path in markdown is **relative to the run directory** (`figures/...`).  
- [ ] If proof JSON vs TB disagree on first val loss, document why (logged_metrics vs TB scalars).  
- [ ] **Global step** section present for training loss plots; values match **`hparams.yaml`**, not guessed from defaults.
