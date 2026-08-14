# Hyperdrive Roadmap

Future enhancements for the Hyperdrive experiment system.
These are out of scope for the initial experiment-centric redesign but
represent the intended evolution of the tool.

---

## 1. Local Subprocess Runner (Non-SLURM Workstation)

**Status: Implemented**

Hyperdrive supports `cluster.mode: subprocess`: experiments run as a detached
local bash launcher (`run_launcher.sh`) with `stdout`/`stderr` under
`runs/<id>/`, PID in job metadata, and `exit_code.txt` for completion.
See [`local_workstation.yaml`](../configs/local_workstation.yaml),
[`configuration.md`](configuration.md), and the design pointer
[`plans/local_subprocess_runner.md`](plans/local_subprocess_runner.md).

Benefits:

- Run experiments on a local dev machine with a GPU (no cluster needed).
- The same experiment YAML works across local workstation and SLURM
  cluster -- only the `cluster:` reference (or `--cluster`) changes.
- The monitoring, log, and cancel workflow stays the same CLI surface.

Example cluster config:

```yaml
# hyperdrive/configs/local_workstation.yaml
cluster:
  mode: "subprocess"
  base_dir: "/home/user/your-project"
```

Usage:

```bash
hyperdrive run experiments/train.yaml --cluster local_workstation
```

### Follow-ups (deferred after subprocess runner v1)

The first **local subprocess** implementation intentionally stops short of the
items below.  They stay on the roadmap for later iterations; see also the
implementation plan (subprocess runner design).

| Item | Notes |
|------|--------|
| **`--foreground` / blocking run** | Optional CLI flag to keep `hyperdrive run` attached until the child process exits (easier debugging than background + `monitor`). Default remains background for parity with `sbatch`. |
| **Windows support** | Subprocess mode assumes a POSIX environment (`bash`, `/proc` or `os.kill` PID checks, `os.killpg` for cancel). Document Unix/Linux as supported for v1; Windows may be a future port or WSL-only. |
| **Remote machine without SLURM** | Running a subprocess over SSH on another host (not SLURM) is **not** in scope for `mode: subprocess`; use **SSH + SLURM** (`mode: ssh`) or a future dedicated “remote shell” mode. |

---

## 2. `hyperdrive init` -- Interactive Experiment Scaffolding

**Priority: Medium**

An interactive CLI wizard to create a new experiment config by answering
prompts:

```
$ hyperdrive init
Experiment name: ablation-lr
Description: Learning rate ablation
Script [train.py]: train.py
Config name [train]: train
Cluster [local]: local
GPUs per node [1]: 2
Time limit [4:00:00]: 8:00:00
Created: experiments/ablation_lr.yaml
```

---

## 3. Experiment `extends` -- Config Inheritance

**Priority: Medium**

Allow experiments to inherit from a base config and override specific
fields, reducing duplication across related experiments:

```yaml
# experiments/training_base.yaml
experiment:
  name: "training-base"
  tags: [training]
task:
  script: "train.py"
  config_name: "train"
cluster: local
resources:
  gpus_per_node: 1
  time_limit: "4:00:00"
```

```yaml
# experiments/training_long.yaml
extends: training_base

experiment:
  name: "training-long"
  description: "Extended training run (50 epochs)"
task:
  overrides:
    - "epochs=50"
resources:
  time_limit: "24:00:00"
```

Implementation: deep-merge the child YAML over the parent YAML before
parsing into `ExperimentConfig`.

---

## 4. Parameter Sweeps

**Priority: Medium**

A `sweep:` section in the experiment YAML that generates one SLURM job
(or array job) per parameter combination:

```yaml
experiment:
  name: "lr-sweep"
task:
  script: "train.py"
  config_name: "train"
cluster: local
resources:
  gpus_per_node: 1

sweep:
  lr: [1e-4, 5e-5, 1e-5]
  batch_size: [2, 4]
```

This generates 6 jobs (3 LRs x 2 batch sizes).  Results for each
combination go to `runs/<run_id>/sweep_<idx>/`.

Options:

- Submit as a single SLURM array job (efficient for homogeneous work).
- Submit as individual jobs (more flexible scheduling).
- Grid search (all combinations) vs list search (zip mode).

---

## 5. Run Comparison and Analysis

**Priority: Low**

Commands to compare outputs of multiple runs:

```bash
# Config diff between two runs
hyperdrive compare <run1> <run2>

# Summary table of all runs matching a tag
hyperdrive summary --tag "lr-sweep"
```

The comparison would show differences in experiment config, SLURM
resources, metrics (if a standard metrics file like `metrics.json`
exists), and wall-clock times.

---

## 6. Tag-Based Filtering and Search

**Priority: Low**

Extend the `list` command with tag-based filtering:

```bash
hyperdrive list --tag training
hyperdrive list --tag baseline --status completed
hyperdrive list --tag "lr-sweep" --sort-by duration
```

Tags are already stored in experiment metadata; this is a UI enhancement
to query them from the SQLite database.

---

## 7. Notification Hooks

**Priority: Low**

Register webhooks or shell commands to fire on experiment completion or
failure:

```yaml
# In experiment YAML
notifications:
  on_complete: "curl -X POST https://hooks.slack.com/... -d '{\"text\": \"Done\"}'"
  on_failure: "mail -s 'Experiment failed' user@example.com"
```

Implementation: poll-based (run the hook when `monitor` detects a
terminal status) or SLURM epilog-based (add a final step to the SLURM
script).

---

## 8. Experiment DAG Pipelines

**Priority: Low**

Chain experiments into multi-stage pipelines where downstream
experiments depend on upstream results:

```yaml
# experiments/pipeline_train_then_infer.yaml
pipeline:
  - name: train
    experiment: train.yaml
  - name: infer
    experiment: infer.yaml
    depends_on: train
    overrides:
      - "checkpoint=${train.output}/checkpoints/last.ckpt"
```

Implementation options:

- SLURM job dependencies (`--dependency=afterok:<jobid>`).
- Hyperdrive-managed polling loop.

---

## 9. Multi-Cluster Fan-Out

**Priority: Low**

Submit the same experiment to multiple clusters simultaneously for
redundancy or benchmarking:

```bash
hyperdrive run experiments/train.yaml --cluster local,remote_cluster
```

Each cluster gets its own run directory and SLURM job.

---

## 10. Experiment Catalog and Registry

**Priority: Low**

A dedicated `catalog` command that indexes all experiment YAMLs with
rich metadata, making discovery easy:

```
$ hyperdrive catalog
NAME              DESCRIPTION                       TAGS
training-base     Baseline training run             training, baseline
lr-sweep          Learning-rate ablation            training, sweep
infer-eval        Evaluation / benchmarking run      inference, eval
```

Possible extensions: catalog across multiple directories, remote
registries, versioned experiment definitions.

---

## 11. Cost / Resource Estimation

**Priority: Low**

Before submitting, estimate the GPU-hours and expected queue wait:

```
$ hyperdrive run experiments/train.yaml --estimate
Estimated GPU-hours: 4.0 (1 GPU x 4:00:00)
Queue position: ~3rd (2 jobs ahead in gpu partition)
```

This requires querying SLURM (`squeue`, `sinfo`) and applying simple
heuristics.
