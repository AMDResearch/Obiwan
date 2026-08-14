# Hyperdrive Workflow Guide

This guide covers the experiment-centric workflow for using Hyperdrive
to manage cluster jobs.

## Table of Contents

1. [Initial Setup](#initial-setup)
2. [Experiment Workflow](#experiment-workflow)
3. [Monitoring Workflow](#monitoring-workflow)
4. [Results Management](#results-management)
5. [Advanced Workflows](#advanced-workflows)

## Initial Setup

### 1. Install Hyperdrive

```bash
cd hyperdrive
pip install -e .
```

### 2. Configure Your Cluster

Create a configuration file for your cluster:

```bash
cp configs/default.yaml configs/my_cluster.yaml
```

Edit `configs/my_cluster.yaml` with your cluster's SSH host, partition, etc.
See [configuration.md](configuration.md) for all options.

### 3. Hello World (optional)

For a minimal end-to-end walkthrough (dry run, submit, monitor, outputs),
see **[tutorial/README.md](tutorial/README.md)**.

### 4. Verify Configuration

```bash
hyperdrive config -c my_cluster
```

## Running from the Headnode (Direct Mode)

If you are already on the HPC headnode, use a local config with
`mode: "local"`:

```bash
hyperdrive run experiments/train.yaml -c local
```

Create or edit a cluster config for your site (see
[`configs/local.yaml`](../configs/local.yaml) as a starting point). Each
cluster config name becomes the `cluster:` value referenced by experiment
YAMLs, and every submitted job is bound to its cluster in the state DB so that
`monitor`, `status`, `logs`, `fetch`, and `cancel` resolve automatically.

### Local workstation (no SLURM)

For a **laptop or dev box** without SLURM, use `mode: "subprocess"` — see
[`configs/local_workstation.yaml`](../configs/local_workstation.yaml) and the
[tutorial section on subprocess](tutorial/README.md#local-subprocess-no-slurm).

## Experiment Workflow

### Step 1: Choose or Create an Experiment

List available experiments:

```bash
hyperdrive experiments
```

Or create a new one -- copy an existing YAML and edit:

```bash
cp experiments/train.yaml experiments/my_experiment.yaml
```

See the [experiment YAML schema](experiments.md) for the full reference.

### Step 2: Submit the Experiment

```bash
# Basic submission
hyperdrive run experiments/my_experiment.yaml

# With CLI overrides (appended as Hydra overrides)
hyperdrive run experiments/train.yaml \
    -o 'lr=0.001' \
    -o seed=123

# Override precedence (lowest -> highest):
#   1. task.overrides from the experiment YAML
#   2. Hyperdrive's auto-injected output_dir=<runs/<id>/output>
#   3. -o flags from the CLI
# Duplicate bare `key=value` overrides collapse last-wins inside the rendered
# SLURM command, so the `python main.py ...` line stays unambiguous.
# Hydra operator overrides (`+key=...`, `++key=...`, `~key`) are passed through
# unchanged since they have distinct add/force/delete semantics.

# Override cluster
hyperdrive run experiments/my_experiment.yaml --cluster remote_cluster

# Override resources
hyperdrive run experiments/my_experiment.yaml --gpus 2 --time 8:00:00

# Preview the SLURM script without submitting
hyperdrive run experiments/my_experiment.yaml --dry-run

# Submit and immediately monitor
hyperdrive run experiments/my_experiment.yaml --monitor
```

### What Happens During Submission

1. **Experiment config** is loaded and validated.
2. **Cluster config** is loaded (from `hyperdrive/configs/<name>.yaml`).
3. **Git sync** (SSH mode only): commit, push, and pull on cluster.
4. **Virtual environment** is checked/updated if needed.
5. **Run directory** is created: `runs/<timestamp>_<name>_<uuid>/`.
6. **SLURM script** is rendered from the unified template.
7. **Experiment snapshot** is saved (frozen YAML + SLURM script + submission log).
8. **Job is submitted** via `sbatch`.
9. **Job metadata** is saved to the local SQLite database.

### Output Structure

```
runs/
  20260319_143022_my-training-run_a1b2c3d4/
    experiment.yaml       # Frozen snapshot
    job.slurm             # Generated SLURM script
    submission.log        # Submission metadata
    slurm-12345.out       # SLURM stdout
    slurm-12345.err       # SLURM stderr
    output/               # Task outputs (checkpoints, metrics, etc.)
```

## Monitoring Workflow

### Real-time Monitoring

```bash
hyperdrive monitor <run-id>
```

### Check Status

```bash
hyperdrive status <run-id>
```

### View Logs

```bash
# View last 50 lines
hyperdrive logs <run-id>

# View last 200 lines
hyperdrive logs <run-id> --tail 200

# Follow logs in real-time
hyperdrive logs <run-id> --follow
```

### List All Jobs

```bash
# List all recent jobs
hyperdrive list

# Filter by status
hyperdrive list --status running

# Filter by type
hyperdrive list --type experiment
```

## Results Management

### Automatic Fetching

When monitoring with `--monitor`, Hyperdrive offers to fetch results
when the job completes.

### Manual Fetching

```bash
# Fetch to default location
hyperdrive fetch <run-id>

# Fetch to custom directory
hyperdrive fetch <run-id> --output-dir results/my_experiment
```

## Advanced Workflows

### Batch Experiments

Submit multiple experiments in a shell loop:

```bash
for exp in experiments/*.yaml; do
    hyperdrive run "$exp"
done
```

### Parameter Overrides from the CLI

Any Hydra override can be passed via `-o`:

```bash
hyperdrive run experiments/train.yaml \
    -o epochs=50 \
    -o lr=1e-5
```

### Python API

```python
from hyperdrive import ClusterManager, ExperimentConfig

experiment = ExperimentConfig.from_yaml("experiments/train.yaml")
manager = ClusterManager.from_config("local")
job = manager.submit_experiment(experiment)
print(f"Submitted: {job.job_id}")
```

## Troubleshooting

See [troubleshooting.md](troubleshooting.md) for common issues.
