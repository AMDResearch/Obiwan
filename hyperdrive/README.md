# Hyperdrive - Experiment-centric Cluster Runner

**Version:** 0.1.0

Hyperdrive is a self-contained, project-agnostic runner for large-scale experiments on SLURM (or a local workstation), including automatic code synchronization, job submission, monitoring, and result retrieval. Drop the `hyperdrive/` package into any Hydra-based project and submit reproducible runs from a single YAML.

Jobs are defined by **experiment YAML** files (what script to run, which Hydra `config_name`, cluster, and resources). Submit with **`hyperdrive run <experiment.yaml>`**. Use **`cluster.mode: subprocess`** (see **[configs/local_workstation.yaml](configs/local_workstation.yaml)**) to run the same experiments locally without SLURM. See the **[experiment YAML schema](docs/experiments.md)**, **[docs/workflow.md](docs/workflow.md)**, and the **[hello world tutorial](docs/tutorial/README.md)**.

> **Note:** Hyperdrive targets ROCm / AMD GPU clusters out of the box — the SLURM template and the local launcher export `FLASH_ATTENTION_TRITON_AMD_ENABLE` / `BUILD_TYPE=rocm` and load the `rocm` module where available.

## Features

- 🚀 **Experiment-centric submission** - `hyperdrive run` with YAML experiments (training, inference, or any Hydra script); **local subprocess** mode for workstations without SLURM
- 🔄 **Automatic Git Sync** - Auto-commit and sync code to cluster
- 📊 **Real-time Monitoring** - Monitor job status with rich terminal output
- 📦 **Automated Result Fetching** - Automatically download results when jobs complete
- 🎯 **Resource Profiles** - Predefined resource configurations for common use cases
- 🐍 **Python API** - Full programmatic access for advanced workflows
- 💾 **Job History** - Track all submitted jobs with local SQLite database

## Quick Start

### Installation

```bash
# From your project repository root
cd hyperdrive
pip install -e .
```

This installs the `hyperdrive` command-line tool.

### Configuration

1. Copy the default configuration and customize it:

```bash
cp hyperdrive/configs/default.yaml hyperdrive/configs/my_cluster.yaml
```

2. Edit `my_cluster.yaml` with your cluster settings:

```yaml
cluster:
  hostname: "my-cluster.university.edu"  # Your cluster hostname
  username: "your_username"               # Your cluster username
  base_dir: "~/your-project"              # Path to your project repo on the cluster
```

3. Reference your cluster by name via the `cluster:` field in an experiment YAML (recommended) or the `-c` / `--cluster` flag. Every submitted job is bound to its cluster in the state DB, so post-submit commands (`monitor`, `status`, `logs`, `fetch`, `cancel`) resolve the right cluster automatically — no `-c` required. If no job binding exists, hyperdrive falls back to `HYPERDRIVE_DEFAULT_CLUSTER` or `default_cluster:` in `~/.hyperdrive/config.yaml` before erroring out with the list of available clusters. Set `cluster.base_dir` in each cluster YAML to that cluster's repo path on the shared filesystem.

### Submit your first job

**Minimal tutorial (CPU, seconds):**

```bash
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --dry-run   # preview SLURM only
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml
```

**Your own experiments** — author one YAML per run under an `experiments/` directory in your project. See the **[experiment YAML schema](docs/experiments.md)** for the full reference. A typical layout:

| Experiment | Purpose |
|---|---|
| `experiments/train.yaml` | Training run via `train.py --config-name=train`. |
| `experiments/infer.yaml` | Inference run via `infer.py --config-name=infer`. |
| `experiments/eval.yaml` | Evaluation / benchmarking run. |

```bash
hyperdrive experiments                              # list available YAMLs
hyperdrive run experiments/train.yaml
hyperdrive run experiments/infer.yaml -o checkpoint=runs/.../last.ckpt
hyperdrive run experiments/train.yaml -m
hyperdrive run experiments/train.yaml -o 'lr=0.001' -o seed=123
hyperdrive run experiments/train.yaml --cluster remote_cluster --gpus 2 --time 8:00:00
```

Outputs and metadata live under **`runs/<run_id>/`** (e.g. `experiment.yaml`, `job.slurm`, `output/`).

### Monitor jobs

Post-submit commands look up each job's cluster from the state DB, so you normally don't pass `-c`. Use the **Run ID** printed at submit time.

```bash
hyperdrive status <run_id>
hyperdrive monitor <run_id>
hyperdrive logs <run_id>
hyperdrive logs <run_id> --follow
```

Pass `-c <cluster>` when you want to override the DB binding (e.g. inspect from a different vantage point), or to scope `list` to a particular cluster:

```bash
hyperdrive list                    # defaults via env/user-cfg; see Cluster Resolution
hyperdrive list -c local           # scope to one cluster
hyperdrive monitor <run_id> -c remote_cluster  # override DB binding
```

### Fetch results

```bash
hyperdrive fetch <run_id>
hyperdrive fetch <run_id> --output-dir results/my_experiment
```

## CLI Commands

### `run`

Submit an experiment described by a YAML file (script path, Hydra `config_name`, cluster, resources).

**Usage:**
```bash
hyperdrive run EXPERIMENT.yaml [OPTIONS]
```

**Options:**
- `--cluster, -c`: Cluster config name (overrides `cluster:` in the experiment YAML)
- `--override, -o`: Extra Hydra overrides (repeatable), e.g. `-o prompt="..." -o seed=42`
- `--gpus, -g`, `--time, -t`, `--partition, -p`, `--nodes, -n`, `--cpus`: Override SLURM resources
- `--job-name`: Custom SLURM job name
- `--monitor, -m`: Monitor after submission
- `--dry-run`: Print the generated SLURM script without submitting

**Examples:**
```bash
hyperdrive run experiments/train.yaml
hyperdrive run experiments/train.yaml -m
hyperdrive run experiments/train.yaml -o 'lr=0.001' -o seed=123
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --dry-run
```

### `experiments`

List experiment YAML files in a directory (default `experiments/`).

**Usage:**
```bash
hyperdrive experiments [--dir PATH]
```

### `list`

List submitted jobs.

**Usage:**
```bash
hyperdrive list [OPTIONS]
```

**Options:**
- `--cluster, -c`: Cluster config name (resolved via the precedence in _Cluster Resolution_ below if omitted)
- `--status`: Filter by status (pending, running, completed, failed, cancelled)
- `--type`: Filter by type (training, inference, experiment)
- `--limit, -l`: Maximum number of jobs (default: 50)

**Examples:**
```bash
hyperdrive list
hyperdrive list -c local --status running
hyperdrive list --type experiment
hyperdrive list --limit 10
```

### `status`

Check status of a specific job.

**Usage:**
```bash
hyperdrive status RUN_ID [-c CLUSTER]
```

### `monitor`

Monitor job with live updates until completion.

**Usage:**
```bash
hyperdrive monitor RUN_ID [-c CLUSTER] [OPTIONS]
```

**Options:**
- `--interval, -i`: Poll interval in seconds

### `logs`

View job logs.

**Usage:**
```bash
hyperdrive logs RUN_ID [-c CLUSTER] [OPTIONS]
```

**Options:**
- `--tail, -n`: Number of lines to show
- `--follow, -f`: Follow logs in real-time

**Examples:**
```bash
hyperdrive logs 20260319_181415_hello-world-tutorial_a27f6193
hyperdrive logs 20260319_181415_hello-world-tutorial_a27f6193 --tail 200
hyperdrive logs 20260319_181415_hello-world-tutorial_a27f6193 --follow
```

### `fetch`

Fetch job results from cluster.

**Usage:**
```bash
hyperdrive fetch RUN_ID [-c CLUSTER] [OPTIONS]
```

**Options:**
- `--output-dir, -o`: Local output directory

### `cancel`

Cancel a running job.

**Usage:**
```bash
hyperdrive cancel RUN_ID [-c CLUSTER]
```

### `config`

Show current cluster configuration.

**Usage:**
```bash
hyperdrive config [-c CLUSTER]
```

### `doctor`

Preflight-check a cluster (read-only): connectivity, `sbatch` on PATH,
`base_dir` present, venv present, and (git strategy) a repo at `base_dir`.

**Usage:**
```bash
hyperdrive doctor <cluster>
```

### `onboard`

Prepare an **ssh** cluster: ensure the repo at `base_dir` (git clone/pull, or
rsync of the working tree) and build the venv via `sync.venv_setup_command`.
Idempotent.

**Usage:**
```bash
hyperdrive onboard <cluster>            # clone/pull (or rsync) + build venv if missing
hyperdrive onboard <cluster> --no-venv  # skip the venv build
hyperdrive onboard <cluster> --force-venv
```

## Multi-cluster from a laptop (SSH)

Hyperdrive drives remote SLURM clusters over SSH from your laptop. In ssh mode
it resolves `cluster.hostname` through your `~/.ssh/config` (aliases, per-host
`User`/`IdentityFile`, and `ProxyJump` all work), so a cluster YAML can just
reference a bare Host alias. Host keys are checked against your known_hosts
files, so connect once with `ssh <alias>` before first use. Typical flow for a
new cluster:

```bash
hyperdrive doctor  remote_mycluster     # what's missing?
hyperdrive onboard remote_mycluster     # clone repo + build venv (or rsync)
hyperdrive run experiments/train.yaml -c remote_mycluster
```

For clusters without outbound GitHub access (or to launch uncommitted code),
set `sync.strategy: rsync` in the cluster config (see
[configuration.md](docs/configuration.md#sync-strategy-git-vs-rsync)).

### Config composition (reuse across projects)

Cluster configs compose via a top-level `extends:` (deep-merge), so a machine is
defined once and any project reuses it:

- `configs/clusters/<machine>.yaml` - machine facts (hostname, `slurm.*`).
- `configs/projects/<project>.yaml` - project facts (`base_dir`, `sync.*`, `results.*`).
- `configs/<combo>.yaml` - `extends: [clusters/<machine>, projects/<project>]` + `cluster.mode`.

Full field reference and layering rules: [cluster_config_reference.md](docs/cluster_config_reference.md).
Per-cluster registry + discovery runbook: [clusters.md](docs/clusters.md).

## Cluster Resolution

For every command other than `run`, hyperdrive picks the target cluster in
this order:

1. `--cluster / -c` flag if passed.
2. Per-job binding stored in the state DB (`jobs.cluster_config`) — set
   automatically by `hyperdrive run` to the config name it submitted with.
3. `HYPERDRIVE_DEFAULT_CLUSTER` environment variable.
4. `default_cluster:` entry in `~/.hyperdrive/config.yaml`.
5. Error — the message lists every cluster yaml shipped under
   `hyperdrive/configs/`.

There is no silent fallback. If a command can't resolve a cluster, it
exits non-zero and tells you how to fix it.

### `version`

Show Hyperdrive version.

**Usage:**
```bash
hyperdrive version
```

## Python API

### Submit an experiment

```python
from pathlib import Path
from hyperdrive import ClusterManager, ExperimentConfig
from hyperdrive.experiment import ResourceOverrides

manager = ClusterManager.from_config("local")

experiment = ExperimentConfig.from_yaml(Path("experiments/train.yaml"))

job = manager.submit_experiment(
    experiment,
    extra_overrides=["epochs=2"],
    resource_overrides=ResourceOverrides(gpus_per_node=1, time_limit="01:00:00"),
)

print(job.job_id, job.slurm_job_id)

final_status = manager.monitor_job(job.job_id)
results_dir = manager.fetch_results(job.job_id)
```

### List and manage jobs

```python
from hyperdrive.state import JobStatus, JobType

running = manager.list_jobs(status=JobStatus.RUNNING)
experiments = manager.list_jobs(job_type=JobType.EXPERIMENT, limit=50)
manager.cancel_job("20260319_181415_hello-world-tutorial_a27f6193")
```

## Resources

SLURM **defaults** live in each cluster YAML under `slurm:`; each experiment YAML can add a `resources:` block; CLI flags (`--gpus`, `--time`, …) override both. See [configuration.md](docs/configuration.md) and [the experiment YAML schema](docs/experiments.md).

## Configuration

See [configuration.md](docs/configuration.md) for detailed configuration options.

## Workflow Guide

See [workflow.md](docs/workflow.md) for complete workflow documentation.

## Debugging

For each run, Hyperdrive writes metadata under the repository **`runs/<run_id>/`** directory (on the shared filesystem when using `local` / headnode mode):

```text
runs/<run_id>/
├── experiment.yaml      # Resolved experiment config
├── job.slurm            # Generated SLURM script
├── submission.log       # Submit metadata and sbatch command
├── output/              # Task output (Hydra `output_dir` points here)
└── slurm-*.out / .err   # SLURM stdout/stderr (site-dependent names)
```

Example:
```bash
cat runs/20260319_181415_hello-world-tutorial_a27f6193/submission.log
less runs/20260319_181415_hello-world-tutorial_a27f6193/job.slurm
```

## Troubleshooting

See [troubleshooting.md](docs/troubleshooting.md) for common issues and solutions.

## Architecture

Hyperdrive consists of several key components:

- **ClusterManager**: High-level orchestrator for cluster operations
- **ClusterConnection**: SSH connection management
- **ClusterJob**: Job representation and lifecycle management
- **GitSync**: Git-based code synchronization
- **JobMonitor**: Real-time job monitoring with rich output
- **JobStateManager**: Local SQLite database for job tracking

## License

Apache-2.0 - see [LICENSE](LICENSE).

## Support

For issues and questions:
- Check the [troubleshooting guide](docs/troubleshooting.md)
- Review [workflow documentation](docs/workflow.md)
- Open an issue on GitHub
