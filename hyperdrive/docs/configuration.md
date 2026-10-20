# Hyperdrive Configuration Guide

This guide explains all configuration options for Hyperdrive cluster management.

> **See also:** [cluster_config_reference.md](cluster_config_reference.md) is the
> concise, authoritative field-by-field reference (per mode, per block) and
> documents **`extends:` composition** (machine profiles + project overlays).
> [clusters.md](clusters.md) is the per-cluster registry + discovery runbook.
> This guide is the longer-form prose companion.

## Configuration File Structure

Hyperdrive uses YAML configuration files located in `hyperdrive/configs/`. The main configuration sections are:

1. **cluster** - Connection settings (SSH, local SLURM, or subprocess)
2. **subprocess** (optional) - Local venv/env for `mode: subprocess`
3. **slurm** - SLURM job parameters (defaults; also used for GPU defaults in subprocess mode)
4. **sync** - Code synchronization settings
5. **results** - Results fetching configuration
6. **monitor** - Job monitoring settings

## Cluster Connection Configuration

### Connection mode: SSH vs local (direct)

- **`mode: "ssh"`** (default): Connect to the cluster via SSH. You run Hyperdrive from your laptop or another machine; it pushes code to the cluster and runs `sbatch` on the remote headnode. Requires `hostname` and optionally `key_file`, `port`, etc.
- **`mode: "local"`**: Direct SLURM submission from the headnode. Use this when you are already logged into the HPC headnode and the same filesystem is visible from compute nodes. No SSH is used; `sbatch`, `squeue`, `scancel`, etc. run in a local subprocess. `hostname` is not required. Assumes SLURM commands are available in PATH and that `base_dir` is a path on the shared filesystem.
- **`mode: "subprocess"`**: No SLURM. Hyperdrive spawns a detached bash process on **this machine** (your laptop or workstation), writes logs to `runs/<job_id>/run.stdout.log` and `run.stderr.log`, and tracks the launcher PID for `hyperdrive monitor`, `status`, `logs`, and `cancel`. Requires `base_dir` pointing at your project repo root, a `venv/` (or set `subprocess.venv_relative_path`), and a POSIX shell (`bash`). Experiment `resources` such as `gpus_per_node` map to `CUDA_VISIBLE_DEVICES` (e.g. `0`, `0,1`); partition/time limits are not submitted to a scheduler (they are ignored for subprocess mode).

Optional **`subprocess:`** block (only used when `mode: subprocess`):

```yaml
subprocess:
  venv_relative_path: "venv"   # path under base_dir to the venv
  inherit_env: true             # pass through os.environ to the child
  env:
    MY_FLAG: "1"               # extra exports for the task process
```

```yaml
cluster:
  mode: "ssh"                    # "ssh" (default), "local", or "subprocess"
  hostname: "login.cluster.edu"  # REQUIRED when mode=ssh; may be a ~/.ssh/config Host alias
  username: "${USER}"            # Username (uses $USER env var if not set)
  port: 22                        # SSH port (default: 22)
  key_file: null                  # Path to SSH key (optional, uses default keys)
  password: null                  # SSH password (not recommended)
  base_dir: "~/your-project"     # Repo root (ssh: on cluster; local: shared FS; subprocess: this machine)
  remote_branch: "dev"           # Git branch to sync (used when mode=ssh)
  use_ssh_config: true           # ssh mode: resolve hostname via ~/.ssh/config (default true)
  proxy_jump: null               # ssh mode: optional jump host, e.g. "bastion" (overrides ProxyJump)
```

### SSH config resolution (`use_ssh_config`, `proxy_jump`)

In **ssh mode**, Hyperdrive resolves `cluster.hostname` through your
`~/.ssh/config` (via `paramiko.SSHConfig`) when `use_ssh_config: true` (the
default). This means a cluster YAML can reference a bare **Host alias** and
inherit its real `HostName`, `User`, `Port`, `IdentityFile`, `IdentitiesOnly`,
and `ProxyJump`/`ProxyCommand` — no need to duplicate them:

```yaml
# ~/.ssh/config
# Host mycluster
#     HostName login.hpc.example.edu
#     User alice
#     IdentityFile ~/.ssh/id_ed25519_hpc

cluster:
  mode: "ssh"
  hostname: "mycluster"   # alias -> login.hpc.example.edu, user alice, that key
  base_dir: "/home/alice/your-project"
```

Precedence is **explicit YAML value > `~/.ssh/config` value > built-in default**
(an explicit `username`/`port`/`key_file` in the YAML still wins). Set
`use_ssh_config: false` to force the literal `hostname` and skip the file.

**Host keys:** every ssh-mode connection, including the ProxyJump hop, checks
the server's host key against your known_hosts files: the ones
`UserKnownHostsFile` and `GlobalKnownHostsFile` name in `~/.ssh/config`, or
OpenSSH's defaults. `StrictHostKeyChecking` decides what happens to a server
with no recorded key. Unset, `yes`, and `ask` refuse it, since there is no
terminal to ask on; `accept-new` and `no` record the new key, hashed when
`HashKnownHosts yes` is set. A key that differs from a recorded one is always
refused, even under `no`. To accept a new cluster, run `ssh <alias>` once and
check the fingerprint.

**ProxyJump / bastions:** if the resolved Host has a `ProxyJump`, Hyperdrive
opens a forwarded channel through the jump host automatically (single hop). You
can also set `proxy_jump: "user@bastion:22"` explicitly in the YAML to override
it. `ProxyCommand` entries are honored too.

### Authentication

Hyperdrive supports three authentication methods (in order of preference):

1. **SSH Key File** (recommended):
   ```yaml
   cluster:
     key_file: "~/.ssh/id_rsa_cluster"
   ```

2. **Default SSH Keys**:
   ```yaml
   cluster:
     key_file: null  # Will look in ~/.ssh/ for default keys
   ```

3. **Password** (not recommended):
   ```yaml
   cluster:
     password: "your_password"  # Insecure, use keys instead
   ```

### Environment Variables

Config values are taken literally; hyperdrive does not expand environment
variables in them. Two cases are covered anyway: `cluster.username` defaults to
your local `$USER`, and in ssh mode a `cluster.base_dir` starting with `~` or
`$HOME` is resolved against the home directory on the cluster.

```yaml
cluster:
  hostname: "mycluster"          # literal, or a ~/.ssh/config Host alias
  base_dir: "~/your-project"     # or "$HOME/your-project"; resolved on the cluster
```

## SLURM Configuration

```yaml
slurm:
  partition: "gpu"                    # Default SLURM partition
  default_nodes: 1                    # Default number of nodes
  default_ntasks: 1                   # Total number of tasks
  default_ntasks_per_node: 1          # Tasks per node
  default_cpus_per_task: 1            # CPUs per task
  default_gpus_per_node: 1            # GPUs per node (null for CPU-only jobs)
  default_time_limit: "24:00:00"      # Default time limit (HH:MM:SS)
  default_mem_per_node: "128GB"       # Memory per node
  account: null                       # SLURM account for billing
  qos: "normal"                       # Quality of service
  constraint: null                    # Node constraints
```

### Time Limit Formats

SLURM accepts multiple time formats:

```yaml
slurm:
  default_time_limit: "24:00:00"     # 24 hours (HH:MM:SS)
  default_time_limit: "2-12:00:00"   # 2 days, 12 hours (D-HH:MM:SS)
  default_time_limit: "30:00"        # 30 minutes (MM:SS)
  default_time_limit: "60"           # 60 minutes (MM)
```

### CPU and Task Configuration

Configure the number of tasks and CPUs per task for your jobs:

```yaml
slurm:
  default_ntasks: 1           # Total number of tasks
  default_ntasks_per_node: 1  # Tasks per node
  default_cpus_per_task: 8    # CPUs allocated per task
```

### GPU Configuration

Configure GPU requirements for your jobs:

```yaml
slurm:
  default_gpus_per_node: 4    # Request 4 GPUs per node
  default_gpus_per_node: 1    # Request 1 GPU per node
  default_gpus_per_node: null # CPU-only jobs (omits --gpus-per-node from SLURM script)
```

**Note**: Setting `default_gpus_per_node: null` will completely omit the `--gpus-per-node` directive from the SLURM script, allowing you to submit CPU-only jobs or use partition-specific GPU allocation.

### Memory Specification

```yaml
slurm:
  default_mem_per_node: "128GB"   # 128 gigabytes
  default_mem_per_node: "256G"    # 256 gigabytes
  default_mem_per_node: "1TB"     # 1 terabyte
```

### SLURM Accounts and QoS

If your cluster uses account-based billing:

```yaml
slurm:
  account: "research_group"
  qos: "high_priority"
```

### Node Constraints

Request specific node features:

```yaml
slurm:
  constraint: "highmem"              # High memory nodes
  constraint: "infiniband"           # Nodes with InfiniBand
  constraint: "nvme"                 # Nodes with NVMe storage
  constraint: "highmem&infiniband"   # Multiple constraints (AND)
  constraint: "gpu_a100|gpu_v100"    # Multiple options (OR)
```

## Synchronization Configuration

```yaml
sync:
  strategy: "git"                       # "git" (commit/push/pull) or "rsync" (push working tree)
  auto_commit: true                     # Auto-commit changes before submission (git strategy)
  auto_update_venv: true                # Rebuild remote venv when requirements change (ssh mode)
  commit_message_prefix: "[hyperdrive]" # Prefix for auto-commit messages
  venv_setup_command: "make venv"       # Command run on the cluster to build the venv
  requirements_files:                   # Dependency manifests hashed to detect venv staleness
    - "requirements.txt"
  exclude_patterns:                     # Patterns to exclude from sync
    - "*.pyc"
    - "__pycache__"
    - "venv/"
    - "output/"
    - "logs/"
    - "*.log"
    - ".git/"
    - "models/"
    - "checkpoints/"
```

### Sync strategy (`git` vs `rsync`)

In **ssh mode**, `sync.strategy` controls how code reaches the cluster:

- **`git`** (default): auto-commit + push to `origin`, then `fetch`/`checkout`/
  `pull` the branch on the cluster. Requires the cluster to have the repo
  cloned and to be able to reach the git remote. Records the pushed commit hash.
- **`rsync`**: push the local **working tree** straight to `base_dir` over ssh
  (`rsync -az -e ssh`, honoring `exclude_patterns`; always skips `.git/` and
  `runs/`). No git remote is needed on the cluster and **uncommitted code can be
  launched** — useful for clusters without outbound GitHub access or for quick
  iteration. Requires `rsync`/`ssh` on the submitting machine.

```yaml
sync:
  strategy: "rsync"
```

In `local`/`subprocess` mode there is no code transfer (shared/same filesystem),
so `strategy` is ignored.

### Virtual Environment Setup (`venv_setup_command` / `requirements_files`)

When `auto_update_venv: true` and `cluster.mode: "ssh"`, Hyperdrive builds (or
rebuilds) the cluster virtual environment before launching the job:

- **`venv_setup_command`** (default `"make venv"`) is the shell command run on
  the cluster login node from the repo root. Point it at whatever bootstraps
  your environment, e.g. `"bash setup.sh"`, `"uv sync"`, or
  `"python -m venv venv && venv/bin/pip install -r requirements.txt"`.
- **`requirements_files`** is the list of dependency manifests (paths relative
  to the repo root) whose combined SHA-256 hash determines whether the venv is
  stale. When any listed file changes, the next submission re-runs
  `venv_setup_command`. For a **multi-package monorepo**, list every manifest:

  ```yaml
  sync:
    requirements_files:
      - "requirements.txt"
      - "subpkg_a/requirements.txt"
      - "subpkg_b/requirements.txt"
  ```

In `local` / `subprocess` mode there is no remote venv build — you manage the
venv yourself — but these fields still drive the requirements hash and the
preflight error message that references `venv_setup_command`.

### Auto-commit Behavior

When `auto_commit: true`:
- Hyperdrive checks for uncommitted changes before submission
- If found, automatically creates a commit with descriptive message
- Pushes to remote repository
- Pulls latest code on cluster

When `auto_commit: false`:
- Hyperdrive will error if uncommitted changes exist
- You must manually commit and push before submission

### Exclude Patterns

Patterns use glob syntax:
- `*.pyc` - All .pyc files
- `__pycache__/` - All __pycache__ directories
- `output/` - output directory
- `models/**/*.pth` - All .pth files in models subdirectories

## Results Configuration

```yaml
results:
  auto_fetch: true                    # Auto-fetch results on job completion
  fetch_patterns:                     # Patterns to fetch from cluster
    - "checkpoints/"
    - "logs/"
    - "output/"
    - "*.log"
  local_results_dir: "cluster_results"  # Local directory for results
  compress_before_transfer: true      # Compress before download
```

### Fetch Patterns

Control what gets downloaded from cluster:

```yaml
results:
  fetch_patterns:
    - "checkpoints/"          # All checkpoints
    - "logs/"                 # All logs
    - "output/"               # All outputs
    - "*.log"                 # SLURM log files
    - "videos/*.mp4"          # Only MP4 videos
    - "tensorboard_logs/"     # TensorBoard logs
    - "*.json"                # All JSON files
```

### Compression

For large result sets, enable compression:

```yaml
results:
  compress_before_transfer: true  # Faster for many small files
  compress_before_transfer: false # Better for large binary files
```

## Monitoring Configuration

```yaml
monitor:
  poll_interval: 30           # Status poll interval (seconds)
  log_tail_lines: 50          # Number of log lines to display
  enable_notifications: false # Desktop notifications (requires setup)
  max_poll_duration: 86400    # Max monitoring duration (24 hours)
```

### Poll Interval

Balance between responsiveness and cluster load:

```yaml
monitor:
  poll_interval: 10   # Very responsive (10 seconds)
  poll_interval: 30   # Default (30 seconds)
  poll_interval: 60   # Light on cluster (1 minute)
  poll_interval: 300  # Very light (5 minutes)
```

### Log Display

Configure log viewing:

```yaml
monitor:
  log_tail_lines: 20   # Brief logs
  log_tail_lines: 50   # Default
  log_tail_lines: 200  # Detailed logs
```

## Multiple Cluster Configurations

Create separate configuration files for different clusters:

**`configs/hpc_cluster.yaml`:**
```yaml
cluster:
  hostname: "hpc.university.edu"
  username: "user123"
  base_dir: "~/your-project"

slurm:
  partition: "gpu_a100"
```

**`configs/lab_cluster.yaml`:**
```yaml
cluster:
  hostname: "gpu-cluster.lab.edu"
  username: "researcher"
  base_dir: "/scratch/your-project"

slurm:
  partition: "gpu"
```

Use with:
```bash
hyperdrive run experiments/train.yaml --cluster hpc_cluster
hyperdrive run experiments/train.yaml --cluster lab_cluster
```

## Resource Overrides

Resources are specified per-experiment in the experiment YAML and can
be overridden from the CLI:

```bash
# Override GPU count and time limit
hyperdrive run experiments/train.yaml --gpus 2 --time 8:00:00
```

See the [experiment YAML schema](experiments.md) for the full resource schema.

## Environment-Specific Configuration

Use different cluster configs for different environments:

```bash
hyperdrive run experiments/my_experiment.yaml --cluster dev_cluster
hyperdrive run experiments/my_experiment.yaml --cluster prod_cluster
```

Or in Python:

```python
import os
from hyperdrive import ClusterManager

config_name = os.environ.get("HYPERDRIVE_CONFIG", "default")
manager = ClusterManager.from_config(config_name)
```

## Configuration Validation

Hyperdrive validates configuration on load:

```python
from hyperdrive import ClusterConfig
from pathlib import Path

try:
    config = ClusterConfig.from_yaml(Path("configs/my_cluster.yaml"))
    print("Configuration valid!")
except ValueError as e:
    print(f"Invalid configuration: {e}")
```

## Complete Example Configuration

**`configs/production.yaml`:**
```yaml
# Production cluster configuration
cluster:
  hostname: "login.hpc.university.edu"
  username: "${USER}"
  port: 22
  key_file: "~/.ssh/id_rsa_hpc"
  base_dir: "~/projects/your-project"
  remote_branch: "main"

slurm:
  partition: "gpu_a100"
  default_nodes: 2
  default_ntasks: 2
  default_ntasks_per_node: 1
  default_cpus_per_task: 16
  default_gpus_per_node: 4
  default_time_limit: "48:00:00"
  default_mem_per_node: "256GB"
  account: "research_ai"
  qos: "high_priority"
  constraint: "infiniband"

sync:
  auto_commit: true
  auto_update_venv: true
  commit_message_prefix: "[cluster-prod]"
  venv_setup_command: "make venv"
  requirements_files:
    - "requirements.txt"
  exclude_patterns:
    - "*.pyc"
    - "__pycache__"
    - "venv/"
    - "output/"
    - "logs/"
    - "*.log"
    - ".git/"
    - "models/"
    - "checkpoints/"
    - "cluster_results/"
    - ".pytest_cache/"
    - "*.egg-info/"

results:
  auto_fetch: true
  fetch_patterns:
    - "checkpoints/"
    - "logs/"
    - "output/"
    - "tensorboard_logs/"
    - "*.log"
    - "*.json"
    - "videos/*.mp4"
  local_results_dir: "production_results"
  compress_before_transfer: true

monitor:
  poll_interval: 60
  log_tail_lines: 100
  enable_notifications: false
  max_poll_duration: 172800  # 48 hours
```

## Tips and Best Practices

### 1. Start from a Shipped Template, Outside the Repository

Copy the template into a private config directory rather than into this tree:

```bash
mkdir -p ~/.hyperdrive/configs
cp hyperdrive/configs/default.yaml ~/.hyperdrive/configs/my_cluster.yaml
export HYPERDRIVE_CONFIG_DIR=~/.hyperdrive/configs
# Edit my_cluster.yaml with your settings
```

### 2. Keep Connection Details in `~/.ssh/config`

Point `hostname` at a Host alias; the user, key, port, and ProxyJump then come
from your SSH config instead of the YAML:

```yaml
cluster:
  hostname: "mycluster"
```

### 3. Test Configuration

Verify your configuration before submitting jobs:

```bash
hyperdrive config -c my_cluster
```

### 4. Keep Site Profiles Out of This Repository

A real profile names hosts, partitions, and paths, so it belongs in
`$HYPERDRIVE_CONFIG_DIR`, not under `hyperdrive/configs/`. Version that
directory separately if you want history for it.

### 5. Document Custom Settings

Add comments to your configuration:

```yaml
slurm:
  partition: "gpu_a100"  # A100 GPUs, highest priority
  account: "proj_12345"  # Research project account
```

### 6. Create Profiles for Common Use Cases

Maintain separate profiles for different scenarios:

- `configs/debug.yaml` - Quick testing
- `configs/development.yaml` - Development work
- `configs/production.yaml` - Production training

### 7. Share Configurations

Share cluster configurations with your team:

```bash
# In your team's shared repository
hyperdrive/
  configs/
    team_cluster.yaml
    README_SETUP.md  # Setup instructions
```

## See Also

- [Workflow Guide](workflow.md) - Complete workflow documentation
- [Troubleshooting](troubleshooting.md) - Common issues and solutions
- [README](../README.md) - Hyperdrive overview
