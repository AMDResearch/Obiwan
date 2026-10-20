# Cluster Config Reference

The authoritative field-by-field reference for Hyperdrive **cluster config**
YAML files (the things you select with `-c <name>` or `cluster:` in an
experiment). Ground truth is the dataclasses in
[../hyperdrive/config.py](../hyperdrive/config.py); this doc mirrors them.

For the shipped example profiles and how to add a cluster, see the
[cluster registry](clusters.md). For the end-to-end submit workflow see
[workflow.md](workflow.md); for credentials/sync prose see
[configuration.md](configuration.md).

- [Modes](#modes)
- [Composition (`extends:`)](#composition-extends)
- [Layering: machine profiles + project overlays](#layering)
- [Mode profiles (copy/paste skeletons)](#mode-profiles)
- [Field dictionary](#field-dictionary)
- [Which fields apply per mode](#which-fields-apply-per-mode)
- [Machine vs project classification](#machine-vs-project-classification)

## Modes

`cluster.mode` selects the transport + executor:

- **`ssh`** - submit to a remote SLURM cluster over SSH from your laptop/workstation. Hyperdrive resolves the host via `~/.ssh/config`, syncs code (git or rsync), and runs `sbatch` remotely.
- **`local`** - direct `sbatch` from an HPC head node (shared filesystem, no SSH). `hostname` is ignored.
- **`subprocess`** - detached local bash process on *this* machine, no SLURM (laptop/workstation). Tracks a launcher PID + `exit_code.txt`.

## Composition (`extends:`)

A cluster config may set a top-level **`extends:`** key (a base name or an
ordered list) to inherit from other configs. Resolution is a **per-key deep
merge** of the raw YAML:

- Bases are merged in listed order (a later base wins over an earlier one).
- The current file's own keys are merged last (they win over all bases).
- Nested dicts merge key-by-key; lists and scalars are replaced wholesale.
- Base names resolve through the same search path as `-c` (see
  [`config_search_dirs`](../hyperdrive/config.py)): `$HYPERDRIVE_CONFIG_DIR`,
  repo-local `./config` and `./configs`, then the package `configs/`. A name may
  include a subdir, e.g. `clusters/example_slurm_gpu` or `projects/example_project`.
- Cycles raise `ValueError`; a missing base raises `FileNotFoundError`. Diamonds
  (two configs extending a common base) are allowed.

This is **not Hydra**: no OmegaConf, no `defaults:` grammar, no `${...}`
interpolation. It is a plain dict deep-merge, which keeps hyperdrive
dependency-free and leaves `~`/`${VAR}` in values to expand on the *target*, not
at load time.

```yaml
# remote_example.yaml
extends: [clusters/example_slurm_gpu, projects/example_project]
cluster:
  mode: "ssh"
```

## Layering

The repo splits cluster configs into three reusable layers so a machine is
defined once and any project can reuse it:

```
configs/
  clusters/<machine>.yaml   # machine facts (hostname, slurm.*, model_stage/python_init quirks)
  projects/<project>.yaml   # project facts (base_dir, sync.*, results.*)
  <combo>.yaml              # extends: [clusters/<machine>, projects/<project>] + mode/base_dir
```

Machine profiles and project overlays live in subdirs, so they do not appear in
`hyperdrive list`/resolver hints (only the runnable top-level combos do). They
are still selectable by name (`-c clusters/example_slurm_gpu`) but are partial on their own.

## Mode profiles

Minimal + common fields per mode. Every field is optional unless noted; defaults
come from `config.py`.

### ssh (remote cluster)

```yaml
cluster:
  mode: "ssh"
  hostname: "example"        # REQUIRED (may be a ~/.ssh/config alias)
  use_ssh_config: true       # resolve hostname/user/key/ProxyJump from ~/.ssh/config
  base_dir: "/home/you/proj" # REQUIRED; absolute, or ~/... (resolved on the cluster)
  remote_branch: "dev"
  # port / key_file / password / proxy_jump: usually inherited from ~/.ssh/config
slurm:
  partition: "gpu"
  default_cpus_per_task: 8
  default_gpus_per_node: null
  default_time_limit: "4:00:00"
sync:
  strategy: "git"            # or "rsync"
  auto_update_venv: false
  requirements_files: ["requirements.txt"]
```

### local (headnode sbatch)

```yaml
cluster:
  mode: "local"
  base_dir: "."              # cwd at submit (shared FS), or an absolute path
slurm:
  partition: "gpu"
  default_time_limit: "4:00:00"
```

### subprocess (laptop, no SLURM)

```yaml
cluster:
  mode: "subprocess"
  base_dir: "."              # your project repo root on THIS machine
subprocess:
  venv_relative_path: "venv"
  inherit_env: true
  env: {}
```

## Field dictionary

Types/defaults are from `config.py`. "Modes" = where the field is meaningful.

### `cluster` (ClusterConnectionConfig)

| Field | Type | Default | Modes | Meaning / gotchas |
|---|---|---|---|---|
| `mode` | str | `ssh` | all | `ssh` \| `local` \| `subprocess`. |
| `hostname` | str | `None` | ssh | Real host or a `~/.ssh/config` Host alias. Required for ssh. Ignored for local/subprocess. |
| `username` | str | `$USER` | ssh | Explicit value wins over ssh-config `User`; otherwise ssh-config fills it. |
| `port` | int | `22` | ssh | Non-default wins over ssh-config `Port`. |
| `key_file` | str | `None` | ssh | Explicit key wins over ssh-config `IdentityFile`. |
| `password` | str | `None` | ssh | Discouraged; use keys. |
| `base_dir` | str | `.` | all | Repo root. ssh: path on the cluster, absolute or starting with `~/` or `$HOME/`; hyperdrive resolves that prefix against the remote home directory before submitting, since SLURM's `--output` would take it literally. local: shared-FS path or `.`. subprocess: this machine's repo root. |
| `remote_branch` | str | `dev` | ssh (git) | Branch synced/pulled. Falls back to the checked-out branch. |
| `use_ssh_config` | bool | `true` | ssh | Resolve hostname/user/port/key/ProxyJump and the host-key settings (`StrictHostKeyChecking`, `UserKnownHostsFile`) from `~/.ssh/config`. Host keys are verified either way. |
| `proxy_jump` | str | `None` | ssh | Explicit jump host (`[user@]host[:port]`); overrides ssh-config `ProxyJump`. |

### `slurm` (SlurmConfig) - ssh + local

| Field | Type | Default | Meaning / gotchas |
|---|---|---|---|
| `partition` | str | `gpu` | SLURM partition. |
| `default_nodes` | int | `1` | `#SBATCH --nodes`. |
| `default_ntasks` | int | `1` | `#SBATCH --ntasks`. |
| `default_ntasks_per_node` | int | `1` | `#SBATCH --ntasks-per-node`. |
| `default_cpus_per_task` | int | `1` | `#SBATCH --cpus-per-task`. |
| `default_gpus_per_node` | int\|null | `null` | Adds `--gpus-per-node` when set. Leave `null` to avoid a GRES-syntax mismatch on whole-node/`--gres` partitions. |
| `default_time_limit` | str | `24:00:00` | `#SBATCH --time`. |
| `default_mem_per_node` | str\|null | `null` | `#SBATCH --mem` when set. |
| `account` / `qos` / `constraint` | str\|null | `null` | Emitted only when set. |

### `sync` (SyncConfig) - ssh (git/rsync); hashes only in local/subprocess

| Field | Type | Default | Meaning / gotchas |
|---|---|---|---|
| `strategy` | str | `git` | `git` (commit/push/pull; needs a clone + git remote on the cluster) or `rsync` (push the working tree over ssh; no git remote; can launch uncommitted code). |
| `auto_commit` | bool | `true` | git strategy: auto-commit before submit; if false and dirty, errors. |
| `auto_update_venv` | bool | `true` | ssh: rebuild the cluster venv when `requirements_files` hash changes. Set `false` to never trigger a (slow) remote build from a laptop. |
| `commit_message_prefix` | str | `[hyperdrive]` | Prefix for auto-commits. |
| `venv_setup_command` | str | `make venv` | Command run on the cluster to build the venv. |
| `requirements_files` | list[str] | `["requirements.txt"]` | Manifests hashed to detect venv staleness; list every manifest in a monorepo. |
| `exclude_patterns` | list[str] | see config.py | Excluded from sync (git ignore-ish / rsync `--exclude`). |

### `results` (ResultsConfig)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `auto_fetch` | bool | `true` | Offer to fetch on completion when monitoring. |
| `fetch_patterns` | list[str] | `checkpoints/,logs/,output/,*.log` | Patterns pulled by `hyperdrive fetch`. |
| `local_results_dir` | str | `cluster_results` | Local dir for fetched results. |
| `compress_before_transfer` | bool | `true` | Compress during transfer. |

### `monitor` (MonitorConfig)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `poll_interval` | int | `30` | Status poll seconds. |
| `log_tail_lines` | int | `50` | Lines shown by `logs`. |
| `enable_notifications` | bool | `false` | Desktop notifications. |
| `max_poll_duration` | int | `86400` | Max monitor seconds. |

### `subprocess` (SubprocessConfig) - subprocess only

| Field | Type | Default | Meaning |
|---|---|---|---|
| `venv_relative_path` | str | `venv` | venv under `base_dir` to activate. |
| `inherit_env` | bool | `true` | Pass `os.environ` to the child. |
| `env` | dict | `{}` | Extra exports for the task process. |

### `model_stage` (ModelStageConfig) - ssh + local, opt-in

| Field | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `false` | Stage models to node-local scratch before the job. Inert when false. |
| `source` | str | `models` | Source dir under `base_dir`. |
| `scratch_base` | str | `/scratch/${USER}/hyperdrive` | Node-local root (`${USER}` expands in the job shell). |
| `paths` | list[str] | `[]` | Subdirs under `source/` to stage. |
| `rsync_args` | str | `-a --info=stats1 --exclude .cache/` | rsync flags for staging. |

### `python_init` (PythonInitConfig) - ssh + local, opt-in

| Field | Type | Default | Meaning |
|---|---|---|---|
| `pythonpath_prepend` | list[str] | `[]` | Dirs (relative to `base_dir`) prepended to `PYTHONPATH` so their `sitecustomize.py` auto-imports at interpreter startup, for site-specific workarounds that must run before the first import. |

## Which fields apply per mode

- **ssh**: `cluster.*` (all), `slurm.*`, `sync.*`, `results.*`, `monitor.*`, optional `model_stage`/`python_init`.
- **local**: `cluster.mode/base_dir`, `slurm.*`, `results.*`, `monitor.*`, optional `model_stage`/`python_init`. (`hostname`/ssh/`sync.*` transfer knobs are unused; `sync.requirements_files` still feeds the hash/preflight.)
- **subprocess**: `cluster.mode/base_dir`, `subprocess.*`, `results.*`, `monitor.*`, and `slurm.default_gpus_per_node` (maps to `CUDA_VISIBLE_DEVICES`). No SLURM/ssh fields.

## Machine vs project classification

Used by the [layering](#layering). When adding a cluster or a project, put each
field in the right layer:

- **Machine profile** (`clusters/<machine>.yaml`, project-agnostic):
  `cluster.hostname/port/use_ssh_config/proxy_jump/key_file`, `slurm.*`, and
  machine-quirk `model_stage`/`python_init` (scratch staging, startup hooks).
- **Project overlay** (`projects/<project>.yaml`): `cluster.base_dir`,
  `cluster.remote_branch`, `sync.*`, `results.*`, `monitor.*`, and
  project-specific `model_stage.paths` (override on top of the machine profile).
- **Combo** (`<combo>.yaml`): `cluster.mode` and any `base_dir` override
  (e.g. `.` for local, or an absolute path when a site's home root differs).
