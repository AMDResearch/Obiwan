# Experiment YAML Schema

This is the **canonical, project-agnostic reference** for the experiment
YAML files that Hyperdrive submits with `hyperdrive run <experiment.yaml>`.
Every other Hyperdrive doc links here instead of duplicating the schema.

An experiment YAML is a self-contained description of **what to run**, **which
cluster to run it on**, and **what resources to request**. It does not contain
any cluster credentials — those live in the cluster config (see
[configuration.md](configuration.md)).

## Minimal example

```yaml
experiment:
  name: "my-training-run"
  description: "What this experiment does"
  tags: [training, baseline]

task:
  script: "train.py"                # Python script to run (relative to repo root)
  config_name: "train"              # Hydra --config-name (optional but recommended)
  overrides:                        # Hydra CLI overrides (list of strings)
    - "lr=0.001"
    - "epochs=50"

cluster: local                      # Name of a hyperdrive/configs/<name>.yaml file

resources:                          # Optional SLURM resource overrides
  time_limit: "1:00:00"
  cpus_per_task: 8
  nodes: 1
  partition: "gpu"
  mem_per_node: "64GB"
  # gpus_per_node: omitted by default — see "GPU / GRES" below.
```

## Sections

### `experiment`

| Field | Required | Description |
|---|---|---|
| `name` | Yes | Human-readable experiment name. Appears in run IDs and `hyperdrive experiments`. |
| `description` | No | Short description of the experiment's purpose. |
| `tags` | No | List of tags for categorisation (e.g. `[training, baseline]`). |

### `task`

| Field | Required | Description |
|---|---|---|
| `script` | Yes | Python script path relative to the repository root. |
| `config_name` | No | Hydra `--config-name` override. Always include it for self-documentation. |
| `overrides` | No | List of Hydra CLI overrides as strings (e.g. `"lr=0.001"`). |

### `cluster`

A single string: the **name** of a cluster config file in
`hyperdrive/configs/` (without the `.yaml` extension). Override at submit time
with `--cluster / -c`.

**Optional.** If omitted, the cluster is resolved at submit time from
`--cluster/-c`, then `HYPERDRIVE_DEFAULT_CLUSTER`, then `default_cluster:` in
`~/.hyperdrive/config.yaml` (same precedence as the post-submit commands). This
lets a reusable experiment YAML stay cluster-agnostic.

### `resources` (optional SLURM overrides)

| Field | Description |
|---|---|
| `gpus_per_node` | GPUs per node (overrides the cluster default). See the GPU caveat below. |
| `time_limit` | SLURM time limit, e.g. `"4:00:00"`. |
| `cpus_per_task` | CPUs per task. |
| `nodes` | Number of SLURM nodes. |
| `partition` | SLURM partition name. |
| `mem_per_node` | Memory per node, e.g. `"64GB"`. |

## Override precedence

When the same Hydra key is set in multiple places, the **highest** wins
(lowest → highest):

1. `task.overrides` from the experiment YAML.
2. Hyperdrive's auto-injected `output_dir=<runs/<id>/output>`.
3. `-o key=value` flags from the CLI.

Duplicate bare `key=value` overrides collapse last-wins inside the rendered
command, so the final `python <script> ...` line stays unambiguous. Hydra
operator overrides (`+key=...`, `++key=...`, `~key`) are passed through
unchanged because they have distinct add/force/delete semantics.

SLURM resources follow the same idea: cluster-config defaults (lowest) →
experiment `resources:` block → CLI flags such as `--gpus` / `--time` (highest).

## GPU / GRES caveat (site-specific)

Setting `resources.gpus_per_node` — or passing `--gpus` — adds
`#SBATCH --gpus-per-node=…` to the batch script. If that does not match how
your partition expects GPU requests (some sites use `--gres=gpu:N` or enforce
whole-node allocation), **SLURM will reject the job** with a GRES / resource
error.

It is therefore safest to **omit `gpus_per_node` in the experiment YAML** and
let the job inherit `slurm.default_gpus_per_node` from the cluster config
(which can be `null` for CPU-only or whole-node partitions). Request GPUs
explicitly only when you know the correct syntax for your partition (check the
cluster YAML, SLURM docs, or your site admin).

## Output layout

When you run an experiment, all artifacts are written under `runs/<run_id>/`:

```
runs/20260319_143022_my-training-run_a1b2c3d4/
  experiment.yaml       # Frozen snapshot of the experiment config
  job.slurm             # Generated SLURM script (or run_launcher.sh in subprocess mode)
  submission.log        # Submission metadata (commit, branch, cluster)
  slurm-12345.out       # SLURM stdout  (run.stdout.log in subprocess mode)
  slurm-12345.err       # SLURM stderr  (run.stderr.log in subprocess mode)
  output/               # Task outputs (Hydra output_dir points here)
```

The `run_id` is `<timestamp>_<experiment-name>_<short-uuid>` and is what you
pass to `status`, `monitor`, `logs`, `fetch`, and `cancel`.

## Creating a new experiment

1. Copy an existing YAML (or the minimal example above).
2. Update `experiment.name`, `task.script`, `task.config_name`, and
   `task.overrides`.
3. Set `cluster` to the appropriate cluster config name.
4. Optionally adjust the `resources` block.
5. Preview before submitting: `hyperdrive run <experiment.yaml> --dry-run`.

## See also

- [workflow.md](workflow.md) — end-to-end submit / monitor / fetch workflow.
- [configuration.md](configuration.md) — cluster config (credentials, SLURM, sync) reference.
- [tutorial/README.md](tutorial/README.md) — hands-on hello-world walkthrough.
