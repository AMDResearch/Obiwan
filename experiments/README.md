# Experiments

This directory contains reusable experiment configs for Hyperdrive.
Each YAML file defines a complete experiment: what to run, which Hydra
config to use, and what cluster resources to request.

Layouts:

```
experiments/
  kenobi/   # main.py inference (WAN2.1 + WAN2.2 Kenobi pipelines)
  yoda/     # yoda/scripts/* training and diffusion-forcing inference
  README.md
```

**New to Hyperdrive?** Start with the **[hello world tutorial](../hyperdrive/docs/tutorial/README.md)** (minimal script + SLURM dry run and submit).

## Quick Start

```bash
# Kenobi inference
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml
hyperdrive run experiments/kenobi/kenobi_wan21_i2v_14b.yaml
hyperdrive run experiments/kenobi/kenobi_wan22_ti2v_5b.yaml

# Yoda training / inference
hyperdrive run experiments/yoda/yoda_proof_training.yaml
hyperdrive run experiments/yoda/yoda_wan22_single_window_ar.yaml

# Pick the cluster explicitly for one run
hyperdrive run experiments/yoda/yoda_proof_training.yaml --cluster my_cluster -p my_partition

# Override parameters from the command line
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml -o 'prompt="Ocean waves"' -o seed=123

# Preview without submitting
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_14b.yaml --dry-run

# List all available experiments (recursive)
hyperdrive experiments
```

## Experiment YAML Schema

> **Canonical schema reference:** the project-agnostic experiment-YAML schema now lives in-package at [`../hyperdrive/docs/experiments.md`](../hyperdrive/docs/experiments.md). The obiwan-specific examples below stay here for convenience.

```yaml
experiment:
  name: "human-readable-name"           # Required. Used in run IDs and listings.
  description: "What this experiment does"
  tags: [inference, kenobi]             # For filtering and organisation.

task:
  script: "main.py"                     # Python script to run (relative to repo root).
  config_name: "config_t2v_1.3b"        # Hydra --config-name (always explicit).
  overrides:                            # Hydra CLI overrides (list of strings).
    - 'prompt="A beautiful sunset"'
    - "sampling_steps=50"

# No `cluster:` key — see "Choosing a cluster" below.

resources:                              # Optional SLURM resource overrides.
  time_limit: "1:00:00"
  cpus_per_task: 32
  nodes: 1
  partition: "mi300x"
  mem_per_node: "64GB"
  # gpus_per_node: omitted in bundled examples — see “GPU / GRES” below.
```

### Choosing a cluster

**Bundled experiments do not pin a cluster.** `cluster:` is optional, and
hyperdrive resolves the target at submit time in this order:

1. `--cluster/-c` on the command line
2. the cluster this job was previously bound to (for `status`/`logs`/`fetch`)
3. `HYPERDRIVE_DEFAULT_CLUSTER` in the environment
4. `default_cluster:` in `~/.hyperdrive/config.yaml`

There is no silent fallback: if none of these resolve, submission fails with a
list of the available profiles. Set your default once and every experiment in
this directory targets it:

```bash
export HYPERDRIVE_DEFAULT_CLUSTER=my_cluster
```

Keeping the site binding out of the YAML means the same experiment file works
unchanged across clusters and does not have to be edited when a cluster is
retired or replaced.

### GPU / GRES (site-specific)

`resources.partition` **is** kept in the bundled YAMLs, because it expresses a
hardware requirement rather than a site binding — the 14B and TI2V-5B jobs need
large-HBM nodes. Adjust it to whatever your site calls that partition.

Setting `resources.gpus_per_node` in an experiment—or passing `--gpus`—adds
`#SBATCH --gpus-per-node=…` to the batch script. If that does not match how
GRES or the partition expects GPU requests, **SLURM will reject the job** with a
GRES / resource error.

**Bundled YAMLs under `experiments/` intentionally omit `gpus_per_node`** so jobs
inherit `slurm.default_gpus_per_node` from the cluster config (often `null`),
avoiding incorrect GPU directives. Request GPUs only when you know the correct
syntax for your partition (cluster YAML, SLURM docs, or site admin).

### Fields

| Section | Field | Required | Description |
|---|---|---|---|
| `experiment` | `name` | Yes | Human-readable experiment name. Appears in run IDs and `hyperdrive experiments`. |
| | `description` | No | Short description of the experiment's purpose. |
| | `tags` | No | List of tags for categorisation (e.g. `[training, yoda]`). |
| `task` | `script` | Yes | Python script path relative to the repository root. |
| | `config_name` | No | Hydra `--config-name` override. Always include for self-documentation. |
| | `overrides` | No | List of Hydra CLI overrides as strings. |
| `cluster` | | No | Name of a cluster config in `hyperdrive/configs/` (without `.yaml`). Omitted in all bundled experiments; resolved at submit time (see "Choosing a cluster"). |
| `resources` | `gpus_per_node` | No | GPUs per node (overrides cluster default). |
| | `time_limit` | No | SLURM time limit, e.g. `"4:00:00"`. |
| | `cpus_per_task` | No | CPUs per task. |
| | `nodes` | No | Number of SLURM nodes. |
| | `partition` | No | SLURM partition name. |
| | `mem_per_node` | No | Memory per node, e.g. `"64GB"`. |

## Available Experiments

### `experiments/kenobi/` (inference via `main.py`)

| File | Name | Description |
|---|---|---|
| `kenobi_wan21_t2v_1_3b.yaml` | kenobi-wan21-t2v-1_3b | WAN2.1 T2V-1.3B (`config_t2v_1.3b`) |
| `kenobi_wan21_t2v_14b.yaml` | kenobi-wan21-t2v-14b | WAN2.1 T2V-14B (`config_t2v_14b`, offload on mi300x) |
| `kenobi_wan21_i2v_14b.yaml` | kenobi-wan21-i2v-14b | WAN2.1 I2V-14B (`config_i2v_14b`) |
| `kenobi_wan22_ti2v_5b.yaml` | kenobi-wan22-ti2v-5b | WAN2.2 TI2V-5B unified text+image-to-video |

### `experiments/yoda/` (training / diffusion-forcing)

| File | Name | Description |
|---|---|---|
| `yoda_proof_training.yaml` | yoda-proof-run | WAN2.1 diffusion-forcing proof training |
| `yoda_wan21_parity_formal.yaml` | yoda-wan21-parity-formal | W21-parity-formal strict latent-parity gate vs kenobi WANT2V (atol=1e-4) |
| `yoda_wan21_full_sequence.yaml` | yoda-wan21-full-sequence | W21-G0-visual baseline Yoda WAN2.1 T2V end-to-end MP4 |
| `yoda_wan21_single_window_ar.yaml` | yoda-wan21-ar-single-window | W21-G1 WAN2.1 single-window autoregressive (pyramid) T2V |
| `yoda_wan21_streaming.yaml` | yoda-wan21-streaming | W21-G2 WAN2.1 streaming / sliding-window T2V |
| `yoda_wan22_parity_smoke.yaml` | yoda-wan22-parity-smoke | WAN2.2 parity smoke vs Kenobi `WanTI2V` |
| `yoda_wan22_single_window_ar.yaml` | yoda-wan22-ar-single-window | WAN2.2 single-window AR inference |
| `yoda_wan22_streaming.yaml` | yoda-wan22-streaming | WAN2.2 streaming inference |
| `yoda_wan22_full_sequence.yaml` | yoda-wan22-full-sequence | WAN2.2 full-sequence (column-uniform) inference |
| `yoda_wan22_lora_proof_training.yaml` | yoda-wan22-lora-proof | WAN2.2 LoRA fine-tuning proof run |

## Creating a New Experiment

1. Copy an existing YAML under `experiments/kenobi/` or `experiments/yoda/`.
2. Update `experiment.name`, `task.script`, `task.config_name`, and `task.overrides`.
3. Set `cluster` to the appropriate cluster config.
4. Optionally adjust `resources` for SLURM overrides.

## Output

When you run an experiment, all artifacts are written to `runs/<run_id>/`:

```
runs/20260319_143022_kenobi-wan21-t2v-14b_a1b2c3d4/
  experiment.yaml       # Frozen snapshot of the experiment config
  job.slurm             # Generated SLURM script
  submission.log        # Submission metadata (commit, branch, cluster)
  slurm-12345.out       # SLURM stdout
  slurm-12345.err       # SLURM stderr
  output/               # Task outputs (videos, checkpoints, metrics)
```

**Git:** Run directories are never tracked: their scripts and logs name site paths, partitions, and nodes. See [`runs/README.md`](../runs/README.md).
