# Hyperdrive Hello World Tutorial

This folder is a **minimal, self-contained** example of how a Hyperdrive
**experiment** is defined and submitted to SLURM.  It has no heavy
dependencies, GPUs are optional, and it completes in seconds.

## What you get

| File | Role |
|------|------|
| [`hello_world.py`](hello_world.py) | The **task**: a small Hydra script that prints greetings and writes `hello.txt` + `metrics.json` under `output_dir`. |
| [`config/hello.yaml`](config/hello.yaml) | The **Hydra config** loaded by `hello_world.py` (`config_name=hello`). |
| [`hello_experiment.yaml`](hello_experiment.yaml) | The **experiment**: tells Hyperdrive which script to run, which cluster config to use, and optional SLURM overrides. |

Together they mirror the real-world pattern:

1. **Experiment YAML** → `hyperdrive run …` → SLURM batch script → `python <script> --config-name=…` + overrides.
2. Hyperdrive injects **`output_dir=<run_dir>/output`** so all artifacts land under `runs/<run_id>/output/`.

## Prerequisites

1. **Repository root** — Run all commands from your **project** repo root.
2. **Virtual environment** — The SLURM template expects `venv/` at the repo root (`make venv` or your usual setup; configurable via `sync.venv_setup_command`).
3. **Cluster config** — This tutorial uses [`local`](../../configs/local.yaml) (`cluster: local` in the experiment), a generic headnode/local SLURM template whose `base_dir: "."` resolves to the current directory. To target a different machine, copy a config and point `cluster.base_dir` at **your** clone of the repo on the shared filesystem:

   ```yaml
   cluster:
     mode: "local"
     base_dir: "/path/to/your/project"
   ```

4. **SLURM** — `sbatch`, `sacct`, `scancel` in `PATH` (typical on an HPC login node).

## Step 1 — Run the task locally (no Hyperdrive, no SLURM)

Verify Hydra and paths:

```bash
cd /path/to/your/project
source venv/bin/activate

python hyperdrive/docs/tutorial/hello_world.py iterations=2 sleep_seconds=0
```

Expected: prints config, writes `output/tutorial/hello.txt` and `metrics.json` (default `output_dir` from `config/hello.yaml`).

## Step 2 — Preview the SLURM script (dry run)

This renders the batch script and **does not** submit a job:

```bash
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --dry-run
```

You should see a bash script with `#SBATCH` lines, `cd <base_dir>`, `source venv`, and the final `python hyperdrive/docs/tutorial/hello_world.py --config-name=hello …`.

## Step 3 — Submit to SLURM

```bash
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml
```

Hyperdrive will:

- Create a run directory: `runs/<timestamp>_<experiment-name>_<uuid>/`
- Save `experiment.yaml`, `job.slurm`, `submission.log` there
- Run `sbatch` on the cluster (or local head node in `local` mode)

Note the printed **Run ID** and **SLURM Job ID**.

## Step 4 — Monitor, logs, fetch

Replace `<run-id>` with your Run ID. Hyperdrive looks the cluster up
from the submission, so `-c` is not needed unless you want to override:

```bash
hyperdrive status <run-id>
hyperdrive monitor <run-id>
hyperdrive logs <run-id>
hyperdrive fetch <run-id>
```

On the shared filesystem, task outputs are already under:

```text
runs/<run-id>/output/
  hello.txt
  metrics.json
```

`fetch` copies patterns from `results.fetch_patterns` in the cluster config (e.g. `output/`, `*.log`) into `cluster_results/<run-id>/` by default.

## Local subprocess (no SLURM)

On a **workstation** without SLURM, use `cluster.mode: subprocess`. Copy
[`local_workstation.yaml`](../../configs/local_workstation.yaml), set `cluster.base_dir`
to your project repo root, then run the same tutorial with the subprocess cluster:

```bash
# Edit hyperdrive/configs/local_workstation.yaml — set base_dir

hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --cluster local_workstation --dry-run
```

Dry run shows the generated `run_launcher.sh` (not a `#SBATCH` script). Then:

```bash
hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --cluster local_workstation
```

Or use the packaged example [`hello_experiment_subprocess.yaml`](hello_experiment_subprocess.yaml)
(`cluster: local_workstation`).

Monitor with `-c local_workstation`; status shows **Launcher PID** instead of a SLURM job id.
Logs live in `runs/<run-id>/run.stdout.log` and `run.stderr.log`; completion writes `exit_code.txt`.

## End-to-end checklist

| Step | Command / check |
|------|------------------|
| Local script | `python hyperdrive/docs/tutorial/hello_world.py iterations=2 sleep_seconds=0` |
| Dry run | `hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --dry-run` |
| Submit | `hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml` |
| Status | `hyperdrive status <run-id>` → `COMPLETED` |
| Artifacts | `runs/<run-id>/output/hello.txt` and `metrics.json` exist |

## Customising

- **Change greeting / iterations** — Edit `overrides` in `hello_experiment.yaml`, or pass CLI overrides:

  ```bash
  hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml \
      -o 'greeting="Bonjour"' -o iterations=5
  ```

- **Different cluster** — Use another file under `hyperdrive/configs/`:

  ```bash
  hyperdrive run hyperdrive/docs/tutorial/hello_experiment.yaml --cluster my_cluster
  ```

  (Your experiment YAML’s `cluster:` field is overridden when you pass `--cluster`.)

- **More CPUs / time** — Edit `resources` in `hello_experiment.yaml` or use `--gpus`, `--time`, etc., as documented in the [experiment YAML schema](../experiments.md).

## Troubleshooting

| Issue | What to do |
|-------|------------|
| `Virtual environment not found` in SLURM log | Run `make venv` from repo root on the machine that runs the job. |
| `Failed to submit job` | Check `partition`, account, and that `sbatch` works: `sbatch --version`. |
| Wrong `base_dir` | Set `cluster.base_dir` in `local.yaml` (or your config) to the absolute path of this repo on the shared FS. |
| Job `FAILED` | Read `hyperdrive logs <run-id>` and `runs/<run-id>/slurm-*.out` / `slurm-*.err`. |

## See also

- [`experiments.md`](../experiments.md) — Full experiment YAML schema.
- [`workflow.md`](../workflow.md) — General Hyperdrive workflow.
- [`configuration.md`](../configuration.md) — Cluster YAML reference.
