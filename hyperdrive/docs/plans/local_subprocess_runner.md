# Local subprocess runner — implementation plan

This document ties the Cursor / design plan to the canonical roadmap.

## Implementation (v1)

- **`cluster.mode: subprocess`** — [`ClusterManager`](../../hyperdrive/manager.py) branches in
  `submit_experiment` to `_submit_subprocess`: writes `run_launcher.sh`, `Popen(..., start_new_session=True)`,
  stores `metadata.execution` / `launcher_pid`.
- **`ClusterJob`** — [`_update_subprocess_status`](../../hyperdrive/job.py) reads `exit_code.txt` and PID liveness;
  `get_logs` uses `run.stdout.log` / `run.stderr.log`; `cancel` uses `os.killpg(..., SIGTERM)`.
- **Config** — [`SubprocessConfig`](../../hyperdrive/config.py), example [`local_workstation.yaml`](../../configs/local_workstation.yaml).

## Follow-ups and out-of-scope (v1)

Deferred work is documented in **[../roadmap.md](../roadmap.md)** — **“Follow-ups (deferred after subprocess runner v1)”** under **§1**.

Post-v1 follow-ups stay in the roadmap table (e.g. `--foreground`, Windows, remote non-SLURM).
