---
name: running-experiments
description: Best practices for authoring, submitting, monitoring, and debugging Hyperdrive experiments on SLURM or a local workstation. Use when running large-scale experiments with hyperdrive, creating or editing experiment YAML files, configuring cluster/venv knobs, fetching results, or setting up a regression-gate suite.
---

# Running Experiments with Hyperdrive

Hyperdrive submits an **experiment YAML** (script + Hydra config + cluster +
resources) with `hyperdrive run`. This skill covers the day-to-day workflow.
Schema reference: `hyperdrive/docs/experiments.md`.

## Author vs override

- **New experiment YAML** — when the run is a distinct, reusable configuration
  (different script, config_name, or a meaningfully different setup) worth
  committing under `experiments/`.
- **CLI override (`-o key=value`)** — for one-off variations of an existing
  experiment (sweep a hyperparameter, change a prompt/seed). Don't fork a YAML
  for a throwaway tweak.

## Submit workflow

```
- [ ] 1. Dry-run to inspect the rendered script
- [ ] 2. Submit
- [ ] 3. Monitor to completion
- [ ] 4. Inspect outputs / fetch
```

```bash
hyperdrive run experiments/train.yaml --dry-run        # verify SBATCH lines, cd, venv, python cmd
hyperdrive run experiments/train.yaml                  # note the printed Run ID
hyperdrive monitor <run_id>                            # or add -m to the run command
```

Always dry-run after editing an experiment YAML or a cluster config — it
catches bad paths, wrong cluster, or unexpected resource directives before you
queue a job.

## Cluster + venv knobs per cluster

Each `hyperdrive/configs/<name>.yaml` sets the mode and the venv strategy:

```yaml
cluster: { mode: "ssh", hostname: "...", base_dir: "~/your-project" }
sync:
  venv_setup_command: "make venv"           # how to build the env on the cluster
  requirements_files: ["requirements.txt"]  # hashed → rebuild when changed
```

- **Monorepo**: list every dependency manifest in `requirements_files` so a
  change to any one triggers a rebuild.
- **Custom bootstrap**: set `venv_setup_command` (e.g. `"bash setup.sh"`,
  `"uv sync"`).
- `local` / `subprocess` modes don't build a remote venv — manage it yourself.

## New ssh cluster from a laptop

Drive remote SLURM clusters over SSH. In ssh mode `cluster.hostname` is resolved
through `~/.ssh/config` (aliases, per-host `User`/`IdentityFile`, `ProxyJump`),
so an ssh cluster YAML (`remote_<cluster>.yaml`) can reference a bare alias.

```bash
hyperdrive doctor  remote_mycluster     # preflight: ssh/sbatch/base_dir/venv/git
hyperdrive onboard remote_mycluster     # clone repo + build venv (idempotent)
hyperdrive run experiments/train.yaml -c remote_mycluster
```

Set `sync.strategy: rsync` in the cluster config for clusters without outbound
GitHub access, or to launch uncommitted code (pushes the working tree over ssh
instead of git commit/push/pull).

Cluster configs compose via `extends:` (machine profile `clusters/<m>.yaml` +
project overlay `projects/<p>.yaml` + combo). To add a cluster or reuse these
clusters from another repo, see `hyperdrive/docs/clusters.md` (registry +
runbook) and `hyperdrive/docs/cluster_config_reference.md` (field reference).

## Monitoring & results

```bash
hyperdrive status <run_id>          # one-shot status (cluster resolved from DB)
hyperdrive logs <run_id> --follow   # stream logs
hyperdrive fetch <run_id>           # pull results.fetch_patterns into cluster_results/
```

On a shared filesystem (`local` mode), outputs are already at
`runs/<run_id>/output/` — no fetch needed.

## Debugging a failed run

Read, in order:

1. `runs/<run_id>/submission.log` — commit, branch, cluster, sbatch command.
2. `runs/<run_id>/slurm-*.err` / `slurm-*.out` (or `run.stderr.log` /
   `run.stdout.log` in subprocess mode).
3. `runs/<run_id>/job.slurm` — the exact rendered script.

Common causes: wrong `cluster.base_dir`, missing venv (check
`sync.venv_setup_command`), or a GPU/GRES mismatch from setting
`resources.gpus_per_node` on a whole-node partition.

## Regression-gate pattern

For a project with critical end-to-end paths, keep a small suite of experiment
YAMLs under `experiments/` that exercise each path at production shape. Treat a
change to the runner or shared code as "done" only after the suite passes:

```bash
for exp in experiments/gate_*.yaml; do hyperdrive run "$exp"; done
# then: hyperdrive monitor <run_id>  for each → require exit 0 + expected output/*
```

A one-time node failure (e.g. a segfault during model load) can be a bad node —
resubmit once before treating it as a regression.
