---
name: run-regression-gate
description: Submit a regression gate to a SLURM cluster with hyperdrive and interpret the result. Use when asked to run a gate, validate a change on real hardware, or check whether a pipeline still works end to end after a refactor.
---

# Running a regression gate

A gate is a bundled experiment whose pass criteria are defined in advance. The
suite exists so that a refactor of the shared components — `holocron`, the
pipelines, the solvers, the diffusion-forcing primitives — cannot silently break
end-to-end generation.

Gates need real checkpoints and a GPU large enough for the variant under test.
Nothing here runs in CI; CI covers the CPU suite only.

## Before you submit

You need a cluster profile. The bundled experiment files deliberately do not
name one, because a site binding in a tracked file makes every experiment
unusable elsewhere. Set your default once:

```bash
export HYPERDRIVE_DEFAULT_CLUSTER=my_cluster
# or add `default_cluster: my_cluster` to ~/.hyperdrive/config.yaml
```

Resolution order is `-c/--cluster`, then the job's recorded binding, then the
environment variable, then the user config. There is no silent fallback: if
none resolve, submission fails and lists the profiles it can see.

To describe a new site, copy
`hyperdrive/configs/clusters/example_slurm_gpu.yaml` and
`hyperdrive/configs/projects/example_project.yaml`, then compose them in a combo
file with `extends:`. Confirm the result before submitting anything real:

```bash
hyperdrive doctor <combo>     # ssh, sbatch, base_dir, venv, git
```

Also confirm the checkpoints are present, or the job will spend its first
minutes downloading them:

```bash
python scripts/download_wan_models.py
```

## The gates

Inference gates for the base pipelines:

| Experiment | Exercises | Passes when |
|---|---|---|
| `experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml` | WAN2.1 T2V-1.3B end to end, 832x480, 81 frames, 50 steps | exit 0 and an MP4 in `runs/<id>/output/` |
| `experiments/kenobi/kenobi_wan22_ti2v_5b.yaml` | WAN2.2 TI2V-5B image-to-video, 1280x704, 121 frames, 50 steps | exit 0 and an MP4 in `runs/<id>/output/` |

Diffusion-forcing gates, one suite per WAN family. Run the suite matching the
code you touched; run both if you changed a shared primitive:

| Gate | Experiment | Exercises | Passes when |
|---|---|---|---|
| Latent parity | `yoda_wan21_parity_formal.yaml`, `yoda_wan22_parity_smoke.yaml` | The DF pipeline against the reference pipeline at column-uniform settings | exit 0 and `output/parity_diff.json` reports `allclose_at_atol=true` |
| Full sequence | `yoda_wan21_full_sequence.yaml`, `yoda_wan22_full_sequence.yaml` | Production-quality non-streaming generation | exit 0, MP4 written, visually coherent |
| Single-window AR | `yoda_wan21_single_window_ar.yaml`, `yoda_wan22_single_window_ar.yaml` | The pyramid schedule (`stagger=1.0`) | exit 0, MP4 written |
| Streaming | `yoda_wan21_streaming.yaml`, `yoda_wan22_streaming.yaml` | Sliding-window multi-window generation | exit 0, MP4 written, no discontinuity at window boundaries |

A parity gate that fails on tolerance while the visual gate passes is a drift
report, not necessarily a regression. Read
[`docs/design/wan21_parity_drift_analysis.md`](../../../docs/design/wan21_parity_drift_analysis.md)
before treating it as a bug: some residual is expected and its cause is known.

## Submitting

```bash
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml --dry-run   # inspect first
hyperdrive run experiments/kenobi/kenobi_wan21_t2v_1_3b.yaml
```

Capture the run ID and job ID from stdout, then report them. Do not block on
the job: gates take minutes to hours. Offer these follow-ups rather than
polling:

```bash
hyperdrive monitor <run_id>     # live tail
hyperdrive logs <run_id>        # stdout / stderr
hyperdrive status <run_id>      # queue and exit state
cat runs/<run_id>/exit_code.txt
```

For a parity gate, the verdict is in the JSON:

```bash
jq '.allclose_at_atol, .max_abs_diff' runs/<run_id>/output/parity_diff.json
```

## Rules

- Submit the experiment as written. Do not add Hydra overrides unless asked;
  the file's values are the gate definition, and changing them changes what
  the gate means.
- Do not edit the experiment YAML to make a gate pass.
- Do not delete previous `runs/` artifacts; they are the evidence trail.
- On failure, read `runs/<run_id>/slurm-*.out` and `.err` first. A one-off
  segfault during model load is usually a bad node — resubmit once before
  concluding it is a code regression. A failure that reproduces is a bug.
- Visual gates need eyes. "Exit 0 with an MP4" is necessary but not
  sufficient: a collapsed video still exits 0. See the
  [diffusion-forcing-validation](../diffusion-forcing-validation/) skill for
  what collapse looks like and which metrics mislead.
