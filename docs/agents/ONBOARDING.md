# Onboarding

Orientation for anyone — human or agent — picking this repository up for the
first time. [AGENTS.md](../../AGENTS.md) has the conventions; this explains the
shape of the thing.

## What it does

Four WAN video-generation variants behind one entry point, plus a
diffusion-forcing research layer and an experiment runner.

| Variant | Config | Resolution |
|---|---|---|
| WAN2.1 T2V-1.3B | `config_t2v_1.3b` (default) | 832x480 |
| WAN2.1 T2V-14B | `config_t2v_14b` | 1280x720 |
| WAN2.1 I2V-14B | `config_i2v_14b` | 1280x720, needs a conditioning image |
| WAN2.2 TI2V-5B | `config_ti2v_5b` | 1280x704, image optional |

```bash
python main.py --config-name=config_ti2v_5b frame_num=17 sampling_steps=10
```

Overrides are Hydra `key=value`, never `--flag`.

## The four packages

Reading them in this order makes the dependency direction obvious:

1. **`holocron`** — the library. Attention plugins, DiT blocks, 3D causal VAE
   modules, RoPE, flow-matching solvers, and the diffusion-forcing primitives.
   No application logic, no configs, no I/O.
2. **`kenobi`** — the pipelines. `WANT2V`, `WANI2V`, `WanTI2V`, each composing
   a DiT, a VAE, and a T5 text encoder from Hydra configs. Depends on holocron.
3. **`yoda`** — diffusion-forcing fine-tuning and inference on top of the same
   backbones: per-frame noise levels, history guidance, sliding-window
   streaming, LoRA training.
4. **`hyperdrive`** — the experiment runner. Project-agnostic; submits jobs to
   SLURM or runs them as a local subprocess.

Model code is grouped by family: `kenobi/models/wan21/` and
`kenobi/models/wan22/`, mirrored by `yoda/models/wan21/` and
`yoda/models/wan22/`.

## Setup

```bash
make venv          # ROCm / AMD GPUs; runs setenv.sh for the right PyTorch build
# make nv-venv     # NVIDIA or CPU-only
source venv/bin/activate
```

Both install the four packages in editable mode.

## Verifying your checkout

```bash
pytest tests/ kenobi/tests/ hyperdrive/tests/ -m "not integration"
```

CPU-only, no checkpoints, no network. This is what CI runs and it should pass
on a laptop. Tests marked `integration` need several gigabytes of RAM and are
deselected by default; tests needing real weights skip themselves when the
checkpoint is absent.

To generate actual video you need the weights, which are not in the repository:

```bash
python scripts/download_wan_models.py     # all four variants, verified
```

Expect tens of gigabytes and a large GPU. The 14B variants want roughly 80 GB
of HBM at their default settings; the 1.3B variant runs in about 12 GB.

## Reading order for a new area

Start with the concept document, not the code. Several components here look
arbitrary until you know which alternative was tried first.

| Area | Start at |
|---|---|
| Diffusion forcing | [`.agents/skills/diffusion-forcing-architecture/SKILL.md`](../../.agents/skills/diffusion-forcing-architecture/SKILL.md), then [`docs/design/diffusion_forcing_unification.md`](../design/diffusion_forcing_unification.md) |
| Model internals | [`docs/model architectures/`](../model%20architectures/) — per-variant walkthroughs with shapes and math |
| Config composition | [`kenobi/docs/configuration.md`](../../kenobi/docs/configuration.md) |
| Running experiments | [`hyperdrive/docs/workflow.md`](../../hyperdrive/docs/workflow.md), [`experiments/README.md`](../../experiments/README.md) |
| Why something is the way it is | [`docs/design/`](../design/) |

## Things that will surprise you

- **Experiment YAMLs name no cluster.** Hyperdrive resolves it at submit time
  from `-c`, the job's binding, `HYPERDRIVE_DEFAULT_CLUSTER`, or your user
  config. This keeps experiment files portable.
- **WAN2.2 has no CLIP encoder.** Image conditioning is mask-based latent
  re-injection, so the WAN2.1 I2V code path does not carry over. See
  [`docs/design/wan22_ti2v_5b_feasibility.md`](../design/wan22_ti2v_5b_feasibility.md).
- **Exact numerical parity with the reference pipeline is not achievable**, and
  the reason is documented rather than outstanding. See
  [`docs/design/wan21_parity_drift_analysis.md`](../design/wan21_parity_drift_analysis.md)
  before treating a small latent difference as a bug.
- **A generation job that exits 0 can still have produced garbage.** Collapsed
  output is a real failure mode with its own signatures; see the
  [validation skill](../../.agents/skills/diffusion-forcing-validation/SKILL.md).

## Getting help

Open an issue using one of the templates. For anything security-related, follow
[SECURITY.md](../../SECURITY.md) instead of filing publicly.
