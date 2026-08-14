# Contributing

Thanks for your interest in the project. This guide covers what you need to
make a change land smoothly.

## Inbound rights: not yet settled

> **This project has not yet finalised its contributor agreement.** We are
> deciding between a Developer Certificate of Origin sign-off and a Contributor
> License Agreement. Until that is resolved we cannot merge external pull
> requests, though we very much welcome issues, bug reports, and design
> discussion in the meantime.
>
> This notice will be replaced with the actual process once it is settled. If a
> pull request is open when that happens, we will tell you what is needed.

## Development setup

```bash
git clone https://github.com/ORG/obiwan.git
cd obiwan
make venv                 # ROCm / AMD GPUs
# make nv-venv            # NVIDIA or CPU-only
source venv/bin/activate
```

`make venv` installs `holocron`, `kenobi`, `yoda`, and `hyperdrive` in editable
mode along with their dependencies.

## Tests

```bash
pytest tests/ kenobi/tests/ hyperdrive/tests/ -m "not integration"
```

This is what CI runs. It is CPU-only, needs no model checkpoints, and makes no
network calls; it should pass on a laptop. Two rules keep it that way:

- **A test must never download model weights.** If a test needs a checkpoint,
  guard it with `@pytest.mark.skipif` on the path's existence. See
  `kenobi/tests/test_wan_i2v_clip_hub_load.py` for the pattern.
- **A test must be able to fail.** Assert; do not catch every exception and
  return a boolean.

Tests needing significant memory or a GPU are marked `integration` and
deselected by default. Instantiating the 1.3B DiT costs roughly 5 GB in
float32, which is more than a standard CI runner has.

Generating actual video needs checkpoints and a large GPU, and is not part of
CI. See the [run-regression-gate skill](.agents/skills/run-regression-gate/)
if you have access to suitable hardware.

## What CI checks

1. The test suite above.
2. A content gate rejecting environment-specific data: absolute paths,
   hostnames, cluster or partition names, usernames, IP addresses, and
   credentials — in code, comments, docstrings, fixtures, and config defaults.
   If CI flags this, replace the value with a placeholder or read it from an
   environment variable.
3. Documentation links resolve.

## Conventions

- Match the style of the code you are editing.
- Comment on intent and constraints, not on what the next line does.
- New source files carry an SPDX header. A file derived from an upstream
  project also names that project, its copyright holder, and its license, with
  the derivation recorded in [NOTICE](NOTICE).
- Generation goes through `main.py` with Hydra `key=value` overrides. Please
  do not add per-variant scripts.
- Import reusable components from `holocron.*`, and use absolute imports across
  package boundaries.
- Experiment YAMLs must not name a cluster; hyperdrive resolves that at submit
  time.

[AGENTS.md](AGENTS.md) has the longer version, and applies to humans too.

## Before proposing a design change

Check [`docs/design/`](docs/design/). It records why things are shaped the way
they are, including several approaches that were tried and did not work. A
proposal that engages with what is already there is much easier to evaluate.

## Pull requests

Keep them focused: one concern per pull request. Explain what changes and why,
note anything you could not verify locally (no GPU, no checkpoints — that is
fine and worth saying), and update the docs alongside the code.
