---
name: Bug report
about: Something behaves differently than documented
title: ''
labels: bug
assignees: ''
---

## What happened

<!-- What you observed, and what you expected instead. -->

## Reproduction

The exact command, including the config name and any Hydra overrides:

```bash
python main.py --config-name=... key=value
```

<!--
For a generation problem, describe the output rather than only attaching it:
is it noise, a solid colour, temporally frozen, or does it drift or flicker
partway through? That distinction usually points straight at the cause.
-->

## Environment

- Variant: <!-- T2V-1.3B / T2V-14B / I2V-14B / TI2V-5B -->
- GPU and driver: <!-- e.g. MI300X, ROCm 7.2 -->
- Python, PyTorch versions:
- Attention backend: <!-- flash / sdpa / vanilla; try sdpa if unsure -->
- Installed via: <!-- make venv / make nv-venv / manual -->

## Logs

<!--
Relevant output, trimmed to the interesting part. Please redact absolute paths
and hostnames.
-->

```
```

## Already tried

<!-- Optional, but saves a round trip. For example: a different attention
backend, fewer frames, lower resolution, offload_model=true. -->
