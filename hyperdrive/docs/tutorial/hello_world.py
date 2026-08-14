#!/usr/bin/env python3
"""
Hyperdrive Tutorial -- Hello World Script
==========================================

This is the simplest possible "task" that Hyperdrive can submit to a
SLURM cluster.  It follows the same pattern used by any real Hydra-based
training or inference script:

    1.  Uses Hydra's @hydra.main() decorator for configuration.
    2.  Reads all parameters from a YAML config (with CLI overrides).
    3.  Writes output files to an ``output_dir`` directory.

When Hyperdrive submits this script, it:
    - Renders a SLURM batch script from a Jinja2 template.
    - Calls ``sbatch`` to queue the job.
    - Injects ``output_dir=<run_dir>/output`` so all artifacts land
      in the run's output folder automatically.

You can also run this script locally (no SLURM) to verify it works:

    python hyperdrive/docs/tutorial/hello_world.py

Or with overrides:

    python hyperdrive/docs/tutorial/hello_world.py \
        greeting="Bonjour" name="Galaxy" iterations=3
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ------------------------------------------------------------------
# Ensure the repo root is on sys.path so Hydra can find everything
# when SLURM runs this from the repo root directory.
# ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

# ------------------------------------------------------------------
# The config_path is relative to THIS file.  Our config lives in
# the ``config/`` subdirectory right next to this script.
# ------------------------------------------------------------------
TUTORIAL_CONFIG_DIR = str(Path(__file__).resolve().parent / "config")


@hydra.main(version_base=None, config_path=TUTORIAL_CONFIG_DIR, config_name="hello")
def main(cfg: DictConfig) -> None:
    """
    Main entry point.  Hydra injects ``cfg`` from config/hello.yaml
    merged with any command-line overrides.
    """

    # ── Print banner ────────────────────────────────────────────
    print("=" * 60)
    print("  Hyperdrive Tutorial: Hello World")
    print("=" * 60)
    print()
    print("Configuration (from Hydra):")
    print(OmegaConf.to_yaml(cfg))

    # ── Ensure output directory exists ──────────────────────────
    #
    # When Hyperdrive submits this job it passes
    #   output_dir=<run_dir>/output
    # as a Hydra override.  When running locally the default from
    # hello.yaml is used (output/tutorial).
    #
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir.resolve()}")
    print()

    # ── Do the "work" ───────────────────────────────────────────
    #
    # In a real experiment this is where model loading, training,
    # or inference would happen.  Here we just loop, print
    # greetings, and simulate progress.
    #
    results = []
    for i in range(1, cfg.iterations + 1):
        message = f"{cfg.greeting}, {cfg.name}! (iteration {i}/{cfg.iterations})"
        print(f"  [{i}] {message}")
        results.append({"iteration": i, "message": message})
        time.sleep(cfg.sleep_seconds)

    # ── Write output files ──────────────────────────────────────
    #
    # Every experiment should produce artifacts in output_dir so
    # Hyperdrive can fetch them later with ``hyperdrive fetch``.
    #

    # 1) A plain-text log
    hello_path = out_dir / "hello.txt"
    with open(hello_path, "w") as f:
        for r in results:
            f.write(r["message"] + "\n")
    print(f"\n  Wrote: {hello_path}")

    # 2) A JSON metrics file (structured output)
    metrics = {
        "experiment": "hello-world-tutorial",
        "timestamp": datetime.now().isoformat(),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "results": results,
        "hostname": os.environ.get("HOSTNAME", os.uname().nodename),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "N/A (local)"),
    }
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Wrote: {metrics_path}")

    # ── Done ────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  Hello World complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
