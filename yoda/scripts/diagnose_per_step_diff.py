#!/usr/bin/env python3
"""Per-step parity diagnostic: compare Yoda vs Kenobi denoise dumps.

This is a *generic* post-processor for the per-step instrumentation that
``parity_smoke_wan21.py`` (and ``yoda/models/wan21/pipeline.py`` /
``kenobi/models/wan21/want2v.py``) write when
``inference.dump_per_step=true``. It produces a per-tensor diff table
across the two pipelines and pinpoints the *first* step / *first*
intermediate at which they diverge, which is the standard first move
when investigating a parity drift between Yoda's diffusion-forcing
WAN2.1 pipeline and the kenobi WANT2V reference.

The diagnostic is **not specific to a single bug**. It was originally
written for the May-2026 WAN21 parity drift investigation (see
``docs/design/wan21_parity_drift_analysis.md``), but the same layout is what any
future yoda-vs-kenobi (or yoda-vs-yoda across runs) comparison will
need. Keep this script around as the supported entry point for that
class of investigation -- the deep-dive report references it for the
next investigator.

----------------------------------------------------------------------
Tensor dump layout (each pipeline writes the same set under its own dir)
----------------------------------------------------------------------

When ``inference.dump_per_step=true`` is set, both pipelines write to
``<run_dir>/output/{yoda,kenobi}_steps/`` with the following layout::

  <dump_dir>/
    initial_noise.npy              [C, T_lat, H_lat, W_lat]   fp32
    text_real.npy                  [L_real, D]                fp32
    text_null.npy                  [L_null, D]                fp32
    step_NN_k.npy                  varies (scalar [1] kenobi / [1, T_lat] yoda)
    step_NN_latent_before.npy      [1, C, T_lat, H_lat, W_lat] fp32
    step_NN_eps_uncond.npy         [1, C, T_lat, H_lat, W_lat] fp32
    step_NN_eps_text.npy           [1, C, T_lat, H_lat, W_lat] fp32
    step_NN_eps_combined.npy       [1, C, T_lat, H_lat, W_lat] fp32
    step_NN_latent_after.npy       [1, C, T_lat, H_lat, W_lat] fp32

Notes on shape asymmetry:

- The ``step_NN_k.npy`` tensors **intentionally differ** in shape:
  kenobi WANT2V passes a scalar timestep ``[1]`` (per-batch), Yoda's DF
  pipeline passes a per-frame ``[1, T_lat]`` vector. At column-uniform
  ``k`` (the standard parity-gate config, ``stagger=0.0``) the per-frame
  vector has identical entries, and the two shapes encode the same
  mathematical timestep. This diagnostic reports both shapes side-by-
  side without erroring -- a flagged shape mismatch on ``step_NN_k``
  is *expected*.
- Tensors are saved in fp32 from the pipeline's working dtype
  (typically bf16 for ``eps`` under ``autocast(bf16)``). The cast to
  fp32 happens at dump time so the on-disk values are an apples-to-
  apples reference; the diff is computed in fp32 too.

----------------------------------------------------------------------
Usage
----------------------------------------------------------------------

Run after a parity gate finishes with dumps enabled. The default mode
takes a run directory and auto-resolves the two dump subdirs::

    python yoda/scripts/diagnose_per_step_diff.py \\
        --run-dir runs/<run_id>

Or pass the dump directories explicitly::

    python yoda/scripts/diagnose_per_step_diff.py \\
        --yoda runs/<run_id>/output/yoda_steps \\
        --kenobi runs/<run_id>/output/kenobi_steps \\
        --out runs/<run_id>/output/per_step_diff.json

The script prints a markdown-style table to stdout (one row per dumped
tensor) and writes a JSON sidecar with per-tensor
``(max_abs_diff, mean_abs_diff, shape_yoda, shape_kenobi, dtype)`` for
every dump. The first row whose ``bit_identical`` column is ``❌``
identifies *exactly* where the two pipelines start to disagree.

How to enable the upstream dumps (parity gate side)::

    hyperdrive run experiments/yoda/yoda_wan21_parity_formal.yaml \\
        -o '++inference.dump_per_step=true'

(or invoke ``yoda/scripts/parity_smoke_wan21.py`` directly with the
same Hydra override).

----------------------------------------------------------------------
Related artifacts
----------------------------------------------------------------------

- Upstream dump producer (yoda side):
  ``yoda/models/wan21/pipeline.py`` (``YodaT2V._run_denoise_unified``,
  ``dump_dir`` parameter).
- Upstream dump producer (kenobi side):
  ``kenobi/models/wan21/want2v.py`` (``WANT2V._sample_diffusion``,
  ``dump_dir`` parameter).
- Driver script:
  ``yoda/scripts/parity_smoke_wan21.py``.
- Hydra config exposing the toggle:
  ``yoda/config/wan21/inference_parity.yaml`` (``inference.dump_per_step``).
- Background and worked example of how to read the output:
  ``docs/design/wan21_parity_drift_analysis.md``, with the canonical
  per-step diff trajectories tabulated against four SLURM runs across
  four MI300X nodes.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


logger = logging.getLogger("yoda.diagnose_per_step")


def _diff(a: np.ndarray, b: np.ndarray) -> Dict:
    """Diff two fp32 arrays; shape-tolerant (reports shape mismatch
    rather than erroring)."""
    res = {
        "shape_yoda": list(a.shape),
        "shape_kenobi": list(b.shape),
        "dtype": str(a.dtype),
    }
    if a.shape != b.shape:
        res["shape_match"] = False
        res["max_abs_diff"] = None
        res["mean_abs_diff"] = None
        res["bit_identical"] = False
        # If shapes only differ in batch dim, try to squeeze and re-diff
        if a.size == b.size:
            try:
                a2 = a.reshape(b.shape)
                d = np.abs(a2 - b)
                res["max_abs_diff_after_reshape"] = float(d.max())
                res["mean_abs_diff_after_reshape"] = float(d.mean())
            except ValueError:
                pass
        return res
    res["shape_match"] = True
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    res["max_abs_diff"] = float(d.max())
    res["mean_abs_diff"] = float(d.mean())
    res["bit_identical"] = bool(res["max_abs_diff"] == 0.0)
    return res


def _list_dumps(dump_dir: Path) -> List[str]:
    return sorted(p.name for p in dump_dir.glob("*.npy"))


def _diff_all(yoda_dir: Path, kenobi_dir: Path) -> Dict[str, Dict]:
    yoda_names = set(_list_dumps(yoda_dir))
    kenobi_names = set(_list_dumps(kenobi_dir))
    common = sorted(yoda_names & kenobi_names)
    only_yoda = sorted(yoda_names - kenobi_names)
    only_kenobi = sorted(kenobi_names - yoda_names)

    if only_yoda:
        logger.warning("Tensors present in yoda dump only: %s", only_yoda)
    if only_kenobi:
        logger.warning("Tensors present in kenobi dump only: %s", only_kenobi)

    results: Dict[str, Dict] = {}
    for name in common:
        try:
            a = np.load(yoda_dir / name)
            b = np.load(kenobi_dir / name)
        except Exception as exc:
            results[name] = {"error": str(exc)}
            continue
        results[name] = _diff(a, b)

    return {
        "common_count": len(common),
        "only_yoda": only_yoda,
        "only_kenobi": only_kenobi,
        "tensors": results,
    }


def _format_table(payload: Dict, atol_warn: float = 1e-4) -> str:
    rows = []
    header = "| tensor | shape_y | shape_k | shape_match | max_abs_diff | mean_abs_diff | bit_identical |"
    sep = "|---|---|---|---|---|---|---|"
    rows.append(header)
    rows.append(sep)
    tensors = payload["tensors"]
    # Sort: top-level first, then by step idx, then by sub-name
    def _sort_key(n: str) -> Tuple:
        if n.startswith("step_"):
            try:
                step_idx = int(n.split("_")[1])
            except (ValueError, IndexError):
                step_idx = 9999
            return (1, step_idx, n)
        return (0, 0, n)

    for name in sorted(tensors.keys(), key=_sort_key):
        v = tensors[name]
        if "error" in v:
            rows.append(f"| {name} | ERR | ERR | n/a | n/a | n/a | n/a |")
            continue
        sy = "x".join(str(d) for d in v["shape_yoda"])
        sk = "x".join(str(d) for d in v["shape_kenobi"])
        sm = "yes" if v.get("shape_match") else "**NO**"
        mab = v.get("max_abs_diff")
        meb = v.get("mean_abs_diff")
        bi = "✅" if v.get("bit_identical") else ("❌" if v.get("shape_match") else "n/a")
        mab_s = "n/a" if mab is None else f"{mab:.4e}" + ("⚠️" if mab is not None and mab > atol_warn else "")
        meb_s = "n/a" if meb is None else f"{meb:.4e}"
        rows.append(f"| `{name}` | {sy} | {sk} | {sm} | {mab_s} | {meb_s} | {bi} |")

    rows.append("")
    rows.append(f"**Warning threshold:** max_abs_diff > {atol_warn:g} marked with ⚠️")
    return "\n".join(rows)


def _find_first_divergence(payload: Dict, atol: float = 1e-4) -> Optional[str]:
    tensors = payload["tensors"]
    def _sort_key(n: str) -> Tuple:
        if n.startswith("step_"):
            try:
                step_idx = int(n.split("_")[1])
            except (ValueError, IndexError):
                step_idx = 9999
            # Within a step, prefer this canonical order
            order = {"k": 0, "latent_before": 1, "eps_uncond": 2, "eps_text": 3,
                     "eps_combined": 4, "latent_after": 5}
            suffix = "_".join(n.split("_")[2:]).rsplit(".npy", 1)[0]
            return (1, step_idx, order.get(suffix, 99), n)
        # Top-level: initial_noise first, then text_real, then text_null
        if n == "initial_noise.npy":
            return (0, 0, 0, n)
        if n == "text_real.npy":
            return (0, 0, 1, n)
        if n == "text_null.npy":
            return (0, 0, 2, n)
        return (0, 0, 99, n)

    for name in sorted(tensors.keys(), key=_sort_key):
        v = tensors[name]
        if "error" in v:
            return name
        if not v.get("shape_match"):
            return name
        if v.get("max_abs_diff", 0.0) > atol:
            return name
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yoda", type=Path, default=None,
                        help="Yoda dump directory (overrides --run-dir)")
    parser.add_argument("--kenobi", type=Path, default=None,
                        help="Kenobi dump directory (overrides --run-dir)")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Hyperdrive run directory containing output/{yoda,kenobi}_steps/")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output JSON path (default: <run-dir>/output/per_step_diff.json)")
    parser.add_argument("--atol", type=float, default=1e-4,
                        help="Threshold for first-divergence detection / table warning")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.yoda is None or args.kenobi is None:
        if args.run_dir is None:
            parser.error("Must provide either --yoda AND --kenobi, or --run-dir")
        yoda_dir = args.run_dir / "output" / "yoda_steps"
        kenobi_dir = args.run_dir / "output" / "kenobi_steps"
    else:
        yoda_dir = args.yoda
        kenobi_dir = args.kenobi

    if not yoda_dir.is_dir():
        logger.error("Yoda dump dir not found: %s", yoda_dir)
        sys.exit(2)
    if not kenobi_dir.is_dir():
        logger.error("Kenobi dump dir not found: %s", kenobi_dir)
        sys.exit(2)

    out_path = args.out
    if out_path is None:
        if args.run_dir is not None:
            out_path = args.run_dir / "output" / "per_step_diff.json"
        else:
            out_path = yoda_dir.parent / "per_step_diff.json"

    logger.info("Yoda dumps:   %s", yoda_dir)
    logger.info("Kenobi dumps: %s", kenobi_dir)
    logger.info("Tolerance:    atol=%.1e", args.atol)

    payload = _diff_all(yoda_dir, kenobi_dir)
    payload["yoda_dir"] = str(yoda_dir)
    payload["kenobi_dir"] = str(kenobi_dir)
    payload["atol"] = args.atol

    table = _format_table(payload, atol_warn=args.atol)
    logger.info("\n%s", table)

    first = _find_first_divergence(payload, atol=args.atol)
    payload["first_divergence"] = first
    if first is None:
        logger.info("RESULT: All tensors bit-identical (or within atol=%.1e).", args.atol)
    else:
        v = payload["tensors"][first]
        logger.info("RESULT: First divergent tensor = %r (max_abs_diff=%s, shape_match=%s)",
                    first, v.get("max_abs_diff"), v.get("shape_match"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
