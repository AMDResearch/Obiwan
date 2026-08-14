#!/usr/bin/env python3
"""
Plot a TensorBoard scalar against step (for experiment reports).
Requires: tensorboard, matplotlib (repo venv usually has tensorboard; may need matplotlib).

Polished defaults: Title Case axis labels; title from --run-dir + hparams.yaml when available.

Example:
  python plot_tb_scalar.py \\
    --logdir runs/<id>/output/logs \\
    --output runs/<id>/figures/val_loss.png \\
    --run-dir runs/<id> \\
    --tag val/loss
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def infer_job_hash(run_dir: Path) -> str | None:
    """Last path segment after final underscore if it looks like a short hex run id."""
    name = run_dir.resolve().name
    if "_" not in name:
        return None
    suffix = name.rsplit("_", 1)[-1]
    if len(suffix) >= 6 and re.fullmatch(r"[0-9a-fA-F]+", suffix):
        return suffix.lower()
    return None


def load_hparams(run_dir: Path) -> dict | None:
    """First hparams.yaml under run_dir/output/logs (recursive)."""
    logs = run_dir / "output" / "logs"
    if not logs.is_dir():
        return None
    candidates = sorted(logs.rglob("hparams.yaml"))
    if not candidates:
        return None
    try:
        import yaml

        with candidates[0].open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Could not load hparams: {e}", file=sys.stderr)
        return None


def format_dataset_name(raw: str | None) -> str:
    if not raw:
        return "Unknown Dataset"
    key = str(raw).strip().lower().replace(" ", "_")
    if key == "realestate10k_mini" or key.startswith("realestate10k"):
        return "RealEstate10K Mini"
    s = str(raw).replace("_", " ").strip()
    parts = s.split()
    out = []
    for p in parts:
        pl = p.lower()
        if pl == "10k":
            out.append("10K")
        elif re.fullmatch(r"[0-9]+", p):
            out.append(p)
        else:
            out.append(p[:1].upper() + p[1:].lower() if len(p) > 1 else p.upper())
    return " ".join(out) if out else "Unknown Dataset"


def format_model_name(raw: str | None) -> str:
    if not raw:
        return "Unknown Model"
    s = str(raw).strip()
    if "/" in s:
        s = s.split("/")[-1]
    return s


def ylabel_for_tag(tag: str) -> str:
    mapping = {
        "val/loss": "Validation Loss",
        "val/loss_epoch": "Validation Loss (Epoch)",
        "train/loss_step": "Training Loss",
        "train/loss_epoch": "Training Loss (Epoch)",
    }
    if tag in mapping:
        return mapping[tag]
    # Title Case from path-like tag
    return tag.replace("_", " ").replace("/", " — ").title()


def build_auto_title(
    hparams: dict | None,
    job_hash: str | None,
    epochs_override: int | None,
    dataset_override: str | None,
    model_override: str | None,
) -> str:
    epochs = epochs_override
    dataset_raw = dataset_override
    model_raw = model_override

    if hparams is not None:
        if epochs is None:
            tr = hparams.get("trainer") or {}
            training = hparams.get("training") or {}
            epochs = tr.get("max_epochs") or training.get("max_epochs")
        if dataset_raw is None:
            ds = hparams.get("dataset") or {}
            dataset_raw = ds.get("name")
        if model_raw is None:
            m = hparams.get("model") or {}
            model_raw = m.get("model_id")
            if not model_raw and isinstance(m.get("dit"), dict):
                model_raw = m["dit"].get("model_id")

    model_disp = format_model_name(model_raw)
    data_disp = format_dataset_name(dataset_raw)
    ep_str = f"{int(epochs)} Epochs" if epochs is not None else "Epochs N/A"
    run_str = f"Run {job_hash}" if job_hash else "Run ID N/A"

    # Two-line title: model on first line; dataset, epochs, hash on second
    line1 = model_disp
    line2 = f"{data_disp} · {ep_str} · {run_str}"
    return f"{line1}\n{line2}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot TensorBoard scalar vs step to PNG.")
    parser.add_argument(
        "--logdir",
        required=True,
        type=Path,
        help="TensorBoard log directory (parent of experiment subdirs, e.g. .../output/logs)",
    )
    parser.add_argument("--tag", default="val/loss", help="Scalar tag name")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG path")
    parser.add_argument(
        "--title",
        default="",
        help="Override full figure title (skips auto title). Use \"\" with --run-dir for auto.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run folder (e.g. runs/<timestamp>_<name>_<hash>) for auto title + job hash from hparams.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count in title")
    parser.add_argument("--dataset", default=None, help="Override dataset name in title")
    parser.add_argument("--model", default=None, help="Override model name in title")
    parser.add_argument("--job-hash", default=None, help="Override run hash suffix in title")
    args = parser.parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError as e:
        print("Missing dependency:", e, file=sys.stderr)
        print("Install: pip install matplotlib tensorboard setuptools pyyaml", file=sys.stderr)
        return 1

    logdir = args.logdir.resolve()
    if not logdir.is_dir():
        print(f"Not a directory: {logdir}", file=sys.stderr)
        return 1

    if not list(logdir.glob("events.out.tfevents.*")):
        found = sorted(logdir.rglob("events.out.tfevents.*"))
        if found:
            logdir = found[0].parent
            print(f"Using TensorBoard directory: {logdir}", file=sys.stderr)

    ea = event_accumulator.EventAccumulator(str(logdir), size_guidance=0)
    ea.Reload()
    scalars = ea.Tags().get("scalars", [])
    if args.tag not in scalars:
        print(f"Tag {args.tag!r} not found. Available: {scalars[:20]}...", file=sys.stderr)
        return 1

    events = ea.Scalars(args.tag)
    steps = [e.step for e in events]
    vals = [e.value for e in events]
    if not steps:
        print("No scalar events for tag.", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)

    hparams = None
    job_hash = args.job_hash
    if args.run_dir:
        rd = args.run_dir.resolve()
        if rd.is_dir():
            hparams = load_hparams(rd)
            if job_hash is None:
                job_hash = infer_job_hash(rd)
        else:
            print(f"Warning: --run-dir not a directory: {rd}", file=sys.stderr)

    if args.title.strip():
        title = args.title.strip()
    elif args.run_dir and args.run_dir.is_dir():
        title = build_auto_title(
            hparams,
            job_hash,
            args.epochs,
            args.dataset,
            args.model,
        )
    else:
        title = f"{ylabel_for_tag(args.tag)} vs Global Step"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelsize": 11,
            "axes.labelweight": "medium",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )

    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=150)
    ax.plot(steps, vals, color="#1d4ed8", linewidth=2.2, marker="o", markersize=4, alpha=0.92)
    ax.fill_between(steps, vals, alpha=0.1, color="#1d4ed8")
    ax.set_xlabel("Global Step", fontsize=11)
    ax.set_ylabel(ylabel_for_tag(args.tag), fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)
    ax.grid(True, alpha=0.4, linestyle="--", linewidth=0.8)
    ax.set_xlim(left=0)
    ymax = max(vals)
    ymin = min(vals)
    pad = (ymax - ymin) * 0.08 + 0.01
    ax.set_ylim(max(0, ymin - pad), ymax + pad)
    if len(vals) <= 25:
        ax.annotate(
            f"{vals[0]:.4g}",
            xy=(steps[0], vals[0]),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9,
            color="#1e3a8a",
        )
        ax.annotate(
            f"{vals[-1]:.4g}",
            xy=(steps[-1], vals[-1]),
            xytext=(-50, -18),
            textcoords="offset points",
            fontsize=9,
            color="#1e3a8a",
        )
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
