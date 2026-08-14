#!/usr/bin/env python3
"""Download WAN model variants from HuggingFace Hub cleanly and in parallel.

Downloads up to four WAN model variants used by ``main.py`` and the
``experiments/`` recipes:

| Variant key         | HF repo                          | Local path                                  | Used by                           |
|---------------------|----------------------------------|---------------------------------------------|------------------------------------|
| ``t2v-1.3b``        | Wan-AI/Wan2.1-T2V-1.3B           | models/wan21/Wan2.1-T2V-1.3B                | ``--config-name=config_t2v_1.3b`` |
| ``t2v-14b``         | Wan-AI/Wan2.1-T2V-14B            | models/wan21/Wan2.1-T2V-14B                 | ``--config-name=config_t2v_14b``  |
| ``i2v-14b-720p``    | Wan-AI/Wan2.1-I2V-14B-720P       | models/wan21/Wan2.1-I2V-14B-720P            | ``--config-name=config_i2v_14b``  |
| ``ti2v-5b``         | Wan-AI/Wan2.2-TI2V-5B            | models/wan22/Wan2.2-TI2V-5B                 | ``--config-name=config_ti2v_5b``  |

Why this script exists:

The previous workflow relied on ``download_wan21_model`` / ``download_wan22_model``
being called lazily from ``main.py`` at job start. When multiple SLURM jobs hit
HuggingFace concurrently for the same shared snapshot directory they race,
producing **partial downloads** (e.g. ``Wan2.1-T2V-14B`` was missing shard 1/6).
This script downloads each model **once** before any jobs are launched and
strictly verifies that every shard listed in the safetensors index is present.

Examples:
    # Download all four (parallel processes), verify, skip ones already complete.
    python scripts/download_wan_models.py

    # Wipe partial dirs first and re-download all four cleanly.
    python scripts/download_wan_models.py --clean

    # Just verify what's on disk, do not download anything.
    python scripts/download_wan_models.py --verify-only

    # Restrict to a subset.
    python scripts/download_wan_models.py --models t2v-1.3b ti2v-5b

    # Tune concurrency (default: one worker per model, run all in parallel).
    python scripts/download_wan_models.py --jobs 2

Environment:
    HF_TOKEN — optional, propagates to huggingface_hub for higher rate limits.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# huggingface_hub is in requirements.txt
from huggingface_hub import snapshot_download
from huggingface_hub.utils import HfHubHTTPError

REPO_ROOT = Path(__file__).resolve().parent.parent

LOG_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


@dataclass(frozen=True)
class ModelSpec:
    """One WAN snapshot we know how to download and verify."""

    key: str                       # short flag-friendly name, e.g. "t2v-14b"
    repo_id: str                   # HF repo id, e.g. "Wan-AI/Wan2.1-T2V-14B"
    local_dir: Path                # absolute local snapshot dir
    family: str                    # "wan21" | "wan22"
    requires: list[str]            # flat files (relative paths) that MUST exist
    requires_dirs: list[str]       # directories (relative paths) that MUST exist & be non-empty
    has_index: bool                # if True, validate every shard in the safetensors index
    extra_optional: list[str] = field(default_factory=list)  # files we mention in reports


def model_specs(repo_root: Path) -> list[ModelSpec]:
    """Return the canonical list of WAN snapshots managed by this script."""
    return [
        ModelSpec(
            key="t2v-1.3b",
            repo_id="Wan-AI/Wan2.1-T2V-1.3B",
            local_dir=repo_root / "models" / "wan21" / "Wan2.1-T2V-1.3B",
            family="wan21",
            requires=[
                "config.json",
                "Wan2.1_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                # Single-file DiT (no shards).
                "diffusion_pytorch_model.safetensors",
            ],
            requires_dirs=["google/umt5-xxl"],
            has_index=False,
        ),
        ModelSpec(
            key="t2v-14b",
            repo_id="Wan-AI/Wan2.1-T2V-14B",
            local_dir=repo_root / "models" / "wan21" / "Wan2.1-T2V-14B",
            family="wan21",
            requires=[
                "config.json",
                "Wan2.1_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "diffusion_pytorch_model.safetensors.index.json",
            ],
            requires_dirs=["google/umt5-xxl"],
            has_index=True,
        ),
        ModelSpec(
            key="i2v-14b-720p",
            repo_id="Wan-AI/Wan2.1-I2V-14B-720P",
            local_dir=repo_root / "models" / "wan21" / "Wan2.1-I2V-14B-720P",
            family="wan21",
            requires=[
                "config.json",
                "Wan2.1_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                "diffusion_pytorch_model.safetensors.index.json",
            ],
            requires_dirs=["google/umt5-xxl", "xlm-roberta-large"],
            has_index=True,
        ),
        ModelSpec(
            key="ti2v-5b",
            repo_id="Wan-AI/Wan2.2-TI2V-5B",
            local_dir=repo_root / "models" / "wan22" / "Wan2.2-TI2V-5B",
            family="wan22",
            requires=[
                "config.json",
                "Wan2.2_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "diffusion_pytorch_model.safetensors.index.json",
            ],
            requires_dirs=["google/umt5-xxl"],
            has_index=True,
        ),
    ]


# ── Verification ────────────────────────────────────────────────────


@dataclass
class VerificationResult:
    """Outcome of inspecting one snapshot directory."""

    ok: bool
    missing_files: list[str] = field(default_factory=list)
    missing_dirs: list[str] = field(default_factory=list)
    missing_shards: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return "OK"
        bits = []
        if self.missing_files:
            bits.append(f"missing files: {', '.join(self.missing_files)}")
        if self.missing_dirs:
            bits.append(f"missing dirs: {', '.join(self.missing_dirs)}")
        if self.missing_shards:
            bits.append(f"missing shards: {len(self.missing_shards)} of {self.missing_shards[0:3]}…"
                        if len(self.missing_shards) > 3
                        else f"missing shards: {', '.join(self.missing_shards)}")
        if self.notes:
            bits.append("; ".join(self.notes))
        return " | ".join(bits) if bits else "INCOMPLETE"


def _index_shards(index_path: Path) -> tuple[set[str], list[str]]:
    """Return (shard set, error notes). Empty set + non-empty notes on failure."""
    notes: list[str] = []
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:  # pragma: no cover - defensive
        notes.append(f"could not read index: {e}")
        return set(), notes

    weight_map = data.get("weight_map", {}) if isinstance(data, dict) else {}
    if not isinstance(weight_map, dict) or not weight_map:
        notes.append("index has no weight_map")
        return set(), notes
    shards = set(str(v) for v in weight_map.values())
    return shards, notes


def verify_model(spec: ModelSpec) -> VerificationResult:
    """Strictly verify spec on disk: all required files, dirs, and shards."""
    res = VerificationResult(ok=True)
    if not spec.local_dir.is_dir():
        res.ok = False
        res.notes.append(f"directory missing: {spec.local_dir}")
        return res

    for rel in spec.requires:
        p = spec.local_dir / rel
        if not p.is_file():
            res.ok = False
            res.missing_files.append(rel)

    for rel in spec.requires_dirs:
        p = spec.local_dir / rel
        if not (p.is_dir() and any(p.iterdir())):
            res.ok = False
            res.missing_dirs.append(rel)

    if spec.has_index:
        idx_path = spec.local_dir / "diffusion_pytorch_model.safetensors.index.json"
        if idx_path.is_file():
            shards, notes = _index_shards(idx_path)
            res.notes.extend(notes)
            if not shards:
                res.ok = False
            for shard in sorted(shards):
                if not (spec.local_dir / shard).is_file():
                    res.ok = False
                    res.missing_shards.append(shard)
        # else: already counted as missing required file above.

    return res


# ── Download (one snapshot, blocking) ───────────────────────────────


def _format_size(n_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    f = float(n_bytes)
    for u in units:
        if f < 1024 or u == units[-1]:
            return f"{f:,.1f} {u}"
        f /= 1024
    return f"{n_bytes} B"


def _du_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def download_one(spec_dict: dict, *, clean: bool, hf_max_workers: int) -> dict:
    """Process-pool entry point. Pure-data input/output for picklability."""
    spec = ModelSpec(**spec_dict)
    log = logging.getLogger(f"dl.{spec.key}")
    logging.basicConfig(level=logging.INFO, format=LOG_FMT, force=True)

    if clean and spec.local_dir.exists():
        log.info("--clean: removing existing %s", spec.local_dir)
        shutil.rmtree(spec.local_dir)

    spec.local_dir.parent.mkdir(parents=True, exist_ok=True)

    # Skip if already complete and we're not forced.
    if not clean:
        v0 = verify_model(spec)
        if v0.ok:
            return {
                "key": spec.key,
                "repo_id": spec.repo_id,
                "local_dir": str(spec.local_dir),
                "status": "already_complete",
                "summary": "OK",
                "elapsed_s": 0.0,
                "size_bytes": _du_bytes(spec.local_dir),
            }

    t0 = time.time()
    last_err: str | None = None
    # snapshot_download is internally resumable (it writes via etag-named blobs).
    # Do up to 3 attempts on transient HTTP errors / connection resets.
    for attempt in range(1, 4):
        log.info("[%s] downloading %s -> %s (attempt %d/3)",
                 spec.key, spec.repo_id, spec.local_dir, attempt)
        try:
            snapshot_download(
                repo_id=spec.repo_id,
                local_dir=str(spec.local_dir),
                max_workers=hf_max_workers,
                resume_download=True,
                tqdm_class=None,  # noisy across processes; rely on log lines.
                etag_timeout=30.0,
            )
            break
        except HfHubHTTPError as e:
            last_err = f"HfHubHTTPError on attempt {attempt}: {e}"
            log.warning(last_err)
            time.sleep(min(60, 2 ** attempt))
        except Exception as e:  # network errors, KeyboardInterrupt re-raises
            last_err = f"{type(e).__name__} on attempt {attempt}: {e}"
            log.warning(last_err)
            time.sleep(min(60, 2 ** attempt))
    else:
        return {
            "key": spec.key,
            "repo_id": spec.repo_id,
            "local_dir": str(spec.local_dir),
            "status": "failed",
            "summary": last_err or "snapshot_download exhausted retries",
            "elapsed_s": time.time() - t0,
            "size_bytes": _du_bytes(spec.local_dir),
        }

    elapsed = time.time() - t0
    v = verify_model(spec)
    return {
        "key": spec.key,
        "repo_id": spec.repo_id,
        "local_dir": str(spec.local_dir),
        "status": "completed" if v.ok else "incomplete",
        "summary": v.summary(),
        "elapsed_s": elapsed,
        "size_bytes": _du_bytes(spec.local_dir),
        "missing_files": v.missing_files,
        "missing_dirs": v.missing_dirs,
        "missing_shards": v.missing_shards,
    }


# ── Driver ───────────────────────────────────────────────────────────


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    keys = [s.key for s in model_specs(REPO_ROOT)]
    p.add_argument(
        "--models", "-m", nargs="+", choices=keys + ["all"],
        default=["all"],
        help="Subset of WAN variants to download (default: all).",
    )
    p.add_argument(
        "--clean", action="store_true",
        help="Delete existing model dirs before downloading.",
    )
    p.add_argument(
        "--verify-only", action="store_true",
        help="Only verify what's on disk; do not download.",
    )
    p.add_argument(
        "--jobs", "-j", type=int, default=4,
        help="Parallel snapshots to download (default: 4 = one per model).",
    )
    p.add_argument(
        "--hf-workers", type=int, default=8,
        help="Per-model max_workers passed to snapshot_download (default: 8).",
    )
    p.add_argument(
        "--repo-root", type=Path, default=REPO_ROOT,
        help="Override the obiwan repo root (default: parent of this script).",
    )
    return p.parse_args(argv)


def select_specs(all_specs: list[ModelSpec], wanted: Iterable[str]) -> list[ModelSpec]:
    wanted_set = set(wanted)
    if "all" in wanted_set or not wanted_set:
        return list(all_specs)
    by_key = {s.key: s for s in all_specs}
    out = []
    for k in wanted:
        if k == "all":
            continue
        if k not in by_key:
            raise SystemExit(f"unknown --models key: {k!r} (choices: {list(by_key)})")
        out.append(by_key[k])
    return out


def print_table(rows: list[dict]) -> None:
    if not rows:
        print("  (no rows)")
        return
    widths = {
        "key":      max(len("key"),      max(len(r["key"]) for r in rows)),
        "repo_id":  max(len("repo_id"),  max(len(r["repo_id"]) for r in rows)),
        "status":   max(len("status"),   max(len(r["status"]) for r in rows)),
        "size":     max(len("size"),     12),
        "elapsed":  max(len("elapsed"),  10),
        "summary":  max(len("summary"),  max(len(str(r.get("summary", ""))) for r in rows)),
    }
    header = (
        f"{'key':<{widths['key']}}  "
        f"{'repo_id':<{widths['repo_id']}}  "
        f"{'status':<{widths['status']}}  "
        f"{'size':>{widths['size']}}  "
        f"{'elapsed':>{widths['elapsed']}}  "
        f"summary"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        size = _format_size(int(r.get("size_bytes", 0)))
        elapsed = f"{r.get('elapsed_s', 0.0):,.1f}s"
        print(
            f"{r['key']:<{widths['key']}}  "
            f"{r['repo_id']:<{widths['repo_id']}}  "
            f"{r['status']:<{widths['status']}}  "
            f"{size:>{widths['size']}}  "
            f"{elapsed:>{widths['elapsed']}}  "
            f"{r.get('summary', '')}"
        )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format=LOG_FMT)
    args = parse_args(sys.argv[1:] if argv is None else argv)

    repo_root = args.repo_root.resolve()
    all_specs = model_specs(repo_root)
    selected = select_specs(all_specs, args.models)
    log = logging.getLogger("download_wan")

    if args.verify_only:
        rows: list[dict] = []
        for spec in selected:
            v = verify_model(spec)
            rows.append({
                "key": spec.key,
                "repo_id": spec.repo_id,
                "local_dir": str(spec.local_dir),
                "status": "complete" if v.ok else "incomplete",
                "summary": v.summary(),
                "elapsed_s": 0.0,
                "size_bytes": _du_bytes(spec.local_dir),
                "missing_files": v.missing_files,
                "missing_dirs": v.missing_dirs,
                "missing_shards": v.missing_shards,
            })
        print()
        print_table(rows)
        bad = [r for r in rows if r["status"] != "complete"]
        return 0 if not bad else 2

    log.info(
        "Downloading %d snapshots in parallel (jobs=%d, hf_workers=%d, clean=%s)",
        len(selected), args.jobs, args.hf_workers, args.clean,
    )
    log.info("HF_TOKEN: %s", "set" if os.environ.get("HF_TOKEN") else "<unset>")

    rows = []
    t0 = time.time()
    payloads = [
        {
            "key": s.key, "repo_id": s.repo_id, "local_dir": s.local_dir,
            "family": s.family, "requires": list(s.requires),
            "requires_dirs": list(s.requires_dirs), "has_index": s.has_index,
            "extra_optional": list(s.extra_optional),
        }
        for s in selected
    ]
    workers = max(1, min(args.jobs, len(payloads)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        future_to_key = {
            ex.submit(download_one, p, clean=args.clean, hf_max_workers=args.hf_workers): p["key"]
            for p in payloads
        }
        for fut in as_completed(future_to_key):
            key = future_to_key[fut]
            try:
                row = fut.result()
            except Exception as e:  # pragma: no cover - defensive
                row = {
                    "key": key,
                    "repo_id": next(s.repo_id for s in selected if s.key == key),
                    "local_dir": "",
                    "status": "errored",
                    "summary": f"{type(e).__name__}: {e}",
                    "elapsed_s": 0.0,
                    "size_bytes": 0,
                }
            log.info(
                "[%s] %s in %.1fs (%s)",
                row["key"], row["status"], row["elapsed_s"], row.get("summary", ""),
            )
            rows.append(row)

    rows.sort(key=lambda r: r["key"])
    print()
    print_table(rows)
    print()
    log.info("Done in %.1fs total wall time.", time.time() - t0)

    bad = [r for r in rows if r["status"] not in ("completed", "already_complete")]
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
