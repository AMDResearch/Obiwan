"""
Standalone Wan2.2 VAE load + round-trip verifier.

Runs both locally (``python kenobi/tests/wan22/scripts/verify_vae.py``) and
under Hyperdrive (``experiments/validate_wan22_vae.yaml``).

Exits with non-zero status on any missing / unexpected / shape-mismatched key
so the Hyperdrive job fails loudly. Writes a JSON diff under
``runs/<run_id>/output/vae_key_diff.json`` when the parent run directory is
available (detected via ``HYPERDRIVE_RUN_DIR`` or the CWD that hyperdrive sets
up before SLURM submission).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project_root))

from kenobi.models.wan22.vae.backbone import Wan22VAEBackbone  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DEFAULT_VAE_PTH = (
    project_root
    / "models/wan22/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
)


def _run_dir() -> Path:
    """Best-effort detection of the hyperdrive run directory."""
    env = os.environ.get("HYPERDRIVE_RUN_DIR")
    if env:
        return Path(env)
    return Path.cwd()


def main() -> int:
    vae_pth = Path(os.environ.get("WAN22_VAE_PTH", str(DEFAULT_VAE_PTH)))
    if not vae_pth.is_file():
        logger.error("VAE checkpoint not found at %s", vae_pth)
        return 2

    logger.info("Loading VAE checkpoint: %s", vae_pth)
    state_dict = torch.load(str(vae_pth), map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model = Wan22VAEBackbone()
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = ckpt_keys - model_keys
    unexpected = model_keys - ckpt_keys

    shape_mismatch = []
    for k in model_keys & ckpt_keys:
        if model.state_dict()[k].shape != state_dict[k].shape:
            shape_mismatch.append(
                {
                    "key": k,
                    "model": list(model.state_dict()[k].shape),
                    "ckpt": list(state_dict[k].shape),
                }
            )

    logger.info("Model keys: %d", len(model_keys))
    logger.info("Ckpt keys:  %d", len(ckpt_keys))
    logger.info("Missing:    %d", len(missing))
    logger.info("Unexpected: %d", len(unexpected))
    logger.info("Shape mismatches: %d", len(shape_mismatch))

    # Write diff JSON for post-mortem.
    out_dir = _run_dir() / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    diff_path = out_dir / "vae_key_diff.json"
    with open(diff_path, "w") as f:
        json.dump(
            {
                "model_key_count": len(model_keys),
                "ckpt_key_count": len(ckpt_keys),
                "missing": sorted(missing),
                "unexpected": sorted(unexpected),
                "shape_mismatch": shape_mismatch,
            },
            f,
            indent=2,
        )
    logger.info("Wrote %s", diff_path)

    if missing or unexpected or shape_mismatch:
        logger.error("Wan22 VAE key verification FAILED")
        return 1

    # Load weights and run a tiny round-trip (CPU) so we exercise the forward path.
    model.load_state_dict(state_dict, strict=True)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Param count: %d", param_count)

    clip = torch.zeros(1, 3, 5, 64, 64)  # 5 frames, 64x64 pixels (tiny CPU case).
    mean = torch.zeros(model.z_dim)
    std = torch.ones(model.z_dim)
    scale = [mean, 1.0 / std]
    with torch.no_grad():
        mu = model.encode(clip, scale)
        rec = model.decode(mu, scale)
    logger.info("encode: %s  decode: %s", tuple(mu.shape), tuple(rec.shape))
    logger.info("decoded value range: [%.3f, %.3f]", rec.min().item(), rec.max().item())

    with open(out_dir / "vae_roundtrip.json", "w") as f:
        json.dump(
            {
                "param_count": param_count,
                "mu_shape": list(mu.shape),
                "rec_shape": list(rec.shape),
                "rec_min": float(rec.min()),
                "rec_max": float(rec.max()),
                "rec_mean": float(rec.mean()),
                "rec_std": float(rec.std()),
            },
            f,
            indent=2,
        )

    logger.info("Wan22 VAE verification OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
