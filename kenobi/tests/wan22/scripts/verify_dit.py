"""
Standalone Wan2.2 DiT sharded-safetensors load + single-forward verifier.

Used by ``experiments/validate_wan22_dit.yaml``. Exits non-zero on any missing
/ unexpected / shape-mismatched key; writes a JSON audit to
``<run_dir>/output/dit_key_audit.json``.

This verifier intentionally runs a tiny-seq-len forward so the time / memory
footprint on a single large-HBM GPU stays small (~30 minutes wall-clock including load).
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

from kenobi.models.wan21.dit.model import load_diffusion_pytorch_state_dict  # noqa: E402
from kenobi.models.wan22.dit.backbone import Wan22DiTBackbone  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CKPT_DIR = project_root / "models/wan22/Wan2.2-TI2V-5B"


def _run_dir() -> Path:
    env = os.environ.get("HYPERDRIVE_RUN_DIR")
    if env:
        return Path(env)
    return Path.cwd()


def main() -> int:
    ckpt_dir = Path(os.environ.get("WAN22_DIT_DIR", str(DEFAULT_CKPT_DIR)))
    if not ckpt_dir.is_dir():
        logger.error("DiT checkpoint dir not found at %s", ckpt_dir)
        return 2

    logger.info("Loading sharded DiT weights from: %s", ckpt_dir)
    state_dict, source = load_diffusion_pytorch_state_dict(ckpt_dir)
    logger.info("Loaded %d tensors from %s", len(state_dict), source)

    # Build the model on CPU first so we can audit keys without any HBM pressure.
    model = Wan22DiTBackbone(attention_type="sdpa")
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    missing = ckpt_keys - model_keys
    unexpected = model_keys - ckpt_keys

    shape_mismatch = []
    our_sd = model.state_dict()
    for k in model_keys & ckpt_keys:
        if our_sd[k].shape != state_dict[k].shape:
            shape_mismatch.append(
                {
                    "key": k,
                    "model": list(our_sd[k].shape),
                    "ckpt": list(state_dict[k].shape),
                }
            )

    param_count = sum(p.numel() for p in model.parameters())

    logger.info("Model keys: %d", len(model_keys))
    logger.info("Ckpt keys:  %d", len(ckpt_keys))
    logger.info("Missing:    %d", len(missing))
    logger.info("Unexpected: %d", len(unexpected))
    logger.info("Shape mismatches: %d", len(shape_mismatch))
    logger.info("Param count: %d", param_count)

    out_dir = _run_dir() / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "dit_key_audit.json"
    with open(audit_path, "w") as f:
        json.dump(
            {
                "source": source,
                "model_key_count": len(model_keys),
                "ckpt_key_count": len(ckpt_keys),
                "param_count": param_count,
                "missing": sorted(missing),
                "unexpected": sorted(unexpected),
                "shape_mismatch": shape_mismatch,
            },
            f,
            indent=2,
        )
    logger.info("Wrote %s", audit_path)

    if missing or unexpected or shape_mismatch:
        logger.error("Wan22 DiT key verification FAILED")
        return 1

    model.load_state_dict(state_dict, strict=True)
    logger.info("Wan22 DiT strict load OK")

    # Reasonable param count gate.
    if not (4.5e9 <= param_count <= 5.5e9):
        logger.error(
            "Unexpected DiT parameter count %d (expected ~5.0B)", param_count
        )
        return 3

    # Tiny forward pass to exercise the per-token modulation path.
    # Single-sample latent [48, 2, 4, 4] -> 8 tokens after patch_embedding (1,2,2).
    #
    # The real inference pipeline always wraps forward in ``amp.autocast(...)``
    # with the model's dtype so Linear inputs are auto-cast back to bf16 even
    # after the fp32 modulation path. The same wrap is needed here.
    if torch.cuda.is_available():
        model = model.to("cuda", dtype=torch.bfloat16).eval()
        device = torch.device("cuda")
        dtype = torch.bfloat16
        autocast_dev = "cuda"
    else:
        model = model.eval()
        device = torch.device("cpu")
        dtype = torch.float32
        autocast_dev = "cpu"
    x = [torch.randn(48, 2, 4, 4, device=device, dtype=dtype)]
    seq_len = 2 * 2 * 2  # F=2, H/2=2, W/2=2.
    t = torch.tensor([500], device=device)
    ctx = [torch.randn(64, 4096, device=device, dtype=dtype)]
    with torch.no_grad(), torch.amp.autocast(device_type=autocast_dev, dtype=dtype):
        out = model(x=x, t=t, context=ctx, seq_len=seq_len)
    assert len(out) == 1 and out[0].shape == (48, 2, 4, 4), out[0].shape
    logger.info("Single-step forward OK: out[0] shape=%s", tuple(out[0].shape))

    with open(out_dir / "dit_forward.json", "w") as f:
        json.dump(
            {
                "input_shape": list(x[0].shape),
                "seq_len": seq_len,
                "output_shape": list(out[0].shape),
                "output_mean": float(out[0].float().mean()),
                "output_std": float(out[0].float().std()),
            },
            f,
            indent=2,
        )

    logger.info("Wan22 DiT verification OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
