"""Parity smoke template for the G0 gate.

Drives two pipelines side-by-side with identical seed / prompt / image
/ config and compares the pre-VAE-decode latents. Writes
``parity_diff.json`` with ``max_abs_diff``, ``allclose_at_atol``, and
shape diagnostics; sets the exit code so a CI / Hyperdrive gate can
key on it.

Copy this template into your repo (e.g. ``your_repo/scripts/
parity_smoke.py``) and customize the four ``EDIT-ME`` blocks:

1. The Hydra search path plugin (point at your project configs).
2. The "yoda side" pipeline import (your unified pipeline).
3. The "kenobi side" pipeline import (your reference baseline).
4. The image loader (the libjpeg PIL fallback below is recommended).

Then create a matching ``inference_parity_*.yaml`` Hydra config (see
:doc:`templates/staged_gates_template.yaml` for the full pattern).

Reference implementation:
:file:`yoda/scripts/parity_smoke.py` in obiwan (Wan2.2).
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import hydra
import torch
import torchvision
from omegaconf import DictConfig

# ===========================================================================
# EDIT-ME 1: register your repo's config search path so Hydra resolves
# nested sub-configs (e.g. model/, training/) from a separate location.
# Skip this block if all your configs live next to inference_parity_*.yaml.
# ===========================================================================

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class ParitySearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        # EDIT-ME: point at your project's nested config directory.
        config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(
            provider="parity-plugin",
            path=f"file://{config_dir}",
        )


Plugins.instance().register(ParitySearchPathPlugin)

logger = logging.getLogger("parity_smoke")


# ===========================================================================
# Image loader with libjpeg fallback (inference skill Gotcha #4)
# ===========================================================================

def _load_i2v_image(path: str) -> torch.Tensor:
    """Load an RGB image as ``[1, 3, H, W]`` float tensor in roughly
    ``[-1, 1]``. Falls back to PIL if torchvision lacks libjpeg/libpng
    (common on some ROCm clusters)."""
    try:
        img = torchvision.io.read_image(
            str(path), mode=torchvision.io.ImageReadMode.RGB
        )
    except RuntimeError as exc:
        if "libjpeg" not in str(exc) and "libpng" not in str(exc):
            raise
        from PIL import Image
        import numpy as np
        with Image.open(str(path)) as pil_img:
            arr = np.asarray(pil_img.convert("RGB"))
        img = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    x = img.float() / 255.0
    x = x * 2.0 - 1.0
    return x.unsqueeze(0)


def _parse_size(size) -> tuple:
    """Accept ``"WxH"``, ``"W*H"``, tuple, or OmegaConf list."""
    if isinstance(size, (tuple, list)):
        return (int(size[0]), int(size[1]))
    if isinstance(size, str):
        sep = "*" if "*" in size else ("x" if "x" in size else None)
        if sep is None:
            raise ValueError(f"Unrecognized size format: {size!r}")
        w, h = size.split(sep)
        return (int(w), int(h))
    raise TypeError(f"Unsupported size type: {type(size)}")


def _patch_decode_to_return_latent(pipeline) -> None:
    """Short-circuit the VAE decode so ``generate()`` returns the
    pre-decode latent tensor instead. The latent is reshaped to
    ``[1, C, T, H, W]`` to match the video-shape contract downstream
    consumers expect.

    Compares cleaner than post-VAE pixel diffs (VAE rounds, AMP varies,
    pixel space is large).
    """
    def _latent_passthrough(latent, offload_model, park_dit=False):
        if latent.dim() == 4:
            latent = latent.unsqueeze(0)
        return latent.detach().float().cpu()

    pipeline._decode_to_video = _latent_passthrough


# ===========================================================================
# EDIT-ME 2: drive the "yoda side" — your unified pipeline.
# ===========================================================================

def _run_yoda(cfg: DictConfig, image: torch.Tensor) -> torch.Tensor:
    """Run the unified pipeline at the parity-smoke settings and return
    the pre-VAE latent."""
    # EDIT-ME: import your unified pipeline class.
    from your_repo.models.pipeline_yourmodel import YourUnifiedPipeline

    logger.info(">>> Building unified pipeline...")
    pipeline = YourUnifiedPipeline(cfg.model)
    _patch_decode_to_return_latent(pipeline)

    inf = cfg.inference
    size = _parse_size(inf.size)
    logger.info(">>> Running unified.generate() for parity latent")
    t0 = time.time()
    latent = pipeline.generate(
        input_prompt=str(inf.prompt),
        image=image,
        size=size,
        max_area=int(inf.max_area),
        frame_num=int(inf.frame_num),
        shift=float(inf.flow_shift),
        sample_solver=str(inf.sample_solver),
        sampling_steps=int(inf.sampling_steps),
        text_cfg_scale=float(inf.text_cfg_scale),
        history_cfg_scale=float(inf.history_cfg_scale),
        history_renoising_mode=str(inf.history_renoising_mode),
        stagger=float(inf.stagger),
        neg_prompt=str(inf.neg_prompt or ""),
        seed=int(inf.seed),
        offload_model=bool(inf.offload_model),
        context_frames=int(inf.context_frames),
    )
    logger.info("    yoda latent done in %.1fs; shape=%s",
                time.time() - t0, tuple(latent.shape))

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent


# ===========================================================================
# EDIT-ME 3: drive the "kenobi side" — your reference baseline pipeline.
# This should be the "before" of your refactor: scalar UniPC + plain
# text-CFG, no DF wrapping. Same prompt, same image, same seed.
# ===========================================================================

def _run_kenobi(cfg: DictConfig, image: torch.Tensor) -> torch.Tensor:
    """Run the reference baseline at kenobi-equivalent settings and
    return the pre-VAE latent."""
    # EDIT-ME: import your reference baseline class.
    from your_repo.models.reference_baseline import YourBaselinePipeline

    logger.info(">>> Building reference baseline...")
    pipeline = YourBaselinePipeline(cfg.model)
    _patch_decode_to_return_latent(pipeline)

    inf = cfg.inference
    size = _parse_size(inf.size)
    logger.info(">>> Running baseline.generate() for parity latent")
    t0 = time.time()
    # The baseline's kwargs may use the legacy names (guide_scale,
    # scheduling_mode, ...). text_cfg_scale maps to guide_scale, and
    # stagger=0.0 maps to scheduling_mode="full_sequence".
    latent = pipeline.generate(
        input_prompt=str(inf.prompt),
        image=image,
        size=size,
        max_area=int(inf.max_area),
        frame_num=int(inf.frame_num),
        shift=float(inf.flow_shift),
        sample_solver=str(inf.sample_solver),
        sampling_steps=int(inf.sampling_steps),
        guide_scale=float(inf.text_cfg_scale),   # alias for text-CFG
        neg_prompt=str(inf.neg_prompt or ""),
        seed=int(inf.seed),
        offload_model=bool(inf.offload_model),
    )
    logger.info("    kenobi latent done in %.1fs; shape=%s",
                time.time() - t0, tuple(latent.shape))

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent


# ===========================================================================
# Diff math (do not edit)
# ===========================================================================

def _diff_tensors(
    a: torch.Tensor,
    b: torch.Tensor,
    atol: float,
    rtol: float,
) -> dict:
    if a.shape != b.shape:
        return dict(
            shape_match=False,
            yoda_shape=tuple(a.shape),
            kenobi_shape=tuple(b.shape),
            allclose_at_atol=False,
        )
    a32 = a.detach().float().cpu()
    b32 = b.detach().float().cpu()
    diff = (a32 - b32).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = b32.abs().max().clamp_min(1e-8)
    max_rel = float((diff.max() / denom).item())
    allclose_at_atol = torch.allclose(a32, b32, atol=atol, rtol=rtol)
    return dict(
        shape_match=True,
        shape=tuple(a32.shape),
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_diff=max_rel,
        allclose_at_atol=bool(allclose_at_atol),
        atol=atol,
        rtol=rtol,
    )


# ===========================================================================
# Hydra entry point
# ===========================================================================

@hydra.main(
    version_base=None,
    config_path="../config",                 # EDIT-ME if your config dir differs
    config_name="inference_parity_yourmodel", # EDIT-ME to your config name
)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parity = cfg.parity
    atol = float(parity.atol)
    rtol = float(parity.rtol)
    compare_stage = str(parity.compare_stage)
    if compare_stage != "latent":
        raise NotImplementedError(
            f"Only compare_stage='latent' is supported; got {compare_stage!r}"
        )

    inf = cfg.inference
    image_path = inf.image_path
    if image_path is None or str(image_path).strip() in ("", "null", "None"):
        raise ValueError(
            "parity smoke requires an I2V image (check inference.image_path)"
        )

    logger.info("=" * 70)
    logger.info("Parity smoke")
    logger.info("=" * 70)
    logger.info("  Prompt:            %s", inf.prompt)
    logger.info("  Image path:        %s", inf.image_path)
    logger.info("  Frame num:         %d", inf.frame_num)
    logger.info("  Steps:             %d  (solver=%s, shift=%.2f)",
                inf.sampling_steps, inf.sample_solver, inf.flow_shift)
    logger.info("  Seed:              %d", inf.seed)
    logger.info("  Tolerance:         atol=%g, rtol=%g", atol, rtol)
    logger.info("=" * 70)

    image = _load_i2v_image(image_path)

    t0 = time.time()
    yoda_latent = _run_yoda(cfg, image)
    yoda_time = time.time() - t0

    t1 = time.time()
    kenobi_latent = _run_kenobi(cfg, image)
    kenobi_time = time.time() - t1

    logger.info("Yoda:    %.1fs", yoda_time)
    logger.info("Kenobi:  %.1fs", kenobi_time)

    diff = _diff_tensors(yoda_latent, kenobi_latent, atol=atol, rtol=rtol)
    logger.info("Diff: %s", json.dumps(diff, indent=2))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "parity_diff.json"
    payload = {
        "yoda_runtime_s": yoda_time,
        "kenobi_runtime_s": kenobi_time,
        "compare_stage": compare_stage,
        "config": {
            "sampling_steps": int(inf.sampling_steps),
            "frame_num": int(inf.frame_num),
            "seed": int(inf.seed),
            "flow_shift": float(inf.flow_shift),
            "sample_solver": str(inf.sample_solver),
            "stagger": float(inf.stagger),
            "text_cfg_scale": float(inf.text_cfg_scale),
            "history_cfg_scale": float(inf.history_cfg_scale),
            "history_renoising_mode": str(inf.history_renoising_mode),
            "prompt": str(inf.prompt),
            "image_path": str(inf.image_path),
        },
        **diff,
    }
    with out_path.open("w") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Wrote %s", out_path)

    # Exit codes for CI / Hyperdrive gating:
    #  0 = parity passed
    #  2 = shape mismatch (gross structural bug)
    #  3 = parity failed at the configured atol
    if not diff.get("shape_match", False):
        logger.error("SHAPE MISMATCH -- parity cannot be established.")
        sys.exit(2)
    if not diff["allclose_at_atol"]:
        logger.error(
            "PARITY FAILED: max_abs_diff=%g > atol=%g. Gate NOT satisfied.",
            diff["max_abs_diff"], atol,
        )
        sys.exit(3)
    logger.info(
        "PARITY PASSED (allclose atol=%g, rtol=%g). Gate satisfied.",
        atol, rtol,
    )


if __name__ == "__main__":
    main()
