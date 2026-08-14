#!/usr/bin/env python3
"""
Stage 0 parity smoke: YodaWan22TI2V (unified) vs kenobi WanTI2V.

In the unified pipeline at ``stagger=0.0 + text_cfg_scale=W +
history_cfg_scale=0.0 + sample_solver='unipc'`` the Yoda pipeline
reproduces the kenobi WanTI2V semantics. The latent diff is bounded by
the integer-level vs float-linspace sigma rounding (~1e-2 latent atol
over 50 steps; see design doc section 4.4).

The Stage 0 gate after the unification refactor is:

    allclose at parity.atol (default 5e-2)  AND  exit code 0

Usage:

    python yoda/scripts/parity_smoke.py --config-name=wan22/inference_parity

To vary tolerances:

    python yoda/scripts/parity_smoke.py --config-name=wan22/inference_parity parity.atol=1e-1
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaWan22ParitySearchPathPlugin(SearchPathPlugin):
    """Expose kenobi/configs/ so the Wan2.2 model sub-configs resolve."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(
            provider="yoda-wan22-parity-plugin", path=f"file://{kenobi_config_dir}"
        )


Plugins.instance().register(YodaWan22ParitySearchPathPlugin)

import hydra
import torch
import torchvision
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger("yoda.parity_smoke")


def _load_i2v_image(path: str) -> torch.Tensor:
    """Load an RGB image with a PIL fallback for torchvision builds that
    ship without libjpeg/libpng support (some cluster software stacks)."""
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
    """Short-circuit the VAE decode so ``generate()`` returns the pre-decode
    latent tensor instead. The latent is reshaped to ``[1, C, T, H, W]`` to
    match the video-shape contract downstream consumers expect.
    """
    def _latent_passthrough(latent, offload_model, park_dit=False):
        # latent: [C, T, H, W] per-sample (kenobi convention inside _run_denoise).
        if latent.dim() == 4:
            latent = latent.unsqueeze(0)
        return latent.detach().float().cpu()

    pipeline._decode_to_video = _latent_passthrough


def _resolve_autocast_dtype(value):
    """Map a config string token to a torch dtype for AMP autocast.

    Mirrors ``yoda.scripts.generate_yoda_wan22._resolve_autocast_dtype``.
    The yoda WAN22 pipeline now consumes ``autocast_dtype`` as a config
    knob (PR #62 / #63); pre-refactor it was hardcoded to bf16. Pass
    ``"bf16"`` here for kenobi parity (kenobi WanTI2V wraps its denoise
    loop in ``amp.autocast(device_type=..., dtype=bfloat16)``
    unconditionally). ``None`` => no autocast on the yoda side, which
    will surface as a bf16-vs-fp32 dtype mismatch at the DiT
    text_embedding Linear and break the gate.
    """
    if value in ("bf16", "bfloat16"):
        return torch.bfloat16
    if value in ("fp16", "float16"):
        return torch.float16
    return None


def _run_yoda(cfg: DictConfig, image: torch.Tensor) -> torch.Tensor:
    from yoda.models.wan22.pipeline import YodaWan22TI2V

    logger.info(">>> Building YodaWan22TI2V...")
    pipeline = YodaWan22TI2V(cfg.model)
    _patch_decode_to_return_latent(pipeline)

    inf = cfg.inference
    size = _parse_size(inf.size)
    autocast_value = OmegaConf.select(inf, "autocast")
    autocast_dtype = _resolve_autocast_dtype(autocast_value)
    logger.info(">>> Running YodaWan22TI2V.generate() for parity latent (autocast=%s -> %s)",
                autocast_value, autocast_dtype)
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
        autocast_dtype=autocast_dtype,
    )
    logger.info("    yoda latent done in %.1fs; shape=%s", time.time() - t0, tuple(latent.shape))

    # Release before building the kenobi pipeline.
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent


def _run_kenobi(cfg: DictConfig, image: torch.Tensor) -> torch.Tensor:
    from kenobi.models.wan22.ti2v import WanTI2V

    logger.info(">>> Building kenobi WanTI2V...")
    pipeline = WanTI2V(cfg.model)
    _patch_decode_to_return_latent(pipeline)

    inf = cfg.inference
    size = _parse_size(inf.size)
    logger.info(">>> Running WanTI2V.generate() for parity latent")
    t0 = time.time()
    # kenobi WanTI2V keeps the legacy guide_scale signature; the unified
    # pipeline's text_cfg_scale carries the same numeric meaning.
    latent = pipeline.generate(
        input_prompt=str(inf.prompt),
        image=image,
        size=size,
        max_area=int(inf.max_area),
        frame_num=int(inf.frame_num),
        shift=float(inf.flow_shift),
        sample_solver=str(inf.sample_solver),
        sampling_steps=int(inf.sampling_steps),
        guide_scale=float(inf.text_cfg_scale),
        neg_prompt=str(inf.neg_prompt or ""),
        seed=int(inf.seed),
        offload_model=bool(inf.offload_model),
    )
    logger.info("    kenobi latent done in %.1fs; shape=%s", time.time() - t0, tuple(latent.shape))

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent


def _diff_tensors(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> dict:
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
    # Relative-error diagnostic (guard against divide-by-zero with eps).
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


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="wan22/inference_parity",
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
            f"Only compare_stage='latent' is supported today; got {compare_stage!r}. "
            "Video-stage compare is tracked as Stage 4 follow-up."
        )

    inf = cfg.inference
    image_path = inf.image_path
    if image_path is None or str(image_path).strip() in ("", "null", "None"):
        raise ValueError("parity smoke requires an I2V image (check inference.image_path)")

    logger.info("=" * 70)
    logger.info("Yoda Wan2.2 TI2V-5B - Stage 0 parity smoke")
    logger.info("=" * 70)
    logger.info("  Prompt:            %s", inf.prompt)
    logger.info("  Image path:        %s", inf.image_path)
    logger.info("  Frame num:         %d @ %d fps", inf.frame_num, inf.fps)
    logger.info("  Steps:             %d  (solver=%s, shift=%.2f)",
                inf.sampling_steps, inf.sample_solver, inf.flow_shift)
    logger.info("  Seed:              %d", inf.seed)
    logger.info("  Tolerance:         atol=%g, rtol=%g", atol, rtol)
    logger.info("  Compare stage:     %s", compare_stage)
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

    if not diff.get("shape_match", False):
        logger.error("SHAPE MISMATCH -- parity cannot be established.")
        sys.exit(2)
    if not diff["allclose_at_atol"]:
        logger.error(
            "PARITY FAILED: max_abs_diff=%g > atol=%g. Gate NOT satisfied.",
            diff["max_abs_diff"], atol,
        )
        sys.exit(3)
    logger.info("PARITY PASSED (allclose atol=%g, rtol=%g). Stage 0 gate satisfied.",
                atol, rtol)


if __name__ == "__main__":
    main()
