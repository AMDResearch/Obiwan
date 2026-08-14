#!/usr/bin/env python3
"""
Yoda Wan2.1 T2V generation script (unified pipeline).

Generate videos from text prompts via the unified diffusion-forcing denoise
loop (``stagger`` + ``AdditiveCFG`` + vector UniPC). Supports both single-
sequence generation and sliding-window streaming.

Loads base Wan2.1 weights (T5, VAE, DiT) from ``checkpoint.wan21_dir``, then
optionally overlays fine-tuned DiT adapter weights from a Lightning ``.ckpt``
specified in ``checkpoint.yoda_checkpoint``.

Configuration is loaded from ``yoda/config/wan21/inference.yaml``. Override any key
via Hydra CLI (run from repository root):

    python yoda/scripts/generate_yoda.py
    python yoda/scripts/generate_yoda.py inference.prompt="A cat" inference.sampling_steps=30
    python yoda/scripts/generate_yoda.py inference.sliding_window=true inference.total_frames=81
    python yoda/scripts/generate_yoda.py checkpoint.yoda_checkpoint=null
"""

import logging
import sys
import time
from pathlib import Path

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaSearchPathPlugin(SearchPathPlugin):
    """Add kenobi/configs/ so yoda model configs can reference kenobi defaults."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(provider="yoda-plugin", path=f"file://{kenobi_config_dir}")


Plugins.instance().register(YodaSearchPathPlugin)

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from yoda.models.wan21.pipeline import YodaT2V
from yoda.utils.video_io import save_video_mp4, save_frame_grid

logger = logging.getLogger("yoda.generate")


def _resolve_autocast_dtype(value):
    """Map config value to torch dtype for AMP autocast."""
    if value == "bf16":
        return torch.bfloat16
    if value == "fp16":
        return torch.float16
    return None


@hydra.main(version_base=None, config_path="../config", config_name="wan21/inference")
def main(cfg: DictConfig) -> None:
    """Run Wan2.1 T2V inference via the unified pipeline.

    All settings come from cfg (inference.yaml + CLI overrides). Run from
    repository root so ``config_path`` resolves.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    inf = cfg.inference
    ckpt = cfg.checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = _resolve_autocast_dtype(OmegaConf.select(inf, "autocast"))
    sample_solver = str(
        OmegaConf.select(inf, "sample_solver", default="unipc")
    ).lower()
    shift = float(OmegaConf.select(inf, "flow_shift", default=5.0))
    debug_finite_check = bool(
        OmegaConf.select(inf, "debug_finite_check", default=False)
    )

    # -------------------------------------------------------------------
    # Load pipeline
    # -------------------------------------------------------------------
    yoda_ckpt = OmegaConf.select(ckpt, "yoda_checkpoint")
    logger.info(
        "Loading YodaT2V (base: %s, yoda_checkpoint: %s)",
        ckpt.model_id, yoda_ckpt or "none",
    )
    pipeline = YodaT2V.from_pretrained(
        model_id=ckpt.model_id,
        checkpoint_dir=ckpt.wan21_dir,
        device=device,
        yoda_checkpoint=yoda_ckpt,
    )

    # -------------------------------------------------------------------
    # Print configuration
    # -------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("Yoda Wan2.1 T2V Inference (unified pipeline)")
    logger.info("=" * 70)
    logger.info("  Prompt:            %s", inf.prompt)
    logger.info("  Resolution:        %dx%d", inf.width, inf.height)
    logger.info("  Total frames:      %d", inf.total_frames)
    logger.info("  Stagger:           %.2f", inf.stagger)
    logger.info("  Text CFG scale:    %.1f", inf.text_cfg_scale)
    logger.info(
        "  History CFG scale: %.1f (mode=%s)",
        inf.history_cfg_scale,
        inf.history_renoising_mode,
    )
    logger.info("  Context frames:    %d", inf.context_frames)
    logger.info("  Sampling steps:    %d", inf.sampling_steps)
    logger.info("  Seed:              %d", inf.seed)
    if inf.sliding_window:
        logger.info(
            "  Sliding window:    %d frames, overlap %d",
            inf.window_frames, inf.overlap_frames,
        )
    logger.info("  Sampler:           %s (flow_shift=%.2f)", sample_solver, shift)
    logger.info("  Finite check:      %s", "on" if debug_finite_check else "off")
    logger.info("  Autocast:          %s", inf.autocast or "off")
    logger.info("=" * 70)

    # -------------------------------------------------------------------
    # Generate
    # -------------------------------------------------------------------
    t_start = time.time()

    if inf.sliding_window:
        video = pipeline.stream_generate(
            prompt=inf.prompt,
            total_frames=inf.total_frames,
            window_frames=inf.window_frames,
            overlap_frames=inf.overlap_frames,
            context_frames=inf.context_frames,
            size=(inf.width, inf.height),
            sampling_steps=inf.sampling_steps,
            text_cfg_scale=inf.text_cfg_scale,
            history_cfg_scale=inf.history_cfg_scale,
            history_renoising_mode=inf.history_renoising_mode,
            stagger=inf.stagger,
            neg_prompt=inf.neg_prompt or "",
            seed=inf.seed,
            offload_model=inf.offload_model,
            autocast_dtype=autocast_dtype,
            sample_solver=sample_solver,
            shift=shift,
            debug_finite_check=debug_finite_check,
        )
    else:
        video = pipeline.generate(
            prompt=inf.prompt,
            size=(inf.width, inf.height),
            frame_num=inf.total_frames,
            sampling_steps=inf.sampling_steps,
            text_cfg_scale=inf.text_cfg_scale,
            history_cfg_scale=inf.history_cfg_scale,
            history_renoising_mode=inf.history_renoising_mode,
            stagger=inf.stagger,
            context_frames=inf.context_frames,
            neg_prompt=inf.neg_prompt or "",
            seed=inf.seed,
            offload_model=inf.offload_model,
            autocast_dtype=autocast_dtype,
            sample_solver=sample_solver,
            shift=shift,
            debug_finite_check=debug_finite_check,
        )

    t_gen = time.time() - t_start
    logger.info("Generation took %.1fs", t_gen)

    # -------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag_val = OmegaConf.select(inf, "tag")
    tag = f"_{tag_val}" if tag_val else ""
    stagger_tag = f"stagger{int(round(inf.stagger * 10)):02d}"
    cfg_tag = f"tcfg{int(round(inf.text_cfg_scale))}_hcfg{int(round(inf.history_cfg_scale))}"
    base = f"yoda_{stagger_tag}_{cfg_tag}_s{inf.seed}_f{inf.total_frames}{tag}"

    mp4_path = out_dir / f"{base}.mp4"
    logger.info("Saving video to %s", mp4_path)
    save_video_mp4(video, str(mp4_path), fps=inf.fps)

    if inf.save_grid:
        grid_path = out_dir / f"{base}_grid.png"
        logger.info("Saving frame grid to %s", grid_path)
        save_frame_grid(video, str(grid_path), max_frames=16)

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 70)
    logger.info("Done!")
    logger.info(
        "  Video:  %s  (%d frames, %dx%d)",
        mp4_path, inf.total_frames, inf.width, inf.height,
    )
    logger.info("  Time:   %.1fs total", t_gen)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
