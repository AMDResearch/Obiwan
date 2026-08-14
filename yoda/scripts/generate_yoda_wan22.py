#!/usr/bin/env python3
"""
Yoda Wan2.2 TI2V-5B generation script.

Image + text -> video via ``yoda.models.pipeline_wan22.YodaWan22TI2V``. The
pipeline routes its denoise loop through ``Wan22TI2VDFAdapter`` so the
diffusion-forcing surface is in place for Stages 1-3; Stage 0 runs in
full_sequence + context_frames=1 mode (bit-parity with kenobi's
WanTI2V._i2v by design).

Mirrors ``yoda/scripts/generate_yoda.py`` in structure (Hydra plugin that
adds kenobi/configs to the search path; Hydra main). Run from repository
root:

    python yoda/scripts/generate_yoda_wan22.py
    python yoda/scripts/generate_yoda_wan22.py inference.prompt="A cat..."
    python yoda/scripts/generate_yoda_wan22.py --config-name=wan22/inference_parity

To dump the resolved config without running:

    python yoda/scripts/generate_yoda_wan22.py --cfg job
    python yoda/scripts/generate_yoda_wan22.py --cfg job --config-name=wan22/inference_parity
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaWan22SearchPathPlugin(SearchPathPlugin):
    """Expose kenobi/configs/ so Wan2.2 model sub-configs resolve via Hydra defaults."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(
            provider="yoda-wan22-plugin", path=f"file://{kenobi_config_dir}"
        )


Plugins.instance().register(YodaWan22SearchPathPlugin)

import hydra
import torch
import torchvision
from omegaconf import DictConfig, OmegaConf

from yoda.models.wan22.pipeline import YodaWan22TI2V

logger = logging.getLogger("yoda.generate_wan22")


def _resolve_autocast_dtype(value):
    """Map config value to torch dtype for AMP autocast.

    Mirrors :func:`yoda.scripts.generate_yoda._resolve_autocast_dtype`.
    Used to translate the string token in
    ``wan22/inference.yaml::inference.autocast`` into a torch dtype that
    ``YodaWan22TI2V.generate`` / ``stream_generate`` pass to the
    pipeline's ``_denoise_autocast_context`` helper.

    Accepts ``"bf16"`` or ``"bfloat16"`` (both -> torch.bfloat16) and
    ``"fp16"`` or ``"float16"`` (both -> torch.float16) so callers can
    use either short or long form. Anything else (incl. ``null``)
    returns ``None`` = no autocast.
    """
    if value in ("bf16", "bfloat16"):
        return torch.bfloat16
    if value in ("fp16", "float16"):
        return torch.float16
    return None


def _load_i2v_image(path: str) -> torch.Tensor:
    """Load an RGB image as ``[1, 3, H, W]`` float tensor in roughly ``[-1, 1]``.

    Matches ``main.load_i2v_conditioning_image`` so parity with kenobi's CLI
    image-loading path is preserved. Falls back to PIL if
    ``torchvision.io.read_image`` is unavailable on the target stack
    (some clusters ship a torchvision build without libjpeg/libpng).
    """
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


def _save_video(video_tensor: torch.Tensor, output_path: Path, fps: int) -> None:
    """Write ``[1, 3, F, H, W]`` video tensor to MP4 via imageio.

    Intentionally mirrors ``main.save_video`` so Stage 1+ video outputs are
    comparable frame-for-frame with kenobi's I2V.
    """
    import imageio

    video_tensor = video_tensor.clamp(-1, 1)
    if video_tensor.dim() == 5:
        video_tensor = video_tensor[0]  # [3, F, H, W]

    frames = torch.stack(
        [
            torchvision.utils.make_grid(
                frame, nrow=1, normalize=True, value_range=(-1, 1)
            )
            for frame in video_tensor.unbind(1)
        ],
        dim=1,
    ).permute(1, 2, 3, 0)
    frames = (frames * 255).type(torch.uint8).cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output_path), fps=fps, codec="libx264", quality=8
    )
    for frame in frames.numpy():
        writer.append_data(frame)
    writer.close()


def _parse_size(size) -> tuple:
    """Accept ``"WxH"``, ``"W*H"``, tuple, or OmegaConf list."""
    if isinstance(size, (tuple, list)):
        return (int(size[0]), int(size[1]))
    if isinstance(size, str):
        if "*" in size:
            w, h = size.split("*")
        elif "x" in size:
            w, h = size.split("x")
        else:
            raise ValueError(f"Unrecognized size format: {size!r}")
        return (int(w), int(h))
    raise TypeError(f"Unsupported size type: {type(size)}")


@hydra.main(
    version_base=None, config_path="../config", config_name="wan22/inference"
)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    inf = cfg.inference
    ckpt = cfg.checkpoint
    size = _parse_size(inf.size)

    logger.info("=" * 70)
    logger.info("Yoda Wan2.2 TI2V-5B Inference")
    logger.info("=" * 70)
    logger.info("  Prompt:            %s", inf.prompt)
    logger.info("  Image path:        %s", inf.image_path)
    logger.info("  Resolution:        %dx%d (snapped by pipeline)", size[0], size[1])
    logger.info("  Frame num:         %d (fps=%d)", inf.frame_num, inf.fps)
    logger.info("  Schedule:          stagger=%.2f (context_frames=%d)",
                float(inf.stagger), inf.context_frames)
    logger.info("  Sampling steps:    %d (solver=%s, shift=%.2f)",
                inf.sampling_steps, inf.sample_solver, inf.flow_shift)
    logger.info("  Text CFG scale:    %.1f", float(inf.text_cfg_scale))
    logger.info("  History CFG scale: %.1f (renoising_mode=%s)",
                float(inf.history_cfg_scale), inf.history_renoising_mode)
    logger.info("  Seed:              %d", inf.seed)
    logger.info("  Offload:           %s", inf.offload_model)
    autocast_value = OmegaConf.select(inf, "autocast")
    autocast_dtype = _resolve_autocast_dtype(autocast_value)
    logger.info("  Autocast:          %s (-> %s)",
                autocast_value, autocast_dtype)
    if inf.sliding_window:
        logger.info("  Sliding window:    %d frames, overlap %d",
                    inf.window_frames, inf.overlap_frames)
    logger.info("=" * 70)

    if not (0.0 <= float(inf.stagger) <= 1.0):
        raise ValueError(
            f"inference.stagger must be in [0.0, 1.0]; got {inf.stagger!r}."
        )

    # Image loading (I2V only; pipeline currently requires an image).
    image_path = inf.image_path
    if image_path is None or str(image_path).strip() in ("", "null", "None"):
        raise NotImplementedError(
            "Stage 0 pipeline requires an I2V image; T2V is deferred."
        )
    image_tensor = _load_i2v_image(image_path)

    # Build pipeline. Optionally overlay a Yoda v2 LoRA adapter (HG-aware);
    # null/unset preserves the base-weights inference path unchanged.
    lora_ckpt = OmegaConf.select(cfg, "checkpoint.yoda_lora_checkpoint", default=None)
    if lora_ckpt is not None and str(lora_ckpt).strip() in ("", "null", "None"):
        lora_ckpt = None
    logger.info(
        "Loading YodaWan22TI2V (model_id=%s, lora=%s)...",
        ckpt.model_id, lora_ckpt,
    )
    pipeline = YodaWan22TI2V(cfg.model, lora_checkpoint=lora_ckpt)

    t_start = time.time()
    if bool(inf.sliding_window):
        total_frames = int(OmegaConf.select(inf, "total_frames", default=inf.frame_num))
        boundary_log = Path(cfg.output_dir) / "boundary_frames_check.json"
        logger.info("Streaming mode: total_frames=%d, window_frames=%d, boundary_log=%s",
                    total_frames, int(inf.window_frames), boundary_log)
        video = pipeline.stream_generate(
            input_prompt=inf.prompt,
            image=image_tensor,
            total_frames=total_frames,
            window_frames=int(inf.window_frames),
            size=size,
            max_area=int(inf.max_area),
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
            boundary_log_path=boundary_log,
            autocast_dtype=autocast_dtype,
        )
    else:
        video = pipeline.generate(
            input_prompt=inf.prompt,
            image=image_tensor,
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
    t_gen = time.time() - t_start
    logger.info("Generation took %.1fs", t_gen)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{inf.tag}" if inf.tag else ""
    stagger_label = f"stagger{int(round(float(inf.stagger) * 10)):02d}"
    base = f"yoda_wan22_{stagger_label}_s{inf.seed}_f{inf.frame_num}{tag}"
    mp4_path = out_dir / f"{base}.mp4"
    logger.info("Saving video to %s", mp4_path)
    _save_video(video, mp4_path, fps=int(inf.fps))

    logger.info("Done in %.1fs total. Output: %s", t_gen, mp4_path)


if __name__ == "__main__":
    main()
