"""
WAN Text-to-Video / Image-to-Video - Hydra CLI Entry Point

Uses Hydra's @hydra.main pattern: default config is ``kenobi/configs/config_t2v_1.3b.yaml``
(T2V-1.3B). Switch app configs with ``--config-name=...`` (e.g. ``config_t2v_14b``,
``config_i2v_14b``, ``config_ti2v_5b``).

Quick Start (T2V 1.3B default):
    python main.py
    python main.py --config-name=config_t2v_1.3b

T2V 14B:
    python main.py +model=want2v_t2v_14b prompt="A short test" frame_num=17 sampling_steps=10
    python main.py --config-name=config_t2v_14b

I2V 14B (Wan2.1):
    python main.py --config-name=config_i2v_14b
    python main.py --config-name=config_i2v_14b image_path=/path/to/first_frame.jpg

TI2V 5B (Wan2.2):
    python main.py --config-name=config_ti2v_5b
    python main.py --config-name=config_ti2v_5b image_path=null  # T2V-only mode
"""

import os
import sys
import torch
import logging
import imageio
import numpy as np
import torchvision
from PIL import Image
from pathlib import Path

# Project setup (before Hydra so path is stable)
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import hydra
from omegaconf import DictConfig, OmegaConf

from kenobi.models import WANT2V, WANI2V
from kenobi.models.wan22 import WanTI2V
from kenobi.utils.wan21_utils import download_wan21_model
from kenobi.utils.wan22_utils import download_wan22_model

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

TARGET_WANT2V = "kenobi.models.wan21.want2v.WANT2V"
TARGET_WANI2V = "kenobi.models.wan21.wani2v.WANI2V"
TARGET_WANTI2V_V22 = "kenobi.models.wan22.ti2v.WanTI2V"


def _materialize_seed(cfg: DictConfig) -> None:
    """Normalize ``cfg.seed`` to a non-negative int for torch + pipelines.

    Config may request a fresh PyTorch seed each run via:
    - ``seed: random`` or ``seed: auto`` (string, case-insensitive)
    - ``seed: -1`` (or any negative int), matching pipeline ``seed < 0`` convention

    The chosen value is written back to ``cfg`` so logs, output filenames, and
    ``pipeline.generate(..., seed=cfg.seed)`` all see the same integer.
    """
    raw = OmegaConf.select(cfg, "seed", default=None)
    if raw is None:
        raise ValueError(
            "Config is missing `seed`. Set an integer (e.g. 42), or use -1 / "
            "'random' / 'auto' for a PyTorch-chosen seed (see torch.seed())."
        )
    if isinstance(raw, bool):
        raise ValueError(
            "Invalid `seed`: boolean (YAML 1.1 quirk). Use an integer, or the "
            "string random / auto, or -1 — not true/false."
        )

    pick_torch = False
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in ("random", "auto"):
            pick_torch = True
            resolved = None
        else:
            try:
                resolved = int(raw, 10)
            except ValueError as e:
                raise ValueError(
                    f"Invalid `seed` string {raw!r}. Use an integer, random, or auto."
                ) from e
            if resolved < 0:
                pick_torch = True
    else:
        resolved = int(raw)
        if resolved < 0:
            pick_torch = True

    if pick_torch:
        resolved = int(torch.seed())

    OmegaConf.update(cfg, "seed", resolved, merge=False)


def setup_environment():
    """Set up environment variables for optimal GPU performance."""
    os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    os.environ["BUILD_TYPE"] = "rocm"


def save_video(video_tensor, output_path, fps=16):
    """Save video tensor to MP4 file."""
    video_tensor = video_tensor.clamp(-1, 1)
    frames = torch.stack([
        torchvision.utils.make_grid(frame, nrow=1, normalize=True, value_range=(-1, 1))
        for frame in video_tensor.unbind(2)
    ], dim=1).permute(1, 2, 3, 0)
    frames = (frames * 255).type(torch.uint8).cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8)
    for frame in frames.numpy():
        writer.append_data(frame)
    writer.close()


def load_i2v_conditioning_image(path: Path) -> torch.Tensor:
    """Load RGB image as float tensor ``[1, 3, H, W]`` in approximately ``[-1, 1]``.

    Uses Pillow so we are independent of how ``torchvision`` was built. The
    ROCm wheel builds used on some clusters are missing libjpeg, which makes
    ``torchvision.io.read_image`` fail on JPEGs. Pillow handles JPEG, PNG,
    WebP, etc. without that constraint and applies any EXIF-orientation
    transform implicitly via :func:`PIL.ImageOps.exif_transpose`.
    """
    from PIL import ImageOps

    with Image.open(str(path)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.array(im, dtype=np.uint8)  # H, W, 3 (writable copy; PIL views are read-only)
    x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # 3, H, W
    x = x * 2.0 - 1.0
    return x.unsqueeze(0)


@hydra.main(version_base=None, config_path=str(project_root / "kenobi" / "configs"), config_name="config_t2v_1.3b")
def main(cfg: DictConfig) -> None:
    """Main video generation pipeline. Config is injected by Hydra and overridable from CLI."""
    model_target = OmegaConf.select(cfg, "model._target_", default="")
    is_i2v_wan21 = model_target == TARGET_WANI2V
    is_ti2v_wan22 = model_target == TARGET_WANTI2V_V22

    # For Wan2.2 TI2V, image_path being null triggers T2V mode; otherwise I2V.
    uses_image = is_i2v_wan21
    if is_ti2v_wan22:
        raw_ip = OmegaConf.select(cfg, "image_path", default=None)
        uses_image = raw_ip is not None and str(raw_ip).strip() not in ("", "null", "None")

    if is_ti2v_wan22:
        mode_label = (
            "Wan2.2 Image-to-Video (TI2V-5B)"
            if uses_image
            else "Wan2.2 Text-to-Video (TI2V-5B)"
        )
        logger.info("╔════════════════════════════════════════════════════════════╗")
        logger.info(f"║  {mode_label:<56}  ║")
        logger.info("╚════════════════════════════════════════════════════════════╝")
    elif is_i2v_wan21:
        logger.info("╔════════════════════════════════════════════════════════════╗")
        logger.info("║     WAN2.1 Image-to-Video Generation (Kenobi, I2V-14B)     ║")
        logger.info("╚════════════════════════════════════════════════════════════╝")
    else:
        logger.info("╔════════════════════════════════════════════════════════════╗")
        logger.info("║        WAN2.1 Text-to-Video Generation (Kenobi)            ║")
        logger.info("╚════════════════════════════════════════════════════════════╝")
    logger.info("")

    setup_environment()

    # Resolve paths from config (relative to project root; Hydra may change CWD)
    checkpoint_dir = project_root / cfg.model.checkpoint_dir
    output_dir = project_root / cfg.output_dir

    if "*" in cfg.size:
        width, height = map(int, cfg.size.split("*"))
        size = (width, height)
    else:
        size = (832, 480)

    offload_model = bool(OmegaConf.select(cfg, "offload_model", default=False))
    guide_scale = float(OmegaConf.select(cfg, "guide_scale", default=5.0))
    neg_prompt = str(OmegaConf.select(cfg, "neg_prompt", default=""))

    _materialize_seed(cfg)

    # Download model if needed (Wan2.1 vs Wan2.2 dispatch).
    if not checkpoint_dir.exists() or not any(checkpoint_dir.iterdir()):
        logger.info("📦 Model checkpoint not found. Downloading from Hugging Face (size depends on model; one-time)...")
        logger.info(f"   This will be saved to: {checkpoint_dir}")
        logger.info("")
        try:
            model_id = cfg.model.model_id
            if is_ti2v_wan22:
                checkpoint_dir = download_wan22_model(model_id=model_id, local_dir=checkpoint_dir, force_download=False)
            else:
                checkpoint_dir = download_wan21_model(model_id=model_id, local_dir=checkpoint_dir, force_download=False)
            logger.info("✓ Model downloaded successfully!")
            logger.info("")
        except Exception as e:
            logger.error(f"✗ Failed to download model: {e}")
            raise

    logger.info("🔧 Loading model...")
    logger.info("")

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if not hasattr(cfg, "model"):
        raise RuntimeError("cfg missing model key")

    if model_target == TARGET_WANT2V:
        pipeline = WANT2V.from_config(cfg.model)
    elif model_target == TARGET_WANI2V:
        pipeline = WANI2V.from_config(cfg.model)
    elif model_target == TARGET_WANTI2V_V22:
        pipeline = WanTI2V.from_config(cfg.model)
    else:
        raise RuntimeError(
            f"Unsupported model._target_: {model_target!r} "
            f"(expected one of {TARGET_WANT2V!r}, {TARGET_WANI2V!r}, {TARGET_WANTI2V_V22!r})"
        )

    logger.info("✓ Model loaded successfully!")
    logger.info("")

    logger.info("🎬 Generating video...")
    logger.info(f"   Prompt: \"{cfg.prompt}\"")

    image_tensor = None
    if uses_image:
        raw_ip = OmegaConf.select(cfg, "image_path", default=None)
        if raw_ip is None or str(raw_ip).strip() == "":
            raise RuntimeError("I2V requires a non-empty image_path in config (path relative to repo root or absolute).")
        ip = Path(str(raw_ip))
        image_path = ip if ip.is_absolute() else project_root / ip
        logger.info(f"   Image: {image_path}")
        if not image_path.is_file():
            raise FileNotFoundError(f"I2V conditioning image not found: {image_path}")
        image_tensor = load_i2v_conditioning_image(image_path)

    logger.info(f"   Resolution: {size[0]}×{size[1]}")
    logger.info(f"   Frames: {cfg.frame_num}")
    logger.info(f"   Sampling steps: {cfg.sampling_steps}")
    logger.info(f"   Seed: {cfg.seed}")
    logger.info(f"   offload_model: {offload_model}")
    logger.info("")

    if is_ti2v_wan22:
        max_area = int(OmegaConf.select(cfg, "max_area", default=704 * 1280))
        video_tensor = pipeline.generate(
            input_prompt=cfg.prompt,
            image=image_tensor,
            size=size,
            max_area=max_area,
            frame_num=cfg.frame_num,
            sampling_steps=cfg.sampling_steps,
            seed=cfg.seed,
            offload_model=offload_model,
            guide_scale=guide_scale,
            neg_prompt=neg_prompt,
        )
        # WanTI2V.generate returns [1, 3, F, H, W] from the VAE decode. That
        # matches the ``WANT2V`` / ``WANI2V`` output shape, which is what
        # ``save_video`` below expects (``unbind(2)`` iterates frames).
    elif model_target == TARGET_WANT2V:
        video_tensor = pipeline.generate(
            input_prompt=cfg.prompt,
            size=size,
            frame_num=cfg.frame_num,
            sampling_steps=cfg.sampling_steps,
            seed=cfg.seed,
            offload_model=offload_model,
            guide_scale=guide_scale,
            neg_prompt=neg_prompt,
        )
    else:
        video_tensor = pipeline.generate(
            image=image_tensor,
            input_prompt=cfg.prompt,
            size=size,
            frame_num=cfg.frame_num,
            sampling_steps=cfg.sampling_steps,
            seed=cfg.seed,
            offload_model=offload_model,
            guide_scale=guide_scale,
            neg_prompt=neg_prompt,
        )

    logger.info("✓ Video generated successfully!")
    logger.info("")

    suffix = f"video_s{cfg.seed}_steps{cfg.sampling_steps}_f{cfg.frame_num}.mp4"
    output_path = output_dir / suffix
    logger.info(f"💾 Saving video to: {output_path}")
    save_video(video_tensor, output_path, fps=cfg.fps)
    logger.info("✓ Video saved successfully!")
    logger.info("")

    logger.info("╔════════════════════════════════════════════════════════════╗")
    logger.info("║                  ✨ GENERATION COMPLETE! ✨                 ║")
    logger.info("╚════════════════════════════════════════════════════════════╝")
    logger.info("")
    logger.info(f"📹 Your video: {output_path}")
    logger.info("")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
