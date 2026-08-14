"""
Utilities for Wan2.2 model integration.

Mirrors :mod:`kenobi.utils.wan21_utils` but targets the Wan2.2 checkpoint
layout:

- ``Wan2.2_VAE.pth`` (single-file VAE checkpoint; ``torch.load`` dict)
- ``models_t5_umt5-xxl-enc-bf16.pth`` (same file as Wan2.1)
- ``google/umt5-xxl/`` (same tokenizer as Wan2.1)
- ``config.json`` (diffusers ``WanModel`` config)
- ``diffusion_pytorch_model.safetensors.index.json`` + sharded
  ``diffusion_pytorch_model-*.safetensors`` (DiT weights)

HuggingFace is the only supported download source (no ModelScope).
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional, Union

from huggingface_hub import snapshot_download

from kenobi.utils.distributed_utils import is_rank_zero, rank_zero_print
from kenobi.utils.print_utils import cyan

logger = logging.getLogger(__name__)


DEFAULT_WAN22_TI2V_5B_ID = "Wan-AI/Wan2.2-TI2V-5B"


def download_wan22_model(
    model_id: str = DEFAULT_WAN22_TI2V_5B_ID,
    local_dir: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    force_download: bool = False,
) -> Path:
    """Download a Wan2.2 model snapshot from HuggingFace Hub.

    Args:
        model_id: HF repo id (e.g. ``Wan-AI/Wan2.2-TI2V-5B``).
        local_dir: Destination directory. Defaults to
            ``models/wan22/<repo-name>``.
        cache_dir: Optional HF cache directory.
        force_download: Skip the "already present" early return.

    Returns:
        Local path to the downloaded snapshot.
    """
    if local_dir is None:
        local_dir = Path("models") / "wan22" / model_id.split("/")[-1]
    local_dir = Path(local_dir)

    if (
        not force_download
        and local_dir.exists()
        and any(local_dir.iterdir())
    ):
        if is_rank_zero():
            rank_zero_print(f"Model already exists at {local_dir}")
        return local_dir

    if is_rank_zero():
        rank_zero_print(cyan(f"Downloading Wan2.2 model: {model_id}"))
        rank_zero_print(f"Saving to: {local_dir}")

    try:
        downloaded_path = snapshot_download(
            repo_id=model_id,
            local_dir=str(local_dir),
            cache_dir=cache_dir,
            resume_download=True,
        )
        if is_rank_zero():
            rank_zero_print(
                cyan(f"Successfully downloaded model to: {downloaded_path}")
            )
        return Path(downloaded_path)
    except Exception as e:
        if is_rank_zero():
            rank_zero_print(f"Error downloading model: {e}")
            rank_zero_print("Trying alternative download method...")

        try:
            local_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "huggingface-cli",
                "download",
                model_id,
                "--local-dir",
                str(local_dir),
                "--resume-download",
            ]
            if is_rank_zero():
                subprocess.run(cmd, check=True)
                rank_zero_print(
                    cyan(f"Successfully downloaded via CLI to: {local_dir}")
                )
            return local_dir
        except subprocess.CalledProcessError as cli_e:
            raise RuntimeError(
                "Failed to download Wan2.2 model via both methods. "
                f"Hub error: {e}, CLI error: {cli_e}"
            )


def verify_wan22_model(model_path: Union[str, Path]) -> bool:
    """Return ``True`` iff ``model_path`` looks like a complete Wan2.2 TI2V-5B checkpoint.

    Checks (all required):

    - Directory exists and is non-empty.
    - ``Wan2.2_VAE.pth`` present.
    - ``models_t5_umt5-xxl-enc-bf16.pth`` present.
    - ``google/umt5-xxl/`` tokenizer directory present.
    - ``config.json`` present.
    - ``diffusion_pytorch_model.safetensors.index.json`` present and
      references shards that all exist on disk.
    """
    model_path = Path(model_path)
    if not model_path.exists() or not model_path.is_dir():
        return False

    required_files = [
        model_path / "Wan2.2_VAE.pth",
        model_path / "models_t5_umt5-xxl-enc-bf16.pth",
        model_path / "config.json",
        model_path / "diffusion_pytorch_model.safetensors.index.json",
    ]
    for f in required_files:
        if not f.is_file():
            return False

    tokenizer_dir = model_path / "google" / "umt5-xxl"
    if not tokenizer_dir.is_dir():
        return False

    # Verify all sharded DiT files referenced by the index are present.
    import json

    index_path = model_path / "diffusion_pytorch_model.safetensors.index.json"
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
    except Exception:
        return False

    weight_map = index.get("weight_map", {})
    if not isinstance(weight_map, dict) or not weight_map:
        return False

    shard_names = set(weight_map.values())
    for shard in shard_names:
        if not (model_path / shard).is_file():
            return False

    return True


def get_wan22_model_path(
    model_name: str = "Wan2.2-TI2V-5B",
    models_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Return a local Wan2.2 checkpoint path, downloading on miss."""
    if models_dir is None:
        models_dir = Path("models") / "wan22"
    else:
        models_dir = Path(models_dir)

    model_path = models_dir / model_name
    if not verify_wan22_model(model_path):
        model_id = f"Wan-AI/{model_name}"
        return download_wan22_model(model_id, model_path)
    return model_path


__all__ = [
    "DEFAULT_WAN22_TI2V_5B_ID",
    "download_wan22_model",
    "verify_wan22_model",
    "get_wan22_model_path",
]
