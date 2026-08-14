"""Wan2.2 VAE (48-channel latents with 2x2 pixel patchify, 16x16x4 compression)."""

from kenobi.models.wan22.vae.backbone import (
    Wan22Decoder3d,
    Wan22Encoder3d,
    Wan22VAEBackbone,
)

__all__ = ["Wan22VAEBackbone", "Wan22Encoder3d", "Wan22Decoder3d", "Wan22VAE"]


def __getattr__(name):  # type: ignore[override]
    if name == "Wan22VAE":
        from kenobi.models.wan22.vae.model import Wan22VAE

        return Wan22VAE
    raise AttributeError(f"module 'kenobi.models.wan22.vae' has no attribute {name!r}")
