"""Wan2.2 DiT (standalone, per-token time modulation)."""

from kenobi.models.wan22.dit.backbone import Wan22DiTBackbone

__all__ = ["Wan22DiTBackbone", "Wan22DiTModel"]


def __getattr__(name):  # type: ignore[override]
    if name == "Wan22DiTModel":
        from kenobi.models.wan22.dit.model import Wan22DiTModel

        return Wan22DiTModel
    raise AttributeError(f"module 'kenobi.models.wan22.dit' has no attribute {name!r}")
