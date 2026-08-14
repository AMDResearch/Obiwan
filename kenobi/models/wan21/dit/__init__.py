"""Diffusion Transformer (DiT) model for WAN2.1."""

from kenobi.models.wan21.dit.model import WanDiTModel
from kenobi.models.wan21.dit.lightning_module import WanDiTLightningModule

__all__ = ["WanDiTModel", "WanDiTLightningModule"]
