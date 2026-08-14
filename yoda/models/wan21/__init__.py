"""
Yoda WAN2.1 family.
===================

Diffusion-forcing inference + fine-tuning for the WAN2.1 T2V-1.3B model:

- :class:`yoda.models.wan21.pipeline.YodaT2V` — end-to-end T2V inference
  pipeline composed on the unified denoise primitives from
  :mod:`holocron.diffusion_forcing` and the per-frame UniPC integrator
  from :mod:`holocron.solvers.fm_solvers_unipc_vectorized`.
- :class:`yoda.models.wan21.dit_adapter.WanDiTDiffusionForcingAdapter` —
  thin diffusion-forcing wrapper over the WAN2.1 DiT backbone.
- :class:`yoda.models.wan21.dit_backbone_df.WanDiTBackboneDF` —
  WAN2.1 DiT backbone subclass with per-frame timestep conditioning.
- :class:`yoda.models.wan21.lightning_module.YodaLightningModule` —
  PyTorch Lightning module for WAN2.1 diffusion-forcing fine-tuning.

This module is the sibling of :mod:`yoda.models.wan22` and mirrors the
``kenobi.models.wan21`` layout for visual consistency.
"""

from yoda.models.wan21.dit_adapter import WanDiTDiffusionForcingAdapter
from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF
from yoda.models.wan21.lightning_module import YodaLightningModule
from yoda.models.wan21.pipeline import YodaT2V

__all__ = [
    "WanDiTBackboneDF",
    "WanDiTDiffusionForcingAdapter",
    "YodaLightningModule",
    "YodaT2V",
]
