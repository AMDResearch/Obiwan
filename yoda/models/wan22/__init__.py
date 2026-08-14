"""
Yoda WAN2.2 family.
===================

Diffusion-forcing inference + fine-tuning for the WAN2.2 TI2V-5B model
(text+image-to-video):

- :class:`yoda.models.wan22.pipeline.YodaWan22TI2V` — end-to-end TI2V
  inference pipeline composed on the unified denoise primitives from
  :mod:`holocron.diffusion_forcing` and the per-frame UniPC integrator
  from :mod:`holocron.solvers.fm_solvers_unipc_vectorized`.
- :class:`yoda.models.wan22.dit_adapter.Wan22TI2VDFAdapter` — thin
  diffusion-forcing wrapper over the WAN2.2 DiT backbone (no
  ``Wan22DiTBackboneDF`` subclass is needed because the WAN2.2 backbone
  already applies per-token modulation natively).
- :class:`yoda.models.wan22.lightning_module.YodaWan22LightningModule` —
  PyTorch Lightning module for WAN2.2 LoRA fine-tuning.

This module is the sibling of :mod:`yoda.models.wan21` and mirrors the
``kenobi.models.wan22`` layout for visual consistency.
"""

from yoda.models.wan22.dit_adapter import Wan22TI2VDFAdapter
from yoda.models.wan22.lightning_module import YodaWan22LightningModule
from yoda.models.wan22.pipeline import YodaWan22TI2V

__all__ = [
    "Wan22TI2VDFAdapter",
    "YodaWan22LightningModule",
    "YodaWan22TI2V",
]
