"""
Yoda Training Module
====================

Shared (model-agnostic) PyTorch Lightning training infrastructure for
diffusion forcing:

- :class:`yoda.training.losses.DiffusionLoss` — SNR-weighted diffusion
  loss used by both Wan2.1 and Wan2.2 Lightning modules.
- :class:`yoda.training.lora` — peft wrapper used by the Wan2.2 LoRA
  Lightning module.

The Lightning modules themselves live alongside their model family
under :mod:`yoda.models.wan21` and :mod:`yoda.models.wan22` (mirroring
the kenobi layout). Import them from there directly to avoid a
circular import (yoda.training.losses is itself a dependency of the
Lightning modules)::

    from yoda.models.wan21 import YodaLightningModule
    from yoda.models.wan22 import YodaWan22LightningModule
    # ...or from the umbrella namespace:
    from yoda.models import YodaLightningModule, YodaWan22LightningModule
"""

from yoda.training.losses import DiffusionLoss, compute_snr_weights

__all__ = [
    "DiffusionLoss",
    "compute_snr_weights",
]
