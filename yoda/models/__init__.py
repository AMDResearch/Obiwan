"""
Yoda Models Module
==================

Core model components for diffusion forcing with history-guided
inference, organised by WAN family to mirror the
:mod:`kenobi.models` layout:

- :mod:`yoda.models.wan21` — WAN2.1 T2V-1.3B diffusion-forcing
  inference + fine-tuning (``YodaT2V``,
  ``WanDiTDiffusionForcingAdapter``, ``WanDiTBackboneDF``,
  ``YodaLightningModule``).
- :mod:`yoda.models.wan22` — WAN2.2 TI2V-5B diffusion-forcing
  inference + LoRA fine-tuning (``YodaWan22TI2V``,
  ``Wan22TI2VDFAdapter``, ``YodaWan22LightningModule``).
- :mod:`yoda.models.diffusion` — model-agnostic forward + reverse
  diffusion processes and the flow-matching noise schedule.

The unified DF inference primitives (``generate_scheduling_matrix``,
:class:`AdditiveCFG`, :class:`HistoryRenoiser`) live in
:mod:`holocron.diffusion_forcing`. All three are re-exported here for
ergonomic ``from yoda.models import AdditiveCFG`` convenience.

The WAN2.1 and WAN2.2 classes are also re-exported at this top-level
namespace as one-line aliases of the originals in
:mod:`yoda.models.wan21` and :mod:`yoda.models.wan22`. So
``from yoda.models import YodaT2V`` and ``from yoda.models import
YodaWan22TI2V`` continue to work after the kenobi-style layout move.

Note: the Lightning modules (`YodaLightningModule`,
`YodaWan22LightningModule`) are re-exported here for convenience, but
*not* from ``yoda.training.__init__`` (that would create a circular
import since the Lightning modules themselves depend on
``yoda.training.losses``). Import them from
``yoda.models.wan{21,22}`` directly or from this top-level alias.
"""

from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)

from yoda.models.diffusion import (
    FlowNoiseSchedule,
    ForwardDiffusion,
    NoiseSchedule,
    ReverseDiffusion,
)
from yoda.models.wan21 import (
    WanDiTBackboneDF,
    WanDiTDiffusionForcingAdapter,
    YodaLightningModule,
    YodaT2V,
)
from yoda.models.wan22 import (
    Wan22TI2VDFAdapter,
    YodaWan22LightningModule,
    YodaWan22TI2V,
)

__all__ = [
    # Diffusion components
    "FlowNoiseSchedule",
    "NoiseSchedule",
    "ForwardDiffusion",
    "ReverseDiffusion",
    # Unified DF primitives (re-exported from holocron.diffusion_forcing)
    "AdditiveCFG",
    "HistoryRenoiser",
    "generate_scheduling_matrix",
    # WAN2.1 family
    "WanDiTBackboneDF",
    "WanDiTDiffusionForcingAdapter",
    "YodaLightningModule",
    "YodaT2V",
    # WAN2.2 family
    "Wan22TI2VDFAdapter",
    "YodaWan22LightningModule",
    "YodaWan22TI2V",
]
