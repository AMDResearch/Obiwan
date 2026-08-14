"""
Yoda: Diffusion-forcing fine-tuning + history-guided inference for WAN.

This package implements diffusion forcing for fine-tuning and inference of
WAN2.1 (1.3B T2V) and WAN2.2 (TI2V-5B) text/image-to-video models. It
enables flexible history-conditioned video generation through independent
per-frame noise scheduling.

Both Wan2.1 and Wan2.2 pipelines share the same unified denoise loop driven
by three primitives (all model-agnostic; live in
:mod:`holocron.diffusion_forcing`):

- ``generate_scheduling_matrix`` — ``stagger``-parameterised schedule that
  interpolates between column-uniform and full pyramid.
- :class:`AdditiveCFG` — additive multi-axis classifier-free guidance.
- :class:`HistoryRenoiser` — context-slot corruption for the
  history-axis branch.

Key Components:
    - models.wan21: WAN2.1 T2V-1.3B pipeline + DiT adapter + Lightning module.
    - models.wan22: WAN2.2 TI2V-5B pipeline + DiT adapter + LoRA Lightning module.
    - models.diffusion: shared forward + reverse diffusion processes.
    - training: shared training infrastructure (losses, LoRA wrapper).
    - data: Dataset adapters and dataloaders.
    - config: Hydra configuration files.

Example (Wan2.1 inference)::

    from yoda.models import YodaT2V

    pipeline = YodaT2V.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B")
    video = pipeline.generate(
        prompt="A cat watching birds",
        stagger=0.0,
        text_cfg_scale=5.0,
        history_cfg_scale=0.0,
    )

Example (Wan2.1 training)::

    from yoda.models import YodaLightningModule
    from yoda.data import create_dataloader

    model = YodaLightningModule.from_config(config)
    train_loader = create_dataloader(config.dataset, split='train')
    trainer = pl.Trainer(**config.trainer)
    trainer.fit(model, train_loader)

For more information, see the documentation in ``yoda/docs/``.
"""

__version__ = "0.1.0"
__author__ = "Obiwan Development Team"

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
    # Diffusion components (model-agnostic)
    "FlowNoiseSchedule",
    "NoiseSchedule",
    "ForwardDiffusion",
    "ReverseDiffusion",
    # Unified denoise primitives (shared by Wan2.1 + Wan2.2 pipelines)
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
