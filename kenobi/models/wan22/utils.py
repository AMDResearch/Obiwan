# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
Small helpers for the Wan2.2 TI2V pipeline.

Ported verbatim from the reference ``wan/utils/utils.py`` and
``wan/configs/shared_config.py``:

- :func:`best_output_size` picks the best width/height for an input image
  given the patch/stride grid and the target pixel budget.
- :func:`masks_like` builds the clean-vs-noise masks used by mask-based I2V
  conditioning. The ``zero=True`` variant zeroes the first temporal slot of
  ``mask2`` so the first latent frame is held at ``z`` throughout denoising.
- :data:`WAN22_SAMPLE_NEG_PROMPT` is the stock Wan2.2 negative prompt string.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch


# Sourced verbatim from ``wan_shared_cfg.sample_neg_prompt`` in the reference repo.
WAN22_SAMPLE_NEG_PROMPT = (
    "\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c"
    "\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c"
    "\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c"
    "\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0c"
    "JPEG\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c"
    "\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c"
    "\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c"
    "\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c\u624b\u6307\u878d\u5408\uff0c"
    "\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc\u666f\uff0c"
    "\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70"
)


def best_output_size(
    w: int, h: int, dw: int, dh: int, expected_area: float
) -> Tuple[int, int]:
    """Pick the ``(ow, oh)`` output size closest to the input aspect ratio.

    ``ow`` and ``oh`` are each snapped to multiples of ``dw`` / ``dh`` (the
    product of the DiT patch-size and the VAE spatial stride) so the resulting
    latent grid is aligned. The pair with the smallest aspect-ratio distortion
    wins.
    """
    ratio = w / h
    ow = (expected_area * ratio) ** 0.5
    oh = expected_area / ow

    ow1 = int(ow // dw * dw)
    oh1 = int(expected_area / ow1 // dh * dh)
    assert ow1 % dw == 0 and oh1 % dh == 0 and ow1 * oh1 <= expected_area
    ratio1 = ow1 / oh1

    oh2 = int(oh // dh * dh)
    ow2 = int(expected_area / oh2 // dw * dw)
    assert oh2 % dh == 0 and ow2 % dw == 0 and ow2 * oh2 <= expected_area
    ratio2 = ow2 / oh2

    if max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio):
        return ow1, oh1
    return ow2, oh2


def masks_like(
    tensor: List[torch.Tensor],
    zero: bool = False,
    generator: Optional[torch.Generator] = None,
    p: float = 0.2,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Build the two-mask cleanup tuple used by the Wan2.2 I2V conditioning.

    - ``out1``: per-sample tensor of ones (scale-like mask).
    - ``out2``: per-sample tensor of ones; when ``zero=True`` the first
      temporal slot is zeroed (exception: during training with a random
      ``generator`` and ``p``-probability, the slot gets a lognormal scale).

    Mirrors the reference ``masks_like`` exactly so checkpoints / prompts
    behave identically.
    """
    assert isinstance(tensor, list)
    out1 = [
        torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor
    ]
    out2 = [
        torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor
    ]

    if zero:
        if generator is not None:
            for u, v in zip(out1, out2):
                random_num = torch.rand(
                    1, generator=generator, device=generator.device
                ).item()
                if random_num < p:
                    u[:, 0] = (
                        torch.normal(
                            mean=-3.5,
                            std=0.5,
                            size=(1,),
                            device=u.device,
                            generator=generator,
                        )
                        .expand_as(u[:, 0])
                        .exp()
                    )
                    v[:, 0] = torch.zeros_like(v[:, 0])
        else:
            for u, v in zip(out1, out2):
                u[:, 0] = torch.zeros_like(u[:, 0])
                v[:, 0] = torch.zeros_like(v[:, 0])

    return out1, out2


__all__ = ["WAN22_SAMPLE_NEG_PROMPT", "best_output_size", "masks_like"]
