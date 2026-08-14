"""
LoRA wrapper for Wan2.2 TI2V-5B diffusion-forcing fine-tuning.

Thin wrapper over `peft.LoraConfig` + `peft.get_peft_model` that picks
the right default target modules for
:class:`kenobi.models.wan22.dit.backbone.Wan22DiTBackbone` and exposes
save / load helpers for use from :class:`pytorch_lightning.LightningModule`.

Default target modules (attention-only LoRA, per the implementation plan
section 3 / Commit 6):

    ["q", "k", "v", "o"]

which matches both ``blocks.N.self_attn.{q,k,v,o}`` and
``blocks.N.cross_attn.{q,k,v,o}`` via peft's substring-matching semantics.
``patch_embedding``, ``text_embedding``, ``time_embedding``,
``time_projection``, ``head``, ``modulation``, and all norms remain
frozen (not listed here, not matched by the substring rule, and held
frozen by ``get_peft_model`` anyway).

FFN LoRA (``ffn.0``, ``ffn.2``) is available as an opt-in via the
``include_ffn`` flag; Stage 4 escalation Option B expects this.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
import torch.nn as nn

try:
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.lora import LoraLayer
    _HAS_PEFT = True
except ImportError:  # pragma: no cover
    _HAS_PEFT = False
    LoraConfig = None  # type: ignore
    get_peft_model = None  # type: ignore
    PeftModel = None  # type: ignore
    LoraLayer = None  # type: ignore

logger = logging.getLogger(__name__)


# Modules that must stay full-rank / frozen regardless of user config.
# They are small enough that LoRA rarely helps, and include keys the
# checkpoint loader strictly expects to be present verbatim.
_BACKBONE_FROZEN_PATTERNS = (
    "patch_embedding",
    "text_embedding",
    "time_embedding",
    "time_projection",
    "modulation",
    "head",
    "norm",
)


def default_attn_target_modules() -> List[str]:
    """Return the attention-only target-modules list for Wan2.2 DiT."""
    return ["q", "k", "v", "o"]


def default_ffn_target_modules() -> List[str]:
    """Return the FFN module substrings; combined with attention for Stage 4 Option B."""
    # ``ffn.0`` and ``ffn.2`` are the two nn.Linear layers in
    # Wan22AttentionBlock.ffn = Sequential(Linear, GELU, Linear).
    return ["ffn.0", "ffn.2"]


def build_lora_config(
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
    bias: str = "none",
    target_modules: Optional[List[str]] = None,
    include_ffn: bool = False,
) -> "LoraConfig":
    """Create the LoraConfig used throughout yoda Wan2.2 fine-tuning.

    Args:
        r: LoRA rank. Stage 3 default is 16 (plan section 3); Stage 4
            Option A escalates to 64.
        alpha: LoRA alpha. Conventionally 2 * r.
        dropout: LoRA dropout probability.
        bias: Passed to peft; ``'none'`` is the default and matches the
            DFoT reference.
        target_modules: Explicit list of module-name substrings to wrap.
            If ``None``, uses :func:`default_attn_target_modules` plus
            :func:`default_ffn_target_modules` when ``include_ffn`` is set.
        include_ffn: When True and ``target_modules`` is None, appends FFN
            substrings to the attention-only default (Stage 4 Option B).
    """
    if not _HAS_PEFT:
        raise ImportError(
            "peft is required for LoRA training. Install with `pip install peft`."
        )

    if target_modules is None:
        target_modules = default_attn_target_modules()
        if include_ffn:
            target_modules = target_modules + default_ffn_target_modules()

    return LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias=str(bias),
        target_modules=list(target_modules),
        task_type=None,  # plain PyTorch module, not a HF AutoModel
    )


def wrap_backbone_with_lora(
    backbone: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
    bias: str = "none",
    target_modules: Optional[List[str]] = None,
    include_ffn: bool = False,
) -> "PeftModel":
    """Apply a LoRA adapter to the Wan2.2 DiT backbone in place.

    The returned :class:`PeftModel` transparently wraps ``backbone``; the
    base weights stay untouched and frozen, while the LoRA A/B factors are
    the only trainable parameters. Use :func:`lora_parameters` or
    ``model.parameters()`` (peft filters) to drive the optimiser.

    Args:
        backbone: Typically ``Wan22DiTModel.backbone`` (i.e.
            :class:`kenobi.models.wan22.dit.backbone.Wan22DiTBackbone`).
            Both the raw backbone and the :class:`Wan22DiTModel` wrapper
            work, but wrapping the wrapper pulls LoRA adapters onto the
            ``.backbone`` attribute name path.

    Returns:
        ``peft.PeftModel`` around the backbone. ``model(...)`` forwards to
        the underlying module so downstream wiring is unchanged.
    """
    if not _HAS_PEFT:
        raise ImportError(
            "peft is required for LoRA training. Install with `pip install peft`."
        )

    lora_cfg = build_lora_config(
        r=r, alpha=alpha, dropout=dropout, bias=bias,
        target_modules=target_modules, include_ffn=include_ffn,
    )
    peft_model = get_peft_model(backbone, lora_cfg)
    _freeze_backbone_reserved(peft_model)
    logger.info("LoRA wrapper applied: %s", describe_trainable_params(peft_model))
    return peft_model


def _freeze_backbone_reserved(peft_model: "PeftModel") -> None:
    """Explicitly freeze reserved backbone modules.

    Even though ``get_peft_model`` already freezes non-target modules, we
    redundantly freeze the known-reserved patterns (patch_embedding,
    text_embedding, time_embedding, time_projection, head, modulation,
    *norms) so any future misconfig (e.g. ``bias='all'``) cannot silently
    unfreeze them.
    """
    for name, param in peft_model.named_parameters():
        base_name = name.removeprefix("base_model.model.")
        if any(pat in base_name for pat in _BACKBONE_FROZEN_PATTERNS):
            param.requires_grad = False


# -- introspection --------------------------------------------------------


def lora_trainable_param_count(peft_model: nn.Module) -> int:
    """Count of parameters whose ``requires_grad`` is True."""
    return sum(p.numel() for p in peft_model.parameters() if p.requires_grad)


def total_param_count(peft_model: nn.Module) -> int:
    return sum(p.numel() for p in peft_model.parameters())


def describe_trainable_params(peft_model: nn.Module) -> str:
    trainable = lora_trainable_param_count(peft_model)
    total = total_param_count(peft_model)
    pct = 100.0 * trainable / total if total > 0 else 0.0
    return (
        f"trainable={trainable:,} / total={total:,} ({pct:.3f}%)"
    )


# -- save / load ---------------------------------------------------------


def save_lora(
    peft_model: "PeftModel",
    save_path: Union[str, Path],
) -> Path:
    """Save LoRA adapter weights to a directory.

    Uses peft's ``save_pretrained`` which writes ``adapter_config.json``
    and ``adapter_model.safetensors`` (or ``.bin``) suitable for
    :meth:`PeftModel.from_pretrained` reload.
    """
    if not _HAS_PEFT:
        raise ImportError("peft not installed.")
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(save_path))
    logger.info("Saved LoRA adapter to %s", save_path)
    return save_path


def load_lora(
    backbone: nn.Module,
    adapter_dir: Union[str, Path],
) -> "PeftModel":
    """Load a saved LoRA adapter into a fresh backbone.

    Mirrors the typical peft inference pattern::

        backbone = Wan22DiTModel.from_config(cfg.dit).backbone
        peft_model = load_lora(backbone, "runs/.../lora_adapter/")
        peft_model.eval()
    """
    if not _HAS_PEFT:
        raise ImportError("peft not installed.")
    adapter_dir = Path(adapter_dir)
    peft_model = PeftModel.from_pretrained(backbone, str(adapter_dir))
    logger.info(
        "Loaded LoRA adapter from %s: %s",
        adapter_dir, describe_trainable_params(peft_model),
    )
    return peft_model


__all__ = [
    "build_lora_config",
    "default_attn_target_modules",
    "default_ffn_target_modules",
    "describe_trainable_params",
    "load_lora",
    "lora_trainable_param_count",
    "save_lora",
    "total_param_count",
    "wrap_backbone_with_lora",
]
