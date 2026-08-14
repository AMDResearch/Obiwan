"""Strict-load Wan Hub CLIP visual weights into open_clip ViT-H-14 (optional local checkpoint)."""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CLIP = (
    _REPO_ROOT
    / "models/wan21/Wan2.1-I2V-14B-720P"
    / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
)


open_clip = pytest.importorskip("open_clip")


@pytest.mark.skipif(not _DEFAULT_CLIP.is_file(), reason=f"CLIP checkpoint not at {_DEFAULT_CLIP}")
def test_wan_hub_clip_visual_strict_load():
    import open_clip as oc

    from kenobi.models.wan21.clip.wan_clip_vision import load_wan_hub_clip_visual_state_dict

    sd = load_wan_hub_clip_visual_state_dict(_DEFAULT_CLIP)
    model, _, _ = oc.create_model_and_transforms("ViT-H-14", pretrained=None)
    model.visual.load_state_dict(sd, strict=True)
