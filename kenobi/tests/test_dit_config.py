"""Composition smoke test for the WAN2.1 1.3B DiT config.

Loads the config through the same helper the pipelines use, so a broken
`defaults:` chain or a renamed group shows up here rather than at model
construction time. No weights are loaded.
"""

from pathlib import Path

from omegaconf import DictConfig

from kenobi.utils.config_utils import load_config

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_dit_config() -> None:
    # Hydra packages a group config under its directory path, so the composed
    # result is nested at model.dit rather than sitting at the top level.
    cfg = load_config(CONFIG_DIR, "model/dit/wan21_1.3b")
    dit = cfg.model.dit

    assert isinstance(cfg, DictConfig)
    assert dit._target_ == "kenobi.models.wan21.dit.WanDiTModel"
    # The 1.3B geometry, inherited from dit_base.
    assert dit.dim == 1536
    assert dit.num_layers == 30
    assert dit.num_heads == 12
    assert dit.attention_type in {"flash", "sdpa", "vanilla"}


if __name__ == "__main__":
    test_dit_config()
    print("dit config composes")
