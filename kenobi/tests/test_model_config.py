"""Composition smoke test for the four app-level Hydra configs.

Each app config composes a pipeline config, which in turn composes the DiT,
VAE, and T5 sub-configs (plus CLIP for WAN2.1 I2V). This test walks all four
supported variants so a break anywhere in the tree surfaces without loading
any weights.
"""

from pathlib import Path

import pytest
from omegaconf import DictConfig

from kenobi.utils.config_utils import load_config

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")

# (app config name, expected pipeline target)
APP_CONFIGS = [
    ("config_t2v_1.3b", "kenobi.models.wan21.want2v.WANT2V"),
    ("config_t2v_14b", "kenobi.models.wan21.want2v.WANT2V"),
    ("config_i2v_14b", "kenobi.models.wan21.wani2v.WANI2V"),
    ("config_ti2v_5b", "kenobi.models.wan22.ti2v.WanTI2V"),
]


@pytest.mark.parametrize("config_name,expected_target", APP_CONFIGS)
def test_pipeline_config(config_name: str, expected_target: str) -> None:
    cfg = load_config(CONFIG_DIR, config_name)

    assert isinstance(cfg, DictConfig)
    assert cfg.model._target_ == expected_target

    # Every variant composes these three sub-models.
    for section in ("dit", "vae", "t5"):
        assert section in cfg.model, f"{config_name} is missing model.{section}"

    # App-level generation keys consumed by main.py.
    for key in ("prompt", "size", "frame_num", "sampling_steps", "output_dir", "fps"):
        assert key in cfg, f"{config_name} is missing {key}"


def test_i2v_config_has_image_path() -> None:
    """The WAN2.1 I2V variant needs a conditioning image; WAN2.2 makes it optional."""
    cfg = load_config(CONFIG_DIR, "config_i2v_14b")
    assert "image_path" in cfg
    # WAN2.1 I2V conditions through a CLIP vision encoder; WAN2.2 does not.
    assert "clip" in cfg.model


if __name__ == "__main__":
    for name, target in APP_CONFIGS:
        test_pipeline_config(name, target)
    test_i2v_config_has_image_path()
    print("all app configs compose")
