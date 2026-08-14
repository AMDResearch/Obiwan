"""Composition smoke test for the UMT5-XXL text-encoder config.

Loads the config through the same helper the pipelines use, so a broken
`defaults:` chain or a renamed group shows up here rather than at model
construction time. No weights are loaded.
"""

from pathlib import Path

from omegaconf import DictConfig

from kenobi.utils.config_utils import load_config

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_t5_config() -> None:
    # Hydra packages a group config under its directory path, so the composed
    # result is nested at model.t5 rather than sitting at the top level.
    cfg = load_config(CONFIG_DIR, "model/t5/umt5_xxl")
    t5 = cfg.model.t5

    assert isinstance(cfg, DictConfig)
    assert t5._target_ == "kenobi.models.wan21.t5.T5EncoderModel"
    # Inherited from t5_base via the defaults chain; if the chain breaks these
    # keys disappear entirely rather than taking a wrong value.
    assert t5.text_len > 0
    assert t5.model_path.endswith(".pth")
    assert "umt5-xxl" in t5.tokenizer_path


if __name__ == "__main__":
    test_t5_config()
    print("t5 config composes")
