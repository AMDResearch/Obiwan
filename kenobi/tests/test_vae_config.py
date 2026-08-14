"""Composition smoke test for the WAN2.1 VAE config.

Loads the config through the same helper the pipelines use, so a broken
`defaults:` chain or a renamed group shows up here rather than at model
construction time. No weights are loaded.
"""

from pathlib import Path

from omegaconf import DictConfig

from kenobi.utils.config_utils import load_config

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")

# WAN2.1 latents are 16-channel; the per-channel normalization statistics must
# match that width or decoding silently produces wrong colours.
EXPECTED_LATENT_CHANNELS = 16


def test_vae_config() -> None:
    # Hydra packages a group config under its directory path, so the composed
    # result is nested at model.vae rather than sitting at the top level.
    cfg = load_config(CONFIG_DIR, "model/vae/wan21_vae")
    vae = cfg.model.vae

    assert isinstance(cfg, DictConfig)
    assert vae._target_ == "kenobi.models.wan21.vae.Wan21VAE"
    assert len(vae.latent_mean) == EXPECTED_LATENT_CHANNELS
    assert len(vae.latent_std) == EXPECTED_LATENT_CHANNELS
    assert all(s > 0 for s in vae.latent_std)


if __name__ == "__main__":
    test_vae_config()
    print("vae config composes")
