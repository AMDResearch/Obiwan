"""Model instantiation from the shipped Hydra configs, without weights.

Builds each WAN2.1 model from its real config with the geometry shrunk, so the
config-to-model path runs on a CPU-only machine. Config composition itself is
covered by test_dit_config.py, test_vae_config.py, and test_t5_config.py.
"""

from pathlib import Path

from omegaconf import OmegaConf

from kenobi.models import Wan21VAE, WanDiTModel
from kenobi.utils.config_utils import load_config

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")

# The real geometry costs gigabytes in float32; building from config does not
# depend on size.
CPU_NO_WEIGHTS = {"load_weights": False, "device": "cpu", "precision": "float32"}
TINY_DIT = {"dim": 64, "num_heads": 2, "ffn_dim": 128, "num_layers": 2, "attention_type": "sdpa"}


def _tiny_dit_config():
    cfg = load_config(CONFIG_DIR, "model/dit/wan21_1.3b").model.dit
    return OmegaConf.merge(cfg, OmegaConf.create({**CPU_NO_WEIGHTS, **TINY_DIT}))


def test_dit_builds_from_config():
    dit = WanDiTModel.from_config(_tiny_dit_config())
    assert isinstance(dit, WanDiTModel)
    assert (dit.dim, dit.num_heads, dit.num_layers) == (64, 2, 2)


def test_dit_keyword_overrides_win_over_config():
    dit = WanDiTModel.from_config(_tiny_dit_config(), dim=128, num_heads=4)
    assert (dit.dim, dit.num_heads) == (128, 4)


def test_vae_builds_from_config():
    cfg = load_config(CONFIG_DIR, "model/vae/wan21_vae").model.vae
    cfg = OmegaConf.merge(cfg, OmegaConf.create({**CPU_NO_WEIGHTS, "hidden_size": 32}))
    vae = Wan21VAE.from_config(cfg)
    assert isinstance(vae, Wan21VAE)
    assert vae.z_channels == 16
