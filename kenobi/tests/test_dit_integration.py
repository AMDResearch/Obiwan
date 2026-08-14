"""
Integration tests for the refactored DiT backbone.

Exercises DiT and VAE construction, a VAE encode/decode round trip, checkpoint
save/load, and DiT forward passes at several frame counts.

Architecture only: both models are built with ``load_weights=False``, so this
never reaches the network and needs no checkpoints. Weight-level agreement is
covered separately by the parity tests.

Marked ``integration`` because instantiating the 1.3B DiT costs roughly 5 GB of
RAM in float32, which is more than a small CI runner has. Deselect with
``-m "not integration"``.

Usage:
    pytest kenobi/tests/test_dit_integration.py
    python kenobi/tests/test_dit_integration.py
"""

import sys
import tempfile
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from kenobi.models.wan21.dit.model import WanDiTModel
from kenobi.models.wan21.vae.model import Wan21VAE
from kenobi.utils.config_utils import load_config

pytestmark = pytest.mark.integration

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRECISION = "float16" if DEVICE.type == "cuda" else "float32"
DTYPE = getattr(torch, PRECISION)
CONFIG_DIR = str(project_root / "kenobi" / "configs")

LATENT_CHANNELS = 16
VAE_SPATIAL_STRIDE = 8
DIT_PATCH = 2


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    import random

    import numpy as np

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def _device_overrides(load_weights: bool = False) -> dict:
    return {
        "load_weights": load_weights,
        "device": str(DEVICE.type),
        "device_id": DEVICE.index if DEVICE.type == "cuda" and DEVICE.index is not None else 0,
        "precision": PRECISION,
    }


def build_models():
    """Build DiT and VAE from the shipped configs without loading weights.

    ``from_config`` records the target device on the model but does not move
    the parameters, so move them here to keep inputs and weights co-located.
    """
    pipe = load_config(CONFIG_DIR, "model/want2v_t2v_1.3b").model

    dit_cfg = OmegaConf.merge(pipe.dit, OmegaConf.create(_device_overrides()))
    dit = WanDiTModel.from_config(dit_cfg).to(device=DEVICE, dtype=DTYPE)

    vae_cfg = OmegaConf.merge(pipe.vae, OmegaConf.create(_device_overrides()))
    vae = Wan21VAE.from_config(vae_cfg).to(device=DEVICE, dtype=DTYPE)

    return {"dit": dit, "vae": vae}


@pytest.fixture(scope="module")
def models():
    """DiT + VAE built once per module, randomly initialized."""
    return build_models()


def test_pipeline_initialization(models):
    """DiT and VAE initialize from config with the expected parameter counts."""
    dit_params = sum(p.numel() for p in models["dit"].parameters())
    vae_params = sum(p.numel() for p in models["vae"].parameters())

    # The 1.3B DiT should land in the billions, the VAE in the millions. Loose
    # bounds: this catches a config regression that silently builds a toy model.
    assert dit_params > 1e9, f"DiT has only {dit_params} parameters"
    assert vae_params > 1e7, f"VAE has only {vae_params} parameters"


def test_vae_encode_decode(models):
    """A video round-trips through the VAE with the documented compression."""
    set_seed(42)
    vae = models["vae"]

    frames, height, width = 9, 256, 256
    video = torch.randn(1, 3, frames, height, width, device=DEVICE, dtype=DTYPE)

    posterior = vae.encode(video)
    latent = posterior.sample()
    reconstructed = vae.decode(latent)

    assert latent.shape[1] == LATENT_CHANNELS
    assert latent.shape[-2] == height // VAE_SPATIAL_STRIDE
    assert latent.shape[-1] == width // VAE_SPATIAL_STRIDE
    assert reconstructed.shape == video.shape


def test_checkpoint_save_load(models):
    """save_pretrained writes a loadable checkpoint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_checkpoint"

        models["dit"].save_pretrained(save_path)

        assert (save_path / "model.bin").exists(), "model.bin was not written"
        assert (save_path / "config.json").exists(), "config.json was not written"

        loaded_model = WanDiTModel.from_pretrained(save_path)
        assert loaded_model is not None


@pytest.mark.parametrize("frames", [9, 17])
def test_dit_forward_pass(models, frames):
    """The DiT backbone preserves latent channel count and temporal depth."""
    set_seed(42)
    dit = models["dit"]

    height = width = 256
    h_lat, w_lat = height // VAE_SPATIAL_STRIDE, width // VAE_SPATIAL_STRIDE

    latent = torch.randn(1, LATENT_CHANNELS, frames, h_lat, w_lat, device=DEVICE, dtype=DTYPE)
    timestep = torch.tensor([500], device=DEVICE)
    text_emb = [torch.randn(77, 4096, device=DEVICE, dtype=DTYPE)]

    # The backbone keeps parts of the time-embedding path in fp32, so it is
    # designed to run under autocast. Invoke it the way the pipeline does.
    with torch.amp.autocast(device_type=DEVICE.type, dtype=DTYPE), torch.no_grad():
        output = torch.stack(
            dit.backbone(
                x=[latent[0]],
                t=timestep,
                context=text_emb,
                seq_len=frames * (h_lat // DIT_PATCH) * (w_lat // DIT_PATCH),
            )
        )

    assert output.shape[0] == 1
    assert output.shape[1] == LATENT_CHANNELS
    assert output.shape[2] == frames


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    built = build_models()
    test_pipeline_initialization(built)
    test_vae_encode_decode(built)
    test_checkpoint_save_load(built)
    for n in (9, 17):
        test_dit_forward_pass(built, n)
    print("all DiT integration tests passed")
