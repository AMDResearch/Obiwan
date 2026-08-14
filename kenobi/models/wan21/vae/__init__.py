"""VAE model for WAN2.1."""

from kenobi.models.wan21.vae.model import Wan21VAE
from kenobi.models.wan21.vae.lightning_module import Wan21VAELightningModule

__all__ = ["Wan21VAE", "Wan21VAELightningModule"]
