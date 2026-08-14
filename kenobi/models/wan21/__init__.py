"""Kenobi Wan2.1 family (T2V-1.3B / T2V-14B / I2V-14B).

This subpackage groups the Wan2.1-specific model implementations so they sit
as siblings to :mod:`kenobi.models.wan22`:

- :mod:`kenobi.models.wan21.t5` - UMT5-XXL text encoder
- :mod:`kenobi.models.wan21.vae` - Wan2.1 3D causal VAE (16-channel latents)
- :mod:`kenobi.models.wan21.dit` - Wan2.1 DiT (T2V + I2V variants)
- :mod:`kenobi.models.wan21.clip` - OpenCLIP vision encoder (I2V only)
- :class:`kenobi.models.wan21.want2v.WANT2V` - T2V pipeline
- :class:`kenobi.models.wan21.wani2v.WANI2V` - I2V pipeline
- :mod:`kenobi.models.wan21.i2v_utils` - I2V latent-conditioning helpers

Re-exports are lazy (``__getattr__``) so partial builds of the package (e.g.
importing only the VAE) do not trigger unrelated subpackage imports.
"""

__all__ = [
    "WANT2V",
    "WANI2V",
    "WanDiTModel",
    "Wan21VAE",
    "T5EncoderModel",
    "WanOpenCLIPVisionEncoder",
]


def __getattr__(name):  # type: ignore[override]
    if name == "WANT2V":
        from kenobi.models.wan21.want2v import WANT2V

        return WANT2V
    if name == "WANI2V":
        from kenobi.models.wan21.wani2v import WANI2V

        return WANI2V
    if name == "WanDiTModel":
        from kenobi.models.wan21.dit import WanDiTModel

        return WanDiTModel
    if name == "Wan21VAE":
        from kenobi.models.wan21.vae import Wan21VAE

        return Wan21VAE
    if name == "T5EncoderModel":
        from kenobi.models.wan21.t5 import T5EncoderModel

        return T5EncoderModel
    if name == "WanOpenCLIPVisionEncoder":
        from kenobi.models.wan21.clip import WanOpenCLIPVisionEncoder

        return WanOpenCLIPVisionEncoder
    raise AttributeError(f"module 'kenobi.models.wan21' has no attribute {name!r}")
