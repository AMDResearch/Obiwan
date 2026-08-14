"""Kenobi Wan2.2 family (TI2V-5B today; A14B MoE reserved for later).

This subpackage houses the Wan2.2-specific model implementations. It is laid
out with sibling room for MoE A14B variants:

- :mod:`kenobi.models.wan22.vae` - Wan2.2 VAE (48-ch, patchified 16x16x4)
- :mod:`kenobi.models.wan22.dit` - Wan2.2 DiT (per-token time modulation)
- :class:`kenobi.models.wan22.ti2v.WanTI2V` - the unified TI2V pipeline

Re-exports are lazy so partial builds (e.g. VAE only) don't trigger imports of
subpackages that haven't been implemented yet.
"""

__all__ = ["WanTI2V", "Wan22VAE", "Wan22DiTModel"]


def __getattr__(name):  # type: ignore[override]
    if name == "Wan22VAE":
        from kenobi.models.wan22.vae.model import Wan22VAE

        return Wan22VAE
    if name == "Wan22DiTModel":
        from kenobi.models.wan22.dit.model import Wan22DiTModel

        return Wan22DiTModel
    if name == "WanTI2V":
        from kenobi.models.wan22.ti2v import WanTI2V

        return WanTI2V
    raise AttributeError(f"module 'kenobi.models.wan22' has no attribute {name!r}")
