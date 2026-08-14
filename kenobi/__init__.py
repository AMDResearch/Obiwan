"""Kenobi - Refactored WAN2.1 Text-to-Video Generation Package.

This package provides a cleaner, more modular implementation of WANT2V with:
- Hydra-based configuration management
- Plugin-based attention system
- PyTorch Lightning training infrastructure
- Comprehensive documentation
"""

from pathlib import Path

# Read version from VERSION file
_version_file = Path(__file__).parent.parent / "VERSION"
if _version_file.exists():
    __version__ = _version_file.read_text().strip()
else:
    __version__ = "0.1.0"  # Fallback version

from kenobi.models.wan21 import (
    T5EncoderModel,
    Wan21VAE,
    WanDiTModel,
    WANT2V,
)

__all__ = ["WANT2V", "WanDiTModel", "Wan21VAE", "T5EncoderModel"]
