"""Hyperdrive - experiment-centric SLURM / subprocess cluster runner.

This package provides comprehensive cluster management capabilities including:
- SSH connection handling
- SLURM job submission and monitoring
- Git-based code synchronization
- Automated result fetching
- CLI and Python API interfaces
"""

from pathlib import Path

# Read version from VERSION file
_version_file = Path(__file__).parent.parent / "VERSION"
if _version_file.exists():
    __version__ = _version_file.read_text().strip()
else:
    __version__ = "0.1.0"

# Import main classes for easy access
from hyperdrive.manager import ClusterManager
from hyperdrive.job import ClusterJob
from hyperdrive.config import ClusterConfig, SubprocessConfig
from hyperdrive.experiment import ExperimentConfig

__all__ = [
    "ClusterManager",
    "ClusterJob",
    "ClusterConfig",
    "SubprocessConfig",
    "ExperimentConfig",
    "__version__",
]
