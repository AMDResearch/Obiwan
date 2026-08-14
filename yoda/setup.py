"""
Setup configuration for Yoda: History-Guided Diffusion Forcing for WAN2.1

This setup allows yoda to be installed as a standalone package within the obiwan monorepo.

Installation:
    # Development mode (recommended)
    pip install -e yoda/
    
    # Or from yoda directory
    cd yoda && pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Version
version = "0.1.0"

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()

# Core dependencies for yoda
install_requires = [
    "torch>=2.0.0",
    "pytorch-lightning>=2.0.0",
    "einops>=0.7.0",
    "omegaconf>=2.3.0",
    "hydra-core>=1.3.0",
    "wandb>=0.15.0",
    "tensorboard>=2.14.0",
    "transformers>=4.30.0",
    "diffusers>=0.21.0",
    "accelerate>=0.20.0",
    "datasets>=2.14.0",  # For HuggingFace datasets
    "Pillow>=9.0.0",  # For image processing
]

setup(
    name="yoda-dfot",
    version=version,
    description="History-Guided Diffusion Forcing for WAN2.1 Text-to-Video Generation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Obiwan Contributors",
    license="Apache-2.0",
    url="https://github.com/ORG/obiwan",
    
    # This setup.py sits *inside* the package it installs: the directory
    # containing it is `yoda` itself. Mapping "" to "." would install the
    # subpackages as top-level `models`, `data`, ... and leave `import yoda`
    # broken outside the repository root, so map the directory to the package
    # name and prefix each subpackage explicitly.
    packages=["yoda"] + [f"yoda.{p}" for p in find_packages(where=".")],
    package_dir={"yoda": "."},
    
    # Dependencies
    install_requires=install_requires,
    
    python_requires=">=3.10",
    
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video",
    ],
    
    keywords="diffusion-forcing, history-guidance, text-to-video, video-generation, wan21, pytorch-lightning",
    
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=23.0",
            "isort>=5.12",
            "flake8>=6.0",
        ],
    },
    
    # No console_scripts: the Hydra entry points under yoda/scripts/ are run
    # directly (`python yoda/scripts/train_yoda.py`) and that directory is not
    # an importable package.
)
