from setuptools import setup, find_packages
from pathlib import Path

# Read requirements
def parse_requirements(filename):
    with open(filename, "r") as f:
        lines = f.read().splitlines()
        # Filter out comments and empty lines
        return [line.strip() for line in lines 
                if line.strip() and not line.strip().startswith("#")]

# Read version from VERSION file
version_file = Path(__file__).parent / "VERSION"
if version_file.exists():
    version = version_file.read_text().strip()
else:
    version = "0.1.0"  # Fallback version

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()

setup(
    name="kenobi",
    version=version,
    description="Modular WAN2.1 Text-to-Video Generation with Hydra Configs and PyTorch Lightning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Obiwan Contributors",
    license="Apache-2.0",
    url="https://github.com/ORG/obiwan",
    packages=find_packages(include=["kenobi", "kenobi.*"]),
    install_requires=parse_requirements("requirements.txt"),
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
    keywords="text-to-video, video-generation, diffusion, transformer, wan21, hydra, pytorch-lightning",
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=23.0",
            "isort>=5.12",
            "flake8>=6.0",
        ],
        # Note: `open-clip-torch` (used by WAN2.1 I2V CLIP vision encoder) is now in
        # base `install_requires` via requirements.txt because WANI2V always imports it.
    },
)
