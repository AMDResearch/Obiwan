"""Setup configuration for Hyperdrive - SLURM Cluster Management."""

from setuptools import setup, find_packages
from pathlib import Path

# Read version from VERSION file if it exists
version_file = Path(__file__).parent / "VERSION"
if version_file.exists():
    version = version_file.read_text().strip()
else:
    version = "0.1.0"

# Read long description from README
readme_file = Path(__file__).parent / "README.md"
if readme_file.exists():
    long_description = readme_file.read_text()
else:
    long_description = "Experiment-centric SLURM / subprocess cluster runner"

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
if requirements_file.exists():
    requirements = [
        line.strip()
        for line in requirements_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
else:
    requirements = []

setup(
    name="hyperdrive",
    version=version,
    description="Experiment-centric SLURM / subprocess cluster runner",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Hyperdrive Team",
    license="Apache-2.0",
    url="https://github.com/ORG/obiwan",
    packages=find_packages(exclude=["tests", "tests.*", "docs"]),
    install_requires=requirements,
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            "hyperdrive=hyperdrive.cli:cli",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    include_package_data=True,
    package_data={
        "hyperdrive": [
            "../templates/*.j2",
            "../configs/*.yaml",
        ],
    },
)
