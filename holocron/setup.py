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
    name="holocron",
    version=version,
    description="Reusable neural network components for video generation models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Obiwan Contributors",
    license="Apache-2.0",
    url="https://github.com/ORG/obiwan",
    packages=find_packages(include=["holocron", "holocron.*"]),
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
    ],
    keywords="deep-learning, neural-networks, attention, transformer, vae, video-generation",
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=23.0",
            "isort>=5.12",
            "flake8>=6.0",
        ],
    },
)
