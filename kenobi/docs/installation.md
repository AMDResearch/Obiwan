# Installation Guide

Complete installation guide for the Kenobi WAN2.1 implementation.

## System Requirements

### Hardware

- **GPU**: NVIDIA GPU with CUDA support or AMD GPU with ROCm support
- **VRAM**: 
  - Minimum: 8GB (FP16, 480p inference)
  - Recommended: 16GB+ (FP16, 832x480 inference)
  - Training: 24GB+ (FP16 mixed precision)
- **RAM**: 32GB+ recommended
- **Storage**: 20GB+ for model checkpoints and dependencies

### Software

- **Operating System**: Linux (Ubuntu 20.04+, other distributions supported)
- **Python**: 3.10, 3.11, or 3.12
- **CUDA**: 11.8+ (for NVIDIA GPUs) or ROCm 7.0+ (for AMD GPUs)

## Installation Methods

### Method 1: Quick Install (Recommended)

The fastest way to get started:

```bash
# Clone repository
git clone https://github.com/ORG/obiwan.git
cd obiwan

# Create and activate virtual environment with all dependencies
make venv
source venv/bin/activate

# Test installation (Hydra overrides use key=value, not --flag)
python main.py frame_num=17 sampling_steps=10
```

The `make venv` command handles:
- Virtual environment creation
- All Python dependencies
- Flash Attention compilation (if supported)
- Environment variable setup

### Method 2: Manual Installation

For more control over the installation process:

```bash
# Clone repository
git clone https://github.com/ORG/obiwan.git
cd obiwan

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt

# Install kenobi package
pip install -e .
```

### Method 3: Custom PyTorch Installation

If you need a specific PyTorch version:

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with specific CUDA version
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For ROCm (AMD GPUs):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Install remaining dependencies
pip install -r requirements.txt

# Install kenobi package
pip install -e .
```

## GPU-Specific Setup

### NVIDIA GPUs (CUDA)

1. **Install CUDA Toolkit** (if not already installed):
   ```bash
   # Check CUDA version
   nvcc --version
   
   # If not installed, download from:
   # https://developer.nvidia.com/cuda-downloads
   ```

2. **Verify CUDA availability**:
   ```python
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"CUDA version: {torch.version.cuda}")
   print(f"GPU: {torch.cuda.get_device_name(0)}")
   ```

3. **Install Flash Attention** (optional, recommended for performance):
   ```bash
   pip install flash-attn --no-build-isolation
   ```

### AMD GPUs (ROCm)

1. **Install ROCm** (if not already installed):
   ```bash
   # Follow AMD's official guide:
   # https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html
   ```

2. **Set environment variables** (required for Flash Attention):
   ```bash
   export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
   export BUILD_TYPE="rocm"
   ```
   
   Add to `~/.bashrc` for persistence:
   ```bash
   echo 'export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"' >> ~/.bashrc
   echo 'export BUILD_TYPE="rocm"' >> ~/.bashrc
   source ~/.bashrc
   ```

3. **Verify ROCm availability**:
   ```python
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")  # Shows True for ROCm too
   print(f"ROCm version: {torch.version.hip}")
   print(f"GPU: {torch.cuda.get_device_name(0)}")
   ```

4. **Install Flash Attention for ROCm**:
   ```bash
   pip install flash-attn --no-build-isolation
   ```

## Flash Attention Installation

Flash Attention significantly improves performance. Installation varies by system:

### Quick Install (CUDA)

```bash
pip install flash-attn --no-build-isolation
```

### From Source (CUDA)

If the pip install fails:

```bash
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install
```

### ROCm Installation

```bash
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"
pip install flash-attn --no-build-isolation
```

### Fallback

If Flash Attention installation fails, kenobi will automatically fall back to PyTorch's SDPA (scaled_dot_product_attention), which still provides good performance.

## Verifying Installation

### Basic Verification

```bash
# Check Python packages
pip list | grep -E "torch|hydra|lightning|flash"

# Verify kenobi installation
python -c "from kenobi.models import WANT2V; print('Kenobi installed successfully!')"
```

### GPU Verification

```python
import torch
from holocron.modules.attention import FlashAttention

# Check GPU
print(f"GPU available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")

# Check Flash Attention
try:
    attn = FlashAttention(dim=768, num_heads=12)
    print("Flash Attention available!")
except Exception as e:
    print(f"Flash Attention not available: {e}")
    print("Will use SDPA instead (still fast)")
```

### Quick Generation Test

```bash
# Quick test with minimal resources (Hydra key=value overrides)
python main.py \
  prompt="A test video" \
  frame_num=17 \
  sampling_steps=10 \
  seed=42
```

Expected output:
- Model loads successfully
- Video generates without errors
- Output saved to `output/video_s42_steps10_f17.mp4`

## Model Checkpoints

Models are automatically downloaded from HuggingFace Hub on first use.

### Automatic Download

The first time you run generation, the model (~5GB) will download automatically:

```bash
python main.py
# Downloads to models/wan21/Wan2.1-T2V-1.3B/
```

### Manual Download

To download models manually:

```bash
# Using HuggingFace CLI
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir models/wan21/Wan2.1-T2V-1.3B

# Or using Python
python -c "
from kenobi.utils.wan21_utils import download_wan21_model
download_wan21_model(
    model_id='Wan-AI/Wan2.1-T2V-1.3B',
    local_dir='models/wan21/Wan2.1-T2V-1.3B'
)
"
```

### Cache Location

Models are cached in:
- Default: `./models/wan21/`
- HuggingFace cache: `~/.cache/huggingface/`

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
- Reduce resolution: `size="480*272"`
- Reduce frames: `frame_num=17`
- Offload to CPU between stages: `offload_model=true`
- Swap to SDPA (lower peak memory than vanilla): `model.dit.attention_type=sdpa`

#### 2. Flash Attention Build Fails

**Error**: Flash Attention compilation errors

**Solutions**:
- Ensure CUDA toolkit is installed
- Check CUDA version compatibility
- Use SDPA instead: pass `dit=dict(attention_type="sdpa")` when calling `WANT2V.from_config()`, or use a config with `dit.attention_type: sdpa`
- Install pre-built wheel if available

#### 3. Import Errors

**Error**: `ModuleNotFoundError: No module named 'kenobi'`

**Solutions**:
```bash
# Reinstall in editable mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

#### 4. Model Download Fails

**Error**: Connection timeout during model download

**Solutions**:
- Check internet connection
- Use manual download method
- Configure HuggingFace token if needed:
  ```bash
  huggingface-cli login
  ```

#### 5. Hydra Config Errors

**Error**: `ConfigKeyError` or config not found

**Solutions**:
- Ensure `config_dir` points to `kenobi/configs` (root)
- Verify config file exists
- Check config file syntax (valid YAML)

### ROCm-Specific Issues

#### Flash Attention Not Working

Set environment variables before Python:
```bash
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"
python main.py
```

#### GPU Not Detected

Check ROCm installation:
```bash
rocm-smi
/opt/rocm/bin/rocminfo
```

### Getting Help

If issues persist:

1. **Check logs**: Enable verbose logging
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **System info**: Gather system information
   ```bash
   python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
   pip list
   nvidia-smi  # or rocm-smi
   ```

3. **Open issue**: Create GitHub issue with:
   - System information
   - Full error message and traceback
   - Steps to reproduce

## Development Installation

For contributors and developers:

```bash
# Clone with development dependencies
git clone https://github.com/ORG/obiwan.git
cd obiwan

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

Development dependencies include:
- pytest (testing)
- black (code formatting)
- isort (import sorting)
- flake8 (linting)

## Next Steps

After installation:

1. **Quick test**: Run a quick generation test
   ```bash
   python main.py frame_num=17 sampling_steps=10
   ```

2. **Try the other two variants**:
   ```bash
   python main.py --config-name=config_t2v_14b frame_num=17 sampling_steps=10
   python main.py --config-name=config_i2v_14b frame_num=17 sampling_steps=10
   ```

3. **Read documentation**:
   - [`kenobi/README.md`](../README.md) — package overview
   - [`configuration.md`](configuration.md) — Hydra config inheritance diagram
   - [`api_reference.md`](api_reference.md) — API reference
   - [`attention_plugins.md`](attention_plugins.md) — swappable attention backends

4. **Explore configs**: app configs live at `kenobi/configs/config_*.yaml`, composed pipelines at `kenobi/configs/model/want2v_*.yaml`.

## Environment Variables Reference

Key environment variables:

| Variable | Purpose | Default | Required |
|----------|---------|---------|----------|
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | Enable Flash Attention on AMD GPUs | `FALSE` | ROCm only |
| `BUILD_TYPE` | Specify ROCm build | - | ROCm only |
| `CUDA_VISIBLE_DEVICES` | Select GPU device(s) | All GPUs | Optional |
| `HF_HOME` | HuggingFace cache directory | `~/.cache/huggingface` | Optional |

Example `.bashrc` or `.zshrc` configuration:

```bash
# ROCm Setup (AMD GPUs)
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"

# Optional: Limit to specific GPU
export CUDA_VISIBLE_DEVICES=0

# Optional: Custom cache location
export HF_HOME="/data/huggingface_cache"
```

## Minimal Installation

For minimal installation (inference only, no training):

```bash
# Essential packages only
pip install torch torchvision transformers diffusers accelerate \
    huggingface_hub hydra-core omegaconf einops imageio tqdm
```

This installs ~3GB instead of the full ~8GB with all dependencies.
