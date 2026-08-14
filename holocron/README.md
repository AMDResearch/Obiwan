# Holocron

![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Holocron** is the pure, versioned library of reusable neural-network building blocks that powers obiwan's video-generation models. It has no application logic, no Hydra configs, and no checkpoints — just modular components that [`kenobi`](../kenobi/README.md) and [`yoda`](../yoda/README.md) compose via Hydra.

**Who uses Holocron?** Both DiT/VAE paths of the three supported WAN2.1 variants — **T2V-1.3B**, **T2V-14B** (both `kenobi.models.WANT2V`), and **I2V-14B** (`kenobi.models.WANI2V`) — instantiate their transformer blocks, VAE encoder/decoder, RoPE embeddings, and flow-matching solvers directly from `holocron.modules.*` and `holocron.solvers.*`. Yoda's diffusion-forcing training reuses the same components, unchanged.

## Features

- **Attention Plugins**: Swappable attention mechanisms (Flash Attention, SDPA, Vanilla)
- **Transformer Components**: Reusable transformer blocks, feedforward networks, normalization layers
- **VAE Modules**: 3D causal video VAE components with temporal causality
- **Positional Encodings**: RoPE (Rotary Position Embedding) implementations
- **Flow Matching Solvers**: Diffusion model schedulers and samplers (scalar + per-frame vectorized UniPC)
- **Diffusion-Forcing Primitives**: `stagger`-parameterised schedule, additive multi-axis CFG composer, history renoiser
- **Base Classes**: Abstract base classes for VAE and distribution implementations

## Installation

### From Source (Development)

```bash
cd holocron
pip install -e .
```

### As a Dependency

In your project's `requirements.txt`:
```
-e ./holocron
```

Or in `setup.py`:
```python
install_requires=[
    "holocron @ file:///path/to/holocron",
]
```

## Package Structure

```
holocron/
├── modules/
│   ├── attention/      # Pluggable attention mechanisms
│   ├── transformer/    # Transformer building blocks
│   ├── vae/            # 3D video VAE components
│   └── positional/     # Positional encoding (RoPE)
├── solvers/            # Flow matching diffusion solvers (scalar + vectorized UniPC)
├── diffusion_forcing/  # DF inference primitives (schedule / additive CFG / history renoiser)
├── base_vae.py         # Abstract VAE base class
└── distribution.py     # Gaussian distribution utilities
```

## Usage Examples

### Attention Plugins

```python
from holocron.modules.attention import (
    FlashAttentionPlugin,
    SDPAttentionPlugin,
    VanillaAttentionPlugin
)

# Use Flash Attention (fastest)
attention = FlashAttentionPlugin(dim=768, num_heads=12)

# Or PyTorch SDPA
attention = SDPAttentionPlugin(dim=768, num_heads=12)

# Or vanilla attention (compatibility)
attention = VanillaAttentionPlugin(dim=768, num_heads=12)
```

### Transformer Components

```python
from holocron.modules.transformer import (
    GenericDiTTransformerBlock,
    FeedForward,
    LayerNorm,
    RMSNorm
)

# Create a DiT transformer block
dit_block = GenericDiTTransformerBlock(
    dim=1536,
    num_heads=12,
    attention_type="flash",
    mlp_ratio=4.0
)

# Create feedforward network
ffn = FeedForward(dim=768, mult=4)

# Use RMS normalization
norm = RMSNorm(dim=768)

# Wan2.2 DiT blocks (checkpoint-aligned; per-token AdaLN)
from holocron.modules.transformer.wan22 import Wan22AttentionBlock, Wan22Head
```

### VAE Components

```python
from holocron.modules.vae import (
    Encoder3d,
    Decoder3d,
    CausalConv3d,
    ResidualBlock
)

# Create 3D causal encoder
encoder = Encoder3d(
    dim=128,
    z_dim=32,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    temporal_downsample=[False, True, True]
)

# Create causal 3D convolution
conv = CausalConv3d(in_channels=3, out_channels=64, kernel_size=3)
```

### Base Classes

```python
from holocron import VAE, DiagonalGaussianDistribution
import torch

# Extend the base VAE class
class MyVAE(VAE):
    def encode(self, x):
        # Your encoding logic
        return DiagonalGaussianDistribution(encoded_params)
    
    def decode(self, z):
        # Your decoding logic
        return decoded_output

# Use Gaussian distribution
params = torch.randn(2, 32, 16, 64, 64)  # 2*z_channels
posterior = DiagonalGaussianDistribution(params)
z = posterior.sample()
kl_loss = posterior.kl().mean()
```

### Flow Matching Solvers

```python
from holocron.solvers import (
    FlowDPMSolverMultistepScheduler,
    FlowUniPCMultistepScheduler
)

# Create DPM solver
scheduler = FlowDPMSolverMultistepScheduler(
    num_train_timesteps=1000,
    solver_order=2
)

# Create UniPC solver
scheduler = FlowUniPCMultistepScheduler(
    num_train_timesteps=1000,
    predict_x0=True
)
```

### Diffusion-Forcing Primitives

```python
from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)

# Per-frame schedule: stagger=0 column-uniform; stagger=1 full pyramid.
# Default dtype is torch.long (integer levels in [0, T-1] with sentinel -1).
sched = generate_scheduling_matrix(
    n_frames=30,
    sampling_steps=50,
    timesteps=1000,
    context_frames=1,
    stagger=1.0,
)

# Opt into the float-sigma schedule (torch.float32 raw sigmas in
# [0, (T-1)/T] with sentinel -1.0) when you want bit-tight latent
# parity vs the kenobi scalar FlowUniPCMultistepScheduler. The
# vectorized UniPC scheduler below detects the float dtype and skips
# the integer-to-sigma mapping that introduces ~3.70 atol drift over
# 10 steps at shift=5. Used by both Yoda inference pipelines as of
# 2026-05-22.
sched_float = generate_scheduling_matrix(
    n_frames=30,
    sampling_steps=50,
    timesteps=1000,
    context_frames=1,
    stagger=1.0,
    float_sigma=True,
)

# Additive multi-axis CFG composer (1-3 forward passes per step depending on weights)
cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)

# History renoiser corrupts context slots in the eps_uncond / eps_text branches
renoiser = HistoryRenoiser(mode="vanilla", timesteps=1000)

# Per-frame UniPC integrator (sigma trajectory is [S+1, T_lat])
scheduler = FlowUniPCMultistepSchedulerVectorized(
    num_train_timesteps=1000,
    solver_order=2,
)
scheduler.set_timesteps_vectorized(sched, shift=5.0)
```

These primitives drive the unified Wan2.1 (`yoda.models.pipeline.YodaT2V`)
and Wan2.2 (`yoda.models.pipeline_wan22.YodaWan22TI2V`) inference loops.
See `docs/design/diffusion_forcing_unification.md` for the design
contract.

## API Reference

### Modules

#### `holocron.modules.attention`
- `BaseAttention`: Abstract base class for attention mechanisms
- `FlashAttentionPlugin`: Flash Attention 2 implementation
- `SDPAttentionPlugin`: PyTorch scaled dot-product attention
- `VanillaAttentionPlugin`: Standard attention implementation

#### `holocron.modules.transformer`
- `GenericDiTTransformerBlock`: Configurable DiT transformer block
- `TransformerBlock`: Standard transformer block
- `FeedForward`: Feedforward network with GELU activation
- `GatedFeedForward`: Gated feedforward (SwiGLU)
- `LayerNorm`: Layer normalization
- `RMSNorm`: RMS normalization
- `QKNorm`: Query-Key normalization

#### `holocron.modules.vae`
- `Encoder3d`: 3D causal video encoder
- `Decoder3d`: 3D causal video decoder
- `CausalConv3d`: 3D convolution with temporal causality
- `ResidualBlock`: 3D residual block
- `AttentionBlock`: Spatial self-attention
- `RMSNorm`: RMS normalization for VAE

#### `holocron.modules.positional`
- `RoPE1D`: 1D Rotary Position Embedding
- `RoPE3D`: 3D Rotary Position Embedding
- `rope_params`: Generate RoPE parameters
- `rope_apply`: Apply RoPE to query/key tensors

### Base Classes

#### `holocron.VAE`
Abstract base class for VAE implementations with:
- `encode(x)`: Encode input to latent distribution
- `decode(z)`: Decode latent to output
- `forward(sample, sample_posterior)`: Full forward pass
- `from_pretrained(path)`: Load pretrained model

#### `holocron.DiagonalGaussianDistribution`
Diagonal Gaussian distribution for VAE latents:
- `sample()`: Sample from distribution
- `mode()`: Get distribution mode (mean)
- `kl(other)`: Compute KL divergence
- `nll(sample)`: Compute negative log-likelihood

### Solvers

#### `holocron.solvers`
- `FlowDPMSolverMultistepScheduler`: DPM-Solver for flow matching
- `FlowUniPCMultistepScheduler`: UniPC scheduler for flow matching (scalar sigma)
- `FlowUniPCMultistepSchedulerVectorized`: per-frame UniPC (sigma trajectory `[S+1, T_lat]`); reduces to the scalar variant at column-uniform schedules
- `get_sampling_sigmas`: Generate sampling schedule

### Diffusion Forcing

#### `holocron.diffusion_forcing`
- `generate_scheduling_matrix(stagger=..., float_sigma=False)`: per-frame noise-level schedule (`stagger=0` column-uniform, `stagger=1` full pyramid, intermediate values interpolate). Default dtype is `torch.long` (integer levels); opt into `float_sigma=True` for `torch.float32` continuous raw sigmas (bit-tight parity vs kenobi scalar UniPC; used by both Yoda inference pipelines)
- `AdditiveCFG(w_text, w_hist)`: stateless additive multi-axis CFG composer with lazy 1-3 forward-pass evaluation
- `HistoryRenoiser(mode, timesteps)`: context-slot corruption primitive used by the `AdditiveCFG` history branch (`mode` in `{"vanilla", "fractional", "temporal"}`)
- `retrieve_timesteps`: Get timestep schedule

## Requirements

- Python >= 3.10
- PyTorch >= 2.0.0
- numpy >= 1.24.0
- einops >= 0.7.0

## License

Apache-2.0 - see [LICENSE](LICENSE). Third-party attributions for the components
in this package (Alibaba WAN, HuggingFace diffusers, CompVis latent-diffusion,
and the MIT-licensed diffusion-forcing template) are recorded in the
repository-root [`NOTICE`](../NOTICE).

## Contributing

Contributions are welcome! This package is designed to be a shared resource for building video generation models.

## Related Projects

- **[kenobi](../kenobi/README.md)** — WAN2.1 T2V-1.3B / T2V-14B / I2V-14B inference built on Holocron.
- **[yoda](../yoda/README.md)** — Diffusion-forcing fine-tuning of WAN2.1 T2V-1.3B, reusing Holocron's DiT/VAE/attention components.
- Part of the **[obiwan](../README.md)** repository.
