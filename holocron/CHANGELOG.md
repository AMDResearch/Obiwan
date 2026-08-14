# Holocron Changelog

All notable changes to the Holocron package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-01-16

### Added
- Initial release of Holocron package
- **Attention Modules**
  - Pluggable attention mechanism system
  - `FlashAttentionPlugin` - Flash Attention 2 implementation
  - `SDPAttentionPlugin` - PyTorch scaled dot-product attention
  - `VanillaAttentionPlugin` - Standard attention
  - Base classes for self-attention and cross-attention
  
- **Transformer Components**
  - `GenericDiTTransformerBlock` - Configurable DiT block with modulation plugins
  - Modulation strategies: AdaLN-Zero, AdaLN-Single, No Modulation
  - `DiTSelfAttention` and `DiTCrossAttention` with RoPE support
  - `FeedForward` and `GatedFeedForward` networks
  - Normalization layers: `LayerNorm`, `RMSNorm`, `QKNorm`
  - Factory functions for common DiT architectures (WAN, PixArt)

- **VAE Modules**
  - `Encoder3d` and `Decoder3d` for 3D causal video VAE
  - `CausalConv3d` - 3D convolution with temporal causality
  - `ResidualBlock` - 3D residual blocks with feature caching
  - `AttentionBlock` - Spatial self-attention per frame
  - `Resample` and `Upsample` for spatial/temporal resampling
  - `RMSNorm` - RMS normalization for VAE

- **Positional Encodings**
  - `RoPE1D` and `RoPE3D` - Rotary Position Embedding
  - `rope_params()` and `rope_apply()` helper functions
  - Support for 3D video grids with frame-height-width dimensions

- **Solvers**
  - `FlowDPMSolverMultistepScheduler` - DPM solver for flow matching
  - `FlowUniPCMultistepScheduler` - UniPC scheduler
  - `get_sampling_sigmas()` - Sampling schedule generation
  - `retrieve_timesteps()` - Timestep schedule utilities

- **Base Classes**
  - `VAE` - Abstract base class for VAE implementations
  - `DiagonalGaussianDistribution` - Gaussian distribution utilities
  - Support for sampling, KL divergence, and negative log-likelihood

- **Documentation**
  - Comprehensive README with usage examples
  - API reference for all modules
  - Installation instructions
  - Star Wars theme explanation

### Configuration
- Python 3.10+ support
- Dependencies: torch>=2.0.0, numpy>=1.24.0, einops>=0.7.0
- MIT License
- Package installable via pip in editable mode

---

[Unreleased]: https://github.com/ORG/obiwan/compare/holocron-v0.1.0...HEAD
[0.1.0]: https://github.com/ORG/obiwan/releases/tag/holocron-v0.1.0
