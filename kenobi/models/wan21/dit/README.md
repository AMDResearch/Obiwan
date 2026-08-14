# WAN2.1 Diffusion Transformer Implementation

This directory contains the refactored WAN2.1 implementation with clear separation of concerns between the DiT backbone and the complete text-to-video pipeline.

## Architecture Overview

The refactoring separates the original `WanDiTModel` into two focused classes:

### 1. `WanDiTModel` (Pure DiT Backbone)
- **Purpose**: Core diffusion transformer for text-to-latent generation
- **Responsibilities**: 
  - 3D patch-based transformer architecture
  - Text conditioning via cross-attention
  - Latent space processing (no VAE integration)
  - Pretrained weight loading from WAN2.1 checkpoints

### 2. `WANT2V` (Complete T2V Pipeline)
- **Purpose**: Orchestrates the complete text-to-video generation pipeline
- **Responsibilities**:
  - Component initialization and management
  - Text encoding using UMT5-XXL
  - Video generation using diffusion sampling
  - VAE decoding for final video output
  - Memory optimization and model offloading

## Key Benefits of Refactoring

1. **Separation of Concerns**: Each class has a single, well-defined responsibility
2. **Reusability**: Components can be used independently or in different combinations
3. **Maintainability**: Easier to debug, test, and extend individual components
4. **Consistency**: Follows existing codebase patterns and conventions
5. **Minimal Changes**: Preserves existing functionality while improving structure
6. **Shared components**: DiT backbone uses transformer / attention / RoPE components from the `holocron` package.

## Usage Examples

### Basic WANT2V Usage

Models are loaded via **config**. `WANT2V` and `WanDiTModel` accept only a **DictConfig** in `__init__`; use **`from_config()`** with a config path, DictConfig, or dict. Device and precision come from config (e.g. per-model in `dit`, `vae`, `t5`).

```python
from kenobi.models import WANT2V

# Initialize the complete pipeline from config
model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
    checkpoint_dir="path/to/checkpoint",
)

# Generate video from text
video = model.generate(
    input_prompt="A beautiful sunset over the ocean",
    size=(512, 512),
    frame_num=16,
    sampling_steps=50,
    guide_scale=7.5,
)
```

### Using WanDiTModel Directly

```python
from kenobi.models.wan21.dit import WanDiTModel

# Load DiT from config path, DictConfig, or dict (device/precision from config)
dit_model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    load_weights=True,
)

# Or from a dict (e.g. for tests)
dit_model = WanDiTModel.from_config(
    dict(dim=1536, num_layers=30, num_heads=12, load_weights=False),
)

# Forward pass with pre-computed text embeddings (list of per-sample tensors)
output = dit_model(
    x=latents,
    timesteps=timesteps,
    text_embeddings=text_emb_list,
)
```

## Component Dependencies

```
WANT2V
├── WanTextEncoder (UMT5-XXL text encoder)
├── SimpleTextTokenizer (Text tokenization)
├── Wan21VAE (3D VAE for video compression)
└── WanDiTModel (DiT backbone)
    └── WanDiTBackbone (Core transformer architecture)
        ├── DiTTransformerBlock (Custom DiT block with AdaLN)
        ├── Common Modules:
        │   ├── RMSNorm (from holocron.modules.transformer)
        │   ├── LayerNorm (from holocron.modules.transformer)
        │   ├── FeedForward (standard GELU FFN)
        │   ├── Attention Plugins (Flash/SDPA/Vanilla)
        │   └── RoPE3D (3D rotary position embedding)
        └── Head (Output projection with unpatchify)
```

## Configuration

The refactored implementation supports the same configuration parameters as before, but now organized more logically:

### WANT2V Configuration
- **Model**: `model_id`, `checkpoint_dir`
- **Device**: `device_id`, `use_fp16`
- **Architecture**: `dim`, `num_layers`, `num_heads`, `mlp_ratio`
- **Text**: `text_len`, `text_dim`
- **Video**: `temporal_length`, `resolution`, `patch_size`
- **VAE**: `vae_stride`, `z_channels`
- **Generation**: `num_train_timesteps`, `sample_neg_prompt`

### WanDiTModel Configuration
- **Architecture**: `dim`, `num_layers`, `num_heads`, `ffn_dim`
- **Input/Output**: `in_channels`, `out_channels`, `patch_size`
- **Text**: `text_dim`, `text_len`, `cross_attention`
- **Attention**: `attention_type` (`'flash'`, `'sdpa'`, `'vanilla'`)
  - `'flash'`: Flash Attention 2/3 (fastest, requires flash-attn package)
  - `'sdpa'`: PyTorch scaled_dot_product_attention (good balance)
  - `'vanilla'`: Standard attention (maximum compatibility)
- **Normalization**: `qk_norm` (QK normalization), `cross_attn_norm` (cross-attention normalization)

## Backbone Architecture

The WAN DiT backbone has been refactored to use common, reusable modules while maintaining numerical equivalence:

### Common Modules Used
- **RMSNorm**: Root Mean Square normalization for QK normalization
- **LayerNorm**: Standard layer normalization with configurable affine parameters
- **Attention Plugins**: Pluggable attention implementations (Flash/SDPA/Vanilla)
- **RoPE3D**: 3D Rotary Position Embedding for video (Frame, Height, Width grids)

### DiT-Specific Components
- **DiTTransformerBlock**: Implements AdaLN-Zero modulation pattern
  - 6-chunk modulation: [shift1, scale1, gate1, shift2, scale2, gate2]
  - Self-attention with RoPE for spatial-temporal modeling
  - Cross-attention for text conditioning
  - Feed-forward network with GELU activation
- **Head**: Output projection with adaptive modulation and unpatchify

### RoPE (Rotary Position Embedding)
RoPE3D is always enabled and encodes positional information for 3D video grids:
- **Temporal**: Frame positions (F)
- **Spatial**: Height and Width positions (H, W)
- **Implementation**: `holocron/modules/positional/rope.py`

## Testing

```bash
# Full kenobi test suite
python -m pytest kenobi/tests/

# DiT integration (config + structure + sharded safetensors)
python -m pytest kenobi/tests/test_dit_integration.py kenobi/tests/test_dit_sharded_safetensors.py
```

### Test Results

The refactored backbone has been verified against the pretrained WAN 2.1 checkpoint:
- **Numerical Equivalence**: Perfect match with original implementation (max diff < 1e-6)
- **Checkpoint Loading**: Zero missing or unexpected keys
- **Integration**: Successfully tested with VAE encode/decode pipeline

## Migration Guide

### From Old WanDiTModel to New WANT2V

**Before (direct kwargs)**:
```python
model = WanDiTModel(...)
video = model.generate_video("A cat playing", num_frames=16)
```

**After (config-based API)**:
```python
model = WANT2V.from_config(config="model/want2v_t2v_1.3b", config_dir="kenobi/configs")
video = model.generate("A cat playing", frame_num=16)
```

### Key Changes
1. **Config-based loading**: All models use `from_config(config, config_dir=None, **kwargs)`; `config` can be path (str), DictConfig, or dict. `__init__` accepts only DictConfig.
2. **Video Generation**: `generate_video()` → `generate()`
3. **Text Encoding**: Handled automatically by WANT2V
4. **VAE Integration**: Built into WANT2V
5. **Device/Precision**: Defined per sub-model in config (`dit`, `vae`, `t5`), not at pipeline level.

## File Structure

```
kenobi/models/wan21/dit/
├── __init__.py              # Exports WanDiTModel and WanDiTLightningModule
├── model.py                 # Refactored WanDiTModel (DiT backbone only)
├── lightning_module.py      # PyTorch Lightning wrapper
├── backbones/              # DiT backbone implementation
│   ├── wan_dit_backbone.py # Core WAN DiT architecture
│   └── dit_transformer_block.py  # DiT block with AdaLN modulation
└── README.md               # This file

holocron/modules/
├── transformer/            # Shared transformer components (LayerNorm/RMSNorm/QKNorm, FeedForward, blocks)
├── attention/             # Pluggable attention backends (flash / sdpa / vanilla)
└── positional/            # RoPE1D / RoPE3D
```

## Future Enhancements

1. **Advanced Sampling**: Integration with existing diffusion schedulers
2. **Memory Optimization**: More sophisticated model offloading strategies
3. **Batch Processing**: Support for generating multiple videos simultaneously
4. **Custom VAE**: Support for different VAE architectures
5. **Training Support**: Integration with PyTorch Lightning training loops

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed and paths are correct
2. **Memory Issues**: Use `offload_model=True` in the `generate()` method
3. **Weight Loading**: Check that checkpoint paths are correct and accessible
4. **Device Mismatch**: Ensure all components are on the same device

### Debug Mode

Enable debug logging to troubleshoot initialization issues:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
)
```

## Contributing

When making changes to the refactored implementation:

1. **Test Both Classes**: Ensure changes work for both WanDiTModel and WANT2V (use `from_config()` for instantiation)
2. **Update Tests**: Modify test scripts to reflect any API changes
3. **Document Changes**: Update this README and docstrings
4. **Follow Patterns**: Maintain consistency with existing codebase conventions
