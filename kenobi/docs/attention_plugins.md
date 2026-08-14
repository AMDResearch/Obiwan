# Attention Plugins Guide

Complete guide to Kenobi's pluggable attention system.

## Table of Contents

- [Overview](#overview)
- [Available Attention Types](#available-attention-types)
- [Using Attention Plugins](#using-attention-plugins)
- [Performance Comparison](#performance-comparison)
- [Implementation Details](#implementation-details)
- [Creating Custom Attention](#creating-custom-attention)

---

## Overview

Kenobi implements a **plugin-based attention system** that allows swapping attention mechanisms without code changes.

### Why Pluggable Attention?

Different attention implementations offer different trade-offs:

- **Flash Attention**: Maximum performance, requires specific hardware
- **SDPA**: Good performance, broad compatibility (PyTorch 2.0+)
- **Vanilla**: Maximum compatibility, useful for debugging

The plugin system lets you:
- ✅ Swap implementations at runtime via config
- ✅ Benchmark different approaches easily
- ✅ Fall back gracefully when dependencies unavailable
- ✅ Use optimal implementation for your hardware

### Architecture

All attention implementations inherit from `BaseAttention`:

```
BaseAttention (Abstract)
├── FlashAttention      (Flash Attention 2)
├── SDPAttention        (PyTorch SDPA)
└── VanillaAttention    (Standard implementation)
```

The `TransformerBlock` uses attention plugins:

```python
class TransformerBlock:
    def __init__(self, attention_type="flash"):
        # Automatically selects the right plugin
        self.attention = create_attention(attention_type)
```

---

## Available Attention Types

### Flash Attention

**Type**: `flash`

**Description**: Flash Attention 2 - highly optimized attention using memory-efficient kernels.

**Benefits**:
- ⚡ **Fastest**: 2-4x faster than vanilla attention
- 💾 **Memory Efficient**: Reduces memory by 10-20x
- 🎯 **Exact**: Produces exact attention (not approximate)

**Requirements**:
- `flash-attn` package installed
- CUDA 11.8+ or ROCm 7.0+
- Supported GPU (most modern NVIDIA/AMD GPUs)

**Fallback**: Automatically falls back to SDPA if unavailable

**Use Cases**:
- Production inference
- Training large models
- When performance is critical

### SDPA (Scaled Dot Product Attention)

**Type**: `sdpa`

**Description**: PyTorch's native `torch.nn.functional.scaled_dot_product_attention`.

**Benefits**:
- ✅ **Good Performance**: Hardware-optimized kernels
- 🔧 **Built-in**: No external dependencies
- 💾 **Memory Efficient**: Better than vanilla
- 🌐 **Broad Compatibility**: Works on most GPUs

**Requirements**:
- PyTorch >= 2.0

**Use Cases**:
- When Flash Attention unavailable
- Good balance of speed and compatibility
- Recommended default for most users

### Vanilla Attention

**Type**: `vanilla`

**Description**: Standard attention implementation using basic PyTorch operations.

**Benefits**:
- ✅ **Maximum Compatibility**: Works everywhere
- 🐛 **Debugging**: Easy to understand and debug
- 📚 **Reference**: Matches textbook attention

**Drawbacks**:
- ⚠️ Slower than Flash/SDPA
- ⚠️ Higher memory usage

**Use Cases**:
- Debugging attention issues
- Testing on hardware without Flash/SDPA
- Educational purposes

---

## Using Attention Plugins

### Method 1: Config Files

Edit config file:

```yaml
# kenobi/configs/model/dit/wan21_1.3b.yaml
attention_type: flash  # Options: 'flash', 'sdpa', 'vanilla'
```

Load model:

```python
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
)
```

### Method 2: Runtime Overrides (kwargs)

`from_config()` merges kwargs into the config. Pass `attention_type` to override:

```python
# Use Flash Attention
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    attention_type="flash",
)

# Use SDPA
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    attention_type="sdpa",
)

# Use Vanilla
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    attention_type="vanilla",
)
```

### Method 3: From DictConfig or dict

`WanDiTModel` accepts only a DictConfig in `__init__`. Use `from_config()` with a dict for programmatic config:

```python
from kenobi.models.wan21.dit import WanDiTModel

model = WanDiTModel.from_config(
    dict(
        dim=1536,
        num_layers=30,
        num_heads=12,
        attention_type="flash",
        load_weights=False,
    )
)
```

### Method 4: Using Attention Modules Directly

```python
from holocron.modules.attention import (
    FlashAttention,
    SDPAttention,
    VanillaAttention,
)

# Create attention module
flash_attn = FlashAttention(dim=768, num_heads=12)
sdpa_attn = SDPAttention(dim=768, num_heads=12)
vanilla_attn = VanillaAttention(dim=768, num_heads=12)

# Use in forward pass
x = torch.randn(2, 1024, 768)  # (batch, seq_len, dim)
output = flash_attn(x)
```

---

## Performance Comparison

### Inference Speed

Relative speed on typical video generation task (lower is better):

| Attention Type | Relative Time | Memory | GPU Utilization |
|----------------|---------------|---------|-----------------|
| Flash Attention | 1.0x (baseline) | Low | High |
| SDPA | 1.3x | Medium | High |
| Vanilla | 3.5x | High | Medium |

### Detailed Benchmarks

**Setup**: 
- Model: WAN 2.1 1.3B DiT
- Resolution: 832x480, 49 frames
- GPU: NVIDIA A100 40GB / AMD MI250X

**Results**:

```
Flash Attention:
  - Generation time: ~45 seconds
  - Peak memory: ~18GB
  - Throughput: ~1.1 frames/sec

SDPA:
  - Generation time: ~60 seconds
  - Peak memory: ~22GB
  - Throughput: ~0.8 frames/sec

Vanilla:
  - Generation time: ~160 seconds
  - Peak memory: ~32GB
  - Throughput: ~0.3 frames/sec
```

### Recommendations

**For Production**:
```python
WanDiTModel.from_config(..., attention_type="flash")  # Best performance
```

**For Compatibility**:
```python
WanDiTModel.from_config(..., attention_type="sdpa")  # Good balance
```

**For Debugging**:
```python
WanDiTModel.from_config(..., attention_type="vanilla")  # Easy to understand
```

---

## Implementation Details

### Flash Attention

**File**: `holocron/modules/attention/flash_attention.py`

**Key Features**:
- Uses `flash_attn.flash_attn_func` from flash-attn package
- Automatically rearranges inputs to (batch, seq_len, num_heads, head_dim)
- Handles causal masking efficiently
- Graceful fallback to SDPA if unavailable

**Example**:
```python
from holocron.modules.attention import FlashAttention

attn = FlashAttention(
    dim=768,
    num_heads=12,
    qkv_bias=True,
    dropout=0.0,
    causal=False,
)

# Forward pass
x = torch.randn(2, 1024, 768)  # (B, L, D)
output = attn(x)  # (B, L, D)
```

### SDPA Attention

**File**: `holocron/modules/attention/sdpa_attention.py`

**Key Features**:
- Uses `torch.nn.functional.scaled_dot_product_attention`
- PyTorch automatically selects optimal kernel
- Supports attention masks and causal attention
- No external dependencies

**Example**:
```python
from holocron.modules.attention import SDPAttention

attn = SDPAttention(
    dim=768,
    num_heads=12,
    qkv_bias=True,
    dropout=0.0,
    causal=False,
)

# Forward pass with optional mask
x = torch.randn(2, 1024, 768)
mask = torch.ones(2, 1024, dtype=torch.bool)  # Optional
output = attn(x, mask=mask)
```

### Vanilla Attention

**File**: `holocron/modules/attention/vanilla_attention.py`

**Key Features**:
- Standard QKV projection → attention → output projection
- Manual computation of attention weights
- Supports causal masking
- Easy to understand and modify

**Example**:
```python
from holocron.modules.attention import VanillaAttention

attn = VanillaAttention(
    dim=768,
    num_heads=12,
    qkv_bias=True,
    dropout=0.0,
    causal=False,
)

# Forward pass
x = torch.randn(2, 1024, 768)
output = attn(x)
```

### Common Interface

All attention modules share the same interface:

```python
class BaseAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        causal: bool = False,
    ):
        ...
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ...
```

This allows seamless swapping between implementations.

---

## Creating Custom Attention

You can create custom attention plugins by inheriting from `BaseAttention`.

### Step 1: Define Your Attention Class

```python
# holocron/modules/attention/custom_attention.py
from holocron.modules.attention.base_attention import BaseAttention
import torch
import torch.nn as nn

class CustomAttention(BaseAttention):
    """Your custom attention implementation."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        causal: bool = False,
    ):
        super().__init__(dim, num_heads, qkv_bias, dropout, causal)
        
        # Your custom layers
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
        # Custom components
        self.custom_layer = nn.Linear(dim, dim)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) tensor
            mask: Optional (B, L) boolean mask
        
        Returns:
            output: (B, L, D) tensor
        """
        # Your custom attention logic
        B, L, D = x.shape
        
        # QKV projection
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # Each (B, L, num_heads, head_dim)
        
        # Custom attention computation
        # ... your logic here ...
        
        # Output projection
        output = self.proj(attn_output)
        
        return output
```

### Step 2: Register Your Attention

```python
# holocron/modules/attention/__init__.py
from .custom_attention import CustomAttention

ATTENTION_REGISTRY = {
    "flash": FlashAttention,
    "sdpa": SDPAttention,
    "vanilla": VanillaAttention,
    "custom": CustomAttention,  # Add your attention
}
```

### Step 3: Use Your Custom Attention

```python
# Via from_config with override
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    attention_type="custom",
)

# Or from a dict (full config)
model = WanDiTModel.from_config(
    dict(dim=1536, num_layers=30, num_heads=12, attention_type="custom", load_weights=False),
)
```

---

## Attention Variants

### Self-Attention vs Cross-Attention

Kenobi supports both:

**Self-Attention** (default):
```python
# Attention within the same sequence
attn = FlashAttention(dim=768, num_heads=12)
output = attn(x)  # Attends to itself
```

**Cross-Attention**:
```python
# Attention between two sequences
from holocron.modules.attention import FlashCrossAttention

cross_attn = FlashCrossAttention(dim=768, num_heads=12)
output = cross_attn(query=x, key_value=context)
```

### Causal Attention

For autoregressive modeling:

```python
attn = FlashAttention(
    dim=768,
    num_heads=12,
    causal=True,  # Enable causal masking
)
```

---

## Troubleshooting

### Flash Attention Import Error

**Error**: `ModuleNotFoundError: No module named 'flash_attn'`

**Solution**:
```bash
pip install flash-attn --no-build-isolation
```

If installation fails, the system automatically falls back to SDPA.

### SDPA Not Available

**Error**: `AttributeError: module 'torch.nn.functional' has no attribute 'scaled_dot_product_attention'`

**Solution**: Upgrade PyTorch to 2.0+:
```bash
pip install --upgrade torch
```

### OOM (Out of Memory)

**Error**: `RuntimeError: CUDA out of memory`

**Solution**: Switch to Flash Attention (more memory efficient):
```python
model = WanDiTModel.from_config(..., attention_type="flash")
```

Or reduce batch size/sequence length.

### Numerical Differences

Different attention implementations may have small numerical differences:

- **Flash vs SDPA**: Difference < 1e-4 (acceptable)
- **Flash vs Vanilla**: Difference < 1e-3 (acceptable)

This is due to different computation orders and precision.

---

## Best Practices

### 1. Use Flash Attention for Production

```python
# Best performance — set in config or override via kwargs
model = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    attention_type="flash",
)
```

### 2. Benchmark on Your Hardware

```python
import time

for attn_type in ["flash", "sdpa", "vanilla"]:
    model = WanDiTModel.from_config(
        config="model/dit/wan21_1.3b",
        config_dir="kenobi/configs",
        attention_type=attn_type,
    )
    start = time.time()
    # Run inference
    elapsed = time.time() - start
    print(f"{attn_type}: {elapsed:.2f}s")
```

### 3. Use SDPA as Default

```yaml
# e.g. kenobi/configs/config_t2v_1.3b.yaml (or model/dit YAML when overriding dit.*)
attention_type: sdpa  # Good balance of speed and compatibility
```

### 4. Test with Vanilla for Debugging

```python
# When debugging attention issues
model = WanDiTModel.from_config(..., attention_type="vanilla")
```

### 5. Handle Fallbacks Gracefully

The system automatically falls back if Flash Attention unavailable:

```python
# Will use Flash if available, else SDPA
attention_type="flash"
```

---

## Advanced Topics

### Mixed Attention Types

Use different attention in different layers:

```python
# Custom transformer with mixed attention
for i, layer in enumerate(transformer.layers):
    if i < 10:
        layer.attention_type = "flash"  # Fast layers
    else:
        layer.attention_type = "vanilla"  # Slow but precise
```

### Attention Visualization

Debug attention patterns:

```python
from holocron.modules.attention import VanillaAttention

attn = VanillaAttention(dim=768, num_heads=12)

# Get attention weights
x = torch.randn(1, 100, 768)
output, attn_weights = attn(x, return_attention=True)

# Visualize
import matplotlib.pyplot as plt
plt.imshow(attn_weights[0, 0].cpu().numpy())  # First head
plt.colorbar()
plt.show()
```

### Gradient Checkpointing

Save memory during training:

```python
attn = FlashAttention(
    dim=768,
    num_heads=12,
    use_checkpoint=True,  # Enable gradient checkpointing
)
```

---

## Resources

- **Flash Attention Paper**: https://arxiv.org/abs/2205.14135
- **Flash Attention 2 Paper**: https://arxiv.org/abs/2307.08691
- **PyTorch SDPA Docs**: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- **Implementation**: `holocron/modules/attention/`

---

For runtime swapping, use the Hydra override at the CLI (`model.dit.attention_type={flash,sdpa,vanilla}`) or pass `dit=dict(attention_type=...)` to `WANT2V.from_config` / `WANI2V.from_config`. See the [configuration guide](configuration.md) for nesting rules.
