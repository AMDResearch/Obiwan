# Code Walkthrough: WAN2.1 Implementation

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)

---

## Overview

This document provides an annotated walkthrough of the actual implementation code for the WAN2.1 1.3B Diffusion Transformer. We'll trace through the key files, explain critical code sections, and show how the architecture translates to PyTorch.

---

## Table of Contents

1. [Key Files Overview](#key-files-overview)
2. [Model Configuration](#model-configuration)
3. [Model Initialization](#model-initialization)
4. [Forward Pass Walkthrough](#forward-pass-walkthrough)
5. [Attention Implementation](#attention-implementation)
6. [Helper Functions](#helper-functions)

---

## Key Files Overview

### Core Implementation Files

```
wan/
├── modules/
│   ├── model.py              # Main WanModel class (650 lines)
│   ├── attention.py          # Flash attention implementation
│   ├── t5.py                 # T5 encoder wrapper
│   ├── vae.py                # VAE encoder/decoder
│   └── clip.py               # CLIP for I2V (not used in T2V)
└── configs/
    ├── shared_config.py      # Shared configuration
    └── wan_t2v_1_3B.py       # 1.3B model specific config
```

### File Purposes

| File | Purpose | Key Classes |
|------|---------|-------------|
| `model.py` | Diffusion Transformer architecture | `WanModel`, `WanAttentionBlock`, `WanSelfAttention`, `WanT2VCrossAttention` |
| `attention.py` | Efficient attention computation | `flash_attention()` |
| `wan_t2v_1_3B.py` | Model hyperparameters | Configuration dictionary |

---

## Model Configuration

### File: `wan/configs/wan_t2v_1_3B.py`

```python
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from easydict import EasyDict
from .shared_config import wan_shared_cfg

#------------------------ Wan T2V 1.3B ------------------------#

t2v_1_3B = EasyDict(__name__='Config: Wan T2V 1.3B')
t2v_1_3B.update(wan_shared_cfg)

# T5 encoder configuration
t2v_1_3B.t5_checkpoint = 'models_t5_umt5-xxl-enc-bf16.pth'
t2v_1_3B.t5_tokenizer = 'google/umt5-xxl'

# VAE configuration
t2v_1_3B.vae_checkpoint = 'Wan2.1_VAE.pth'
t2v_1_3B.vae_stride = (4, 8, 8)  # Temporal, Height, Width downsampling

# Transformer architecture
t2v_1_3B.patch_size = (1, 2, 2)     # 3D patch size
t2v_1_3B.dim = 1536                 # Hidden dimension
t2v_1_3B.ffn_dim = 8960             # FFN intermediate dimension
t2v_1_3B.freq_dim = 256             # Time embedding dimension
t2v_1_3B.num_heads = 12             # Number of attention heads
t2v_1_3B.num_layers = 30            # Number of transformer blocks
t2v_1_3B.window_size = (-1, -1)    # Global attention (no windowing)
t2v_1_3B.qk_norm = True             # Enable query/key normalization
t2v_1_3B.cross_attn_norm = True    # Enable cross-attention normalization
t2v_1_3B.eps = 1e-6                 # Epsilon for numerical stability
```

**Key Configuration Values**:
- `dim=1536`: Main hidden dimension throughout the model
- `ffn_dim=8960`: ~5.83× expansion ratio in feed-forward
- `num_heads=12`: Each with dimension 128 (1536/12)
- `num_layers=30`: Total transformer blocks

### File: `wan/configs/shared_config.py`

```python
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
from easydict import EasyDict

wan_shared_cfg = EasyDict()

# T5 encoder
wan_shared_cfg.t5_model = 'umt5_xxl'
wan_shared_cfg.t5_dtype = torch.bfloat16
wan_shared_cfg.text_len = 512              # Fixed text sequence length

# Transformer
wan_shared_cfg.param_dtype = torch.bfloat16  # Model parameter dtype

# Inference
wan_shared_cfg.num_train_timesteps = 1000   # Diffusion timesteps
wan_shared_cfg.sample_fps = 16              # Video frame rate
```

---

## Model Initialization

### File: `wan/modules/model.py` (Lines 372-509)

```python
class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting text-to-video and image-to-video.
    """
    
    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,              # VAE latent channels
                 dim=2048,               # Override by config (1536 for 1.3B)
                 ffn_dim=8192,           # Override by config (8960 for 1.3B)
                 freq_dim=256,
                 text_dim=4096,          # T5-XXL output dimension
                 out_dim=16,
                 num_heads=16,           # Override by config (12 for 1.3B)
                 num_layers=32,          # Override by config (30 for 1.3B)
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        
        super().__init__()
        
        # Store configuration
        self.model_type = model_type
        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
```

**Step 1: Patch Embedding**

```python
        # 3D Convolution for patch embedding
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, 
            kernel_size=patch_size, 
            stride=patch_size)
        # Input:  [16, F, H, W]
        # Output: [1536, F, H/2, W/2]  (for patch_size=(1,2,2))
```

**Step 2: Text Embedding MLP**

```python
        # Two-layer MLP with GELU activation
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),       # 4096 → 1536
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))            # 1536 → 1536
        # Input:  [B, 512, 4096] (from T5)
        # Output: [B, 512, 1536]
```

**Step 3: Time Embedding**

```python
        # Time embedding: sinusoidal → MLP → projection
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),       # 256 → 1536
            nn.SiLU(),
            nn.Linear(dim, dim))            # 1536 → 1536
        
        self.time_projection = nn.Sequential(
            nn.SiLU(), 
            nn.Linear(dim, dim * 6))        # 1536 → 9216
        # Output: [B, 6, 1536] - six modulation parameters
```

**Step 4: Transformer Blocks**

```python
        # Determine cross-attention type based on model variant
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        
        # Create 30 transformer blocks
        self.blocks = nn.ModuleList([
            WanAttentionBlock(
                cross_attn_type, 
                dim,                # 1536
                ffn_dim,            # 8960
                num_heads,          # 12
                window_size,        # (-1, -1) - global attention
                qk_norm,            # True
                cross_attn_norm,    # True
                eps                 # 1e-6
            )
            for _ in range(num_layers)  # 30 blocks
        ])
```

**Step 5: Output Head**

```python
        # Final output head
        self.head = Head(dim, out_dim, patch_size, eps)
        # Input:  [B, L, 1536]
        # Output: [B, L, 64]  (64 = 16 channels × 1×2×2 patch)
```

**Step 6: RoPE Frequencies**

```python
        # Precompute RoPE frequencies
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads  # 128 for 1.3B model
        
        # Create separate frequencies for frame, height, width
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),  # Frame dimension
            rope_params(1024, 2 * (d // 6)),       # Height dimension
            rope_params(1024, 2 * (d // 6))        # Width dimension
        ], dim=1)
        # Shape: [1024, 128/2] = [1024, 64] (complex numbers)
```

**Step 7: Image Embedding (I2V only)**

```python
        # Only for image-to-video and first-last-frame tasks
        if model_type == 'i2v' or model_type == 'flf2v':
            self.img_emb = MLPProj(
                1280,                           # CLIP feature dimension
                dim,                            # 1536
                flf_pos_emb=model_type == 'flf2v'
            )
```

**Step 8: Weight Initialization**

```python
        # Initialize weights
        self.init_weights()
```

---

## Forward Pass Walkthrough

### File: `wan/modules/model.py` (Lines 511-600)

```python
def forward(self, x, t, context, seq_len, clip_fea=None, y=None):
    r"""
    Forward pass through the diffusion model
    
    Args:
        x (List[Tensor]): List of video latents [C_in, F, H, W]
        t (Tensor): Timesteps [B]
        context (List[Tensor]): List of text embeddings [L, C]
        seq_len (int): Maximum sequence length
        clip_fea (Tensor, optional): CLIP features for I2V
        y (List[Tensor], optional): Conditional video for I2V
    
    Returns:
        List[Tensor]: Denoised latents [C_out, F, H, W]
    """
```

### Step 1: Device and Frequency Setup

```python
    # Get device from model parameters
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)
```

### Step 2: Concatenate Conditional Video (I2V only)

```python
    # For I2V: concatenate conditional frames with noisy frames
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        # Doubles the frame dimension
```

### Step 3: Patch Embedding

```python
    # Apply 3D convolution to create patches
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    # Input:  List of [C, F, H, W]
    # After:  List of [1, 1536, F, H/2, W/2]
    
    # Store grid sizes for RoPE and unpatchify
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    # Shape: [B, 3] - stores (F, H/2, W/2) for each sample
    
    # Flatten spatial-temporal dimensions
    x = [u.flatten(2).transpose(1, 2) for u in x]
    # Shape: [1, F*H*W, 1536] for each sample
    
    # Get actual sequence lengths
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    
    # Pad to maximum sequence length
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
        for u in x
    ])
    # Final shape: [B, seq_len, 1536]
    # e.g., [1, 131072, 1536] with padding for 126360 actual tokens
```

### Step 4: Time Embeddings

```python
    # Create time embeddings with mixed precision
    with amp.autocast(dtype=torch.float32):
        # Sinusoidal encoding
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).float())
        # Shape: [B, 1536]
        
        # Project to modulation parameters
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        # Shape: [B, 6, 1536]
        # 6 parameters: shift1, scale1, gate1, shift2, scale2, gate2
        
        assert e.dtype == torch.float32 and e0.dtype == torch.float32
```

### Step 5: Text Context Preparation

```python
    # Process text embeddings
    context_lens = None  # Not using variable length for T2V
    
    # Pad text sequences and apply MLP
    context = self.text_embedding(
        torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ]))
    # Input:  List of [≤512, 4096]
    # Output: [B, 512, 1536]
```

### Step 6: Image Embedding (I2V only)

```python
    # Add CLIP image features for I2V
    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)  # [B, 257, 1536]
        context = torch.concat([context_clip, context], dim=1)
        # Final: [B, 257+512, 1536] = [B, 769, 1536]
```

### Step 7: Transformer Blocks

```python
    # Prepare arguments for all blocks
    kwargs = dict(
        e=e0,                      # Time modulation params [B, 6, 1536]
        seq_lens=seq_lens,         # Actual sequence lengths [B]
        grid_sizes=grid_sizes,     # Grid dimensions [B, 3]
        freqs=self.freqs,          # RoPE frequencies [1024, 64]
        context=context,           # Text embeddings [B, 512, 1536]
        context_lens=context_lens  # None for T2V
    )
    
    # Apply 30 transformer blocks sequentially
    for block in self.blocks:
        x = block(x, **kwargs)
        # Shape: [B, seq_len, 1536] (unchanged through blocks)
```

### Step 8: Output Head

```python
    # Final prediction head
    x = self.head(x, e)
    # Input:  [B, seq_len, 1536]
    # Output: [B, seq_len, 64]  (64 = 16 × 1 × 2 × 2)
```

### Step 9: Unpatchify

```python
    # Reconstruct spatial-temporal structure
    x = self.unpatchify(x, grid_sizes)
    # Output: List of [16, F, H, W]
    
    return [u.float() for u in x]
```

---

## Transformer Block Implementation

### File: `wan/modules/model.py` (Lines 238-318)

```python
class WanAttentionBlock(nn.Module):
    
    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        
        # Store parameters
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
```

**Layers Initialization**:

```python
        # Layer normalizations
        self.norm1 = WanLayerNorm(dim, eps)  # Before self-attention
        self.norm2 = WanLayerNorm(dim, eps)  # Before FFN
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) \
            if cross_attn_norm else nn.Identity()  # Before cross-attention
        
        # Self-attention module
        self.self_attn = WanSelfAttention(
            dim, num_heads, window_size, qk_norm, eps)
        
        # Cross-attention module (T2V or I2V variant)
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](
            dim, num_heads, (-1, -1), qk_norm, eps)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),        # 1536 → 8960
            nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))        # 8960 → 1536
        
        # Learnable modulation parameters
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        # Shape: [1, 6, 1536]
```

**Forward Pass**:

```python
    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        r"""
        Args:
            x (Tensor): Video tokens [B, L, 1536]
            e (Tensor): Time modulation [B, 6, 1536]
            seq_lens (Tensor): Sequence lengths [B]
            grid_sizes (Tensor): Grid dimensions [B, 3]
            freqs (Tensor): RoPE frequencies [1024, 64]
            context (Tensor): Text embeddings [B, 512, 1536]
            context_lens (Tensor): Text lengths (None for T2V)
        """
```

**Self-Attention Block**:

```python
        # Compute modulation parameters (always in FP32)
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e).chunk(6, dim=1)
        # e is now a tuple of 6 tensors, each [B, 1, 1536]
        
        # Apply self-attention with modulation
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1]) + e[0],  # Modulated input
            seq_lens, 
            grid_sizes, 
            freqs
        )
        # y shape: [B, L, 1536]
        
        # Gated residual connection
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[2]  # Gate with e[2]
        # x shape: [B, L, 1536]
```

**Cross-Attention and FFN Block**:

```python
        # Cross-attention & FFN function
        def cross_attn_ffn(x, context, context_lens, e):
            # Cross-attention (text conditioning)
            x = x + self.cross_attn(
                self.norm3(x),      # Optionally normalize video
                context,             # Text embeddings
                context_lens         # Text lengths
            )
            
            # Feed-forward network with modulation
            y = self.ffn(
                self.norm2(x).float() * (1 + e[4]) + e[3]  # Modulated input
            )
            
            # Gated residual connection
            with amp.autocast(dtype=torch.float32):
                x = x + y * e[5]  # Gate with e[5]
            
            return x
        
        # Apply cross-attention and FFN
        x = cross_attn_ffn(x, context, context_lens, e)
        return x
```

---

## Attention Implementation

### Self-Attention: File `wan/modules/model.py` (Lines 105-160)

```python
class WanSelfAttention(nn.Module):
    
    def __init__(self, dim, num_heads, window_size=(-1, -1), 
                 qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 128 for 1.3B
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        
        # Linear projections
        self.q = nn.Linear(dim, dim)  # Query
        self.k = nn.Linear(dim, dim)  # Key
        self.v = nn.Linear(dim, dim)  # Value
        self.o = nn.Linear(dim, dim)  # Output
        
        # Query/Key normalization
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
```

**Forward Pass**:

```python
    def forward(self, x, seq_lens, grid_sizes, freqs):
        r"""
        Args:
            x (Tensor): Input [B, L, 1536]
            seq_lens (Tensor): Sequence lengths [B]
            grid_sizes (Tensor): Grid dimensions [B, 3] (F, H, W)
            freqs (Tensor): RoPE frequencies [1024, 64]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        
        # Query, key, value projections
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)  # [B, L, 12, 128]
            k = self.norm_k(self.k(x)).view(b, s, n, d)  # [B, L, 12, 128]
            v = self.v(x).view(b, s, n, d)               # [B, L, 12, 128]
            return q, k, v
        
        q, k, v = qkv_fn(x)
        
        # Apply RoPE to queries and keys
        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),  # Apply 3D RoPE
            k=rope_apply(k, grid_sizes, freqs),  # Apply 3D RoPE
            v=v,                                 # No RoPE on values
            k_lens=seq_lens,                     # Variable length support
            window_size=self.window_size         # Window attention (disabled)
        )
        # Output: [B, L, 12, 128]
        
        # Combine heads and project
        x = x.flatten(2)  # [B, L, 1536]
        x = self.o(x)     # [B, L, 1536]
        return x
```

### Cross-Attention: File `wan/modules/model.py` (Lines 162-184)

```python
class WanT2VCrossAttention(WanSelfAttention):
    
    def forward(self, x, context, context_lens):
        r"""
        Args:
            x (Tensor): Video tokens [B, L1, 1536]
            context (Tensor): Text embeddings [B, L2, 1536]  (L2=512)
            context_lens (Tensor): Text lengths [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        
        # Query from video, Key/Value from text
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        # Shape: [B, L1, 12, 128]
        
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        # Shape: [B, 512, 12, 128]
        
        v = self.v(context).view(b, -1, n, d)
        # Shape: [B, 512, 12, 128]
        
        # Compute attention (no RoPE for cross-attention)
        x = flash_attention(q, k, v, k_lens=context_lens)
        # Output: [B, L1, 12, 128]
        
        # Combine heads and project
        x = x.flatten(2)  # [B, L1, 1536]
        x = self.o(x)     # [B, L1, 1536]
        return x
```

### Flash Attention: File `wan/modules/attention.py` (Lines 24-131)

```python
def flash_attention(
    q, k, v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    Efficient attention using Flash Attention 2/3
    
    Args:
        q: [B, Lq, Nq, C1] - Queries
        k: [B, Lk, Nk, C1] - Keys
        v: [B, Lk, Nk, C2] - Values (Nq must be divisible by Nk)
        q_lens: [B] - Query sequence lengths
        k_lens: [B] - Key sequence lengths
        ...
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == 'cuda' and q.size(-1) <= 256
    
    # Get parameters
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype
    
    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)
```

**Preprocessing**:

```python
    # Preprocess query (handle variable lengths)
    if q_lens is None:
        q = half(q.flatten(0, 1))  # [B*Lq, Nq, C1]
        q_lens = torch.tensor([lq] * b, dtype=torch.int32).to(
            device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))
    
    # Preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))  # [B*Lk, Nk, C1]
        v = half(v.flatten(0, 1))  # [B*Lk, Nk, C2]
        k_lens = torch.tensor([lk] * b, dtype=torch.int32).to(
            device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))
    
    # Ensure consistent dtypes
    q = q.to(v.dtype)
    k = k.to(v.dtype)
    
    # Optional query scaling
    if q_scale is not None:
        q = q * q_scale
```

**Apply Flash Attention**:

```python
    # Use Flash Attention 3 if available, otherwise Flash Attention 2
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic
        )[0].unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic
        ).unflatten(0, (b, lq))
    
    # Output with original dtype
    return x.type(out_dtype)
```

---

## Helper Functions

### RoPE (Rotary Position Embedding)

**RoPE Parameters**: File `wan/modules/model.py` (Lines 32-40)

```python
@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    """
    Generate RoPE frequency parameters
    
    Args:
        max_seq_len: Maximum sequence length (1024)
        dim: Dimension (varies for F, H, W)
        theta: Base frequency (10000)
    
    Returns:
        Complex tensor [max_seq_len, dim/2]
    """
    assert dim % 2 == 0
    
    # Compute frequencies
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(
            theta,
            torch.arange(0, dim, 2).to(torch.float64).div(dim)
        )
    )
    # Shape: [max_seq_len, dim/2]
    
    # Convert to complex numbers (for rotation)
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    # Returns: complex tensor [max_seq_len, dim/2]
    return freqs
```

**RoPE Application**: File `wan/modules/model.py` (Lines 43-71)

```python
@amp.autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    """
    Apply 3D RoPE to input tensor
    
    Args:
        x: Input [B, L, N, C] (e.g., [1, 126360, 12, 128])
        grid_sizes: [B, 3] with (F, H, W) dimensions
        freqs: Precomputed frequencies [1024, C/2]
    
    Returns:
        Rotated tensor [B, L, N, C]
    """
    n, c = x.size(2), x.size(3) // 2  # n=12, c=64
    
    # Split frequencies for frame, height, width
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    # Three tensors with dims: [1024, 42], [1024, 11], [1024, 11]
    
    # Loop over samples in batch
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w  # e.g., 81 * 30 * 52 = 126360
        
        # Convert to complex for rotation
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )
        # Shape: [seq_len, n, c] complex
        
        # Build 3D frequency grid
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),  # Frame freq
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),  # Height freq
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)   # Width freq
        ], dim=-1).reshape(seq_len, 1, -1)
        # Shape: [seq_len, 1, c] complex
        
        # Apply rotation (complex multiplication)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        # Shape: [seq_len, n, c*2]
        
        # Concatenate with non-rotated part (if any)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        
        output.append(x_i)
    
    return torch.stack(output).float()
```

### Sinusoidal Embedding

**File**: `wan/modules/model.py` (Lines 18-29)

```python
def sinusoidal_embedding_1d(dim, position):
    """
    Sinusoidal positional encoding for timesteps
    
    Args:
        dim: Embedding dimension (256)
        position: Timestep values [B]
    
    Returns:
        Embeddings [B, 256]
    """
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    
    # Compute sinusoids
    sinusoid = torch.outer(
        position, 
        torch.pow(10000, -torch.arange(half).to(position).div(half))
    )
    # Shape: [B, 128]
    
    # Concatenate cos and sin
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    # Shape: [B, 256]
    return x
```

### Normalization Layers

**RMSNorm**: File `wan/modules/model.py` (Lines 73-90)

```python
class WanRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        """
        Args:
            x (Tensor): [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight
    
    def _norm(self, x):
        # RMS normalization: x / sqrt(mean(x^2) + eps)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

**LayerNorm**: File `wan/modules/model.py` (Lines 92-103)

```python
class WanLayerNorm(nn.LayerNorm):
    """Custom LayerNorm with automatic FP32 casting"""
    
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)
    
    def forward(self, x):
        """
        Args:
            x (Tensor): [B, L, C]
        """
        # Always compute in FP32 for stability
        return super().forward(x.float()).type_as(x)
```

### Unpatchify

**File**: `wan/modules/model.py` (Lines 602-626)

```python
def unpatchify(self, x, grid_sizes):
    r"""
    Reconstruct video tensors from patch embeddings
    
    Args:
        x (List[Tensor]): Patchified features [L, C_out × prod(patch_size)]
                         e.g., [126360, 64]
        grid_sizes (Tensor): Grid dimensions [B, 3] (F, H/2, W/2)
    
    Returns:
        List[Tensor]: Reconstructed videos [C_out, F, H, W]
    """
    c = self.out_dim  # 16 channels
    out = []
    
    for u, v in zip(x, grid_sizes.tolist()):
        # Remove padding and reshape
        u = u[:math.prod(v)].view(*v, *self.patch_size, c)
        # Shape: [F, H/2, W/2, 1, 2, 2, 16]
        
        # Rearrange dimensions
        u = torch.einsum('fhwpqrc->cfphqwr', u)
        # Shape: [16, F, 1, H/2, 2, W/2, 2]
        
        # Merge patches
        u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
        # Shape: [16, F, H, W]
        
        out.append(u)
    
    return out
```

---

## Usage Example

### Loading and Running the Model

```python
from wan.configs import WAN_CONFIGS
from wan.modules.model import WanModel
import torch

# Load configuration
config = WAN_CONFIGS['t2v-1.3B']

# Initialize model
model = WanModel(
    model_type='t2v',
    patch_size=config.patch_size,
    text_len=config.text_len,
    in_dim=16,
    dim=config.dim,
    ffn_dim=config.ffn_dim,
    freq_dim=config.freq_dim,
    text_dim=4096,
    out_dim=16,
    num_heads=config.num_heads,
    num_layers=config.num_layers,
    window_size=config.window_size,
    qk_norm=config.qk_norm,
    cross_attn_norm=config.cross_attn_norm,
    eps=config.eps
).to('cuda', dtype=torch.bfloat16)

# Prepare inputs
video_latents = [torch.randn(16, 81, 60, 104, device='cuda', dtype=torch.bfloat16)]
timesteps = torch.tensor([500], device='cuda')
text_embeddings = [torch.randn(512, 4096, device='cuda', dtype=torch.bfloat16)]

# Forward pass
with torch.no_grad():
    denoised = model(
        x=video_latents,
        t=timesteps,
        context=text_embeddings,
        seq_len=131072
    )
    
print(f"Output shape: {denoised[0].shape}")  # [16, 81, 60, 104]
```

---

## Summary

### Key Implementation Details

1. **Modular Design**: Separate classes for self-attention, cross-attention, blocks, and model
2. **Mixed Precision**: BF16 for efficiency, FP32 for stability-critical operations
3. **Flash Attention**: Essential for handling 126K tokens efficiently
4. **3D RoPE**: Separate frequencies for temporal and spatial dimensions
5. **Adaptive Modulation**: Time embeddings modulate every layer
6. **Cross-Attention**: Text conditioning happens in every block

### Critical Code Locations

| Feature | File | Lines |
|---------|------|-------|
| Main model | `model.py` | 372-650 |
| Transformer block | `model.py` | 238-318 |
| Self-attention | `model.py` | 105-160 |
| Cross-attention | `model.py` | 162-184 |
| Flash attention | `attention.py` | 24-131 |
| RoPE | `model.py` | 32-71 |
| Configuration | `wan_t2v_1_3B.py` | 1-29 |

---

## Next Steps

- **[Back to Main →](./wan21_diffusion_transformer_1.3B.md)**: Complete documentation overview

[← Back to Main Documentation](./wan21_diffusion_transformer_1.3B.md)





