# API Reference

Complete API documentation for the Kenobi package.

## Table of Contents

- [Models](#models)
  - [WANT2V](#want2v)
  - [WanDiTModel](#wanditmodel)
  - [Wan21VAE](#wan21vae)
  - [T5EncoderModel](#t5encodermodel)
- [Attention Modules](#attention-modules)
- [Transformer Components](#transformer-components)
- [VAE Components](#vae-components)
- [Configuration](#configuration)
- [Training](#training)
- [Utilities](#utilities)

---

## Models

### WANT2V

Complete text-to-video generation pipeline. Device and precision are defined per sub-model in config (`dit`, `vae`, `t5`), not at pipeline level.

**Location**: `kenobi.models.wan21.want2v.WANT2V`

#### Constructor

```python
WANT2V(cfg: DictConfig)
```

**Parameters**:
- `cfg` (DictConfig): Resolved pipeline config with nested `dit`, `vae`, `t5` keys. Must include `model_id`, `checkpoint_dir`, and sub-configs for each component. Device/precision come from each sub-config.

#### Class Methods

##### `from_config`

Create WANT2V instance from config. Accepts **config path** (str), **DictConfig**, or **dict**. Optional `config_dir` when `config` is a string. Kwargs are merged into the config.

```python
@classmethod
def from_config(
    cls,
    config: Union[str, DictConfig, dict],
    config_dir: Optional[str] = None,
    **kwargs
) -> "WANT2V"
```

**Parameters**:
- `config`: Config path (e.g. `"model/want2v_t2v_1.3b"`), DictConfig, or dict
- `config_dir`: Directory for config files when `config` is a string (default: `"kenobi/configs"`)
- `**kwargs`: Overrides merged into config (e.g. `checkpoint_dir=...`, `dit=dict(attention_type="flash")`)

**Returns**: WANT2V instance

**Example**:
```python
model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
    checkpoint_dir="models/wan21/Wan2.1-T2V-1.3B",
)
```

#### Instance Methods

##### `generate`

Generate video from text prompt.

```python
def generate(
    self,
    input_prompt: str,
    size: Tuple[int, int] = (832, 480),
    frame_num: int = 81,
    sampling_steps: int = 50,
    guide_scale: float = 6.0,
    seed: Optional[int] = None,
    offload_model: bool = False,
) -> torch.Tensor
```

**Parameters**:
- `input_prompt` (str): Text description of video
- `size` (Tuple[int, int]): Video resolution (width, height)
- `frame_num` (int): Number of frames to generate
- `sampling_steps` (int): Diffusion sampling steps
- `guide_scale` (float): Classifier-free guidance scale
- `seed` (Optional[int]): Random seed for reproducibility
- `offload_model` (bool): Offload models to CPU after use

**Returns**: torch.Tensor of shape (B, C, T, H, W)

**Example**:
```python
video = model.generate(
    input_prompt="A beautiful sunset over the ocean",
    size=(832, 480),
    frame_num=49,
    sampling_steps=50,
    seed=42,
)
```

##### `save_video`

Save video tensor to file.

```python
def save_video(
    self,
    video: torch.Tensor,
    output_path: str,
    fps: int = 16,
) -> None
```

**Parameters**:
- `video` (torch.Tensor): Video tensor of shape (B, C, T, H, W)
- `output_path` (str): Path to save video file
- `fps` (int): Frames per second

**Example**:
```python
model.save_video(video, "output/sunset.mp4", fps=24)
```

---

### WanDiTModel

Diffusion Transformer model with pluggable attention. **Constructor accepts only DictConfig**; use `from_config()` for all instantiation.

**Location**: `kenobi.models.wan21.dit.model.WanDiTModel`

#### Constructor

```python
WanDiTModel(cfg: DictConfig)
```

**Parameters**:
- `cfg` (DictConfig): Resolved DiT config (e.g. from `dit_base` / `wan21_1.3b`). Includes `dim`, `num_layers`, `num_heads`, `patch_size`, `attention_type`, `device`, `precision`, `checkpoint_dir` / `model_path`, `load_weights`, etc.

#### Class Methods

##### `from_config`

Create WanDiTModel from config path, DictConfig, or dict. Optional `config_dir` when `config` is a string.

```python
@classmethod
def from_config(
    cls,
    config: Union[str, DictConfig, dict],
    config_dir: Optional[str] = None,
    **kwargs
) -> "WanDiTModel"
```

**Example**:
```python
dit = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    load_weights=True,
)
# Or from dict
dit = WanDiTModel.from_config({"dim": 1536, "num_layers": 30, "load_weights": False})
```

#### Instance Methods

##### `forward`

```python
def forward(
    self,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    text: Optional[Union[str, torch.Tensor]] = None,
    text_embeddings: Optional[list] = None,
    mask: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
) -> torch.Tensor
```

**Parameters**:
- `x` (torch.Tensor): Noisy latent tensor (B, C, T, H, W)
- `timesteps` (torch.Tensor): Timestep tensor (B,)
- `text_embeddings` (Optional[list]): List of text embedding tensors [B x (L, text_dim)]
- `mask` (Optional[torch.Tensor]): Attention mask
- `seq_len` (Optional[int]): Sequence length

**Returns**: Predicted noise tensor (B, C, T, H, W)

---

### Wan21VAE

3D Video Variational Autoencoder. **Constructor accepts only DictConfig**; use `from_config()` for all instantiation.

**Location**: `kenobi.models.wan21.vae.model.Wan21VAE`

#### Constructor

```python
Wan21VAE(cfg: DictConfig)
```

**Parameters**:
- `cfg` (DictConfig): Resolved VAE config (e.g. from `vae_base` / `wan21_vae`). Includes `z_channels`, `hidden_size`, `temporal_length`, `latent_mean`, `latent_std`, `device`, `precision`, `model_path` / `checkpoint_dir`, `load_weights`, etc.

#### Class Methods

##### `from_config`

Create Wan21VAE from config path, DictConfig, or dict. Optional `config_dir` when `config` is a string.

```python
@classmethod
def from_config(
    cls,
    config: Union[str, DictConfig, dict],
    config_dir: Optional[str] = None,
    **kwargs
) -> "Wan21VAE"
```

#### Instance Methods

##### `encode`

Encode video to latent distribution.

```python
def encode(
    self,
    x: torch.Tensor
) -> DiagonalGaussianDistribution
```

**Parameters**:
- `x` (torch.Tensor): Video tensor (B, C, T, H, W)

**Returns**: DiagonalGaussianDistribution with `sample()` and `mode()` methods

**Example**:
```python
latent_dist = vae.encode(video)
latent = latent_dist.sample()
```

##### `decode`

Decode latent to video.

```python
def decode(
    self,
    z: torch.Tensor
) -> torch.Tensor
```

**Parameters**:
- `z` (torch.Tensor): Latent tensor (B, C, T, H, W)

**Returns**: Reconstructed video tensor (B, 3, T, H, W)

**Example**:
```python
reconstructed = vae.decode(latent)
```

---

### T5EncoderModel

UMT5-XXL text encoder model. **Constructor accepts only DictConfig**; use `from_config()` for all instantiation.

**Location**: `kenobi.models.wan21.t5.T5EncoderModel`

**Note**: This is the public API class. Internally wraps the `T5Encoder` class.

#### Constructor

```python
T5EncoderModel(cfg: DictConfig)
```

**Parameters**:
- `cfg` (DictConfig): Resolved T5 config with `text_len`, `precision`, `device`, `device_id`, `model_path`, `tokenizer_path`, etc.

#### Class Methods

##### `from_config`

Create T5EncoderModel from config path, DictConfig, or dict.

```python
@classmethod
def from_config(
    cls,
    config: Union[str, DictConfig, dict],
    config_dir: Optional[str] = None,
    **kwargs
) -> "T5EncoderModel"
```

#### Instance Methods

##### `encode`

Encode text to embeddings.

```python
def encode(
    self,
    texts: Union[str, List[str]]
) -> torch.Tensor
```

**Parameters**:
- `texts` (Union[str, List[str]]): Text string or list of strings

**Returns**: Text embeddings (B, L, D)

---

## Attention Modules

Attention implementations live in the **`holocron`** package (not under `kenobi`). Kenobi/WAN models select a plugin via config (`attention_type`: `"flash"`, `"sdpa"`, `"vanilla"`).

### FlashAttentionPlugin

Flash Attention 2/3 with SDPA fallback.

**Location**: `holocron.modules.attention.flash_attention.FlashAttentionPlugin`

```python
FlashAttentionPlugin(
    dim: int,
    num_heads: int,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    qk_norm: bool = True,
    eps: float = 1e-6,
    fa_version: Optional[int] = None,
    deterministic: bool = False,
)
```

### SDPAttentionPlugin

PyTorch `scaled_dot_product_attention`.

**Location**: `holocron.modules.attention.sdpa_attention.SDPAttentionPlugin`

```python
SDPAttentionPlugin(
    dim: int,
    num_heads: int,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    qk_norm: bool = True,
    eps: float = 1e-6,
)
```

### VanillaAttentionPlugin

Explicit attention (useful for debugging).

**Location**: `holocron.modules.attention.vanilla_attention.VanillaAttentionPlugin`

```python
VanillaAttentionPlugin(
    dim: int,
    num_heads: int,
    dropout: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    qk_norm: bool = True,
    eps: float = 1e-6,
)
```

**`forward` (self-attention plugins)** — see `holocron.modules.attention.base_attention.BaseAttention` for the full contract:

```python
def forward(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: Optional[torch.Tensor] = None,
    k_lens: Optional[torch.Tensor] = None,
    causal: bool = False,
) -> torch.Tensor
```

---

## Transformer Components

### TransformerBlock

Self-attention (and optional cross-attention) plus FFN; attention backend chosen via `attention_type`.

**Location**: `holocron.modules.transformer.transformer_block.TransformerBlock`

```python
TransformerBlock(
    dim: int,
    num_heads: int,
    ffn_dim: Optional[int] = None,
    dropout: float = 0.0,
    attention_type: str = "flash",
    qk_norm: bool = True,
    use_cross_attn: bool = False,
    use_gated_ffn: bool = False,
    eps: float = 1e-6,
)
```

**Parameters**:
- `dim` (int): Model dimension
- `num_heads` (int): Number of attention heads
- `attention_type` (str): `"flash"`, `"sdpa"`, or `"vanilla"`
- `ffn_dim` (Optional[int]): FFN hidden size (default `4 * dim`)
- `dropout` (float): Dropout rate
- `use_cross_attn` (bool): Include cross-attention sublayer
- `use_gated_ffn` (bool): Gated FFN variant

### FeedForward

Feedforward network (MLP).

**Location**: `holocron.modules.transformer.feedforward.FeedForward`

```python
FeedForward(
    dim: int,
    hidden_dim: Optional[int] = None,
    dropout: float = 0.0,
    activation: str = "gelu",
    bias: bool = True,
)
```

### QKNorm

Query-Key normalization layer.

**Location**: `holocron.modules.transformer.qk_norm.QKNorm`

```python
QKNorm(
    dim: int,
    num_heads: int,
    eps: float = 1e-6,
    norm_type: str = "rms",
)
```

---

## VAE Components

### Encoder3d

Full 3D causal video encoder stack (replaces legacy per-block “EncoderBlock” docs).

**Location**: `holocron.modules.vae.encoder_decoder.Encoder3d`

```python
Encoder3d(
    dim: int = 128,
    z_dim: int = 4,
    dim_mult: List[int] = [1, 2, 4, 4],
    num_res_blocks: int = 2,
    attn_scales: List[float] = [],
    temporal_downsample: List[bool] = [False, True, True],
    dropout: float = 0.0,
    debug: bool = False,
)
```

### Decoder3d

Full 3D causal video decoder stack.

**Location**: `holocron.modules.vae.encoder_decoder.Decoder3d`

```python
Decoder3d(
    dim: int = 128,
    z_dim: int = 4,
    dim_mult: List[int] = [1, 2, 4, 4],
    num_res_blocks: int = 2,
    attn_scales: List[float] = [],
    temporal_upsample: List[bool] = [True, True, False],
    dropout: float = 0.0,
    debug: bool = False,
)
```

### CausalConv3d

Causal 3D convolution for temporal processing.

**Location**: `holocron.modules.vae.causal_conv.CausalConv3d`

```python
CausalConv3d(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, int, int]],
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
)
```

---

## Configuration

### load_config

Load Hydra configuration.

**Location**: `kenobi.utils.config_utils.load_config`

```python
def load_config(
    config_path: str,
    config_name: str,
    overrides: Optional[List[str]] = None,
) -> DictConfig
```

**Parameters**:
- `config_path` (str): Path to the config directory (e.g. `"kenobi/configs"`)
- `config_name` (str): Config name relative to config_path, without `.yaml` (e.g. `"model/dit/wan21_1.3b"`)
- `overrides` (Optional[List[str]]): Hydra overrides (e.g. `["num_layers=40"]`)

**Returns**: OmegaConf DictConfig object

**Example**:
```python
from kenobi.utils.config_utils import load_config

cfg = load_config(
    "kenobi/configs",
    "model/dit/wan21_1.3b",
    overrides=["num_layers=40", "attention_type=flash"],
)
```

---

## Training

### WanDiTLightningModule

PyTorch Lightning module for DiT training. Builds `WanDiTModel` via `from_config()` from the provided config (path, DictConfig, or dict).

**Location**: `kenobi.models.wan21.dit.lightning_module.WanDiTLightningModule`

```python
WanDiTLightningModule(
    config: Optional[DictConfig] = None,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    **kwargs
)
```

**Class method**: `from_config(config_path, learning_rate=..., weight_decay=..., **kwargs)` — composes Hydra config from `config_path` and instantiates the module.

**Methods**:
- `training_step()`: Training step
- `validation_step()`: Validation step
- `configure_optimizers()`: Optimizer configuration

### VideoDataModule

PyTorch Lightning data module (placeholder).

**Location**: `kenobi.training.data.data_module.VideoDataModule`

```python
VideoDataModule(
    batch_size: int = 8,
    num_workers: int = 4,
)
```

---

## Utilities

### download_wan21_model

Download model from HuggingFace Hub.

**Location**: `kenobi.utils.wan21_utils.download_wan21_model`

```python
def download_wan21_model(
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
    local_dir: str = "models/wan21/Wan2.1-T2V-1.3B",
    force_download: bool = False,
) -> Path
```

**Parameters**:
- `model_id` (str): HuggingFace model ID
- `local_dir` (str): Local directory to save model
- `force_download` (bool): Force re-download even if exists

**Returns**: Path to downloaded model directory

---

## Type Hints

Common type hints used throughout the API:

```python
from typing import Optional, List, Tuple, Union
import torch
from omegaconf import DictConfig

# Video tensor: (batch, channels, time, height, width)
VideoTensor = torch.Tensor  # Shape: (B, C, T, H, W)

# Text embedding: (batch, sequence_length, dimension)
TextEmbedding = torch.Tensor  # Shape: (B, L, D)

# Latent tensor: (batch, latent_channels, time, height, width)
LatentTensor = torch.Tensor  # Shape: (B, C_lat, T, H, W)
```

---

## Usage Examples

### Complete Pipeline

```python
from kenobi.models import WANT2V

# Load model (checkpoint_dir and device/precision in config or kwargs)
model = WANT2V.from_config(
    config="model/want2v_t2v_1.3b",
    config_dir="kenobi/configs",
    checkpoint_dir="models/wan21/Wan2.1-T2V-1.3B",
)

# Generate
video = model.generate(
    input_prompt="A beautiful landscape",
    size=(832, 480),
    frame_num=49,
    sampling_steps=50,
)

# Save
model.save_video(video, "output.mp4", fps=24)
```

### Custom DiT Forward Pass

```python
from kenobi.models.wan21.dit import WanDiTModel
import torch

# Load DiT (device/precision from config)
dit = WanDiTModel.from_config(
    config="model/dit/wan21_1.3b",
    config_dir="kenobi/configs",
    load_weights=True,
)

# Prepare inputs; text_embeddings as list of per-sample tensors
noisy_latent = torch.randn(1, 16, 8, 32, 32).to(dit.device)
timesteps = torch.tensor([500], device=dit.device)
text_embeddings = [torch.randn(512, 4096, device=dit.device, dtype=dit.dtype)]

# Forward pass
with torch.no_grad():
    predicted_noise = dit(noisy_latent, timesteps, text_embeddings=text_embeddings)
```

### VAE Encode/Decode

```python
from kenobi.models.wan21.vae import Wan21VAE
import torch

# Load VAE
vae = Wan21VAE.from_config(
    config="model/vae/wan21_vae",
    config_dir="kenobi/configs",
    load_weights=True,
)

# Encode
video = torch.randn(1, 3, 16, 256, 256).cuda()
latent_dist = vae.encode(video)
latent = latent_dist.sample()

# Decode
reconstructed = vae.decode(latent)
```

---

## Error Handling

All major functions raise appropriate exceptions:

- `FileNotFoundError`: Missing checkpoint or config file
- `ValueError`: Invalid parameter values
- `RuntimeError`: CUDA/model errors
- `ConfigKeyError`: Missing or invalid config keys

**Example**:
```python
try:
    model = WANT2V.from_config(
        config="model/want2v_t2v_1.3b",
        config_dir="kenobi/configs",
        checkpoint_dir="invalid/path",  # merged into config
    )
except FileNotFoundError as e:
    print(f"Checkpoint not found: {e}")
except ValueError as e:
    print(f"Invalid configuration: {e}")
```

---

## Version Compatibility

- **PyTorch**: >= 2.0.0
- **Hydra**: >= 1.3.0
- **PyTorch Lightning**: >= 2.0.0
- **Python**: >= 3.10

---

For runnable CLI usage of all three WAN2.1 variants, see the root [`README.md`](../../README.md) and [`configuration.md`](configuration.md).
