# Yoda Model Configuration

This directory contains Yoda-specific model configurations that **inherit** from kenobi configs as the single source of truth.

## Architecture

```
yoda/config/model/yoda_1.3b.yaml
  ├── Inherits: /model/dit/wan21_1.3b.yaml → dit_base.yaml (from kenobi)
  ├── Inherits: /model/vae/wan21_vae.yaml → vae_base.yaml (from kenobi)
  ├── Inherits: /model/t5/umt5_xxl.yaml → t5_base.yaml (from kenobi)
  └── Adds: Yoda-specific settings (freeze, diffusion, history guidance)
```

## How It Works

### 1. Hydra Search Path Plugin
The `train_yoda.py` script registers kenobi's config directory as an additional search path:

```python
class YodaSearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(provider="yoda-plugin", path=f"file://{kenobi_config_dir}")
```

This makes kenobi configs accessible to Hydra **without symlinks or file duplication**.

### 2. Hydra Defaults Composition
In `yoda_1.3b.yaml`:
```yaml
defaults:
  # Absolute paths (/) reference kenobi/configs/ via search path
  - /model/dit@dit: wan21_1.3b
  - /model/vae@vae: wan21_vae
  - /model/t5@text_encoder: umt5_xxl
  - _self_
```

This tells Hydra to:
- Load `/model/dit/wan21_1.3b.yaml` from kenobi and place it under `dit:`
- Load `/model/vae/wan21_vae.yaml` from kenobi and place it under `vae:`
- Load `/model/t5/umt5_xxl.yaml` from kenobi and place it under `text_encoder:`
- Apply yoda-specific overrides after (via `_self_`)

The `@` syntax specifies the **target package** where the config should be composed.

### 3. Single Source of Truth
**All model architecture parameters come from kenobi configs:**

#### DiT Architecture (from kenobi)
- `dim: 1536` - Hidden dimension
- `num_layers: 30` - Transformer layers
- `num_heads: 12` - Attention heads
- `ffn_dim: 8960` - Feed-forward dimension
- `attention_type: flash` - Attention implementation
- And ~20 more parameters...

#### VAE Architecture (from kenobi)
- `z_channels: 16` - Latent channels
- `vae_stride: [4, 8, 8]` - Compression ratios
- `temporal_length: 17` - Temporal dimension
- And more...

#### T5 Text Encoder (from kenobi)
- `text_len: 512` - Max sequence length
- `dtype: bfloat16` - Precision
- `device: cpu` - Device placement
- And more...

### 4. Yoda-Specific Settings
Yoda only adds training-specific settings:
```yaml
# Diffusion forcing
timesteps: 1000
# Flow matching (velocity prediction) - matches WAN2.1 / SkyReels-V2
noise_schedule: "cosine"

# Training
freeze_vae: true
freeze_text_encoder: true

# History guidance (yoda-specific feature)
history_guidance:
  enabled: false
  guidance_scale: 2.0
  variant: "vanilla"
```

## Benefits

✅ **No Duplication**: Model architecture defined once in kenobi  
✅ **No Symlinks**: Uses Hydra's native search path mechanism  
✅ **Automatic Updates**: Changes in kenobi propagate to yoda  
✅ **Clear Separation**: Architecture vs training settings  
✅ **Type Safety**: Hydra validates all inherited configs  
✅ **Easy Overrides**: Can override specific values when needed  
✅ **Explicit & Documented**: Search path registration in code, not filesystem

## Design Pattern

This follows Hydra's recommended pattern for [extending configs](https://hydra.cc/docs/patterns/extending_configs/):

1. **Search Path Plugin**: Registers additional config directories
2. **Absolute Path References**: Use `/` to reference configs from other search paths
3. **Package Composition**: Use `@target` to specify where configs are composed
4. **Override Mechanism**: Use `_self_` to control override priority

This is cleaner than symlinks because:
- Everything is explicit in code
- No filesystem manipulation needed
- Works across different environments
- Follows Hydra's intended design patterns

## Verification

Verify the composition works:
```bash
# Show full config
python yoda/scripts/train_yoda.py --help

# Show specific sections
python yoda/scripts/train_yoda.py --cfg job
```

You should see all `model.dit.*`, `model.vae.*`, and `model.text_encoder.*` values properly inherited from kenobi.

## Overriding Values

To override a kenobi value for yoda experiments:
```yaml
# In yoda_1.3b.yaml, after defaults
dit:
  attention_type: "sdpa"  # Override flash → sdpa
  
vae:
  use_fp16: false  # Override true → false
```

Or via command line:
```bash
python yoda/scripts/train_yoda.py model.dit.attention_type=sdpa
```
