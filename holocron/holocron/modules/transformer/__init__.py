"""
Transformer building blocks.

Provides reusable components for building transformer architectures:
- QK normalization layers
- Feedforward networks (standard and gated)
- Complete transformer blocks
- Layer normalization variants
- DiT-specific components (modulation, attention, blocks)
"""

from .qk_norm import QKNorm, RMSNorm
from .feedforward import FeedForward, GatedFeedForward
from .transformer_block import TransformerBlock
from .layer_norm import LayerNorm

# DiT-specific modules
from .modulation import (
    BaseModulation,
    AdaLNZeroModulation,
    AdaLNSingleModulation,
    NoModulation,
    create_modulation_plugin,
)
from .dit_attention import (
    DiTSelfAttention,
    DiTCrossAttention,
    DiTI2VCrossAttention,
    create_dit_attention,
)
from .dit_block import (
    GenericDiTTransformerBlock,
    create_wan_dit_block,
    create_wan_i2v_dit_block,
    create_pixart_dit_block,
)
from .wan22 import (
    Wan22AttentionBlock,
    Wan22CrossAttention,
    Wan22Head,
    Wan22SelfAttention,
    build_wan22_attention_plugin,
)

__all__ = [
    # Standard transformer components
    'QKNorm',
    'RMSNorm',
    'FeedForward',
    'GatedFeedForward',
    'TransformerBlock',
    'LayerNorm',
    # DiT modulation
    'BaseModulation',
    'AdaLNZeroModulation',
    'AdaLNSingleModulation',
    'NoModulation',
    'create_modulation_plugin',
    # DiT attention
    'DiTSelfAttention',
    'DiTCrossAttention',
    'DiTI2VCrossAttention',
    'create_dit_attention',
    # DiT blocks
    'GenericDiTTransformerBlock',
    'create_wan_dit_block',
    'create_wan_i2v_dit_block',
    'create_pixart_dit_block',
    # Wan2.2 DiT (checkpoint-aligned; per-token AdaLN)
    'build_wan22_attention_plugin',
    'Wan22SelfAttention',
    'Wan22CrossAttention',
    'Wan22AttentionBlock',
    'Wan22Head',
]
