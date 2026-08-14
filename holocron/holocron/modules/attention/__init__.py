"""
Attention plugin system for flexible attention mechanism swapping.

This module provides a plugin-based architecture for attention mechanisms,
allowing easy swapping between Flash Attention, SDPA, and Vanilla attention.
"""

from .base_attention import BaseAttention, BaseCrossAttention
from .flash_attention import FlashAttentionPlugin, FlashCrossAttentionPlugin
from .sdpa_attention import SDPAttentionPlugin, SDPCrossAttentionPlugin
from .vanilla_attention import VanillaAttentionPlugin, VanillaCrossAttentionPlugin

__all__ = [
    'BaseAttention',
    'BaseCrossAttention',
    'FlashAttentionPlugin',
    'FlashCrossAttentionPlugin',
    'SDPAttentionPlugin',
    'SDPCrossAttentionPlugin',
    'VanillaAttentionPlugin',
    'VanillaCrossAttentionPlugin',
]
