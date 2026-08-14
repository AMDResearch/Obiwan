"""Smoke tests for holocron Wan2.2 DiT block primitives."""

import torch

from holocron.modules.positional.rope import rope_params
from holocron.modules.transformer.wan22 import Wan22AttentionBlock, Wan22Head


def _wan22_rope_freqs(head_dim: int) -> torch.Tensor:
    """Match ``Wan22DiTBackbone`` RoPE buffer layout (3D split on head_dim//2)."""
    return torch.cat(
        [
            rope_params(1024, head_dim - 4 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
        ],
        dim=1,
    )


def test_wan22_attention_block_per_token_modulation_shape():
    b, seq_len, dim = 2, 16, 64
    num_heads = 4
    head_dim = dim // num_heads
    block = Wan22AttentionBlock(dim=dim, ffn_dim=128, num_heads=num_heads)

    x = torch.randn(b, seq_len, dim)
    e = torch.randn(b, seq_len, 6, dim, dtype=torch.float32)
    seq_lens = torch.full((b,), seq_len, dtype=torch.long)
    grid_sizes = torch.tensor([[2, 2, 4], [2, 2, 4]], dtype=torch.long)
    freqs = _wan22_rope_freqs(head_dim)
    context = torch.randn(b, 8, dim)

    out = block(x, e, seq_lens, grid_sizes, freqs, context, None)
    assert out.shape == x.shape


def test_wan22_head_per_token_modulation_shape():
    b, seq_len, dim = 2, 16, 64
    head = Wan22Head(dim=dim, out_dim=48, patch_size=(1, 2, 2))

    x = torch.randn(b, seq_len, dim)
    e = torch.randn(b, seq_len, dim, dtype=torch.float32)

    out = head(x, e)
    assert out.shape == (b, seq_len, 1 * 2 * 2 * 48)
