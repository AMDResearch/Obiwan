"""Holocron / Kenobi Wan I2V dual-KV cross-attention shape and regression tests."""

import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from holocron.modules.positional.rope import rope_params
from holocron.modules.transformer.dit_block import (
    GenericDiTTransformerBlock,
    create_wan_dit_block,
    create_wan_i2v_dit_block,
)


def _make_freqs(dim: int, num_heads: int, device, dtype):
    d = dim // num_heads
    return torch.cat(
        [
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
        ],
        dim=1,
    ).to(device=device, dtype=dtype)


def test_i2v_block_output_shape():
    dim, heads, ffn = 256, 4, 1024
    added = dim
    block = create_wan_i2v_dit_block(
        dim=dim,
        num_heads=heads,
        ffn_dim=ffn,
        attention_type="sdpa",
        added_kv_proj_dim=added,
    )
    device, dtype = torch.device("cpu"), torch.float32
    B, L, Lt, Li = 2, 48, 12, 9
    x = torch.randn(B, L, dim, device=device, dtype=dtype)
    e = torch.randn(B, 6, dim, device=device, dtype=dtype)
    seq_lens = torch.tensor([L, L], device=device)
    grid_sizes = torch.tensor([[2, 6, 4], [2, 6, 4]], device=device)
    freqs = _make_freqs(dim, heads, device, dtype)
    ctx = torch.randn(B, Lt, dim, device=device, dtype=dtype)
    cimg = torch.randn(B, Li, dim, device=device, dtype=dtype)

    y = block(
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context=ctx,
        context_lens=None,
        context_image=cimg,
        context_image_lens=None,
    )
    assert y.shape == x.shape


def test_t2v_block_unchanged_with_extra_kwargs_ignored():
    """T2V block must ignore optional context_image kwargs (caller may pass **kwargs)."""
    dim, heads, ffn = 128, 4, 512
    block = create_wan_dit_block(
        dim=dim,
        num_heads=heads,
        ffn_dim=ffn,
        attention_type="sdpa",
    )
    device, dtype = torch.device("cpu"), torch.float32
    B, L, Lt = 1, 24, 8
    x = torch.randn(B, L, dim, device=device, dtype=dtype)
    e = torch.randn(B, 6, dim, device=device, dtype=dtype)
    seq_lens = torch.tensor([L], device=device)
    grid_sizes = torch.tensor([[2, 3, 4]], device=device)
    freqs = _make_freqs(dim, heads, device, dtype)
    ctx = torch.randn(B, Lt, dim, device=device, dtype=dtype)

    torch.manual_seed(0)
    y0 = block(x, e, seq_lens, grid_sizes, freqs, context=ctx, context_lens=None)

    torch.manual_seed(0)
    y1 = block(
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context=ctx,
        context_lens=None,
        context_image=None,
        context_image_lens=None,
    )
    assert torch.equal(y0, y1)


def test_generic_block_t2v_explicit_none_added_kv():
    block = GenericDiTTransformerBlock(
        dim=64,
        num_heads=4,
        ffn_dim=256,
        modulation_type="adaln_zero",
        attention_type="sdpa",
        added_kv_proj_dim=None,
    )
    assert block.added_kv_proj_dim is None
    assert type(block.cross_attn).__name__ == "DiTCrossAttention"
