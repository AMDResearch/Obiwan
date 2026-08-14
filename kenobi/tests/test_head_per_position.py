"""Regression test: ``Head.forward`` accepts both per-batch [B, C] and
per-position [B, L, C] modulation shapes, and the two paths produce the
same output when the per-position modulation is column-uniform.

This test guards the architectural symmetry refactor that lets Yoda's
diffusion-forcing WAN2.1 DF backbone call the standard kenobi
``Head.forward`` instead of inlining its own per-position head logic.
See ``docs/design/wan21_parity_drift_analysis.md`` for the design
context.
"""

from __future__ import annotations

import pytest
import torch

from kenobi.models.wan21.dit.backbones.wan_dit_backbone import Head


def _build_head(dim: int = 64, out_dim: int = 8, patch_size=(1, 2, 2)) -> Head:
    torch.manual_seed(0)
    head = Head(dim=dim, out_dim=out_dim, patch_size=patch_size)
    head.eval()
    return head


def test_head_per_batch_shape_smoke() -> None:
    """[B, C] input keeps original WANT2V behavior (smoke test)."""
    dim = 64
    B, L = 2, 50
    head = _build_head(dim=dim)
    x = torch.randn(B, L, dim)
    e = torch.randn(B, dim, dtype=torch.float32)
    y = head(x, e)
    assert y.shape == (B, L, head.head.out_features)
    assert torch.isfinite(y).all()


def test_head_per_position_shape_smoke() -> None:
    """[B, L, C] input is accepted (Yoda WAN21 DF path)."""
    dim = 64
    B, L = 2, 50
    head = _build_head(dim=dim)
    x = torch.randn(B, L, dim)
    e = torch.randn(B, L, dim, dtype=torch.float32)
    y = head(x, e)
    assert y.shape == (B, L, head.head.out_features)
    assert torch.isfinite(y).all()


def test_head_per_position_uniform_matches_per_batch() -> None:
    """At column-uniform ``e[:, l, :] == e_b[:]`` for all l, the per-position
    and per-batch paths must produce bit-identical outputs.

    This is the algebraic invariant that lets Yoda's DF backbone safely
    delegate to ``Head.forward`` with a [B, L, C] modulation: at
    ``stagger=0.0`` the per-frame timestep is column-uniform, the per-token
    modulation reduces to a per-batch modulation, and the head's output is
    the same as if WANT2V had called it with [B, C] directly.
    """
    dim = 64
    B, L = 2, 50
    head = _build_head(dim=dim)

    x = torch.randn(B, L, dim)
    e_b = torch.randn(B, dim, dtype=torch.float32)
    # Broadcast e_b to a column-uniform per-position e.
    e_l = e_b.unsqueeze(1).expand(B, L, dim).contiguous()

    y_b = head(x, e_b)
    y_l = head(x, e_l)
    assert torch.equal(y_b, y_l), (
        f"per-batch vs per-position uniform mismatch: "
        f"max_abs_diff={(y_b - y_l).abs().max().item():.4e}"
    )


def test_head_rejects_unsupported_e_shape() -> None:
    """Defensive check: shapes other than [B, C] or [B, L, C] raise."""
    head = _build_head()
    x = torch.randn(2, 50, head.dim)
    bad = torch.randn(2, 50, 3, head.dim, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"\[B, C\] or \[B, L, C\]"):
        head(x, bad)


def test_head_rejects_non_fp32_e() -> None:
    """The fp32 autocast scope assumes e is already fp32; bf16 e must fail
    fast rather than silently downcast and lose precision."""
    head = _build_head()
    x = torch.randn(2, 50, head.dim)
    e_bf16 = torch.randn(2, head.dim, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        head(x, e_bf16)
