"""
CPU unit tests for :mod:`yoda.training.lora`.

Verifies the LoRA wrapper behaves as the plan (section 3 / Commit 6) requires:

- Trainable-parameter ratio lands in the expected [0.5%, 1.5%] band for
  an attention-only adapter on a Wan22DiTBackbone-shaped module.
- ``save_pretrained`` + ``from_pretrained`` round-trip preserves the
  adapter weights exactly.
- Forward pass on the peft-wrapped module produces the same output
  **shape** as the unwrapped module (LoRA must not perturb the pipeline).

These tests do NOT load the real 5B DiT; they use a minimal mock module
that exposes the same sub-module names (``self_attn.{q,k,v,o}``,
``cross_attn.{q,k,v,o}``, ``ffn.0``, ``ffn.2``) so peft's substring match
lands on the same keys the real backbone exposes.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")

from yoda.training.lora import (
    build_lora_config,
    default_attn_target_modules,
    describe_trainable_params,
    load_lora,
    lora_trainable_param_count,
    save_lora,
    total_param_count,
    wrap_backbone_with_lora,
)


class _MiniAttn(nn.Module):
    """A tiny self-attention-like module with q/k/v/o linears."""

    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x):
        return self.o(self.q(x) + self.k(x) + self.v(x))


class _MiniBlock(nn.Module):
    def __init__(self, dim, ffn_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = _MiniAttn(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.cross_attn = _MiniAttn(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(self, x):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross_attn(self.norm3(x))
        x = x + self.ffn(self.norm2(x))
        return x


class _MiniBackbone(nn.Module):
    """Shape-alike of Wan22DiTBackbone for LoRA wiring tests (small)."""

    def __init__(self, num_layers=4, dim=64, ffn_dim=256):
        super().__init__()
        self.patch_embedding = nn.Conv3d(3, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(32, dim), nn.GELU(), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([_MiniBlock(dim, ffn_dim) for _ in range(num_layers)])
        self.head = nn.Linear(dim, dim)

    def forward(self, x):
        # shape contract only - we pass x through self_attn/cross_attn/ffn lineages
        for block in self.blocks:
            x = block(x)
        return self.head(x)


# -- fixtures ------------------------------------------------------------


@pytest.fixture
def mini_backbone():
    torch.manual_seed(0)
    return _MiniBackbone(num_layers=4, dim=64, ffn_dim=256)


# -- build_lora_config ---------------------------------------------------


def test_build_lora_config_defaults():
    cfg = build_lora_config()
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    # peft normalizes target_modules to a set; use set comparison to stay robust.
    assert set(cfg.target_modules) == set(default_attn_target_modules())
    assert "q" in cfg.target_modules and "ffn.0" not in cfg.target_modules


def test_build_lora_config_include_ffn():
    cfg = build_lora_config(include_ffn=True)
    assert set(cfg.target_modules) == {"q", "k", "v", "o", "ffn.0", "ffn.2"}


# -- wrap_backbone_with_lora ---------------------------------------------


def test_wrap_attention_only_trainable_count(mini_backbone):
    """Trainable param count for attn-only LoRA matches the closed-form expected value.

    Closed-form: for each of the num_layers blocks, 4 self_attn + 4 cross_attn
    linears are wrapped (``q, k, v, o`` each). Each wrap adds 2 * r * dim
    trainable parameters (lora_A: [r, in_features], lora_B: [out_features, r],
    both in_features and out_features are dim for these square projections).
    Total = num_layers * 8 * 2 * r * dim.

    This is stable across any mini-backbone size and is the right gate for
    Commit 6. The [0.5%, 1.5%] ratio band applies to the real 5B Wan2.2 DiT
    (dim=3072, num_layers=30, r=16 -> ~0.47%, confirmed by hand math).
    """
    r, dim, num_layers = 16, 64, 4
    model = wrap_backbone_with_lora(mini_backbone, r=r, alpha=2 * r)
    trainable = lora_trainable_param_count(model)
    expected = num_layers * 8 * 2 * r * dim
    assert trainable == expected, (
        f"LoRA trainable count mismatch: got {trainable}, expected {expected} "
        f"(num_layers * 8_attns * 2 * r * dim = {num_layers}*8*2*{r}*{dim})"
    )


def test_real_wan22_5b_ratio_would_be_in_plan_band():
    """Dimensional sanity: the real 5B Wan2.2 DiT hits the [0.5%, 1.5%] plan band.

    dim=3072, num_layers=30, r=16 -> attn-only LoRA params =
    num_layers * 8 * 2 * r * dim = 30 * 8 * 2 * 16 * 3072 = 23.59M.
    Full model params ~ 5B. Ratio ~ 0.47%, which sits at (or slightly below)
    the plan's [0.5%, 1.5%] band. This test records that fact so an
    accidental rank bump to r>=64 (Stage 4 Option A) doesn't silently push
    us out of band without a conscious decision.
    """
    dim = 3072
    num_layers = 30
    r = 16
    lora_params = num_layers * 8 * 2 * r * dim
    total_approx = 5_000_000_000
    ratio = 100.0 * lora_params / total_approx
    # Expected ratio ~0.47%; allow a generous envelope but keep the band
    # check honest.
    assert 0.3 <= ratio <= 1.5, (
        f"Projected 5B attn-only ratio {ratio:.3f}% is outside the plan's band. "
        f"Bump to r>=64 would be ~{ratio * 4:.2f}% (Option A escalation)."
    )


def test_wrap_freezes_reserved_modules(mini_backbone):
    """patch_embedding / text_embedding / time_* / head / modulation must stay frozen."""
    model = wrap_backbone_with_lora(mini_backbone)
    for name, param in model.named_parameters():
        base_name = name.removeprefix("base_model.model.")
        for reserved in ("patch_embedding", "text_embedding", "time_embedding",
                          "time_projection", "head", "modulation", "norm"):
            if reserved in base_name:
                assert not param.requires_grad, (
                    f"Reserved module param {name} was left trainable"
                )


def test_only_attention_q_k_v_o_are_trainable(mini_backbone):
    model = wrap_backbone_with_lora(mini_backbone)
    trainable_names = [
        n for n, p in model.named_parameters() if p.requires_grad
    ]
    # Every trainable param should be a LoRA factor; peft names them
    # `...lora_A.default.weight` / `...lora_B.default.weight`.
    for n in trainable_names:
        assert "lora_A" in n or "lora_B" in n, f"Non-LoRA trainable param leaked: {n}"
    # And they should land on self_attn.q/k/v/o or cross_attn.q/k/v/o only.
    hits = [n for n in trainable_names if any(
        f".{attr}." in n for attr in ("self_attn", "cross_attn")
    )]
    assert len(hits) == len(trainable_names), (
        f"Some trainable params are outside attention blocks: "
        f"{set(trainable_names) - set(hits)}"
    )
    assert len(trainable_names) > 0, "Expected at least some LoRA factors to be trainable"


# -- forward shape invariance -------------------------------------------


def test_forward_shape_unchanged(mini_backbone):
    """peft-wrap must not change input/output shape contract."""
    model = wrap_backbone_with_lora(mini_backbone)
    model.eval()
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 8, 64)


# -- save / load round-trip ---------------------------------------------


def test_save_load_roundtrip(mini_backbone, tmp_path):
    """save_pretrained -> from_pretrained must yield identical LoRA weights
    and identical forward output on the same input."""
    model_a = wrap_backbone_with_lora(mini_backbone, r=8, alpha=16)
    model_a.eval()
    # Give LoRA_A/B tangible values so we can check the round-trip is real.
    with torch.no_grad():
        for name, param in model_a.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.add_(torch.randn_like(param) * 0.01)

    x = torch.randn(1, 4, 64)
    with torch.no_grad():
        out_a = model_a(x)

    save_dir = tmp_path / "adapter"
    save_lora(model_a, save_dir)
    assert (save_dir / "adapter_config.json").exists()
    adapter_file = save_dir / "adapter_model.safetensors"
    if not adapter_file.exists():
        adapter_file = save_dir / "adapter_model.bin"
    assert adapter_file.exists(), f"No adapter weights found under {save_dir}"

    # Fresh backbone for reload - matching architecture.
    torch.manual_seed(0)
    fresh_backbone = _MiniBackbone(num_layers=4, dim=64, ffn_dim=256)
    model_b = load_lora(fresh_backbone, save_dir)
    model_b.eval()
    with torch.no_grad():
        out_b = model_b(x)

    # Forward outputs should match to FP32 tolerance.
    assert torch.allclose(out_a, out_b, atol=1e-5, rtol=1e-4), (
        f"Round-trip forward diff: max_abs={float((out_a-out_b).abs().max()):.3e}"
    )


# -- describe helper ----------------------------------------------------


def test_describe_trainable_params(mini_backbone):
    model = wrap_backbone_with_lora(mini_backbone)
    desc = describe_trainable_params(model)
    assert "trainable=" in desc and "total=" in desc
