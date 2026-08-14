"""CPU shape smoke test for Wan I2V backbone + dual-KV block wiring (no checkpoint)."""

import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from kenobi.models.wan21.dit.backbones.wan_dit_backbone import WanDiTBackbone


def test_i2v_backbone_forward_cpu():
    torch.manual_seed(0)
    dim = 256
    backbone = WanDiTBackbone(
        dim=dim,
        num_layers=2,
        num_heads=4,
        ffn_dim=1024,
        text_dim=64,
        text_len=16,
        in_dim=36,
        out_dim=16,
        patch_size=(1, 2, 2),
        attention_type="sdpa",
        i2v=True,
        image_dim=128,
        image_seq_len=8,
        added_kv_proj_dim=dim,
    )
    backbone.eval()

    # One latent volume [C, F, H, W]
    x = [torch.randn(36, 2, 8, 8)]
    t = torch.tensor([500], dtype=torch.long)
    context = [torch.randn(12, 64)]
    context_image = [torch.randn(8, 128)]

    with torch.no_grad():
        out = backbone(x, t, context, seq_len=64, context_image=context_image)
    assert len(out) == 1
    assert out[0].shape[0] == 16


def test_i2v_latent_concat():
    from kenobi.models.wan21.i2v_utils import build_wan_i2v_latent_input

    b, t, h, w = 1, 3, 4, 4
    n = torch.randn(b, 16, t, h, w)
    m = torch.randn(b, 4, t, h, w)
    c = torch.randn(b, 16, t, h, w)
    z = build_wan_i2v_latent_input(n, m, c)
    assert z.shape == (b, 36, t, h, w)
