#!/usr/bin/env python3
"""
Backbone parity test: WanDiTBackbone (Kenobi) vs WanDiTBackboneDF (Yoda).

When all frames share the same timestep (full_sequence mode), the DF backbone
should produce identical output to the standard backbone. This test loads real
pretrained weights and compares a single forward pass.
"""

import sys
import math
from pathlib import Path

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

import pytest
import torch
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# Anchored to the repo root so the guard holds regardless of the working
# directory pytest was invoked from. Without a local checkpoint,
# WanDiTModel.from_config() falls through to a multi-gigabyte
# snapshot_download, so skip instead of fetching weights mid-test-run.
CHECKPOINT_DIR = OBIWAN_ROOT / "models" / "wan21" / "Wan2.1-T2V-1.3B"


@pytest.mark.skipif(
    not CHECKPOINT_DIR.is_dir(),
    reason=(
        f"requires local WAN2.1 T2V-1.3B weights at {CHECKPOINT_DIR}; "
        "fetch them with `python scripts/download_wan_models.py`"
    ),
)
def test_backbone_parity():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Load Kenobi DiT (standard backbone) ---
    from kenobi.models.wan21.dit.model import WanDiTModel
    from kenobi.utils.config_utils import load_config
    from omegaconf import OmegaConf

    config_dir = str(OBIWAN_ROOT / "kenobi" / "configs")
    cfg = load_config(config_dir, "model/want2v_t2v_1.3b")
    if hasattr(cfg, "model"):
        cfg = cfg.model
    ckpt = CHECKPOINT_DIR
    cfg = OmegaConf.merge(cfg, OmegaConf.create({
        "checkpoint_dir": str(ckpt),
        "dit": {"checkpoint_dir": str(ckpt), "model_path": str(ckpt)},
    }))

    logger.info("Loading Kenobi DiT...")
    dit_model = WanDiTModel.from_config(cfg.dit)
    kenobi_backbone = dit_model.backbone
    kenobi_backbone.to(device).eval()

    # --- Create DF backbone with same weights ---
    from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF

    logger.info("Creating DF backbone...")
    df_backbone = WanDiTBackboneDF(
        dim=kenobi_backbone.dim,
        num_layers=kenobi_backbone.num_layers,
        num_heads=kenobi_backbone.num_heads,
        ffn_dim=kenobi_backbone.ffn_dim,
        freq_dim=kenobi_backbone.freq_dim,
        dropout=kenobi_backbone.dropout,
        window_size=kenobi_backbone.window_size,
        qk_norm=kenobi_backbone.qk_norm,
        cross_attn_norm=kenobi_backbone.cross_attn_norm,
        attention_type=kenobi_backbone.attention_type,
        text_dim=kenobi_backbone.text_dim,
        text_len=kenobi_backbone.text_len,
        in_dim=kenobi_backbone.in_dim,
        out_dim=kenobi_backbone.out_dim,
        patch_size=kenobi_backbone.patch_size,
        num_train_timesteps=kenobi_backbone.num_train_timesteps,
        eps=kenobi_backbone.eps,
    )
    df_backbone.load_state_dict(kenobi_backbone.state_dict(), strict=True)
    df_backbone.to(device).eval()

    # --- Create test inputs matching baseline_fast latent shape ---
    # 416x240, 17 frames -> T_lat=5, H_lat=30, W_lat=52
    B, C, T_lat, H_lat, W_lat = 1, 16, 5, 30, 52
    torch.manual_seed(42)
    z = torch.randn(B, C, T_lat, H_lat, W_lat, device=device)

    # Text embedding (random, same for both)
    L_text = 126
    D_text = 4096
    text_emb = torch.randn(L_text, D_text, device=device)

    # Timestep: pick a value from the UniPC schedule
    timestep_val = 999  # first step

    # Compute seq_len
    pt, ph, pw = kenobi_backbone.patch_size
    seq_len = math.ceil((T_lat / pt) * (H_lat / ph) * (W_lat / pw))

    logger.info("Input shapes: z=%s, text=%s, t=%d, seq_len=%d",
                z.shape, text_emb.shape, timestep_val, seq_len)

    # --- Kenobi forward: scalar timestep [B] ---
    x_list_kenobi = [z[i] for i in range(B)]
    t_kenobi = torch.tensor([timestep_val], device=device, dtype=torch.long)
    context_kenobi = [text_emb]

    with torch.no_grad():
        out_kenobi = kenobi_backbone(
            x=x_list_kenobi, t=t_kenobi, context=context_kenobi, seq_len=seq_len
        )
    out_kenobi = torch.stack(out_kenobi)

    # --- Yoda DF forward: per-frame timestep [B, T_lat] ---
    x_list_df = [z[i] for i in range(B)]
    t_df = torch.full((B, T_lat), timestep_val, device=device, dtype=torch.float32)
    context_df = [text_emb]

    with torch.no_grad():
        out_df = df_backbone(
            x=x_list_df, t=t_df, context=context_df, seq_len=seq_len
        )
    out_df = torch.stack(out_df)

    # --- Compare ---
    logger.info("=== Backbone Parity Results ===")
    logger.info("Kenobi output: shape=%s, mean=%.6f, std=%.6f, min=%.6f, max=%.6f",
                out_kenobi.shape, out_kenobi.mean().item(), out_kenobi.std().item(),
                out_kenobi.min().item(), out_kenobi.max().item())
    logger.info("Yoda DF output: shape=%s, mean=%.6f, std=%.6f, min=%.6f, max=%.6f",
                out_df.shape, out_df.mean().item(), out_df.std().item(),
                out_df.min().item(), out_df.max().item())

    diff = (out_kenobi - out_df).abs()
    logger.info("Difference: max=%.6f, mean=%.6f, median=%.6f",
                diff.max().item(), diff.mean().item(), diff.median().item())

    # Relative difference
    denom = out_kenobi.abs().clamp(min=1e-8)
    rel_diff = diff / denom
    logger.info("Relative diff: max=%.6f, mean=%.6f", rel_diff.max().item(), rel_diff.mean().item())

    is_close = torch.allclose(out_kenobi, out_df, atol=1e-3, rtol=1e-3)
    logger.info("torch.allclose(atol=1e-3, rtol=1e-3): %s", is_close)

    is_close_loose = torch.allclose(out_kenobi, out_df, atol=1e-2, rtol=1e-2)
    logger.info("torch.allclose(atol=1e-2, rtol=1e-2): %s", is_close_loose)

    is_close_very_loose = torch.allclose(out_kenobi, out_df, atol=1e-1, rtol=1e-1)
    logger.info("torch.allclose(atol=1e-1, rtol=1e-1): %s", is_close_very_loose)

    # Also test with a mid-range timestep
    logger.info("\n=== Testing with timestep=500 ===")
    t_kenobi_500 = torch.tensor([500], device=device, dtype=torch.long)
    t_df_500 = torch.full((B, T_lat), 500, device=device, dtype=torch.float32)

    with torch.no_grad():
        out_kenobi_500 = torch.stack(kenobi_backbone(
            x=[z[i] for i in range(B)], t=t_kenobi_500,
            context=[text_emb], seq_len=seq_len
        ))
        out_df_500 = torch.stack(df_backbone(
            x=[z[i] for i in range(B)], t=t_df_500,
            context=[text_emb], seq_len=seq_len
        ))

    diff_500 = (out_kenobi_500 - out_df_500).abs()
    logger.info("Kenobi t=500: mean=%.6f, std=%.6f", out_kenobi_500.mean().item(), out_kenobi_500.std().item())
    logger.info("Yoda   t=500: mean=%.6f, std=%.6f", out_df_500.mean().item(), out_df_500.std().item())
    logger.info("Diff t=500: max=%.6f, mean=%.6f", diff_500.max().item(), diff_500.mean().item())
    logger.info("allclose(atol=1e-3): %s", torch.allclose(out_kenobi_500, out_df_500, atol=1e-3, rtol=1e-3))

    if not is_close:
        logger.warning("BACKBONE PARITY FAILED -- this is likely the root cause of noise-only output")

        # Dig deeper: check time embeddings
        logger.info("\n=== Digging into time embedding ===")
        from kenobi.models.wan21.dit.backbones.wan_dit_backbone import sinusoidal_embedding_1d

        # Kenobi path: sinusoidal_embedding_1d(freq_dim, t) where t is [B] long
        sin_kenobi = sinusoidal_embedding_1d(kenobi_backbone.freq_dim, t_kenobi.float())
        logger.info("Kenobi sinusoidal: shape=%s, mean=%.6f", sin_kenobi.shape, sin_kenobi.mean().item())

        # Yoda DF path: sinusoidal_embedding_1d(freq_dim, t_flat) where t_flat is [B*T_lat] float
        t_flat = t_df.flatten()
        sin_df = sinusoidal_embedding_1d(df_backbone.freq_dim, t_flat)
        logger.info("Yoda sinusoidal: shape=%s, mean=%.6f", sin_df.shape, sin_df.mean().item())

        # All T_lat entries should be identical since all frames have same timestep
        logger.info("All DF sinusoidal rows equal: %s",
                    all(torch.equal(sin_df[0], sin_df[i]) for i in range(sin_df.shape[0])))
        logger.info("Kenobi sin[0] == DF sin[0]: %s",
                    torch.allclose(sin_kenobi[0], sin_df[0], atol=1e-6))

        # Check time_embedding output
        with torch.no_grad():
            e_kenobi = kenobi_backbone.time_embedding(sin_kenobi.float())
            e_df = df_backbone.time_embedding(sin_df.float())
        logger.info("time_embedding kenobi: shape=%s, mean=%.6f", e_kenobi.shape, e_kenobi.mean().item())
        logger.info("time_embedding df:     shape=%s, mean=%.6f", e_df.shape, e_df.mean().item())
        logger.info("time_embedding match: %s", torch.allclose(e_kenobi[0], e_df[0], atol=1e-6))

        # Check time_projection output
        with torch.no_grad():
            e0_kenobi = kenobi_backbone.time_projection(e_kenobi)
            e0_df = df_backbone.time_projection(e_df)
        logger.info("time_projection kenobi: shape=%s", e0_kenobi.shape)
        logger.info("time_projection df:     shape=%s", e0_df.shape)
        logger.info("time_projection[0] match: %s", torch.allclose(e0_kenobi[0], e0_df[0], atol=1e-6))

    # When every frame shares one timestep the two backbones must agree; that
    # equivalence is what lets the DF backbone reuse Kenobi checkpoints
    # unchanged. Previously this test only logged, so it could never fail.
    assert is_close, (
        f"DF backbone diverged from the standard backbone at t={timestep_val} "
        f"(max abs diff {diff.max().item():.6g})"
    )
    assert torch.allclose(out_kenobi_500, out_df_500, atol=1e-3, rtol=1e-3), (
        "DF backbone diverged from the standard backbone at t=500 "
        f"(max abs diff {diff_500.max().item():.6g})"
    )


if __name__ == "__main__":
    test_backbone_parity()
