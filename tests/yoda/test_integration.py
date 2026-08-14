"""
Integration tests for Yoda (unified pipeline).

Validates end-to-end integration of the Yoda primitives shared by the
Wan2.1 and Wan2.2 inference pipelines:

  - Forward diffusion (per-frame noise)
  - Stagger-parameterised scheduling matrix
  - AdditiveCFG composer
  - HistoryRenoiser
  - Loss computation
  - Wan2.1 DiT adapter forward pass
  - Mini end-to-end denoising smoke loop using the unified primitives

The legacy ``HistoryGuidance`` / ``HistoryGuidanceManager`` tests were
removed when the Wan2.1 pipeline migrated to the unified primitives in
PR `feature/yoda-wan21-df-unify`. The equivalent invariants are now
covered by ``tests/yoda/test_history_renoiser.py``,
``tests/yoda/test_additive_cfg.py``, and the per-pipeline
``test_pipeline_wan*_unified.py`` files.

Run with: ``python -m pytest tests/yoda/test_integration.py -v``
"""

import sys
from pathlib import Path

import torch

OBIWAN_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)
from yoda.models.diffusion import (
    FlowNoiseSchedule,  # noqa: F401  (used by ForwardDiffusion factory; re-exported here for parity)
    ForwardDiffusion,
    NoiseSchedule,
)
from yoda.training.losses import DiffusionLoss


def test_diffusion_forward_process():
    """Forward diffusion with per-frame noise."""
    print("Testing forward diffusion process...")

    device = torch.device("cpu")
    NoiseSchedule(timesteps=1000, schedule_type="cosine")
    forward_diffusion = ForwardDiffusion(timesteps=1000)

    B, C, T, H, W = 2, 16, 8, 32, 32
    z0 = torch.randn(B, C, T, H, W, device=device)
    k = torch.randint(0, 1000, (B, T), device=device)

    z_noisy = forward_diffusion.q_sample(z0, k)

    assert z_noisy.shape == z0.shape
    assert not torch.allclose(z_noisy, z0)

    print(f"  Input shape: {z0.shape}")
    print(f"  Noise levels: {k.shape}")
    print("  PASSED")


def test_scheduling_matrix_column_uniform():
    """``stagger=0.0`` (column-uniform) recovers the legacy full_sequence shape."""
    print("\nTesting scheduling matrix (stagger=0.0, column-uniform)...")

    T, S, timesteps = 8, 10, 1000
    ctx = 2
    matrix = generate_scheduling_matrix(
        n_frames=T,
        sampling_steps=S,
        timesteps=timesteps,
        context_frames=ctx,
        stagger=0.0,
    )

    assert matrix.shape == (S + 1, T), f"Expected ({S+1}, {T}), got {matrix.shape}"
    assert (matrix[:, :ctx] == -1).all(), "Context columns must be -1"
    assert (matrix[0, ctx:] == timesteps - 1).all(), "First row gen frames must be max noise"
    assert (matrix[-1, :] == -1).all(), "Last row must be all -1"
    # Every gen-column row is the same value (column-uniform).
    for s in range(S + 1):
        gen_row = matrix[s, ctx:]
        assert gen_row.unique().numel() == 1, (
            f"Row {s} of stagger=0 schedule must be column-uniform; "
            f"got {gen_row.tolist()}"
        )
    # Monotonically decreasing per column.
    for t in range(ctx, T):
        col = matrix[:, t]
        for s in range(len(col) - 1):
            assert col[s] >= col[s + 1], f"Column {t} not monotonic at step {s}"

    print(f"  Shape: {matrix.shape}")
    print(f"  First row: {matrix[0].tolist()}")
    print(f"  Last row:  {matrix[-1].tolist()}")
    print("  PASSED")


def test_scheduling_matrix_pyramid():
    """``stagger=1.0`` (pyramid) shows per-frame staggered start."""
    print("\nTesting scheduling matrix (stagger=1.0, pyramid)...")

    T, S, timesteps = 8, 10, 1000
    ctx = 2
    matrix = generate_scheduling_matrix(
        n_frames=T,
        sampling_steps=S,
        timesteps=timesteps,
        context_frames=ctx,
        stagger=1.0,
    )

    assert matrix.shape == (S + 1, T), f"Expected ({S+1}, {T}), got {matrix.shape}"
    assert (matrix[:, :ctx] == -1).all(), "Context columns must be -1"
    assert matrix[0, ctx] == timesteps - 1, "First gen frame should start at max noise"

    # Later gen frames start denoising no earlier than earlier ones.
    first_denoise_step = []
    for t in range(ctx, T):
        col = matrix[:, t]
        first = next(
            (s for s in range(len(col)) if col[s] < timesteps - 1),
            len(col),
        )
        first_denoise_step.append(first)

    for i in range(len(first_denoise_step) - 1):
        assert first_denoise_step[i] <= first_denoise_step[i + 1], (
            f"Frame {ctx+i} starts denoising at step {first_denoise_step[i]}, "
            f"but frame {ctx+i+1} starts at {first_denoise_step[i+1]}"
        )

    print(f"  Shape: {matrix.shape}")
    print(f"  First row: {matrix[0].tolist()}")
    print(f"  Last row:  {matrix[-1].tolist()}")
    print(f"  Stagger order: {first_denoise_step}")
    print("  PASSED")


def test_additive_cfg_text_only_two_passes():
    """``text_cfg_scale>0, history_cfg_scale=0`` -> two forward passes per call.

    Uses a stub forward_fn to count invocations; verifies that the renoiser
    is not invoked (it is gated on ``w_hist > 0``).
    """
    print("\nTesting AdditiveCFG (text-CFG only)...")

    call_count = [0]

    def forward_fn(z, k, text):
        call_count[0] += 1
        return z * 0.1

    cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=1000)

    B, C, T, H, W = 1, 4, 4, 8, 8
    z = torch.randn(B, C, T, H, W)
    k = torch.zeros(B, T, dtype=torch.long)
    text_real = torch.randn(B, 8, 16)
    text_null = torch.randn(B, 8, 16)
    context_mask = torch.zeros(B, T, dtype=torch.long)
    context_mask[:, 0] = 1  # one context slot

    def q_sample(z, k, noise=None):  # would be invoked iff renoiser runs
        raise AssertionError("q_sample must NOT be invoked when w_hist=0")

    out = cfg(
        forward_fn=forward_fn,
        z=z,
        k=k,
        text_real=text_real,
        text_null=text_null,
        renoiser=renoiser,
        context_mask=context_mask,
        q_sample=q_sample,
    )

    assert out.shape == z.shape
    assert call_count[0] == 2, f"Expected 2 calls; got {call_count[0]}"
    print(f"  Forward calls: {call_count[0]} (cond + uncond)")
    print("  PASSED")


def test_loss_computation():
    """SNR-weighted diffusion loss."""
    print("\nTesting loss computation...")

    device = torch.device("cpu")
    loss_fn = DiffusionLoss(weighting_scheme="min_snr", min_snr_gamma=5.0)

    B, C, T, H, W = 2, 16, 8, 32, 32
    pred = torch.randn(B, C, T, H, W, device=device)
    target = torch.randn(B, C, T, H, W, device=device)
    k = torch.randint(0, 1000, (B, T), device=device)

    schedule = NoiseSchedule(timesteps=1000)
    snr = schedule.get_snr(k)
    loss = loss_fn(pred, target, k, snr)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss > 0

    print(f"  Loss value: {loss.item():.6f}")
    print("  PASSED")


def test_end_to_end_loss():
    """End-to-end training step (forward diffusion + loss)."""
    print("\nTesting end-to-end training step...")

    device = torch.device("cpu")
    schedule = NoiseSchedule(timesteps=1000)
    forward_diffusion = ForwardDiffusion(timesteps=1000)
    loss_fn = DiffusionLoss(weighting_scheme="min_snr")

    B, C, T, H, W = 2, 16, 8, 32, 32
    z0 = torch.randn(B, C, T, H, W, device=device)
    k = torch.randint(0, 1000, (B, T), device=device)

    noise = torch.randn_like(z0)
    z_noisy = forward_diffusion.q_sample(z0, k, noise=noise)
    pred_noise = torch.randn_like(z_noisy)

    snr = schedule.get_snr(k)
    loss = loss_fn(pred_noise, noise, k, snr)

    assert torch.isfinite(loss)
    print(f"  Final loss: {loss.item():.6f}")
    print("  PASSED")


def test_adapter_forward_per_frame():
    """Wan2.1 DiT adapter forward with per-frame k (no pretrained load)."""
    print("\nTesting adapter forward with per-frame k...")

    from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF
    from yoda.models.wan21.dit_adapter import WanDiTDiffusionForcingAdapter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C, T, H, W = 2, 16, 4, 16, 16
    L_text = 64
    text_dim = 4096
    dim = 64
    num_heads = 4
    ffn_dim = 128
    freq_dim = 64
    text_len = 64
    patch_size = (1, 2, 2)

    backbone = WanDiTBackboneDF(
        dim=dim,
        num_layers=1,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        freq_dim=freq_dim,
        dropout=0.0,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        attention_type="vanilla",
        text_dim=text_dim,
        text_len=text_len,
        in_dim=C,
        out_dim=C,
        patch_size=patch_size,
        num_train_timesteps=1000,
        eps=1e-6,
    ).to(device)

    adapter = WanDiTDiffusionForcingAdapter(backbone=backbone, timesteps=1000).to(device)
    z = torch.randn(B, C, T, H, W, device=device)
    k = torch.randint(0, 1000, (B, T), device=device)
    text_embeds = torch.randn(B, L_text, text_dim, device=device)

    with torch.no_grad():
        pred = adapter(z, k, text_embeds)

    assert pred.shape == z.shape, f"Expected {z.shape}, got {pred.shape}"
    print(f"  k shape: {k.shape}, pred shape: {pred.shape}")
    print("  PASSED")


def test_inference_pipeline_smoke_unified():
    """Mini denoising loop wiring the unified primitives + vector UniPC + Wan2.1 DF adapter."""
    print("\nTesting inference pipeline smoke (unified primitives + vector UniPC)...")

    from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF
    from yoda.models.wan21.dit_adapter import WanDiTDiffusionForcingAdapter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C, T, H, W = 1, 16, 4, 16, 16
    text_dim = 4096
    dim = 64
    timesteps = 100
    sampling_steps = 5

    backbone = WanDiTBackboneDF(
        dim=dim,
        num_layers=1,
        num_heads=4,
        ffn_dim=128,
        freq_dim=64,
        dropout=0.0,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        attention_type="vanilla",
        text_dim=text_dim,
        text_len=64,
        in_dim=C,
        out_dim=C,
        patch_size=(1, 2, 2),
        num_train_timesteps=timesteps,
        eps=1e-6,
    ).to(device)
    adapter = WanDiTDiffusionForcingAdapter(backbone=backbone, timesteps=timesteps).to(device)

    text_real = torch.randn(B, 64, text_dim, device=device)
    text_null = torch.zeros_like(text_real)

    sched = generate_scheduling_matrix(
        n_frames=T,
        sampling_steps=sampling_steps,
        timesteps=timesteps,
        context_frames=0,
        stagger=0.0,
    ).to(device)

    scheduler = FlowUniPCMultistepSchedulerVectorized(
        num_train_timesteps=timesteps,
        solver_order=2,
        shift=1,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps_vectorized(sched, device=device, shift=5.0)
    t_per_frame_full = scheduler.sigmas * float(timesteps)

    cfg = AdditiveCFG(w_text=5.0, w_hist=0.0)
    renoiser = HistoryRenoiser(mode="vanilla", timesteps=timesteps)
    context_mask = torch.zeros(B, T, dtype=torch.long, device=device)

    def forward_fn(z_in, k_in, text_in):
        return adapter(z_in, k_in, text_in)

    z = torch.randn(B, C, T, H, W, device=device)

    with torch.no_grad():
        for s in range(sampling_steps):
            k = t_per_frame_full[s].unsqueeze(0)  # [1, T_lat]
            eps = cfg(
                forward_fn=forward_fn,
                z=z,
                k=k,
                text_real=text_real,
                text_null=text_null,
                renoiser=renoiser,
                context_mask=context_mask,
                q_sample=adapter.q_sample,
            )
            z = scheduler.step(eps, s, z).prev_sample

    assert z.shape == (B, C, T, H, W)
    assert torch.isfinite(z).all(), "Output contains non-finite values"

    print(f"  Ran {sampling_steps} unified denoising steps (text-CFG only, stagger=0)")
    print(f"  Output shape: {z.shape}, finite: {torch.isfinite(z).all()}")
    print("  PASSED")


def main():
    """Run all integration tests."""
    print("\n" + "=" * 80)
    print("YODA INTEGRATION TESTS (unified pipeline)")
    print("=" * 80 + "\n")

    try:
        test_diffusion_forward_process()
        test_scheduling_matrix_column_uniform()
        test_scheduling_matrix_pyramid()
        test_additive_cfg_text_only_two_passes()
        test_loss_computation()
        test_end_to_end_loss()
        test_adapter_forward_per_frame()
        test_inference_pipeline_smoke_unified()

        print("\n" + "=" * 80)
        print("ALL TESTS PASSED")
        print("=" * 80 + "\n")
    except Exception as exc:  # pragma: no cover — convenience runner
        print(f"\nFAILED: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
