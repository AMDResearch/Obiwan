"""Fake DiT adapter for CPU integration testing of a DF pipeline.

Drop-in test fixture. Matches the adapter contract from the
``diffusion-forcing-architecture`` skill so the entire unified denoise
loop runs without loading any real DiT weights. Catches integration
bugs that primitive-level unit tests miss (timestep convention,
renoise gating, T5 padding, scheduler dispatch).

Typical use::

    from .fake_dit_adapter import FakeDiTAdapter

    def test_unified_loop_text_cfg_only():
        pipeline = YourPipeline(adapter=FakeDiTAdapter())
        out = pipeline._run_denoise_unified(
            noise=torch.randn(4, 6, 8, 8),
            cond_latent=torch.zeros(4, 6, 8, 8),
            context_cond=[torch.randn(8, 16)],
            context_null=[torch.randn(8, 16)],
            sampling_steps=10,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
            history_renoising_mode="vanilla",
            stagger=0.0,
            sample_solver="unipc",
            shift=5.0,
            seed_g=torch.Generator().manual_seed(42),
            offload_model=False,
            context_frames=1,
        )
        assert torch.isfinite(out).all()

For end-to-end coverage, write 6-8 tests covering the canonical
(stagger, w_text, w_hist) cells from the architecture skill's
"forward-pass count" table, plus schedule shape sanity (column-uniform
at stagger=0 vs per-frame divergence at stagger=1).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor


class FakeDiTAdapter(nn.Module):
    """Minimal DiT adapter stub for CPU integration tests.

    Matches the contract from ``diffusion-forcing-architecture`` SKILL.md:

    - ``device`` / ``dtype`` properties.
    - ``num_train_timesteps`` (constant 1000; matches WAN convention).
    - ``patch_size`` (constant ``(1, 2, 2)``).
    - ``forward(z, k, text_embeds)`` returning a velocity-shaped tensor.
    - ``q_sample(z0, k, noise)`` returning a noised latent.
    - ``dit_model`` attribute (returns self) so offload choreography
      (``self.dit_adapter.dit_model.to(...) / .cpu()``) is a no-op.

    The forward function is deterministic in ``(z, text_embeds)`` so
    text-CFG produces non-zero contrast between cond and uncond branches.
    No real DiT weights are loaded; runs in <1 minute on CPU even for
    50-step integration tests at small shapes.
    """

    def __init__(
        self,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        num_train_timesteps: int = 1000,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self._device = torch.device(device)
        self._dtype = dtype
        self._num_train_timesteps = num_train_timesteps
        self._patch_size = patch_size
        # Track call count so tests can assert forward-pass count per step.
        self.forward_call_count = 0
        self.q_sample_call_count = 0

    # -- properties matching the adapter contract --------------------------
    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def num_train_timesteps(self) -> int:
        return self._num_train_timesteps

    @property
    def patch_size(self) -> Tuple[int, int, int]:
        return self._patch_size

    @property
    def dit_model(self) -> "FakeDiTAdapter":
        """Returns self so ``dit_adapter.dit_model.to(...) / cpu()`` calls
        from the offload choreography are no-ops on CPU."""
        return self

    @property
    def timesteps(self) -> int:
        """HistoryRenoiser reads `adapter.timesteps` to pick the max k."""
        return self._num_train_timesteps

    # -- offload choreography no-ops ---------------------------------------
    def to(self, device, *args, **kwargs):
        self._device = torch.device(device)
        return self

    def cpu(self):
        return self.to("cpu")

    # -- the adapter contract ----------------------------------------------
    def forward(
        self,
        z: Union[Tensor, list],
        k: Tensor,
        text_embeds: Union[Tensor, list],
        context_mask: Optional[Tensor] = None,
    ) -> Union[Tensor, list]:
        """Deterministic velocity prediction.

        Output depends on both ``z`` and ``text_embeds`` so the CFG
        branches produce non-zero contrast and the integrator has signal
        to chew on. Per-frame ``k`` is consumed but its effect is small
        (we don't simulate a real time-conditioned model).
        """
        self.forward_call_count += 1
        # Normalize to tensor input.
        input_is_tensor = isinstance(z, Tensor)
        z_tensor = z if input_is_tensor else torch.stack(list(z))
        text_tensor = (
            text_embeds
            if isinstance(text_embeds, Tensor)
            else torch.stack(list(text_embeds))
        )
        # Cheap velocity: scale by a text signature so cond/uncond differ.
        text_sig = text_tensor.float().mean(dim=(-2, -1), keepdim=True)
        # Broadcast text_sig to z_tensor's shape.
        for _ in range(z_tensor.dim() - text_sig.dim()):
            text_sig = text_sig.unsqueeze(-1)
        out = z_tensor * 0.1 + text_sig * 0.01
        if not input_is_tensor:
            return [out[i] for i in range(out.shape[0])]
        return out

    def q_sample(
        self,
        z0: Tensor,
        k: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward diffusion: noise z0 at per-frame level k.

        Matches the flow-matching convention ``z_t = (1 - sigma) * z0 +
        sigma * noise`` where ``sigma = k / (T - 1)``.
        """
        self.q_sample_call_count += 1
        if noise is None:
            noise = torch.randn_like(z0)
        sigma = (k.float() / max(self._num_train_timesteps - 1, 1)).clamp(0, 1)
        # Broadcast sigma per-frame: k is [B, T_lat]; z0 is [B, C, T_lat, H, W]
        if z0.dim() == 5:
            sigma_b = sigma.view(z0.shape[0], 1, z0.shape[2], 1, 1).to(
                dtype=z0.dtype
            )
        else:
            # [C, T, H, W] case (per-sample, no batch dim)
            sigma_b = sigma.view(1, z0.shape[1], 1, 1).to(dtype=z0.dtype)
        return (1.0 - sigma_b) * z0 + sigma_b * noise
