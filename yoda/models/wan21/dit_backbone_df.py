"""
WAN DiT Backbone for Diffusion Forcing (per-frame timestep conditioning).

This module provides WanDiTBackboneDF, a subclass of kenobi's WanDiTBackbone
that overrides the forward pass to support per-frame timesteps t of shape [B, T_latent].
Time embeddings are computed per frame and expanded to per-position [B, L, 6, dim]
so each token receives its frame's conditioning (no averaging over frames).

The original WanDiTBackbone is unchanged; this subclass lives in yoda only.
"""

import logging
from typing import List

import math
import torch
import torch.amp as amp

from kenobi.models.wan21.dit.backbones.wan_dit_backbone import (
    WanDiTBackbone,
    sinusoidal_embedding_1d,
)

logger = logging.getLogger(__name__)


class WanDiTBackboneDF(WanDiTBackbone):
    """
    WAN DiT Backbone with diffusion-forcing support: per-frame timestep conditioning.

    When t has shape [B, T_latent], time embeddings are computed per frame and
    expanded to per-position modulation [B, L, 6, dim] for the transformer blocks
    and per-position conditioning for the head. When t has shape [B], behavior
    is identical to WanDiTBackbone (single timestep per sample).
    """

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        context: List[torch.Tensor],
        seq_len: int,
    ):
        """
        Forward pass. Supports t of shape [B] (standard) or [B, T_latent] (diffusion forcing).

        Phase B (2026-05-25) considered a column-uniform short-circuit
        (delegating to ``super().forward`` when all per-frame `k` values
        are identical, matching kenobi WANT2V's per-batch path). Phase
        B-3 verified that the per-position path is numerically
        equivalent to the per-batch path at column-uniform `k`, so the
        short-circuit is unnecessary for correctness. The actual W21
        parity drift was traced to a separate cause (yoda passing
        ``float`` timesteps vs kenobi's ``int64``-truncated timesteps;
        fixed in ``yoda.models.wan21.pipeline.YodaT2V._run_denoise_unified``).
        Short-circuit dropped to keep this backbone simple and avoid
        autocast/dtype surprises from delegating to the parent.
        """
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Patch embedding and sequence layout (same as parent)
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
        ).to(device)
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long).to(device)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
            for u in x
        ])

        per_position = t.dim() == 2
        B = x.size(0)
        L = x.size(1)

        with amp.autocast(device_type="cuda", dtype=torch.float32):
            if per_position:
                # t: [B, T_latent] -> per-frame time embedding, then expand to per-position
                b, t_latent = t.shape
                t_flat = t.flatten()  # [B * T_latent]
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t_flat).float()
                )
                # e: [B*T_latent, dim], e0: [B*T_latent, 6, dim]
                e0 = self.time_projection(e).unflatten(1, (6, self.dim))
                e = e.view(b, t_latent, self.dim)
                e0 = e0.view(b, t_latent, 6, self.dim)

                # grid_sizes: [B, 3] -> (T_p, H_p, W_p) per batch; use first row
                g = grid_sizes[0].tolist()
                T_p, H_p, W_p = g[0], g[1], g[2]
                L_actual = T_p * H_p * W_p
                # Expand so each (t, h, w) position gets its frame's embedding
                # e0: [B, T_p, 6, dim] -> [B, T_p, 1, 1, 6, dim] -> expand to [B, T_p, H_p, W_p, 6, dim]
                e0 = e0.unsqueeze(2).unsqueeze(3).expand(
                    b, T_p, H_p, W_p, 6, self.dim
                )
                e0 = e0.reshape(b, L_actual, 6, self.dim)
                # Pad to seq_len to match x (backbone pads sequence to seq_len)
                if L_actual < seq_len:
                    e0 = torch.nn.functional.pad(
                        e0, (0, 0, 0, 0, 0, seq_len - L_actual)
                    )
                # e for head: [B, T_p, dim] -> [B, L, dim]
                e_head = e.unsqueeze(2).unsqueeze(3).expand(
                    b, T_p, H_p, W_p, self.dim
                )
                e_head = e_head.reshape(b, L_actual, self.dim)
                if L_actual < seq_len:
                    e_head = torch.nn.functional.pad(
                        e_head, (0, 0, 0, seq_len - L_actual)
                    )
            else:
                # Standard: t [B]
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t).float()
                )
                e0 = self.time_projection(e).unflatten(1, (6, self.dim))
                e_head = None

            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # Context (same as parent, with dtype alignment)
        context_lens = None
        ctx_stack = torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ])
        ctx_stack = ctx_stack.to(dtype=self.text_embedding[0].weight.dtype)
        context = self.text_embedding(ctx_stack)

        if per_position:
            if e0.dim() == 5:
                # Normalize to 4D [B, L, 6, dim] by merging leading dims
                e0 = e0.reshape(e0.shape[0] * e0.shape[1], *e0.shape[2:])
            if e0.dim() != 4:
                raise AssertionError(
                    f"DF backbone per_position requires e0 [B,L,6,dim], got t.dim()={t.dim()}, e0.shape={e0.shape}"
                )

        # Ensure e0 is 4D [B, L, 6, dim] for blocks (squeeze leading singletons if 5D)
        e0_for_blocks = e0
        if per_position and e0.dim() == 5:
            while e0_for_blocks.dim() > 4 and e0_for_blocks.shape[0] == 1:
                e0_for_blocks = e0_for_blocks.squeeze(0)

        kwargs = dict(
            e=e0_for_blocks,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
        )

        for block in self.blocks:
            x = block(x, **kwargs)

        # Head: per-position e [B, L, dim] when diffusion forcing, else
        # per-batch e [B, dim]. kenobi's ``Head.forward`` natively accepts
        # both shapes (generalized to honor Yoda's per-frame timestep path);
        # see ``kenobi/models/wan21/dit/backbones/wan_dit_backbone.py``.
        # The fp32 autocast scope and the head's output Linear precision
        # are owned by ``Head.forward`` -- do not re-implement them here.
        if per_position and e_head is not None:
            # Force e_head sequence length to exactly match x (slice then pad).
            L_x = x.shape[1]
            e_head = e_head[:, :L_x].clone().to(device=x.device)
            if e_head.shape[1] < L_x:
                e_head = torch.nn.functional.pad(
                    e_head, (0, 0, 0, L_x - e_head.shape[1]), value=0.0
                )
            x = self.head(x, e_head)
        else:
            x = self.head(x, e)

        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]
