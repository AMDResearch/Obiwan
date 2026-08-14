"""
YodaT2V — Wan2.1 Text-to-Video inference pipeline with diffusion forcing (unified).

End-to-end text -> video inference for Wan2.1 1.3B, routed through
:class:`yoda.models.wan_dit_dfot.WanDiTDiffusionForcingAdapter`. The pipeline
uses a single unified denoise loop driven by three primitives:

- :func:`yoda.models.scheduling.generate_scheduling_matrix` with the
  ``stagger`` parameter (``stagger=0.0`` reproduces full_sequence;
  ``stagger=1.0`` reproduces autoregressive pyramid).
- :class:`yoda.models.history_renoiser.HistoryRenoiser` for context-slot
  corruption per the chosen ``history_renoising_mode``.
- :class:`yoda.models.additive_cfg.AdditiveCFG` for the additive
  multi-axis CFG composition
  ``eps = eps_uncond + w_text * (eps_text - eps_uncond) +
  w_hist * (eps_hist - eps_uncond)``.
- :class:`holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`
  as the per-frame integrator.

This is the Wan2.1 sibling of :mod:`yoda.models.pipeline_wan22`. The
architecture is intentionally identical so that fixes to one path can be
ported to the other with minimal effort. The only Wan2.1-specific deltas
are documented in
``docs/design/diffusion_forcing_unification_audit.md``.

Sliding-window streaming (:meth:`stream_generate`) calls the same unified
inner loop once per window, with the previous window's generated frames
becoming the next window's clean context.

Flow matching convention (Wan2.1):
    z_t  = (1-sigma)*z_0 + sigma*noise,  sigma = shift * raw / (1 + (shift-1)*raw)
    raw  = k / T                          (vector UniPC mapping)
    v    = noise - z_0                    (velocity, model prediction target)
"""

from __future__ import annotations

import contextlib
import gc
import logging
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.amp as amp
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from holocron.solvers.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)

logger = logging.getLogger(__name__)


def _extract_adapter_weights_from_lightning(path: str) -> dict:
    """Extract dit_adapter weights from a Lightning .ckpt file."""
    ckpt = torch.load(path, map_location="cpu")
    state_dict = ckpt["state_dict"]
    adapter_state = {
        k.removeprefix("dit_adapter."): v
        for k, v in state_dict.items()
        if k.startswith("dit_adapter.")
    }
    if not adapter_state:
        raise ValueError(
            f"No dit_adapter.* keys found in Lightning checkpoint: {path}"
        )
    logger.info(
        "Extracted %d adapter weights from Lightning checkpoint (epoch %d, step %d)",
        len(adapter_state),
        ckpt.get("epoch", -1),
        ckpt.get("global_step", -1),
    )
    return adapter_state


class YodaT2V:
    """
    Wan2.1 T2V generation with diffusion forcing.

    Loading flow:
        1. Load base Wan2.1 weights (T5, VAE, DiT) from ``checkpoint_dir``.
        2. Copy DiT backbone into ``WanDiTBackboneDF`` and wrap in adapter.
        3. If ``yoda_checkpoint`` is provided (Lightning ``.ckpt``), extract
           fine-tuned ``dit_adapter.*`` weights and overlay on the adapter.

    Example — base Wan2.1 only::

        pipeline = YodaT2V.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B")
        video = pipeline.generate(
            prompt="A cat watching birds on a windowsill",
            frame_num=81,
            sampling_steps=50,
            stagger=0.0,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
        )

    Example — with a Yoda fine-tuned DiT and pyramid AR::

        pipeline = YodaT2V.from_pretrained(
            "Wan-AI/Wan2.1-T2V-1.3B",
            yoda_checkpoint="runs/.../checkpoints/yoda-proof.ckpt",
        )
        video = pipeline.generate(
            prompt="A cat watching birds on a windowsill",
            frame_num=81,
            sampling_steps=50,
            stagger=1.0,
            text_cfg_scale=5.0,
            history_cfg_scale=0.0,
        )
    """

    def __init__(
        self,
        dit_adapter: nn.Module,
        vae: nn.Module,
        text_encoder,
        *,
        timesteps: int = 1000,
        vae_stride: Tuple[int, int, int] = (4, 8, 8),
        z_channels: int = 16,
        sample_neg_prompt: str = "",
    ):
        self.dit_adapter = dit_adapter
        self.vae = vae
        self.text_encoder = text_encoder
        self.timesteps = timesteps
        self.vae_stride = vae_stride
        self.z_channels = z_channels
        self.sample_neg_prompt = sample_neg_prompt

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        checkpoint_dir: Optional[str] = None,
        device: str = "cuda",
        yoda_checkpoint: Optional[str] = None,
        timesteps: int = 1000,
        attention_override: Optional[str] = None,
    ) -> "YodaT2V":
        """
        Load a pretrained Wan2.1 model and wrap in the Yoda pipeline.

        Always loads T5, VAE, and DiT from the base Wan2.1 checkpoint
        directory.  If ``yoda_checkpoint`` is provided (a Lightning ``.ckpt``
        file from YodaLightningModule training), the fine-tuned DiT adapter
        weights are extracted and overlaid on top of the base DiT.
        """
        from kenobi.models.wan21.vae.model import Wan21VAE
        from kenobi.models.wan21.t5 import T5EncoderModel
        from kenobi.models.wan21.dit.model import WanDiTModel
        from kenobi.utils.wan21_utils import download_wan21_model, verify_wan21_model
        from kenobi.utils.config_utils import load_config
        from yoda.models.wan21.dit_adapter import WanDiTDiffusionForcingAdapter
        from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF
        from omegaconf import OmegaConf

        if checkpoint_dir is None or not verify_wan21_model(checkpoint_dir):
            logger.info("Downloading Wan2.1 model: %s", model_id)
            checkpoint_dir = str(download_wan21_model(model_id))
        ckpt = Path(checkpoint_dir)

        # yoda/models/wan21/pipeline.py -> parents[3] = repo root
        config_dir = str(Path(__file__).resolve().parents[3] / "kenobi" / "configs")
        cfg = load_config(config_dir, "model/want2v_t2v_1.3b")
        if hasattr(cfg, "model"):
            cfg = cfg.model
        dit_overrides = {
            "checkpoint_dir": str(ckpt),
            "model_path": str(ckpt),
        }
        if attention_override is not None:
            # Diagnostic-only knob: override the DiT attention backend
            # (e.g. "sdpa") to test for kernel-level non-determinism in
            # flash-attention. Production code should leave this as None
            # so the config default takes effect.
            dit_overrides["attention_type"] = str(attention_override)
        cfg = OmegaConf.merge(cfg, OmegaConf.create({
            "checkpoint_dir": str(ckpt),
            "vae": {"model_path": str(ckpt)},
            "t5": {
                "model_path": str(ckpt / "models_t5_umt5-xxl-enc-bf16.pth"),
                "tokenizer_path": str(ckpt / "google" / "umt5-xxl"),
            },
            "dit": dit_overrides,
        }))

        logger.info("Loading T5 text encoder...")
        text_encoder = T5EncoderModel.from_config(cfg.t5)

        logger.info("Loading VAE...")
        vae = Wan21VAE.from_config(cfg.vae)
        vae.eval().requires_grad_(False)

        logger.info("Loading DiT...")
        dit_model = WanDiTModel.from_config(cfg.dit)
        backbone = dit_model.backbone

        df_backbone = WanDiTBackboneDF(
            dim=backbone.dim,
            num_layers=backbone.num_layers,
            num_heads=backbone.num_heads,
            ffn_dim=backbone.ffn_dim,
            freq_dim=backbone.freq_dim,
            dropout=backbone.dropout,
            window_size=backbone.window_size,
            qk_norm=backbone.qk_norm,
            cross_attn_norm=backbone.cross_attn_norm,
            attention_type=backbone.attention_type,
            text_dim=backbone.text_dim,
            text_len=backbone.text_len,
            in_dim=backbone.in_dim,
            out_dim=backbone.out_dim,
            patch_size=backbone.patch_size,
            num_train_timesteps=backbone.num_train_timesteps,
            eps=backbone.eps,
        )
        df_backbone.load_state_dict(backbone.state_dict(), strict=True)

        train_t = getattr(df_backbone, "num_train_timesteps", timesteps)
        if train_t != timesteps:
            logger.info(
                "Using backbone num_train_timesteps=%s (was requested %s)",
                train_t,
                timesteps,
            )
            timesteps = int(train_t)

        adapter = WanDiTDiffusionForcingAdapter(
            backbone=df_backbone, timesteps=timesteps
        )

        if yoda_checkpoint is not None:
            logger.info("Loading yoda-finetuned weights from %s", yoda_checkpoint)
            adapter_weights = _extract_adapter_weights_from_lightning(yoda_checkpoint)
            adapter.load_state_dict(adapter_weights, strict=False)

        adapter.to(device).eval().requires_grad_(False)
        vae.to(vae.device)

        vae_stride = tuple(cfg.vae.get("vae_stride", [4, 8, 8]))
        z_channels = cfg.vae.get("z_channels", 16)
        neg = cfg.get("sample_neg_prompt", "")

        pipeline = cls(
            dit_adapter=adapter,
            vae=vae,
            text_encoder=text_encoder,
            timesteps=timesteps,
            vae_stride=vae_stride,
            z_channels=z_channels,
            sample_neg_prompt=neg,
        )
        logger.info("YodaT2V pipeline ready on %s", device)
        return pipeline

    # ------------------------------------------------------------------
    # public generation API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        size: Tuple[int, int] = (832, 480),
        frame_num: int = 81,
        sampling_steps: int = 50,
        text_cfg_scale: float = 5.0,
        history_cfg_scale: float = 0.0,
        history_renoising_mode: str = "vanilla",
        stagger: float = 0.0,
        context_frames: int = 0,
        context_video: Optional[Tensor] = None,
        neg_prompt: str = "",
        seed: int = 42,
        offload_model: bool = True,
        autocast_dtype: Optional[torch.dtype] = None,
        sample_solver: str = "unipc",
        shift: float = 5.0,
        debug_finite_check: bool = False,
        output_latents: bool = False,
        dump_dir: Optional[Path] = None,
    ) -> Tensor:
        """
        Generate a single video window from a text prompt.

        Args:
            prompt: Text prompt.
            size: (width, height).
            frame_num: Number of output video frames.
            sampling_steps: Denoising steps.
            text_cfg_scale: Weight ``w_text`` for the text-axis term in
                additive CFG. ``5.0`` matches the kenobi WANT2V baseline;
                ``0`` disables text-CFG (single forward pass per step).
            history_cfg_scale: Weight ``w_hist`` for the history-axis
                term. ``0.0`` (default) is text-CFG only. ``> 0``
                enables history-axis guidance and requires a
                history-aware fine-tune to produce good output.
            history_renoising_mode: ``"vanilla"`` | ``"fractional"`` |
                ``"temporal"``. Selects how the context slot is
                corrupted in the renoised branches; only ``"vanilla"``
                is end-to-end validated.
            stagger: Per-frame schedule-delay scale in ``[0, 1]``.
                ``0.0`` = column-uniform schedule (full_sequence
                semantics). ``1.0`` = full pyramid (autoregressive).
                Intermediate values produce a soft pyramid.
            context_frames: Number of leading clean context frames.
                ``0`` (default) is pure T2V; ``>0`` requires
                ``context_video`` to be supplied.
            context_video: Optional context video ``[B, 3, T_ctx, H, W]``
                to VAE-encode into the first ``context_frames`` latent
                slots.
            neg_prompt: Negative prompt for the uncond branch.
            seed: Random seed (``< 0`` = random).
            offload_model: Park modules on CPU between stages to save HBM.
            autocast_dtype: If set, wrap denoising in ``torch.amp.autocast``
                with this dtype (e.g. ``torch.bfloat16``).
            sample_solver: ``"unipc"`` (default; vectorized) or ``"dpm++"``
                (soft-deprecated; only valid at ``stagger=0.0``).
            shift: Flow-matching ``shift`` passed to the UniPC
                ``set_timesteps`` step (kenobi default ``5.0``).
            debug_finite_check: Reserved (no-op today; kept for API
                compat with the legacy pipeline).
            output_latents: When ``True``, skip the VAE decode and return
                the pre-decode latent ``[1, C, T_lat, H_lat, W_lat]``.
                Mirrors ``kenobi.models.wan21.want2v.WANT2V.generate``'s
                same-named flag. Used by the formal latent-parity gate
                ``yoda/scripts/parity_smoke_wan21.py``.

        Returns:
            Video tensor ``[B, 3, T, H, W]`` in range ``[-1, 1]``.
        """
        device = next(self.dit_adapter.parameters()).device

        if seed < 0:
            seed = random.randint(0, sys.maxsize)
        gen = torch.Generator(device=device).manual_seed(seed)

        # ----- latent shape -----
        W, H = size
        T_lat = (frame_num - 1) // self.vae_stride[0] + 1
        H_lat = H // self.vae_stride[1]
        W_lat = W // self.vae_stride[2]

        # ----- text encoding -----
        text_real, text_null = self._encode_text(
            prompt, neg_prompt or self.sample_neg_prompt, device
        )
        if offload_model:
            self._offload_text_encoder()

        # ----- context latents -----
        context_latents = None
        if context_video is not None and context_frames > 0:
            context_latents = self.vae.encode(context_video.to(self.vae.device)).sample()
            context_latents = context_latents.to(device)

        n_ctx_lat = 0
        if context_frames > 0:
            n_ctx_lat = min((context_frames - 1) // self.vae_stride[0] + 1, T_lat)

        # ----- initial noise (with optional context preamble) -----
        noise = torch.randn(
            self.z_channels, T_lat, H_lat, W_lat,
            device=device, generator=gen,
        )

        cond_latent = torch.zeros_like(noise)
        if context_latents is not None and n_ctx_lat > 0:
            # context_latents: [1, z, T_ctx, H, W]
            for i in range(n_ctx_lat):
                cond_latent[:, i, :, :] = context_latents[0, :, i, :, :]
            noise[:, :n_ctx_lat] = cond_latent[:, :n_ctx_lat]

        if offload_model:
            self.dit_adapter.to(device)

        ac = self._denoise_autocast_context(autocast_dtype)
        with ac:
            latents = self._run_denoise_unified(
                noise=noise,
                cond_latent=cond_latent,
                text_real=text_real,
                text_null=text_null,
                sampling_steps=sampling_steps,
                text_cfg_scale=text_cfg_scale,
                history_cfg_scale=history_cfg_scale,
                history_renoising_mode=history_renoising_mode,
                stagger=stagger,
                sample_solver=sample_solver,
                shift=shift,
                seed_g=gen,
                offload_model=offload_model,
                context_frames=n_ctx_lat,
                dump_dir=dump_dir,
            )

        if offload_model:
            self.dit_adapter.cpu()
            torch.cuda.empty_cache()

        # Short-circuit for the parity-smoke path: return pre-decode latent
        # as ``[1, C, T, H, W]``. Mirrors the kenobi ``WANT2V.generate(
        # output_latents=True)`` flag so the latent-parity script can
        # compare apples to apples without a VAE-decode round trip.
        if output_latents:
            return latents.unsqueeze(0).detach().float().cpu()

        # ----- VAE decode -----
        if offload_model:
            self.vae.to(self.vae.device)

        video = self.vae.decode(latents.unsqueeze(0).to(self.vae.device))

        if offload_model:
            self.vae.cpu()
            torch.cuda.empty_cache()
            gc.collect()

        return video

    # ------------------------------------------------------------------
    # public streaming API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        total_frames: int,
        window_frames: int = 17,
        overlap_frames: int = 5,
        context_frames: int = 0,
        size: Tuple[int, int] = (832, 480),
        sampling_steps: int = 50,
        text_cfg_scale: float = 5.0,
        history_cfg_scale: float = 0.0,
        history_renoising_mode: str = "vanilla",
        stagger: float = 1.0,
        neg_prompt: str = "",
        seed: int = 42,
        offload_model: bool = False,
        autocast_dtype: Optional[torch.dtype] = None,
        sample_solver: str = "unipc",
        shift: float = 5.0,
        debug_finite_check: bool = False,
    ) -> Tensor:
        """
        Sliding-window rollout for videos longer than the model window.

        Generates the first window, then slides forward. Previously
        generated frames become the next window's clean context (the
        ``cond_latent`` slot in the unified loop), matching the Wan2.2
        ``stream_generate`` semantics.

        Args:
            prompt: Text prompt.
            total_frames: Total output video frames.
            window_frames: Frames per generation window.
            overlap_frames: Frame overlap between windows (becomes context
                for the next window).
            context_frames: Number of leading clean context frames for the
                FIRST window only (use 0 for fully unconditional start).
            size: ``(width, height)``.
            sampling_steps: Denoising steps per window.
            text_cfg_scale, history_cfg_scale, history_renoising_mode,
                stagger, sample_solver, shift: Same as :meth:`generate`.
            neg_prompt, seed, offload_model, autocast_dtype,
                debug_finite_check: Same as :meth:`generate`.

        Returns:
            Video tensor ``[B, 3, total_frames, H, W]`` in range
            ``[-1, 1]`` (decoded once at the end).
        """
        device = next(self.dit_adapter.parameters()).device
        if seed < 0:
            seed = random.randint(0, sys.maxsize)
        if window_frames <= 0 or total_frames <= 0:
            raise ValueError("total_frames and window_frames must be positive.")

        vs = self.vae_stride
        W, H = size
        T_lat_total = (total_frames - 1) // vs[0] + 1
        T_lat_win = (window_frames - 1) // vs[0] + 1
        T_lat_overlap = (overlap_frames - 1) // vs[0] + 1
        H_lat = H // vs[1]
        W_lat = W // vs[2]
        stride = T_lat_win - T_lat_overlap

        if stride <= 0:
            raise ValueError(
                f"overlap_frames ({overlap_frames}) >= window_frames ({window_frames}); "
                "increase window_frames or reduce overlap_frames."
            )

        ctx_first_lat = (
            min((context_frames - 1) // vs[0] + 1, T_lat_win)
            if context_frames > 0
            else 0
        )

        logger.info(
            "Streaming: total_lat=%d, win=%d, overlap=%d, stride=%d, first_ctx=%d",
            T_lat_total, T_lat_win, T_lat_overlap, stride, ctx_first_lat,
        )

        text_real, text_null = self._encode_text(
            prompt, neg_prompt or self.sample_neg_prompt, device
        )
        if offload_model:
            self._offload_text_encoder()

        gen = torch.Generator(device=device).manual_seed(seed)
        all_latents = torch.randn(
            1, self.z_channels, T_lat_total, H_lat, W_lat,
            device=device, generator=gen,
        )

        if offload_model:
            self.dit_adapter.to(device)

        ac = self._denoise_autocast_context(autocast_dtype)

        n_windows = 0
        offset = 0
        while offset < T_lat_total:
            end = min(offset + T_lat_win, T_lat_total)
            T_win = end - offset
            n_windows += 1

            if offset > 0:
                ctx_lat_win = min(T_lat_overlap, offset)
            else:
                ctx_lat_win = min(ctx_first_lat, T_win)

            logger.info(
                "Window %d: latent [%d..%d) T_win=%d ctx=%d gen=%d",
                n_windows, offset, end, T_win, ctx_lat_win, T_win - ctx_lat_win,
            )

            noise_win = all_latents[0, :, offset:end].clone()
            cond_latent = torch.zeros_like(noise_win)
            if ctx_lat_win > 0 and offset > 0:
                # Window i>0: the trailing ctx_lat_win slots of the previously
                # generated region become this window's clean context.
                cond_latent[:, :ctx_lat_win] = all_latents[
                    0, :, offset - ctx_lat_win : offset
                ]
                noise_win[:, :ctx_lat_win] = cond_latent[:, :ctx_lat_win]
            # First-window context_frames>0 is unusual for T2V and not exercised
            # by current experiments. When ctx_lat_win == 0 (the common case),
            # cond_latent stays all-zero and the unified loop skips renoising.

            window_seed = seed + n_windows - 1
            seed_g_win = torch.Generator(device=device).manual_seed(window_seed)

            t0 = time.time()
            with ac:
                z_win = self._run_denoise_unified(
                    noise=noise_win,
                    cond_latent=cond_latent,
                    text_real=text_real,
                    text_null=text_null,
                    sampling_steps=sampling_steps,
                    text_cfg_scale=text_cfg_scale,
                    history_cfg_scale=history_cfg_scale,
                    history_renoising_mode=history_renoising_mode,
                    stagger=stagger,
                    sample_solver=sample_solver,
                    shift=shift,
                    seed_g=seed_g_win,
                    offload_model=offload_model,
                    context_frames=ctx_lat_win,
                )
            dt = time.time() - t0
            logger.info(
                "  Window %d done in %.1fs (%.2f steps/sec)",
                n_windows, dt, sampling_steps / max(dt, 1e-6),
            )

            # z_win is the [B, C, T, H, W] tensor produced by the unified
            # loop. Squeeze the batch dim and write into all_latents.
            all_latents[0, :, offset:end] = z_win.squeeze(0)
            offset += stride

        logger.info(
            "Streaming complete: %d windows, %d latent frames",
            n_windows, T_lat_total,
        )

        if offload_model:
            self.dit_adapter.cpu()
            torch.cuda.empty_cache()

        if offload_model:
            self.vae.to(self.vae.device)

        video = self.vae.decode(all_latents.to(self.vae.device))

        if offload_model:
            self.vae.cpu()
            torch.cuda.empty_cache()
            gc.collect()

        return video

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _denoise_autocast_context(
        self, autocast_dtype: Optional[torch.dtype]
    ):
        """AMP during denoising; no-op if dtype unset or CUDA unavailable."""
        if autocast_dtype is None:
            return contextlib.nullcontext()
        if not torch.cuda.is_available():
            logger.warning(
                "autocast requested but CUDA is not available; running denoising in full precision"
            )
            return contextlib.nullcontext()
        return amp.autocast(device_type="cuda", dtype=autocast_dtype)

    def _encode_text(
        self, prompt: str, neg_prompt: str, device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        """Encode prompt and negative prompt via T5.

        Encodes on the T5's own device (typically CPU per
        ``kenobi/configs/model/t5/t5_base.yaml``), then moves the
        resulting embeddings to ``device`` (the DiT device). Matches
        the kenobi ``WANT2V`` pattern (`kenobi/models/wan21/want2v.py:107`)
        and the Wan2.2 ``YodaWan22TI2V`` pattern
        (`yoda/models/pipeline_wan22.py:171`).

        Returns native-length embeddings (no pad-to-L_max). The unified
        loop calls the DiT sequentially per CFG branch, so the cond and
        uncond branches never need to share a length axis. Matches the
        Wan2.2 PR #56 fix (commit ``6aac83e``) which removed the
        zero-token padding that was poisoning cross-attention.
        """
        t5_dev = self.text_encoder.device
        ctx = self.text_encoder([prompt], t5_dev)
        ctx_null = self.text_encoder([neg_prompt], t5_dev)
        text_real = ctx[0].unsqueeze(0).to(device)   # [1, L_real, D]
        text_null = ctx_null[0].unsqueeze(0).to(device)  # [1, L_null, D]
        return text_real, text_null

    def _offload_text_encoder(self):
        """Move text encoder to CPU to free GPU memory."""
        if hasattr(self.text_encoder, "model") and hasattr(self.text_encoder.model, "cpu"):
            self.text_encoder.model.cpu()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # unified denoise loop
    # ------------------------------------------------------------------
    def _run_denoise_unified(
        self,
        noise: Tensor,
        cond_latent: Tensor,
        text_real: Tensor,
        text_null: Tensor,
        sampling_steps: int,
        text_cfg_scale: float,
        history_cfg_scale: float,
        history_renoising_mode: str,
        stagger: float,
        sample_solver: str,
        shift: float,
        seed_g: torch.Generator,
        offload_model: bool,
        context_frames: int,
        dump_dir: Optional[Path] = None,
    ) -> Tensor:
        """Single unified denoise loop driven by the three Phase-2 primitives.

        Mirrors :meth:`yoda.models.pipeline_wan22.YodaWan22TI2V._run_denoise_unified`.
        Three Wan2.1-specific deltas vs the Wan2.2 version (see
        ``docs/design/diffusion_forcing_unification_audit.md``):

        1. ``forward_fn`` passes the per-frame ``k`` tensor ``[1, T_lat]``
           directly to :class:`WanDiTDiffusionForcingAdapter`; the Wan2.1
           DF backbone does its own per-token expansion internally.
        2. ``context_frames=0`` is supported (pure T2V). When
           ``context_frames == 0`` the renoiser is a no-op and
           ``AdditiveCFG`` collapses to text-CFG (1 or 2 forward passes).
        3. No per-token padding to ``seq_len`` — the Wan2.1 adapter shape
           contract is ``k=[B, T_lat]`` and ``z=[B, C, T_lat, H, W]``,
           straight from the per-frame schedule.

        Args:
            noise: ``[C, T_lat, H_lat, W_lat]`` initial noise.
            cond_latent: ``[C, T_lat, H_lat, W_lat]`` with clean context
                latents at the first ``context_frames`` slots and zeros
                elsewhere. Ignored when ``context_frames == 0``.
            text_real / text_null: T5 cond / null embeddings at native
                length (``[1, L_real, D]`` / ``[1, L_null, D]``).
            sample_solver: ``"unipc"`` (vectorized; default) or
                ``"dpm++"`` (soft-deprecated; column-uniform only).
            shift: flow_shift passed to UniPC ``set_timesteps_vectorized``.
            seed_g: torch.Generator used by ``dpm++`` step.
            context_frames: Number of leading clean context slots
                (``>= 0``).
        """
        dit_dev = self.dit_adapter.backbone.patch_embedding.weight.device
        C, T_lat, H_lat, W_lat = noise.shape
        T_train = float(self.timesteps)

        # ----- build per-frame schedule -----
        # float_sigma=True opts into the continuous-sigma schedule, which
        # bit-tightly matches the kenobi scalar UniPC linspace. This drops
        # the W21 latent parity drift from ~3.70 to ~1e-4 (see
        # docs/design/float_sigma_parity.md drift #1).
        sched = generate_scheduling_matrix(
            n_frames=T_lat,
            sampling_steps=sampling_steps,
            timesteps=self.timesteps,
            context_frames=context_frames,
            stagger=stagger,
            float_sigma=True,
        ).to(dit_dev)  # [S+1, T_lat] float32 raw sigmas

        # ----- initialize integrator -----
        if sample_solver == "unipc":
            scheduler = FlowUniPCMultistepSchedulerVectorized(
                num_train_timesteps=self.timesteps,
                solver_order=2,
                shift=1,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps_vectorized(
                sched, device=dit_dev, shift=shift,
            )
            # Truncate to int64 to match kenobi's scalar UniPC behavior
            # (kenobi's FlowUniPCMultistepScheduler.set_timesteps does
            # `self.timesteps = torch.from_numpy(timesteps).to(dtype=torch.int64)`
            # which truncates the raw float `shifted_sigma * T_train` to an
            # integer). The WAN DiT was trained on integer timesteps, so
            # passing the float value (e.g. 999.7998...) puts the model
            # OOD vs its training distribution. The cumulative drift on
            # the W21 parity gate was max_abs_diff=2.82 traceable back to
            # this single-element difference in `t` (yoda 999.7998 vs
            # kenobi 999.0), see Phase B-4 result and the analysis in
            # docs/design/wan21_parity_drift_analysis.md.
            # Keep as float32 dtype for downstream arithmetic (the
            # .long() truncates, .to(float32) recovers the integer-valued
            # float exactly representable in fp32).
            t_per_frame_full = (scheduler.sigmas * T_train).long().to(scheduler.sigmas.dtype)  # [S+1, T_lat]
        elif sample_solver == "dpm++":
            if stagger != 0.0:
                raise NotImplementedError(
                    "sample_solver='dpm++' is supported only at stagger=0.0 "
                    "(column-uniform schedule). Use sample_solver='unipc' for "
                    "stagger > 0."
                )
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps_dpm, _ = retrieve_timesteps(
                scheduler, device=dit_dev, sigmas=sampling_sigmas,
            )
            t_per_frame_full = None
        else:
            raise NotImplementedError(f"Unsupported solver: {sample_solver}")

        # ----- initialize composer + renoiser -----
        cfg_composer = AdditiveCFG(
            w_text=text_cfg_scale,
            w_hist=history_cfg_scale,
        )
        renoiser = HistoryRenoiser(
            mode=history_renoising_mode,
            timesteps=self.timesteps,
        )

        # ----- forward function wrapping the Wan2.1 DF adapter -----
        # Wan2.1 adapter expects k of shape [B, T_lat] (per-frame), not
        # per-token. The vector-UniPC's shifted-sigma map is broadcast to
        # the batch dim before the call.
        text_real_dev = text_real.to(dit_dev)
        text_null_dev = text_null.to(dit_dev)

        # Diagnostic dump bookkeeping (no-op when dump_dir is None).
        # See yoda/scripts/diagnose_per_step_diff.py for the comparison
        # script and docs/design/wan21_parity_drift_analysis.md
        # for the design context (Phase B-0 per-step instrumentation).
        if dump_dir is not None:
            import numpy as np
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.save(dump_dir / "initial_noise.npy", noise.detach().float().cpu().numpy())
            np.save(dump_dir / "text_real.npy", text_real_dev.detach().float().cpu().numpy())
            np.save(dump_dir / "text_null.npy", text_null_dev.detach().float().cpu().numpy())
            # Per-step DiT-call counters. AdditiveCFG at (w_text=W, w_hist=0)
            # makes 2 sequential calls per step: eps_uncond (text_null) first,
            # then eps_text (text_real). We tag dumps in call order.
            _dump_state = {"step": 0, "call_in_step": 0}

            base_forward_fn = (lambda z_in, k_in, text_in:
                               self.dit_adapter(z_in, k_in, text_in))

            def forward_fn(z_in: Tensor, k_in: Tensor, text_in: Tensor) -> Tensor:
                out = base_forward_fn(z_in, k_in, text_in)
                s_idx = _dump_state["step"]
                c_idx = _dump_state["call_in_step"]
                tag = "uncond" if c_idx == 0 else ("text" if c_idx == 1 else f"call{c_idx}")
                np.save(
                    dump_dir / f"step_{s_idx:02d}_eps_{tag}.npy",
                    out.detach().float().cpu().numpy(),
                )
                _dump_state["call_in_step"] += 1
                return out
        else:
            def forward_fn(z_in: Tensor, k_in: Tensor, text_in: Tensor) -> Tensor:
                return self.dit_adapter(z_in, k_in, text_in)

        # ----- prepare initial latent + context mask -----
        z = noise.clone().unsqueeze(0)  # [1, C, T_lat, H, W]
        if context_frames > 0:
            z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)

        context_mask = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.long)
        if context_frames > 0:
            context_mask[:, :context_frames] = 1

        q_sample = self.dit_adapter.q_sample

        # ----- main loop -----
        for s in tqdm(
            range(sampling_steps),
            desc="Yoda Wan2.1 T2V denoise (unified)",
        ):
            if sample_solver == "unipc":
                from_k_model = t_per_frame_full[s].unsqueeze(0)  # [1, T_lat]
            else:
                # dpm++: scalar t value; gen frames get the scalar, context
                # frames get 0 (clean).
                scalar_t_value = float(timesteps_dpm[s].item())
                from_k_model = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.float32)
                if context_frames < T_lat:
                    from_k_model[:, context_frames:] = scalar_t_value

            if dump_dir is not None:
                _dump_state["step"] = s
                _dump_state["call_in_step"] = 0
                np.save(
                    dump_dir / f"step_{s:02d}_k.npy",
                    from_k_model.detach().float().cpu().numpy(),
                )
                np.save(
                    dump_dir / f"step_{s:02d}_latent_before.npy",
                    z.detach().float().cpu().numpy(),
                )

            # AdditiveCFG emits 1-3 sequential forward passes.
            eps = cfg_composer(
                forward_fn=forward_fn,
                z=z,
                k=from_k_model,
                text_real=text_real_dev,
                text_null=text_null_dev,
                renoiser=renoiser,
                context_mask=context_mask,
                q_sample=q_sample,
            )

            if dump_dir is not None:
                np.save(
                    dump_dir / f"step_{s:02d}_eps_combined.npy",
                    eps.detach().float().cpu().numpy(),
                )

            if sample_solver == "unipc":
                z = scheduler.step(eps, s, z).prev_sample
            else:
                scalar_t = timesteps_dpm[s]
                z = scheduler.step(
                    eps, scalar_t, z,
                    return_dict=False, generator=seed_g,
                )[0]

            # Re-inject the clean cond on context slots every step.
            if context_frames > 0:
                z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)

            if dump_dir is not None:
                np.save(
                    dump_dir / f"step_{s:02d}_latent_after.npy",
                    z.detach().float().cpu().numpy(),
                )

            if offload_model and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return z.squeeze(0)  # [C, T_lat, H, W]


__all__ = ["YodaT2V"]
