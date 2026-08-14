"""
Yoda Wan2.2 TI2V-5B generation pipeline (unified).

End-to-end image+text -> video inference for Wan2.2 5B, routed through
:class:`yoda.models.wan22_dfot.Wan22TI2VDFAdapter`. The pipeline uses
a single unified denoise loop driven by three primitives:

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

Sliding-window streaming (Stage 2) calls the same unified inner loop
once per window, with ``cond_latent`` inherited from the previous
window's last latent.

See ``docs/design/diffusion_forcing_unification.md`` for the
design contract, decision log, and bit-exact reduction-to-scalar
argument.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.amp as amp
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from tqdm import tqdm

from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from holocron.solvers.fm_solvers_unipc import FlowUniPCMultistepScheduler
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)

from kenobi.models.wan21.t5 import T5EncoderModel
from kenobi.models.wan22.dit.model import Wan22DiTModel
from kenobi.models.wan22.utils import (
    WAN22_SAMPLE_NEG_PROMPT,
    best_output_size,
)
from kenobi.models.wan22.vae.model import Wan22VAE
from kenobi.utils.wan22_utils import download_wan22_model, verify_wan22_model

from yoda.models.diffusion import ForwardDiffusion
from yoda.models.wan22.dit_adapter import Wan22TI2VDFAdapter

logger = logging.getLogger(__name__)


def _pixel_to_latent_image(
    image: Tensor, ow: int, oh: int, device: torch.device
) -> Tensor:
    """Resize + center-crop + reshape to ``[1, 3, 1, H, W]`` for VAE encoding.

    Mirrors :func:`kenobi.models.wan22.ti2v._pixel_to_latent_image` so the
    Stage 0 image preamble matches byte-for-byte.
    """
    if image.dim() == 4:
        assert image.shape[0] == 1, "batch of 1 expected for I2V conditioning"
        image = image[0]
    if image.dtype != torch.float32:
        image = image.float()
    if image.max() > 1.5:
        image = image / 255.0 * 2.0 - 1.0

    _, ih, iw = image.shape
    scale = max(ow / iw, oh / ih)
    new_w = round(iw * scale)
    new_h = round(ih * scale)
    image = F.interpolate(
        image.unsqueeze(0),
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False,
    )[0]

    x1 = (image.shape[2] - ow) // 2
    y1 = (image.shape[1] - oh) // 2
    image = image[:, y1 : y1 + oh, x1 : x1 + ow]
    assert image.shape[1] == oh and image.shape[2] == ow

    image = image.clamp_(-1.0, 1.0).unsqueeze(0).unsqueeze(2)
    return image.to(device=device)


class YodaWan22TI2V:
    """Wan2.2 TI2V-5B generation with a diffusion-forcing adapter in the critical path.

    Construction mirrors :class:`kenobi.models.wan22.ti2v.WanTI2V` — loads
    T5 (shared with Wan2.1), Wan2.2 VAE, and Wan2.2 DiT via kenobi's
    ``from_config`` factories. The DiT is then wrapped in
    :class:`Wan22TI2VDFAdapter`, which is a pass-through in
    ``full_sequence + context_frames=1`` mode (Stage 0) and will carry the
    pyramid scheduling + history guidance state in Stages 1-2.
    """

    def __init__(self, cfg: DictConfig, lora_checkpoint: Optional[str] = None):
        self.model_id: str = cfg.model_id
        self.checkpoint_dir = cfg.checkpoint_dir
        self.sample_neg_prompt: str = str(
            cfg.get("sample_neg_prompt", WAN22_SAMPLE_NEG_PROMPT)
        )

        # Ensure checkpoint is on disk (matches kenobi's WanTI2V.__init__).
        if self.checkpoint_dir is None or not verify_wan22_model(
            self.checkpoint_dir
        ):
            logger.info("Downloading Wan2.2 model: %s", self.model_id)
            self.checkpoint_dir = download_wan22_model(self.model_id)
        else:
            self.checkpoint_dir = Path(self.checkpoint_dir)

        logger.info("Initializing T5 text encoder (shared with Wan2.1)...")
        self.text_encoder = T5EncoderModel.from_config(cfg.t5)
        logger.info("Initializing Wan2.2 VAE...")
        self.vae = Wan22VAE.from_config(cfg.vae)
        logger.info("Initializing Wan2.2 DiT...")
        dit_model = Wan22DiTModel.from_config(cfg.dit)

        # Optional v2 LoRA adapter overlay (Stage 3+ / HG-aware v2). When
        # ``lora_checkpoint`` is None this is a no-op and the base-weights
        # inference path is byte-for-byte unchanged (preserves the Core
        # Regression Gate). The adapter dir is a peft ``save_pretrained``
        # directory (adapter_config.json + adapter_model.safetensors),
        # produced by YodaWan22LightningModule.save_lora during training.
        if lora_checkpoint:
            from yoda.training.lora import load_lora  # lazy: peft optional
            logger.info("Overlaying Yoda v2 LoRA adapter: %s", lora_checkpoint)
            dit_model.backbone = load_lora(dit_model.backbone, lora_checkpoint)

        dit_model.to(dit_model.device)
        dit_model.eval().requires_grad_(False)
        self.vae.to(self.vae.device)
        self.vae.eval().requires_grad_(False)

        # Diffusion-forcing wrapper.
        forward_diffusion = ForwardDiffusion(
            timesteps=int(cfg.get("timesteps", 1000)),
            schedule_type=str(cfg.get("noise_schedule", "cosine")),
        )
        self.dit_adapter = Wan22TI2VDFAdapter(
            dit_model=dit_model,
            forward_diffusion=forward_diffusion,
        )

        logger.info(
            "YodaWan22TI2V initialized (DiT device=%s, VAE device=%s, DF timesteps=%d)",
            dit_model.device,
            self.vae.device,
            forward_diffusion.timesteps,
        )

    # ------------------------------------------------------------------
    # text encoding
    # ------------------------------------------------------------------
    def encode_text(self, text: Union[str, List[str]]) -> List[Tensor]:
        if isinstance(text, str):
            text = [text]
        return self.text_encoder(list(text), self.text_encoder.device)

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------
    def generate(
        self,
        input_prompt: str,
        image: Optional[Tensor] = None,
        size: Tuple[int, int] = (1280, 704),
        max_area: int = 704 * 1280,
        frame_num: int = 121,
        shift: float = 5.0,
        sample_solver: str = "unipc",
        sampling_steps: int = 50,
        text_cfg_scale: float = 5.0,
        history_cfg_scale: float = 0.0,
        history_renoising_mode: str = "vanilla",
        stagger: float = 0.0,
        neg_prompt: str = "",
        seed: int = -1,
        offload_model: bool = True,
        context_frames: int = 1,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Image+text -> video via the unified denoise loop.

        Args:
            text_cfg_scale: Weight ``w_text`` for the text-axis term in
                additive CFG. ``5.0`` matches the kenobi WanTI2V baseline;
                ``0`` disables text-CFG (single forward pass per step).
            history_cfg_scale: Weight ``w_hist`` for the history-axis
                term. ``0.0`` (default) is text-CFG only - the safe
                Stage 0 / Stage 1 setting on base Wan 2.2. Set ``> 0``
                to enable history-axis guidance; this requires a
                v2 LoRA trained with HG-aware augmentation to produce
                good output (see TODO.md).
            history_renoising_mode: ``"vanilla"`` | ``"fractional"`` |
                ``"temporal"``. Selects how the context slot is
                corrupted in the ``eps_uncond`` and ``eps_text`` branches.
                Only ``"vanilla"`` is end-to-end validated.
            stagger: Per-frame schedule-delay scale in ``[0, 1]``.
                ``0.0`` = column-uniform schedule (full_sequence
                semantics, Stage 0 parity). ``1.0`` = full pyramid
                (autoregressive, Stage 1 semantics). Intermediate
                values produce a soft pyramid.
            sample_solver: ``"unipc"`` (default; vectorized UniPC) or
                ``"dpm++"`` (soft-deprecated; kept for the legacy
                escape hatch but not exercised by any canonical
                experiment).

        Returns:
            Decoded video tensor ``[1, 3, F, H, W]`` in roughly ``[-1, 1]``.
        """
        if neg_prompt == "":
            neg_prompt = self.sample_neg_prompt
        if seed < 0:
            seed = random.randint(0, sys.maxsize)

        if context_frames != 1:
            raise NotImplementedError(
                f"Only context_frames=1 (I2V) is supported today; got {context_frames}. "
                "T2V (context_frames=0) and multi-context are future work."
            )
        if image is None:
            raise NotImplementedError(
                "Pipeline requires an input image (I2V). T2V is deferred."
            )

        return self._i2v(
            input_prompt=input_prompt,
            image=image,
            max_area=max_area,
            frame_num=frame_num,
            shift=shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            text_cfg_scale=text_cfg_scale,
            history_cfg_scale=history_cfg_scale,
            history_renoising_mode=history_renoising_mode,
            stagger=stagger,
            neg_prompt=neg_prompt,
            seed=seed,
            offload_model=offload_model,
            context_frames=context_frames,
            autocast_dtype=autocast_dtype,
        )

    # ------------------------------------------------------------------
    # public streaming entry point (Stage 2)
    # ------------------------------------------------------------------
    def stream_generate(
        self,
        input_prompt: str,
        image: Tensor,
        total_frames: int,
        window_frames: int = 121,
        size: Tuple[int, int] = (1280, 704),
        max_area: int = 704 * 1280,
        shift: float = 5.0,
        sample_solver: str = "unipc",
        sampling_steps: int = 50,
        text_cfg_scale: float = 5.0,
        history_cfg_scale: float = 0.0,
        history_renoising_mode: str = "vanilla",
        stagger: float = 1.0,
        neg_prompt: str = "",
        seed: int = -1,
        offload_model: bool = True,
        context_frames: int = 1,
        boundary_log_path: Optional[Path] = None,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Sliding-window streaming I2V for videos longer than a single window.

        Window 0 uses the input ``image`` as the held-clean first frame.
        Window i>0 uses the last ``context_frames`` latent slots of window
        i-1 as its held-clean frames (see :meth:`_get_cond_for_window`).

        All windows use the same prompt, scheduling, and HG config; only
        the conditioning frame changes. Latents are concatenated with
        per-window context slots de-duplicated, then decoded once.

        Args:
            total_frames: Target pixel frame count. The method may generate
                slightly more and trims to this length.
            window_frames: Pixel frames per window; typically matches the
                Stage 1 setting.
            boundary_log_path: If provided, dumps per-boundary L2 distance
                diagnostics to this JSON path as the "seam" Stage 2 gate
                artifact.

        Returns:
            Decoded video ``[1, 3, total_frames, H, W]``.
        """
        if neg_prompt == "":
            neg_prompt = self.sample_neg_prompt
        if seed < 0:
            seed = random.randint(0, sys.maxsize)
        if context_frames < 1:
            raise ValueError("Streaming requires context_frames >= 1.")
        if window_frames <= 0 or total_frames <= 0:
            raise ValueError("total_frames and window_frames must be positive.")

        vs = self.vae.vae_stride
        # Latent frames per window.
        t_lat_win = (window_frames - 1) // vs[0] + 1
        # New LATENT frames each additional window contributes (after the
        # leading ``context_frames`` slot that duplicates the prev window's
        # tail).
        new_lat_per_win = t_lat_win - context_frames
        if new_lat_per_win <= 0:
            raise ValueError(
                f"context_frames ({context_frames}) >= t_lat_win ({t_lat_win}); "
                "increase window_frames or reduce context_frames."
            )

        # Target latent frames to produce, derived from target pixel frames.
        target_t_lat = (total_frames - 1) // vs[0] + 1
        # Number of windows: 1 (first) + ceil((target - t_lat_win) / new_lat_per_win).
        remaining = max(0, target_t_lat - t_lat_win)
        extra_wins = (remaining + new_lat_per_win - 1) // new_lat_per_win
        num_windows = 1 + extra_wins

        logger.info(
            "Stream plan: target_t_lat=%d, t_lat_win=%d, new_lat/win=%d -> num_windows=%d",
            target_t_lat, t_lat_win, new_lat_per_win, num_windows,
        )

        all_latents: List[Tensor] = []
        prev_last_latent: Optional[Tensor] = None
        boundary_records: List[dict] = []

        for widx in range(num_windows):
            cond_latent = self._get_cond_for_window(
                window_idx=widx,
                prev_last_latent=prev_last_latent,
                image=image if widx == 0 else None,
                max_area=max_area,
            )
            pre_enc = None if widx == 0 else cond_latent

            # Advance the seed per window so each window has independent
            # noise (otherwise we'd generate the same noise tensor and
            # produce a repetitive-looking stream).
            window_seed = seed + widx

            win_latent, meta = self._generate_window_latent(
                input_prompt=input_prompt,
                image=image if widx == 0 else None,
                pre_encoded_cond_latent=pre_enc,
                size_hint=size,
                max_area=max_area,
                frame_num=window_frames,
                shift=shift,
                sample_solver=sample_solver,
                sampling_steps=sampling_steps,
                text_cfg_scale=text_cfg_scale,
                history_cfg_scale=history_cfg_scale,
                history_renoising_mode=history_renoising_mode,
                stagger=stagger,
                neg_prompt=neg_prompt,
                seed=window_seed,
                offload_model=offload_model,
                context_frames=context_frames,
                autocast_dtype=autocast_dtype,
            )
            logger.info(
                "Window %d/%d complete: latent shape=%s",
                widx + 1, num_windows, tuple(win_latent.shape),
            )

            if widx == 0:
                all_latents.append(win_latent)
            else:
                # Diagnostics: L2 distance between the handoff latent
                # (prev window's last cf slots) and the current window's
                # reconstruction of those same slots post-denoise.
                if prev_last_latent is not None:
                    handoff = prev_last_latent.to(win_latent.device)
                    reco = win_latent[:, :context_frames]
                    l2 = torch.sqrt(torch.mean((handoff - reco) ** 2)).item()
                    max_abs = (handoff - reco).abs().max().item()
                    boundary_records.append({
                        "window_idx": widx,
                        "handoff_l2": float(l2),
                        "handoff_max_abs": float(max_abs),
                        "context_frames": int(context_frames),
                    })
                # Drop the leading context slots since they duplicate prev
                # window's tail, then append the freshly generated frames.
                all_latents.append(win_latent[:, context_frames:])

            # Carry the last ``context_frames`` slots forward.
            prev_last_latent = win_latent[:, -context_frames:].detach().cpu().clone()

        # Concatenate along the temporal axis.
        full_latent = torch.cat(all_latents, dim=1)  # [C, T_full_lat, H, W]

        # Trim to target latent count (may slightly exceed target).
        full_latent = full_latent[:, :target_t_lat]

        # Optionally dump boundary JSON.
        if boundary_log_path is not None:
            boundary_log_path = Path(boundary_log_path)
            boundary_log_path.parent.mkdir(parents=True, exist_ok=True)
            with boundary_log_path.open("w") as fh:
                import json as _json
                _json.dump(
                    {
                        "num_windows": num_windows,
                        "window_frames_pixel": int(window_frames),
                        "window_frames_latent": int(t_lat_win),
                        "context_frames": int(context_frames),
                        "total_frames": int(total_frames),
                        "boundaries": boundary_records,
                    },
                    fh, indent=2,
                )
            logger.info("Wrote boundary check to %s", boundary_log_path)

        # Decode the concatenated latent once.
        video = self._decode_to_video(
            full_latent, offload_model, park_dit=(
                self.dit_adapter.device.type == "cuda"
                and self.vae.device.type == "cuda"
            ),
        )
        # Trim pixel frames to exact target.
        if video.shape[2] > total_frames:
            video = video[:, :, :total_frames]
        return video

    def _get_cond_for_window(
        self,
        window_idx: int,
        prev_last_latent: Optional[Tensor],
        image: Optional[Tensor],
        max_area: int,
    ) -> Optional[Tensor]:
        """Build the context latent for a given window.

        Stage 2 hook (per implementation plan section 3):
        - Window 0: returns VAE(image).
        - Windows 1..N: returns ``prev_last_latent`` (the last
          ``context_frames`` slots from the previous window).

        Stage 3+ subclasses may override this to e.g. blend multiple prev
        windows or re-encode decoded frames; the base is intentionally
        minimal.
        """
        if window_idx == 0:
            if image is None:
                raise ValueError("window_idx=0 requires an input image.")
            vae_dev = self.vae.device
            park_dit = (
                self.dit_adapter.device.type == "cuda" and vae_dev.type == "cuda"
            )
            z = self._encode_image_to_latent(image, max_area, vae_dev, park_dit)
            # Detach to CPU so subsequent T5/DiT work has the HBM.
            return z.detach().cpu()
        if prev_last_latent is None:
            raise RuntimeError(
                f"window_idx={window_idx} requires prev_last_latent but got None"
            )
        return prev_last_latent

    # ------------------------------------------------------------------
    # image-to-video (Stage 0)
    # ------------------------------------------------------------------
    def _i2v(
        self,
        input_prompt: str,
        image: Tensor,
        max_area: int,
        frame_num: int,
        shift: float,
        sample_solver: str,
        sampling_steps: int,
        text_cfg_scale: float,
        history_cfg_scale: float,
        history_renoising_mode: str,
        stagger: float,
        neg_prompt: str,
        seed: int,
        offload_model: bool,
        context_frames: int,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Single-window I2V via the unified denoise loop."""
        latent, _meta = self._generate_window_latent(
            input_prompt=input_prompt,
            image=image,
            pre_encoded_cond_latent=None,
            size_hint=None,
            max_area=max_area,
            frame_num=frame_num,
            shift=shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            text_cfg_scale=text_cfg_scale,
            history_cfg_scale=history_cfg_scale,
            history_renoising_mode=history_renoising_mode,
            stagger=stagger,
            neg_prompt=neg_prompt,
            seed=seed,
            offload_model=offload_model,
            context_frames=context_frames,
            autocast_dtype=autocast_dtype,
        )
        return self._decode_to_video(
            latent, offload_model, park_dit=_meta["park_dit"]
        )

    # ------------------------------------------------------------------
    # shared single-window denoise (used by _i2v and _stream_generate)
    # ------------------------------------------------------------------
    def _encode_image_to_latent(
        self,
        image: Tensor,
        max_area: int,
        vae_dev: torch.device,
        park_dit: bool,
    ) -> Tensor:
        """Image -> single-temporal-slot latent [1, z_dim, 1, H_lat, W_lat].

        Lifted straight from the Stage 0 path so the streaming method and
        the single-window path share the image preamble verbatim.
        """
        vs = self.vae.vae_stride
        p = self.dit_adapter.patch_size
        if image.dim() == 4:
            _, _, ih, iw = image.shape
        else:
            _, ih, iw = image.shape
        dw = p[2] * vs[2]
        dh = p[1] * vs[1]
        ow, oh = best_output_size(iw, ih, dw, dh, max_area)

        if park_dit:
            self.dit_adapter.dit_model.cpu()
            torch.cuda.empty_cache()

        pixel_cond = _pixel_to_latent_image(image, ow, oh, vae_dev)
        vae_dt = "cuda" if vae_dev.type == "cuda" else "cpu"
        with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
            with torch.no_grad():
                z = self.vae.encode(pixel_cond.to(dtype=self.vae.dtype))
        return z  # [1, z_dim, 1, H_lat, W_lat] on vae_dev

    def _generate_window_latent(
        self,
        input_prompt: str,
        image: Optional[Tensor],
        pre_encoded_cond_latent: Optional[Tensor],
        size_hint: Optional[Tuple[int, int]],
        max_area: int,
        frame_num: int,
        shift: float,
        sample_solver: str,
        sampling_steps: int,
        text_cfg_scale: float,
        history_cfg_scale: float,
        history_renoising_mode: str,
        stagger: float,
        neg_prompt: str,
        seed: int,
        offload_model: bool,
        context_frames: int,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Tensor, dict]:
        """Run one window of denoise. Returns ``(latent [C, T_lat, H, W], meta)``.

        Args:
            image: Raw pixel image (window 0). Mutually exclusive with
                ``pre_encoded_cond_latent``.
            pre_encoded_cond_latent: Pre-encoded ``[z_dim, T_lat_cond, H, W]``
                context latent (window i>0 in streaming mode). The first
                ``context_frames`` temporal slots will be filled with this
                (truncated or padded from T_lat_cond).

        The method mirrors the Stage 0/1 single-window pipeline exactly;
        it is simply parameterised so the image encode is skipped when the
        caller has already produced a context latent from a previous window.
        """
        vs = self.vae.vae_stride
        p = self.dit_adapter.patch_size
        dit_dev = self.dit_adapter.device
        vae_dev = self.vae.device

        park_dit = dit_dev.type == "cuda" and vae_dev.type == "cuda"

        if pre_encoded_cond_latent is None:
            if image is None:
                raise ValueError(
                    "_generate_window_latent requires either `image` or `pre_encoded_cond_latent`"
                )
            z = self._encode_image_to_latent(image, max_area, vae_dev, park_dit)
            if park_dit:
                self.vae.cpu()
                z = z.detach().cpu()
                torch.cuda.empty_cache()
            _, z_dim, _, hl, wl = z.shape
            cond_first = z[:, :, 0, :, :].squeeze(0).to(dit_dev).to(dtype=torch.float32)
        else:
            # Streaming: VAE stays on whatever device; we skip the encode
            # entirely, but still park the DiT for symmetry so downstream
            # offload choreography is unchanged.
            if park_dit:
                self.dit_adapter.dit_model.cpu()
                torch.cuda.empty_cache()
            pec = pre_encoded_cond_latent
            if pec.dim() == 5:  # [B, C, T, H, W]
                assert pec.shape[0] == 1, "pre_encoded_cond_latent expects batch=1"
                pec = pec[0]
            if pec.dim() != 4:
                raise ValueError(
                    f"pre_encoded_cond_latent must be [C, T, H, W]; got shape {tuple(pec.shape)}"
                )
            z_dim, _, hl, wl = pec.shape
            cond_first = pec[:, 0, :, :].to(dit_dev).to(dtype=torch.float32)

        t_lat = (frame_num - 1) // vs[0] + 1
        seq_len = t_lat * hl * wl // (p[1] * p[2])

        seed_g = torch.Generator(device=dit_dev)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            z_dim, t_lat, hl, wl,
            dtype=torch.float32,
            device=dit_dev,
            generator=seed_g,
        )

        cond_latent = torch.zeros_like(noise)
        # Support multi-slot context when pre_encoded_cond_latent supplies it.
        if pre_encoded_cond_latent is not None and pec.shape[1] >= context_frames:
            for i in range(context_frames):
                cond_latent[:, i, :, :] = pec[:, i, :, :].to(
                    device=dit_dev, dtype=torch.float32
                )
        else:
            cond_latent[:, 0, :, :] = cond_first

        # T5 encode.
        context = self.encode_text([input_prompt])
        context_null = self.encode_text([neg_prompt])
        if offload_model:
            self.text_encoder.model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        context = [t.to(dit_dev) for t in context]
        context_null = [t.to(dit_dev) for t in context_null]

        if park_dit:
            self.dit_adapter.dit_model.to(dit_dev)
            torch.cuda.empty_cache()

        latents = self._run_denoise_unified(
            noise=noise,
            cond_latent=cond_latent,
            context_cond=context,
            context_null=context_null,
            sampling_steps=sampling_steps,
            text_cfg_scale=text_cfg_scale,
            history_cfg_scale=history_cfg_scale,
            history_renoising_mode=history_renoising_mode,
            stagger=stagger,
            sample_solver=sample_solver,
            shift=shift,
            seed_g=seed_g,
            offload_model=offload_model,
            context_frames=context_frames,
            autocast_dtype=autocast_dtype,
        )

        meta = dict(park_dit=park_dit, hl=hl, wl=wl, t_lat=t_lat)
        return latents, meta

    # ------------------------------------------------------------------
    # unified denoise loop (replaces _run_denoise + _run_denoise_autoregressive)
    # ------------------------------------------------------------------
    def _run_denoise_unified(
        self,
        noise: Tensor,
        cond_latent: Tensor,
        context_cond: List[Tensor],
        context_null: List[Tensor],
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
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        """Single unified denoise loop driven by the three Phase-2 primitives.

        Replaces the legacy ``_run_denoise`` (Stage 0 full_sequence) and
        ``_run_denoise_autoregressive`` (Stage 1 pyramid). The schedule
        shape is parameterised by ``stagger``, the CFG composition by
        ``(text_cfg_scale, history_cfg_scale, history_renoising_mode)``,
        and the integrator is the per-frame
        :class:`FlowUniPCMultistepSchedulerVectorized`.

        At ``(stagger=0, text_cfg_scale=W, history_cfg_scale=0,
        sample_solver="unipc")`` the loop matches kenobi
        ``WanTI2V._run_denoise`` semantically (within the integer-level
        sigma rounding tolerance documented in section 4.4 of the
        design doc).

        Args:
            noise: ``[C, T_lat, H_lat, W_lat]`` initial noise.
            cond_latent: ``[C, T_lat, H_lat, W_lat]`` with the I2V image
                latent at the first ``context_frames`` temporal slots
                and zeros elsewhere.
            context_cond / context_null: T5 cond / null embeddings as
                lists of single-tensor lists (kenobi convention).
            sample_solver: ``"unipc"`` (vectorized) or ``"dpm++"``
                (soft-deprecated; falls back to a single-frame DPM++
                schedule and is exercised at column-uniform only).
        """
        dit_dev = self.dit_adapter.device
        C, T_lat, H_lat, W_lat = noise.shape

        # ----- build per-frame schedule -----
        # float_sigma=True opts into the continuous-sigma schedule, which
        # bit-tightly matches the kenobi scalar UniPC linspace. This drops
        # the W22-G0 latent parity drift from ~3.70 to ~1e-4 (see
        # docs/design/float_sigma_parity.md drift #1).
        sched = generate_scheduling_matrix(
            n_frames=T_lat,
            sampling_steps=sampling_steps,
            timesteps=self.dit_adapter.timesteps,
            context_frames=context_frames,
            stagger=stagger,
            float_sigma=True,
        ).to(dit_dev)  # [S+1, T_lat] float32 raw sigmas

        # ----- initialize integrator -----
        if sample_solver == "unipc":
            scheduler = FlowUniPCMultistepSchedulerVectorized(
                num_train_timesteps=self.dit_adapter.num_train_timesteps,
                solver_order=2,
                shift=1,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps_vectorized(
                sched, device=dit_dev, shift=shift,
            )
        elif sample_solver == "dpm++":
            # Soft-deprecated path. The DPM++ scheduler is scalar; for the
            # unified loop we only support it at column-uniform schedules
            # (stagger=0). Higher staggers raise a clear error so users
            # do not silently fall back to per-frame Euler that has been
            # removed.
            if stagger != 0.0:
                raise NotImplementedError(
                    "sample_solver='dpm++' is supported only at stagger=0.0 "
                    "(column-uniform schedule). Use sample_solver='unipc' "
                    "for stagger > 0."
                )
            scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.dit_adapter.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps_dpm, _ = retrieve_timesteps(
                scheduler, device=dit_dev, sigmas=sampling_sigmas,
            )
        else:
            raise NotImplementedError(f"Unsupported solver: {sample_solver}")

        # ----- initialize composer + renoiser -----
        cfg = AdditiveCFG(
            w_text=text_cfg_scale,
            w_hist=history_cfg_scale,
        )
        renoiser = HistoryRenoiser(
            mode=history_renoising_mode,
            timesteps=self.dit_adapter.timesteps,
        )

        # ----- forward function wrapping the DF adapter -----
        def forward_fn(z_in: Tensor, k_in: Tensor, text_in: Tensor) -> Tensor:
            out = self.dit_adapter(z=z_in, k=k_in, text_embeds=text_in)
            if isinstance(out, list):
                return out[0]
            return out

        # ----- prepare initial latent + context mask -----
        # Hard clamp the context slot to cond_latent (matches the AR loop
        # behaviour today; equivalent to the Stage 0 mask blend at
        # context_frames=1).
        z = noise.clone()
        if context_frames > 0:
            z[:, :context_frames] = cond_latent[:, :context_frames]
        z = z.unsqueeze(0)  # [1, C, T_lat, H_lat, W_lat]

        # context_mask: [1, T_lat] long with entries >= 1 at context slots.
        context_mask = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.long)
        context_mask[:, :context_frames] = 1

        # ----- T5 embedding tensors -----
        # Pass each text embedding at its NATIVE length (matches kenobi
        # WanTI2V._run_denoise). The forward calls are sequential so we
        # do not need to batch cond/uncond into a shared length; padding
        # to L_max would put zero-vector tokens in the cross-attention
        # input distribution, which the DiT would attend to and produce
        # different predictions than the kenobi baseline. The Wan2.2 DiT
        # also does its own post-pad of `text_embeddings` to its
        # configured max_seq_len internally, so per-call native lengths
        # are the right input.
        text_real = context_cond[0].unsqueeze(0).to(dit_dev)  # [1, L_real, D]
        text_null = context_null[0].unsqueeze(0).to(dit_dev)  # [1, L_null, D]

        q_sample = self.dit_adapter.q_sample

        if offload_model:
            self.dit_adapter.dit_model.to(dit_dev)

        dev_type = "cuda" if dit_dev.type == "cuda" else "cpu"

        # ----- main loop -----
        # The schedule matrix is integer-valued in [0, T-1] (these are
        # the per-frame sigma *indices*). The vector UniPC scheduler
        # internally maps them via `sigma = level / T` then applies the
        # flow_shift warp. The Wan2.2 DiT, however, expects the actual
        # *timestep value* per token: t_per_token = shifted_sigma * T
        # (matches kenobi WanTI2V's `t = scheduler.timesteps[s]`).
        #
        # We therefore convert the per-frame integer schedule to per-frame
        # shifted-sigma timesteps before invoking the adapter. Context
        # slots have schedule entry -1 (clean) which corresponds to
        # shifted_sigma = 0 in the vector scheduler; the
        # `_k_to_per_token_timestep` helper inside the adapter will treat
        # negative values as "clean -> 0", so we keep the -1 sentinel in
        # the input to the adapter to preserve that semantic.
        T_train = float(self.dit_adapter.num_train_timesteps)
        # `scheduler.sigmas` has shape [S+1, T_lat] of shifted sigmas in [0, 1]
        # for the unipc path (column-uniform at stagger=0; per-frame at
        # stagger>0). For dpm++ we stay scalar and use the legacy fallback.
        if sample_solver == "unipc":
            t_per_frame_full = scheduler.sigmas * T_train  # [S+1, T_lat]
        else:
            # dpm++ uses scalar timesteps; broadcast the scalar t to all
            # gen frames.
            t_per_frame_full = None

        # Config-driven AMP autocast for the DiT denoise loop. The
        # ``autocast_dtype`` parameter is wired through from
        # ``yoda/config/wan22/inference.yaml::inference.autocast`` via
        # ``yoda/scripts/generate_yoda_wan22.py``. Pre-cleanup, this
        # block unconditionally used
        # ``amp.autocast(device_type=dev_type, dtype=self.dit_adapter.dtype)``
        # (= bfloat16 always), which silently overrode the YAML knob.
        # The helper returns ``contextlib.nullcontext()`` when
        # ``autocast_dtype is None``, matching the yoda WAN21 pattern.
        # Note: the cluster-default ``device_type=dev_type`` was always
        # ``"cuda"`` here; the helper hardcodes ``"cuda"`` for parity
        # with the yoda WAN21 implementation.
        with self._denoise_autocast_context(autocast_dtype), torch.no_grad():
            for s in tqdm(range(sampling_steps), desc="Yoda Wan2.2 TI2V denoise (unified)"):
                # The k tensor passed to the DiT must hold *timestep values*
                # (= shifted_sigma * T), not raw schedule levels. Sentinel
                # ``-1`` -> 0 (clean) is preserved by the adapter via
                # ``_k_to_per_token_timestep``.
                if sample_solver == "unipc":
                    from_k_model = t_per_frame_full[s].unsqueeze(0)  # [1, T_lat]
                    # Sentinel: rows where the original schedule was clean
                    # have shifted_sigma == 0, which the adapter maps back
                    # to a per-token timestep of 0 -- matching kenobi's
                    # `(mask2 * t)` zero at context positions.
                else:
                    # dpm++: use the scalar timestep; gen frames get the
                    # scalar t, context frames get 0.
                    scalar_t_value = float(timesteps_dpm[s].item())
                    from_k_model = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.float32)
                    if context_frames < T_lat:
                        from_k_model[:, context_frames:] = scalar_t_value

                # AdditiveCFG emits 1-3 sequential forward passes,
                # composing eps = eps_uncond + w_text*(eps_text - eps_uncond)
                # + w_hist*(eps_hist - eps_uncond).
                eps = cfg(
                    forward_fn=forward_fn,
                    z=z,
                    k=from_k_model,
                    text_real=text_real,
                    text_null=text_null,
                    renoiser=renoiser,
                    context_mask=context_mask,
                    q_sample=q_sample,
                )

                if sample_solver == "unipc":
                    z = scheduler.step(eps, s, z).prev_sample
                else:  # dpm++ (column-uniform only)
                    # Use the scalar DPM++ scheduler. Strip the temporal
                    # axis dimensionality from `from_k`/`to_k` since the
                    # scalar scheduler expects scalar timesteps.
                    scalar_t = timesteps_dpm[s]
                    step_out = scheduler.step(
                        eps, scalar_t, z,
                        return_dict=False, generator=seed_g,
                    )[0]
                    z = step_out

                # Re-inject the clean cond on context slots every step.
                if context_frames > 0:
                    z[:, :, :context_frames] = cond_latent[:, :context_frames].unsqueeze(0)

                if offload_model and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if offload_model:
            self.dit_adapter.dit_model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return z.squeeze(0)

    # ------------------------------------------------------------------
    # VAE decode + offload choreography
    # ------------------------------------------------------------------
    def _denoise_autocast_context(
        self, autocast_dtype: Optional[torch.dtype]
    ):
        """AMP context around the DiT denoise loop; no-op if dtype is None.

        Mirrors :meth:`yoda.models.wan21.pipeline.YodaT2V._denoise_autocast_context`.
        Used to wrap the inner denoise loop in
        ``yoda/models/wan22/pipeline.py::_generate_window_latent`` so the
        autocast dtype is config-driven via
        ``yoda/config/wan22/inference.yaml::inference.autocast`` (default
        ``null`` => no autocast). Set to ``"bf16"`` to match the kenobi
        WAN2.2 pipeline (which unconditionally wraps its denoise loop in
        ``amp.autocast(device_type="cuda", dtype=self.dit.dtype)`` where
        ``self.dit.dtype = bfloat16``).
        """
        if autocast_dtype is None:
            return contextlib.nullcontext()
        if not torch.cuda.is_available():
            logger.warning(
                "autocast requested but CUDA is not available; running "
                "denoising in full precision"
            )
            return contextlib.nullcontext()
        return amp.autocast(device_type="cuda", dtype=autocast_dtype)

    def _decode_to_video(
        self,
        latent: Tensor,
        offload_model: bool,
        park_dit: bool = False,
    ) -> Tensor:
        vae_dev = self.vae.device
        dit_dev = self.dit_adapter.device

        if park_dit:
            self.dit_adapter.dit_model.cpu()
            torch.cuda.empty_cache()
        self.vae.to(vae_dev)

        vae_dt = "cuda" if vae_dev.type == "cuda" else "cpu"
        with amp.autocast(device_type=vae_dt, dtype=self.vae.dtype):
            with torch.no_grad():
                video = self.vae.decode(
                    latent.unsqueeze(0).to(device=vae_dev, dtype=self.vae.dtype)
                )
        video = video.clamp_(-1.0, 1.0).float()

        if park_dit:
            self.dit_adapter.dit_model.to(dit_dev)
        if offload_model:
            self.vae.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        return video

    # ------------------------------------------------------------------
    # factory
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: Union[str, DictConfig, dict],
        config_dir: Optional[str] = None,
        **kwargs,
    ) -> "YodaWan22TI2V":
        if isinstance(config, str):
            from kenobi.utils.config_utils import load_config

            if config_dir is None:
                config_dir = "yoda/config"
            cfg = load_config(config_dir, config)
            if hasattr(cfg, "model"):
                cfg = cfg.model
        elif isinstance(config, DictConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = OmegaConf.create(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config)}")

        if kwargs:
            cfg = OmegaConf.merge(cfg, OmegaConf.create(kwargs))
        return cls(cfg)


__all__ = ["YodaWan22TI2V"]
