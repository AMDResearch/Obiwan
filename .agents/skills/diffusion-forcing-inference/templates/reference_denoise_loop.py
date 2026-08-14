"""Reference implementation of the unified diffusion-forcing denoise loop.

Drop-in template for ``YourPipeline._run_denoise_unified``. Assumes:

- ``self.dit_adapter`` exposes the adapter contract (see
  ``diffusion-forcing-architecture`` skill: ``device``, ``dtype``,
  ``num_train_timesteps``, ``patch_size``, ``forward(z, k, text_embeds)``,
  ``q_sample(z0, k, noise=None)``, plus ``dit_model.to`` / ``cpu`` for
  offload choreography).
- The primitives are importable from holocron (or wherever they live in
  your repo).

Copy this file into your repo, rename / adjust imports as needed, and
inline as ``_run_denoise_unified`` on your pipeline class.

The four gotchas from the inference skill are annotated inline with
``GOTCHA #N`` comments. Do not delete those comments; future readers
will thank you.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.amp as amp
from torch import Tensor
from tqdm import tqdm

from holocron.diffusion_forcing import (
    AdditiveCFG,
    HistoryRenoiser,
    generate_scheduling_matrix,
)
from holocron.solvers.fm_solvers_unipc_vectorized import (
    FlowUniPCMultistepSchedulerVectorized,
)

# If you want the dpm++ escape hatch (soft-deprecated):
# from holocron.solvers.fm_solvers import (
#     FlowDPMSolverMultistepScheduler,
#     get_sampling_sigmas,
#     retrieve_timesteps,
# )


def _run_denoise_unified(
    self,
    noise: Tensor,                       # [C, T_lat, H_lat, W_lat]
    cond_latent: Optional[Tensor],       # [C, T_lat, H_lat, W_lat]; None for T2V
    context_cond: List[Tensor],          # T5 cond embeddings (list-of-one)
    context_null: List[Tensor],          # T5 null embeddings (list-of-one)
    sampling_steps: int,
    text_cfg_scale: float,
    history_cfg_scale: float,
    history_renoising_mode: str,
    stagger: float,
    sample_solver: str,                  # "unipc" | "dpm++" (column-uniform only)
    shift: float,                        # flow_shift; 5.0 for WAN
    seed_g: torch.Generator,
    offload_model: bool,
    context_frames: int,                 # 0 = T2V; 1 = I2V; >1 = multi-context
) -> Tensor:
    """Single unified DF denoise loop. Replaces all legacy paths.

    Behavior at the four canonical settings:

    | stagger | w_text | w_hist | Behavior                                |
    |---------|--------|--------|-----------------------------------------|
    | 0.0     | 0.0    | 0.0    | Single forward, no guidance (debug)     |
    | 0.0     | 5.0    | 0.0    | Plain text-CFG, column-uniform schedule |
    | 1.0     | 5.0    | 0.0    | Plain text-CFG, pyramid schedule        |
    | 1.0     | 5.0    | 2.0    | Full additive CFG, pyramid (req. v2 LoRA) |
    """
    dit_dev = self.dit_adapter.device
    C, T_lat, H_lat, W_lat = noise.shape

    # =====================================================================
    # 1. Build per-frame schedule matrix [S+1, T_lat]
    # =====================================================================
    sched = generate_scheduling_matrix(
        n_frames=T_lat,
        sampling_steps=sampling_steps,
        timesteps=self.dit_adapter.num_train_timesteps,
        context_frames=context_frames,
        stagger=stagger,
    ).to(dit_dev)

    # =====================================================================
    # 2. Initialize the integrator
    # =====================================================================
    if sample_solver == "unipc":
        scheduler = FlowUniPCMultistepSchedulerVectorized(
            num_train_timesteps=self.dit_adapter.num_train_timesteps,
            solver_order=2,
            shift=1,
            use_dynamic_shifting=False,
        )
        scheduler.set_timesteps_vectorized(sched, device=dit_dev, shift=shift)
        timesteps_dpm = None
    elif sample_solver == "dpm++":
        # Soft-deprecated escape hatch; only valid at column-uniform.
        # Vector UniPC handles all stagger values including 0.0, so this
        # path exists purely for one-release back-compat with legacy
        # configs. Remove once all callers are confirmed on UniPC.
        if stagger != 0.0:
            raise NotImplementedError(
                "sample_solver='dpm++' is supported only at stagger=0.0 "
                "(column-uniform schedule). Use sample_solver='unipc' for "
                "stagger > 0."
            )
        # ... build scalar DPM++ scheduler here, store timesteps_dpm ...
        raise NotImplementedError(
            "Fill in your scalar DPM++ init if you need this escape hatch."
        )
    else:
        raise NotImplementedError(f"Unsupported solver: {sample_solver}")

    # =====================================================================
    # 3. Pre-compute per-frame TIMESTEP tensor for the DiT
    #
    # GOTCHA #1: t = shifted_sigma * T, NOT raw integer level.
    # ---------------------------------------------------------
    # The schedule matrix is integer-valued [0, T-1]; vector UniPC
    # maps level/T -> sigma -> shifted via flow_shift. The DiT
    # expects per-token *timestep values* matching
    # scalar `scheduler.timesteps[s]` (= shifted_sigma * T). Passing
    # raw integer level to the DiT diverges by ~1-4.5 timestep units
    # per step (compounds to ~5-8 latent atol over 50 steps).
    # =====================================================================
    T_train = float(self.dit_adapter.num_train_timesteps)
    if sample_solver == "unipc":
        t_per_frame_full = scheduler.sigmas * T_train   # [S+1, T_lat]
    else:
        t_per_frame_full = None

    # =====================================================================
    # 4. Build the CFG composer + history renoiser
    # =====================================================================
    cfg = AdditiveCFG(
        w_text=text_cfg_scale,
        w_hist=history_cfg_scale,
    )
    renoiser = HistoryRenoiser(
        mode=history_renoising_mode,
        timesteps=self.dit_adapter.num_train_timesteps,
    )

    # =====================================================================
    # 5. forward_fn: wrap the adapter for the composer
    # =====================================================================
    def forward_fn(z_in: Tensor, k_in: Tensor, text_in: Tensor) -> Tensor:
        out = self.dit_adapter(z=z_in, k=k_in, text_embeds=text_in)
        if isinstance(out, list):
            return out[0]
        return out

    # =====================================================================
    # 6. Initial latent: clean cond at context slots, noise elsewhere
    # =====================================================================
    z = noise.clone()
    if context_frames > 0 and cond_latent is not None:
        z[:, :context_frames] = cond_latent[:, :context_frames]
    z = z.unsqueeze(0)   # [1, C, T_lat, H_lat, W_lat]

    # =====================================================================
    # 7. context_mask: which temporal slots are "history" for the renoiser
    # =====================================================================
    context_mask = torch.zeros(1, T_lat, device=dit_dev, dtype=torch.long)
    if context_frames > 0:
        context_mask[:, :context_frames] = 1

    # =====================================================================
    # 8. T5 embeddings at NATIVE length
    #
    # GOTCHA #3: Do NOT pad to L_max.
    # -------------------------------
    # Each forward call uses one embedding at a time (sequential 1-3
    # passes per step). Padding to L_max produces zero-vector "tokens"
    # the cross-attention will attend to, changing the prediction vs
    # the kenobi-style baseline which calls the DiT separately for
    # cond and uncond at their native L5 lengths.
    # =====================================================================
    text_real = context_cond[0].unsqueeze(0).to(dit_dev)   # [1, L_real, D]
    text_null = context_null[0].unsqueeze(0).to(dit_dev)   # [1, L_null, D]

    q_sample = self.dit_adapter.q_sample

    if offload_model:
        self.dit_adapter.dit_model.to(dit_dev)

    dev_type = "cuda" if dit_dev.type == "cuda" else "cpu"

    # =====================================================================
    # 9. Main per-step loop
    # =====================================================================
    with amp.autocast(device_type=dev_type, dtype=self.dit_adapter.dtype), torch.no_grad():
        for s in tqdm(range(sampling_steps), desc="DF denoise (unified)"):
            # Per-frame timestep for this step (apply GOTCHA #1 fix)
            if sample_solver == "unipc":
                t_per_frame = t_per_frame_full[s].unsqueeze(0)   # [1, T_lat]
            else:
                # dpm++: scalar t broadcast to gen frames; context = 0
                scalar_t = float(timesteps_dpm[s].item())
                t_per_frame = torch.zeros(
                    1, T_lat, device=dit_dev, dtype=torch.float32
                )
                if context_frames < T_lat:
                    t_per_frame[:, context_frames:] = scalar_t

            # AdditiveCFG: 1-3 forward passes per step.
            #
            # GOTCHA #2: renoise is gated INSIDE AdditiveCFG on
            # w_hist > 0 only. If your AdditiveCFG implementation
            # gates on (w_text > 0 OR w_hist > 0), fix it now.
            #
            # GOTCHA #4 (env): the adapter forward should not crash on
            # bad image loading; see the inference skill for the PIL
            # fallback at the image-loading boundary, not here.
            eps = cfg(
                forward_fn=forward_fn,
                z=z,
                k=t_per_frame,
                text_real=text_real,
                text_null=text_null,
                renoiser=renoiser,
                context_mask=context_mask,
                q_sample=q_sample,
            )

            # Integrator step
            if sample_solver == "unipc":
                z = scheduler.step(eps, s, z).prev_sample
            else:
                step_out = scheduler.step(
                    eps, scalar_t, z, return_dict=False, generator=seed_g,
                )[0]
                z = step_out

            # Re-inject the clean cond on context slots every step.
            # This is what gives I2V / streaming its "held first frame"
            # behavior: the integrator updates the entire latent
            # (active frames advance, inactive frames stay), but we
            # explicitly overwrite the context slot here so any
            # accumulated numerical drift is reset.
            if context_frames > 0 and cond_latent is not None:
                z[:, :, :context_frames] = cond_latent[
                    :, :context_frames
                ].unsqueeze(0)

            if offload_model and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if offload_model:
        self.dit_adapter.dit_model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return z.squeeze(0)
