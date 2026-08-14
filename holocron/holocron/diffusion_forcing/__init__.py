"""
Diffusion-forcing inference primitives.
========================================

Model-agnostic building blocks for video-diffusion inference pipelines
that use the *diffusion forcing* paradigm — independent per-frame noise
levels with optional history-axis classifier-free guidance.

Three primitives compose the inference loop:

- :func:`generate_scheduling_matrix` — ``[S+1, T_frames]`` per-frame
  noise-level schedule, parameterised by a single ``stagger`` scalar
  that interpolates between column-uniform (``stagger=0``) and full
  pyramid (``stagger=1``).
- :class:`AdditiveCFG` — stateless additive multi-axis CFG composer:
  ``eps = eps_uncond + w_text * (eps_text - eps_uncond) +
  w_hist * (eps_hist - eps_uncond)`` with lazy 1-3 forward-pass evaluation.
- :class:`HistoryRenoiser` — corrupts the context/history slot of a
  latent so that the history-axis branch can isolate the contribution
  of clean vs. noisy history.

These primitives drive the unified Wan2.1 (`yoda.models.pipeline.YodaT2V`)
and Wan2.2 (`yoda.models.pipeline_wan22.YodaWan22TI2V`) inference loops,
and are designed to be reusable for any future WAN family or non-WAN
diffusion-forcing pipeline.

The companion integrator is
:class:`holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`,
which generalises the scalar UniPC scheduler to a per-frame sigma
trajectory.

See also:
  - ``docs/design/diffusion_forcing_unification.md`` for the
    design contract, decision log, and reduction-to-scalar invariants.
  - ``docs/design/diffusion_forcing_unification_audit.md`` for
    the rationale behind promoting these three modules from
    ``yoda.models.*`` to ``holocron.diffusion_forcing.*``.
"""

from holocron.diffusion_forcing.additive_cfg import AdditiveCFG
from holocron.diffusion_forcing.history_renoiser import HistoryRenoiser
from holocron.diffusion_forcing.scheduling import generate_scheduling_matrix

__all__ = [
    "AdditiveCFG",
    "HistoryRenoiser",
    "generate_scheduling_matrix",
]
