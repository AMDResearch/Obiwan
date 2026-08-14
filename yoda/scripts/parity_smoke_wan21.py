#!/usr/bin/env python3
"""
Wan2.1 latent-parity smoke (W21-parity-formal): YodaT2V (unified) vs kenobi WANT2V.

The unified pipeline at ``stagger=0.0 + text_cfg_scale=W +
history_cfg_scale=0.0 + sample_solver='unipc'`` should reproduce the
kenobi WANT2V semantics bit-tightly after the Phase A float-sigma fix
(see ``docs/design/float_sigma_parity.md``). Before
the fix the latent diff was ~3.70 atol over 10 steps at shift=5; after
the fix it should drop to ~1e-4.

The gate condition (configurable via the Hydra config):

    allclose at parity.atol (default 1e-4)  AND  exit code 0

Usage::

    python yoda/scripts/parity_smoke_wan21.py --config-name=wan21/inference_parity

To loosen tolerances for debugging::

    python yoda/scripts/parity_smoke_wan21.py --config-name=wan21/inference_parity parity.atol=1e-3
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

OBIWAN_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(OBIWAN_ROOT))

from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath


class YodaWan21ParitySearchPathPlugin(SearchPathPlugin):
    """Expose kenobi/configs/ so the Wan2.1 model sub-configs resolve."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        kenobi_config_dir = (OBIWAN_ROOT / "kenobi" / "configs").resolve()
        search_path.append(
            provider="yoda-wan21-parity-plugin", path=f"file://{kenobi_config_dir}"
        )


Plugins.instance().register(YodaWan21ParitySearchPathPlugin)

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger("yoda.parity_smoke_wan21")


def _run_yoda(cfg: DictConfig, dump_dir: Optional[Path] = None) -> torch.Tensor:
    """Run YodaT2V with output_latents=True; return pre-decode latent
    ``[1, C, T_lat, H_lat, W_lat]``."""
    from yoda.models.wan21.pipeline import YodaT2V

    ckpt = cfg.checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"

    inf = cfg.inference
    attn_override = getattr(inf, "attention_override", None)
    attn_override = str(attn_override) if attn_override else None
    logger.info(">>> Building YodaT2V from base Wan2.1 weights (attention_override=%s)...", attn_override)
    pipeline = YodaT2V.from_pretrained(
        model_id=str(ckpt.model_id),
        checkpoint_dir=str(ckpt.wan21_dir),
        device=device,
        yoda_checkpoint=None,
        attention_override=attn_override,
    )

    inf = cfg.inference
    # Honor optional `inference.autocast_dtype` override (e.g. "bfloat16")
    # so the parity script can compare yoda's bf16 autocast path against
    # kenobi's. Kenobi WANT2V wraps its denoise loop in
    # `amp.autocast(device_type="cuda", dtype=self.dit.dtype)` -- which is
    # bf16 for the Wan2.1 T2V-1.3B DiT (see
    # `kenobi/configs/model/dit/wan21_1.3b.yaml::precision: bfloat16`).
    # Passing `None` (default) keeps the previous fp32 behavior.
    ac_dtype_str = getattr(inf, "autocast_dtype", None)
    ac_dtype = getattr(torch, str(ac_dtype_str)) if ac_dtype_str else None
    logger.info(">>> Running YodaT2V.generate(output_latents=True) for parity (autocast_dtype=%s)", ac_dtype)
    t0 = time.time()
    # Optional attention backend override (diagnostic; default uses
    # the DiT config's `attention_type`). Pass through to from_pretrained
    # for yoda; mirrored on the kenobi side via cfg.dit.attention_type.
    attn_override = getattr(inf, "attention_override", None)
    attn_override = str(attn_override) if attn_override else None
    latent = pipeline.generate(
        prompt=str(inf.prompt),
        size=(int(inf.width), int(inf.height)),
        frame_num=int(inf.total_frames),
        sampling_steps=int(inf.sampling_steps),
        text_cfg_scale=float(inf.text_cfg_scale),
        history_cfg_scale=float(inf.history_cfg_scale),
        history_renoising_mode=str(inf.history_renoising_mode),
        stagger=float(inf.stagger),
        context_frames=int(inf.context_frames),
        neg_prompt=str(inf.neg_prompt or ""),
        seed=int(inf.seed),
        offload_model=bool(inf.offload_model),
        autocast_dtype=ac_dtype,
        sample_solver=str(inf.sample_solver),
        shift=float(inf.flow_shift),
        output_latents=True,
        dump_dir=dump_dir,
    )
    dt = time.time() - t0
    logger.info("    yoda latent done in %.1fs; shape=%s", dt, tuple(latent.shape))

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent, dt


def _run_kenobi(cfg: DictConfig, dump_dir: Optional[Path] = None) -> torch.Tensor:
    """Run kenobi WANT2V with output_latents=True; return pre-decode latent."""
    from kenobi.models.wan21.want2v import WANT2V
    from kenobi.utils.config_utils import load_config

    inf = cfg.inference
    # Build the kenobi model config the same way YodaT2V.from_pretrained does
    # so the two pipelines load identical T5/VAE/DiT weights.
    config_dir = str((OBIWAN_ROOT / "kenobi" / "configs").resolve())
    kcfg = load_config(config_dir, "model/want2v_t2v_1.3b")
    if hasattr(kcfg, "model"):
        kcfg = kcfg.model
    ckpt = cfg.checkpoint
    wan21_dir = str(ckpt.wan21_dir)
    attn_override_k = getattr(inf, "attention_override", None)
    attn_override_k = str(attn_override_k) if attn_override_k else None
    dit_k = {
        "checkpoint_dir": wan21_dir,
        "model_path": wan21_dir,
    }
    if attn_override_k is not None:
        dit_k["attention_type"] = attn_override_k
    kcfg = OmegaConf.merge(kcfg, OmegaConf.create({
        "checkpoint_dir": wan21_dir,
        "vae": {"model_path": wan21_dir},
        "t5": {
            "model_path": f"{wan21_dir}/models_t5_umt5-xxl-enc-bf16.pth",
            "tokenizer_path": f"{wan21_dir}/google/umt5-xxl",
        },
        "dit": dit_k,
    }))

    logger.info(">>> Building kenobi WANT2V from base Wan2.1 weights...")
    pipeline = WANT2V(kcfg)

    logger.info(">>> Running WANT2V.generate(output_latents=True) for parity")
    t0 = time.time()
    # kenobi WANT2V uses guide_scale (legacy single-axis CFG); the unified
    # pipeline's text_cfg_scale carries the same numeric meaning at
    # history_cfg_scale=0.
    latent = pipeline.generate(
        input_prompt=str(inf.prompt),
        size=(int(inf.width), int(inf.height)),
        frame_num=int(inf.total_frames),
        shift=float(inf.flow_shift),
        sample_solver=str(inf.sample_solver),
        sampling_steps=int(inf.sampling_steps),
        guide_scale=float(inf.text_cfg_scale),
        neg_prompt=str(inf.neg_prompt or ""),
        seed=int(inf.seed),
        offload_model=bool(inf.offload_model),
        output_latents=True,
        dump_dir=dump_dir,
    )
    dt = time.time() - t0
    logger.info("    kenobi latent done in %.1fs; shape=%s", dt, tuple(latent.shape))

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latent, dt


def _diff_tensors(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> dict:
    if a.shape != b.shape:
        return dict(
            shape_match=False,
            yoda_shape=tuple(a.shape),
            kenobi_shape=tuple(b.shape),
            allclose_at_atol=False,
        )
    a32 = a.detach().float().cpu()
    b32 = b.detach().float().cpu()
    diff = (a32 - b32).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = b32.abs().max().clamp_min(1e-8)
    max_rel = float((diff.max() / denom).item())
    allclose_at_atol = torch.allclose(a32, b32, atol=atol, rtol=rtol)
    return dict(
        shape_match=True,
        shape=tuple(a32.shape),
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_diff=max_rel,
        allclose_at_atol=bool(allclose_at_atol),
        atol=atol,
        rtol=rtol,
    )


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="wan21/inference_parity",
)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parity = cfg.parity
    atol = float(parity.atol)
    rtol = float(parity.rtol)
    compare_stage = str(parity.compare_stage)
    if compare_stage != "latent":
        raise NotImplementedError(
            f"Only compare_stage='latent' is supported today; got {compare_stage!r}. "
            "Video-stage compare is a follow-up."
        )

    inf = cfg.inference

    logger.info("=" * 70)
    logger.info("Yoda Wan2.1 T2V - W21-parity-formal latent gate")
    logger.info("=" * 70)
    logger.info("  Prompt:            %s", inf.prompt)
    logger.info("  Frame num:         %d @ %d fps", inf.total_frames, inf.fps)
    logger.info("  Resolution:        %dx%d", inf.width, inf.height)
    logger.info("  Steps:             %d  (solver=%s, shift=%.2f)",
                inf.sampling_steps, inf.sample_solver, inf.flow_shift)
    logger.info("  Seed:              %d", inf.seed)
    logger.info("  text_cfg_scale:    %.2f  (history_cfg_scale=%.2f)",
                inf.text_cfg_scale, inf.history_cfg_scale)
    logger.info("  stagger:           %.2f  (context_frames=%d)",
                inf.stagger, inf.context_frames)
    logger.info("  Tolerance:         atol=%g, rtol=%g", atol, rtol)
    logger.info("  Compare stage:     %s", compare_stage)
    logger.info("=" * 70)

    # Optional per-step diagnostic dumps (Phase B-0; see
    # docs/design/wan21_parity_drift_analysis.md).
    # When inference.dump_per_step=true, each pipeline writes
    # initial noise / text embeddings / per-step k / per-step latents /
    # per-step eps_(uncond|text|combined) under output/{yoda,kenobi}_steps/
    # for offline comparison by yoda/scripts/diagnose_per_step_diff.py.
    out_dir = Path(cfg.output_dir)
    dump_per_step = bool(getattr(inf, "dump_per_step", False))
    yoda_dump = out_dir / "yoda_steps" if dump_per_step else None
    kenobi_dump = out_dir / "kenobi_steps" if dump_per_step else None
    if dump_per_step:
        logger.info("Per-step diagnostic dumps ENABLED -> %s, %s", yoda_dump, kenobi_dump)

    yoda_latent, yoda_time = _run_yoda(cfg, dump_dir=yoda_dump)
    kenobi_latent, kenobi_time = _run_kenobi(cfg, dump_dir=kenobi_dump)

    logger.info("Yoda:    %.1fs", yoda_time)
    logger.info("Kenobi:  %.1fs", kenobi_time)

    diff = _diff_tensors(yoda_latent, kenobi_latent, atol=atol, rtol=rtol)
    logger.info("Diff: %s", json.dumps(diff, indent=2))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "parity_diff.json"
    payload = {
        "yoda_runtime_s": yoda_time,
        "kenobi_runtime_s": kenobi_time,
        "compare_stage": compare_stage,
        "config": {
            "sampling_steps": int(inf.sampling_steps),
            "total_frames": int(inf.total_frames),
            "width": int(inf.width),
            "height": int(inf.height),
            "seed": int(inf.seed),
            "flow_shift": float(inf.flow_shift),
            "sample_solver": str(inf.sample_solver),
            "stagger": float(inf.stagger),
            "text_cfg_scale": float(inf.text_cfg_scale),
            "history_cfg_scale": float(inf.history_cfg_scale),
            "history_renoising_mode": str(inf.history_renoising_mode),
            "prompt": str(inf.prompt),
        },
        **diff,
    }
    with out_path.open("w") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Wrote %s", out_path)

    if not diff.get("shape_match", False):
        logger.error("SHAPE MISMATCH -- parity cannot be established.")
        sys.exit(2)
    if not diff["allclose_at_atol"]:
        logger.error(
            "PARITY FAILED: max_abs_diff=%g > atol=%g. W21-parity-formal gate NOT satisfied.",
            diff["max_abs_diff"], atol,
        )
        sys.exit(3)
    logger.info(
        "PARITY PASSED (allclose atol=%g, rtol=%g). W21-parity-formal gate satisfied.",
        atol, rtol,
    )


if __name__ == "__main__":
    main()
