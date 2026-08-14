# Yoda — Diffusion-Forcing Fine-Tuning for WAN2.1 T2V-1.3B

**Yoda** fine-tunes **WAN2.1 T2V-1.3B** (via the `kenobi` pipeline) with independent per-frame noise schedules and history-guided CFG. Architecture (DiT / VAE / T5) is inherited directly from `kenobi/configs/` through Hydra's search path — Yoda is purely the diffusion-forcing training + sampling layer on top. T2V-14B and I2V-14B are **not** targets of Yoda fine-tuning; use Kenobi's `main.py` for those.

## What Yoda adds on top of WAN2.1 T2V-1.3B

- **Diffusion forcing** — independent noise level per frame (not shared across time). Enables streaming / sliding-window generation of arbitrarily long clips.
- **History-guided CFG** — classifier-free guidance along the time axis. Variants: `none`, `vanilla` (NFE=2, default), `fractional` (NFE=3), `temporal`.
- **SNR-weighted flow-matching loss** (`loss_type=mse`, `weighting_scheme=min_snr`, `min_snr_gamma=5.0`) matching WAN2.1 / SkyReels-V2.
- **PyTorch Lightning** training module with freeze-VAE + freeze-T5 defaults.
- **Autoregressive pyramid scheduling** (earlier frames denoise first) alongside the `full_sequence` baseline.

Architecture itself (DiT blocks, 3D causal VAE, attention plugins) comes from [`holocron`](../holocron/README.md) via [`kenobi/configs/model/`](../kenobi/configs/model/).

## Installation

Yoda is installed as part of the monorepo:

```bash
cd obiwan
make venv
source venv/bin/activate
```

Yoda-specific dependencies (`pytorch-lightning`, `wandb`, `einops`) are pulled in by the monorepo install.

## Quick start

### Train (proof run)

Short validation run on a single machine:

```bash
python yoda/scripts/train_yoda.py --config-name=wan21/proof_run
```

On the cluster via Hyperdrive:

```bash
hyperdrive run experiments/yoda/yoda_proof_training.yaml
hyperdrive run experiments/yoda/yoda_proof_training.yaml -o 'training.max_epochs=5' -m
```

### Generate video

From the repository root (required for Hydra config paths):

```bash
# Default: autoregressive scheduling + vanilla history guidance, loads the Lightning checkpoint from proof_run1
python yoda/scripts/generate_yoda.py

# Custom prompt + base WAN2.1-1.3B only (no fine-tuned adapter)
python yoda/scripts/generate_yoda.py \
    inference.prompt="A timelapse of clouds over mountains" \
    checkpoint.yoda_checkpoint=null

# Sliding-window streaming for longer clips
python yoda/scripts/generate_yoda.py \
    inference.sliding_window=true \
    inference.total_frames=81
```

On the cluster:

```bash
hyperdrive run experiments/yoda/yoda_wan21_parity_formal.yaml     # W21-parity-formal strict latent-parity gate (atol=1e-4)
hyperdrive run experiments/yoda/yoda_wan21_full_sequence.yaml     # W21-G0-visual baseline T2V end-to-end MP4
hyperdrive run experiments/yoda/yoda_wan21_single_window_ar.yaml  # W21-G1 single-window pyramid (autoregressive)
hyperdrive run experiments/yoda/yoda_wan21_streaming.yaml         # W21-G2 streaming / sliding-window
```

All runtime options live under `inference.*` and `checkpoint.*`; defaults are in [`yoda/config/wan21/inference.yaml`](config/wan21/inference.yaml).

## Wan2.2 TI2V-5B diffusion forcing (unified pipeline)

Yoda ships diffusion-forcing fine-tuning and streaming inference for the **Wan2.2 TI2V-5B** model (48-channel VAE, per-token AdaLN DiT). The architecture comes from [`kenobi.models.wan22`](../kenobi/models/wan22/); yoda adds the DF adapter, the unified denoise loop, and LoRA training.

The Wan2.2 inference pipeline ([`yoda/models/wan22/pipeline.py`](models/wan22/pipeline.py)) was unified in May 2026 onto a single `_run_denoise_unified` method driven by three primitives. See [`docs/design/diffusion_forcing_unification.md`](../docs/design/diffusion_forcing_unification.md) for the full design contract.

Key modules:

- [`holocron/holocron/diffusion_forcing/scheduling.py`](../holocron/holocron/diffusion_forcing/scheduling.py) — `generate_scheduling_matrix(..., stagger)`: a single function producing the per-frame noise schedule. `stagger=0.0` is column-uniform (legacy `full_sequence`); `stagger=1.0` is the full pyramid (legacy `autoregressive`); intermediate values interpolate.
- [`holocron/holocron/diffusion_forcing/history_renoiser.py`](../holocron/holocron/diffusion_forcing/history_renoiser.py) — `HistoryRenoiser`: stateless context-slot renoising primitive (`vanilla` / `fractional` / `temporal`).
- [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../holocron/holocron/diffusion_forcing/additive_cfg.py) — `AdditiveCFG`: additive multi-axis composer `eps = eps_uncond + w_text*(eps_text - eps_uncond) + w_hist*(eps_hist - eps_uncond)` with lazy 1-3-pass evaluation.
- [`yoda/models/wan22/dit_adapter.py`](models/wan22/dit_adapter.py) — `Wan22TI2VDFAdapter`: per-frame `k` to per-token timesteps. No backbone subclass is needed because Wan2.2's DiT is natively per-token.
- [`yoda/models/wan22/pipeline.py`](models/wan22/pipeline.py) — `YodaWan22TI2V`: end-to-end I2V inference (single-window `generate()`) and sliding-window streaming (`stream_generate()`). The two share the unified inner denoise loop.
- [`holocron/holocron/solvers/fm_solvers_unipc_vectorized.py`](../holocron/holocron/solvers/fm_solvers_unipc_vectorized.py) — `FlowUniPCMultistepSchedulerVectorized`: per-frame UniPC integrator that reduces to scalar UniPC at column-uniform sigmas.
- [`yoda/training/lora.py`](training/lora.py) — peft wrapper, attention-only `r=16` default.
- [`yoda/models/wan22/lightning_module.py`](models/wan22/lightning_module.py) — LoRA- or full-FT-capable Lightning module with I2V image-dropout.

### Public API (post-unification)

```python
pipeline.generate(
    input_prompt=...,
    image=...,                    # I2V conditioning frame (T2V deferred)
    sample_solver="unipc",         # or "dpm++" (soft-deprecated)
    sampling_steps=50,
    text_cfg_scale=5.0,            # was: guide_scale
    history_cfg_scale=0.0,         # was: history_guidance_scale; 0 = text-CFG only
    history_renoising_mode="vanilla",  # selects the renoiser strategy
    stagger=0.0,                   # was: scheduling_mode (0.0=full_sequence, 1.0=autoregressive)
    ...
)
```

The `stream_generate()` signature is identical. Defaults are chosen so that `text_cfg_scale=5.0, history_cfg_scale=0.0, stagger=0.0` reproduces the kenobi `WanTI2V` baseline behaviour.

### YAML migration table

| Legacy key | New key | Notes |
|---|---|---|
| `inference.scheduling_mode: "full_sequence"` | `inference.stagger: 0.0` | column-uniform schedule |
| `inference.scheduling_mode: "autoregressive"` | `inference.stagger: 1.0` | full pyramid |
| `inference.guide_scale: <X>` | `inference.text_cfg_scale: <X>` | semantically identical |
| `inference.history_guidance: "none"` | `inference.history_cfg_scale: 0.0` | disables the history axis (single forward pass) |
| `inference.history_guidance: "vanilla"` | `inference.history_cfg_scale: <X>` + `inference.history_renoising_mode: "vanilla"` | float weight for the additive axis |
| `inference.history_guidance_scale: <X>` | `inference.history_cfg_scale: <X>` | renamed |

### Inference quick start

```bash
# Single-window I2V at full_sequence semantics (Stage 0 baseline)
python yoda/scripts/generate_yoda_wan22.py \
    inference.prompt="A cat on a surfboard at the beach" \
    inference.image_path=models/wan22/Wan2.2-TI2V-5B/examples/i2v_input.JPG \
    inference.stagger=0.0

# Single-window pyramid I2V (text-CFG only on base Wan 2.2 / v1 LoRA)
python yoda/scripts/generate_yoda_wan22.py \
    inference.stagger=1.0 inference.text_cfg_scale=5.0 inference.history_cfg_scale=0.0

# Sliding-window streaming (241 frames over multiple windows)
python yoda/scripts/generate_yoda_wan22.py \
    inference.sliding_window=true inference.total_frames=241 inference.stagger=1.0

# Parity smoke (compare against kenobi WanTI2V on latents)
python yoda/scripts/parity_smoke.py --config-name=wan22/inference_parity
```

On the cluster:

```bash
hyperdrive run experiments/yoda/yoda_wan22_parity_smoke.yaml       # Stage 0 gate
hyperdrive run experiments/yoda/yoda_wan22_single_window_ar.yaml   # Stage 1
hyperdrive run experiments/yoda/yoda_wan22_streaming.yaml          # Stage 2
```

### LoRA fine-tuning

```bash
# Attention-only r=16 LoRA on RealEstate10K mini (I2V image-dropout 0.1)
python yoda/scripts/train_yoda_wan22.py

# Longer run
python yoda/scripts/train_yoda_wan22.py \
    training.max_epochs=5 trainer.limit_train_batches=null
```

On the cluster:

```bash
hyperdrive run experiments/yoda/yoda_wan22_lora_proof_training.yaml   # Stage 3 gate (~4hr)
```

After a successful run, the LoRA adapter is persisted to `${output_dir}/lora/` and can be loaded back via [`yoda.training.lora.load_lora`](training/lora.py). Tag successful Stage 3 checkpoints here once the gate passes and reference the specific run directory so the adapter lineage stays traceable.

**LoRA checkpoint** — *not currently retained on disk.* The PR #50 v1
LoRA proof checkpoint (`runs/20260421_200938_.../output/lora/`,
94 MB, r=16, attention-only, val_loss 3.056 → 1.739 ≈43% drop) was
removed during a post-merge cleanup of the `runs/` directory. The
proof-training schedule that produced it is preserved in
[`experiments/yoda/yoda_wan22_lora_proof_training.yaml`](../experiments/yoda/yoda_wan22_lora_proof_training.yaml)
and re-running it on Hyperdrive will produce an equivalent adapter:

```bash
hyperdrive run experiments/yoda/yoda_wan22_lora_proof_training.yaml   # ~4 hours on MI300X
```

After the run completes, the new adapter lives at
`${output_dir}/lora/` and can be loaded back via:

```python
from kenobi.models.wan22.dit.model import Wan22DiTModel
from yoda.training.lora import load_lora

dit = Wan22DiTModel.from_config(cfg.model.dit)
dit.backbone = load_lora(dit.backbone, "<path-to-your-lora-dir>/")
```

> **`history_cfg_scale` requires HG-aware LoRA training.** A LoRA
> trained with the canonical
> [`finetune_dfot_wan22_lora.yaml`](../yoda/config/training/finetune_dfot_wan22_lora.yaml)
> recipe (no random history dropout) supports `history_cfg_scale=0.0`
> only -- the renoised-history input distribution is OOD for that
> training. To unlock `history_cfg_scale > 0` empirically, train a
> v2 LoRA with HG-aware augmentation (random dropout of the
> conditioning frame, InstructPix2Pix-style). See [`TODO.md`](../TODO.md)
> for the design sketch. Until that v2 LoRA exists, keep
> `history_cfg_scale: 0.0` on inference (this is the YAML default).

### Staged gates (see [`docs/design/wan22_ti2v_5b_feasibility.md`](../docs/design/wan22_ti2v_5b_feasibility.md) and [`docs/design/diffusion_forcing_unification.md`](../docs/design/diffusion_forcing_unification.md))

| Stage | Entry | Gate |
|---|---|---|
| 0 — parity smoke | `parity_smoke.py` | `allclose(atol=5e-2)` between yoda unified DF and kenobi native latents (relaxed from 1e-4 post-unification; see design doc 4.4) |
| 1 — single-window pyramid | `generate_yoda_wan22.py` `inference.stagger=1.0` | valid MP4, pixel range `[-1.05, 1.05]`, no NaN/Inf, visual parity with kenobi baseline at `history_cfg_scale=0.0` |
| 2 — multi-window streaming | `generate_yoda_wan22.py` + `inference.sliding_window=true` | valid MP4, no boundary discontinuity, no scene collapse |
| 3 — LoRA proof training | `train_yoda_wan22.py` + `run_proof_validation=true` | loss descends >=10%, LoRA ckpt saves/loads, post-FT streaming differs from base at `history_cfg_scale=0.0` |

## Hydra config tree

See [`docs/HYDRA_CONFIG_INHERITANCE.md`](docs/HYDRA_CONFIG_INHERITANCE.md) for the full inheritance diagram showing how Yoda configs inherit from Kenobi's `model/dit/`, `model/vae/`, and `model/t5/` groups via Hydra's search path.

```
yoda/config/
├── wan21/                         # WAN2.1 1.3B app configs
│   ├── train.yaml                 # Full training run
│   ├── proof_run.yaml             # Short run with loss-decrease CI gate
│   ├── inference.yaml             # Default DF inference
│   ├── inference_baseline.yaml    # Matches kenobi/WAN2.1 inference for parity
│   └── inference_parity.yaml      # Formal latent-parity gate vs kenobi WANT2V
├── wan22/                         # WAN2.2 TI2V-5B app configs
│   ├── train.yaml                 # LoRA fine-tune
│   ├── inference.yaml             # Default DF TI2V inference
│   └── inference_parity.yaml      # Formal latent-parity gate vs kenobi WanTI2V
├── model/                         # shared subgroup
│   ├── yoda_1.3b.yaml             # Inherits /model/dit/wan21_1.3b, /model/vae/wan21_vae, /model/t5/umt5_xxl from kenobi/
│   └── yoda_wan22_5b.yaml         # Inherits /model/dit/wan22_5b, /model/vae/wan22_vae, /model/t5/umt5_xxl from kenobi/
├── training/                      # shared subgroup
│   ├── finetune_dfot.yaml
│   └── finetune_dfot_wan22_lora.yaml
├── loss/
│   └── dfot_loss.yaml             # Flow matching, min_snr weighting
└── dataset/
    └── realestate10k_mini.yaml    # Auto-downloading RealEstate10K mini
```

Key points:

- App recipes live under `wan21/` and `wan22/`. They reference shared subgroups via absolute defaults (`- /model: yoda_1.3b`, `- /training: finetune_dfot`, ...) so the same `model/`, `training/`, `loss/`, `dataset/` files serve both families.
- `yoda/config/model/yoda_1.3b.yaml` and `yoda_wan22_5b.yaml` use absolute Hydra paths (`/model/dit@dit: wan21_1.3b`, etc.) to reuse Kenobi's architecture definitions. The Yoda scripts register `kenobi/configs/` as an additional Hydra search path so these references resolve. Architectural changes (e.g. swapping the attention plugin) only need to happen once, in Kenobi's DiT base config.

Override examples:

```bash
python yoda/scripts/train_yoda.py training.max_epochs=20 trainer.limit_train_batches=100
python yoda/scripts/train_yoda.py model.dit.attention_type=sdpa           # swap attention plugin (inherited from kenobi)
python yoda/scripts/generate_yoda.py inference.scheduling_mode=full_sequence inference.total_frames=17
python yoda/scripts/generate_yoda.py inference.history_guidance=fractional inference.history_guidance_scale=3.0
```

## Package layout

```
yoda/
├── models/              Diffusion-forcing components, grouped by WAN family
│   ├── diffusion.py             Noise schedules + forward/reverse diffusion
│   ├── wan21/
│   │   ├── pipeline.py          YodaT2V — Wan2.1 end-to-end inference pipeline
│   │   ├── dit_adapter.py       Wan2.1 DiT adapter for diffusion forcing
│   │   ├── dit_backbone_df.py   Wan2.1 DF backbone variant
│   │   └── lightning_module.py  Wan2.1 LightningModule
│   └── wan22/
│       ├── pipeline.py          YodaWan22TI2V — Wan2.2 I2V + streaming (unified)
│       ├── dit_adapter.py       Wan2.2 TI2VDFAdapter (no backbone subclass)
│       └── lightning_module.py  Wan2.2 LightningModule (LoRA-aware)
├── training/            Model-agnostic training helpers
│   ├── lora.py                  peft wrapper + save/load helpers
│   └── losses.py                Diffusion / SNR-weighted losses
├── data/                Dataset adapters (RealEstate10K mini)
├── utils/               save_video_mp4, save_frame_grid
├── config/              Hydra configs (see tree above)
├── scripts/
│   ├── train_yoda.py            Wan2.1 train / proof_run entry point
│   ├── train_yoda_wan22.py      Wan2.2 LoRA training entry point
│   ├── generate_yoda.py         Wan2.1 inference CLI
│   ├── generate_yoda_wan22.py   Wan2.2 inference + streaming CLI
│   └── parity_smoke.py          Stage 0 parity diff helper (yoda vs kenobi)
└── docs/
```

## Scheduling modes

The Wan2.1 pipeline (`YodaT2V`) keeps the legacy two-mode schedule
(`scheduling_mode: "full_sequence" | "autoregressive"`).

The Wan2.2 pipeline (`YodaWan22TI2V`, post-unification) uses a single
continuous parameter:

| `inference.stagger` | Behavior | Best for |
|---|---|---|
| `0.0` | Column-uniform schedule (all frames at the same noise level each step). Recovers `full_sequence` semantics. | Short clips, debugging, baseline parity. |
| `1.0` | Full pyramid schedule (per-frame staggered denoising). Recovers `autoregressive` semantics. | Streaming, longer videos. |
| in `(0, 1)` | Linearly interpolated per-frame delays. Useful for sweeping how much OOD heterogeneous noise the base model tolerates. | Calibration / diagnostic experiments. |

## CFG composition (Wan2.2 unified)

The Wan2.1 pipeline (`YodaT2V`) keeps the legacy `history_guidance: "none" | "vanilla" | "fractional" | "temporal"` enum.

The Wan2.2 pipeline (`YodaWan22TI2V`) uses an additive multi-axis CFG:

```
eps = eps_uncond
    + text_cfg_scale * (eps_text - eps_uncond)
    + history_cfg_scale * (eps_hist - eps_uncond)
```

with lazy evaluation. The forward-pass count tracks the active axes:

| `text_cfg_scale` | `history_cfg_scale` | Forward passes / step | Behavior |
|---|---|---|---|
| 0 | 0 | 1 | No guidance (single forward) |
| > 0 | 0 | 2 | Standard text-CFG (matches kenobi `WanTI2V`) |
| 0 | > 0 | 2 | History-axis-only guidance |
| > 0 | > 0 | 3 | Full additive composition |

The string `inference.history_renoising_mode` (`vanilla` / `fractional` / `temporal`) selects how the history slot is corrupted in the renoised branches; only `vanilla` is end-to-end validated. See [`holocron/holocron/diffusion_forcing/additive_cfg.py`](../holocron/holocron/diffusion_forcing/additive_cfg.py) and [`holocron/holocron/diffusion_forcing/history_renoiser.py`](../holocron/holocron/diffusion_forcing/history_renoiser.py).

## Documentation

- **Hydra inheritance diagram**: [`docs/HYDRA_CONFIG_INHERITANCE.md`](docs/HYDRA_CONFIG_INHERITANCE.md)
- **Architecture**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Diffusion-forcing design**: [`docs/DESIGN_DIFFUSION_FORCING.md`](docs/DESIGN_DIFFUSION_FORCING.md)
- **Fine-tuning audit**: [`docs/AUDIT_FINETUNING.md`](docs/AUDIT_FINETUNING.md)
- **Baseline parity vs Kenobi**: [`docs/BASELINE_VALIDATION_KENOBI.md`](docs/BASELINE_VALIDATION_KENOBI.md)
- **Onboarding guides**: [`docs/guides/README.md`](docs/guides/README.md)
- **Learning path** (conceptual walkthrough): [`docs/learning-path/README.md`](docs/learning-path/README.md)

## Performance tips

| Goal | Recommendation |
|---|---|
| Quick smoke test | `inference.total_frames=17 inference.sampling_steps=10 inference.scheduling_mode=full_sequence` |
| Low VRAM (<12 GB) | `inference.width=480 inference.height=272 inference.offload_model=true` |
| Production quality | `inference.width=832 inference.height=480 inference.sampling_steps=50 inference.total_frames=81` |
| Longer clips | `inference.sliding_window=true` + raise `inference.total_frames`; autoregressive mode handles arbitrary length. |
| Better temporal coherence | Raise `inference.overlap_frames` (default 5) or `inference.history_guidance_scale`. |
| Faster denoising | `inference.autocast=bf16` enables AMP during the diffusion loop. |

## References

- Diffusion Forcing — https://arxiv.org/abs/2407.01392
- History Guidance — https://arxiv.org/pdf/2502.06764
- WAN2.1 — https://github.com/Wan-Video/Wan2.1

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Third-party attributions are in the repository-root [`NOTICE`](../NOTICE).
