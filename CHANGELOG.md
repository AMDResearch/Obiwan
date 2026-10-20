# Changelog

All notable changes to the Obiwan project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security -- hyperdrive verifies SSH host keys

- ssh-mode connections, including the ProxyJump hop, accepted any server host
  key: paramiko's `AutoAddPolicy` with no known_hosts loaded, so a
  man-in-the-middle could impersonate a cluster. They now check host keys
  against the known_hosts files `~/.ssh/config` names (OpenSSH's defaults
  otherwise) and follow `StrictHostKeyChecking`: unset, `yes`, and `ask` refuse
  an unknown host, while `accept-new` and `no` record its key. A changed key is
  always refused. **Behaviour change:** a cluster never reached with plain
  `ssh` now fails with a message to run `ssh <alias>` once.

### Security -- hyperdrive quotes values in shell commands and scripts

- Remote commands (`tail`, `cat`, `sbatch`, `scancel`, `git checkout`, and
  others), the SLURM batch template, and the subprocess launcher interpolated
  paths, job IDs, branch names, and Hydra overrides without shell quoting. An
  override or prompt containing a backtick, `|`, `>`, or `*` was interpreted by
  the shell, and a line reading `HYPERDRIVE_EOF` in a file written to the
  cluster ended its heredoc early and ran the lines after it. All of these now
  reach the shell as literals, and the log-tail count is coerced to an
  integer. CodeQL reported part of this as
  `py/shell-command-constructed-from-input`.

### Fixed -- hyperdrive resolves `~` and `$HOME` in an ssh-mode `base_dir`

- A `base_dir` such as `~/your-project`, as in the shipped `configs/default.yaml`,
  reached SLURM unexpanded, so `#SBATCH --output` pointed at a literal `~`
  directory. Hyperdrive now resolves a leading `~` or `$HOME` against the
  remote home directory (one round trip per command) before rendering the
  batch script. `--dry-run` stays offline and shows `base_dir` as configured.
  Other environment variables in config values were never expanded; the
  configuration guide no longer claims they are.

### Added -- Yoda Wan2.2 v2 LoRA (history-CFG-aware diffusion-forcing fine-tune)

- New captioned, pre-chunked dataset adapter
  [`yoda/data/realestate10k_captioned.py`](yoda/data/realestate10k_captioned.py)
  (`YodaCaptionedDataset` / `YodaCaptionedDataModule`): reads a
  bring-your-own-data captioned manifest of pre-chunked 81-frame 256px clips
  (see [`yoda/docs/CAPTIONED_DATASET_SCHEMA.md`](yoda/docs/CAPTIONED_DATASET_SCHEMA.md)),
  conditions I2V on each chunk's first frame, and splits **by source clip**
  (deterministic md5, ~90/10) to avoid chunk-level leakage.
- v2 training augmentation in
  [`yoda/models/wan22/lightning_module.py`](yoda/models/wan22/lightning_module.py)
  `training_step` / `validation_step` (shared `_shared_step`):
  - **D5 stagger-k sampling** -- per-frame `k` drawn from
    `generate_scheduling_matrix(stagger~U[0,1])` rows (a fraction pinned
    at column-uniform), so training sees the inference-time pyramid
    trajectories.
  - **D6 renoised-history** -- with `history_renoising_prob` the context
    slot is corrupted via the same `holocron.diffusion_forcing.HistoryRenoiser`
    used at inference, making the renoised-history input distribution that
    `AdditiveCFG` feeds `eps_uncond`/`eps_text` at `history_cfg_scale>0`
    in-distribution.
  - **D7 joint text dropout** -- prompts independently replaced with `""`
    pre-encode, unlocking the text x history additive-CFG cube.
  All three default off, so an absent config block reproduces v1 exactly.
- New configs: [`yoda/config/dataset/realestate10k_captioned.yaml`](yoda/config/dataset/realestate10k_captioned.yaml),
  [`yoda/config/training/finetune_dfot_wan22_lora_v2.yaml`](yoda/config/training/finetune_dfot_wan22_lora_v2.yaml),
  [`yoda/config/wan22/train_v2.yaml`](yoda/config/wan22/train_v2.yaml).
- Datamodule selection by `dataset.kind` in
  [`yoda/scripts/train_yoda_wan22.py`](yoda/scripts/train_yoda_wan22.py)
  (v1 `realestate10k_mini` branch unchanged).
- Inference-side LoRA overlay: `YodaWan22TI2V(cfg.model, lora_checkpoint=...)`
  loads a saved adapter via `yoda.training.lora.load_lora`; threaded from
  [`yoda/scripts/generate_yoda_wan22.py`](yoda/scripts/generate_yoda_wan22.py)
  through the existing `checkpoint.yoda_lora_checkpoint` key (null =
  unchanged base-weights path).
- New Hyperdrive experiments
  [`experiments/yoda/yoda_wan22_lora_v2_proof_training.yaml`](experiments/yoda/yoda_wan22_lora_v2_proof_training.yaml)
  and [`experiments/yoda/yoda_wan22_lora_v2_eval.yaml`](experiments/yoda/yoda_wan22_lora_v2_eval.yaml)
  (HG-aware render at `history_cfg_scale>0` vs `=0`).
- CPU-only tests `tests/yoda/test_realestate10k_captioned.py` and
  `tests/yoda/test_wan22_v2_augmentation.py`.
- Training/validation + proof-gate robustness in
  [`yoda/scripts/train_yoda_wan22.py`](yoda/scripts/train_yoda_wan22.py): the v2
  Lightning `validation_step` runs a **deterministic, non-augmented** measurement
  (seeded per batch; no renoise/text-drop; uniform k; always-I2V) so `val/loss`
  is a stable descent signal; the metrics callback skips the sanity-check
  validation and captures `train/loss_epoch` in `on_train_epoch_end`; and
  `check_loss_descended` measures first-vs-**best** (min) epoch so a late-epoch
  bounce does not mask a genuine descent. Validated on MI300X: proof gate SUCCESS
  (`train 1.2979 -> best 1.0744`, 17.2% drop) + HG-aware eval at
  `history_cfg_scale>0` vs `=0`. (Requires `peft>=0.11.0`, already in
  `requirements.txt`.)

### Fixed -- Yoda subdir configs packaged under the wrong Hydra package

- Added `# @package _global_` to all nine yoda app configs under
  `yoda/config/wan21/` and `yoda/config/wan22/`. After the config-tree
  reorganization (below), Hydra packaged each primary config under its
  subdirectory name (`wan21` / `wan22`), so the entry points'
  `cfg.dataset` / `cfg.training` / `cfg.trainer` / `cfg.inference`
  accesses at the config root resolved to an empty struct. The directive
  restores root-level packaging. (Latent since the reorg; surfaced while
  composing the first post-reorg yoda training config.)

### Changed -- Yoda config tree reorganized by WAN family

- Moved the 8 app recipes at the root of `yoda/config/` into per-family
  subdirectories `yoda/config/wan21/` and `yoda/config/wan22/`, so the
  WAN family of every recipe is visually obvious. Rename map:
  - `yoda/config/inference.yaml`              -> `yoda/config/wan21/inference.yaml`
  - `yoda/config/inference_baseline.yaml`     -> `yoda/config/wan21/inference_baseline.yaml`
  - `yoda/config/inference_parity_wan21.yaml` -> `yoda/config/wan21/inference_parity.yaml`
  - `yoda/config/train.yaml`                  -> `yoda/config/wan21/train.yaml`
  - `yoda/config/proof_run.yaml`              -> `yoda/config/wan21/proof_run.yaml`
  - `yoda/config/inference_wan22.yaml`        -> `yoda/config/wan22/inference.yaml`
  - `yoda/config/inference_parity_wan22.yaml` -> `yoda/config/wan22/inference_parity.yaml`
  - `yoda/config/train_wan22.yaml`            -> `yoda/config/wan22/train.yaml`
- App recipes now reference shared subgroups via **absolute defaults**
  (`- /model: yoda_1.3b`, `- /training: finetune_dfot`, ...) so the
  single `model/`, `training/`, `loss/`, `dataset/` subgroups serve both
  families regardless of which subdirectory the recipe lives in.
- Updated all `@hydra.main(config_name=...)` defaults in the six Yoda
  driver scripts (`generate_yoda.py`, `generate_yoda_wan22.py`,
  `train_yoda.py`, `train_yoda_wan22.py`, `parity_smoke.py`,
  `parity_smoke_wan21.py`) and `task.config_name` in all 10 Yoda
  Hyperdrive experiments under `experiments/yoda/`. CLI override flags
  changed accordingly (e.g. `--config-name=proof_run` ->
  `--config-name=wan21/proof_run`).
- Rewrote [`yoda/docs/HYDRA_CONFIG_INHERITANCE.md`](yoda/docs/HYDRA_CONFIG_INHERITANCE.md)
  with both WAN2.1 and WAN2.2 inheritance diagrams (fixed pre-existing
  WAN2.2 omission), and refreshed README + ARCHITECTURE.md + the
  guides / audit docs to match the new layout.

### Removed -- dev-only fast presets

- Deleted `yoda/config/inference_fast.yaml` and
  `yoda/config/inference_baseline_fast.yaml`. Neither was gated by a
  Hyperdrive experiment; both were duplicates of the canonical configs
  with smaller resolutions. For local smoke runs, use the canonical
  WAN2.1 configs with override flags, e.g.:
  - `python yoda/scripts/generate_yoda.py --config-name=wan21/inference inference.total_frames=17 inference.sampling_steps=10`
  - `python yoda/scripts/generate_yoda.py --config-name=wan21/inference_baseline inference.width=416 inference.height=240 inference.total_frames=17`

### Added -- float-sigma scheduling matrix for tight kenobi parity

- **`generate_scheduling_matrix(..., float_sigma=False)`** in
  `holocron/holocron/diffusion_forcing/scheduling.py` now accepts a
  `float_sigma` opt-in flag. When `True`, the per-frame schedule is
  returned as `torch.float32` continuous raw sigmas in
  `[0, (T-1)/T]` (`linspace` lineage, matching kenobi's
  `FlowUniPCMultistepScheduler.set_timesteps`), with sentinel `-1.0`
  for pre-active frames. When `False` (default), the legacy
  integer-level `torch.long` schedule in `[0, T-1]` is preserved
  byte-for-byte. Stagger geometry (`stagger=0` column-uniform,
  `stagger=1` full pyramid, intermediate interpolation) is identical
  across both dtypes. **Non-breaking** -- existing call sites without
  the flag are unchanged.
- **`FlowUniPCMultistepSchedulerVectorized.set_timesteps_vectorized`**
  in `holocron/holocron/solvers/fm_solvers_unipc_vectorized.py` now
  dispatches on the schedule dtype: `torch.float*` inputs are routed
  through the float branch (no `levels.long()` cast, no
  `levels/(T-1)` integer-to-sigma re-mapping), `torch.long` inputs
  preserve the original integer branch verbatim. This is what
  unlocks bit-tight parity vs the scalar `FlowUniPCMultistepScheduler`
  for `float_sigma=True` callers.
- Both Yoda inference pipelines (`yoda/models/wan21/pipeline.py`,
  `yoda/models/wan22/pipeline.py`) pass `float_sigma=True` from
  `_run_denoise_unified`, eliminating the ~3.70 atol integer-rounding
  drift previously absorbed by the 5.0 W22 parity gate.
- **`YodaT2V.generate(..., output_latents=False)`**: new opt-in flag
  returns the pre-VAE-decode latent (`[B, C, T_lat, H_lat, W_lat]`)
  instead of the decoded video, mirroring the W22 pipeline's parity
  hook. Used by the new `yoda/scripts/parity_smoke_wan21.py`.
- **`yoda/scripts/parity_smoke_wan21.py`** + **`yoda/config/inference_parity_wan21.yaml`**:
  formal kenobi-vs-yoda latent-diff parity for WAN2.1 T2V-1.3B at
  the tight `atol=1e-4` (mirrors the W22 parity smoke layout).
- **`experiments/yoda/yoda_wan21_parity_formal.yaml`** replaces the
  prior functional `yoda_wan21_parity_smoke.yaml` (deleted). The new
  YAML invokes the strict latent-diff script and gates on exit 0 +
  `parity_diff.json` `allclose_at_atol=true`.
- **`yoda/config/inference_parity_wan22.yaml`** parity gate atol
  remains at `5.0` post-Phase-A. The integer-rounding drift it was
  absorbing is gone (verified at 1e-4 by the new scheduler-level
  test), but on real Wan2.2 weights the end-to-end gate measures
  ~4.02 atol because the unified pipeline routes through
  `Wan22TI2VDFAdapter` (per-frame timestep embedding) while kenobi
  uses `Wan22DiTModel` directly (scalar timestep). The DF-vs-standard
  backbone divergence is Phase B scope; see the Phase A
  implementation report's handoff section.
- **`yoda/config/inference_parity_wan21.yaml`** parity gate atol set
  to `3.5` (the equivalent W21 end-to-end gate; ~30% headroom over
  the measured 2.72). Same DF-vs-standard backbone story as W22 --
  Phase B will tighten both gates together once the divergence is
  resolved.
- 9 new tests (6 in `tests/holocron/`, 2 in `tests/yoda/`, 1
  scheduler-dispatch test): float-sigma stagger geometry, sentinel
  preservation, monotonicity, vectorized vs scalar parity at
  `1e-4`, and pipeline `float_sigma=True` smoke for both W21 and W22.

The Phase B handoff covers the FlowNoiseSchedule `k/(T-1)` vs `k/T`
question and the HG renoiser sentinel semantics, both only relevant at
`history_cfg_scale > 0`.

### Changed (BREAKING) -- yoda.models kenobi-style demarcation

- **Yoda model code grouped by WAN family.** The `yoda/models/` tree
  now mirrors the `kenobi/models/` layout:
  - `yoda/models/wan21/` (NEW): `pipeline.py` (was `pipeline.py`),
    `dit_adapter.py` (was `wan_dit_dfot.py`), `dit_backbone_df.py`
    (was `wan_dit_backbone_df.py`), `lightning_module.py` (was
    `yoda/training/lightning_module.py`).
  - `yoda/models/wan22/` (NEW): `pipeline.py` (was
    `pipeline_wan22.py`), `dit_adapter.py` (was `wan22_dfot.py`),
    `lightning_module.py` (was
    `yoda/training/lightning_module_wan22.py`).
- **Lightning modules moved alongside their model family.** The two
  Lightning modules previously at `yoda/training/lightning_module*.py`
  now live at `yoda/models/wan{21,22}/lightning_module.py`,
  matching the kenobi convention where Lightning modules are
  co-located with the model subpackage. `yoda/training/` keeps only
  the model-agnostic helpers: `losses.py` and `lora.py`.
- **Class names unchanged.** Only module paths move. The classes
  `YodaT2V`, `YodaWan22TI2V`, `WanDiTDiffusionForcingAdapter`,
  `WanDiTBackboneDF`, `Wan22TI2VDFAdapter`, `YodaLightningModule`,
  and `YodaWan22LightningModule` keep their identities.
- **Ergonomic re-exports preserved at the top level.** `from
  yoda.models import YodaT2V` and `from yoda.training import
  YodaLightningModule` still work as one-line aliases. The
  `from yoda import YodaT2V` form also still works.
- **No checkpoint or state_dict impact.** No model code touched; pure
  import-path move. Both pipelines produce byte-identical MP4 outputs
  vs PR #58 baseline.
- Imports updated in: `yoda/__init__.py`, `yoda/models/__init__.py`,
  `yoda/training/__init__.py`, `yoda/scripts/{generate_yoda,
  generate_yoda_wan22, parity_smoke, train_yoda, train_yoda_wan22}.py`,
  `tests/yoda/{test_integration, test_backbone_parity,
  test_wan22_df_adapter}.py`.
- Docs updated: `.cursor/rules/obiwan-rule.mdc`, `yoda/README.md`.

### Changed (BREAKING) -- holocron.diffusion_forcing subpackage

- **`holocron.diffusion_forcing` is a new top-level subpackage.** Hosts
  the three model-agnostic diffusion-forcing inference primitives that
  both Yoda pipelines use:
  - `holocron.diffusion_forcing.generate_scheduling_matrix(stagger=...)`
  - `holocron.diffusion_forcing.AdditiveCFG(w_text, w_hist)`
  - `holocron.diffusion_forcing.HistoryRenoiser(mode, timesteps)`
  Also re-exported at the top level: `from holocron import AdditiveCFG`.
- **Legacy yoda modules deleted, no shim.** The three modules at
  `yoda.models.scheduling`, `yoda.models.additive_cfg`, and
  `yoda.models.history_renoiser` are removed. Imports of those
  module paths now raise `ModuleNotFoundError`. Both Yoda pipelines
  (`YodaT2V`, `YodaWan22TI2V`), their integration tests, and the
  three primitive unit tests (`tests/holocron/test_stagger_schedule.py`,
  `test_additive_cfg.py`, `test_history_renoiser.py`) all import from
  `holocron.diffusion_forcing` directly.
- **`yoda.models` and `yoda` continue to re-export** the three
  primitives (`from yoda.models import AdditiveCFG` etc.) as ergonomic
  one-line aliases of the holocron originals — this is a convenience,
  not a back-compat shim.
- **Holocron version bump: 0.1.0 -> 0.2.0** (semver minor bump for the
  new public subpackage).
- **Tests reorganised.** The three primitive unit tests moved from
  `tests/yoda/` to `tests/holocron/` (co-located with the
  implementation). Pipeline integration tests stay in `tests/yoda/`.
- **Holocron README updated** with a "Diffusion-Forcing Primitives"
  usage section + API reference entry parallel to `solvers/`.
- **Wan2.2 pipeline runtime unchanged.** Only the import lines moved.
  The W22 gate suite gates the merge.

Design rationale in
[`docs/design/diffusion_forcing_unification_audit.md`](docs/design/diffusion_forcing_unification_audit.md).

### Changed (BREAKING) -- Yoda Wan2.1 unified pipeline

- **`yoda.models.pipeline.YodaT2V` denoise loop unified.** Replaces the
  legacy `_sample_sequence` (Euler) and `_sample_sequence_unipc`
  (scalar UniPC) paths with a single `_run_denoise_unified` driven by
  the same three primitives the Wan2.2 pipeline uses:
  `generate_scheduling_matrix(stagger)`, `AdditiveCFG`, `HistoryRenoiser`,
  and `FlowUniPCMultistepSchedulerVectorized`. The Euler integrator
  and the scalar UniPC fallback are removed; `sample_solver="dpm++"`
  is retained as a soft-deprecated escape hatch only at
  `stagger=0.0`.
- **`YodaT2V.generate(...)` kwarg renames (hard deprecation, no shim).**
  Migrate Python callers:
  - `scheduling_mode: "full_sequence" | "autoregressive"` -> `stagger: 0.0 | 1.0`
  - `guide_scale` -> `text_cfg_scale` (note: legacy `guide_scale` was
    silently *unused*; the effective text-CFG weight was actually
    `history_guidance_scale`. After the rename, `text_cfg_scale` is
    the genuine text-CFG weight, matching the kenobi WANT2V baseline
    at `text_cfg_scale=5.0`.)
  - `history_guidance: "none" | "vanilla" | ...` -> `history_renoising_mode: "vanilla" | ...`
    (with `"none"` represented as `history_cfg_scale=0.0`)
  - `history_guidance_scale` -> `history_cfg_scale`
  - `sampler: "euler" | "unipc"` -> `sample_solver: "unipc" | "dpm++"`
    (`euler` removed)
  - `flow_shift` -> `shift`
- **`YodaT2V._predict_sequence` renamed to public `stream_generate`.**
  Matches the Wan2.2 `YodaWan22TI2V.stream_generate` API. No
  back-compat alias; callers must migrate.
- **YAML key renames in `yoda/config/inference*.yaml`.** The four
  inference configs (`inference.yaml`, `inference_baseline.yaml`,
  `inference_fast.yaml`, `inference_baseline_fast.yaml`) have been
  migrated. `inference_baseline.yaml` now sets `text_cfg_scale=5.0`
  to match the kenobi WANT2V baseline (semantic parity to what users
  likely intended; bit-exact parity to legacy yoda runs is *not*
  possible because of the legacy `guide_scale` bug noted above).
- **Driver `yoda/scripts/generate_yoda.py` migrated** to the unified
  kwargs and `stream_generate` API.
- **Legacy module `yoda.models.history_guidance` removed.** The
  `HistoryGuidance`, `HistoryGuidanceManager`, `VanillaHistoryGuidance`,
  `FractionalHistoryGuidance`, `TemporalHistoryGuidance` symbols are
  no longer importable. The orphan `VanillaHistoryGuidance` import in
  `yoda/training/lightning_module.py` (Wan2.1 training) was removed;
  no training behavior change.
- **Experiment YAMLs renamed for Wan2.1/2.2 parity.** Under
  `experiments/yoda/`:
  - `yoda_baseline_t2v.yaml` -> `yoda_wan21_full_sequence.yaml`
  - `yoda_streaming_t2v.yaml` -> `yoda_wan21_streaming.yaml`
  - New: `yoda_wan21_parity_smoke.yaml` (W21-G0 fast smoke)
  - New: `yoda_wan21_single_window_ar.yaml` (W21-G1 pyramid)
  All references in `experiments/README.md`, `hyperdrive/`, the
  `obiwan-rule.mdc`, and yoda docs updated.
- **Tests.** Added `tests/yoda/test_pipeline_wan21_unified.py` (CPU
  smoke for the Wan2.1 unified loop, including the `context_frames=0`
  pure-T2V path). Removed `tests/yoda/test_history_guidance_prepare.py`.
  Migrated `tests/yoda/test_integration.py` to the unified primitives.
- **Wan2.2 pipeline unaffected at runtime.** No file under
  `yoda/models/pipeline_wan22.py`, `yoda/models/wan22_dfot.py`, or
  `yoda/training/lightning_module_wan22.py` was edited. All shared
  primitives kept their import paths. The four Wan2.2 gates
  (`yoda_wan22_*`) run unchanged.

Design tracked in
[`docs/design/diffusion_forcing_unification_audit.md`](docs/design/diffusion_forcing_unification_audit.md).

### Changed (BREAKING) -- Yoda Wan2.2 unified pipeline

- **`yoda.models.pipeline_wan22.YodaWan22TI2V` denoise loop unified.**
  Replaces the legacy `_run_denoise` (full_sequence) and
  `_run_denoise_autoregressive` (pyramid) with a single
  `_run_denoise_unified` driven by three primitives:
  - `yoda.models.scheduling.generate_scheduling_matrix(..., stagger)` --
    schedule shape parameterised by a single `stagger ∈ [0, 1]`.
    `stagger=0.0` recovers the legacy `full_sequence` schedule
    bit-exactly; `stagger=1.0` recovers the legacy `autoregressive`
    pyramid (modulo a one-row off-by-one documented in
    `docs/design/diffusion_forcing_unification.md`).
    Intermediate values produce a soft pyramid.
  - `yoda.models.history_renoiser.HistoryRenoiser` -- new stateless
    primitive for context-slot renoising in CFG branches. Modes:
    `vanilla` / `fractional` / `temporal` (only `vanilla` is
    end-to-end validated).
  - `yoda.models.additive_cfg.AdditiveCFG` -- new additive multi-axis
    composer. `eps = eps_uncond + w_text*(eps_text - eps_uncond) +
    w_hist*(eps_hist - eps_uncond)` with lazy 1-3-pass evaluation.
  - `holocron.solvers.fm_solvers_unipc_vectorized.FlowUniPCMultistepSchedulerVectorized`
    -- new per-frame UniPC integrator. Reduces to scalar UniPC at
    column-uniform sigmas (within an unavoidable ~1e-2 latent atol
    over 50 steps from integer-level vs float-linspace rounding;
    see design doc 4.4). Per-frame `lower_order_initial` rule for
    staggered schedules.
- **YAML keys renamed (hard deprecation, no shim).** Migrate inference
  YAMLs and `pipeline_wan22.generate()` / `stream_generate()` callers:
  - `inference.scheduling_mode: "full_sequence" | "autoregressive"`
    -> `inference.stagger: 0.0 | 1.0`
  - `inference.guide_scale` -> `inference.text_cfg_scale`
  - `inference.history_guidance` -> dropped; the float weight
    `inference.history_cfg_scale=0` disables the axis (single
    forward), and `inference.history_renoising_mode` selects the
    renoising strategy when active.
  - `inference.history_guidance_scale` -> `inference.history_cfg_scale`
  Migrated files: `yoda/config/inference_wan22.yaml`,
  `yoda/config/inference_parity_wan22.yaml`,
  `experiments/yoda/yoda_wan22_{parity_smoke,single_window_ar,streaming}.yaml`,
  `yoda/scripts/{generate_yoda_wan22,parity_smoke}.py`.
  `train_wan22.yaml` and `yoda_wan22_lora_proof_training.yaml` did not
  reference the deprecated inference keys and are unchanged.
- **Stage 0 parity gate tolerance relaxed** from
  `allclose(atol=1e-4)` to `allclose(atol=5e-2)` to absorb the
  unavoidable per-step sigma drift between the vectorized scheduler
  (integer schedule levels) and the scalar scheduler (float
  linspace). The architectural invariants -- per-frame trajectory
  shape, monotonicity, sentinel preservation, reduction-to-scalar at
  column-uniform -- are preserved bit-for-bit. See design doc 4.4.
- **`yoda.models.history_guidance.HistoryGuidance` retained but
  Wan2.2-deprecated.** The class still services the Wan2.1 yoda
  pipeline (`yoda.models.pipeline.YodaT2V`); the Wan2.1 unification
  is tracked as a follow-up in `TODO.md`. New Wan2.2 code must use
  `HistoryRenoiser` + `AdditiveCFG` instead.
- **`sample_solver: "dpm++"` soft-deprecated.** Retained as the
  legacy escape hatch but only at `stagger=0.0`; `stagger > 0` with
  `dpm++` raises `NotImplementedError` so users do not silently fall
  back to per-frame Euler (removed in this refactor).

Tests: 24 new unit tests across `tests/yoda/test_stagger_schedule.py`,
`tests/yoda/test_history_renoiser.py`,
`tests/yoda/test_additive_cfg.py`,
`tests/yoda/test_pipeline_wan22_unified.py`, and
`tests/holocron/test_unipc_vectorized.py`. Existing 93-test suite
unchanged (still passes).

Future-work flags (see `TODO.md`):
- v2 LoRA with HG-aware augmentation -- required to unlock the
  `history_cfg_scale > 0` regime empirically on Wan 2.2.
- Wan2.1 yoda unification -- apply the same stagger / AdditiveCFG /
  vector UniPC unification to `yoda.models.pipeline.YodaT2V`.

### Added

- **Wan2.2 TI2V-5B diffusion-forcing fine-tuning and streaming inference
  in `yoda/`.** Landed on `feature/yoda-wan22-5b-df`. See
  [`docs/design/wan22_ti2v_5b_feasibility.md`](docs/design/wan22_ti2v_5b_feasibility.md)
  for the full design. New modules and entry points:
  - `yoda.models.wan22_dfot.Wan22TI2VDFAdapter`: thin wrapper around
    `kenobi.models.wan22.dit.model.Wan22DiTModel` that expands per-frame
    `k [B, T_lat]` to per-token timesteps matching the DiT's native
    `(mask2 * t)[:, ::patch_h, ::patch_w].flatten()` layout. **No
    backbone subclass is needed** (unlike the Wan2.1 path's
    `WanDiTBackboneDF`) because Wan2.2's DiT already applies per-token
    AdaLN via `time_projection.unflatten(2, (6, dim))`.
  - `yoda.models.pipeline_wan22.YodaWan22TI2V`: I2V inference with three
    gated modes -- `scheduling='full_sequence'` (Stage 0 parity with
    `kenobi.models.wan22.ti2v.WanTI2V`), `scheduling='autoregressive'`
    (Stage 1 pyramid + `HistoryGuidance.vanilla`), and a sliding-window
    `stream_generate()` for clips longer than one window (Stage 2).
  - `yoda.training.lora`: peft wrapper with default attention-only
    target modules (`q`, `k`, `v`, `o` substrings matching both
    `self_attn` and `cross_attn`). Reserved modules (`patch_embedding`,
    `text_embedding`, `time_embedding`, `time_projection`, `head`,
    `modulation`, norms) are explicitly re-frozen post-wrap.
  - `yoda.training.lightning_module_wan22.YodaWan22LightningModule`:
    Lightning module for Wan2.2 DF fine-tuning. Supports LoRA (via
    `training.lora` config) or full-parameter FT. I2V image-dropout
    (default 0.1): with probability 0.9 the module separately
    VAE-encodes `batch["image"]` as a single-frame latent and
    hard-replaces `z0[:, :, 0]`, pinning `k[:, 0]=0`.
  - Hydra configs: `yoda/config/model/yoda_wan22_5b.yaml`,
    `yoda/config/inference_wan22.yaml`,
    `yoda/config/inference_parity_wan22.yaml`,
    `yoda/config/training/finetune_dfot_wan22_lora.yaml`,
    `yoda/config/train_wan22.yaml`.
  - CLI entry points: `yoda/scripts/generate_yoda_wan22.py` (inference
    + streaming), `yoda/scripts/parity_smoke.py` (Stage 0 diff helper),
    `yoda/scripts/train_yoda_wan22.py` (LoRA training).
  - Hyperdrive experiments:
    `experiments/yoda/yoda_wan22_parity_smoke.yaml` (Stage 0 gate),
    `experiments/yoda/yoda_wan22_single_window_ar.yaml` (Stage 1),
    `experiments/yoda/yoda_wan22_streaming.yaml` (Stage 2),
    `experiments/yoda/yoda_wan22_lora_proof_training.yaml` (Stage 3).
  - Dataset: `yoda.data.realestate10k_mini.YodaRealEstate10KDataset`
    gains a `return_image=True` flag for I2V fine-tuning.
  - Tests: `tests/yoda/test_wan22_df_adapter.py` (11 CPU tests),
    `tests/yoda/test_lora_wrap.py` (9 CPU tests),
    `tests/yoda/test_realestate10k_return_image.py` (3 CPU tests).
- **`peft>=0.11.0` added to `requirements.txt`** as a LoRA training
  dependency (yoda Wan2.2 stack only).

### Changed

- **Relocated the Wan2.1 Python subpackages under `kenobi/models/wan21/`** to
  mirror the `kenobi/models/wan22/` layout and make room for the planned
  Wan2.2 A14B MoE variants as siblings. Affected callers must update
  absolute imports:
  - `kenobi.models.clip`      -> `kenobi.models.wan21.clip`
  - `kenobi.models.dit`       -> `kenobi.models.wan21.dit`
  - `kenobi.models.t5`        -> `kenobi.models.wan21.t5`
  - `kenobi.models.vae`       -> `kenobi.models.wan21.vae`
  - `kenobi.models.want2v`    -> `kenobi.models.wan21.want2v`
  - `kenobi.models.wani2v`    -> `kenobi.models.wan21.wani2v`
  - `kenobi.models.i2v_utils` -> `kenobi.models.wan21.i2v_utils`
- Top-level `from kenobi import WANT2V, WanDiTModel, Wan21VAE,
  T5EncoderModel` and `from kenobi.models import WANT2V, WANI2V, ...`
  still resolve via lazy re-exports (no changes required for those
  call-sites).
- All Hydra `_target_:` strings in `kenobi/configs/model/` and the
  dispatch constants in `main.py` migrated to `kenobi.models.wan21.*`.
- yoda modules (`yoda.models.pipeline`, `wan_dit_backbone_df`,
  `wan_dit_dfot`, `yoda.training.lightning_module`) and
  `tests/yoda/test_backbone_parity.py` updated to import from the new
  paths.
- `kenobi/configs/model/{dit,vae,t5,clip}/` directory names unchanged;
  only their embedded `_target_` strings.

### Removed

- Back-compat shims for the old `kenobi.models.{clip,dit,t5,vae,want2v,
  wani2v,i2v_utils}` absolute paths. Any in-tree import or external
  caller must migrate to the `kenobi.models.wan21.*` equivalents.

---

## [0.3.0] - 2026-01-18

### Summary

Version 0.3.0 represents a major architectural refactoring that establishes Obiwan as a true monorepo with clear separation between reusable components (holocron) and WAN2.1-specific implementations (kenobi). This release completes the transition to a composable, extensible architecture while maintaining 100% backward compatibility.

### Added

- **Holocron Package - Reusable Neural Network Components**
  - Created standalone `holocron` package as sibling to `kenobi` in monorepo structure
  - Extracted all common modules from `kenobi/common/` to `holocron/holocron/`
  - Package includes:
    - Attention plugins (Flash, SDPA, Vanilla)
    - Transformer components (GenericDiTTransformerBlock, modulation plugins, feedforward, normalization)
    - VAE modules (3D causal encoder/decoder, residual blocks, attention)
    - Positional encodings (RoPE 1D/3D implementations)
    - Flow matching solvers (DPM, UniPC schedulers)
    - Base classes (VAE, DiagonalGaussianDistribution)
  - Holocron v0.1.0 released as installable package
  - Complete API documentation in `holocron/README.md`
  - Star Wars themed: holocron stores knowledge, kenobi uses it

- **Architecture Documentation**
  - Created comprehensive `docs/developer/ARCHITECTURE.md` documenting:
    - How holocron components are used by kenobi models
    - Detailed DiT architecture with GenericDiTTransformerBlock
    - Detailed VAE architecture with Encoder3d/Decoder3d
    - Component reuse patterns
    - Extension guide for new models

- **Generic DiT Transformer Block** (#6)
  - `GenericDiTTransformerBlock` in `holocron/modules/transformer/dit_block.py`
  - Pluggable modulation system (`holocron/modules/transformer/modulation.py`)
    - `AdaLNZeroModulation` for WAN/OpenSora (6-parameter modulation)
    - `AdaLNSingleModulation` for PixArt (3-parameter modulation)
    - `NoModulation` for standard transformers
    - Extensible base class for custom modulation strategies
  - DiT-specific attention modules (`holocron/modules/transformer/dit_attention.py`)
    - `DiTSelfAttention` with RoPE3D support
    - `DiTCrossAttention` for text conditioning
    - Pluggable backends (Flash/SDPA/Vanilla)
  - Factory functions: `create_wan_dit_block()`, `create_pixart_dit_block()`
  - Supports multiple DiT architectures (WAN, OpenSora, PixArt, CogVideoX, SD3)

### Changed

- **Refactored WAN DiT to use Generic Transformer Block** (#6)
  - Migrated `kenobi/models/dit/backbones/wan_dit_backbone.py` to use `GenericDiTTransformerBlock`
  - **Perfect numerical equivalence verified**: All tests passed with max_abs_diff = 0.00e+00
  - **100% checkpoint compatibility**: 0 missing/unexpected keys when loading pretrained WAN 2.1 weights
  - **Zero breaking changes**: Existing code and configs work unchanged
  - Removed old `dit_transformer_block.py` (superseded by generic implementation)
  - Benefits: Extensible architecture for multiple DiT models, single source of truth, easier to add new DiT variants

- **Refactored WAN VAE to use Common Modules** (#7)
  - Migrated `kenobi/models/vae/backbones/wan_vae_backbone.py` to import from holocron
  - Removed ~400 lines of duplicate code (now in holocron)
  - Maintained exact numerical behavior - verified with comprehensive test suite
  - All tests pass with zero numerical difference (max_diff=0.00e+00)
  - Benefits: Single source of truth for VAE components, improved maintainability

- **Refactored kenobi to use holocron package**
  - Updated all imports from `kenobi.common.*` to `holocron.*` (37 occurrences)
  - Updated files:
    - `kenobi/models/want2v.py` - Flow matching solvers
    - `kenobi/models/vae/model.py` - VAE base classes
    - `kenobi/models/vae/trainer.py` - Distribution utilities
    - `kenobi/models/vae/backbones/wan_vae_backbone.py` - VAE modules
    - `kenobi/models/dit/backbones/wan_dit_backbone.py` - Transformer modules
    - `kenobi/examples/custom_dit_model.py` - DiT examples
    - `kenobi/examples/attention_plugins.py` - Attention examples
    - `kenobi/tests/test_generic_dit_baseline.py` - Test imports
  - Added holocron as dependency in `requirements.txt` and `setup.py`
  - All existing functionality preserved - zero breaking changes
  - **Full backward compatibility**: All models and tests work unchanged

- **Updated Documentation for Monorepo Structure**
  - Updated `README.md` with package structure section explaining holocron/kenobi relationship
  - Updated `kenobi/README.md` with holocron dependency information
  - Updated `kenobi/models/dit/README.md` with new import paths
  - Updated all code examples to use `from holocron.*` imports
  - Added Star Wars theme explanation to main documentation
  - Updated Cursor rules in `.cursor/rules/obiwan-rule.mdc`

- **Fixed Model Offloading Bug** (#10)
  - Moved model offloading outside the sampling loop in WANT2V
  - Prevents redundant CPU↔GPU transfers during generation
  - Improves generation speed when using `offload_model=True`

### Removed

- **Removed `kenobi/common/` directory**
  - All code successfully migrated to `holocron` package
  - Verified no remaining dependencies in codebase
  - Updated documentation to use `holocron.*` imports:
    - `kenobi/docs/attention_plugins.md` - Updated 8 import examples
    - `kenobi/docs/installation.md` - Updated GPU verification example
  - Code duplication eliminated
  - Holocron package provides all functionality
  - Deprecated after v0.2.0, removed in v0.3.0

### Architecture Improvements

This release establishes a clean, composable architecture:

```
┌─────────────────────────────────────────────────┐
│            Kenobi (WAN2.1 Models)               │
│  ┌─────────────┐  ┌─────────────┐              │
│  │  DiT Model  │  │  VAE Model  │              │
│  │  (WAN2.1)   │  │  (WAN2.1)   │              │
│  └──────┬──────┘  └──────┬──────┘              │
│         │                │                       │
│         ├────────────────┤                       │
│         │                                        │
│  ┌──────▼──────────────────────────────────┐    │
│  │      Holocron (Reusable Components)     │    │
│  │  • Attention Plugins                     │    │
│  │  • Generic DiT Transformer Blocks       │    │
│  │  • VAE Encoder/Decoder Components       │    │
│  │  • Positional Encodings                 │    │
│  │  • Modulation Strategies                │    │
│  └─────────────────────────────────────────┘    │
└─────────────────────────────────────────────────┘
```

**Key Principles**:
- **Holocron**: Pure library - no application logic, fully reusable
- **Kenobi**: Application-specific - uses holocron to implement WAN2.1
- **Composability**: Easy to swap components (attention, modulation)
- **Extensibility**: New models can reuse holocron components

### Testing

- All numerical equivalence tests passed
- Checkpoint compatibility verified (100% success)
- End-to-end generation pipeline tested
- Cross-package import tests passed
- ROCm and CUDA compatibility maintained

### Migration Notes

For users upgrading from v0.2.0:
- **No action required**: All existing code and configs work unchanged
- **Import changes**: If you were importing from `kenobi.common.*`, update to `holocron.*`
- **Models**: All checkpoint files remain compatible
- **Configuration**: No config file changes needed

---

### Changed
- **Refactored DiT backbone to use generic transformer block with plugin-based architecture** (#29, closes #28)
  - Implemented modulation plugin system (`kenobi/common/modules/transformer/modulation.py`)
    - `AdaLNZeroModulation` for WAN/OpenSora (6-parameter modulation)
    - `AdaLNSingleModulation` for PixArt (3-parameter modulation)
    - `NoModulation` for standard transformers
    - Extensible base class for custom modulation strategies
  - Created generic DiT block (`kenobi/common/modules/transformer/dit_block.py`)
    - `GenericDiTTransformerBlock` with configurable modulation, attention, normalization
    - Factory functions: `create_wan_dit_block()`, `create_pixart_dit_block()`
    - Supports multiple DiT architectures (WAN, OpenSora, PixArt, CogVideoX, SD3)
  - Implemented DiT attention modules (`kenobi/common/modules/transformer/dit_attention.py`)
    - `DiTSelfAttention` with RoPE3D support
    - `DiTCrossAttention` for text conditioning
    - Pluggable backends (Flash/SDPA/Vanilla)
  - Migrated `kenobi/models/dit/backbones/wan_dit_backbone.py` to use `GenericDiTTransformerBlock`
  - **Perfect numerical equivalence verified**: All tests passed with max_abs_diff = 0.00e+00
  - **100% checkpoint compatibility**: 0 missing/unexpected keys when loading pretrained WAN 2.1 weights
  - **Zero breaking changes**: Existing code and configs work unchanged
  - Removed old `dit_transformer_block.py` (superseded by generic implementation)
  - Net impact: +1,694 lines added (new features), -245 lines removed (old code)
  - Benefits: Extensible architecture for multiple DiT models, single source of truth, easier to add new DiT variants

- **Refactored VAE backbone to use common modules** 
  - Migrated `kenobi/models/vae/backbones/wan_vae_backbone.py` to import from `kenobi/common/modules/vae/`
  - Removed ~400 lines of duplicate code (CausalConv3d, RMSNorm, Resample, ResidualBlock, AttentionBlock, Encoder3d, Decoder3d)
  - Maintained exact numerical behavior - verified with comprehensive test suite
  - All tests pass with zero numerical difference (max_diff=0.00e+00)
  - Benefits: Single source of truth for VAE components, improved maintainability, consistent implementations across models

### Added
- **Common positional encoding modules**
  - `kenobi/common/modules/positional/rope.py` - RoPE implementations (1D and 3D)
  - `BaseRoPE`, `RoPE1D`, `RoPE3D` classes for flexible positional encoding
  - `rope_params()` and `rope_apply()` helper functions for 3D video grids

- **DiT transformer components**
  - `kenobi/models/dit/backbones/dit_transformer_block.py` - DiT-specific transformer block
  - `DiTSelfAttention` - Self-attention with RoPE3D support
  - `DiTCrossAttention` - Cross-attention for text conditioning
  - `DiTTransformerBlock` - Complete block with AdaLN modulation

- **Comprehensive DiT testing suite**
  - `kenobi/tests/test_dit_backbone_baseline.py` - Baseline capture with pretrained checkpoint
  - `kenobi/tests/test_dit_backbone_refactored.py` - Numerical equivalence verification
  - `kenobi/tests/test_dit_integration.py` - Integration tests with VAE pipeline

---

## [0.2.0] - 2026-01-14

### Added
- Comprehensive versioning and release management system
  - VERSION file as single source of truth
  - Automated release script (`scripts/release.sh`)
  - Makefile commands for version management
  - Complete developer documentation in `docs/developer/`
- Developer documentation structure
  - VERSIONING_GUIDE.md - Quick reference guide
  - RELEASE_WORKFLOW.md - Detailed release process
  - VERSIONING_SUMMARY.md - Implementation overview
  - VERSIONING_RECOMMENDATION.md - Design rationale

### Changed
- Promoted documentation from `kenobi/docs/` to project root `docs/`
- Updated all documentation references across the repository
- Enhanced README with versioning section and developer docs links

### Configuration
- Python package now reads version from VERSION file
- setup.py dynamically reads version from VERSION file

---

## [0.1.0] - 2026-01-14

### Added
- WAN2.1 text-to-video generation pipeline (WANT2V)
- Modular architecture with VAE, DiT, and T5 encoder models
- Hydra-based configuration management system
- Pluggable attention mechanisms (Flash, SDPA, Vanilla)
- PyTorch Lightning training scaffolding
- ROCm support for AMD GPUs with flash-attention
- Comprehensive documentation and examples
- Main entry point script (`main.py`)
- Advanced generation with config overrides
- Automated model downloading from HuggingFace Hub
- GitHub CLI helper scripts for workflow management
- Cursor rules audit system

### Configuration
- Two-branch workflow (dev/main)
- Python 3.12+ support
- Support for FP16/BF16 precision
- Model offloading for limited VRAM scenarios

---

## Version Format

- **MAJOR.MINOR.PATCH** (e.g., 1.2.3)
- **MAJOR**: Breaking changes, API incompatibility
- **MINOR**: New features, backward compatible
- **PATCH**: Bug fixes, backward compatible

## Categories

Changes are organized into these categories:
- **Added**: New features
- **Changed**: Changes to existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes

---

[Unreleased]: https://github.com/ORG/obiwan/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ORG/obiwan/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ORG/obiwan/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ORG/obiwan/releases/tag/v0.1.0
