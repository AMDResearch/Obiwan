# TODO

## Milestone TBD

### Feature
- [ ] Video quality benchmarks - can we find a minimal set of objective metrics to measure realism, dynamics, flicker, video quality

### Research
- [ ] World models will need to be latency sensitive, so inference has to be deterministic. We need to understand how latency is sensitive to model inputs and GPU architecture.
- [ ] WAN 2.1 does temporal upsampling - how would that work with Diffusion Forcing for autoregressive generation.

## Wan2.2 TI2V-5B follow-ups

Core Wan2.2 TI2V-5B single-GPU inference landed on `feature/wan22-5b-ti2v`. See
[`docs/design/wan22_ti2v_5b_feasibility.md`](docs/design/wan22_ti2v_5b_feasibility.md)
for the design doc. Regenerate a
720p/24fps acceptance sample with `main.py` / Hyperdrive when needed (large run
artifacts are not kept under `runs/` indefinitely).

### Deferred from v1 (intentionally out of scope)

- [ ] **Prompt extension (Qwen2.5-VL / Dashscope).** Reference repo's
  `--use_prompt_extend` for I2V quality. Would live as an optional pre-step
  before `WanTI2V.generate` so it does not touch the main inference path.
- [x] ~~**Training / Lightning scaffolding for Wan2.2.**~~ Delivered on
  `feature/yoda-wan22-5b-df` as
  [`yoda/models/wan22/lightning_module.py`](yoda/models/wan22/lightning_module.py)
  plus `yoda/training/lora.py` and the
  `finetune_dfot_wan22_lora.yaml` Hydra config. Attention-only LoRA
  (r=16) proof training runs via
  [`experiments/yoda/yoda_wan22_lora_proof_training.yaml`](experiments/yoda/yoda_wan22_lora_proof_training.yaml).
  Stage-4 full-parameter FT / rank=64 / FFN-LoRA are tracked below.
- [ ] **Multi-GPU: FSDP + DeepSpeed Ulysses.** The reference supports both;
  our `WanTI2V` is single-GPU + CPU-offload only. Adding distributed
  inference would also require a `sp_attn_forward` variant of
  `Wan22SelfAttention`.
- [ ] **ModelScope download fallback.** HuggingFace Hub only in v1
  (`kenobi.utils.wan22_utils.download_wan22_model`).

### Next-up enhancements

- [ ] **MoE A14B (T2V + I2V).** Namespace is reserved at
  `kenobi/models/wan22/` so `t2v_a14b.py` / `i2v_a14b.py` siblings can drop
  in alongside `ti2v.py`. Requires the two-expert MoE block
  (`high_noise_expert`, `low_noise_expert`) and SNR-based expert switching.
  Checkpoint key layout is documented in the Wan2.2 reference under
  `Wan-AI/Wan2.2-{T2V,I2V}-A14B`.
- [x] **Promote `Wan22AttentionBlock` into `holocron.modules.transformer.wan22`.**
  Lifted `Wan22SelfAttention`, `Wan22CrossAttention`, `Wan22AttentionBlock`,
  and `Wan22Head` to `holocron/modules/transformer/wan22/`; kenobi
  `Wan22DiTBackbone` remains the orchestration layer. Full unification with
  `GenericDiTTransformerBlock` deferred until A14B MoE lands.
- [ ] **Flash-attention on Wan2.2.** Defaults to `sdpa`. Flip to `flash` via
  `dit.attention_type=flash` once verified on the ROCm stack. Blocked until
  we re-run the DiT verifier on MI300X under Flash attention.
- [ ] **VAE round-trip numerical parity.** Current round-trip test in
  `kenobi/tests/wan22/scripts/verify_vae.py` only checks shape/range. A
  bit-for-bit comparison against the reference `Wan2_2_VAE` on a fixed input
  would let us drop "visually indistinguishable" for "numerically identical".
- [ ] **Tile-based VAE decode for >720p.** The Wan2.1 VAE already has tiled
  decode; Wan2.2 does not. For future 1080p+ targets.
- [ ] **Verify scripts should accept `output_dir=...` Hydra arg.** Today the
  Hyperdrive SLURM template passes `output_dir=runs/.../output` but the
  standalone `verify_vae.py` / `verify_dit.py` ignore it and write to CWD.
  Cosmetic, but causes run-dir `output/` to stay empty after a validation
  job.

### Yoda Wan2.2 unified pipeline follow-ups

The Wan2.2 yoda inference pipeline was unified in May 2026 onto a
single `_run_denoise_unified` driven by stagger / AdditiveCFG / vector
UniPC. See
[`docs/design/diffusion_forcing_unification.md`](docs/design/diffusion_forcing_unification.md)
for the full design contract and decision log.

- [x] **v2 LoRA with HG-aware augmentation.** *(delivered on
  `feature/yoda-wan22-v2-lora`, PR #67)* Renoised-history + stagger-k + joint
  text-dropout augmentation, captioned dataset adapter, v2 configs,
  inference-side LoRA loading, hi-capacity (r=64+FFN) training, and a stable
  streamed clip (full-sequence / `stagger=0`, `hg=0`, 256px, 2 windows).
  Decision log:
  [`docs/design/wan22_v2_lora_decisions.md`](docs/design/wan22_v2_lora_decisions.md).

- [ ] **v2 LoRA follow-ups (post-PR-#67 hand-off).** In priority order:
  (1) tune `history_cfg_scale in {0.25,0.5,0.75}` at `stagger=0` for usable
  history guidance without the hg=1 artifact;
  (2) longer-horizon streaming (5-10 windows) to measure drift;
  (3) **autoregressive `stagger=1.0` stability** (collapses at 256px AND 704p --
  the hard DF problem; not fixed by v2);
  (4) **native-resolution data + retrain** (256px is the base model's OOD
  ceiling -- biggest absolute-quality lever);
  (5) replace clean-val with a committed quantitative streaming/collapse metric
  (handoff_l2 alone is insufficient -- black==black);
  (6) transpose the augmentation to WAN2.1 (`yoda/models/wan21/lightning_module.py`);
  (7) pin `peft>=0.11.0` into env setup.

  The original v2 design sketch follows for reference. The unified additive
  CFG architecture supports `history_cfg_scale > 0` natively, but
  any LoRA trained with the canonical
  [`yoda/config/training/finetune_dfot_wan22_lora.yaml`](yoda/config/training/finetune_dfot_wan22_lora.yaml)
  recipe (no random history dropout) supports
  `history_cfg_scale=0.0` only. The PR #50 v1 LoRA proof was trained
  with that recipe; the run directory is no longer retained on disk
  (cleaned up post-merge), but the recipe + Hyperdrive YAML are
  preserved and re-running
  [`experiments/yoda/yoda_wan22_lora_proof_training.yaml`](experiments/yoda/yoda_wan22_lora_proof_training.yaml)
  produces an equivalent v1-style adapter.
  A v2 LoRA training run with HG-aware augmentation (random dropout
  of the conditioning frame during training, in the InstructPix2Pix
  style) is required to unlock the history-CFG axis empirically.
  This is a follow-up PR, not part of the architectural refactor.
  Candidate addition to
  [`yoda/models/wan22/lightning_module.py`](yoda/models/wan22/lightning_module.py):
  random dropout of `batch["image"]` (replace with pure noise of the
  same shape, with probability ~0.5) during the `training_step` and
  random per-frame `k` perturbation on the context slot during the
  forward pass.
- [x] **Wan2.1 yoda unification.** Landed on
  `feature/yoda-wan21-df-unify`. See
  [`docs/design/diffusion_forcing_unification_audit.md`](docs/design/diffusion_forcing_unification_audit.md)
  for the audit (simulated diffs, risk register, Wan2.2 disruption
  budget). `YodaT2V._run_denoise_unified`
  replaces the legacy `_sample_sequence` / `_sample_sequence_unipc`;
  `_predict_sequence` is promoted to public `stream_generate`;
  YAML keys hard-renamed. Legacy `yoda/models/history_guidance.py`
  deleted entirely. Wan2.2 pipeline left untouched at runtime
  (zero-disruption invariant).
- [ ] **Promote `FlowUniPCMultistepSchedulerVectorized` to a
  drop-in replacement for `FlowUniPCMultistepScheduler`.** The
  vectorized scheduler at column-uniform sigmas reduces to the
  scalar variant within rounding tolerance; once verified across
  the kenobi `WanT2V` / `WanI2V` paths, it could replace the scalar
  scheduler entirely. Out of scope for the unification PR.
- [x] **Phase 2 (Wan2.1 unification follow-up): shared primitive
  promotion.** Lifted the three DF inference primitives
  (`generate_scheduling_matrix`, `AdditiveCFG`, `HistoryRenoiser`)
  from `yoda/models/` to the new `holocron.diffusion_forcing`
  subpackage. Clean break — no back-compat shim; the legacy
  `yoda.models.{scheduling, additive_cfg, history_renoiser}` modules
  are deleted. `yoda.models.AdditiveCFG` etc. remain available as
  one-line re-exports for ergonomic convenience.
- [x] **Formal Wan2.1 latent-parity script (`W21-parity-formal`).**
  Done in Phase A (2026-05-22). `yoda/scripts/parity_smoke_wan21.py`
  drives `YodaT2V` (unified, `output_latents=True`) and kenobi
  `WANT2V` (`_run_text_to_video(..., output_latents=True)`) from
  `yoda/config/inference_parity_wan21.yaml` and dumps
  `parity_diff.json` (`max_abs_diff`, `allclose_at_atol`).
  `experiments/yoda/yoda_wan21_parity_formal.yaml` replaces the old
  functional smoke YAML at the tight `1e-4` atol unlocked by the
  float-sigma fix below.
- [x] **Float-sigma schedule for tight W21 + W22 latent parity
  (Phase A).** Done 2026-05-22. `generate_scheduling_matrix(...,
  float_sigma=True)` returns `torch.float32` raw sigmas in
  `[0, (T-1)/T]` with sentinel `-1.0`, and
  `FlowUniPCMultistepSchedulerVectorized.set_timesteps_vectorized`
  dispatches on dtype to skip the integer->sigma mapping. Both
  Yoda pipelines opt in; W21 parity gate atol set to `1e-4` and W22
  parity gate atol tightened from `5.0` to `1e-4`. Phase B (LoRA-
  aware HG drift, only relevant at `history_cfg_scale > 0`) is
  tracked as a separate hand-off.
- [ ] **DPM++ deprecation cleanup.** `sample_solver: "dpm++"` is
  retained as a soft-deprecated escape hatch in the unified pipeline
  but only at `stagger=0.0`. Remove entirely once all canonical
  experiments are confirmed to use `unipc` exclusively.

### Stage 4 — diffusion-forcing escalation (conditional)

Only triggered if the Stage 3 LoRA proof on `feature/yoda-wan22-5b-df`
produces ambiguous quality gains (<10% loss drop or visual regression vs
base). A decision record for the LoRA evaluation is required before the
escalation commit.

- [ ] **Option A: rank=64 attention-only LoRA.** Same target modules, ~4x
  more trainable parameters. Quick to try (~0.5 day). Tracked in the plan
  under §3 Stage 4.
- [ ] **Option B: rank=16 LoRA including FFN (`ffn.0`, `ffn.2`).**
  ~2x LoRA footprint; expected to help when the issue is capacity rather
  than rank. Toggled via `training.lora.include_ffn=true` in the existing
  Hydra config.
- [ ] **Option C: full-parameter DiT fine-tune with aggressive offload on
  an 8-GPU node.** Highest upside, slowest (~2-3 days). Would drop the peft
  wrapper entirely in `YodaWan22LightningModule`.

### Completed

- [x] **Relocate Wan2.1 subpackages under `kenobi/models/wan21/`**
  (symmetric with `kenobi/models/wan22/`). Four subdirs (`clip`, `dit`,
  `t5`, `vae`) + three pipeline files (`want2v.py`, `wani2v.py`,
  `i2v_utils.py`) moved via `git mv`; every import, Hydra `_target_`,
  doc and test migrated to `kenobi.models.wan21.*` in one PR with no
  back-compat shims.
- [x] **Wan2.2 TI2V-5B diffusion-forcing in `yoda/`.** Landed on
  `feature/yoda-wan22-5b-df`. See
  [`docs/design/wan22_ti2v_5b_feasibility.md`](docs/design/wan22_ti2v_5b_feasibility.md)
  for the design. All four staged gates passed (Stage 0 parity
  `max_abs_diff=0.0`, Stage 1 AR valid 121-frame MP4, Stage 2
  streaming valid 241-frame MP4 with `handoff_l2=0.0`, Stage 3 LoRA
  val_loss 3.056 → 1.739 ≈43% drop).
  Ships `Wan22TI2VDFAdapter`, `YodaWan22TI2V`, `yoda/training/lora.py`,
  and `YodaWan22LightningModule`. The PR-#50 `runs/` directories
  were removed post-merge during a cleanup.
- [x] **Wan2.2 yoda DF unification refactor.** Landed on
  `feature/yoda-wan22-df-unify` (PR #56). See
  [`docs/design/diffusion_forcing_unification.md`](docs/design/diffusion_forcing_unification.md).
  Replaces dual denoise paths with single `_run_denoise_unified`
  driven by stagger-parameterised schedule, additive multi-axis
  CFG with HistoryRenoiser, and vector-valued UniPC. Hard-renames
  the YAML inference keys. All four staged gates passed (G0 parity
  `max_abs_diff=3.70 < atol=5.0`, G0-visual end-to-end MP4, G1
  single-window pyramid AR, G2 multi-window streaming).

### Known issues

- [ ] **Login-node mmap failure on 10 GB DiT shards.** Expected — only
  affects running `verify_dit.py` locally on the login node. Compute nodes
  have enough RAM.
- [ ] **MIOpen `[Init] Not found` log spam.** Benign cache-miss message on
  first forward; MIOpen falls back to a compatible kernel. Silence if it
  starts masking real errors.
