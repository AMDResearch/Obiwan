"""
PyTorch Lightning module for Wan2.2 TI2V-5B diffusion-forcing fine-tuning.

Parallel implementation to :class:`yoda.models.wan21.lightning_module.YodaLightningModule`
targeting the Wan2.2 stack (Wan22VAE + Wan22DiTModel + shared T5) and
wired through :class:`yoda.models.wan22_dfot.Wan22TI2VDFAdapter`. When a
``training.lora`` block is present in the Hydra config the DiT backbone
is wrapped with peft so only the LoRA factors see gradients (Stage 3 of
the implementation plan).

Training step:

1. VAE-encode the video clip (frozen) -> ``z0 [B, 48, T_lat, H_lat, W_lat]``.
2. T5-encode the prompt (frozen).
3. Sample per-frame ``k [B, T_lat]`` uniformly in ``[0, timesteps-1]``.
4. I2V conditioning (probability ``1 - image_dropout_prob``):
   separately VAE-encode ``batch["image"]`` as a single-frame clip and
   hard-replace ``z0[:, :, 0]`` with that latent, then pin ``k[:, 0] = 0``.
   With probability ``image_dropout_prob`` skip the replace (T2V mode).
5. q_sample -> ``z_noisy``.
6. Adapter forward -> predicted velocity.
7. ``DiffusionLoss(min_snr)`` on ``v = noise - z0``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from kenobi.models.wan21.t5 import T5EncoderModel
from kenobi.models.wan22.dit.model import Wan22DiTModel
from kenobi.models.wan22.vae.model import Wan22VAE
from kenobi.utils.wan22_utils import download_wan22_model, verify_wan22_model

from holocron.diffusion_forcing import HistoryRenoiser, generate_scheduling_matrix

from yoda.models.diffusion import ForwardDiffusion
from yoda.models.wan22.dit_adapter import Wan22TI2VDFAdapter
from yoda.training.losses import DiffusionLoss
from yoda.training.lora import (
    describe_trainable_params,
    wrap_backbone_with_lora,
)

logger = logging.getLogger(__name__)


class YodaWan22LightningModule(pl.LightningModule):
    """LoRA-friendly Lightning module for Wan2.2 TI2V-5B diffusion-forcing fine-tune."""

    def __init__(self, config: Union[Dict[str, Any], DictConfig]):
        super().__init__()
        self.config = (
            OmegaConf.to_container(config, resolve=True)
            if isinstance(config, DictConfig) else config
        )
        self.save_hyperparameters(self.config)

        # Resolve checkpoint directory (download on demand).
        model_id = self.config["model"]["model_id"]
        checkpoint_dir = self.config["model"].get("checkpoint_dir")
        if checkpoint_dir is None or not verify_wan22_model(checkpoint_dir):
            logger.info("Downloading Wan2.2 model: %s", model_id)
            checkpoint_dir = download_wan22_model(model_id)
        else:
            checkpoint_dir = Path(checkpoint_dir)

        # Retain a DictConfig view for kenobi's from_config helpers.
        self._cfg = (
            config if isinstance(config, DictConfig)
            else OmegaConf.create(config)
        )

        # VAE: frozen, kenobi from_config.
        logger.info("Loading Wan2.2 VAE...")
        vae_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.vae),
            OmegaConf.create({"checkpoint_dir": str(checkpoint_dir)}),
        )
        self.vae = Wan22VAE.from_config(vae_cfg)
        self.vae.eval().requires_grad_(False)

        # T5 text encoder: frozen, shared with Wan2.1. Config lives under
        # the 't5' key to match kenobi's Wan2.2 layout (see yoda_wan22_5b.yaml).
        logger.info("Loading T5 text encoder...")
        t5_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.t5),
            OmegaConf.create({"checkpoint_dir": str(checkpoint_dir)}),
        )
        self.text_encoder = T5EncoderModel.from_config(t5_cfg)

        # DiT + DF adapter.
        logger.info("Loading Wan2.2 DiT: %s", model_id)
        dit_cfg = OmegaConf.merge(
            OmegaConf.create(self._cfg.model.dit),
            OmegaConf.create({"checkpoint_dir": str(checkpoint_dir)}),
        )
        dit_model = Wan22DiTModel.from_config(dit_cfg)

        # Optional LoRA wrap. The config layout is training.lora.{r, alpha, ...}.
        lora_cfg = self.config.get("training", {}).get("lora", None)
        if lora_cfg is not None:
            logger.info("Applying LoRA wrapper: %s", lora_cfg)
            # We wrap the backbone (not the full Wan22DiTModel) so peft's
            # target-module substring rule lands precisely on attention
            # linears inside the blocks.
            dit_model.backbone = wrap_backbone_with_lora(
                dit_model.backbone,
                r=int(lora_cfg.get("r", 16)),
                alpha=int(lora_cfg.get("alpha", 32)),
                dropout=float(lora_cfg.get("dropout", 0.0)),
                bias=str(lora_cfg.get("bias", "none")),
                target_modules=lora_cfg.get("target_modules"),
                include_ffn=bool(lora_cfg.get("include_ffn", False)),
            )
            logger.info("Post-LoRA: %s", describe_trainable_params(dit_model))
        else:
            # Full-parameter FT: unfreeze the DiT.
            dit_model.train().requires_grad_(True)

        # Wrap in the DF adapter. ForwardDiffusion uses the Wan2.2-standard
        # timesteps/noise schedule; identical to the inference pipeline.
        forward_diffusion = ForwardDiffusion(
            timesteps=int(self.config["model"].get("timesteps", 1000)),
            schedule_type=str(self.config["model"].get("noise_schedule", "cosine")),
        )
        self.dit_adapter = Wan22TI2VDFAdapter(
            dit_model=dit_model, forward_diffusion=forward_diffusion,
        )

        # Loss.
        loss_cfg = self.config.get("loss", {})
        self.loss_fn = DiffusionLoss(
            loss_type=loss_cfg.get("loss_type", "mse"),
            weighting_scheme=loss_cfg.get("weighting_scheme", "min_snr"),
            min_snr_gamma=loss_cfg.get("min_snr_gamma", 5.0),
        )

        # Training knobs.
        train_cfg = self.config.get("training", {})
        self.timesteps = int(self.config["model"].get("timesteps", 1000))
        self.learning_rate = float(train_cfg.get("lr", 5e-5))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.0))
        # Probability of *dropping* the image conditioning (T2V mode in a
        # batch); complement of the "apply I2V replace" probability.
        self.image_dropout_prob = float(
            train_cfg.get("image_dropout_prob", 0.1)
        )
        # Whether the batch contains an ``image`` key (only enable I2V
        # replace when the dataset was configured with return_image=True).
        self.use_image_cond = bool(train_cfg.get("use_image_cond", True))

        # ------------------------------------------------------------------
        # v2 diffusion-forcing augmentation knobs (D5/D6/D7). Defaults keep
        # v1 behaviour (uniform k, no renoise, no text drop) so an absent
        # block reproduces the v1 LoRA recipe exactly.
        # ------------------------------------------------------------------
        # D5: per-frame k sampling. "uniform" = v1 (randint per frame);
        # "stagger" = sample a stagger ~ U[0,1] and read a row of the
        # diffusion-forcing schedule, so training sees the inference-time
        # pyramid trajectories.
        self.k_sampling_mode = str(train_cfg.get("k_sampling_mode", "uniform"))
        # Probability mass pinned at stagger=0 (column-uniform) so the
        # model retains full-sequence competence under stagger sampling.
        self.stagger_zero_frac = float(train_cfg.get("stagger_zero_frac", 0.2))
        # Number of schedule steps used to build the stagger matrix rows.
        self.k_schedule_steps = int(train_cfg.get("k_schedule_steps", 50))

        # D6: renoised-history augmentation. With this probability (and only
        # when I2V conditioning is applied) the context slot is corrupted via
        # the SAME HistoryRenoiser used at inference, so the renoised-history
        # input distribution that AdditiveCFG feeds eps_uncond/eps_text at
        # history_cfg_scale>0 becomes in-distribution.
        self.history_renoising_prob = float(train_cfg.get("history_renoising_prob", 0.0))
        self.history_renoising_mode = str(train_cfg.get("history_renoising_mode", "vanilla"))
        self.freq_noise_level = int(train_cfg.get("freq_noise_level", 500))
        self._renoiser = HistoryRenoiser(
            mode=self.history_renoising_mode,
            timesteps=self.timesteps,
            freq_noise_level=self.freq_noise_level,
        )

        # D7: text dropout probability (independent Bernoulli). When fired
        # for a sample, its prompt is replaced by the empty string BEFORE
        # T5 encoding (equivalent to the null-text embedding, but lets T5's
        # own padding handle variable lengths), so the text-CFG axis becomes
        # usable jointly with the history-CFG axis at inference.
        self.text_dropout_prob = float(train_cfg.get("text_dropout_prob", 0.0))

        self.validation_step_outputs: list = []

    # ------------------------------------------------------------------
    # forward / shared encode helpers
    # ------------------------------------------------------------------
    def forward(self, z: Tensor, k: Tensor, text_embeds: Tensor) -> Tensor:
        return self.dit_adapter(z, k, text_embeds)

    @torch.no_grad()
    def _encode_video(self, video: Tensor) -> Tensor:
        """Wan2.2 VAE returns a scaled mu tensor directly (deterministic)."""
        return self.vae.encode(video.to(dtype=self.vae.dtype)).float()

    @torch.no_grad()
    def _encode_image_as_single_frame_latent(self, image: Tensor) -> Tensor:
        """Encode a pixel-space image ``[B, C, H, W]`` as a 1-frame latent.

        Returns ``[B, 48, 1, H_lat, W_lat]``. Used for I2V conditioning so
        the single-frame-encoded statistics match inference-time VAE
        behaviour (which encodes a ``[B, C, 1, H, W]`` tensor).
        """
        if image.dim() == 4:
            image = image.unsqueeze(2)  # -> [B, C, 1, H, W]
        elif image.dim() != 5:
            raise ValueError(f"Expected image [B, C, H, W]; got {tuple(image.shape)}")
        return self.vae.encode(image.to(dtype=self.vae.dtype)).float()

    @torch.no_grad()
    def _encode_text_padded(self, text) -> Tensor:
        """T5 encode + pad to a batch tensor ``[B, L_max, D]``."""
        text_embeds_list = self.text_encoder(list(text), self.device)
        max_len = max(t.shape[0] for t in text_embeds_list)
        text_embeds = torch.zeros(
            len(text_embeds_list), max_len, text_embeds_list[0].shape[1],
            device=self.device, dtype=text_embeds_list[0].dtype,
        )
        for i, t in enumerate(text_embeds_list):
            text_embeds[i, :t.shape[0]] = t
        return text_embeds

    # ------------------------------------------------------------------
    # v2 diffusion-forcing augmentation helpers (D5/D6/D7)
    # ------------------------------------------------------------------
    def _sample_k(self, B: int, T_lat: int, device: torch.device) -> Tensor:
        """Sample the per-frame noise-level tensor ``k [B, T_lat]`` (D5).

        ``uniform`` mode reproduces v1 (independent ``randint`` per frame).
        ``stagger`` mode draws a per-sample ``stagger ~ U[0,1]`` (with
        ``stagger_zero_frac`` mass pinned at 0 to retain column-uniform
        competence), builds a diffusion-forcing schedule via
        :func:`generate_scheduling_matrix`, and reads a random row so the
        model trains on the same pyramid trajectories it sees at inference.
        The clean sentinel ``-1`` is mapped to ``0``.
        """
        if self.k_sampling_mode != "stagger":
            return torch.randint(0, self.timesteps, (B, T_lat), device=device)

        rows = []
        for _ in range(B):
            if torch.rand(()).item() < self.stagger_zero_frac:
                stagger = 0.0
            else:
                stagger = float(torch.rand(()).item())
            sched = generate_scheduling_matrix(
                n_frames=T_lat,
                sampling_steps=self.k_schedule_steps,
                timesteps=self.timesteps,
                context_frames=0,
                stagger=stagger,
            )  # [S+1, T_lat] long, sentinel -1
            s = int(torch.randint(0, sched.shape[0], ()).item())
            row = sched[s].clone()
            row[row < 0] = 0  # map clean sentinel -> 0
            rows.append(row)
        return torch.stack(rows, dim=0).to(device=device)

    def _maybe_renoise_context(
        self,
        z_noisy: Tensor,
        k: Tensor,
        z0: Tensor,
        noise: Tensor,
        apply_i2v: bool,
    ) -> tuple:
        """D6: with prob ``history_renoising_prob`` (and only when I2V is
        applied) corrupt the context slot (frame 0) via the SAME
        :class:`HistoryRenoiser` used at inference, returning the updated
        ``(z_noisy, k, applied)``.

        Reuses ``self.dit_adapter.q_sample`` so the renoised input
        distribution is identical to the inference-time
        ``AdditiveCFG`` -> ``HistoryRenoiser.renoise`` path.
        """
        if not apply_i2v or self.history_renoising_prob <= 0.0:
            return z_noisy, k, False
        if torch.rand(()).item() >= self.history_renoising_prob:
            return z_noisy, k, False

        B, _, T_lat, _, _ = z0.shape
        context_mask = torch.zeros(B, T_lat, dtype=torch.long, device=z0.device)
        context_mask[:, 0] = 1  # slot 0 is the I2V context
        # Renoise the CLEAN latents (z0) at the renoiser's from_k, matching
        # inference where the clean cond latent is what gets corrupted.
        z_renoised, k_renoised = self._renoiser.renoise(
            z0, context_mask, k, q_sample=self.dit_adapter.q_sample, noise=noise,
        )
        # Splice only the context slot back into z_noisy (generation frames
        # keep their per-frame-k noise from the main q_sample).
        z_out = z_noisy.clone()
        z_out[:, :, 0] = z_renoised[:, :, 0]
        return z_out, k_renoised, True

    def _apply_text_dropout(self, texts: list) -> tuple:
        """D7: independently replace each prompt with "" with prob
        ``text_dropout_prob`` (pre-encode). Returns ``(texts, dropped_any)``.
        """
        if self.text_dropout_prob <= 0.0:
            return list(texts), False
        out = []
        dropped = False
        for t in texts:
            if torch.rand(()).item() < self.text_dropout_prob:
                out.append("")
                dropped = True
            else:
                out.append(t)
        return out, dropped

    def _shared_step(
        self, batch: Dict[str, Tensor], training: bool, batch_idx: int = 0
    ) -> tuple:
        """Shared train/val forward producing ``(loss, log_dict)``.

        **Training** applies the full v2 augmentation (D2 I2V replace, D5
        stagger-k, D6 context renoise, D7 text dropout), all stochastic.

        **Validation** runs a *deterministic, non-augmented* measurement so
        the loss-descent gate has a low-variance signal: per-batch RNG is
        seeded by ``batch_idx`` (so the same noise/k are drawn every epoch,
        isolating the effect of weight updates), I2V conditioning is always
        applied, ``k`` is uniform, and the stochastic renoise/text-dropout
        are disabled. Applying the random augmentation in validation made
        ``val/loss`` a high-variance estimator that spiked on unlucky epochs.
        """
        video: Tensor = batch["video"]  # [B, 3, T_pixel, H, W]
        image = batch.get("image", None)

        # Deterministic validation: fixed per-batch RNG so val loss is a
        # function of the weights alone (clean descent signal for the gate).
        if not training:
            gen_was = torch.random.get_rng_state()
            torch.manual_seed(10_000 + int(batch_idx))

        B = video.shape[0]
        z0 = self._encode_video(video)  # [B, 48, T_lat, H_lat, W_lat]
        _, _, T_lat, _, _ = z0.shape

        # D7 text dropout (train only; val keeps real captions).
        if training:
            texts, text_dropped = self._apply_text_dropout(list(batch["text"]))
        else:
            texts, text_dropped = list(batch["text"]), False
        text_embeds = self._encode_text_padded(texts)

        # D5 per-frame k (stagger only in training; val uses uniform k).
        if training:
            k = self._sample_k(B, T_lat, z0.device)
        else:
            k = torch.randint(0, self.timesteps, (B, T_lat), device=z0.device)

        # D2 I2V conditioning hard-replace (slot 0 = clean first frame).
        # Always applied in validation; train drops with image_dropout_prob.
        apply_i2v = (
            self.use_image_cond
            and image is not None
            and (not training or (torch.rand(1).item() > self.image_dropout_prob))
        )
        if apply_i2v:
            image_latent = self._encode_image_as_single_frame_latent(image)
            z0[:, :, 0] = image_latent[:, :, 0]
            k[:, 0] = 0

        noise = torch.randn_like(z0)
        z_noisy = self.dit_adapter.q_sample(z0, k, noise=noise)

        # D6 renoised-history augmentation on the context slot (train only).
        if training:
            z_noisy, k, ctx_renoised = self._maybe_renoise_context(
                z_noisy, k, z0, noise, apply_i2v,
            )
        else:
            ctx_renoised = False

        pred_velocity = self.dit_adapter(z_noisy, k, text_embeds)
        target_velocity = noise - z0
        snr = self.dit_adapter.get_snr(k)
        loss = self.loss_fn(
            pred=pred_velocity, target=target_velocity, k=k, snr=snr,
        )

        if not training:
            torch.random.set_rng_state(gen_was)

        log_dict = {
            "snr_mean": snr.mean(),
            "k_mean": k.float().mean(),
            "i2v_applied": float(apply_i2v),
            "ctx_renoised": float(ctx_renoised),
            "text_dropped": float(text_dropped),
            "k_ctx_mean": k[:, 0].float().mean(),
        }
        return loss, log_dict

    # ------------------------------------------------------------------
    # training step
    # ------------------------------------------------------------------
    def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
        loss, log_dict = self._shared_step(batch, training=True, batch_idx=batch_idx)

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/snr_mean", log_dict["snr_mean"], on_step=True, on_epoch=False)
        self.log("train/k_mean", log_dict["k_mean"], on_step=True, on_epoch=False)
        self.log("train/i2v_applied", log_dict["i2v_applied"], on_step=True, on_epoch=False)
        self.log("train/ctx_renoised", log_dict["ctx_renoised"], on_step=True, on_epoch=False)
        self.log("train/text_dropped", log_dict["text_dropped"], on_step=True, on_epoch=False)
        self.log("train/k_ctx_mean", log_dict["k_ctx_mean"], on_step=True, on_epoch=False)
        return loss

    # ------------------------------------------------------------------
    # validation step (mirrors train, no optimizer)
    # ------------------------------------------------------------------
    def validation_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Dict[str, Tensor]:
        loss, _ = self._shared_step(batch, training=False, batch_idx=batch_idx)

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.validation_step_outputs.append({"loss": loss})
        return {"loss": loss}

    def on_validation_epoch_end(self) -> None:
        if self.validation_step_outputs:
            avg = torch.stack(
                [x["loss"] for x in self.validation_step_outputs]
            ).mean()
            self.log("val/loss_epoch", avg)
            self.validation_step_outputs.clear()

    # ------------------------------------------------------------------
    # optimizer
    # ------------------------------------------------------------------
    def configure_optimizers(self):
        """Optimise only the trainable parameters (LoRA factors or full DiT)."""
        trainable = [p for p in self.dit_adapter.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(
                "No trainable parameters on the DiT adapter. "
                "Did LoRA wrapping accidentally freeze everything?"
            )
        logger.info(
            "Optimising %d parameter tensors (%.3f M params)",
            len(trainable),
            sum(p.numel() for p in trainable) / 1e6,
        )
        optimizer = AdamW(
            trainable,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )
        train_cfg = self.config.get("training", {})
        max_epochs = max(int(train_cfg.get("max_epochs", 2)), 1)
        warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
        min_lr = float(train_cfg.get("min_lr", 1e-7))

        if warmup_epochs <= 0:
            # Preserve the original cosine-only behaviour.
            scheduler = CosineAnnealingLR(
                optimizer, T_max=max_epochs, eta_min=min_lr,
            )
        else:
            # Linear warmup over warmup_epochs (lr scales 1/W -> 1), then
            # cosine decay to min_lr over the remaining epochs. Higher-capacity
            # LoRA (r=64 + FFN) at lr~1e-4 trains more stably with warmup.
            min_ratio = min_lr / float(self.learning_rate) if self.learning_rate else 0.0

            def lr_lambda(epoch: int) -> float:
                if epoch < warmup_epochs:
                    return float(epoch + 1) / float(warmup_epochs)
                progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
                progress = min(max(progress, 0.0), 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_ratio + (1.0 - min_ratio) * cosine

            scheduler = LambdaLR(optimizer, lr_lambda)
            logger.info(
                "LR schedule: %d-epoch linear warmup -> cosine to %.2e over %d epochs",
                warmup_epochs, min_lr, max_epochs,
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    # ------------------------------------------------------------------
    # LoRA save / load helpers
    # ------------------------------------------------------------------
    def save_lora(self, path: Union[str, Path]) -> Path:
        """Persist the LoRA adapter (only) to disk for reuse at inference time."""
        from yoda.training.lora import save_lora
        backbone = self.dit_adapter.dit_model.backbone
        return save_lora(backbone, path)


__all__ = ["YodaWan22LightningModule"]
