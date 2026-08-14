"""HG-aware training-step augmentation for v2 LoRA recipes.

Drop-in snippet for ``YourLightningModule.training_step``. Inserts the
random history-axis dropout that unlocks ``history_cfg_scale > 0`` at
inference time.

This is the *only* training-side change required to upgrade a v1 LoRA
recipe (text-CFG only) to a v2 LoRA recipe (additive multi-axis CFG).
The inference pipeline is unchanged; the augmentation just exposes the
model to the renoised-context input distribution that vanilla /
fractional HG produces at inference, which the v1 recipe never sees.

Two reference modes:

- ``"vanilla"`` — Wan2.2 / InstructPix2Pix style. ``k = T-1`` (max
  noise) on the image / context slot.
- ``"fractional"`` — sample ``k`` uniformly from
  ``[num_train_timesteps // 2, num_train_timesteps - 1]`` so the model
  sees a wider range of partially-renoised contexts at training. Better
  for ``history_renoising_mode="fractional"`` inference; otherwise
  vanilla is the default.

Add the corresponding config (see the training skill's "v2 LoRA recipe"
section):

.. code-block:: yaml

    training:
      # v1 keys preserved (batch_size, lr, etc.)
      # ...

      # v2 LoRA additions:
      hg_dropout_prob: 0.5            # P(corrupt image slot per sample)
      hg_dropout_mode: "vanilla"      # "vanilla" | "fractional"

Then inside ``training_step``, just before forward diffusion::

    k = self._apply_hg_aware_augmentation(k, image_was_used, B, T_lat)

"""

from __future__ import annotations

import torch
from torch import Tensor


def apply_hg_aware_augmentation(
    k: Tensor,
    image_was_used: bool,
    B: int,
    T_lat: int,
    *,
    num_train_timesteps: int = 1000,
    hg_dropout_prob: float = 0.5,
    hg_dropout_mode: str = "vanilla",
) -> Tensor:
    """Random history-axis dropout in the InstructPix2Pix style.

    With probability ``hg_dropout_prob``, corrupt the image / context
    slot's noise level so the model sees a renoised-context input. This
    exposes the model to the distribution that vanilla / fractional HG
    produces at inference under ``history_cfg_scale > 0``.

    Args:
        k: ``[B, T_lat]`` per-frame noise levels (already independently
            sampled by the standard DF training step).
        image_was_used: True iff the current batch used the I2V image
            hard-replace path. When False (T2V mode), augmentation is
            a no-op.
        B: Batch size.
        T_lat: Latent temporal dimension.
        num_train_timesteps: Diffusion timesteps T (default 1000).
        hg_dropout_prob: Per-sample probability of dropout. 0.5 is the
            recommended starting point. If text-CFG quality regresses
            relative to v1 LoRA, lower this to 0.3 or 0.25.
        hg_dropout_mode: "vanilla" -> k = T-1 (matches Wan2.2 inference
            HG vanilla mode). "fractional" -> k sampled uniformly from
            [T/2, T-1].

    Returns:
        ``[B, T_lat]`` per-frame noise levels with the image slot
        possibly corrupted per sample.
    """
    # No augmentation in pure-T2V batches (no image slot to corrupt).
    if not image_was_used or hg_dropout_prob == 0.0:
        return k

    # Per-sample dropout decision (independent across batch)
    do_drop = torch.rand(B, device=k.device) < hg_dropout_prob
    if not do_drop.any():
        return k

    # Pick a renoising level per dropped sample
    if hg_dropout_mode == "vanilla":
        # Max noise — matches AdditiveCFG's eps_uncond / eps_text
        # branches under HistoryRenoiser(mode="vanilla").
        new_k0 = torch.full(
            (B,),
            num_train_timesteps - 1,
            device=k.device,
            dtype=k.dtype,
        )
    elif hg_dropout_mode == "fractional":
        # Sample from the upper half of the noise range.
        low = num_train_timesteps // 2
        high = num_train_timesteps - 1
        new_k0 = torch.randint(
            low, high + 1, (B,), device=k.device, dtype=k.dtype
        )
    else:
        raise ValueError(
            f"hg_dropout_mode must be 'vanilla' or 'fractional'; "
            f"got {hg_dropout_mode!r}"
        )

    # Overwrite k[:, 0] for dropped samples; leave other slots untouched.
    # Other temporal slots already have per-frame independent noise from
    # the standard DF sampling step.
    k = k.clone()
    k[do_drop, 0] = new_k0[do_drop]
    return k


# Example integration into a LightningModule training_step
# (see the training skill for the full step structure):

def _example_training_step(self, batch, batch_idx):
    """Reference snippet showing where the augmentation slots in.

    Not runnable as-is; copy the relevant lines into your own
    LightningModule.
    """
    z0 = self._encode_video(batch["video"])
    text_embeds = self._encode_text(batch["text"])
    B, C, T_lat, H, W = z0.shape

    image = batch.get("image", None)
    image_was_used = False
    if image is not None and torch.rand(1).item() > self.image_dropout_prob:
        z_image_slot = self._encode_image_to_latent_slot(image)
        z0 = z0.clone()
        z0[:, :, 0:1] = z_image_slot
        image_was_used = True

    # Per-frame independent noise sampling (the v1 step)
    k = torch.randint(
        0, self.dit_adapter.num_train_timesteps,
        (B, T_lat), device=z0.device,
    )
    if image_was_used:
        k[:, 0] = 0   # Pin image slot to clean for the v1 path

    # ===> v2 ADDITION: HG-aware augmentation <===
    k = apply_hg_aware_augmentation(
        k=k,
        image_was_used=image_was_used,
        B=B,
        T_lat=T_lat,
        num_train_timesteps=self.dit_adapter.num_train_timesteps,
        hg_dropout_prob=self.hg_dropout_prob,    # from Hydra config
        hg_dropout_mode=self.hg_dropout_mode,    # from Hydra config
    )

    noise = torch.randn_like(z0)
    z_t = self.dit_adapter.q_sample(z0, k, noise=noise)
    velocity_pred = self.dit_adapter(z=z_t, k=k, text_embeds=text_embeds)
    target = noise - z0
    loss = self.loss_fn(velocity_pred, target, k=k)

    self.log("train/loss", loss, on_step=True)
    return loss
