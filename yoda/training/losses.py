"""
Loss Functions for Diffusion Forcing (Flow Matching)

Implements flow-matching loss for diffusion forcing, matching WAN2.1 / SkyReels-V2.
Model predicts velocity v = noise - z_0. Loss: L = E[w(k) * ||v - v_θ(z_t, k)||²]

Key Concepts:
    - Flow prediction: target v = noise - z_0
    - SNR weighting for flow: (1-sigma)/(sigma+eps)
    - Per-frame independent loss
"""

from typing import Optional, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def compute_snr_weights(
    k: Tensor,
    snr: Tensor,
    weighting_scheme: Literal["uniform", "snr", "min_snr"] = "min_snr",
    min_snr_gamma: float = 5.0,
) -> Tensor:
    """
    Compute loss weights based on noise levels and SNR.
    
    Different weighting schemes:
    1. Uniform: w(k) = 1 (no weighting)
    2. SNR: w(k) = SNR(k) / (1 + SNR(k))
    3. Min-SNR Gamma: w(k) = min(SNR(k), gamma)
    
    Args:
        k: Noise levels [B, T]
        snr: Signal-to-noise ratios [B, T]
        weighting_scheme: Type of weighting to use
        min_snr_gamma: Gamma value for min-SNR weighting
    
    Returns:
        Weights [B, T]
    
    Example:
        >>> k = torch.randint(0, 1000, (2, 8))
        >>> snr = torch.rand(2, 8) * 100  # SNR values
        >>> weights = compute_snr_weights(k, snr, weighting_scheme="min_snr", min_snr_gamma=5.0)
    """
    if weighting_scheme == "uniform":
        # No weighting: all frames weighted equally
        return torch.ones_like(snr)
    
    elif weighting_scheme == "snr":
        # SNR weighting: w(k) = SNR(k) / (1 + SNR(k))
        # This gives more weight to low-noise (high SNR) samples
        weights = snr / (1.0 + snr)
        return weights
    
    elif weighting_scheme == "min_snr":
        # Min-SNR Gamma weighting: w(k) = min(SNR(k), gamma)
        # This clips the SNR to prevent extreme weights
        # Recommended in "Perception Prioritized Training"
        weights = torch.clamp(snr, max=min_snr_gamma)
        return weights
    
    else:
        raise ValueError(f"Unknown weighting scheme: {weighting_scheme}")


class DiffusionLoss(nn.Module):
    """
    Flow-matching loss for diffusion forcing (velocity prediction).

    Target: v = noise - z_0. Model predicts velocity.
    L = (1/N) Σ w(k_i) * ||v_target - pred||²

    Attributes:
        loss_type: 'mse', 'l1', or 'huber'
        weighting_scheme: 'uniform', 'snr', or 'min_snr'
        min_snr_gamma: Gamma for min-SNR weighting
    """

    def __init__(
        self,
        loss_type: Literal["mse", "l1", "huber"] = "mse",
        weighting_scheme: Literal["uniform", "snr", "min_snr"] = "min_snr",
        min_snr_gamma: float = 5.0,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.weighting_scheme = weighting_scheme
        self.min_snr_gamma = min_snr_gamma
    
    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        k: Tensor,
        snr: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute weighted diffusion loss.
        
        Args:
            pred: Model predictions (velocity) [B, C, T, H, W]
            target: Ground truth velocity v = noise - z_0 [B, C, T, H, W]
            k: Noise levels [B, T]
            snr: Signal-to-noise ratios [B, T]
            mask: Optional mask [B, T] to exclude certain frames
        
        Returns:
            Scalar loss value
        
        Loss Computation Steps:
            1. Compute per-pixel loss: ||pred - target||²
            2. Reduce spatial dimensions: mean over C, H, W
            3. Compute weights based on SNR and k
            4. Apply weights to per-frame losses
            5. Reduce to scalar: mean over B, T
        """
        B, C, T, H, W = pred.shape
        
        # ================================================================
        # Step 1: Compute per-pixel loss
        # ================================================================
        if self.loss_type == "mse":
            # Mean squared error
            loss_per_pixel = F.mse_loss(pred, target, reduction='none')
        elif self.loss_type == "l1":
            # L1 loss (mean absolute error)
            loss_per_pixel = F.l1_loss(pred, target, reduction='none')
        elif self.loss_type == "huber":
            # Huber loss (smooth L1)
            loss_per_pixel = F.smooth_l1_loss(pred, target, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Shape: [B, C, T, H, W]
        
        # ================================================================
        # Step 2: Reduce spatial dimensions
        # ================================================================
        # Mean over channels, height, width -> [B, T]
        loss_per_frame = loss_per_pixel.mean(dim=[1, 3, 4])  # Mean over C, H, W
        
        # ================================================================
        # Step 3: Compute SNR weights
        # ================================================================
        weights = compute_snr_weights(
            k=k,
            snr=snr,
            weighting_scheme=self.weighting_scheme,
            min_snr_gamma=self.min_snr_gamma,
        )  # [B, T]
        
        # ================================================================
        # Step 4: Apply weights and mask
        # ================================================================
        # Weighted loss per frame
        weighted_loss_per_frame = loss_per_frame * weights  # [B, T]
        
        # Apply mask if provided
        # Mask out frames we don't want to include in loss
        if mask is not None:
            weighted_loss_per_frame = weighted_loss_per_frame * mask
            # Normalize by number of unmasked frames
            num_unmasked = mask.sum(dim=1, keepdim=True).clamp(min=1)
            weighted_loss_per_frame = weighted_loss_per_frame.sum(dim=1) / num_unmasked.squeeze()
            loss = weighted_loss_per_frame.mean()
        else:
            # ================================================================
            # Step 5: Reduce to scalar
            # ================================================================
            # Mean over batch and time
            loss = weighted_loss_per_frame.mean()
        
        return loss


def compute_flow_target(z0: Tensor, noise: Tensor) -> Tensor:
    """
    Compute flow-matching target: v = noise - z_0.

    Args:
        z0: Clean latents [B, C, T, H, W]
        noise: Noise [B, C, T, H, W]

    Returns:
        v target [B, C, T, H, W]
    """
    return noise - z0
