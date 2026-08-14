"""
Diffusion Components for Yoda

This module implements the core diffusion process with independent per-frame
noise scheduling, which is the key innovation of diffusion forcing.

Uses flow matching (velocity prediction) to match WAN2.1 and SkyReels-V2:
    - Forward: z_t = (1-sigma)*z_0 + sigma*noise = z_0 + sigma*(noise - z_0)
    - Target: v = noise - z_0 (velocity; model predicts this)
    - sigma = k / T where k is timestep in [0, T-1]

Key Classes:
    - FlowNoiseSchedule: Sigma schedule for flow matching
    - ForwardDiffusion: Flow-matching forward process with per-frame independence
    - ReverseDiffusion: Denoising via FlowUniPC scheduler (holocron)

References:
    - Diffusion Forcing paper: https://arxiv.org/abs/2407.01392
    - Flow Matching: https://arxiv.org/abs/2210.02747
    - SkyReels-V2 ARCHITECTURE_DIFFUSION_FORCING.md
"""

from typing import Optional, Literal, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FlowNoiseSchedule(nn.Module):
    """
    Sigma schedule for flow matching (velocity prediction).

    Flow matching uses sigma in [0, 1]:
        sigma_k = k / (T - 1)  for k in [0, T-1]
    At sigma=0: pure data (z_0). At sigma=1: pure noise.
    Matches FlowUniPCMultistepScheduler convention.
    """

    def __init__(self, timesteps: int = 1000):
        super().__init__()
        self.timesteps = timesteps
        # sigma[i] for k=i
        sigmas = torch.linspace(0, 1, timesteps)
        self.register_buffer("sigmas", sigmas)

    def get_sigma(self, k: Tensor) -> Tensor:
        """Get sigma for noise levels k. k in [0, timesteps-1]."""
        k = torch.clamp(k.long(), 0, self.timesteps - 1)
        return self.sigmas[k]

    def get_snr(self, k: Tensor) -> Tensor:
        """SNR = (1-sigma)/(sigma+eps) for flow matching loss weighting."""
        sigma = self.get_sigma(k)
        return (1.0 - sigma) / (sigma + 1e-8)


class NoiseSchedule(nn.Module):
    """
    Manages noise schedules for the diffusion process.
    
    This class creates and manages the beta and alpha schedules used in diffusion.
    The key insight: these schedules apply INDEPENDENTLY to each frame in
    diffusion forcing, unlike standard video diffusion.
    
    Attributes:
        timesteps (int): Total number of diffusion timesteps (T)
        schedule_type (str): Type of schedule ('linear' or 'cosine')
        betas (Tensor): Beta values for each timestep [T]
        alphas (Tensor): Alpha values (1 - beta) for each timestep [T]
        alphas_cumprod (Tensor): Cumulative product of alphas [T]
        sqrt_alphas_cumprod (Tensor): Square root of cumulative alphas [T]
        sqrt_one_minus_alphas_cumprod (Tensor): Square root of (1 - cumulative alphas) [T]
    
    Example:
        >>> schedule = NoiseSchedule(timesteps=1000, schedule_type='cosine')
        >>> k = torch.tensor([[0, 100, 500, 999]])  # Independent noise levels per frame
        >>> alpha = schedule.get_alpha_cumprod(k)
        >>> # alpha[0, 0] = 1.0 (k=0 is clean)
        >>> # alpha[0, 3] ≈ 0.0 (k=999 is pure noise)
    """
    
    def __init__(
        self,
        timesteps: int = 1000,
        schedule_type: Literal["linear", "cosine"] = "cosine",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        """
        Initialize noise schedule.
        
        Args:
            timesteps: Number of diffusion timesteps (T)
            schedule_type: Type of schedule ('linear' or 'cosine')
            beta_start: Starting beta value for linear schedule
            beta_end: Ending beta value for linear schedule
        """
        super().__init__()
        
        self.timesteps = timesteps
        self.schedule_type = schedule_type
        
        # Create beta schedule
        if schedule_type == "linear":
            # Linear schedule: beta increases linearly from beta_start to beta_end
            betas = torch.linspace(beta_start, beta_end, timesteps)
        elif schedule_type == "cosine":
            # Cosine schedule: more gradual noise increase, better for video
            # Based on "Improved Denoising Diffusion Probabilistic Models"
            betas = self._cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
        
        # Calculate alphas
        # alpha_t = 1 - beta_t
        alphas = 1.0 - betas
        
        # Calculate cumulative product of alphas
        # This is what we actually use in the forward diffusion formula
        # ᾱ_t = ∏_{i=0}^{t} α_i
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        # Precompute square roots for efficiency
        # These appear in the forward diffusion formula:
        # z_t = √ᾱ_t * z_0 + √(1-ᾱ_t) * ε
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        
        # Register as buffers (not trainable parameters, but part of model state)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> Tensor:
        """
        Create cosine beta schedule.
        
        From "Improved Denoising Diffusion Probabilistic Models"
        https://arxiv.org/abs/2102.09672
        
        Args:
            timesteps: Number of timesteps
            s: Small offset to prevent beta from being too small at t=0
        
        Returns:
            Beta values for each timestep [T]
        """
        # Create timestep sequence from 0 to timesteps
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps)
        
        # Cosine schedule for alpha_cumprod
        # f(t) = cos²((t/T + s) / (1 + s) * π/2)
        alphas_cumprod = torch.cos(((t / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        
        # Normalize so that alpha_cumprod[0] = 1
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        
        # Calculate betas from alphas_cumprod
        # beta_t = 1 - alpha_t = 1 - (ᾱ_t / ᾱ_{t-1})
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
        # Clip betas to reasonable range
        return torch.clip(betas, 0.0001, 0.9999)
    
    def get_alpha_cumprod(self, k: Tensor) -> Tensor:
        """
        Get cumulative alpha values for noise levels k.
        
        This is a lookup operation: we index into the precomputed alphas_cumprod
        using the noise levels k.
        
        Args:
            k: Noise levels [B, T] or [B, T, ...]
                Each value should be in range [0, timesteps-1]
                Different values per frame enable diffusion forcing!
        
        Returns:
            Alpha cumulative product values, same shape as k
        
        Example:
            >>> schedule = NoiseSchedule(timesteps=1000)
            >>> k = torch.tensor([[0, 500, 999]])
            >>> alpha = schedule.get_alpha_cumprod(k)
            >>> # alpha[0, 0] ≈ 1.0 (clean)
            >>> # alpha[0, 1] ≈ 0.5 (half noisy)
            >>> # alpha[0, 2] ≈ 0.0 (pure noise)
        """
        # Clamp k to valid range [0, timesteps-1]
        k = torch.clamp(k.long(), 0, self.timesteps - 1)
        
        # Lookup alpha_cumprod values
        # This works because alphas_cumprod is a 1D tensor of shape [T]
        return self.alphas_cumprod[k]
    
    def get_sqrt_alpha_cumprod(self, k: Tensor) -> Tensor:
        """Get sqrt(ᾱ_k) for noise levels k."""
        k = torch.clamp(k.long(), 0, self.timesteps - 1)
        return self.sqrt_alphas_cumprod[k]
    
    def get_sqrt_one_minus_alpha_cumprod(self, k: Tensor) -> Tensor:
        """Get sqrt(1 - ᾱ_k) for noise levels k."""
        k = torch.clamp(k.long(), 0, self.timesteps - 1)
        return self.sqrt_one_minus_alphas_cumprod[k]
    
    def get_snr(self, k: Tensor) -> Tensor:
        """
        Get Signal-to-Noise Ratio (SNR) for noise levels k.
        
        SNR is defined as: SNR(k) = ᾱ_k / (1 - ᾱ_k)
        
        This is used for SNR-weighted loss computation.
        
        Args:
            k: Noise levels [B, T] or [B]
        
        Returns:
            SNR values, same shape as k
        """
        alpha_cumprod = self.get_alpha_cumprod(k)
        # SNR = α / (1 - α)
        return alpha_cumprod / (1.0 - alpha_cumprod + 1e-8)  # Add epsilon for numerical stability


class ForwardDiffusion(nn.Module):
    """
    Flow-matching forward diffusion with per-frame independent noise.

    Matches WAN2.1 / SkyReels-V2: model predicts velocity v = noise - z_0.
    Forward: z_t = (1-sigma)*z_0 + sigma*noise = z_0 + sigma*(noise - z_0)
    Where sigma = k / (T-1), k in [0, T-1].
    - k=0: sigma=0, z_t=z_0 (clean)
    - k=T-1: sigma=1, z_t=noise

    Attributes:
        noise_schedule: FlowNoiseSchedule for sigma and SNR
    """

    def __init__(
        self,
        timesteps: int = 1000,
        schedule_type: Literal["linear", "cosine"] = "cosine",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.noise_schedule = FlowNoiseSchedule(timesteps=timesteps)
        self.timesteps = timesteps

    def q_sample(
        self,
        z0: Tensor,
        k: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Apply flow-matching forward diffusion with per-frame independent sigma.

        z_t = (1-sigma)*z_0 + sigma*noise

        Args:
            z0: Clean latent frames [B, C, T, H, W]
            k: Noise levels [B, T], values in [0, timesteps-1], independent per frame
            noise: Optional [B, C, T, H, W]; sampled from N(0,I) if None

        Returns:
            z_t: Noisy latent frames [B, C, T, H, W]
        """
        B, C, T, H, W = z0.shape
        if noise is None:
            noise = torch.randn_like(z0)

        sigma = self.noise_schedule.get_sigma(k)
        sigma = sigma.view(B, 1, T, 1, 1)
        z_t = (1.0 - sigma) * z0 + sigma * noise
        return z_t

    def get_target_velocity(self, z0: Tensor, noise: Tensor, k: Tensor) -> Tensor:
        """
        Compute flow-matching target: v = noise - z_0.

        The model is trained to predict this velocity.
        """
        return noise - z0

    def get_snr(self, k: Tensor) -> Tensor:
        """Get SNR for flow-matching loss weighting."""
        return self.noise_schedule.get_snr(k)


class ReverseDiffusion(nn.Module):
    """
    Flow-matching reverse diffusion for sampling.

    Uses velocity prediction: model outputs v = noise - z_0.
    Single-step Euler: z_target = z_t + (sigma_target - sigma_current) * v.
    For full inference with FlowUniPC, use holocron.solvers.FlowUniPCMultistepScheduler.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        sampling_timesteps: Optional[int] = None,
        schedule_type: Literal["linear", "cosine"] = "cosine",
    ):
        super().__init__()
        self.noise_schedule = FlowNoiseSchedule(timesteps=timesteps)
        self.timesteps = timesteps
        self.sampling_timesteps = sampling_timesteps or timesteps

    def p_sample_step(
        self,
        model: nn.Module,
        z_k: Tensor,
        k_current: Tensor,
        k_target: Tensor,
        text_embeds: Tensor,
        context_mask: Optional[Tensor] = None,
        clip_denoised: bool = True,
    ) -> Tensor:
        """
        Single flow-matching reverse step: denoise from k_current to k_target.

        Model predicts velocity v. Euler step: z_target = z_t + (sigma_tgt - sigma_cur) * v.
        """
        pred_v = model(z_k, k_current, text_embeds, context_mask)
        B, C, T, H, W = z_k.shape
        sigma_cur = self.noise_schedule.get_sigma(k_current).view(B, 1, T, 1, 1)
        sigma_tgt = self.noise_schedule.get_sigma(k_target).view(B, 1, T, 1, 1)
        z_target = z_k + (sigma_tgt - sigma_cur) * pred_v
        if clip_denoised:
            z_target = torch.clamp(z_target, -1.0, 1.0)
        return z_target
