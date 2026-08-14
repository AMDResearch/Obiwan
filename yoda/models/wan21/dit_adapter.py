"""
WAN DiT Adapter for Diffusion Forcing

This module provides an adapter that wraps WAN2.1's DiT backbone to work with
diffusion forcing's per-frame independent noise scheduling.

Uses flow matching (velocity prediction) to match WAN2.1 and SkyReels-V2:
    - Model predicts velocity v = noise - z_0
    - Forward: z_t = (1-sigma)*z_0 + sigma*noise
    - Inference: FlowUniPCMultistepScheduler from holocron

Key Integration Points:
    - Load pretrained WAN2.1-1.3B DiT weights
    - Handle per-frame noise level embeddings (k is [B, T] not [B])
    - Provide q_sample for history guidance manager
    - Flow prediction (velocity) - same as WAN2.1 / SkyReels-V2

Architecture:
    WanDiTDiffusionForcingAdapter
        └── WanDiTBackbone (from kenobi)
            └── GenericDiTTransformerBlock × 32
                ├── AdaLN-Zero Modulation
                ├── DiT Self-Attention + RoPE3D
                ├── DiT Cross-Attention (text)
                └── Feed-Forward Network

References:
    - kenobi/models/dit/backbones/wan_dit_backbone.py
    - docs/developer/ARCHITECTURE.md
"""

from typing import Literal, Optional, List
import math
import torch
import torch.nn as nn
from torch import Tensor

from kenobi.models.wan21.dit.backbones import WanDiTBackbone
from yoda.models.diffusion import ForwardDiffusion
from yoda.models.wan21.dit_backbone_df import WanDiTBackboneDF


class WanDiTDiffusionForcingAdapter(nn.Module):
    """
    Adapter for WAN2.1 DiT with diffusion forcing.
    
    This class wraps WanDiTBackbone and adapts it for diffusion forcing by:
    1. Handling per-frame noise levels (k is [B, T] instead of [B])
    2. Converting noise levels to timestep embeddings per frame
    3. Providing q_sample interface for history guidance
    4. Supporting both training and inference modes
    
    Key Differences from Standard DiT:
        Standard:  k ~ Uniform(0, T) -> shape [B]      (same for all frames)
        DFoT:      k ~ Uniform(0, T) -> shape [B, T_latent]  (independent per frame!)
    
    Attributes:
        backbone: WAN DiT backbone model
        forward_diffusion: Flow-matching forward diffusion
        timesteps: Total diffusion timesteps
    
    Example:
        >>> # Load pretrained WAN DiT
        >>> adapter = WanDiTDiffusionForcingAdapter.from_pretrained(
        ...     model_id="Wan-AI/Wan2.1-T2V-1.3B",
        ...     timesteps=1000
        ... )
        >>> 
        >>> # Training forward pass
        >>> z0 = torch.randn(2, 16, 8, 32, 32)  # [B, C, T_latent, H, W]
        >>> k = torch.randint(0, 1000, (2, 8))  # Independent per frame!
        >>> k[:, :2] = 0  # First 2 frames are clean context
        >>> 
        >>> # Apply noise
        >>> z_noisy = adapter.q_sample(z0, k)
        >>> 
        >>> # Predict
        >>> pred = adapter(z_noisy, k, text_embeds)
    """
    
    def __init__(
        self,
        backbone: WanDiTBackbone,
        timesteps: int = 1000,
        schedule_type: Literal["linear", "cosine"] = "cosine",
    ):
        """
        Initialize WAN DiT adapter for diffusion forcing (flow matching).

        Args:
            backbone: WAN DiT backbone (WanDiTBackbone or WanDiTBackboneDF for per-frame k)
            timesteps: Number of diffusion timesteps
            schedule_type: Schedule type (flow uses linear sigma; kept for API compatibility)
        """
        super().__init__()
        self.backbone = backbone
        self.timesteps = timesteps

        self.forward_diffusion = ForwardDiffusion(
            timesteps=timesteps,
            schedule_type=schedule_type,
        )
    
    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        timesteps: int = 1000,
        device: str = "cuda",
    ) -> "WanDiTDiffusionForcingAdapter":
        """
        Load pretrained WAN DiT and wrap for diffusion forcing (flow matching).

        Args:
            model_id: HuggingFace model ID or local path
            timesteps: Diffusion timesteps
            device: Device to load model on

        Returns:
            Initialized adapter with pretrained weights
        """
        from kenobi.models.wan21.dit.model import WanDiTModel

        wan_dit_model = WanDiTModel.from_pretrained(model_id)
        backbone = wan_dit_model.backbone

        # Use DF backbone for per-frame timestep conditioning (same weights, different forward)
        df_backbone = WanDiTBackboneDF(
            dim=backbone.dim,
            num_layers=backbone.num_layers,
            num_heads=backbone.num_heads,
            ffn_dim=backbone.ffn_dim,
            freq_dim=backbone.freq_dim,
            dropout=backbone.dropout,
            window_size=backbone.window_size,
            qk_norm=backbone.qk_norm,
            cross_attn_norm=backbone.cross_attn_norm,
            attention_type=backbone.attention_type,
            text_dim=backbone.text_dim,
            text_len=backbone.text_len,
            in_dim=backbone.in_dim,
            out_dim=backbone.out_dim,
            patch_size=backbone.patch_size,
            num_train_timesteps=backbone.num_train_timesteps,
            eps=backbone.eps,
        )
        df_backbone.load_state_dict(backbone.state_dict(), strict=True)

        adapter = cls(backbone=df_backbone, timesteps=timesteps)
        return adapter.to(device)
    
    def forward(
        self,
        z: Tensor,
        k: Tensor,
        text_embeds: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass through WAN DiT with per-frame noise levels.
        
        This is the key method that adapts WAN DiT for diffusion forcing.
        The main challenge: WAN DiT expects a single timestep embedding,
        but we have independent timesteps per frame!
        
        Solution: We embed each frame's timestep independently and incorporate
        it into the per-token conditioning.
        
        Args:
            z: Noisy latent frames [B, C, T_latent, H, W]
                - C = 16 (WAN VAE latent channels)
                - T_latent = T_video // 4 (temporal compression)
            k: Noise levels [B, T_latent]
                - INDEPENDENT per frame (key innovation!)
                - Values in [0, timesteps-1]
                - k=0 means clean, k=timesteps-1 means pure noise
            text_embeds: Text conditioning [B, L_text, D_text]
            context_mask: Optional context mask [B, T_latent]
                - 0: to be generated
                - 1: ground truth context
                - 2: generated context
        
        Returns:
            pred: Model prediction [B, C, T_latent, H, W]
                Velocity v = noise - z_0 (flow matching; matches WAN2.1 / SkyReels-V2)

        Implementation Note:
            WAN DiT processes video as a sequence of spatiotemporal tokens.
            We need to ensure each temporal position gets its corresponding
            timestep embedding from k.
        """
        B, C, T, H, W = z.shape

        # Backbone expects: x list of [C, T, H, W], t [B] or [B, T], context list of [L_i, D], seq_len
        x_list = [z[i] for i in range(B)]
        pt, ph, pw = self.backbone.patch_size
        seq_len = math.ceil((T / pt) * (H / ph) * (W / pw))

        # Context: list of tensors [L_text, D_text] per batch (pad to text_len in backbone)
        if text_embeds.dim() == 2:
            context_list = [text_embeds]
        else:
            context_list = [text_embeds[i] for i in range(text_embeds.size(0))]

        # Pass k as t: [B, T_latent] for WanDiTBackboneDF (per-frame conditioning)
        t_input = k.float()

        output_list = self.backbone(
            x=x_list,
            t=t_input,
            context=context_list,
            seq_len=seq_len,
        )
        pred = torch.stack(output_list)
        return pred
    
    def _get_timestep_embedding(self, timesteps: Tensor, embedding_dim: int) -> Tensor:
        """
        Create sinusoidal timestep embeddings.
        
        This is the standard timestep embedding used in diffusion models.
        
        Args:
            timesteps: Timestep values [B]
            embedding_dim: Embedding dimension
        
        Returns:
            Embeddings [B, embedding_dim]
        """
        # Ensure timesteps are float
        timesteps = timesteps.float()
        
        # Half dimensions for sin and cos
        half_dim = embedding_dim // 2
        
        # Frequency scaling
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        
        # Outer product: [B, 1] * [1, half_dim] = [B, half_dim]
        emb = timesteps[:, None] * emb[None, :]
        
        # Concatenate sin and cos
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # Handle odd embedding_dim
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        
        return emb
    
    def q_sample(
        self,
        z0: Tensor,
        k: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Apply flow-matching forward diffusion: z_t = (1-sigma)*z_0 + sigma*noise.

        Used by history guidance manager to create noisy versions of history frames.

        Args:
            z0: Clean latent frames [B, C, T, H, W]
            k: Noise levels [B, T]
                - Independent per frame!
                - k=0: no noise (clean)
                - k=timesteps-1: maximum noise
            noise: Optional pre-generated noise [B, C, T, H, W]
        
        Returns:
            z_k: Noisy latent frames [B, C, T, H, W]
        
        Example:
            >>> z0 = torch.randn(2, 16, 8, 32, 32)
            >>> k = torch.randint(0, 1000, (2, 8))
            >>> k[:, :2] = 0  # Context frames stay clean
            >>> z_noisy = adapter.q_sample(z0, k)
            >>> # z_noisy[:, :, :2] will be clean (k=0)
        """
        return self.forward_diffusion.q_sample(z0, k, noise)
    
    def get_snr(self, k: Tensor) -> Tensor:
        """
        Get Signal-to-Noise Ratio for noise levels k.
        
        Used for SNR-weighted loss computation.
        
        Args:
            k: Noise levels [B, T]
        
        Returns:
            SNR values [B, T]
        """
        return self.forward_diffusion.get_snr(k)
