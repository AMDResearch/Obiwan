# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Derived from the Alibaba WAN reference implementation
# (https://github.com/Wan-Video/Wan2.1), Copyright 2024-2025 The Alibaba Wan
# Team Authors, licensed under the Apache License, Version 2.0.
# See the repository-root NOTICE file for full attribution.
"""
WAN2.1 VAE Backbone Implementation

This module coordinates the Encoder3d and Decoder3d from common modules
to implement the WAN-VAE architecture with 3D causal convolutions.

Note: Core building blocks (CausalConv3d, ResidualBlock, etc.) are now
imported from holocron.modules.vae for code reuse across models.
"""

import torch
import torch.nn as nn
from typing import Tuple

from holocron.distribution import DiagonalGaussianDistribution
from holocron.modules.vae.causal_conv import CausalConv3d, CACHE_T
from holocron.modules.vae.encoder_decoder import Encoder3d, Decoder3d


class Wan21VAEBackbone(nn.Module):
    """
    WAN2.1 1.3B VAE backbone with chunked 3D causal convolutions and feature cache.

    Integration notes:
    - Accepts extra config parameters (debug, lr, weight_decay, etc.) for Hydra compatibility.
    - Ignores unused config keys via **kwargs for robust config loading.
    - use_cache parameter is IGNORED - caching is always enabled as it's required for
      temporal upsampling. The parameter is kept for API compatibility only.
    - All changes validated by scripts/test_wan21_vae.py and scripts/debug_vae_generation/.
    
    Args:
        use_cache: IGNORED. Caching is always enabled (required for temporal upsampling).
    """
    def __init__(
        self, 
        z_channels=16, 
        hidden_size=96, 
        deterministic=False, 
        dim_mult=[1,2,4,4], 
        num_res_blocks=2, 
        dropout=0.0, 
        use_cache=True, 
        debug=False, 
        lr=None, 
        weight_decay=None, 
        warmup_steps=None, 
        validate_reconstruction=None, 
        max_validation_videos=None, 
        offload_to_cpu=None, 
        **kwargs
    ):
        super().__init__()
        # Store only relevant model parameters; ignore extra config keys
        self.z_channels = z_channels
        self.hidden_size = hidden_size
        self.deterministic = deterministic
        self.use_cache = True  # Always True - required for temporal upsampling!
        
        self.debug = debug
        
        # Log all relevant model parameters and their variable names
        # [TODO]: This should go into a hydra config file
        # [TODO]: Some parameters are not used in the code, like lr, 
        # weight_decay, warmup_steps, validate_reconstruction, max_validation_videos, 
        # offload_to_cpu, and kwargs: {'use_fp16': True, 'precision': torch.float16}
        if self.debug:
            import logging
            logger = logging.getLogger(__name__)
            logger.info("Initializing Wan21VAEBackbone with parameters:")
            logger.info(f"  z_channels: {z_channels}")
            logger.info(f"  hidden_size: {hidden_size}")
            logger.info(f"  deterministic: {deterministic}")
            logger.info(f"  dim_mult: {dim_mult}")
            logger.info(f"  num_res_blocks: {num_res_blocks}")
            logger.info(f"  dropout: {dropout}")
            logger.info(f"  use_cache: {use_cache}")
            logger.info(f"  lr: {lr}")
            logger.info(f"  weight_decay: {weight_decay}")
            logger.info(f"  warmup_steps: {warmup_steps}")
            logger.info(f"  validate_reconstruction: {validate_reconstruction}")
            logger.info(f"  max_validation_videos: {max_validation_videos}")
            logger.info(f"  offload_to_cpu: {offload_to_cpu}")
            logger.info(f"  kwargs: {kwargs}")

        # Calculate encoder output channels 
        encoder_z_dim = z_channels * 2 
        
        self.encoder = Encoder3d(dim=hidden_size, z_dim=encoder_z_dim, dim_mult=dim_mult, num_res_blocks=num_res_blocks, temporal_downsample=[False,True,True], dropout=dropout)
        self.conv1 = CausalConv3d(encoder_z_dim, encoder_z_dim, 1)
        self.conv2 = CausalConv3d(z_channels, z_channels, 1)
        self.decoder = Decoder3d(dim=hidden_size, z_dim=z_channels, dim_mult=dim_mult, num_res_blocks=num_res_blocks, temporal_upsample=[True,True,False], dropout=dropout)
        self._clear_cache()
    
    def _clear_cache(self):
        self._conv_num = self._count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        self._enc_conv_num = self._count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num
    def _count_conv3d(self, model):
        count = 0
        for m in model.modules():
            if isinstance(m, CausalConv3d):
                count += 1
        return count
    def encode(self, x, scale):
        # Wan VAE processes the first frame alone to initialise causal caches,
        # then 4-frame chunks from frame 1 onwards (matching the original
        # Wan-Video/Wan2.1 WanVAE_.encode).
        self._clear_cache()
        t = x.shape[2]
        num_chunks = 1 + (t - 1) // 4
        outs = []
        for i in range(num_chunks):
            self._enc_conv_idx = [0]
            if i == 0:
                chunk = x[:, :, :1, :, :]
            else:
                chunk = x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :]
            out_chunk = self.encoder(
                chunk, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx,
            )
            outs.append(out_chunk)
        out = torch.cat(outs, dim=2)
        
        # parameters contain both mu and log_var (each with z_channels)
        # so we need to extract mu and log_var from parameters
        parameters = self.conv1(out)

        # # scale mu (or parameters[0]) according to scale
        # mu, log_var = parameters.chunk(2, dim=1)
     
        # if isinstance(scale[0], torch.Tensor):
        #     mu = (mu - scale[0].view(1, self.z_channels, 1, 1, 1)) * scale[1].view(1, self.z_channels, 1, 1, 1)
        # else:
        #     mu = (mu - scale[0]) * scale[1]

        self._clear_cache()

        return DiagonalGaussianDistribution(parameters, deterministic=self.deterministic)

    def decode(self, z, scale):
        # Caching is REQUIRED for temporal upsampling - always use it
        # (matches original WAN implementation which always uses cache)
        self._clear_cache()
        
        # Denormalize z
        # z: [b,c,t,h,w]
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_channels, 1, 1, 1) + scale[0].view(
                1, self.z_channels, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]

        iter_ = z.shape[2]  # Number of latent frames
        x = self.conv2(z)
        
        # Process ONE latent frame at a time (critical for temporal upsampling!)
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i:i + 1, :, :],  # Single frame: [B, C, 1, H, W]
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx
                )
            else:
                out_ = self.decoder(
                    x[:, :, i:i + 1, :, :],  # Single frame: [B, C, 1, H, W]
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx
                )
                out = torch.cat([out, out_], 2)  # Concatenate along time dimension
        
        self._clear_cache()
        return out

    def forward(self, x: torch.Tensor, sample_posterior: bool = True) -> Tuple[torch.Tensor, DiagonalGaussianDistribution]:
        """Forward pass through the VAE."""
        posterior = self.encode(x)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        dec = self.decode(z)
        return dec, posterior 