"""
Stage 3: History Guidance

Demonstrates classifier-free guidance on the history dimension.

See: docs/learning-path/stage3-history-guidance.md

Reference: diffusion-forcing-transformer/docs/learning-path/stage3-history-guidance.md
"""

import torch

def history_guided_step_simulation(z_t, k, context_mask, guidance_scale=2.0, timesteps=1000):
    """Simulate one history-guided sampling step.
    
    Args:
        z_t: Current latents [B, C, T, H, W]
        k: Noise levels [B, T]
        context_mask: Context state [B, T]
        guidance_scale: Guidance strength
    
    Returns:
        z_guided: Guided prediction
    """
    B, C, T, H, W = z_t.shape
    
    # 1. Unconditional: Replace context with noise
    z_uncond = z_t.clone()
    k_uncond = k.clone()
    
    is_context = context_mask >= 1
    k_uncond[is_context] = timesteps - 1  # Max noise
    
    # Expand context mask to match latent shape: [B, T] -> [B, C, T, H, W]
    context_mask_5d = is_context.unsqueeze(1).unsqueeze(-1).unsqueeze(-1).expand(B, C, T, H, W)
    z_uncond[context_mask_5d] = torch.randn_like(z_uncond[context_mask_5d])
    
    # 2. Conditional: Keep context clean
    z_cond = z_t.clone()
    k_cond = k.clone()
    
    # Simulate model predictions (in reality, would call DiT)
    pred_uncond = torch.randn_like(z_t) * 0.1  # Simulated uncond prediction
    pred_cond = torch.randn_like(z_t) * 0.1    # Simulated cond prediction
    
    # 3. Compose using CFG formula
    z_guided = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
    
    return z_guided, pred_uncond, pred_cond

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 3: HISTORY GUIDANCE")
    print("=" * 80)
    print()
    
    # Setup
    B, C, T, H, W = 2, 16, 8, 32, 32
    z_t = torch.randn(B, C, T, H, W)
    
    k = torch.tensor([
        [0, 0, 500, 600, 700, 800, 900, 950],
        [0, 0, 450, 550, 650, 750, 850, 920],
    ])
    
    context_mask = torch.tensor([
        [1, 1, 0, 0, 0, 0, 0, 0],  # First 2 are context
        [1, 1, 0, 0, 0, 0, 0, 0],
    ])
    
    print("📊 Setup:")
    print(f"   Latent shape: {z_t.shape}")
    print(f"   Context mask: {context_mask[0].tolist()}")
    print(f"   Noise levels: {k[0].tolist()}")
    print()
    
    # Apply guidance
    guidance_scales = [1.0, 2.0, 3.0]
    
    for guidance_scale in guidance_scales:
        z_guided, pred_uncond, pred_cond = history_guided_step_simulation(
            z_t, k, context_mask, guidance_scale
        )
        
        print(f"📈 Guidance scale = {guidance_scale}")
        print(f"   Uncond pred mean: {pred_uncond.mean():.4f}")
        print(f"   Cond pred mean: {pred_cond.mean():.4f}")
        print(f"   Guided pred mean: {z_guided.mean():.4f}")
        print()
    
    print("=" * 80)
    print("✅ STAGE 3 COMPLETE!")
    print("=" * 80)
    print()
    print("🎓 Key Takeaways:")
    print("   1. History guidance = CFG on history dimension")
    print("   2. Formula: pred_guided = pred_uncond + w * (pred_cond - pred_uncond)")
    print("   3. Higher w = stronger conditioning on history")
    print("   4. NFE for vanilla guidance = 2 (uncond + cond)")
    print()
    print("➡️  Next: Stage 4 - Learn how the manager orchestrates this")
