"""
Stage 4: History Guidance Manager Mechanics

Demonstrates batch expansion and the prepare/compose pattern.

See: docs/learning-path/stage4-manager-mechanics.md

Reference: diffusion-forcing-transformer/docs/learning-path/stage4-manager-mechanics.md
"""

import torch
from einops import repeat, rearrange

def demonstrate_batch_expansion():
    """Show how batch expansion works for parallel processing."""
    print("📈 BATCH EXPANSION DEMO")
    print("-" * 80)
    
    B, T, C, H, W = 2, 8, 16, 32, 32
    num_hist = 2  # uncond + cond
    
    # Original
    z = torch.randn(B, T, C, H, W)
    k = torch.tensor([[0, 0, 500, 600, 700, 800, 900, 950],
                      [0, 0, 450, 550, 650, 750, 850, 920]])
    
    print(f"Original shapes:")
    print(f"   z: {z.shape}")
    print(f"   k: {k.shape}")
    print()
    
    # Expand
    z_exp = repeat(z, "b t c h w -> b nh t c h w", nh=num_hist)
    k_exp = repeat(k, "b t -> b nh t", nh=num_hist)
    
    print(f"After expansion:")
    print(f"   z_exp: {z_exp.shape}")
    print(f"   k_exp: {k_exp.shape}")
    print()
    
    # Flatten for model
    z_flat = rearrange(z_exp, "b nh t c h w -> (b nh) t c h w")
    k_flat = rearrange(k_exp, "b nh t -> (b nh) t")
    
    print(f"After flattening:")
    print(f"   z_flat: {z_flat.shape}")
    print(f"   k_flat: {k_flat.shape}")
    print(f"   Effective batch size: {B} * {num_hist} = {B * num_hist}")
    print()
    
    return z_flat, k_flat

def simulate_prepare():
    """Simulate the prepare() method."""
    print("🔧 PREPARE() METHOD SIMULATION")
    print("-" * 80)
    
    B, T = 2, 8
    num_hist = 2
    timesteps = 1000
    
    k = torch.tensor([[0, 0, 500, 600, 700, 800, 900, 950],
                      [0, 0, 450, 550, 650, 750, 850, 920]])
    context_mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0],
                                 [1, 1, 0, 0, 0, 0, 0, 0]])
    
    # Expand
    k_exp = repeat(k, "b t -> b nh t", nh=num_hist)
    
    # Modify for unconditional (hist index 0)
    hist_indices = torch.where(context_mask[0] >= 1)[0]
    k_exp[:, 0, hist_indices] = timesteps - 1
    
    print(f"Noise levels after prepare:")
    print(f"   Batch 0, uncond: {k_exp[0, 0].tolist()}")
    print(f"   Batch 0, cond:   {k_exp[0, 1].tolist()}")
    print()
    print(f"👉 Unconditional: history at k=999 (pure noise)")
    print(f"👉 Conditional:   history at k=0 (clean)")
    print()

def simulate_compose():
    """Simulate the compose() method."""
    print("🎨 COMPOSE() METHOD SIMULATION")
    print("-" * 80)
    
    B, T = 2, 8
    num_hist = 2
    
    # Simulate predictions from model
    pred_flat = torch.randn(B * num_hist, T, 16, 32, 32)
    
    # Reshape
    pred = rearrange(pred_flat, "(b nh) t c h w -> b nh t c h w", nh=num_hist)
    
    # Weights for vanilla guidance (w=2.0)
    # weight_uncond = 1 - w = -1.0
    # weight_cond = w = 2.0
    weights = torch.tensor([-1.0, 2.0])
    
    # Weighted sum
    pred_composed = (pred * weights.view(1, num_hist, 1, 1, 1, 1)).sum(dim=1)
    
    print(f"Input predictions: {pred_flat.shape}")
    print(f"After reshape: {pred.shape}")
    print(f"Weights: {weights.tolist()}")
    print(f"Composed output: {pred_composed.shape}")
    print()
    print(f"👉 Formula: pred_uncond * (-1.0) + pred_cond * 2.0")
    print(f"         = pred_cond * 2.0 - pred_uncond")
    print()

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 4: HISTORY GUIDANCE MANAGER MECHANICS")
    print("=" * 80)
    print()
    
    demonstrate_batch_expansion()
    simulate_prepare()
    simulate_compose()
    
    print("=" * 80)
    print("✅ STAGE 4 COMPLETE!")
    print("=" * 80)
    print()
    print("🎓 Key Takeaways:")
    print("   1. Batch expansion enables parallel processing")
    print("   2. prepare() modifies inputs for multiple conditions")
    print("   3. compose() combines outputs with weights")
    print("   4. Manager pattern hides complexity behind clean API")
    print()
    print("➡️  Next: Stage 5 - Map to Obiwan's WAN2.1 architecture")
