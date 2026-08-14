"""
Stage 1: Independent Noise Levels with WAN2.1

Demonstrates the core difference between standard and Diffusion Forcing approaches
in WAN2.1's latent space.

See: docs/learning-path/stage1-noise-independence.md
"""

import torch
import matplotlib.pyplot as plt

def visualize_noise_levels(noise_levels, title, save_path=None):
    """Visualize noise levels across latent frames."""
    fig, ax = plt.subplots(figsize=(12, 3))
    
    for batch_idx in range(min(3, noise_levels.shape[0])):
        ax.plot(noise_levels[batch_idx].cpu().numpy(), 
                marker='o', label=f'Video {batch_idx+1}', linewidth=2, markersize=8)
    
    ax.set_xlabel('Latent Frame Index', fontsize=12)
    ax.set_ylabel('Noise Level (k)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax.text(0.02, 0.98, 'Note: WAN VAE latent space\n(16 channels, 4x temporal compression)',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def standard_diffusion_noise(batch_size=4, num_latent_frames=8, timesteps=1000):
    """Standard video diffusion: same noise for all latent frames."""
    k = torch.randint(0, timesteps, (batch_size, 1))
    k = k.repeat(1, num_latent_frames)
    return k

def diffusion_forcing_noise(batch_size=4, num_latent_frames=8, timesteps=1000):
    """Diffusion Forcing: independent noise per latent frame."""
    k = torch.randint(0, timesteps, (batch_size, num_latent_frames))
    return k

def diffusion_forcing_with_context(batch_size=4, num_latent_frames=8, 
                                   context_frames=2, timesteps=1000):
    """Diffusion Forcing with fixed context (first N latent frames clean)."""
    k = torch.randint(0, timesteps, (batch_size, num_latent_frames))
    k[:, :context_frames] = 0
    return k

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 1: INDEPENDENT NOISE LEVELS (WAN2.1)")
    print("=" * 80)
    print()
    
    # WAN VAE simulation
    print("🎬 WAN VAE Encoding:")
    print("   Video: [B, 3, 32, 256, 256]")
    print("   Latent: [B, 16, 8, 32, 32]")
    print("   Compression: 4x temporal, 8x spatial")
    print()
    
    B, T_latent, timesteps = 4, 8, 1000
    
    # Standard
    print("1️⃣  STANDARD VIDEO DIFFUSION")
    print("-" * 80)
    k_standard = standard_diffusion_noise(B, T_latent, timesteps)
    print(f"Shape: {k_standard.shape}")
    print(f"Sample: {k_standard[0].tolist()}")
    print("👉 All latent frames have the SAME noise level")
    print()
    
    # Diffusion Forcing
    print("2️⃣  DIFFUSION FORCING")
    print("-" * 80)
    k_forcing = diffusion_forcing_noise(B, T_latent, timesteps)
    print(f"Shape: {k_forcing.shape}")
    print(f"Sample: {k_forcing[0].tolist()}")
    print("👉 Each latent frame has INDEPENDENT noise level")
    print()
    
    # With Context
    print("3️⃣  DIFFUSION FORCING WITH CONTEXT")
    print("-" * 80)
    k_context = diffusion_forcing_with_context(B, T_latent, context_frames=2)
    print(f"Shape: {k_context.shape}")
    print(f"Sample: {k_context[0].tolist()}")
    print("         ^^^ Context (clean latents)")
    print("👉 First 2 latent frames are CLEAN (k=0)")
    print()
    
    # Visualize
    visualize_noise_levels(k_standard, "Standard Video Diffusion (WAN2.1 Latents)", 
                          "stage1_standard_wan.png")
    visualize_noise_levels(k_forcing, "Diffusion Forcing - Independent", 
                          "stage1_forcing_wan.png")
    visualize_noise_levels(k_context, "Diffusion Forcing - With Context", 
                          "stage1_context_wan.png")
    
    print("=" * 80)
    print("✅ STAGE 1 COMPLETE!")
    print("=" * 80)
    print()
    print("🎓 Key Takeaways:")
    print("   1. Shape change (B, 1) → (B, T_latent) enables everything")
    print("   2. WAN works in latent space (16 channels, 4x compression)")
    print("   3. Context frames = k=0 (clean)")
    print()
    print("➡️  Next: Stage 2 - Learn how noise is applied to latents")
