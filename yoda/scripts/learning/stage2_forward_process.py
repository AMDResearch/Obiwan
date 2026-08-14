"""
Stage 2: Forward Diffusion Process with WAN2.1

Demonstrates how noise is applied to WAN VAE latents using the forward diffusion formula.
Includes comprehensive visualizations of alpha schedules and the noising process.

See: docs/learning-path/stage2-forward-process.md

Reference the diffusion-forcing-transformer repository for complete implementation:
diffusion-forcing-transformer/docs/learning-path/stage2-forward-process.md
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

def create_alpha_schedule(timesteps=1000, schedule_type='linear'):
    """Create alpha schedule for diffusion process."""
    if schedule_type == 'linear':
        beta = torch.linspace(0.0001, 0.02, timesteps)
    elif schedule_type == 'cosine':
        import math
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        beta = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        beta = torch.clip(beta, 0.0001, 0.9999)
    
    alpha = 1.0 - beta
    alpha_cumprod = torch.cumprod(alpha, dim=0)
    return alpha_cumprod

def apply_noise_to_latents(z0, k, alpha_schedule):
    """Apply per-frame noise to latents.
    
    Args:
        z0: Clean latents [B, C, T, H, W]
        k: Noise levels per frame [B, T]
        alpha_schedule: Alpha cumulative product values
    
    Returns:
        z_noisy: Noisy latents
        noise: The noise that was added
        alpha_values: The alpha values used per frame
    """
    B, C, T, H, W = z0.shape
    z_noisy = torch.zeros_like(z0)
    noise = torch.randn_like(z0)
    alpha_values = torch.zeros(B, T)
    
    for b in range(B):
        for t in range(T):
            k_val = k[b, t].item()
            if k_val == 0:
                z_noisy[b, :, t] = z0[b, :, t]  # Clean
                alpha_values[b, t] = 1.0
            else:
                alpha_t = alpha_schedule[k_val]
                alpha_values[b, t] = alpha_t
                sqrt_alpha = torch.sqrt(alpha_t)
                sqrt_one_minus_alpha = torch.sqrt(1 - alpha_t)
                z_noisy[b, :, t] = sqrt_alpha * z0[b, :, t] + sqrt_one_minus_alpha * noise[b, :, t]
    
    return z_noisy, noise, alpha_values

def visualize_alpha_schedule(alpha_schedule, save_path='stage2_alpha_schedule.png'):
    """Visualize the alpha schedule showing k → α mapping."""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    timesteps = len(alpha_schedule)
    k_values = np.arange(timesteps)
    
    # 1. Alpha cumulative product over all timesteps
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(k_values, alpha_schedule.numpy(), linewidth=2, color='#2196F3')
    ax1.fill_between(k_values, 0, alpha_schedule.numpy(), alpha=0.3, color='#2196F3')
    ax1.set_xlabel('Noise Level k', fontsize=12, fontweight='bold')
    ax1.set_ylabel('ᾱ_t (Alpha Cumulative Product)', fontsize=12, fontweight='bold')
    ax1.set_title('Alpha Schedule: How k Maps to Signal Retention', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, timesteps-1)
    ax1.set_ylim(0, 1.05)
    
    # Add key points
    key_points = [0, 200, 500, 800, 999]
    for k_point in key_points:
        alpha_val = alpha_schedule[k_point].item()
        ax1.plot(k_point, alpha_val, 'ro', markersize=10)
        ax1.annotate(f'k={k_point}\nᾱ={alpha_val:.3f}', 
                    xy=(k_point, alpha_val), 
                    xytext=(k_point, alpha_val + 0.1),
                    ha='center', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    # 2. Signal vs Noise contribution
    ax2 = fig.add_subplot(gs[1, 0])
    signal_contribution = np.sqrt(alpha_schedule.numpy())
    noise_contribution = np.sqrt(1 - alpha_schedule.numpy())
    
    ax2.plot(k_values, signal_contribution, label='√ᾱ_t (Signal)', linewidth=2, color='#4CAF50')
    ax2.plot(k_values, noise_contribution, label='√(1-ᾱ_t) (Noise)', linewidth=2, color='#F44336')
    ax2.fill_between(k_values, 0, signal_contribution, alpha=0.2, color='#4CAF50')
    ax2.fill_between(k_values, 0, noise_contribution, alpha=0.2, color='#F44336')
    ax2.set_xlabel('Noise Level k', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Contribution Coefficient', fontsize=11, fontweight='bold')
    ax2.set_title('Forward Formula Coefficients', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, timesteps-1)
    
    # 3. Signal-to-Noise Ratio
    ax3 = fig.add_subplot(gs[1, 1])
    # Avoid division by zero
    snr = signal_contribution / (noise_contribution + 1e-8)
    ax3.plot(k_values, snr, linewidth=2, color='#9C27B0')
    ax3.fill_between(k_values, 0, snr, alpha=0.3, color='#9C27B0')
    ax3.set_xlabel('Noise Level k', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Signal-to-Noise Ratio', fontsize=11, fontweight='bold')
    ax3.set_title('SNR Degradation Over Time', fontsize=12, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3, which='both')
    ax3.set_xlim(0, timesteps-1)
    
    # 4. Example frame breakdown
    ax4 = fig.add_subplot(gs[2, :])
    example_k = [0, 100, 300, 500, 700, 900, 999]
    example_alpha = [alpha_schedule[k].item() for k in example_k]
    example_signal = [np.sqrt(a) for a in example_alpha]
    example_noise = [np.sqrt(1-a) for a in example_alpha]
    
    x_pos = np.arange(len(example_k))
    width = 0.35
    
    bars1 = ax4.bar(x_pos - width/2, example_signal, width, label='Signal (√ᾱ)', 
                    color='#4CAF50', alpha=0.8)
    bars2 = ax4.bar(x_pos + width/2, example_noise, width, label='Noise (√(1-ᾱ))', 
                    color='#F44336', alpha=0.8)
    
    ax4.set_xlabel('Noise Level k', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Contribution', fontsize=11, fontweight='bold')
    ax4.set_title('Signal vs Noise at Different k Values', fontsize=12, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'k={k}\nᾱ={alpha_schedule[k]:.2f}' for k in example_k])
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 1.1)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.suptitle('Understanding the Forward Diffusion Process: k → α → Noising', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   Saved alpha schedule visualization to: {save_path}")
    plt.close()

def visualize_noising_process(z0, z_noisy, noise, k, alpha_values, save_path='stage2_noising_process.png'):
    """Visualize the noising process on actual latent frames."""
    B, C, T, H, W = z0.shape
    
    # Select a subset of frames to visualize
    frame_indices = [0, 2, 4, 6, 7]  # Show progression
    num_frames = len(frame_indices)
    
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(4, num_frames, figure=fig, hspace=0.35, wspace=0.25)
    
    # Get batch 0 for visualization
    b = 0
    
    for idx, t in enumerate(frame_indices):
        k_val = k[b, t].item()
        alpha_val = alpha_values[b, t].item()
        
        # Row 1: Clean latent (visualize first 3 channels as RGB)
        ax1 = fig.add_subplot(gs[0, idx])
        clean_vis = z0[b, :3, t].permute(1, 2, 0).cpu().numpy()
        clean_vis = (clean_vis - clean_vis.min()) / (clean_vis.max() - clean_vis.min() + 1e-8)
        ax1.imshow(clean_vis)
        ax1.set_title(f'Frame {t}: Clean z₀', fontsize=10, fontweight='bold')
        ax1.axis('off')
        
        # Row 2: Noise component
        ax2 = fig.add_subplot(gs[1, idx])
        noise_vis = noise[b, :3, t].permute(1, 2, 0).cpu().numpy()
        noise_vis = (noise_vis - noise_vis.min()) / (noise_vis.max() - noise_vis.min() + 1e-8)
        ax2.imshow(noise_vis)
        ax2.set_title(f'Noise ε', fontsize=10, fontweight='bold')
        ax2.axis('off')
        
        # Row 3: Noisy result
        ax3 = fig.add_subplot(gs[2, idx])
        noisy_vis = z_noisy[b, :3, t].permute(1, 2, 0).cpu().numpy()
        noisy_vis = (noisy_vis - noisy_vis.min()) / (noisy_vis.max() - noisy_vis.min() + 1e-8)
        ax3.imshow(noisy_vis)
        if k_val == 0:
            title_color = '#4CAF50'
            title_text = f'k={k_val} (Clean!)'
        elif alpha_val > 0.7:
            title_color = '#FFC107'
            title_text = f'k={k_val} (Slight Noise)'
        elif alpha_val > 0.3:
            title_color = '#FF9800'
            title_text = f'k={k_val} (Medium Noise)'
        else:
            title_color = '#F44336'
            title_text = f'k={k_val} (Heavy Noise)'
        
        ax3.set_title(title_text, fontsize=10, fontweight='bold', 
                     bbox=dict(boxstyle='round,pad=0.5', facecolor=title_color, alpha=0.7))
        ax3.axis('off')
        
        # Row 4: Formula visualization
        ax4 = fig.add_subplot(gs[3, idx])
        ax4.axis('off')
        
        if k_val == 0:
            formula = f'z_t = z₀\n(α={alpha_val:.3f})'
        else:
            sqrt_alpha = np.sqrt(alpha_val)
            sqrt_one_minus_alpha = np.sqrt(1 - alpha_val)
            formula = f'z_t = {sqrt_alpha:.3f}·z₀\n   + {sqrt_one_minus_alpha:.3f}·ε\n(α={alpha_val:.3f})'
        
        ax4.text(0.5, 0.5, formula, ha='center', va='center', fontsize=9,
                family='monospace', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='#E3F2FD', alpha=0.8))
    
    plt.suptitle('Forward Diffusion: z_t = √ᾱ_t · z₀ + √(1-ᾱ_t) · ε', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   Saved noising process visualization to: {save_path}")
    plt.close()

def visualize_per_frame_comparison(k, alpha_values, save_path='stage2_per_frame_comparison.png'):
    """Visualize how different k values affect each frame."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    b = 0  # Batch 0
    T = k.shape[1]
    frames = np.arange(T)
    
    # Top: k values and alpha values
    ax1_twin = ax1.twinx()
    
    bars = ax1.bar(frames, k[b].numpy(), alpha=0.6, color='#2196F3', label='Noise Level k')
    line = ax1_twin.plot(frames, alpha_values[b].numpy(), 'ro-', linewidth=2, 
                         markersize=8, label='Alpha ᾱ_t')
    
    ax1.set_xlabel('Latent Frame Index', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Noise Level k', fontsize=12, fontweight='bold', color='#2196F3')
    ax1_twin.set_ylabel('Alpha Value ᾱ_t', fontsize=12, fontweight='bold', color='#F44336')
    ax1.set_title('Per-Frame Noise Levels and Alpha Values', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#2196F3')
    ax1_twin.tick_params(axis='y', labelcolor='#F44336')
    ax1.set_xticks(frames)
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add labels for k=0 frames
    for t in frames:
        if k[b, t].item() == 0:
            ax1.text(t, k[b, t].item() + 50, 'CONTEXT\n(Clean)', 
                    ha='center', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='#C8E6C9', alpha=0.8))
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    # Bottom: Signal and noise contributions
    signal_contrib = np.sqrt(alpha_values[b].numpy())
    noise_contrib = np.sqrt(1 - alpha_values[b].numpy())
    
    width = 0.35
    ax2.bar(frames - width/2, signal_contrib, width, label='Signal √ᾱ_t', 
           color='#4CAF50', alpha=0.8)
    ax2.bar(frames + width/2, noise_contrib, width, label='Noise √(1-ᾱ_t)', 
           color='#F44336', alpha=0.8)
    
    ax2.set_xlabel('Latent Frame Index', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Contribution Coefficient', fontsize=12, fontweight='bold')
    ax2.set_title('Signal vs Noise Contribution per Frame', fontsize=14, fontweight='bold')
    ax2.set_xticks(frames)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 1.1)
    
    # Add value labels
    for t in frames:
        ax2.text(t - width/2, signal_contrib[t] + 0.02, f'{signal_contrib[t]:.2f}', 
                ha='center', va='bottom', fontsize=8)
        ax2.text(t + width/2, noise_contrib[t] + 0.02, f'{noise_contrib[t]:.2f}', 
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   Saved per-frame comparison to: {save_path}")
    plt.close()

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 2: FORWARD DIFFUSION PROCESS (WAN2.1)")
    print("=" * 80)
    print()
    
    # Simulate WAN VAE latents
    B, C, T, H, W = 2, 16, 8, 32, 32  # WAN latent dimensions
    z0 = torch.randn(B, C, T, H, W)  # Clean latents
    
    # Create alpha schedule
    print("📊 Creating alpha schedule...")
    alpha_schedule = create_alpha_schedule(1000, 'linear')
    print(f"   Schedule type: Linear")
    print(f"   Total timesteps: 1000")
    print(f"   α at k=0: {alpha_schedule[0]:.6f}")
    print(f"   α at k=500: {alpha_schedule[500]:.6f}")
    print(f"   α at k=999: {alpha_schedule[999]:.6f}")
    print()
    
    # Independent noise levels with context
    k = torch.tensor([
        [0, 0, 300, 500, 700, 850, 950, 990],
        [0, 0, 250, 450, 650, 800, 920, 980],
    ])
    
    print("📋 Setup:")
    print(f"   Latent shape: {z0.shape}")
    print(f"   Noise levels (batch 0): {k[0].tolist()}")
    print(f"   First 2 frames: k=0 (context/clean)")
    print()
    
    # Apply noise
    print("🔧 Applying forward diffusion...")
    z_noisy, noise, alpha_values = apply_noise_to_latents(z0, k, alpha_schedule)
    print(f"   Generated noisy latents: {z_noisy.shape}")
    print()
    
    # Show detailed per-frame breakdown
    print("🔍 Per-Frame Breakdown (Batch 0):")
    print("-" * 80)
    print(f"{'Frame':<8} {'k':<6} {'α (ᾱ_t)':<12} {'√α':<12} {'√(1-α)':<12} {'Status':<15}")
    print("-" * 80)
    
    for t in range(T):
        k_val = k[0, t].item()
        alpha_val = alpha_values[0, t].item()
        sqrt_alpha = np.sqrt(alpha_val)
        sqrt_one_minus_alpha = np.sqrt(1 - alpha_val)
        
        if k_val == 0:
            status = "✓ Clean (Context)"
            color = ""
        elif alpha_val > 0.7:
            status = "Slight noise"
            color = ""
        elif alpha_val > 0.3:
            status = "Medium noise"
            color = ""
        else:
            status = "Heavy noise"
            color = ""
        
        print(f"{t:<8} {k_val:<6} {alpha_val:<12.6f} {sqrt_alpha:<12.6f} {sqrt_one_minus_alpha:<12.6f} {status:<15}")
    
    print("-" * 80)
    print()
    
    # Explain the formula for one specific frame
    example_frame = 3
    k_ex = k[0, example_frame].item()
    alpha_ex = alpha_values[0, example_frame].item()
    sqrt_alpha_ex = np.sqrt(alpha_ex)
    sqrt_one_minus_alpha_ex = np.sqrt(1 - alpha_ex)
    
    print(f"📐 Example: Frame {example_frame} (k={k_ex})")
    print("-" * 80)
    print(f"1. Noise level: k = {k_ex}")
    print(f"2. Look up alpha: α = alpha_schedule[{k_ex}] = {alpha_ex:.6f}")
    print(f"3. Calculate coefficients:")
    print(f"   Signal coefficient:  √α     = √{alpha_ex:.6f} = {sqrt_alpha_ex:.6f}")
    print(f"   Noise coefficient:   √(1-α) = √{1-alpha_ex:.6f} = {sqrt_one_minus_alpha_ex:.6f}")
    print(f"4. Apply formula:")
    print(f"   z_t = √α · z_0 + √(1-α) · ε")
    print(f"   z_t = {sqrt_alpha_ex:.4f} · [clean latent] + {sqrt_one_minus_alpha_ex:.4f} · [random noise]")
    print(f"   → {sqrt_alpha_ex:.1%} original signal + {sqrt_one_minus_alpha_ex:.1%} noise")
    print()
    
    # Generate visualizations
    print("📊 Generating visualizations...")
    print("-" * 80)
    
    # 1. Alpha schedule visualization
    visualize_alpha_schedule(alpha_schedule)
    
    # 2. Noising process on latents
    visualize_noising_process(z0, z_noisy, noise, k, alpha_values)
    
    # 3. Per-frame comparison
    visualize_per_frame_comparison(k, alpha_values)
    
    print()
    print("=" * 80)
    print("✅ STAGE 2 COMPLETE!")
    print("=" * 80)
    print()
    print("🎓 Key Takeaways:")
    print("-" * 80)
    print("   1. k (noise level) → α (signal retention) via alpha_schedule")
    print("   2. Formula: z_t = √α · z_0 + √(1-α) · ε")
    print("   3. k=0 means α=1.0, so z_t = z_0 (completely clean!)")
    print("   4. As k increases, α decreases → more noise, less signal")
    print("   5. Each latent frame can have different k → independent noise levels")
    print()
    print("📈 Visualizations saved:")
    print("   - stage2_alpha_schedule.png: Understanding k → α mapping")
    print("   - stage2_noising_process.png: Visual forward diffusion on latents")
    print("   - stage2_per_frame_comparison.png: Frame-by-frame breakdown")
    print()
    print("➡️  Next: Stage 3 - Learn history guidance strategies")

