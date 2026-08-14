# Stage 1: Independent Noise Levels

**The Core Innovation of Diffusion Forcing**

⏱️ **Time**: 30 minutes  
📊 **Difficulty**: ⭐ Beginner  
📋 **Prerequisites**: Basic understanding of diffusion models  
🏗️ **Obiwan Components**: Understanding of latent space concepts

---

## 🎯 Learning Objectives

By the end of this stage, you will:
- ✅ Understand the key difference between standard video diffusion and Diffusion Forcing
- ✅ Recognize how independent noise levels enable flexible conditioning
- ✅ Understand how this works in WAN2.1's latent space
- ✅ Implement basic noise scheduling for both approaches
- ✅ See why this simple change unlocks powerful capabilities

---

## 📖 The Big Idea

### Standard Video Diffusion: All Frames Share One Noise Level

In traditional video diffusion models, all frames in a video are noised to the **same level** at each diffusion timestep:

```python
# Standard approach
batch_size, num_frames, timesteps = 4, 8, 1000

# Sample ONE noise level for the entire video
noise_level = torch.randint(0, timesteps, (batch_size, 1))  # Shape: (4, 1)

# Repeat for all frames
noise_level = noise_level.repeat(1, num_frames)  # Shape: (4, 8)

# Result for one video:
# [500, 500, 500, 500, 500, 500, 500, 500]
#  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#  All frames at the same noise level!
```

### Diffusion Forcing: Each Frame Has Independent Noise Level

Diffusion Forcing makes one simple but profound change: **each frame gets its own noise level**:

```python
# Diffusion Forcing approach
batch_size, num_frames, timesteps = 4, 8, 1000

# Sample INDEPENDENT noise level for EACH frame
noise_level = torch.randint(0, timesteps, (batch_size, num_frames))  # Shape: (4, 8)

# Result for one video:
# [0, 0, 347, 892, 123, 456, 789, 234]
#  ^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#  Context   Independent noise levels!
```

### How This Works with WAN2.1's Latent Space

In WAN2.1, videos are first encoded to a **latent space** using a 3D VAE:

```python
# WAN2.1 processing pipeline
# 1. Encode video to latent space with WAN VAE
video = torch.randn(B, 3, T, H, W)  # Original video: [B, 3, T, 256, 256]
z = vae.encode(video)                # Latent: [B, 16, T//4, H//8, W//8]

# 2. Apply independent noise to LATENT frames (not pixel frames!)
# Standard approach: Same noise for all T//4 latent frames
k_standard = torch.randint(0, 1000, (B, 1)).repeat(1, T//4)

# Diffusion Forcing: Independent noise per latent frame
k_dfot = torch.randint(0, 1000, (B, T//4))

# 3. WAN DiT processes noisy latents
z_noisy = add_noise(z, k_dfot)       # Each latent frame has different noise
z_pred = dit(z_noisy, k_dfot, text)  # DiT predicts noise for each frame
```

**Key Insight**: In WAN2.1, we apply Diffusion Forcing to the **latent representations** (z), not directly to pixels. This means:
- Temporal resolution: `T_latent = T_video // 4` (due to temporal downsampling in VAE)
- Spatial resolution: `H_latent = H_video // 8`, `W_latent = W_video // 8`
- Channels: 16 (WAN VAE latent channels)

---

## 🔑 Why This Matters

This simple change enables **three critical capabilities**:

### 1. 🎯 Flexible History Conditioning

You can keep some latent frames clean (noise level = 0) while adding noise to others:

```python
# First 2 latent frames are clean context
noise_levels = torch.randint(0, 1000, (batch_size, num_latent_frames))
noise_levels[:, :2] = 0  # Force context frames to be clean

# Result: [0, 0, 347, 892, 123, 456]
#         └─┘ └───────────────────┘
#      Context    To be generated
```

### 2. 🔄 Autoregressive-like Generation

By progressively reducing noise from left to right, the model generates latent frames sequentially.

### 3. 📏 Variable-Length Sequences

The model can handle any sequence length because each latent token is independent.

---

## 💻 Code Example

See the complete runnable script at: `yoda/scripts/learning/stage1_noise_comparison.py`

---

## ✅ Knowledge Check

1. **What is the key shape difference between standard and DFoT noise scheduling?**
   - Standard: (B, 1) repeated to (B, T_latent)
   - DFoT: (B, T_latent) directly

2. **How does WAN2.1's latent space affect Diffusion Forcing?**
   - WAN VAE compresses videos 4x temporally, so diffusion forcing applies to compressed latent frames

3. **How do you create context frames in Diffusion Forcing?**
   - Set their noise levels to 0: `k[:, :context_frames] = 0`

---

## ➡️ Next Steps

**Next:** [**Stage 2: Forward Diffusion Process**](stage2-forward-process.md)  
Learn how this independent noise is actually applied to WAN VAE's latent representations.

---

*Last updated: 2026-01-18*
