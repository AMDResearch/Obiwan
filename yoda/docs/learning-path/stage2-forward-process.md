# Stage 2: Forward Diffusion Process

**How Noise is Applied in WAN VAE Latent Space**

⏱️ **Time**: 45 minutes  
📊 **Difficulty**: ⭐⭐ Beginner  
📋 **Prerequisites**: [Stage 1](stage1-noise-independence.md)  
🏗️ **Obiwan Components**: `Wan21VAEBackbone`, `Encoder3d`, `Decoder3d`

---

## 🎯 Learning Objectives

- ✅ Understand the forward diffusion formula in latent space
- ✅ Implement per-frame latent noise application
- ✅ Work with WAN VAE's 3D causal convolutions
- ✅ Create and use alpha schedules
- ✅ See why k=0 frames remain clean

---

## 📖 The Forward Diffusion Formula

### In Latent Space (WAN2.1)

```python
z_t = √α_t * z_0 + √(1 - α_t) * ε
```

Where:
- `z_0` = clean latent frame from WAN VAE (shape: [16, H, W])
- `z_t` = noisy latent at timestep t
- `α_t` = noise schedule parameter
- `ε` ~ N(0, I) = random Gaussian noise
- `t` = timestep per frame (can be different for each frame!)

### WAN VAE Encoding Pipeline

```python
# 1. Encode video to latent space
video = torch.randn(B, 3, T, 256, 256)  # [B, 3, 32, 256, 256]
with torch.no_grad():
    posterior = vae.encode(video, scale)
    z = posterior.sample()  # [B, 16, 8, 32, 32]

# 2. Apply independent noise to each latent frame
for t in range(z.shape[2]):  # For each of 8 latent frames
    k_t = noise_levels[:, t]  # Independent noise level
    alpha_t = alpha_schedule[k_t]
    z_noisy[:, :, t] = sqrt(alpha_t) * z[:, :, t] + sqrt(1-alpha_t) * noise[:, :, t]
```

---

## 🔑 Key Concepts

### 1. WAN VAE Compression

- **Temporal**: 32 frames → 8 latents (4x compression)
- **Spatial**: 256×256 → 32×32 (8x compression)
- **Channels**: 3 (RGB) → 16 (latent channels)

### 2. Understanding the Noise Schedule: From k to α

The noise level `k` is a discrete timestep (0 to T-1, typically T=1000) that maps to a continuous alpha value `α_t` through the noise schedule.

#### The Schedule Hierarchy

```mermaid
graph LR
    A[k<br/>Noise Level<br/>0 to 999] --> B[β_t<br/>Noise Rate<br/>0.0001 to 0.02]
    B --> C[α_t<br/>Signal Rate<br/>α_t = 1 - β_t]
    C --> D[ᾱ_t<br/>Cumulative<br/>ᾱ_t = ∏ α_i]
    
    style A fill:#fff9c4
    style B fill:#ffe0b2
    style C fill:#ffccbc
    style D fill:#ef9a9a
```

**Step-by-step transformation**:
1. **k** (discrete timestep): 0, 1, 2, ..., 999
2. **β_t** (noise rate): How much noise to add at step t
3. **α_t** (signal retention): How much signal remains (α_t = 1 - β_t)
4. **ᾱ_t** (cumulative product): Combined effect of all steps up to t

#### Mathematical Relationship

```python
# Given k (noise level from 0 to 999)

# Step 1: Create beta schedule
beta = torch.linspace(0.0001, 0.02, 1000)  # Linear schedule
# beta[k] tells us noise rate at timestep k

# Step 2: Calculate alpha (signal retention)
alpha = 1.0 - beta
# alpha[k] = 1 - beta[k]

# Step 3: Cumulative product (total signal after k steps)
alpha_cumprod = torch.cumprod(alpha, dim=0)
# alpha_cumprod[k] = α_0 × α_1 × α_2 × ... × α_k

# Step 4: Use in forward formula
α_t = alpha_cumprod[k]  # This is ᾱ_t
z_t = sqrt(α_t) * z_0 + sqrt(1 - α_t) * ε
```

### 3. Visualizing the Alpha Schedule

```mermaid
graph TB
    subgraph "Noise Schedule Progression"
        K0["k=0<br/>ᾱ=1.000<br/>100% signal<br/>0% noise"]
        K200["k=200<br/>ᾱ≈0.950<br/>95% signal<br/>5% noise"]
        K500["k=500<br/>ᾱ≈0.700<br/>70% signal<br/>30% noise"]
        K800["k=800<br/>ᾱ≈0.200<br/>20% signal<br/>80% noise"]
        K999["k=999<br/>ᾱ≈0.000<br/>0% signal<br/>100% noise"]
    end
    
    K0 --> K200
    K200 --> K500
    K500 --> K800
    K800 --> K999
    
    style K0 fill:#c8e6c9
    style K200 fill:#fff9c4
    style K500 fill:#ffe0b2
    style K800 fill:#ffccbc
    style K999 fill:#ef9a9a
```

**Key insight**: As k increases, ᾱ_t decreases, meaning less original signal and more noise!

### 4. Why k=0 Means Clean

```python
When k=0:
  ᾱ_0 = 1.0  (cumulative product starts at 1.0)
  z_t = √1.0 * z_0 + √(1-1.0) * ε
      = 1.0 * z_0 + 0.0 * ε
      = z_0  # Completely clean!
```

### 5. Example: Different k Values

```mermaid
graph LR
    subgraph "Three Latent Frames"
        F1["Frame 1<br/>k=0<br/>ᾱ=1.0"]
        F2["Frame 2<br/>k=300<br/>ᾱ=0.90"]
        F3["Frame 3<br/>k=700<br/>ᾱ=0.38"]
    end
    
    F1 --> |"z₁ = z₀"| R1["Clean<br/>Context"]
    F2 --> |"z₂ = 0.95·z₀ + 0.32·ε"| R2["Slightly<br/>Noisy"]
    F3 --> |"z₃ = 0.62·z₀ + 0.79·ε"| R3["Very<br/>Noisy"]
    
    style F1 fill:#c8e6c9
    style F2 fill:#fff9c4
    style F3 fill:#ffccbc
    style R1 fill:#c8e6c9
    style R2 fill:#fff9c4
    style R3 fill:#ffccbc
```

### 6. Alpha Schedules: Linear vs Cosine

```python
# Linear schedule (simple)
beta = torch.linspace(0.0001, 0.02, 1000)
# Pros: Simple, fast
# Cons: Adds noise quickly at start

# Cosine schedule (better for video)
s = 0.008
steps = 1000 + 1
x = torch.linspace(0, 1000, steps)
alphas_cumprod = cos²(((x/1000) + s) / (1+s) × π/2)
# Pros: Gradual noise increase, better quality
# Cons: Slightly more complex
```

**Visual comparison** (see script output for actual plot):
```
Linear:   Fast noise increase initially
Cosine:   Gentle curve, more stable training
```

---

## 💻 Code Example

See complete implementation: `yoda/scripts/learning/stage2_forward_process.py`

Key functions:
- `create_beta_schedule()` - Create noise schedule
- `apply_noise_to_latents()` - Apply per-frame noise
- `wan_vae_encode()` - Encode video to latents

---

## 🏗️ Obiwan Integration

### Using WAN VAE

```python
from kenobi.models.wan21.vae.backbones import Wan21VAEBackbone

# Initialize VAE
vae = Wan21VAEBackbone(
    z_channels=16,
    hidden_size=96,
    dim_mult=[1, 2, 4, 4]
)

# Encode
posterior = vae.encode(video, scale)
z = posterior.sample()  # Clean latents

# Apply diffusion forcing noise
z_noisy = apply_noise_per_frame(z, noise_levels, alpha_schedule)

# Decode
video_recon = vae.decode(z_noisy, scale)
```

---

## ✅ Knowledge Check

1. **What happens when α_t = 1.0?**
   - z_t = z_0 (completely clean)

2. **How many latent frames for a 32-frame video in WAN?**
   - 8 latent frames (4x temporal compression)

3. **Can different latent frames have different noise levels?**
   - Yes! That's the core of Diffusion Forcing

---

## ➡️ Next Steps

**Next:** [**Stage 3: History Guidance**](stage3-history-guidance.md)  
Learn how to guide generation using clean latent history.

---

**Implementation Notes**:
- Expand this stage using `diffusion-forcing-transformer/docs/learning-path/stage2-forward-process.md` as reference
- Add code for WAN VAE-specific encoding
- Include visualizations of noised latents
- Demonstrate causal convolution behavior

*Last updated: 2026-01-18*
