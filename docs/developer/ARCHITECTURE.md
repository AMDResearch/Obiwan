# Obiwan Architecture Guide

**Date**: January 18, 2026  
**Version**: 0.3.0  
**Purpose**: Document how holocron components are used by kenobi models

---

## Table of Contents

1. [Overview](#overview)
2. [Package Structure](#package-structure)
3. [DiT Architecture](#dit-architecture)
4. [VAE Architecture](#vae-architecture)
5. [Component Reuse](#component-reuse)
6. [Extension Guide](#extension-guide)

---

## Overview

The Obiwan repository is a **monorepo** containing two related packages:

- **`holocron`**: Reusable neural network components (attention, transformers, VAE modules)
- **`kenobi`**: WAN2.1 text-to-video model implementation using holocron components

This architecture enables **code reuse** across different models while maintaining **clear separation** between generic building blocks and model-specific implementations.

### Design Philosophy

```mermaid
graph TB
    subgraph Kenobi["🎬 Kenobi (WAN2.1 Models)"]
        DiT["DiT Model<br/>(WAN2.1 DiT)"]
        VAE["VAE Model<br/>(WAN2.1 VAE)"]
        T5["T5 Encoder<br/>(Text)"]
    end
    
    subgraph Holocron["📚 Holocron (Reusable Components)"]
        Attention["Attention Plugins<br/>Flash • SDPA • Vanilla"]
        Transformer["DiT Transformer Blocks<br/>Modulation • RoPE"]
        VAEModules["VAE Components<br/>Encoder3d • Decoder3d"]
        Solvers["Flow Matching<br/>DPM • UniPC"]
    end
    
    DiT --> Attention
    DiT --> Transformer
    DiT --> Solvers
    VAE --> Attention
    VAE --> VAEModules
    
    style Kenobi fill:#e3f2fd
    style Holocron fill:#fff3e0
    style DiT fill:#bbdefb
    style VAE fill:#bbdefb
    style T5 fill:#bbdefb
    style Attention fill:#ffe0b2
    style Transformer fill:#ffe0b2
    style VAEModules fill:#ffe0b2
    style Solvers fill:#ffe0b2
```

**Key Principles**:
1. **Holocron**: Pure library - no application logic, fully reusable
2. **Kenobi**: Application-specific - uses holocron to implement WAN2.1
3. **Composability**: Easy to swap components (attention, modulation, etc.)
4. **Extensibility**: New models can reuse holocron components

---

## Package Structure

### Holocron Package Organization

```mermaid
graph LR
    subgraph Holocron["holocron/holocron/"]
        subgraph Modules["modules/"]
            Attention["attention/<br/>• base_attention<br/>• flash_attention<br/>• sdpa_attention<br/>• vanilla_attention"]
            Transformer["transformer/<br/>• dit_block<br/>• dit_attention<br/>• modulation<br/>• feedforward<br/>• layer_norm<br/>• qk_norm"]
            VAE["vae/<br/>• encoder_decoder<br/>• causal_conv<br/>• attention<br/>• residual<br/>• normalization<br/>• resampling"]
            Positional["positional/<br/>• rope"]
        end
        Solvers["solvers/<br/>• flow_dpm_solver<br/>• flow_unipc_solver"]
        Base["base_vae.py<br/>distribution.py"]
    end
    
    style Holocron fill:#fff3e0
    style Modules fill:#ffe0b2
    style Attention fill:#ffcc80
    style Transformer fill:#ffcc80
    style VAE fill:#ffcc80
    style Positional fill:#ffcc80
    style Solvers fill:#ffe0b2
    style Base fill:#ffe0b2
```

### Kenobi Package Organization

```mermaid
graph LR
    subgraph Kenobi["kenobi/"]
        subgraph Models["models/"]
            DiT["dit/<br/>• model.py<br/>• backbones/wan_dit_backbone.py"]
            VAE["vae/<br/>• model.py<br/>• backbones/wan_vae_backbone.py"]
            T5["t5/<br/>• t5.py"]
            Pipeline["want2v.py<br/>(Complete Pipeline)"]
        end
        Configs["configs/<br/>(Hydra)"]
        Training["training/<br/>(PyTorch Lightning)"]
        Utils["utils/<br/>(Utilities)"]
    end
    
    style Kenobi fill:#e3f2fd
    style Models fill:#bbdefb
    style DiT fill:#90caf9
    style VAE fill:#90caf9
    style T5 fill:#90caf9
    style Pipeline fill:#90caf9
    style Configs fill:#bbdefb
    style Training fill:#bbdefb
    style Utils fill:#bbdefb
```

---

## DiT Architecture

### WAN DiT Component Stack

```mermaid
graph TB
    subgraph WanDiT["WanDiTBackbone (kenobi)"]
        Input["Input<br/>Noisy Latent + Text + Timestep"]
        PatchEmbed["Patch Embedding<br/>(3D Conv)"]
        TimeEmbed["Time Embedding<br/>+ Projection"]
        TextEmbed["Text Embedding<br/>(from T5)"]
        
        subgraph Blocks["Transformer Blocks (×32)"]
            GenericBlock["GenericDiTTransformerBlock<br/>(from holocron)"]
            
            subgraph BlockComponents["Block Components"]
                Modulation["AdaLN-Zero Modulation<br/>6 parameters per block"]
                SelfAttn["DiTSelfAttention<br/>+ RoPE3D + QK Norm"]
                CrossAttn["DiTCrossAttention<br/>Text conditioning"]
                FFN["Feed-Forward Network<br/>MLP with GELU"]
            end
        end
        
        Head["Output Head<br/>(AdaLN modulation)"]
        Output["Output<br/>Denoised Latent Prediction"]
    end
    
    Input --> PatchEmbed
    PatchEmbed --> TimeEmbed
    TimeEmbed --> TextEmbed
    TextEmbed --> GenericBlock
    GenericBlock --> Modulation
    GenericBlock --> SelfAttn
    GenericBlock --> CrossAttn
    GenericBlock --> FFN
    Blocks --> Head
    Head --> Output
    
    style WanDiT fill:#e3f2fd
    style Input fill:#fff9c4
    style Output fill:#c8e6c9
    style Blocks fill:#bbdefb
    style GenericBlock fill:#90caf9
    style BlockComponents fill:#64b5f6
    style Modulation fill:#42a5f5
    style SelfAttn fill:#42a5f5
    style CrossAttn fill:#42a5f5
    style FFN fill:#42a5f5
```

### DiT Data Flow

```mermaid
sequenceDiagram
    participant Input as Noisy Latent
    participant Patch as Patch Embedding
    participant Time as Time Embedding
    participant Block as DiT Block (×32)
    participant Attn as Attention (Pluggable)
    participant Head as Output Head
    participant Output as Prediction
    
    Input->>Patch: [B, 16, T, H, W]
    Patch->>Time: [B, L, dim]
    Note over Time: Add timestep info
    Time->>Block: [B, L, dim] + conditioning
    
    loop 32 Transformer Blocks
        Block->>Attn: Apply AdaLN modulation
        Attn->>Attn: Self-Attention (Flash/SDPA/Vanilla)
        Note over Attn: With RoPE3D + QK Norm
        Attn->>Block: + Cross-Attention (text)
        Block->>Block: + FFN
    end
    
    Block->>Head: [B, L, dim]
    Head->>Output: [B, L, out_dim]
    Note over Output: Unpatchify to video
```

### Attention Plugin System

```mermaid
graph LR
    subgraph DiTBlock["DiT Transformer Block"]
        Input[/"Query, Key, Value"/]
        Router["Attention Router<br/>(attention_type)"]
    end
    
    subgraph Plugins["Attention Plugins (holocron)"]
        Flash["FlashAttentionPlugin<br/>⚡ Fastest<br/>Memory efficient"]
        SDPA["SDPAttentionPlugin<br/>🔧 Compatible<br/>PyTorch native"]
        Vanilla["VanillaAttentionPlugin<br/>🐛 Debug-friendly<br/>Standard impl"]
    end
    
    Input --> Router
    Router -->|attention_type='flash'| Flash
    Router -->|attention_type='sdpa'| SDPA
    Router -->|attention_type='vanilla'| Vanilla
    
    Flash --> Output[/"Attention Output"/]
    SDPA --> Output
    Vanilla --> Output
    
    style DiTBlock fill:#e3f2fd
    style Plugins fill:#fff3e0
    style Flash fill:#c8e6c9
    style SDPA fill:#fff9c4
    style Vanilla fill:#ffccbc
```

### Modulation Strategy: AdaLN-Zero

```mermaid
graph TB
    subgraph ModulationFlow["AdaLN-Zero Modulation (WAN2.1)"]
        TimeEmbed["Timestep Embedding<br/>[B, dim]"]
        ModProj["Modulation Projection<br/>Linear(dim, 6×dim)"]
        
        subgraph Params["6 Parameters per Block"]
            Scale1["scale_self_attn<br/>shift_self_attn"]
            Gate1["gate_self_attn"]
            Scale2["scale_ffn<br/>shift_ffn"]
            Gate2["gate_ffn"]
        end
        
        subgraph Application["Application"]
            SelfAttn["Self-Attention<br/>x + gate₁ × attn(norm(x)×(1+scale₁)+shift₁)"]
            FFN["Feed-Forward<br/>x + gate₂ × ffn(norm(x)×(1+scale₂)+shift₂)"]
        end
    end
    
    TimeEmbed --> ModProj
    ModProj --> Scale1
    ModProj --> Gate1
    ModProj --> Scale2
    ModProj --> Gate2
    
    Scale1 --> SelfAttn
    Gate1 --> SelfAttn
    Scale2 --> FFN
    Gate2 --> FFN
    
    style ModulationFlow fill:#e3f2fd
    style Params fill:#bbdefb
    style Application fill:#90caf9
```

---

## VAE Architecture

### WAN VAE Component Stack

```mermaid
graph TB
    subgraph Encoding["ENCODING PATH"]
        InputVideo["Input Video<br/>[B, 3, T, H, W]"]
        
        subgraph Encoder["Encoder3d (holocron)"]
            InitConv["CausalConv3d 3×3×3"]
            
            subgraph Stage1["Stage 1"]
                Res1["ResidualBlock ×2<br/>RMSNorm + CausalConv3d"]
                Down1["Downsample 2×2<br/>(spatial)"]
            end
            
            subgraph Stage2["Stage 2"]
                Res2["ResidualBlock ×2"]
                Down2["Downsample 2×2<br/>(spatial + temporal)"]
            end
            
            subgraph Stage3["Stage 3"]
                Res3["ResidualBlock ×2"]
                Down3["Downsample 2×2<br/>(spatial + temporal)"]
                Attn["AttentionBlock<br/>Spatial per-frame"]
            end
        end
        
        Conv1["CausalConv3d 1×1<br/>To parameters"]
        Dist["DiagonalGaussianDistribution<br/>(holocron)<br/>Sample z ~ N(μ, σ²)"]
    end
    
    subgraph Latent["LATENT SPACE"]
        Z["Latent z<br/>[B, 16, T//4, H//8, W//8]"]
    end
    
    subgraph Decoding["DECODING PATH"]
        Conv2["CausalConv3d 1×1"]
        
        subgraph Decoder["Decoder3d (holocron)"]
            subgraph DStage1["Stage 1"]
                DAttn["AttentionBlock"]
                DRes1["ResidualBlock ×2"]
                Up1["Upsample 2×2<br/>(spatial + temporal)"]
            end
            
            subgraph DStage2["Stage 2"]
                DRes2["ResidualBlock ×2"]
                Up2["Upsample 2×2<br/>(spatial + temporal)"]
            end
            
            subgraph DStage3["Stage 3"]
                DRes3["ResidualBlock ×2"]
                Up3["Upsample 2×2<br/>(spatial)"]
            end
            
            OutConv["CausalConv3d 3×3×3"]
        end
        
        OutputVideo["Output Video<br/>[B, 3, T, H, W]"]
    end
    
    InputVideo --> InitConv
    InitConv --> Res1 --> Down1
    Down1 --> Res2 --> Down2
    Down2 --> Res3 --> Down3 --> Attn
    Attn --> Conv1 --> Dist
    Dist --> Z
    Z --> Conv2
    Conv2 --> DAttn --> DRes1 --> Up1
    Up1 --> DRes2 --> Up2
    Up2 --> DRes3 --> Up3
    Up3 --> OutConv --> OutputVideo
    
    style Encoding fill:#e1f5fe
    style Latent fill:#fff9c4
    style Decoding fill:#f3e5f5
    style Encoder fill:#b3e5fc
    style Decoder fill:#e1bee7
    style Stage1 fill:#81d4fa
    style Stage2 fill:#81d4fa
    style Stage3 fill:#81d4fa
    style DStage1 fill:#ce93d8
    style DStage2 fill:#ce93d8
    style DStage3 fill:#ce93d8
```

### VAE Data Flow with Feature Caching

```mermaid
sequenceDiagram
    participant Input as Input Video
    participant Cache as Feature Cache
    participant Encoder as Encoder3d
    participant Conv as CausalConv3d
    participant Latent as Latent Space
    participant Decoder as Decoder3d
    participant Output as Output Video
    
    Note over Input: [B, 3, T, H, W]
    Input->>Encoder: Chunk 1 (frames 0-3)
    Encoder->>Conv: Pass through stages
    Conv->>Cache: Store features
    Conv->>Latent: Encode to z₁
    
    Input->>Encoder: Chunk 2 (frames 4-7)
    Cache->>Conv: Retrieve cached features
    Note over Conv: Temporal causality preserved
    Encoder->>Conv: Pass through stages
    Conv->>Cache: Update cache
    Conv->>Latent: Encode to z₂
    
    Note over Latent: [B, 16, T//4, H//8, W//8]
    
    Latent->>Decoder: Decode z₁ (frame-by-frame)
    Cache->>Decoder: Use cached features
    Decoder->>Output: Upsample to frame 0-7
    
    Latent->>Decoder: Decode z₂
    Cache->>Decoder: Use cached features
    Decoder->>Output: Upsample to frame 8-15
    
    Note over Output: [B, 3, T, H, W]
```

### CausalConv3d with Temporal Caching

```mermaid
graph LR
    subgraph CausalConv["CausalConv3d Operation"]
        subgraph Current["Current Chunk"]
            Frame1["Frame t"]
            Frame2["Frame t+1"]
            Frame3["Frame t+2"]
        end
        
        subgraph Cache["Cached Features"]
            CachedF["Previous frames<br/>(temporal padding)"]
        end
        
        subgraph Padding["Temporal Padding"]
            Pad["Pad with cached<br/>features (not zeros!)"]
        end
        
        Conv["3D Convolution<br/>kernel_size=(3,3,3)"]
        
        subgraph Output["Output + Cache Update"]
            Out["Convolved features"]
            NewCache["Cache for next chunk"]
        end
    end
    
    CachedF --> Pad
    Frame1 --> Pad
    Frame2 --> Pad
    Frame3 --> Pad
    Pad --> Conv
    Conv --> Out
    Conv --> NewCache
    
    style CausalConv fill:#e3f2fd
    style Current fill:#bbdefb
    style Cache fill:#fff9c4
    style Padding fill:#ffe0b2
    style Output fill:#c8e6c9
```

---

## Component Reuse

### Shared Components Across Models

```mermaid
graph TB
    subgraph DiT["DiT Model"]
        DiTAttn["Multi-head Attention<br/>+ RoPE3D + QK Norm"]
        DiTNorm["RMSNorm / LayerNorm"]
        DiTFFN["Feed-Forward Network"]
    end
    
    subgraph VAE["VAE Model"]
        VAEAttn["Spatial Attention<br/>Per-frame"]
        VAENorm["RMSNorm"]
        VAEConv["CausalConv3d"]
    end
    
    subgraph Shared["Shared Holocron Components"]
        AttentionPlugins["Attention Plugins<br/>Flash • SDPA • Vanilla"]
        Normalization["Normalization<br/>RMSNorm • LayerNorm"]
        Positional["Positional Encodings<br/>RoPE 1D/3D"]
    end
    
    DiTAttn -.->|uses| AttentionPlugins
    DiTNorm -.->|uses| Normalization
    VAEAttn -.->|uses| AttentionPlugins
    VAENorm -.->|uses| Normalization
    DiTAttn -.->|uses| Positional
    
    style DiT fill:#e3f2fd
    style VAE fill:#f3e5f5
    style Shared fill:#fff3e0
    style AttentionPlugins fill:#ffe0b2
    style Normalization fill:#ffe0b2
    style Positional fill:#ffe0b2
```

### Component Dependency Graph

```mermaid
graph TB
    subgraph Kenobi["Kenobi (Application)"]
        WanDiT["WanDiTBackbone"]
        WanVAE["Wan21VAEBackbone"]
        WANT2V["WANT2V Pipeline"]
    end
    
    subgraph HolocronTransformer["Holocron: Transformer"]
        GenericDiT["GenericDiTTransformerBlock"]
        DiTAttn["DiTSelfAttention<br/>DiTCrossAttention"]
        Modulation["Modulation Plugins<br/>AdaLN-Zero • AdaLN-Single"]
        FFN["FeedForward"]
        Norm["LayerNorm • RMSNorm • QKNorm"]
    end
    
    subgraph HolocronVAE["Holocron: VAE"]
        Encoder["Encoder3d"]
        Decoder["Decoder3d"]
        CausalConv["CausalConv3d"]
        Residual["ResidualBlock"]
        VAEAttn["AttentionBlock"]
    end
    
    subgraph HolocronAttention["Holocron: Attention"]
        Flash["FlashAttentionPlugin"]
        SDPA["SDPAttentionPlugin"]
        Vanilla["VanillaAttentionPlugin"]
    end
    
    subgraph HolocronOther["Holocron: Other"]
        RoPE["RoPE 1D/3D"]
        Solvers["Flow Matching Solvers"]
        Distribution["DiagonalGaussianDistribution"]
    end
    
    WANT2V --> WanDiT
    WANT2V --> WanVAE
    WANT2V --> Solvers
    
    WanDiT --> GenericDiT
    GenericDiT --> DiTAttn
    GenericDiT --> Modulation
    GenericDiT --> FFN
    GenericDiT --> Norm
    DiTAttn --> Flash
    DiTAttn --> SDPA
    DiTAttn --> Vanilla
    DiTAttn --> RoPE
    
    WanVAE --> Encoder
    WanVAE --> Decoder
    WanVAE --> CausalConv
    WanVAE --> Distribution
    Encoder --> Residual
    Encoder --> VAEAttn
    Decoder --> Residual
    Decoder --> VAEAttn
    VAEAttn --> SDPA
    
    style Kenobi fill:#e3f2fd
    style HolocronTransformer fill:#fff3e0
    style HolocronVAE fill:#fff3e0
    style HolocronAttention fill:#fff3e0
    style HolocronOther fill:#fff3e0
```

---

## Extension Guide

### Adding a New DiT Architecture

Example: Implementing PixArt-style DiT using holocron components

```python
# In kenobi/models/wan21/dit/backbones/pixart_dit_backbone.py
from holocron.modules.transformer import GenericDiTTransformerBlock

class PixArtDiTBackbone(nn.Module):
    def __init__(self, dim=1152, num_layers=28, ...):
        self.blocks = nn.ModuleList([
            GenericDiTTransformerBlock(
                dim=dim,
                num_heads=16,
                ffn_dim=dim * 4,
                modulation_type='adaln_single',  # PixArt uses AdaLN-Single
                attention_type='flash',
                use_cross_attn=True,
                use_rope=False,  # PixArt uses learned pos embeddings
                ...
            ) for _ in range(num_layers)
        ])
```

**Modulation Strategy Comparison**:

```mermaid
graph LR
    subgraph Strategies["DiT Modulation Strategies"]
        WAN["WAN / OpenSora<br/>AdaLN-Zero<br/>6 params per block"]
        PixArt["PixArt<br/>AdaLN-Single<br/>3 params shared"]
        SD3["Stable Diffusion 3<br/>MMDiT<br/>12 params dual stream"]
    end
    
    subgraph Implementation["Holocron Implementation"]
        Base["BaseModulation"]
        Zero["AdaLNZeroModulation"]
        Single["AdaLNSingleModulation"]
        MM["MMDiTModulation<br/>(extensible)"]
    end
    
    WAN -.->|implements| Zero
    PixArt -.->|implements| Single
    SD3 -.->|can implement| MM
    Zero --> Base
    Single --> Base
    MM --> Base
    
    style Strategies fill:#e3f2fd
    style Implementation fill:#fff3e0
```

### Adding a New Attention Backend

```mermaid
graph TB
    subgraph Custom["Custom Attention Plugin"]
        Implement["Implement CustomAttentionPlugin"]
        Inherit["Inherit from BaseAttention"]
        Methods["Implement forward()"]
        Register["Register in attention factory"]
    end
    
    subgraph Integration["Integration"]
        Factory["attention_factory.register('custom', CustomAttentionPlugin)"]
        Usage["Use in DiT/VAE<br/>attention_type='custom'"]
    end
    
    subgraph Result["Result"]
        Pluggable["Pluggable across all models<br/>DiT and VAE can both use it"]
    end
    
    Implement --> Inherit --> Methods --> Register
    Register --> Factory --> Usage --> Pluggable
    
    style Custom fill:#e3f2fd
    style Integration fill:#fff3e0
    style Result fill:#c8e6c9
```

Example implementation:

```python
# In holocron/modules/attention/custom_attention.py
from holocron.modules.attention.base_attention import BaseAttention

class CustomAttentionPlugin(BaseAttention):
    """Custom attention implementation."""
    
    def __init__(self, dim, num_heads, dropout=0.0):
        super().__init__(dim, num_heads, dropout)
        # Custom initialization
    
    def forward(self, q, k, v, mask=None):
        # Custom attention logic
        # Must return: [B, num_heads, L, head_dim]
        pass

# Register in factory
from holocron.modules.attention import attention_factory
attention_factory.register('custom', CustomAttentionPlugin)

# Use in DiT
dit_block = GenericDiTTransformerBlock(
    ...,
    attention_type='custom'  # Use custom attention
)
```

### Architecture Extension Flowchart

```mermaid
flowchart TD
    Start["Want to add new model?"]
    
    Decision1{"Transformer-based<br/>(DiT)?"}
    Decision2{"VAE-based?"}
    Decision3{"Custom architecture?"}
    
    UseDiT["Use GenericDiTTransformerBlock"]
    SelectMod["Select modulation strategy"]
    SelectAttn["Select attention type"]
    
    UseVAE["Use Encoder3d/Decoder3d"]
    ConfigLayers["Configure stages & blocks"]
    
    UseComponents["Reuse holocron components"]
    BuildCustom["Build custom model"]
    
    Result["Implement in kenobi/models/"]
    
    Start --> Decision1
    Decision1 -->|Yes| UseDiT
    Decision1 -->|No| Decision2
    
    UseDiT --> SelectMod
    SelectMod --> SelectAttn
    SelectAttn --> Result
    
    Decision2 -->|Yes| UseVAE
    Decision2 -->|No| Decision3
    
    UseVAE --> ConfigLayers
    ConfigLayers --> Result
    
    Decision3 -->|Reuse components| UseComponents
    Decision3 -->|Fully custom| BuildCustom
    
    UseComponents --> Result
    BuildCustom --> Result
    
    style Start fill:#fff9c4
    style Decision1 fill:#ffe0b2
    style Decision2 fill:#ffe0b2
    style Decision3 fill:#ffe0b2
    style Result fill:#c8e6c9
```

---

## Summary

### Key Takeaways

```mermaid
mindmap
  root((Obiwan<br/>Architecture))
    Holocron
      Reusable Components
      Attention Plugins
      Transformer Blocks
      VAE Modules
      100% Generic
    Kenobi
      WAN2.1 Implementation
      Uses Holocron
      Application Specific
      Configs & Training
    Benefits
      Code Reuse
      Maintainability
      Flexibility
      Clear Separation
    Features
      Pluggable Attention
      Modulation Strategies
      Checkpoint Compatible
      Extensible Design
```

### Component Hierarchy

```mermaid
graph TB
    subgraph Level1["Application Layer"]
        WANT2V["WANT2V Pipeline<br/>Text-to-Video Generation"]
    end
    
    subgraph Level2["Model Layer (Kenobi)"]
        WanDiT["WAN2.1 DiT"]
        WanVAE["WAN2.1 VAE"]
        T5["T5 Encoder"]
    end
    
    subgraph Level3["Component Layer (Holocron)"]
        GenericDiT["GenericDiTTransformerBlock"]
        Encoder3d["Encoder3d"]
        Decoder3d["Decoder3d"]
    end
    
    subgraph Level4["Primitive Layer (Holocron)"]
        Attention["Attention Plugins"]
        Modulation["Modulation"]
        FFN["Feed-Forward"]
        Conv["CausalConv3d"]
        Residual["ResidualBlock"]
    end
    
    WANT2V --> WanDiT
    WANT2V --> WanVAE
    WANT2V --> T5
    
    WanDiT --> GenericDiT
    WanVAE --> Encoder3d
    WanVAE --> Decoder3d
    
    GenericDiT --> Attention
    GenericDiT --> Modulation
    GenericDiT --> FFN
    
    Encoder3d --> Conv
    Encoder3d --> Residual
    Decoder3d --> Conv
    Decoder3d --> Residual
    
    style Level1 fill:#c8e6c9
    style Level2 fill:#bbdefb
    style Level3 fill:#ffe0b2
    style Level4 fill:#ffccbc
```

### Benefits Summary

| Aspect | Description | Impact |
|--------|-------------|--------|
| **Code Reuse** | Single source of truth for attention, transformers, VAE | Reduced duplication, easier maintenance |
| **Maintainability** | Bug fixes in holocron benefit all models | Fewer bugs, faster fixes |
| **Flexibility** | Easy to swap attention backends, modulation | Quick experimentation |
| **Clarity** | Clear separation: generic vs. model-specific | Better code organization |
| **Extensibility** | New models reuse holocron components | Faster development |
| **Compatibility** | 100% checkpoint compatibility maintained | Zero migration pain |

### Further Reading

- **DiT Implementation**: `kenobi/models/wan21/dit/backbones/wan_dit_backbone.py`
- **VAE Implementation**: `kenobi/models/wan21/vae/backbones/wan_vae_backbone.py`
- **Generic DiT Block**: `holocron/modules/transformer/dit_block.py`
- **VAE Components**: `holocron/modules/vae/`
- **Main README**: `README.md` - Project overview
- **Holocron README**: `holocron/README.md` - Component documentation

---

**Version History**:
- v0.3.0 (2026-01-18): Initial architecture documentation with Mermaid diagrams
