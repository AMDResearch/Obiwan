# WAN2.1 Diffusion Transformer Architecture - 1.3B Model

## Executive Summary

This document provides a comprehensive architectural analysis of the **WAN2.1 1.3B parameter Diffusion Transformer (DiT)** model. The WAN2.1 DiT is a state-of-the-art video generation model based on Flow Matching and Diffusion Transformers, capable of generating high-quality videos from text prompts.

The 1.3B model uses a transformer architecture with 30 layers, processing video latents through a series of self-attention and cross-attention operations. Text conditioning is applied via **cross-attention** at every transformer block, where video features serve as queries and text features (from T5-XXL encoder) serve as keys and values.

### Key Architectural Highlights

- **30 transformer blocks** with self-attention, cross-attention, and feed-forward networks
- **Text conditioning via cross-attention**: Text features from T5 are cross-attended with video features in every block
- **3D Rotary Position Embeddings (RoPE)**: Captures temporal and spatial relationships in video
- **Adaptive Layer Normalization (AdaLN)**: Time-step conditioning through modulation
- **Flash Attention**: Efficient attention computation for long sequences
- **Patch-based processing**: Videos are divided into 3D patches (1×2×2)

---

## Table of Contents

### Core Documentation

1. **[Conceptual Overview](./dit_conceptual_overview.md)**
   - High-level architecture and data flow
   - Input/output transformations
   - Key components overview
   - Progressive mermaid diagrams from input to output

2. **[Detailed Components](./dit_detailed_components.md)**
   - WanAttentionBlock deep dive
   - Self-attention mechanism with RoPE
   - Cross-attention architecture
   - Feed-forward networks
   - Normalization layers (RMSNorm, LayerNorm)
   - Modulation mechanism (AdaLN)

3. **[Text Conditioning Mechanism](./dit_text_conditioning.md)** ⭐
   - **How text conditioning works** (answers your key question)
   - Cross-attention implementation (`WanT2VCrossAttention`)
   - Text embedding pipeline: T5 → Projection → Cross-attention
   - Where and how text features are integrated
   - Query (video) vs Key/Value (text) roles
   - Code implementation details

4. **[Mathematical Formulations](./dit_mathematical_formulations.md)**
   - Self-attention equations with RoPE
   - Cross-attention mathematics
   - RMSNorm and LayerNorm formulas
   - Adaptive Layer Normalization (AdaLN)
   - Sinusoidal time embeddings
   - 3D RoPE for video (temporal + spatial)

5. **[Parameters and Tensor Shapes](./dit_parameters_and_shapes.md)**
   - Complete parameter count breakdown
   - Tensor shape transformations through the network
   - Memory footprint analysis
   - 1.3B vs 14B comparison table
   - Example walkthrough (832×480, 81 frames)

6. **[Code Walkthrough](./dit_code_walkthrough.md)**
   - Annotated code from `wan/modules/model.py`
   - Flash attention implementation
   - Forward pass step-by-step
   - Configuration reference

---

## Quick Reference: 1.3B Model Specifications

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Model Size** | 1.3 Billion | Total trainable parameters |
| **Hidden Dimension** | 1536 | Main transformer hidden size |
| **FFN Dimension** | 8960 | Feed-forward network intermediate size |
| **Number of Layers** | 30 | Transformer blocks |
| **Attention Heads** | 12 | Multi-head attention |
| **Head Dimension** | 128 | Dimension per attention head (1536 / 12) |
| **Text Sequence Length** | 512 | Maximum text tokens from T5 |
| **Text Encoder** | T5-XXL | UMT5-XXL encoder |
| **Text Embedding Dim** | 4096 | T5 output dimension (projected to 1536) |
| **Patch Size** | (1, 2, 2) | Temporal × Height × Width |
| **Input Channels** | 16 | VAE latent channels |
| **Output Channels** | 16 | VAE latent channels |
| **Positional Encoding** | 3D RoPE | Rotary embeddings for video |
| **QK Normalization** | RMSNorm | Query/Key normalization |
| **Cross-Attn Norm** | LayerNorm | Cross-attention normalization |
| **Precision** | BFloat16 | Default parameter dtype |
| **Supported Resolutions** | 480P | 832×480 or 480×832 |
| **Frame Count** | 81 | Default (4n+1 format) |

---

## High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph Input["Input Stage"]
        A[Video Latents<br/>16 channels, F×H×W] --> B[3D Patch Embedding<br/>Conv3D stride=1,2,2]
        C[Text Prompt] --> D[T5-XXL Encoder<br/>4096 dim]
        E[Timestep t] --> F[Sinusoidal Embedding<br/>256 dim]
    end
    
    subgraph Embeddings["Embedding Processing"]
        B --> G[Patch Tokens<br/>B×L×1536]
        D --> H[Text Embedding MLP<br/>4096→1536→1536]
        F --> I[Time Embedding MLP<br/>256→1536→1536]
        I --> J[Time Projection<br/>1536→9216<br/>6 modulation params]
    end
    
    subgraph Transformer["Transformer Backbone (30 Blocks)"]
        G --> K[Block 1]
        H --> K
        J --> K
        K --> L[Block 2]
        H --> L
        J --> L
        L --> M[...]
        M --> N[Block 30]
        H --> N
        J --> N
    end
    
    subgraph Block["Single Transformer Block"]
        direction TB
        B1[Input x] --> B2[LayerNorm + Modulation]
        B2 --> B3[Self-Attention + RoPE]
        B3 --> B4[Residual + Modulation]
        B4 --> B5[Cross-Attention<br/>Q: video, K/V: text]
        B5 --> B6[Residual]
        B6 --> B7[LayerNorm + Modulation]
        B7 --> B8[FFN 1536→8960→1536]
        B8 --> B9[Residual + Modulation]
    end
    
    subgraph Output["Output Stage"]
        N --> O[LayerNorm + Modulation]
        O --> P[Linear Head<br/>1536→64]
        P --> Q[Unpatchify]
        Q --> R[Denoised Latents<br/>16 channels, F×H×W]
    end
    
    style Block fill:#f9f9f9,stroke:#333,stroke-width:2px
    style A fill:#e1f5ff
    style C fill:#e1f5ff
    style E fill:#e1f5ff
    style R fill:#ffe1e1
```

---

## Text Conditioning: Quick Answer

**Question: How is text conditioning applied? Are features cross-attended with main activations?**

**Answer: YES, text features are cross-attended with video activations in every transformer block.**

### Key Points

1. **Location**: Cross-attention happens in every one of the 30 transformer blocks
2. **Implementation**: `WanT2VCrossAttention` class (lines 162-184 in `model.py`)
3. **Mechanism**:
   - **Query (Q)**: Projected from video/image features
   - **Key (K)**: Projected from text features (T5 embeddings)
   - **Value (V)**: Projected from text features (T5 embeddings)
4. **Execution Order** (in each block):
   - Self-attention (video attends to itself)
   - **Cross-attention (video queries text)**
   - Feed-forward network
5. **Text Flow**:
   ```
   Text Prompt → T5-XXL Encoder (4096 dim) 
              → MLP Projection (1536 dim)
              → Cross-Attention K/V (repeated in all 30 blocks)
   ```

See [Text Conditioning Mechanism](./dit_text_conditioning.md) for detailed explanation with code and diagrams.

---

## Memory and Performance

### Single GPU Memory (1.3B Model, 480P)

| Configuration | VRAM Usage | Notes |
|---------------|------------|-------|
| Base | ~8.19 GB | Without optimizations |
| With `--offload_model` | ~7.0 GB | Offload between forwards |
| With `--offload_model --t5_cpu` | ~6-7 GB | T5 on CPU |

### Computation

- **FLOPs**: ~300 TFLOPs per video (81 frames, 832×480)
- **Bottlenecks**: Attention computation on long sequences (F×H×W tokens)

---

## Comparison: 1.3B vs 14B Models

| Aspect | 1.3B Model | 14B Model |
|--------|-----------|-----------|
| Hidden Dim | 1536 | 5120 |
| FFN Dim | 8960 | 13824 |
| Num Heads | 12 | 40 |
| Head Dim | 128 | 128 |
| Num Layers | 30 | 40 |
| Parameters | ~1.3B | ~14B |
| Resolutions | 480P | 480P, 720P |
| Memory (single GPU) | ~6-8 GB | ~24+ GB (480P) |

---

## Architecture Design Principles

### 1. Flow Matching Framework
The model uses **Flow Matching** rather than traditional DDPM diffusion:
- Learns to predict velocity fields
- More stable training
- Fewer sampling steps needed

### 2. Spatial-Temporal Attention
- **Self-attention**: Captures correlations within video (all frames, all positions)
- **3D RoPE**: Separate rotary embeddings for time, height, width dimensions
- **Flash Attention**: Efficient O(N) memory attention for long sequences

### 3. Hierarchical Conditioning
- **Timestep conditioning**: Via AdaLN modulation (affects normalization scales/shifts)
- **Text conditioning**: Via cross-attention (affects content generation)
- Both applied at every transformer block

### 4. Efficient Video Processing
- **Patch-based**: Reduces sequence length by 4× (1×2×2 patches)
- **Variable length support**: Dynamic masking for different video lengths
- **Mixed precision**: BFloat16 for efficiency, Float32 for stability-critical ops

---

## Usage Context

This 1.3B model is designed for:
- **Consumer-grade GPUs**: about 8 GB of VRAM at reduced settings and about 12 GB at the default 832×480 (see the Hardware section of the top-level README)
- **480P video generation**: 832×480 or 480×832 resolution
- **Text-to-Video (T2V)**: Primary task
- **Fast iteration**: Smaller model for rapid experimentation

For detailed implementation, mathematical derivations, and code examples, please refer to the linked documents in the table of contents above.

---

**Related Files:**
- Source: `wan/modules/model.py`
- Config: `wan/configs/wan_t2v_1_3B.py`
- Attention: `wan/modules/attention.py`

**Last Updated**: 2025-11-05
