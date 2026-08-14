"""Configuration utilities for Kenobi using Hydra and OmegaConf.

This module provides structured configuration dataclasses and utilities for
managing model configurations with Hydra.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf, DictConfig


@dataclass
class DiTConfig:
    """Configuration for Diffusion Transformer model."""
    
    # Model architecture
    dim: int = 1536
    num_layers: int = 30
    num_heads: int = 12
    ffn_dim: int = 8960
    freq_dim: int = 256
    dropout: float = 0.0
    window_size: Tuple[int, int] = (-1, -1)
    qk_norm: bool = True
    cross_attn_norm: bool = True
    
    # Input/output dimensions
    in_channels: int = 16
    out_channels: int = 16
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    
    # Text conditioning
    text_dim: int = 4096
    text_len: int = 512
    cross_attention: bool = True
    
    # Diffusion settings
    num_train_timesteps: int = 1000
    
    # Spatial/temporal dimensions
    temporal_length: int = 16
    resolution: int = 256
    
    # Model loading
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    model_path: Optional[str] = None
    load_weights: bool = True
    
    # Device settings
    device: str = "cuda"
    device_id: int = 0
    precision: str = "float32"


@dataclass
class VAEConfig:
    """Configuration for VAE model."""
    
    # Model architecture
    z_channels: int = 16
    hidden_size: int = 96
    deterministic: bool = False
    
    # Dimensions
    temporal_length: int = 17
    resolution: int = 256
    vae_stride: Tuple[int, int, int] = (4, 8, 8)
    
    # Processing options
    chunk_size: int = 4
    use_cache: bool = True
    
    # Model loading
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    model_path: Optional[str] = None
    load_weights: bool = True
    
    # Device settings
    device: str = "cuda"
    device_id: int = 0
    precision: str = "float16"


@dataclass
class T5Config:
    """Configuration for T5 encoder model."""
    
    # Model settings
    text_len: int = 512
    
    # Model loading
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    checkpoint_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    
    # Device settings
    device: str = "cpu"  # T5 typically runs on CPU to save VRAM
    device_id: int = 0
    precision: str = "bfloat16"


@dataclass
class PipelineConfig:
    """Configuration for complete WANT2V pipeline."""
    
    # Sub-model configs
    dit: DiTConfig = field(default_factory=DiTConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    t5: T5Config = field(default_factory=T5Config)
    
    # Pipeline settings
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B"
    checkpoint_dir: Optional[str] = None
    
    # Generation defaults
    sample_neg_prompt: str = (
        '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，'
        '整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，'
        '画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，'
        '静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'
    )
    
    # Device settings
    device: str = "cuda"
    device_id: int = 0
    precision: str = "float32"
    t5_precision: str = "bfloat16"
    t5_device: str = "cpu"


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""
    name: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""
    name: str = "cosine"
    warmup_steps: int = 1000
    total_steps: int = 100000
    min_lr: float = 1e-6


@dataclass
class TrainingConfig:
    """Configuration for training."""
    
    # Model config
    model: DiTConfig = field(default_factory=DiTConfig)
    
    # Optimizer and scheduler
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    
    # Training settings
    batch_size: int = 1
    num_epochs: int = 100
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Checkpointing
    checkpoint_every: int = 5000
    checkpoint_dir: str = "checkpoints"
    resume_from: Optional[str] = None
    
    # Logging
    log_every: int = 100
    eval_every: int = 1000
    save_samples_every: int = 5000
    
    # Distributed training
    num_gpus: int = 1
    strategy: str = "ddp"  # "ddp", "fsdp", etc.
    precision: str = "16-mixed"  # "32", "16-mixed", "bf16-mixed"
    
    # Data settings
    data_path: Optional[str] = None
    num_workers: int = 4
    
    # EMA settings
    use_ema: bool = True
    ema_decay: float = 0.9999


def register_configs() -> None:
    """Register all structured configs with Hydra ConfigStore."""
    cs = ConfigStore.instance()
    
    # Register model configs (dit/vae/t5 live under model/pipeline/)
    cs.store(group="model/pipeline/dit", name="base", node=DiTConfig)
    cs.store(group="model/pipeline/vae", name="base", node=VAEConfig)
    cs.store(group="model/pipeline/t5", name="base", node=T5Config)
    cs.store(group="model/pipeline", name="base", node=PipelineConfig)
    
    # Register training configs
    cs.store(group="training", name="base", node=TrainingConfig)
    cs.store(group="optimizer", name="base", node=OptimizerConfig)
    cs.store(group="scheduler", name="base", node=SchedulerConfig)


def load_config(
    config_path: str,
    config_name: str,
    overrides: Optional[List[str]] = None
) -> DictConfig:
    """Load a configuration using Hydra.
    
    Args:
        config_path: Path to the config directory
        config_name: Name of the config file (without .yaml)
        overrides: List of config overrides (e.g., ["model.dim=2048"])
        
    Returns:
        Loaded configuration as DictConfig
        
    Example:
        >>> cfg = load_config("kenobi/configs", "model/want2v_t2v_1.3b")
        >>> print(cfg.dit.dim)
        1536
    """
    from hydra import initialize_config_dir, compose
    from hydra.core.global_hydra import GlobalHydra
    
    # Clear any existing Hydra instance
    GlobalHydra.instance().clear()
    
    # Convert to absolute path
    config_path = str(Path(config_path).resolve())
    
    # Initialize Hydra with the config directory
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    
    return cfg


def save_config(cfg: DictConfig, path: str) -> None:
    """Save a configuration to a YAML file.
    
    Args:
        cfg: Configuration to save
        path: Output file path
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)


def merge_configs(base_cfg: DictConfig, override_cfg: DictConfig) -> DictConfig:
    """Merge two configurations with override taking precedence.
    
    Args:
        base_cfg: Base configuration
        override_cfg: Override configuration
        
    Returns:
        Merged configuration
    """
    return OmegaConf.merge(base_cfg, override_cfg)


def config_to_dict(cfg: DictConfig) -> dict:
    """Convert OmegaConf DictConfig to regular Python dict.
    
    Args:
        cfg: Configuration to convert
        
    Returns:
        Regular Python dictionary
    """
    return OmegaConf.to_container(cfg, resolve=True)


# Register configs on module import
register_configs()
