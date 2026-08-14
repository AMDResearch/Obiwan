"""
Utilities for Wan2.1 model integration with Diffusion Forcing Transformers.
"""

import subprocess
from pathlib import Path
from typing import Optional, Union
import torch
from huggingface_hub import snapshot_download
from kenobi.utils.print_utils import cyan
from kenobi.utils.distributed_utils import rank_zero_print, is_rank_zero


def download_wan21_model(
    model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
    local_dir: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    force_download: bool = False,
) -> Path:
    """
    Download Wan2.1 model from HuggingFace Hub.
    
    Args:
        model_id: HuggingFace model identifier
        local_dir: Local directory to save the model
        cache_dir: Cache directory for HuggingFace downloads
        force_download: Whether to force re-download
        
    Returns:
        Path to the downloaded model directory
    """
    if local_dir is None:
        local_dir = Path("models") / "wan21" / model_id.split("/")[-1]
    
    local_dir = Path(local_dir)
    
    if not force_download and local_dir.exists() and any(local_dir.iterdir()):
        if is_rank_zero():
            rank_zero_print(f"Model already exists at {local_dir}")
        return local_dir
    
    if is_rank_zero():
        rank_zero_print(cyan(f"Downloading Wan2.1 model: {model_id}"))
        rank_zero_print(f"Saving to: {local_dir}")
    
    try:
        # Use snapshot_download to get the entire model
        downloaded_path = snapshot_download(
            repo_id=model_id,
            local_dir=str(local_dir),
            cache_dir=cache_dir,
            resume_download=True,
        )
        
        if is_rank_zero():
            rank_zero_print(cyan(f"Successfully downloaded model to: {downloaded_path}"))
        
        return Path(downloaded_path)
        
    except Exception as e:
        if is_rank_zero():
            rank_zero_print(f"Error downloading model: {e}")
            rank_zero_print("Trying alternative download method...")
        
        # Fallback to CLI download
        try:
            local_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                "huggingface-cli", "download", model_id,
                "--local-dir", str(local_dir),
                "--resume-download"
            ]
            
            if is_rank_zero():
                subprocess.run(cmd, check=True)
                rank_zero_print(cyan(f"Successfully downloaded via CLI to: {local_dir}"))
            
            return local_dir
            
        except subprocess.CalledProcessError as cli_e:
            raise RuntimeError(f"Failed to download model via both methods. Hub error: {e}, CLI error: {cli_e}")


def get_wan21_model_path(
    model_name: str = "Wan2.1-T2V-1.3B",
    models_dir: Optional[Union[str, Path]] = None
) -> Path:
    """
    Get the path to a Wan2.1 model, downloading if necessary.
    
    Args:
        model_name: Name of the model
        models_dir: Directory containing models
        
    Returns:
        Path to the model directory
    """
    if models_dir is None:
        models_dir = Path("models") / "wan21"
    else:
        models_dir = Path(models_dir)
    
    model_path = models_dir / model_name
    
    if not model_path.exists():
        # Download the model
        model_id = f"Wan-AI/{model_name}"
        return download_wan21_model(model_id, model_path)
    
    return model_path


def verify_wan21_model(model_path: Union[str, Path]) -> bool:
    """
    Verify that a Wan2.1 model directory contains the necessary files.
    
    Args:
        model_path: Path to the model directory
        
    Returns:
        True if the model is valid, False otherwise
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        return False
    
    # Check if at least config.json exists
    if not (model_path / "config.json").exists():
        return False
    
    # Check for model weights (safetensors, bin, or pth files)
    has_weights = (
        any((model_path / f"model{suffix}").exists()
            for suffix in [".safetensors", ".bin", ".pth"]) or
        any(f.suffix in [".safetensors", ".bin", ".pth"]
            for f in model_path.iterdir() if f.is_file())
    )
    # Wan 14B T2V / I2V sharded DiT: index + diffusion_pytorch_model-*-of-*.safetensors
    has_sharded_dit = (model_path / "diffusion_pytorch_model.safetensors.index.json").is_file()
    if has_sharded_dit:
        has_weights = has_weights or any(
            f.name.startswith("diffusion_pytorch_model") and f.suffix == ".safetensors"
            for f in model_path.iterdir() if f.is_file()
        )

    return has_weights


def get_wan21_device_map(
    model_path: Union[str, Path],
    num_gpus: int = 1,
    offload_to_cpu: bool = False
) -> dict:
    """
    Generate device map for Wan2.1 model based on available resources.
    
    Args:
        model_path: Path to the model
        num_gpus: Number of available GPUs
        offload_to_cpu: Whether to offload parts to CPU
        
    Returns:
        Device map dictionary
    """
    if num_gpus == 1 and not offload_to_cpu:
        return {"": 0}  # Single GPU, no specific mapping needed
    
    # For multi-GPU or CPU offloading, we'll need to implement
    # specific device mapping based on model architecture
    device_map = {}
    
    if offload_to_cpu:
        # Basic CPU offloading strategy
        device_map = {
            "text_encoder": "cpu",  # T5 encoder to CPU
            "vae": 0,  # VAE on GPU
            "diffusion_model": 0,  # Main model on GPU
        }
    elif num_gpus > 1:
        # Multi-GPU distribution
        device_map = {
            "text_encoder": 0,
            "vae": 0,
            "diffusion_model": list(range(num_gpus)),  # Distribute across GPUs
        }
    
    return device_map


def get_wan21_memory_requirements() -> dict:
    """
    Get memory requirements for different Wan2.1 configurations.
    
    Returns:
        Dictionary with memory requirements in GB
    """
    return {
        "T2V-1.3B": {
            "inference_fp16": 8.19,  # As stated in the documentation
            "inference_fp32": 16.0,  # Estimated
            "training_fp16": 24.0,   # Estimated with gradients and optimizer states
            "training_fp32": 48.0,   # Estimated
        }
    }


def check_gpu_memory(min_memory_gb: float = 8.19) -> bool:
    """
    Check if available GPU memory is sufficient for Wan2.1.
    
    Args:
        min_memory_gb: Minimum required memory in GB
        
    Returns:
        True if sufficient memory is available
    """
    if not torch.cuda.is_available():
        return False
    
    try:
        for i in range(torch.cuda.device_count()):
            total_memory = torch.cuda.get_device_properties(i).total_memory
            total_memory_gb = total_memory / (1024**3)
            
            if total_memory_gb >= min_memory_gb:
                return True
        
        return False
        
    except Exception:
        return False


def get_optimal_wan21_config(
    available_gpus: int = None,
    total_memory_gb: float = None
) -> dict:
    """
    Get optimal configuration for Wan2.1 based on available resources.
    
    Args:
        available_gpus: Number of available GPUs
        total_memory_gb: Total available GPU memory
        
    Returns:
        Recommended configuration dictionary
    """
    if available_gpus is None:
        available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    if total_memory_gb is None and torch.cuda.is_available():
        total_memory_gb = sum(
            torch.cuda.get_device_properties(i).total_memory / (1024**3)
            for i in range(available_gpus)
        )
    
    config = {
        "model_name": "T2V-1.3B",
        "resolution": (832, 480),  # Recommended resolution
        "sample_guide_scale": 6,   # Recommended for 1.3B model
        "sample_shift": 8,         # Can be adjusted 8-12
        "use_fp16": True,
        "offload_to_cpu": False,
        "batch_size": 1,
    }
    
    # Adjust based on available memory
    if total_memory_gb and total_memory_gb < 10:
        config.update({
            "offload_to_cpu": True,
            "batch_size": 1,
        })
    elif total_memory_gb and total_memory_gb >= 20:
        config.update({
            "batch_size": 2,
        })
    
    # Multi-GPU settings
    if available_gpus > 1:
        config.update({
            "use_multi_gpu": True,
            "num_gpus": available_gpus,
        })
    
    return config 