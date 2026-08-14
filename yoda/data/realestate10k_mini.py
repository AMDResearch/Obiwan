"""
RealEstate10K Mini Dataset - Standalone Implementation

This is a standalone implementation of the RealEstate10K mini dataset that does
NOT depend on the diffusion-forcing-transformer repository.

Dataset Information:
    - Size: 500 test videos with >= 200 frames each
    - Source: RealEstate10K dataset subset from HuggingFace
    - Format: Videos with camera trajectories
    - Resolution: 256x256 (configurable)
    - Auto-download: From HuggingFace datasets library

Processing Pipeline:
    1. Load video from HuggingFace datasets
    2. Decode video frames
    3. Resize to target resolution (256x256 or 512x512)
    4. Temporal cropping to fixed length (e.g., 32 frames)
    5. Normalize to [-1, 1]
    6. Return dict with 'video' and 'text' keys

References:
    - Original dataset: https://google.github.io/realestate10k/
    - HuggingFace: https://huggingface.co/datasets/tobiaslee/realestate10k_mini
"""

from typing import Optional, Dict, Any, Literal, List
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from PIL import Image
import io


class YodaRealEstate10KDataset(Dataset):
    """
    Standalone RealEstate10K Mini dataset for Yoda.
    
    This implementation uses HuggingFace datasets library to download
    and load the RealEstate10K mini dataset without any external dependencies.
    
    Features:
        - Auto-download from HuggingFace
        - Configurable resolution and frame count
        - Proper normalization for WAN2.1 models
        - Text prompts for conditioning
        - No dependency on diffusion-forcing-transformer
    
    Attributes:
        num_frames: Number of frames per video clip
        resolution: Video resolution (height = width)
        normalize: Whether to normalize to [-1, 1]
        hf_dataset: HuggingFace dataset object
    
    Example:
        >>> dataset = YodaRealEstate10KDataset(
        ...     num_frames=32,
        ...     resolution=256
        ... )
        >>> sample = dataset[0]
        >>> video = sample['video']  # [3, 32, 256, 256]
        >>> text = sample['text']  # "A camera moving through..."
    """
    
    def __init__(
        self,
        split: Literal['test'] = 'test',
        num_frames: int = 32,
        resolution: int = 256,
        cache_dir: Optional[str] = None,
        normalize: bool = True,
        local_data_dir: Optional[str] = None,
        return_image: bool = False,
    ):
        """
        Initialize RealEstate10K mini dataset.
        
        Args:
            split: Dataset split ('test' only for mini version)
            num_frames: Number of frames per clip
            resolution: Video resolution (height and width)
            cache_dir: Optional cache directory (default: ~/.cache/huggingface)
            normalize: Whether to normalize to [-1, 1]
            local_data_dir: Optional path to local video directory (set via dataset.local_data_dir in config).
            return_image: If True, __getitem__ additionally returns an
                ``image`` tensor equal to the first pixel frame
                ``video[:, 0, :, :]``. Used by I2V fine-tuning (yoda Wan2.2
                LoRA) so the lightning module can VAE-encode it as a
                separate single-frame latent and hard-replace the first
                temporal slot of z0 with probability 1 - image_dropout.
                Default False preserves Wan2.1 back-compat.
        """
        super().__init__()
        
        self.split = split
        self.num_frames = num_frames
        self.resolution = resolution
        self.normalize = normalize
        self.return_image = return_image
        
        # Set up cache directory
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "huggingface" / "datasets" / "realestate10k_mini"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Local directory from config (dataset.local_data_dir)
        local_data_dir = Path(local_data_dir) if local_data_dir else None
        
        # Load dataset from HuggingFace or local directory
        print(f"Loading RealEstate10K Mini dataset (split={split}, resolution={resolution})...")
        
        if local_data_dir is not None and local_data_dir.exists():
            print(f"Loading from local directory: {local_data_dir}")
            self.hf_dataset = None
            self.local_data_dir = local_data_dir
            self.video_files = sorted(list(local_data_dir.glob("**/*.mp4")))
            if not self.video_files:
                raise ValueError(f"No video files found in {local_data_dir}")
            print(f"Dataset loaded: {len(self.video_files)} videos from local directory")
        else:
            # Fall back to HuggingFace
            try:
                from datasets import load_dataset
                self.hf_dataset = load_dataset(
                    "tobiaslee/realestate10k_mini",
                    split=split,
                    cache_dir=str(self.cache_dir.parent),
                )
                self.local_data_dir = None
                self.video_files = None
                print(f"Dataset loaded: {len(self.hf_dataset)} videos from HuggingFace")
            except ImportError:
                raise ImportError(
                    "Please install the datasets library: pip install datasets"
                )
            except Exception as e:
                print(f"Error loading dataset: {e}")
                print("Note: This requires internet connection for first-time download.")
                raise
    
    def __len__(self) -> int:
        """Return dataset length."""
        if self.hf_dataset is not None:
            return len(self.hf_dataset)
        else:
            return len(self.video_files)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single video sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Dictionary with keys:
                - 'video': Video tensor [C, T, H, W]
                - 'text': Text description string
                - 'video_id': Video identifier
        """
        # Load from local directory or HuggingFace
        if self.local_data_dir is not None:
            return self._load_local_video(idx)
        else:
            return self._load_hf_video(idx)
    
    def _load_local_video(self, idx: int) -> Dict[str, Any]:
        """Load video from local directory."""
        import torchvision.io as io
        
        video_path = self.video_files[idx]
        
        # Read video using torchvision
        video_tensor, audio, info = io.read_video(str(video_path), pts_unit='sec')
        
        # video_tensor shape: [T, H, W, C]
        # Convert to [C, T, H, W]
        video = video_tensor.permute(3, 0, 1, 2).float() / 255.0  # [C, T, H, W], normalized to [0, 1]
        
        # Process frames (resize, temporal crop, normalize)
        video = self._process_video_tensor(video)
        
        # Generate text description
        text = f"A camera moving through a scene, video {video_path.stem}"
        
        out = {
            'video': video,  # [C, T, H, W]
            'text': text,
            'video_id': video_path.stem,
        }
        if self.return_image:
            out['image'] = video[:, 0, :, :].clone()  # [C, H, W]
        return out
    
    def _load_hf_video(self, idx: int) -> Dict[str, Any]:
        """Load video from HuggingFace dataset."""
        # Get sample from HuggingFace dataset
        sample = self.hf_dataset[idx]
        
        # Extract video frames
        # HuggingFace dataset returns list of PIL Images or video bytes
        if 'frames' in sample:
            frames = sample['frames']  # List of PIL Images
        elif 'video' in sample:
            # Decode video bytes
            frames = self._decode_video(sample['video'])
        else:
            raise ValueError(f"Unknown sample format: {list(sample.keys())}")
        
        # Convert frames to tensor
        video = self._process_frames(frames)
        
        # Generate text description
        text = self._generate_text_description(sample, idx)
        
        out = {
            'video': video,  # [C, T, H, W]
            'text': text,
            'video_id': sample.get('id', idx),
        }
        if self.return_image:
            out['image'] = video[:, 0, :, :].clone()  # [C, H, W]
        return out
    
    def _decode_video(self, video_bytes: bytes) -> List[Image.Image]:
        """
        Decode video bytes to list of PIL Images.
        Uses av or decord if available; otherwise raises a clear error.
        
        Args:
            video_bytes: Video file bytes
        
        Returns:
            List of PIL Images
        """
        try:
            import av
        except ImportError:
            try:
                import decord
            except ImportError:
                raise NotImplementedError(
                    "Video decoding from bytes requires either 'av' or 'decord'. "
                    "Install with: pip install av  (or pip install decord). "
                    "Alternatively use a HuggingFace dataset that provides decoded 'frames'."
                ) from None
            # decord path
            from decord import VideoReader, cpu
            vr = VideoReader(io.BytesIO(video_bytes), ctx=cpu(0))
            frames = [Image.fromarray(vr[i].asnumpy()) for i in range(len(vr))]
            return frames
        # av path
        container = av.open(io.BytesIO(video_bytes))
        stream = container.streams.video[0]
        frames = []
        for frame in container.decode(stream):
            img = frame.to_image()
            frames.append(img)
        return frames
    
    def _process_video_tensor(self, video: Tensor) -> Tensor:
        """
        Process video tensor: resize, temporal crop, normalize.
        
        Args:
            video: Video tensor [C, T, H, W] in range [0, 1]
        
        Returns:
            Processed video tensor [C, T, H, W]
        """
        import torchvision.transforms as T
        import torchvision.transforms.functional as F
        
        C, T_orig, H, W = video.shape
        
        # Resize spatially
        video_resized = []
        for t in range(T_orig):
            frame = video[:, t, :, :]  # [C, H, W]
            frame_resized = F.resize(frame, (self.resolution, self.resolution))
            video_resized.append(frame_resized)
        video = torch.stack(video_resized, dim=1)  # [C, T, H, W]
        
        # Temporal crop to num_frames
        _, T, _, _ = video.shape
        if T > self.num_frames:
            # Random crop
            start_idx = torch.randint(0, T - self.num_frames + 1, (1,)).item()
            video = video[:, start_idx:start_idx + self.num_frames, :, :]
        elif T < self.num_frames:
            # Pad with last frame
            pad_frames = self.num_frames - T
            last_frame = video[:, -1:, :, :].repeat(1, pad_frames, 1, 1)
            video = torch.cat([video, last_frame], dim=1)
        
        # Normalize to [-1, 1]
        if self.normalize:
            video = video * 2.0 - 1.0
        
        return video
    
    def _process_frames(self, frames: List[Image.Image]) -> Tensor:
        """
        Process frames: resize, temporal crop, normalize.
        
        Args:
            frames: List of PIL Images
        
        Returns:
            Video tensor [C, T, H, W]
        """
        import torchvision.transforms as T
        import torchvision.transforms.functional as F
        
        # Resize transform
        resize = T.Resize((self.resolution, self.resolution))
        
        # Convert to tensor and resize
        processed_frames = []
        for frame in frames:
            # Convert to tensor [C, H, W]
            frame_tensor = F.to_tensor(frame)
            # Resize
            frame_tensor = resize(frame_tensor)
            processed_frames.append(frame_tensor)
        
        # Stack to [T, C, H, W]
        video = torch.stack(processed_frames, dim=0)
        
        # Temporal cropping to num_frames
        T_total = video.shape[0]
        if T_total >= self.num_frames:
            # Random crop
            start_idx = np.random.randint(0, T_total - self.num_frames + 1)
            video = video[start_idx:start_idx + self.num_frames]
        else:
            # Pad with last frame
            padding = self.num_frames - T_total
            last_frame = video[-1:].expand(padding, -1, -1, -1)
            video = torch.cat([video, last_frame], dim=0)
        
        # Transpose to [C, T, H, W]
        video = video.permute(1, 0, 2, 3)
        
        # Normalize to [-1, 1] if requested
        if self.normalize:
            video = video * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        
        return video
    
    def _generate_text_description(self, sample: Dict[str, Any], idx: int) -> str:
        """
        Generate text description for video.
        
        RealEstate10K doesn't have captions, so we generate generic ones
        based on camera motion characteristics.
        
        Args:
            sample: Sample dictionary from HuggingFace dataset
            idx: Sample index
        
        Returns:
            Text description string
        """
        # Use pre-defined descriptions for real estate videos
        descriptions = [
            "A camera moving through a modern apartment",
            "Interior walkthrough of a residential space",
            "Camera panning across a room interior",
            "Virtual tour through a living space",
            "Steady camera movement through indoor environment",
            "First-person perspective walking through a home",
            "Real estate property tour with smooth camera motion",
            "Indoor architectural walkthrough",
        ]
        
        # Use video_id to deterministically select description
        video_id = sample.get('id', idx)
        description_idx = hash(str(video_id)) % len(descriptions)
        
        return descriptions[description_idx]


def create_dataloader(
    split: Literal['test'] = 'test',
    num_frames: int = 32,
    resolution: int = 256,
    batch_size: int = 1,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    **kwargs
) -> DataLoader:
    """
    Create a dataloader for RealEstate10K mini dataset.
    
    This is a convenience function for creating dataloaders with
    sensible defaults.
    
    Args:
        split: Dataset split
        num_frames: Frames per clip
        resolution: Video resolution
        batch_size: Batch size
        num_workers: Number of dataloader workers
        shuffle: Whether to shuffle
        pin_memory: Whether to pin memory (faster GPU transfer)
        **kwargs: Additional arguments for DataLoader
    
    Returns:
        PyTorch DataLoader
    
    Example:
        >>> train_loader = create_dataloader(
        ...     split='test',
        ...     batch_size=2,
        ...     num_workers=4
        ... )
        >>> for batch in train_loader:
        ...     video = batch['video']  # [B, C, T, H, W]
        ...     text = batch['text']    # List of B strings
    """
    dataset = YodaRealEstate10KDataset(
        split=split,
        num_frames=num_frames,
        resolution=resolution,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        **kwargs
    )
    
    return dataloader


class YodaDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for Yoda training.
    
    This provides a structured way to handle data loading in
    PyTorch Lightning with proper setup and teardown.
    
    Example:
        >>> datamodule = YodaDataModule(
        ...     num_frames=32,
        ...     resolution=256,
        ...     batch_size=2,
        ...     num_workers=4
        ... )
        >>> trainer = pl.Trainer()
        >>> trainer.fit(model, datamodule=datamodule)
    """
    
    def __init__(
        self,
        num_frames: int = 32,
        resolution: int = 256,
        batch_size: int = 1,
        num_workers: int = 4,
        cache_dir: Optional[str] = None,
        local_data_dir: Optional[str] = None,
        return_image: bool = False,
    ):
        """
        Initialize data module.
        
        Args:
            num_frames: Frames per clip
            resolution: Video resolution
            batch_size: Batch size
            num_workers: Number of workers
            cache_dir: Cache directory for dataset
            local_data_dir: Optional path to local video directory (env REALESTATE10K_LOCAL_DIR also used)
            return_image: Forwarded to YodaRealEstate10KDataset; when True
                each batch has an additional ``image`` tensor (first frame
                of each clip) used by I2V fine-tuning.
        """
        super().__init__()
        
        self.num_frames = num_frames
        self.resolution = resolution
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_dir = cache_dir
        self.local_data_dir = local_data_dir
        self.return_image = return_image
    
    def setup(self, stage: Optional[str] = None):
        """Setup datasets for training/validation."""
        # RealEstate10K mini only has test split
        # We'll use it for both train and val (proof of concept)
        self.train_dataset = YodaRealEstate10KDataset(
            split='test',
            num_frames=self.num_frames,
            resolution=self.resolution,
            cache_dir=self.cache_dir,
            local_data_dir=self.local_data_dir,
            return_image=self.return_image,
        )
        
        # Use same dataset for validation
        # In production, would use a separate validation set
        self.val_dataset = self.train_dataset
    
    def train_dataloader(self) -> DataLoader:
        """Create training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
