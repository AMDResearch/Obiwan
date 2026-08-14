"""Video I/O utilities for saving generated videos and frame grids."""

import torch


def save_video_mp4(video: torch.Tensor, path: str, fps: int = 16):
    """
    Save a video tensor to MP4.

    Args:
        video: Tensor of shape [B, C, T, H, W] or [C, T, H, W] in [-1, 1].
        path: Output file path.
        fps: Frames per second.
    """
    import imageio

    if video.dim() == 5:
        video = video[0]
    video = video.float().clamp(-1, 1)
    frames = ((video.permute(1, 2, 3, 0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def save_frame_grid(video: torch.Tensor, path: str, max_frames: int = 16):
    """
    Save a grid of sampled frames as a PNG for quick visual inspection.

    Args:
        video: Tensor of shape [B, C, T, H, W] or [C, T, H, W] in [-1, 1].
        path: Output file path (PNG).
        max_frames: Maximum frames to include in the grid.
    """
    import torchvision

    if video.dim() == 5:
        video = video[0]
    video = video.float().clamp(-1, 1)
    T = video.shape[1]
    step = max(1, T // max_frames)
    selected = video[:, ::step]
    frames = [selected[:, i] for i in range(selected.shape[1])]
    grid = torchvision.utils.make_grid(
        frames, nrow=min(8, len(frames)), normalize=True, value_range=(-1, 1)
    )
    torchvision.utils.save_image(grid, str(path))
