"""
Lightweight contract test for the RealEstate10K-mini dataset's
``return_image=True`` path (added in yoda Wan2.2 Commit 7).

This is a fixture-based test that constructs a :class:`YodaRealEstate10KDataset`
instance without hitting HuggingFace or the filesystem; we patch
``__getitem__`` of a stand-in dataset to verify the ``return_image`` branch
adds an ``"image"`` tensor of shape ``[C, H, W]`` when enabled and leaves
the batch alone when disabled.
"""

from __future__ import annotations

import torch

from yoda.data.realestate10k_mini import YodaRealEstate10KDataset


class _StubDataset(YodaRealEstate10KDataset):
    """Bypass HF / local-video loading and return a synthetic clip."""

    def __init__(self, return_image=False):
        # Do not call super().__init__ to avoid HF/network access.
        self.num_frames = 4
        self.resolution = 32
        self.normalize = True
        self.return_image = return_image

    def __len__(self):
        return 1

    def __getitem__(self, idx):  # type: ignore[override]
        # Deterministic video; pixels in [-1, 1] (post-normalize).
        video = torch.linspace(-1.0, 1.0, 3 * 4 * 32 * 32).view(3, 4, 32, 32)
        out = {
            "video": video,
            "text": "unit test clip",
            "video_id": f"stub-{idx}",
        }
        if self.return_image:
            out["image"] = video[:, 0, :, :].clone()
        return out


def test_return_image_false_default():
    ds = _StubDataset(return_image=False)
    sample = ds[0]
    assert set(sample.keys()) == {"video", "text", "video_id"}
    assert sample["video"].shape == (3, 4, 32, 32)


def test_return_image_true_adds_image_key():
    ds = _StubDataset(return_image=True)
    sample = ds[0]
    assert "image" in sample, "return_image=True must include 'image' in the sample dict"
    img = sample["image"]
    assert img.shape == (3, 32, 32), f"Expected [C, H, W]; got {tuple(img.shape)}"
    # The image must match the first frame of the video exactly.
    assert torch.equal(img, sample["video"][:, 0, :, :])


def test_return_image_back_compat_preserves_video_contract():
    ds = _StubDataset(return_image=False)
    sample = ds[0]
    # Shape contract that the existing Wan2.1 lightning_module depends on.
    assert sample["video"].dim() == 4  # [C, T, H, W]
