"""
Captioned, pre-chunked video dataset for Yoda WAN2.2 v2 LoRA fine-tuning.
=========================================================================

**Bring your own data.** This adapter reads a local directory in the layout
described below; it does not download anything. Point ``data_root`` at your
own captioned, pre-chunked corpus. The reference recipe was built from
RealEstate10K-mini, but any corpus matching the manifest schema works. See
``yoda/docs/CAPTIONED_DATASET_SCHEMA.md`` for how to build one, and note that
RealEstate10K and its derivatives carry their own licence terms.

Sibling adapter to :mod:`yoda.data.realestate10k_mini`. Unlike the v1 adapter
this one:

- Reads **real captions** (scene + geometric motion descriptor +
  cinematic tags) from a ``meta-data.jsonl`` manifest instead of
  synthesising placeholder text.
- Consumes **pre-chunked** 81-frame clips (no random temporal crop;
  takes the leading ``num_frames``).
- Uses the chunk's **first frame** as the I2V conditioning image (D2);
  the manifest's ``frames/*.jpg`` keyframe is a caption-provenance
  artifact (sampled ~0.5s in) and is intentionally *not* used at
  train time.
- Splits **by source clip, not by chunk** (D3): chunks derived from the
  same source video are highly correlated, so a chunk-level split would
  leak. The split is deterministic (md5 of the source id) so train/val
  membership is stable across processes and machines.

Archive layout (``data_root`` points at the ``real-estate-10k-mini/``
directory)::

    real-estate-10k-mini/
    - meta-data.jsonl      # 1865 {video, frame, prompt} records
    - test_256_chunks/     # 1865 non-overlapping 81-frame chunks
    - frames/              # 1865 keyframes (unused at train time)

Manifest record schema (one JSON object per line)::

    {"video": "test_256_chunks/<id>_chunkN.mp4",
     "frame": "frames/<id>_chunkN.jpg",
     "prompt": "<scene> with a <motion>, <cinematic tags>"}

See ``docs/design/wan22_v2_lora_decisions.md`` (decisions D1-D5) for the
rationale behind the chunking, conditioning, and split choices above.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl


# Marker separating a source-clip id from its chunk suffix, e.g.
# "000c3ab189999a83_chunk0" -> source "000c3ab189999a83".
_CHUNK_MARKER = "_chunk"


def source_id_from_video(video_rel_path: str) -> str:
    """Return the source-clip id for a manifest ``video`` path.

    ``test_256_chunks/000c3ab189999a83_chunk0.mp4`` -> ``000c3ab189999a83``.
    Falls back to the full stem if the ``_chunk`` marker is absent.
    """
    stem = Path(video_rel_path).stem  # e.g. 000c3ab189999a83_chunk0
    if _CHUNK_MARKER in stem:
        return stem.split(_CHUNK_MARKER, 1)[0]
    return stem


def assign_split(
    source_id: str,
    val_fraction: float = 0.1,
    split_seed: int = 42,
) -> Literal["train", "val"]:
    """Deterministically map a source id to ``"train"`` or ``"val"``.

    Uses md5 (NOT Python's builtin ``hash``, which is salted per
    process) so the split is stable across runs / workers / machines.
    A source is assigned to ``val`` iff ``md5(seed:source) % 10000`` is
    below ``val_fraction * 10000``.
    """
    digest = hashlib.md5(f"{split_seed}:{source_id}".encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % 10000
    return "val" if bucket < int(val_fraction * 10000) else "train"


class YodaCaptionedDataset(Dataset):
    """Pre-chunked, captioned RealEstate10K-mini dataset.

    Each item is a dict with ``video`` ``[C, T, H, W]`` in ``[-1, 1]``,
    the real ``text`` caption, an ``image`` ``[C, H, W]`` first-frame
    conditioning tensor (when ``return_image``), and ``video_id``.
    """

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "all"] = "train",
        num_frames: int = 81,
        resolution: int = 256,
        normalize: bool = True,
        return_image: bool = True,
        val_fraction: float = 0.1,
        split_seed: int = 42,
        manifest_name: str = "meta-data.jsonl",
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.num_frames = num_frames
        self.resolution = resolution
        self.normalize = normalize
        self.return_image = return_image
        self.val_fraction = val_fraction
        self.split_seed = split_seed

        manifest_path = self.data_root / manifest_name
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Captioned manifest not found: {manifest_path}\n"
                f"This recipe is bring-your-own-data. Point "
                f"`dataset.data_root` at a directory containing "
                f"{manifest_name} plus the chunked clips it references, then "
                f"re-run. The expected layout and manifest schema are "
                f"documented in yoda/docs/CAPTIONED_DATASET_SCHEMA.md."
            )

        records: List[Dict[str, str]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

        # Source-level deterministic split (D3).
        self.records: List[Dict[str, str]] = []
        for rec in records:
            if split == "all":
                self.records.append(rec)
                continue
            src = source_id_from_video(rec["video"])
            if assign_split(src, val_fraction, split_seed) == split:
                self.records.append(rec)

        if not self.records:
            raise ValueError(
                f"No records for split={split!r} in {manifest_path} "
                f"(val_fraction={val_fraction}, split_seed={split_seed})."
            )

        n_src = len({source_id_from_video(r["video"]) for r in self.records})
        print(
            f"[YodaCaptionedDataset] split={split}: {len(self.records)} chunks "
            f"from {n_src} source clips (root={self.data_root})"
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torchvision.io as tvio
        import torchvision.transforms.functional as TF

        rec = self.records[idx]
        video_path = self.data_root / rec["video"]

        # [T, H, W, C] uint8 -> [C, T, H, W] float in [0, 1].
        video_thwc, _audio, _info = tvio.read_video(str(video_path), pts_unit="sec")
        video = video_thwc.permute(3, 0, 1, 2).float() / 255.0  # [C, T, H, W]

        # Pre-chunked: take the leading num_frames (no random temporal crop).
        T_total = video.shape[1]
        if T_total >= self.num_frames:
            video = video[:, : self.num_frames]
        else:
            pad = self.num_frames - T_total
            last = video[:, -1:].repeat(1, pad, 1, 1)
            video = torch.cat([video, last], dim=1)

        # Spatial resize per frame to (resolution, resolution).
        if video.shape[-1] != self.resolution or video.shape[-2] != self.resolution:
            frames = [
                TF.resize(
                    video[:, t],
                    [self.resolution, self.resolution],
                    antialias=True,
                )
                for t in range(video.shape[1])
            ]
            video = torch.stack(frames, dim=1)  # [C, T, H, W]

        if self.normalize:
            video = video * 2.0 - 1.0  # [0, 1] -> [-1, 1]

        out: Dict[str, Any] = {
            "video": video,  # [C, T, H, W]
            "text": rec["prompt"],
            "video_id": Path(rec["video"]).stem,
        }
        if self.return_image:
            # D2: condition on the chunk's FIRST frame, not the manifest
            # keyframe (which is sampled ~0.5s in for captioning only).
            out["image"] = video[:, 0, :, :].clone()  # [C, H, W]
        return out


class YodaCaptionedDataModule(pl.LightningDataModule):
    """Lightning DataModule wrapping :class:`YodaCaptionedDataset`.

    Mirrors the constructor / dataloader surface of
    :class:`yoda.data.realestate10k_mini.YodaDataModule` so the training
    entry point can swap between the two with minimal wiring, but builds
    *separate* train and val datasets from the deterministic source-level
    split (the v1 module reused one dataset for both).
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 81,
        resolution: int = 256,
        batch_size: int = 1,
        num_workers: int = 4,
        return_image: bool = True,
        val_fraction: float = 0.1,
        split_seed: int = 42,
    ):
        super().__init__()
        self.data_root = data_root
        self.num_frames = num_frames
        self.resolution = resolution
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.return_image = return_image
        self.val_fraction = val_fraction
        self.split_seed = split_seed

        self.train_dataset: Optional[YodaCaptionedDataset] = None
        self.val_dataset: Optional[YodaCaptionedDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        common = dict(
            data_root=self.data_root,
            num_frames=self.num_frames,
            resolution=self.resolution,
            return_image=self.return_image,
            val_fraction=self.val_fraction,
            split_seed=self.split_seed,
        )
        self.train_dataset = YodaCaptionedDataset(split="train", **common)
        self.val_dataset = YodaCaptionedDataset(split="val", **common)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )


__all__ = [
    "YodaCaptionedDataset",
    "YodaCaptionedDataModule",
    "source_id_from_video",
    "assign_split",
]
