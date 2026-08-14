"""CPU-only tests for the captioned RealEstate10K-mini v2 dataset adapter.

Covers manifest parsing, the deterministic source-level split (D3), and -
when the extracted dataset is present on disk - one real __getitem__ shape
check. No model weights are loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yoda.data.realestate10k_captioned import (
    YodaCaptionedDataset,
    assign_split,
    source_id_from_video,
)

# Repo-relative dataset root (bring your own; absent in lightweight CI).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT / "data" / "real-estate-10k-mini-captioned" / "real-estate-10k-mini"


def test_source_id_from_video():
    assert source_id_from_video("test_256_chunks/000c3ab189999a83_chunk0.mp4") == "000c3ab189999a83"
    assert source_id_from_video("test_256_chunks/abc_chunk12.mp4") == "abc"
    # No chunk marker -> full stem.
    assert source_id_from_video("foo/bar.mp4") == "bar"


def test_assign_split_deterministic_and_disjoint():
    # Same input -> same bucket across calls (md5-based, not process-salted).
    src = "000c3ab189999a83"
    assert assign_split(src) == assign_split(src)
    # Different seeds can move a source between splits.
    splits_seed0 = {f"src{i}": assign_split(f"src{i}", split_seed=0) for i in range(200)}
    splits_seed1 = {f"src{i}": assign_split(f"src{i}", split_seed=1) for i in range(200)}
    assert splits_seed0 != splits_seed1


def test_assign_split_rate_is_about_val_fraction():
    n = 5000
    val = sum(1 for i in range(n) if assign_split(f"clip{i}", val_fraction=0.1) == "val")
    frac = val / n
    # ~10% with tolerance for md5 hashing noise at this n.
    assert 0.07 < frac < 0.13, f"val fraction {frac} not near 0.1"


def _write_manifest(tmp_path: Path, n_sources: int = 20, chunks_per: int = 4) -> Path:
    """Create a manifest-only dataset root (no video files needed for split tests)."""
    root = tmp_path / "ds"
    root.mkdir()
    rows = []
    for s in range(n_sources):
        src = f"{s:016x}"
        for c in range(chunks_per):
            rows.append({
                "video": f"test_256_chunks/{src}_chunk{c}.mp4",
                "frame": f"frames/{src}_chunk{c}.jpg",
                "prompt": f"a room number {s} with a slow dolly backward, 4k",
            })
    manifest = root / "meta-data.jsonl"
    with manifest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return root


def test_split_is_source_level_and_disjoint(tmp_path):
    root = _write_manifest(tmp_path, n_sources=40, chunks_per=4)
    train = YodaCaptionedDataset(data_root=str(root), split="train")
    val = YodaCaptionedDataset(data_root=str(root), split="val")
    all_ds = YodaCaptionedDataset(data_root=str(root), split="all")

    train_src = {source_id_from_video(r["video"]) for r in train.records}
    val_src = {source_id_from_video(r["video"]) for r in val.records}

    # No source id appears in both splits (no chunk-level leakage).
    assert train_src.isdisjoint(val_src)
    # Train + val partition the full set of chunks.
    assert len(train) + len(val) == len(all_ds) == 160
    # Every chunk of a given source lands in the same split.
    assert len(train_src) + len(val_src) == 40


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        YodaCaptionedDataset(data_root=str(tmp_path / "nonexistent"))


@pytest.mark.skipif(not _DATA_ROOT.exists(), reason="captioned dataset not extracted locally")
def test_real_getitem_shapes():
    ds = YodaCaptionedDataset(data_root=str(_DATA_ROOT), split="all", num_frames=81, resolution=256)
    assert len(ds) == 1865
    item = ds[0]
    video = item["video"]
    assert tuple(video.shape) == (3, 81, 256, 256)
    assert tuple(item["image"].shape) == (3, 256, 256)
    # D2: conditioning image is the chunk's FIRST frame.
    assert (item["image"] == video[:, 0]).all()
    assert isinstance(item["text"], str) and len(item["text"]) > 0
    # Normalized to [-1, 1].
    assert float(video.min()) >= -1.0001 and float(video.max()) <= 1.0001
