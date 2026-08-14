# Guide 03: Custom Dataset

This guide covers using local data or a different dataset with Yoda without changing the training script (config-only or small script hooks).

## Option A: Local directory (RealEstate10K-style)

If you have a folder of `.mp4` files:

1. **Environment variable** (easiest):
   ```bash
   export REALESTATE10K_LOCAL_DIR=/path/to/your/mp4s
   python yoda/scripts/train_yoda.py
   ```

2. **Config override**:
   ```bash
   python yoda/scripts/train_yoda.py dataset.local_data_dir=/path/to/your/mp4s
   ```

The default RealEstate10K mini dataset class will:
- Discover all `**/*.mp4` under that directory.
- Decode with torchvision, resize to `dataset.resolution`, temporally crop to `dataset.num_frames`, normalize to `[-1, 1]`.
- Use generic captions (e.g. “A camera moving through…”). For custom captions you’d need to extend the dataset (see Option C).

## Option B: HuggingFace with decoded frames

If your HuggingFace dataset provides a **`frames`** key (list of PIL images or similar), the same dataset class can use it without any video-byte decoding. Ensure each example has:

- `frames`: list of frames (will be resized/cropped/normalized),
- and optionally an `id` or caption field.

If the HF dataset only provides raw **video bytes** (e.g. `video` key), install a decoder so `_decode_video` works:

```bash
pip install av
# or
pip install decord
```

Then use the dataset name/split in config as needed (currently the script is wired for RealEstate10K mini; for another HF dataset you’d add a branch or new config that points to your dataset).

## Option C: Adding a new dataset type

To support a different dataset (e.g. different source, captions, or format):

1. **Contract**: Your `Dataset` should return items with at least:
   - `video`: tensor `[C, T, H, W]`, float in `[-1, 1]`,
   - `text`: string (or you handle batching of text in a custom collate).

2. **DataModule**: Implement a Lightning `DataModule` that builds your dataset and returns `train_dataloader()` and `val_dataloader()` with the same batch structure the Lightning module expects (e.g. `video`, `text` list or stacked).

3. **Wiring**: In `train_yoda.py`, add a branch (or config-driven choice) that instantiates your datamodule instead of `YodaDataModule` when e.g. `dataset=my_dataset`. Pass through the same high-level keys (`num_frames`, `resolution`, `batch_size`, `num_workers`, `cache_dir`) so the script stays consistent.

4. **Reference**: See `yoda/data/realestate10k_mini.py` for `YodaRealEstate10KDataset` and `YodaDataModule` (local dir vs HF, `local_data_dir` / env, decoding).

Design details and extension points are in [DESIGN_DIFFUSION_FORCING.md](../DESIGN_DIFFUSION_FORCING.md#41-adding-a-new-dataset).

## Next

- **Guide 04** — Multi-GPU, long runs, checkpointing.
- **Guide 05** — Extending (new loss, schedule, history guidance).
