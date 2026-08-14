# Captioned dataset schema (v2 LoRA recipe)

The WAN2.2 v2 LoRA recipe (`yoda/config/training/finetune_dfot_wan22_lora_v2.yaml`)
trains on a **captioned, pre-chunked** video corpus. This recipe is
**bring-your-own-data**: `yoda.data.realestate10k_captioned` reads a local
directory and downloads nothing.

The reference corpus was derived from RealEstate10K-mini. RealEstate10K and its
derivatives carry their own licence terms; satisfying them is your
responsibility. Any corpus that matches the layout below will work.

## Directory layout

`dataset.data_root` points at a directory containing:

```
<data_root>/
├── meta-data.jsonl     # one JSON record per clip chunk
├── chunks/             # the video files referenced by the manifest
└── frames/             # optional keyframes; NOT read at train time
```

Directory names other than `meta-data.jsonl` are free-form, because every path
in the manifest is interpreted relative to `data_root`.

## Manifest schema

`meta-data.jsonl` holds one JSON object per line:

```json
{"video": "chunks/<clip_id>_chunk0.mp4", "frame": "frames/<clip_id>_chunk0.jpg", "prompt": "a caption describing the scene and camera motion"}
```

| Field | Required | Meaning |
|---|---|---|
| `video` | yes | Path to the clip, relative to `data_root`. Read with `torchvision.io.read_video`, so any container it supports works. |
| `prompt` | yes | The caption used as the text condition during training. |
| `frame` | no | Keyframe path. Recorded for caption provenance and **not read at train time** — the I2V conditioning image is the clip's own first frame. |

## Requirements the loader imposes

- **Pre-chunked clips.** The loader takes the leading `num_frames` frames with
  no random temporal crop, and pads by repeating the last frame if a clip is
  short. Chunk your source videos ahead of time rather than relying on the
  loader to sample.
- **Frame count.** `num_frames: 81` maps to a WAN2.2 VAE latent depth of
  `(81 - 1) / 4 + 1 = 21`. Choose `4k + 1` frame counts so the temporal
  compression divides evenly.
- **Resolution.** Frames are resized to a square `resolution × resolution`
  (default 256). Source clips need not be square or pre-resized.
- **Chunk naming drives the train/val split.** The split is taken at the
  *source clip* level, not the chunk level, because chunks from one video are
  highly correlated and a chunk-level split would leak between train and val.
  The source id is the chunk stem up to the first `_chunk` marker, so
  `chunks/abc123_chunk7.mp4` belongs to source `abc123`. **If your filenames do
  not contain `_chunk`, every chunk is treated as its own source and the split
  will leak.**
- The split is deterministic: an md5 of the source id compared against
  `val_fraction`, so membership is stable across processes and machines for a
  given `split_seed`.

## Pointing the recipe at your data

```bash
python yoda/scripts/train_yoda_wan22.py \
  --config-name=wan22/train_v2 \
  dataset.data_root=/path/to/my-captioned-corpus
```

A missing manifest fails fast with a message naming the path it looked for.

## Caption style

The reference captions combined a scene description, a geometric camera-motion
descriptor, and cinematic tags, for example:

```
a modern kitchen with white cabinets, camera dollying forward and panning left, warm natural light, shallow depth of field
```

Camera-motion wording matters more than scene detail for this recipe: the point
of the v2 dataset is to give history-guided generation a text signal that
correlates with inter-frame motion. Captions that describe only static content
weaken that signal.

See [`docs/design/wan22_v2_lora_decisions.md`](../../docs/design/wan22_v2_lora_decisions.md)
for the decision log (D1-D5) behind the chunk geometry, the first-frame
conditioning choice, and the source-level split.
