# Alternative Datasets for Yoda (WAN2.1 + Diffusion Forcing)

This document lists **at least 3 options** for video datasets you can use to fine-tune WAN2.1 with diffusion-forcing (yoda), beyond RealEstate10K Mini.

**What yoda expects from a dataset:** Each sample must provide (or be adapted to):

- **`video`**: Tensor `[C, T, H, W]`, float in `[-1, 1]`
- **`text`**: String caption for conditioning
- Optional: `video_id`

You can either **(A)** put videos in a local directory and use `dataset.local_data_dir` (generic captions), or **(B)** add a small dataset adapter that loads from HuggingFace or custom format and returns `video` + `text` (see [03-custom-dataset.md](guides/03-custom-dataset.md)).

---

## 1. FineVideo (HuggingFace)

- **What:** 43k+ videos (~3.4k hours), rich text annotations (descriptions, narrative, scene splits, QA).
- **Size:** Full dataset ~600 GB; can stream without full download.
- **Format:** HuggingFace dataset; check for `video`/`frames` and caption fields.
- **URL / Load:**
  - **HuggingFace:** https://huggingface.co/datasets/HuggingFaceFV/finevideo  
  - **GitHub:** https://github.com/huggingface/fineVideo  
  ```python
  from datasets import load_dataset
  ds = load_dataset("HuggingFaceFV/finevideo", split="train")
  # or streaming=True to avoid full download
  ```
- **Use with yoda:** Add a dataset config and a small adapter that maps FineVideo rows to `video` (decode from bytes/frames) and `text` (use description/caption field). Wire it in `train_yoda.py` like `YodaDataModule` (Option C in the custom-dataset guide).

---

## 2. OpenVid-1M

- **What:** ~1M short clips for text-to-video generation; high quality, min resolution 512×512; includes OpenVidHD (e.g. 433K 1080p clips).
- **Size:** Large; split into zip parts + CSV for text–video pairs.
- **Format:** Video files (e.g. zips) + CSV mapping video ID to caption.
- **URL / Load:**
  - **HuggingFace:** https://huggingface.co/datasets/nkp37/OpenVid-1M  
  - **GitHub (NJU):** https://github.com/nju-pcalab/openvid-1m  
  - Download via provided scripts / wget; see repo for CSV schema and zip parts.
- **Use with yoda:** Download and unpack to a local directory of videos; optionally prepare a CSV/metadata with captions. Then either:
  - **Quick path:** Point `dataset.local_data_dir` at the folder of videos (you get generic captions), or  
  - **Full path:** Implement an adapter that reads your CSV and returns `video` + `text` (and optionally uses the same `_process_video_tensor` / normalization as RealEstate10K mini).

---

## 3. VIDGEN-1M (Fudan-FUXI)

- **What:** ~1M high-quality text–video pairs, coarse-to-fine curated for T2V (detailed captions, temporal consistency).
- **Size:** Split into 2048 parts for download; JSON mapping video ID → caption.
- **Format:** Video files + JSON metadata for captions.
- **URL / Load:**
  - **HuggingFace:** https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M  
  - **GitHub (VidGen):** https://github.com/SAIS-FUXI/VidGen  
  - Follow dataset card / repo for download script and JSON format.
- **Use with yoda:** Same as OpenVid-1M: either `dataset.local_data_dir` for a directory of decoded videos (generic captions), or an adapter that uses the JSON to supply `text` and your decoded `video` tensor.

---

## 4. InternVid (optional fourth option)

- **What:** Large-scale video–text (InternVid-10M or InternVid-230M); captions for multimodal understanding/generation.
- **Format:** Metadata in jsonlines (videoID, timestamps, captions, etc.); video content may be separate or via HF.
- **URL / Load:**
  - **HuggingFace:** https://huggingface.co/datasets/OpenGVLab/InternVid (smaller) and https://huggingface.co/datasets/OpenGVLab/InternVid-Full  
  - **GitHub:** https://github.com/OpenGVLab/InternVideo  
  ```python
  ds = load_dataset("OpenGVLab/InternVid")  # or InternVid-Full
  ```
- **Use with yoda:** Build an adapter that loads video (from HF or from your own decoded storage) and uses the dataset’s caption field as `text`. Suited if you want scale and are willing to implement the loader.

---

## Summary table

| Dataset      | Scale    | Text captions      | Access                    | Easiest use with yoda                          |
|-------------|----------|--------------------|---------------------------|------------------------------------------------|
| FineVideo   | 43k+     | Yes (rich)         | HuggingFace + streaming   | New HF adapter (video + caption field)         |
| OpenVid-1M  | ~1M      | Yes (CSV)          | HF + zip/scripts          | Local dir of mp4s or adapter + CSV              |
| VIDGEN-1M   | ~1M      | Yes (JSON)         | HF + parts + JSON         | Local dir or adapter + JSON                    |
| InternVid   | 10M–230M | Yes (metadata)     | HuggingFace               | Adapter using metadata + video decoding        |

---

## Quick start with a new dataset

1. **Local folder of `.mp4` only (generic captions):**  
   Download any of the above (or any video set), decode to a directory of `.mp4` files, then:
   ```bash
   python yoda/scripts/train_yoda.py dataset.local_data_dir=/path/to/your/mp4s
   ```
   Or set `REALESTATE10K_LOCAL_DIR=/path/to/your/mp4s` and run the same script.

2. **Custom captions + same format as RealEstate10K:**  
   Implement a `Dataset` that returns `video` ([C,T,H,W], [-1,1]) and `text`, and a `DataModule` that builds it. In `train_yoda.py`, add a config-driven branch that instantiates your DataModule when e.g. `dataset=openvid1m` (see [03-custom-dataset.md](guides/03-custom-dataset.md) Option C).

3. **HuggingFace dataset with `frames` or `video` bytes:**  
   Same as (2): adapter that loads from HF, decodes to frames (or uses `frames` if present), normalizes to [-1,1], and uses the dataset’s caption field as `text`. Install `av` or `decord` if you need to decode from bytes.

For more detail on adapters and the data contract, see [guides/03-custom-dataset.md](guides/03-custom-dataset.md) and [DESIGN_DIFFUSION_FORCING.md](DESIGN_DIFFUSION_FORCING.md).
