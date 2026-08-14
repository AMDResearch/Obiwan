"""
Verify Obiwan I2V backbone state_dict keys match the Wan Hub index (no large weight download).

The Hub ``diffusion_pytorch_model.safetensors.index.json`` lists all tensor names; a strict
``load_state_dict`` succeeds only if names (and shapes) align. This test fetches the index
over HTTP and compares key sets to a local ``WanDiTModel`` built from ``wan21_14b_i2v``.
"""

import json
import sys
import urllib.request
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

WAN_I2V_INDEX_URL = (
    "https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P/raw/main/"
    "diffusion_pytorch_model.safetensors.index.json"
)


def _fetch_hub_index():
    req = urllib.request.Request(
        WAN_I2V_INDEX_URL,
        headers={"User-Agent": "obiwan-test-key-alignment"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def test_i2v_14b_hub_keys_match_backbone():
    """Hub weight names must equal backbone ``state_dict`` keys (strict load contract)."""
    try:
        idx = _fetch_hub_index()
    except OSError:
        pytest.skip("Could not fetch Wan I2V index from Hugging Face (offline or blocked).")
    hub_keys = set(idx["weight_map"].keys())

    from omegaconf import OmegaConf

    from kenobi.models.wan21.dit.model import WanDiTModel
    from kenobi.utils.config_utils import load_config

    cfg = load_config(str(project_root / "kenobi/configs/model/dit"), "wan21_14b_i2v")
    # Structural state_dict keys do not depend on hidden size; use a tiny dim so the
    # test runs on low-RAM CI while still matching Hub tensor names (40 layers, same tree).
    cfg = OmegaConf.merge(
        cfg,
        OmegaConf.create(
            {
                "load_weights": False,
                "dim": 128,
                "num_heads": 4,
                "ffn_dim": 512,
                "added_kv_proj_dim": 128,
                "device": "cpu",
                "precision": "float32",
                "attention_type": "sdpa",
            }
        ),
    )
    model = WanDiTModel(cfg)
    our_keys = set(model.backbone.state_dict().keys())

    missing_in_hub = our_keys - hub_keys
    extra_in_hub = hub_keys - our_keys

    if missing_in_hub:
        pytest.fail(
            "Backbone keys missing from Hub index (first 30):\n"
            + "\n".join(sorted(missing_in_hub)[:30])
        )
    if extra_in_hub:
        pytest.fail(
            "Hub keys not in backbone (first 30):\n" + "\n".join(sorted(extra_in_hub)[:30])
        )


@pytest.mark.integration
def test_i2v_14b_strict_load_local_checkpoint():
    """
    Full strict load with merged sharded weights (requires local Hub tree or download).

    Set ``WAN_I2V_CHECKPOINT_DIR`` to a directory containing
    ``diffusion_pytorch_model.safetensors.index.json`` and all shards, or set
    ``WAN_I2V_DOWNLOAD_HF=1`` to snapshot Wan-AI/Wan2.1-I2V-14B-720P into the default
    ``models/wan21/...`` path (large download + high RAM to merge tensors).
    """
    import os

    from omegaconf import OmegaConf

    from kenobi.models.wan21.dit.model import WanDiTModel
    from kenobi.utils.config_utils import load_config

    dl = os.environ.get("WAN_I2V_DOWNLOAD_HF", "").lower() in ("1", "true", "yes")
    ckpt = os.environ.get("WAN_I2V_CHECKPOINT_DIR", "").strip()

    if not ckpt and not dl:
        pytest.skip(
            "Set WAN_I2V_CHECKPOINT_DIR=/path/to/Wan2.1-I2V-14B-720P or WAN_I2V_DOWNLOAD_HF=1"
        )

    if dl:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            pytest.skip("huggingface_hub required for WAN_I2V_DOWNLOAD_HF=1")

        repo_id = "Wan-AI/Wan2.1-I2V-14B-720P"
        ckpt = snapshot_download(repo_id=repo_id, repo_type="model")
    ckpt_path = Path(ckpt).resolve()
    index = ckpt_path / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"No diffusion index at {index}")

    cfg = load_config(str(project_root / "kenobi/configs/model/dit"), "wan21_14b_i2v")
    cfg = OmegaConf.merge(
        cfg,
        OmegaConf.create(
            {
                "checkpoint_dir": str(ckpt_path),
                "load_weights": True,
                "device": "cpu",
                "precision": "float32",
                "attention_type": "sdpa",
                "strict_checkpoint": True,
            }
        ),
    )
    WanDiTModel(cfg)
