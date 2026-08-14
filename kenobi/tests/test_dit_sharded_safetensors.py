"""Unit tests for DiT diffusion weight loading (monolithic vs Hugging Face sharded safetensors)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import safetensors.torch

from kenobi.models.wan21.dit.model import (
    DIFFUSION_SAFETENSORS_INDEX_NAME,
    DIFFUSION_SAFETENSORS_NAME,
    load_diffusion_pytorch_state_dict,
)


class TestDiffusionSafetensorsLoading(unittest.TestCase):
    def test_load_monolithic(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            state = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
            safetensors.torch.save_file(state, d / DIFFUSION_SAFETENSORS_NAME)
            loaded, desc = load_diffusion_pytorch_state_dict(d)
            self.assertEqual(set(loaded.keys()), {"w"})
            self.assertTrue(torch.equal(loaded["w"], state["w"]))
            self.assertIn(DIFFUSION_SAFETENSORS_NAME, desc)

    def test_load_sharded_merges(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            safetensors.torch.save_file({"a": torch.zeros(2)}, d / "shard-00001.safetensors")
            safetensors.torch.save_file({"b": torch.ones(3)}, d / "shard-00002.safetensors")
            index = {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "a": "shard-00001.safetensors",
                    "b": "shard-00002.safetensors",
                },
            }
            with open(d / DIFFUSION_SAFETENSORS_INDEX_NAME, "w", encoding="utf-8") as f:
                json.dump(index, f)
            loaded, desc = load_diffusion_pytorch_state_dict(d)
            self.assertEqual(set(loaded.keys()), {"a", "b"})
            self.assertEqual(tuple(loaded["a"].shape), (2,))
            self.assertEqual(tuple(loaded["b"].shape), (3,))
            self.assertIn("2 shards", desc)

    def test_missing_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_diffusion_pytorch_state_dict(d)


if __name__ == "__main__":
    unittest.main()
