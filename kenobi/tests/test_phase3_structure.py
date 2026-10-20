"""Structure checks for the DiT training scaffolding.

Confirms the Lightning modules, training package, training script, and
fine-tuning config are present and shaped as expected. The checks read files as
text, so PyTorch Lightning does not need to be installed.
"""

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAINING_FILES = [
    "kenobi/models/wan21/dit/lightning_module.py",
    "kenobi/models/wan21/vae/lightning_module.py",
    "kenobi/training/__init__.py",
    "kenobi/training/data/data_module.py",
    "kenobi/training/losses/diffusion_loss.py",
    "kenobi/training/callbacks/ema_callback.py",
    "kenobi/training/callbacks/video_logger.py",
    "kenobi/scripts/training/train_dit.py",
]


@pytest.mark.parametrize("rel_path", TRAINING_FILES)
def test_training_file_exists(rel_path):
    assert (PROJECT_ROOT / rel_path).is_file()


@pytest.mark.parametrize(
    "rel_path, markers",
    [
        (
            "kenobi/models/wan21/dit/lightning_module.py",
            ["class WanDiTLightningModule", "def training_step"],
        ),
        (
            "kenobi/models/wan21/vae/lightning_module.py",
            ["class Wan21VAELightningModule", "def training_step"],
        ),
        ("kenobi/training/losses/diffusion_loss.py", ["class DiffusionLoss"]),
    ],
)
def test_training_modules_define_expected_classes(rel_path, markers):
    content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
    for marker in markers:
        assert marker in content, f"{rel_path} lacks {marker!r}"


def test_finetune_config_has_training_keys():
    content = (PROJECT_ROOT / "kenobi/configs/training/dit_finetune.yaml").read_text(
        encoding="utf-8"
    )
    for key in ("batch_size", "optimizer", "scheduler", "use_ema", "loss:"):
        assert key in content, f"dit_finetune.yaml lacks {key!r}"
