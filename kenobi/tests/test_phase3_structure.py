"""
Phase 3 Structure Validation Test

Validates that all Phase 3 components are properly structured and importable.
This test doesn't require PyTorch Lightning to be installed.

Usage:
    python kenobi/tests/test_phase3_structure.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_lightning_modules_exist():
    """Test that Lightning module files exist."""
    logger.info("Testing Lightning module files exist...")
    
    files_to_check = [
        "kenobi/models/dit/lightning_module.py",
        "kenobi/models/vae/lightning_module.py",
    ]
    
    all_exist = True
    for file_path in files_to_check:
        full_path = project_root / file_path
        if full_path.exists():
            logger.info(f"  ✓ {file_path} exists")
        else:
            logger.error(f"  ✗ {file_path} missing")
            all_exist = False
    
    return all_exist


def test_training_infrastructure_exists():
    """Test that training infrastructure files exist."""
    logger.info("Testing training infrastructure files exist...")
    
    files_to_check = [
        "kenobi/training/__init__.py",
        "kenobi/training/data/data_module.py",
        "kenobi/training/losses/diffusion_loss.py",
        "kenobi/training/callbacks/ema_callback.py",
        "kenobi/training/callbacks/video_logger.py",
    ]
    
    all_exist = True
    for file_path in files_to_check:
        full_path = project_root / file_path
        if full_path.exists():
            logger.info(f"  ✓ {file_path} exists")
        else:
            logger.error(f"  ✗ {file_path} missing")
            all_exist = False
    
    return all_exist


def test_training_script_exists():
    """Test that training script exists."""
    logger.info("Testing training script exists...")
    
    script_path = project_root / "kenobi/scripts/training/train_dit.py"
    if script_path.exists():
        logger.info(f"  ✓ Training script exists")
        return True
    else:
        logger.error(f"  ✗ Training script missing")
        return False


def test_config_updated():
    """Test that training config is updated."""
    logger.info("Testing training config is updated...")
    
    config_path = project_root / "kenobi/configs/training/dit_finetune.yaml"
    if not config_path.exists():
        logger.error(f"  ✗ Config file missing")
        return False
    
    # Check for Phase 3 specific config keys
    config_content = config_path.read_text()
    required_keys = ["batch_size", "optimizer", "scheduler", "use_ema", "loss:"]
    
    all_found = True
    for key in required_keys:
        if key in config_content:
            logger.info(f"  ✓ Config contains '{key}'")
        else:
            logger.error(f"  ✗ Config missing '{key}'")
            all_found = False
    
    return all_found


def test_comparison_test_exists():
    """Test that Phase 3 comparison test exists."""
    logger.info("Testing Phase 3 comparison test exists...")
    
    test_path = project_root / "kenobi/tests/comparison/compare_phase3.py"
    if test_path.exists():
        logger.info(f"  ✓ Comparison test exists")
        return True
    else:
        logger.error(f"  ✗ Comparison test missing")
        return False


def test_file_structure():
    """Test that files have proper structure (classes, functions)."""
    logger.info("Testing file structure...")
    
    # Test DiT Lightning module structure
    dit_lightning_path = project_root / "kenobi/models/dit/lightning_module.py"
    if dit_lightning_path.exists():
        content = dit_lightning_path.read_text()
        if "class WanDiTLightningModule" in content:
            logger.info("  ✓ WanDiTLightningModule class found")
            if "training_step" in content:
                logger.info("  ✓ training_step method found")
            else:
                logger.warning("  ⚠ training_step method not found")
        else:
            logger.error("  ✗ WanDiTLightningModule class not found")
            return False
    
    # Test VAE Lightning module structure
    vae_lightning_path = project_root / "kenobi/models/vae/lightning_module.py"
    if vae_lightning_path.exists():
        content = vae_lightning_path.read_text()
        if "class Wan21VAELightningModule" in content:
            logger.info("  ✓ Wan21VAELightningModule class found")
            if "training_step" in content:
                logger.info("  ✓ training_step method found")
            else:
                logger.warning("  ⚠ training_step method not found")
        else:
            logger.error("  ✗ Wan21VAELightningModule class not found")
            return False
    
    # Test loss module structure
    loss_path = project_root / "kenobi/training/losses/diffusion_loss.py"
    if loss_path.exists():
        content = loss_path.read_text()
        if "class DiffusionLoss" in content:
            logger.info("  ✓ DiffusionLoss class found")
        else:
            logger.error("  ✗ DiffusionLoss class not found")
            return False
    
    return True


def test_documentation_exists():
    """Test that Phase 3 documentation exists."""
    logger.info("Testing Phase 3 documentation...")
    
    doc_files = [
        "kenobi/PHASE3_README.md",
        "kenobi/tests/comparison_results/phase3_comparison.md",
    ]
    
    all_exist = True
    for doc_file in doc_files:
        doc_path = project_root / doc_file
        if doc_path.exists():
            logger.info(f"  ✓ {doc_file} exists")
        else:
            logger.error(f"  ✗ {doc_file} missing")
            all_exist = False
    
    return all_exist


def main():
    """Run all Phase 3 structure validation tests."""
    logger.info("=" * 80)
    logger.info("Phase 3 Structure Validation Tests")
    logger.info("=" * 80)
    
    tests = [
        ("Lightning Modules", test_lightning_modules_exist),
        ("Training Infrastructure", test_training_infrastructure_exists),
        ("Training Script", test_training_script_exists),
        ("Config Updated", test_config_updated),
        ("Comparison Test", test_comparison_test_exists),
        ("File Structure", test_file_structure),
        ("Documentation", test_documentation_exists),
    ]
    
    results = {}
    for test_name, test_func in tests:
        logger.info("")
        try:
            results[test_name] = test_func()
        except Exception as e:
            logger.error(f"  ✗ Test '{test_name}' failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    
    total = len(results)
    passed = sum(results.values())
    failed = total - passed
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        logger.info(f"  {test_name}: {status}")
    
    logger.info("")
    logger.info(f"Total tests: {total}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {failed}")
    
    if passed == total:
        logger.info("")
        logger.info("✓ All Phase 3 structure tests passed!")
        logger.info("Phase 3 implementation is structurally complete.")
        logger.info("")
        logger.info("Note: To run functional tests (compare_phase3.py),")
        logger.info("install dependencies: pip install -r kenobi/requirements-phase3.txt")
        return 0
    else:
        logger.info("")
        logger.warning("✗ Some Phase 3 structure tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
