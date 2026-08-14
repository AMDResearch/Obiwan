# Learning Path Scripts

**Runnable code examples for each stage of the Diffusion Forcing + WAN2.1 learning path**

---

## 📋 Prerequisites

### Python Environment

These scripts require PyTorch and related libraries. If using Obiwan's environment:

```bash
# Activate Obiwan's virtual environment
source venv/bin/activate

# Or use the diffusion-forcing-transformer environment
source diffusion-forcing-transformer/venv/bin/activate
```

### Required Packages

- PyTorch
- matplotlib (for visualizations)
- einops (for tensor operations in stages 4+)

---

## 🚀 Running the Scripts

### Individual Stages

```bash
cd yoda/scripts/learning

# Stage 1: Independent Noise Levels
python stage1_noise_comparison.py

# Stage 2: Forward Diffusion Process
python stage2_forward_process.py

# Stage 3: History Guidance
python stage3_history_guidance.py

# Stage 4: Manager Mechanics
python stage4_manager_mechanics.py

# Stage 5: WAN Integration
python stage5_wan_integration.py

# Stage 6: Concrete Adapters
python stage6_concrete_adapter.py
```

### All Stages

```bash
cd yoda/scripts/learning

for script in stage*.py; do
    echo "Running $script..."
    python "$script"
    echo ""
done
```

---

## 📝 What Each Script Does

### stage1_noise_comparison.py
- Compares standard vs. Diffusion Forcing noise scheduling
- Shows WAN VAE latent space dimensions
- Demonstrates context frame creation (k=0)
- **Outputs**: Console text + optional PNG visualizations

### stage2_forward_process.py
- Implements forward diffusion formula
- Creates alpha schedules
- Applies per-frame noise to latents
- **Outputs**: Console text showing alpha values per frame

### stage3_history_guidance.py
- Simulates history guidance process
- Demonstrates unconditional vs. conditional forward passes
- Shows CFG formula application
- **Outputs**: Console text with guidance calculations

### stage4_manager_mechanics.py
- Demonstrates batch expansion
- Shows prepare() method simulation
- Shows compose() method simulation
- **Outputs**: Console text with shape transformations

### stage5_wan_integration.py
- Displays component mapping (DFoT → Obiwan)
- Shows integration points
- Presents MVP implementation strategy
- **Outputs**: Console text with architecture overview

### stage6_concrete_adapter.py
- Shows adapter class structures
- Displays directory organization
- Provides Hydra config examples
- Shows implementation checklist
- **Outputs**: Console text with code templates

---

## 🎯 Learning Order

**Recommended**: Follow stages 1-6 in order, as each builds on previous concepts.

**Quick overview**: Run all scripts at once to see the complete flow.

**Deep dive**: Run one stage, read its documentation, modify the code, run again.

---

## 🔧 Customization

All scripts are designed to be educational templates. Feel free to:

- Modify batch sizes and dimensions
- Change noise schedules
- Adjust guidance scales
- Add your own visualizations
- Integrate with actual WAN2.1 models (after Stage 5)

---

## 📚 Documentation

Each script corresponds to a documentation file:

| Script | Documentation |
|--------|---------------|
| `stage1_noise_comparison.py` | `yoda/docs/learning-path/stage1-noise-independence.md` |
| `stage2_forward_process.py` | `yoda/docs/learning-path/stage2-forward-process.md` |
| `stage3_history_guidance.py` | `yoda/docs/learning-path/stage3-history-guidance.md` |
| `stage4_manager_mechanics.py` | `yoda/docs/learning-path/stage4-manager-mechanics.md` |
| `stage5_wan_integration.py` | `yoda/docs/learning-path/stage5-wan-integration.md` |
| `stage6_concrete_adapter.py` | `yoda/docs/learning-path/stage6-concrete-adapter.md` |

---

## ✅ Verification

To verify everything is set up correctly:

```bash
# Check Python environment
python --version  # Should be 3.8+

# Check PyTorch
python -c "import torch; print(f'PyTorch {torch.__version__}')"

# Check matplotlib
python -c "import matplotlib; print(f'matplotlib {matplotlib.__version__}')"

# Check einops (needed for stages 4+)
python -c "import einops; print(f'einops {einops.__version__}')"
```

---

## 🐛 Troubleshooting

### ModuleNotFoundError: No module named 'torch'

```bash
# Activate correct environment
source /path/to/venv/bin/activate

# Or install PyTorch
pip install torch torchvision matplotlib einops
```

### Import errors for Obiwan modules

These scripts are standalone demos and don't require Obiwan to be installed. They simulate the concepts with simple PyTorch code.

For actual WAN2.1 integration (Stage 6), you'll need the full Obiwan installation.

---

## 🎓 Next Steps

After running all scripts:

1. Review the outputs and understand each concept
2. Read the detailed documentation for each stage
3. Modify scripts to experiment with different parameters
4. Proceed to Stage 6 implementation for real WAN2.1 integration

---

**Happy Learning!** 🚀

*These scripts are part of the Obiwan Diffusion Forcing learning path.*
