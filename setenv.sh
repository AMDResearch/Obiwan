# These are rocm-specific post-install steps to get pytorch
# working on rocm.
#
# Surface failures: previously this script had no `set -e`, so a failed
# `python setup.py install` (e.g. the flash-attention build below) would be
# silently swallowed and `make venv` would still report success, leaving the
# venv with a missing flash_attn package. Treat all errors as fatal now;
# best-effort steps are explicitly guarded with `|| true`.
set -euo pipefail

# Which PyTorch build to install depends on the GPU class, not on the machine's
# name: AMD Instinct (datacenter) parts take the stable ROCm wheels from the
# pytorch.org index, Radeon workstation parts take the wheels from
# repo.radeon.com. Detect the class from the actual gfx target so this works on
# any host, and allow an explicit override for unusual setups.
#   OBIWAN_GPU_CLASS=instinct|radeon
# Instinct gfx targets: gfx908 (MI100), gfx90a (MI2xx), gfx942 (MI3xx), gfx950.
# Reference for the Instinct wheel line:
# https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html
detect_gpu_class() {
    if [[ -n "${OBIWAN_GPU_CLASS:-}" ]]; then
        echo "${OBIWAN_GPU_CLASS}"
        return
    fi
    local targets=""
    if command -v rocminfo >/dev/null 2>&1; then
        targets="$(rocminfo 2>/dev/null | grep -o 'gfx[0-9a-f]*' | sort -u | tr '\n' ' ')" || true
    fi
    case "${targets}" in
        *gfx908*|*gfx90a*|*gfx942*|*gfx950*) echo "instinct" ;;
        *)                                   echo "radeon" ;;
    esac
}

GPU_CLASS="$(detect_gpu_class)"
echo "setenv.sh: GPU class = ${GPU_CLASS} (override with OBIWAN_GPU_CLASS=instinct|radeon)"

if [[ "${GPU_CLASS}" == "instinct" ]]; then
    PYTORCH_ROCM_INDEX="https://download.pytorch.org/whl/rocm7.2"
    TORCH_VERSION="2.12.1+rocm7.2"
    TV_VERSION="0.27.1+rocm7.2"

    # Uninstall CUDA PyTorch pulled in via requirements.txt (tolerate not-installed).
    # torchaudio is intentionally omitted: it is unused by obiwan and its 2.11.0 pin
    # conflicts with torch 2.12.1 on this index.
    pip3 uninstall --yes torch torchvision torchaudio triton triton-rocm pytorch-triton pytorch-triton-rocm || true
    pip3 install --no-input \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TV_VERSION}" \
        --index-url "${PYTORCH_ROCM_INDEX}"
else
    # ROCm 7.2 PyTorch wheels for Ubuntu 24.04 (Python 3.12)
    # https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html

    # Download only if packages do not exist in project root
    if ! [ -f "torch-2.9.1+rocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl" ]; then
        wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl
    fi
    if ! [ -f "torchvision-0.24.0+rocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl" ]; then
        wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl
    fi
    if ! [ -f "triton-3.5.1+rocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl" ]; then
        wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/triton-3.5.1%2Brocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl
    fi
    if ! [ -f "torchaudio-2.9.0+rocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl" ]; then
        wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchaudio-2.9.0%2Brocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl
    fi

    # uninstall the default "CUDA" based packages (tolerate not-installed)
    pip3 uninstall --yes torch torchvision triton torchaudio || true
    # install the ROCm 7.2 packages (triton first, then torch, then torchvision/torchaudio)
    pip3 install --no-input triton-3.5.1+rocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl
    pip3 install --no-input torch-2.9.1+rocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl
    pip3 install --no-input torchvision-0.24.0+rocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl
    pip3 install --no-input torchaudio-2.9.0+rocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl
    pip3 install --no-input onnxruntime-rocm -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/

fi

# Install flash-attention for ROCm. Idempotent across re-runs.
pushd venv/ >/dev/null

if [ ! -d flash-attention ]; then
    git clone --recursive https://github.com/ROCm/flash-attention.git
fi

pushd flash-attention >/dev/null
git submodule update --init --recursive

export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
export BUILD_TYPE="rocm"
pip install --no-build-isolation .
popd >/dev/null
popd >/dev/null
