#!/bin/bash

# Non-interactive SAM3D installation for Docker builds.
# Differences from install_sam3d.sh:
# - No interactive prompts (auto-accept everything).
# - Skips CUDA detection/installation (already in base image).
# - Skips HuggingFace checkpoint download (mounted at runtime).
# - Keeps: repo cloning, dependency installation, CUDA package builds.

set -euo pipefail

echo "========================================="
echo "SAM3D Docker Installation"
echo "========================================="
echo ""

# CUDA is pre-installed in the Docker image.
echo "Using CUDA_HOME: ${CUDA_HOME}"
nvcc --version

export VIRTUAL_ENV="${VIRTUAL_ENV:-/app/.venv}"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

echo ""
echo "Step 1: Cloning repositories..."

mkdir -p external
cd external

# Clone SAM 3D Objects repository.
if [ ! -d "sam-3d-objects" ]; then
    git clone https://github.com/facebookresearch/sam-3d-objects.git
    echo "Cloned sam-3d-objects"
else
    echo "sam-3d-objects already exists"
fi

# Clone SAM3 repository.
if [ ! -d "SAM3" ]; then
    git clone https://github.com/facebookresearch/sam3.git SAM3
    echo "Cloned SAM3"
else
    echo "SAM3 already exists"
fi

echo ""
echo "Step 2: Installing SAM3..."
cd SAM3
# The notebooks extra pulls decord, which has no aarch64 cp312 wheel. The
# runtime SceneSmith import path only needs the SAM3 package itself.
uv pip install -e .
cd ..
echo "SAM3 installed"

echo ""
echo "Step 3: Installing SAM 3D Objects dependencies..."

cd sam-3d-objects

echo ""
echo "Building CUDA 12.8 sparse convolution stack..."
uv pip install --upgrade pip setuptools wheel pybind11 pccm ccimport ninja

if [ ! -d "../cumm" ]; then
    git clone --recursive --branch v0.8.2 https://github.com/FindDefinition/cumm.git ../cumm
fi

(
    cd ../cumm
    git submodule update --init --recursive
    CUMM_CUDA_VERSION=12.8 \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0+PTX}" \
    uv pip install --no-build-isolation -e .
)

if [ ! -d "../spconv" ]; then
    git clone --recursive --branch v2.3.8 https://github.com/traveller59/spconv.git ../spconv
fi

(
    cd ../spconv
    git submodule update --init --recursive
    rm -rf build dist *.egg-info
    CUMM_CUDA_VERSION=12.8 \
    SPCONV_DISABLE_JIT=1 \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0+PTX}" \
    python setup.py bdist_wheel
    uv pip install --no-deps --force-reinstall dist/spconv_cu128-*.whl

    site_packages="$(python - <<'PY'
import site
paths = site.getsitepackages()
print(next(p for p in paths if p.endswith("site-packages")))
PY
)"
    if ! ls "${site_packages}"/spconv/core_cc*.so >/dev/null 2>&1; then
        core_so="$(find . -name 'core_cc*.so' -type f | head -n 1)"
        if [ -z "${core_so}" ]; then
            echo "ERROR: built spconv wheel did not include core_cc and no built core_cc*.so was found"
            exit 1
        fi
        cp "${core_so}" "${site_packages}/spconv/"
    fi
)

python - <<'PY'
import spconv.pytorch
print("Verified import spconv.pytorch")
PY

# Install inference/runtime dependencies only. The full requirements.txt includes
# training, notebook, x86-only, and CUDA-12.1-pinned packages that are not viable
# on aarch64/Python 3.12.
echo "Installing sam-3d-objects inference dependencies..."
uv pip install \
    astor==0.8.1 \
    async-timeout==4.0.3 \
    colorama==0.4.6 \
    deprecation==2.1.0 \
    easydict==1.13 \
    einops-exts==0.0.4 \
    exceptiongroup==1.2.0 \
    fasteners==0.19 \
    fvcore==0.1.5.post20221221 \
    gdown==5.2.0 \
    h5py==3.12.1 \
    hydra-submitit-launcher==1.2.0 \
    igraph==0.11.8 \
    lightning==2.5.5 \
    jsonlines==4.0.0 \
    jsonpickle==3.0.4 \
    loguru==0.7.2 \
    optree==0.14.1 \
    orjson==3.10.0 \
    pycocotools==2.0.7 \
    pydot==1.4.2 \
    pymeshfix==0.17.0 \
    randomname==0.2.1 \
    roma==1.5.1 \
    rootutils==1.0.7 \
    scikit-image==0.23.1 \
    sentence-transformers==2.6.1 \
    simplejson==3.19.2 \
    smplx==0.1.28 \
    timm==0.9.16

# Install CUDA-dependent packages with --no-build-isolation.
echo ""
echo "Installing gsplat..."
uv pip install --no-build-isolation \
    "git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"

echo ""
echo "Installing nvdiffrast..."
uv pip install --no-build-isolation \
    "git+https://github.com/NVlabs/nvdiffrast.git"

echo ""
echo "Pre-compiling nvdiffrast CUDA extensions..."
python3 << 'PYEOF'
import sys
import os

try:
    import torch

    if not torch.cuda.is_available():
        print("SKIP: CUDA not available - pre-compilation will happen on first use")
        sys.exit(0)

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"CUDA: {torch.version.cuda}")
    print("Compiling nvdiffrast CUDA kernels...")

    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext()

    import torch.utils.cpp_extension as cpp_ext
    build_dir = cpp_ext._get_build_directory("nvdiffrast_plugin", False)
    so_path = os.path.join(build_dir, "nvdiffrast_plugin.so")

    if os.path.exists(so_path):
        size_mb = os.path.getsize(so_path) / (1024 * 1024)
        print(f"SUCCESS: {so_path} ({size_mb:.1f} MB)")
    else:
        print("WARNING: .so file not found, compilation may have failed")
        sys.exit(1)

except Exception as e:
    print(f"Pre-compilation failed: {e}")
    print("NOTE: nvdiffrast will compile on first SAM3D use")
    sys.exit(0)  # Non-fatal.
PYEOF

echo ""
echo "Installing kaolin 0.17.0..."
IGNORE_TORCH_VER=1 uv pip install --no-build-isolation --no-deps \
    "git+https://github.com/NVIDIAGameWorks/kaolin.git@v0.17.0"

echo ""
echo "Installing pytorch3d from source..."
uv pip install --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git"

echo ""
echo "Installing inference dependencies..."
uv pip install seaborn==0.13.2 gradio==5.49.0 imageio ipycanvas==0.14.1

echo ""
echo "Installing MoGe depth model..."
uv pip install "git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"

cd ..

echo ""
echo "========================================="
echo "SAM3D Docker Installation Complete!"
echo "========================================="
echo ""
echo "Checkpoints must be mounted at runtime:"
echo "  -v ./external/checkpoints:/app/external/checkpoints"
echo ""
