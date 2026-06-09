#!/bin/bash
# Source this file before running scenesmith on aarch64.
# Sets up runtime env vars that the build doesn't bake in.

# Activate the venv if not already active.
SCENESMITH_ROOT="${SCENESMITH_ROOT:-/workspace}"
if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ -f "${SCENESMITH_ROOT}/.venv/bin/activate" ]; then
        source "${SCENESMITH_ROOT}/.venv/bin/activate"
    elif [ -f /home/dev/.venv/bin/activate ]; then
        source /home/dev/.venv/bin/activate
    fi
fi

# CUDA 12.8 toolkit (for any runtime nvcc invocations / nvdiffrast JIT).
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:${PATH:-}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# Our locally-built OIIO 2.5 (apt OIIO is 2.2 — too old for Blender 4.5).
export LD_LIBRARY_PATH=${SCENESMITH_ROOT}/build/oiio_install/lib:$LD_LIBRARY_PATH

# Open3D's pybind .so on aarch64+py3.12 needs a larger static TLS reserve.
export GLIBC_TUNABLES="glibc.rtld.optional_static_tls=2000000"

# sam3d_objects.init module is not present; skip its init guard.
export LIDRA_SKIP_INIT=1

# flash_attn / xformers have no aarch64 wheels — fall back to torch SDPA.
export ATTN_BACKEND=sdpa
export SPARSE_ATTN_BACKEND=sdpa

# Blackwell sm_103: compile extensions for sm_100 + PTX (nvcc 12.8 lacks
# direct sm_103 codegen but PTX JIT-promotes at runtime).
export TORCH_CUDA_ARCH_LIST="10.0+PTX"

# Quiet down spurious "error code=22, release->address=..." lines that come
# from Open3D's TLS deallocator on aarch64. They are noise, not failures.
# Uncomment if you want them silenced wholesale:
#   exec 2> >(grep --line-buffered -v 'error code=22,\s*release->address=' >&2)

# cumm/spconv: pick CUDA arch from env instead of shelling to nvidia-smi
# (NVML/nvidia-smi can transiently fail with "Failed to initialize NVML";
# torch CUDA still works, so don't let cumm's arch probe break imports).
export CUMM_CUDA_ARCH_LIST="9.0;10.0+PTX"
export CUMM_CUDA_VERSION="12.8"
