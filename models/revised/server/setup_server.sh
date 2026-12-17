#!/usr/bin/env bash
# Build the two training environments (user space, no sudo). Run from the
# repository, after cloning the pinned Detectron2, MaskFormer and Mask2Former sources:
#
#   cd models/revised
#   bash server/setup_server.sh            # report + build (conda/mamba must exist)
#   bash server/setup_server.sh --install-miniforge   # also install Miniforge in $HOME
#
# Reproduces the study environments: Python 3.10.20, PyTorch 2.1.2, CUDA 11.8
# (inside conda; the server driver 570 runs CUDA 11.8 binaries), pinned
# Detectron2 / MaskFormer / Mask2Former sources, panopticapi commit 7bb4655.
# Custom CUDA code is compiled for sm_80 (A100) and sm_89 (RTX 40xx); override with TORCH_CUDA_ARCH_LIST.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # models/revised
PROJECT="$(cd "$HERE/../.." && pwd)"                              # dataset_project
ENV_SPECS="$PROJECT/models/training/environments"
ENVS="${AQUATIC_ENVS:-$ENV_SPECS/.runtime}"
SOURCES="$ENVS/sources"
ARCH="${TORCH_CUDA_ARCH_LIST:-8.0;8.9}"
PANOPTICAPI="git+https://github.com/cocodataset/panopticapi.git@7bb4655548f98f3fedc07bf37e9040a992b054b0"
LOG="$HERE/server/setup_$(hostname)_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "== Server report ($(date -Is))"
hostname; uname -r; grep PRETTY_NAME /etc/os-release || true
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv || true
echo "CPUs: $(nproc)"; free -g | head -2; df -h "$HOME" | tail -1

if ! command -v mamba >/dev/null && ! command -v conda >/dev/null; then
  if [[ "${1:-}" == "--install-miniforge" ]]; then
    curl -fsSL -o /tmp/miniforge.sh \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
    export PATH="$HOME/miniforge3/bin:$PATH"
  else
    echo "No conda/mamba found. Re-run with --install-miniforge (installs into \$HOME only)."; exit 1
  fi
fi
CONDA="$(command -v mamba || command -v conda)"
[ -d "$SOURCES/core/detectron2" ] && [ -d "$SOURCES/mask2/Mask2Former" ] || {
  echo "Sources missing under $SOURCES (clone the pinned sources first)"; exit 1; }

echo "== Compiler toolchain (gcc 11.4)"
[ -x "$ENVS/gcc11_toolchain/bin/x86_64-conda-linux-gnu-cc" ] || \
  "$CONDA" create -y -p "$ENVS/gcc11_toolchain" -c conda-forge gcc_linux-64=11.4.0 gxx_linux-64=11.4.0
export CC="$ENVS/gcc11_toolchain/bin/x86_64-conda-linux-gnu-cc"
export CXX="$ENVS/gcc11_toolchain/bin/x86_64-conda-linux-gnu-c++"

build_env () {   # $1 env name, $2 source dir (core|mask2)
  local name="$1" src="$SOURCES/$2" prefix="$ENVS/$1"
  echo "== Environment $name"
  if [ ! -f "$prefix/.conda_env_complete" ]; then
    # A half-built environment from an earlier failed attempt is rebuilt from scratch.
    if [ -d "$prefix" ]; then
      case "$prefix" in "$ENVS"/*) echo "Removing incomplete environment $prefix"; rm -rf "$prefix" ;; esac
    fi
    # detectron2 (local source), panopticapi (git) and the Mask2Former CUDA op
    # (built from source below) are not installed from PyPI.
    # nodefaults: use only the channels of the original environments (a shared conda would add
    # Anaconda 'defaults', which can mix package sources and prompt for its terms)
    sed -e '/detectron2==0.6/d' -e '/panopticapi==0.1/d' -e '/multiscaledeformableattention==/d' \
        -e '/^prefix:/d' -e '/^channels:/a\  - nodefaults' \
        "$ENV_SPECS/$name/environment.yml" > "/tmp/${name}_env.yml"
    "$CONDA" env create -p "$prefix" -f "/tmp/${name}_env.yml"
    touch "$prefix/.conda_env_complete"
  fi
  local py="$prefix/bin/python"
  export CUDA_HOME="$prefix" FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="$ARCH"
  "$py" -m pip install --no-deps "$PANOPTICAPI"
  "$py" -m pip install --no-build-isolation --no-deps -e "$src/detectron2"
  if [ "$2" = "mask2" ]; then
    (cd "$src/Mask2Former/mask2former/modeling/pixel_decoder/ops" && rm -rf build && "$py" setup.py build install)
  fi
  "$py" - <<'PY'
import torch, detectron2, detectron2._C
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
import panopticapi.evaluation
print("detectron2", detectron2.__version__, detectron2.__file__)
try:
    import MultiScaleDeformableAttention  # mask2former env only
    print("MSDeformAttn ops: ok")
except ImportError:
    pass
PY
}
build_env panoptic_core core
build_env mask2former mask2

echo "== Repository checks (no training)"
cd "$HERE"
export AQUATIC_ENVS="$ENVS"
for m in panoptic_fpn_r50 panoptic_deeplab_r52 maskformer_swin_tiny mask2former_swin_tiny mask2former_r50; do
  ./run.sh "$m" train.py "$m" --seed 42 --check | tail -1
done
echo "Setup finished. Log: $LOG"
