#!/usr/bin/env bash
# Set up Isaac Lab v3.0.0 GA + Isaac Sim + auxiliary tools on a Brev GPU instance.
# Usage: bash scripts/brev/setup_brev.sh [--with-fem] [--with-sionna] [--with-blender]
set -euo pipefail

WITH_FEM=0
WITH_SIONNA=0
WITH_BLENDER=0
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
for arg in "$@"; do
    case "$arg" in
        --with-fem) WITH_FEM=1 ;;
        --with-sionna) WITH_SIONNA=1 ;;
        --with-blender) WITH_BLENDER=1 ;;
    esac
done

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo -n"
fi

export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export DEBIAN_FRONTEND=noninteractive
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PATH="$HOME/.local/bin:$PATH"
WORK_DIR="${HV22KV_WORK_DIR:-$HOME/workspace}"
mkdir -p "$WORK_DIR"

echo ">>> [1/5] Checking GPU..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$WORK_DIR"

echo ">>> [2/5] Checking Vulkan/EGL/FFmpeg/font libs for headless Isaac Sim..."
if ! command -v vulkaninfo >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1; then
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get update -qq </dev/null
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        -o Dpkg::Options::="--force-confdef" -o Dpkg::Options::="--force-confold" \
        git curl fonts-dejavu-core ffmpeg \
        libxt6 libglu1-mesa libvulkan1 vulkan-tools \
        libx11-6 libxext6 libgl1 libegl1 libglx0 libgles2 </dev/null
    if [ "$WITH_FEM" -eq 1 ]; then
        $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
            -o Dpkg::Options::="--force-confdef" -o Dpkg::Options::="--force-confold" \
            gmsh elmerfem-csc </dev/null || echo "[Warn] Elmer FEM package unavailable on this distro"
    fi
else
    echo ">>> System Vulkan/FFmpeg libraries already installed (skipping apt-get)."
fi

echo ">>> [3/5] Installing uv..."
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo ">>> [4/5] Installing Isaac Lab v3.0.0 GA + Isaac Sim (~15-20 GB on first boot)..."
if [ ! -d "$WORK_DIR/IsaacLab" ]; then
    git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$WORK_DIR/IsaacLab"
fi
cd "$WORK_DIR/IsaacLab"
if [ ! -x ".venv/bin/python" ]; then
    uv sync --extra isaacsim
fi

echo ">>> [5/5] Installing Python extras & verifying imports..."
uv pip install --python .venv/bin/python imageio imageio-ffmpeg pillow matplotlib rsl-rl-lib
if [ "$WITH_SIONNA" -eq 1 ] && [ ! -x "$WORK_DIR/.venv_sionna/bin/python" ]; then
    # Install Sionna + TensorFlow in a separate venv to AVOID protobuf/torch conflicts with Isaac Lab
    uv venv "$WORK_DIR/.venv_sionna" --python 3.11 || uv venv "$WORK_DIR/.venv_sionna"
    uv pip install --python "$WORK_DIR/.venv_sionna/bin/python" numpy sionna tensorflow || echo "[Warn] Sionna install failed"
fi

.venv/bin/python -c "import torch, isaaclab, PIL, imageio; print('READY | torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| isaaclab:', isaaclab.__file__)"
if [ "$WITH_BLENDER" -eq 1 ]; then
    bash "$SCRIPT_DIR/install_blender.sh" "$WORK_DIR/blender" || echo "[Warn] Blender install failed; keeping uploaded/procedural CAD assets"
fi
