#!/usr/bin/env bash
# Executed on the remote Brev GPU instance via bash (avoids nested quoting and sh/dash pipefail issues).
# Usage: bash scripts/brev/remote_job.sh <run_mode> <max_iter> <num_envs> <with_fem> <with_sionna>
set -euo pipefail

RUN_MODE="${1:-all}"
MAX_ITER="${2:-200}"
NUM_ENVS="${3:-256}"
WITH_FEM="${4:-0}"
WITH_SIONNA="${5:-0}"

export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y

REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_DIR"
mkdir -p outputs/logs outputs/videos outputs/weights outputs/plots

pack_outputs() {
    cd "$REPO_DIR" 2>/dev/null || return 0
    tar --exclude='outputs/logs/brev_local.log' --exclude='outputs/logs/last_run_status.json' \
        -czf /tmp/hv22kv_outputs.tar.gz outputs/ data/field_map_22kv.npz data/sionna_5g_lut.npz 2>/dev/null || true
}
trap pack_outputs EXIT

cad_assets_ready() {
    [ -f assets/cad/bucket_truck.usdc ] \
        && [ -f assets/cad/frp_bucket_pedestal.usdc ] \
        && [ -f assets/cad/hotline_clamp.usdc ] \
        && [ -f assets/cad/fco_fuse_tube_c.usdc ] \
        && [ -f assets/cad/fco_hood_hardware.usdc ]
}

SETUP_FLAGS=()
[ "$WITH_FEM" -eq 1 ] && SETUP_FLAGS+=(--with-fem)
[ "$WITH_SIONNA" -eq 1 ] && SETUP_FLAGS+=(--with-sionna)
if ! cad_assets_ready; then
    SETUP_FLAGS+=(--with-blender)
fi

{
    echo "=== REMOTE START ==="
    date -u
    echo "host=$(hostname) user=$(whoami) pwd=$PWD mode=$RUN_MODE max_iter=$MAX_ITER num_envs=$NUM_ENVS"

    bash scripts/brev/setup_brev.sh "${SETUP_FLAGS[@]}"
    # shellcheck disable=SC1091
    source "$HOME/workspace/IsaacLab/.venv/bin/activate"
    export PATH="$HOME/.local/bin:$PATH"
    export ACCEPT_EULA=Y
    export OMNI_KIT_ACCEPT_EULA=YES
    export PRIVACY_CONSENT=Y
    export HV22KV_ROOT="$REPO_DIR"

    # Save remote environment diagnostics for quick debugging
    {
        echo "date_utc: $(date -u)"
        uname -a
        nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
        df -h "$HOME/workspace" /tmp
        echo "isaaclab_git: $(git -C "$HOME/workspace/IsaacLab" describe --tags --always 2>/dev/null || echo unknown)"
        python -c "import sys, torch, isaaclab; import isaaclab_assets.robots.universal_robots as ur; print('python:', sys.version.split()[0], 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'isaaclab:', getattr(isaaclab, '__version__', '?'), 'ur_attrs:', [a for a in dir(ur) if 'UR10' in a])"
        for b in gmsh ElmerSolver ElmerGrid omc ffmpeg blender; do
            echo "bin_${b}: $(command -v "$b" 2>/dev/null || echo missing)"
        done
    } > outputs/logs/remote_env_diag.txt 2>&1 || true
    cat outputs/logs/remote_env_diag.txt || true

    echo ">>> [Remote] Generating 1:1 USD assets, PBR textures, CAD & CC0 3D models..."
    python scripts/generate_assets.py
    if ! cad_assets_ready; then
        BLENDER_BIN="$(command -v blender 2>/dev/null || true)"
        [ -z "$BLENDER_BIN" ] && [ -x "$HOME/workspace/blender/blender" ] && BLENDER_BIN="$HOME/workspace/blender/blender"
        if [ -n "$BLENDER_BIN" ]; then
            echo ">>> [Remote] Rebuilding missing CAD .usdc files with Blender..."
            "$BLENDER_BIN" --background --python-exit-code 1 --python scripts/build_blender_assets.py -- --out assets/cad \
                || echo "[Warn] Blender CAD rebuild failed; using procedural fallbacks"
        else
            echo "[Warn] CAD .usdc missing and Blender unavailable; using procedural fallbacks"
        fi
    fi
    python scripts/fetch_cc0_assets.py --models || echo "[Warn] CC0 asset fetch partially failed; keeping fallbacks"
    python scripts/prepare_cc0_models.py || echo "[Warn] CC0 model alignment skipped; keeping procedural props"
    python scripts/generate_assets.py --usd-only
    python scripts/export_modelica.py

    if [ "$WITH_FEM" -eq 1 ] && command -v ElmerSolver >/dev/null 2>&1; then
        echo ">>> [Remote] Running Elmer FEM electrostatics..."
        python scripts/build_field_map.py
        bash data/elmer/run_elmer.sh || echo "[Warn] Elmer run failed, keeping CSM 3D field map"
    fi
    python scripts/build_field_map.py

    if [ "$WITH_SIONNA" -eq 1 ] && [ -x "$HOME/workspace/.venv_sionna/bin/python" ]; then
        echo ">>> [Remote] Calibrating 5G NR LUT with NVIDIA Sionna..."
        "$HOME/workspace/.venv_sionna/bin/python" scripts/run_sionna_5g.py || python scripts/run_sionna_5g.py
    elif [ ! -f data/sionna_5g_lut.npz ]; then
        python scripts/run_sionna_5g.py
    fi

    if [ "$RUN_MODE" = "smoke" ]; then
        echo ">>> [Remote] Running 4s smoke test video (public 5G eMBB)..."
        python scripts/run_isaac_demo.py --task clamp_install --network 5g_embb_rural --max_steps 120
    fi

    if [ "$RUN_MODE" = "demo" ] || [ "$RUN_MODE" = "all" ]; then
        echo ">>> [Remote] Recording 4 HUD MP4 demo videos (public 5G eMBB + 4G LTE slip)..."
        python scripts/run_isaac_demo.py --task clamp_install --network 5g_embb_rural
        python scripts/run_isaac_demo.py --task fco_open --network 5g_embb_rural
        python scripts/run_isaac_demo.py --task fco_close --network 5g_embb_rural
        python scripts/run_isaac_demo.py --task clamp_install --network 4g_lte --mode teleop_only --inject_slip
    fi

    if [ "$RUN_MODE" = "train" ] || [ "$RUN_MODE" = "all" ]; then
        echo ">>> [Remote] Training PPO (rsl-rl v5)..."
        python scripts/train_isaac_rl.py --task HV22kV-Clamp-SharedAutonomy-v0 --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITER"
    fi

    echo "=== REMOTE DONE ==="
    date -u
} 2>&1 | tee /tmp/hv22kv_remote.log
