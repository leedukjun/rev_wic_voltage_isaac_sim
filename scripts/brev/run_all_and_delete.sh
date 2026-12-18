#!/usr/bin/env bash
# Run the FULL closed-loop workflow (non-interactive) on NVIDIA Brev and ALWAYS DELETE the instance upon completion:
#   1. Create GPU instance (unique timestamped name, default L40S)
#   2. Install Isaac Sim + Isaac Lab v3.0.0 GA + Gmsh/Elmer FEM
#   3. Generate 1:1 USD assets, solve electric field (Elmer FEM / CSM 3D), export Modelica & 5G LUT
#   4. Record ALL 4 HUD MP4 videos (clamp, fco_open, fco_close, 4G slip + CBF)
#   5. Train PPO (rsl-rl v5, 200 iterations)
#   6. Pull all videos, weights, field map & logs back to local machine (even on error/timeout)
#   7. DELETE Brev instance IMMEDIATELY (retry 3 times + print `brev ls` confirmation)
#   8. Re-run 40-scenario benchmark & update `docs/ANALYSIS_REPORT.md` on local CPU (zero GPU cost)
#
# Prerequisite: logged in via `brev login` once on this machine.
#
# Usage:
#   bash scripts/brev/run_all_and_delete.sh
#   bash scripts/brev/run_all_and_delete.sh --gpu L4 --mode demo   # faster, skips PPO training
#   bash scripts/brev/run_all_and_delete.sh --with-sionna          # includes NVIDIA Sionna calibration (~5 GB)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STAMP="$(date +%m%d-%H%M%S)"
INST_NAME="hv22kv-${STAMP}"

exec bash "$SCRIPT_DIR/run_on_brev.sh" \
    --name "$INST_NAME" \
    --gpu L40S \
    --mode all \
    --max-iter 200 \
    --num-envs 256 \
    --timeout-min 90 \
    --with-fem \
    --with-benchmark \
    --yes \
    --auto-delete \
    "$@"
