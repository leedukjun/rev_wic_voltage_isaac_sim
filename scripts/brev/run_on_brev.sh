#!/usr/bin/env bash
# NVIDIA Brev orchestration script: create instance -> install Isaac Sim/Lab -> run job -> pull logs & outputs -> delete instance.
#
# Modes (--mode):
#   smoke : record 120-step test clip (4 s) for fastest GPU runtime verification
#   demo  : record ALL 4 HUD MP4 videos (clamp, fco_open, fco_close, 4G slip + CBF)
#   train : train PPO (rsl-rl v5) for Shared Autonomy
#   all   : run both demo (4 videos) + PPO training
#
# Note: For a completely unattended single-command run with auto-deletion, use `run_all_and_delete.sh`
# or pass `--yes --auto-delete`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
INST_NAME="hv22kv-sim"
GPU_NAME="L40S"
INST_TYPES=""         # If empty, auto-lock to affordable 1-GPU instance types (never fall back to 8-GPU!)
RUN_MODE="demo"       # smoke | demo | train | all
DRY_RUN=0
REUSE=0
ASSUME_YES=0
AUTO_DELETE=0
DELETE_ON_SUCCESS=0
WITH_FEM=0
WITH_SIONNA=0
WITH_BENCHMARK=0
MAX_ITER=200
NUM_ENVS=256
TIMEOUT_MIN=90
BOOT_TIMEOUT_SEC=900  # 15 minutes (brev's 300s default is shorter than L40S's ~6m30s boot time!)
JOB_OK=0
OUTPUTS_PULLED=0
CREATE_ATTEMPTED=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) INST_NAME="$2"; shift 2 ;;
        --gpu) GPU_NAME="$2"; shift 2 ;;
        --type) INST_TYPES="$2"; shift 2 ;;
        --mode) RUN_MODE="$2"; shift 2 ;;
        --max-iter) MAX_ITER="$2"; shift 2 ;;
        --num-envs) NUM_ENVS="$2"; shift 2 ;;
        --timeout-min) TIMEOUT_MIN="$2"; shift 2 ;;
        --boot-timeout) BOOT_TIMEOUT_SEC="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --reuse) REUSE=1; shift ;;
        -y|--yes) ASSUME_YES=1; shift ;;
        --auto-delete) AUTO_DELETE=1; shift ;;
        --delete-on-success) DELETE_ON_SUCCESS=1; shift ;;
        --with-fem) WITH_FEM=1; shift ;;
        --with-sionna) WITH_SIONNA=1; shift ;;
        --with-benchmark) WITH_BENCHMARK=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if ! command -v brev >/dev/null 2>&1; then
    echo "[ERROR] 'brev' CLI not found in PATH."
    exit 1
fi

# Lock to affordable 1-GPU instance types to prevent brev from falling back to 2x/4x/8x GPU instances ($9-$36/hr)
if [ -z "$INST_TYPES" ]; then
    case "$(echo "$GPU_NAME" | tr '[:lower:]' '[:upper:]')" in
        L40S) INST_TYPES="massedcompute_L40S,massedcompute_L40,l40s-48gb.1x" ;;
        L40)  INST_TYPES="massedcompute_L40,massedcompute_L40S,l40s-48gb.1x" ;;
        L4)   INST_TYPES="massedcompute_L40,g2-standard-8:nvidia-l4:1,g6.2xlarge,g2-standard-4:nvidia-l4:1" ;;
        *)    INST_TYPES="" ;;
    esac
fi

echo "=== HV22kV Brev Runner ==="
echo "Project           : $PROJECT_DIR"
echo "Instance          : $INST_NAME (reuse=$REUSE)"
echo "GPU / Types       : $GPU_NAME | ${INST_TYPES:-auto-filter} (boot_timeout=${BOOT_TIMEOUT_SEC}s)"
echo "Mode              : $RUN_MODE (max_iter=$MAX_ITER, num_envs=$NUM_ENVS, timeout=${TIMEOUT_MIN}m)"
echo "Extras            : fem=$WITH_FEM sionna=$WITH_SIONNA local_benchmark=$WITH_BENCHMARK"
echo "Delete policy     : auto=$AUTO_DELETE delete-on-success=$DELETE_ON_SUCCESS yes=$ASSUME_YES"

# Non-blocking Brev authentication check (exit immediately if not logged in)
echo ">>> Checking Brev authentication..."
if ! AUTH_OUT=$(timeout 15 bash -c "printf 'n\n' | brev profile 2>&1"); then
    echo "[ERROR] You are not logged in to Brev (or session expired). Please run 'brev login' first!"
    echo "$AUTH_OUT" | tail -n 3
    exit 1
fi

CREATE_ARGS=(--jupyter=false --timeout "$BOOT_TIMEOUT_SEC")
if [ -n "$INST_TYPES" ]; then
    CREATE_ARGS+=(--type "$INST_TYPES")
else
    CREATE_ARGS+=(-g "$GPU_NAME" --min-vram 24 --min-disk 100 --sort price)
fi

if [ "$DRY_RUN" -eq 1 ]; then
    echo ">>> Running brev create --dry-run (NO instance created, NO cost)..."
    brev create "$INST_NAME" "${CREATE_ARGS[@]}" --dry-run </dev/null
    exit 0
fi

if [ "$REUSE" -eq 0 ] && [ "$ASSUME_YES" -eq 0 ]; then
    read -r -p "Create paid Brev GPU instance '$INST_NAME' ($GPU_NAME)? [y/N]: " ans
    if [[ ! "$ans" =~ ^[Yy]$ ]]; then
        echo "Aborted. No instance created."
        exit 0
    fi
fi

mkdir -p "$PROJECT_DIR/outputs/logs"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUN_STAGE="init"
DELETED_OK=0
LOCAL_LOG="$PROJECT_DIR/outputs/logs/brev_local.log"
STATUS_JSON="$PROJECT_DIR/outputs/logs/last_run_status.json"
LOCAL_OUT_TAR="/tmp/hv22kv_outputs_${INST_NAME}.tar.gz"
LOCAL_UP_TAR="/tmp/hv22kv_upload_${INST_NAME}.tar.gz"

# Tee all local stdout/stderr (including brev create/copy/delete) to brev_local.log
if [ "$DRY_RUN" -eq 0 ] && [ "$ASSUME_YES" -eq 1 ]; then
    exec > >(tee "$LOCAL_LOG") 2>&1
fi

write_status() {
    local rc=$1
    local end_utc
    end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    cat > "$STATUS_JSON" <<EOF
{
  "instance": "$INST_NAME",
  "gpu": "$GPU_NAME",
  "mode": "$RUN_MODE",
  "start_utc": "$START_UTC",
  "end_utc": "$end_utc",
  "last_stage": "$RUN_STAGE",
  "exit_code": $rc,
  "job_ok": $([ "$JOB_OK" -eq 1 ] && echo true || echo false),
  "outputs_pulled": $([ "$OUTPUTS_PULLED" -eq 1 ] && echo true || echo false),
  "instance_deleted": $([ "$DELETED_OK" -eq 1 ] && echo true || echo false),
  "local_log": "$LOCAL_LOG",
  "remote_log": "$PROJECT_DIR/outputs/logs/brev_remote.log"
}
EOF
}

delete_instance_with_retry() {
    for attempt in 1 2 3; do
        echo ">>> Deleting Brev instance '$INST_NAME' (attempt $attempt/3)..."
        if timeout 60 brev delete "$INST_NAME" </dev/null; then
            echo ">>> Delete request accepted for '$INST_NAME'."
            DELETED_OK=1
            return 0
        fi
        sleep 5
    done
    echo "[CRITICAL] Failed to auto-delete '$INST_NAME'! Delete manually NOW: brev delete $INST_NAME"
    return 1
}

cleanup() {
    local rc=$?
    set +e
    rm -f "$LOCAL_UP_TAR"
    if [ "$CREATE_ATTEMPTED" -eq 1 ] || [ "$REUSE" -eq 1 ]; then
        if [ "$RUN_STAGE" = "remote_exec" ] || [ "$RUN_STAGE" = "pull" ] || [ "$RUN_STAGE" = "done" ]; then
            echo ">>> Pulling remote log & partial outputs (best-effort)..."
            if [ "${REMOTE_CMD_MODE:-ssh}" = "ssh" ]; then
                timeout 60 scp -o BatchMode=yes -o ConnectTimeout=15 "${INST_NAME}:/tmp/hv22kv_remote.log" "$PROJECT_DIR/outputs/logs/brev_remote.log" </dev/null || true
                if [ "$OUTPUTS_PULLED" -eq 0 ]; then
                    timeout 60 ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$INST_NAME" \
                        "cd ~/workspace/hv22kv_robot_sim 2>/dev/null && tar --exclude='outputs/logs/brev_local.log' --exclude='outputs/logs/last_run_status.json' -czf /tmp/hv22kv_outputs.tar.gz outputs/ data/field_map_22kv.npz data/sionna_5g_lut.npz 2>/dev/null || true" </dev/null || true
                    if timeout 180 scp -o BatchMode=yes -o ConnectTimeout=15 "${INST_NAME}:/tmp/hv22kv_outputs.tar.gz" "$LOCAL_OUT_TAR" </dev/null; then
                        tar -xzf "$LOCAL_OUT_TAR" -C "$PROJECT_DIR" || true
                        rm -f "$LOCAL_OUT_TAR"
                        OUTPUTS_PULLED=1
                    fi
                fi
            else
                timeout 60 brev copy "${INST_NAME}:/tmp/hv22kv_remote.log" "$PROJECT_DIR/outputs/logs/brev_remote.log" </dev/null || true
                if [ "$OUTPUTS_PULLED" -eq 0 ]; then
                    timeout 60 brev exec "$INST_NAME" "cd ~/workspace/hv22kv_robot_sim 2>/dev/null && tar --exclude='outputs/logs/brev_local.log' --exclude='outputs/logs/last_run_status.json' -czf /tmp/hv22kv_outputs.tar.gz outputs/ data/field_map_22kv.npz data/sionna_5g_lut.npz 2>/dev/null || true" </dev/null 2>&1 || true
                    if timeout 180 brev copy "${INST_NAME}:/tmp/hv22kv_outputs.tar.gz" "$LOCAL_OUT_TAR" </dev/null; then
                        tar -xzf "$LOCAL_OUT_TAR" -C "$PROJECT_DIR" || true
                        rm -f "$LOCAL_OUT_TAR"
                        OUTPUTS_PULLED=1
                    fi
                fi
            fi
        fi
        if [ "$AUTO_DELETE" -eq 1 ] || { [ "$DELETE_ON_SUCCESS" -eq 1 ] && [ "$JOB_OK" -eq 1 ]; }; then
            delete_instance_with_retry || true
            echo ">>> Verifying remaining Brev instances:"
            timeout 20 bash -c "printf 'n\n' | brev ls" || true
        else
            echo ">>> [REMINDER] Instance '$INST_NAME' is still running (job_ok=$JOB_OK, rc=$rc)!"
            echo "    Re-run with : bash scripts/brev/run_on_brev.sh --name $INST_NAME --reuse --mode $RUN_MODE"
            echo "    Stop billing: brev delete $INST_NAME && brev ls"
        fi
    fi
    write_status "$rc"
    echo ">>> Debug status saved to $STATUS_JSON"
    sleep 0.2
    exit "$rc"
}
trap 'echo "[SIGNAL] Interrupted (SIGINT) — cleaning up..."; exit 130' INT
trap 'echo "[SIGNAL] Terminated (SIGTERM) — cleaning up..."; exit 143' TERM
trap cleanup EXIT

REMOTE_CMD_MODE="ssh"
wait_for_ssh_ready() {
    local deadline=$(( $(date +%s) + BOOT_TIMEOUT_SEC ))
    local refreshed=0
    local fail_when_ready=0
    echo ">>> Waiting for '$INST_NAME' SSH shell to become READY (up to ${BOOT_TIMEOUT_SEC}s)..."
    while [ "$(date +%s)" -lt "$deadline" ]; do
        local line
        line="$(timeout 20 bash -c "printf 'n\n' | brev ls" 2>/dev/null | grep -F "$INST_NAME" | head -n 1 || true)"
        echo "    [$(date +%H:%M:%S)] ${line:-waiting for status...}"
        if echo "$line" | grep -Eq "FAILED|STOPPED|DELETING|ERROR"; then
            echo "[ERROR] Instance '$INST_NAME' entered unhealthy state: $line"
            return 1
        fi
        if echo "$line" | grep -q "RUNNING" && ! echo "$line" | grep -q "NOT READY"; then
            if [ "$refreshed" -eq 0 ] || [ $((fail_when_ready % 3)) -eq 2 ]; then
                echo "    [$(date +%H:%M:%S)] Refreshing Brev SSH config..."
                timeout 25 brev refresh </dev/null 2>&1 | tail -n 3 || true
                refreshed=1
            fi
            # Probe standard SSH first (clean POSIX stdout/stderr/exit code, no brev exec pipe quirks)
            local probe_out
            probe_out="$(timeout 20 ssh -T -o BatchMode=yes -o ConnectTimeout=12 "$INST_NAME" "echo READY_OK" </dev/null 2>&1 || true)"
            if echo "$probe_out" | grep -q "READY_OK"; then
                REMOTE_CMD_MODE="ssh"
                echo ">>> Instance '$INST_NAME' is RUNNING and SSH-ready (via ssh)!"
                return 0
            fi
            # Fallback: brev exec (capture stderr via 2>&1 because piped brev exec prints output to stderr!)
            local brev_out
            brev_out="$(timeout 25 brev exec "$INST_NAME" "echo READY_OK" </dev/null 2>&1 || true)"
            if echo "$brev_out" | grep -q "READY_OK"; then
                REMOTE_CMD_MODE="brev"
                echo ">>> Instance '$INST_NAME' is RUNNING and SSH-ready (via brev exec)!"
                return 0
            fi
            echo "    [probe] ssh: $(echo "$probe_out" | tr '\n' ' ' | cut -c1-140)"
            echo "    [probe] brev: $(echo "$brev_out" | tr '\n' ' ' | cut -c1-140)"
            fail_when_ready=$((fail_when_ready + 1))
            if [ "$fail_when_ready" -ge 8 ]; then
                echo "[ERROR] Instance reports READY but SSH/brev exec failed 8 consecutive probes — aborting early to save billing."
                return 1
            fi
        fi
        sleep 12
    done
    echo "[ERROR] Timed out waiting for '$INST_NAME' to become SSH-ready."
    return 1
}

if [ "$REUSE" -eq 0 ]; then
    RUN_STAGE="create"
    echo ">>> [1/5] Creating Brev instance '$INST_NAME'..."
    CREATE_ATTEMPTED=1
    brev create "$INST_NAME" "${CREATE_ARGS[@]}" </dev/null
    RUN_STAGE="wait_ready"
    wait_for_ssh_ready
else
    echo ">>> [1/5] Reusing existing instance '$INST_NAME'..."
    RUN_STAGE="wait_ready"
    wait_for_ssh_ready
fi

RUN_STAGE="upload"
echo ">>> [2/5] Uploading project code (via $REMOTE_CMD_MODE)..."
tar --exclude='outputs/videos/*' --exclude='outputs/weights/*' \
    --exclude='outputs/logs/brev_*.log' --exclude='outputs/logs/last_run_status.json' \
    --exclude='outputs/logs/isaac_*' \
    --exclude='outputs/logs/keyframes/*' --exclude='assets/textures/*' --exclude='assets/cc0_models/*' \
    --exclude='.venv' --exclude='__pycache__' \
    -czf "$LOCAL_UP_TAR" -C "$PROJECT_DIR" .
if [ "$REMOTE_CMD_MODE" = "ssh" ]; then
    scp -o BatchMode=yes -o ConnectTimeout=20 "$LOCAL_UP_TAR" "${INST_NAME}:/tmp/hv22kv_upload.tar.gz" </dev/null
else
    brev copy "$LOCAL_UP_TAR" "${INST_NAME}:/tmp/hv22kv_upload.tar.gz" </dev/null
fi
rm -f "$LOCAL_UP_TAR"

LOCAL_GIT_REV="$(git -C "$PROJECT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$PROJECT_DIR" status --porcelain 2>/dev/null || true)" ]; then
    LOCAL_GIT_REV="${LOCAL_GIT_REV}-dirty"
fi

TIMEOUT_SEC=$((TIMEOUT_MIN * 60))
RUN_STAGE="remote_exec"
echo ">>> [3/5] Running remote job '$RUN_MODE' (via $REMOTE_CMD_MODE, hard timeout: ${TIMEOUT_MIN} min, git_rev=$LOCAL_GIT_REV)..."
REMOTE_ONE_LINER="mkdir -p ~/workspace/hv22kv_robot_sim && tar -xzf /tmp/hv22kv_upload.tar.gz -C ~/workspace/hv22kv_robot_sim && HV22KV_GIT_REV='$LOCAL_GIT_REV' bash ~/workspace/hv22kv_robot_sim/scripts/brev/remote_job.sh '$RUN_MODE' '$MAX_ITER' '$NUM_ENVS' '$WITH_FEM' '$WITH_SIONNA'"
if [ "$REMOTE_CMD_MODE" = "ssh" ]; then
    timeout "$TIMEOUT_SEC" ssh -T -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=10 "$INST_NAME" "$REMOTE_ONE_LINER" </dev/null
else
    timeout "$TIMEOUT_SEC" brev exec "$INST_NAME" "$REMOTE_ONE_LINER" </dev/null 2>&1
fi

RUN_STAGE="pull"
echo ">>> [4/5] Pulling outputs back to local machine..."
if [ "$REMOTE_CMD_MODE" = "ssh" ]; then
    scp -o BatchMode=yes -o ConnectTimeout=20 "${INST_NAME}:/tmp/hv22kv_outputs.tar.gz" "$LOCAL_OUT_TAR" </dev/null
else
    brev copy "${INST_NAME}:/tmp/hv22kv_outputs.tar.gz" "$LOCAL_OUT_TAR" </dev/null
fi
tar -xzf "$LOCAL_OUT_TAR" -C "$PROJECT_DIR"
rm -f "$LOCAL_OUT_TAR"
OUTPUTS_PULLED=1
JOB_OK=1
RUN_STAGE="done"
echo ">>> Outputs saved into $PROJECT_DIR/outputs/"

if [ "$WITH_BENCHMARK" -eq 1 ]; then
    echo ">>> [5/5] Updating local 40-scenario benchmark & report (0 GPU cost)..."
    # Delete instance before running local CPU benchmark to stop GPU billing immediately!
    if [ "$AUTO_DELETE" -eq 1 ] || [ "$DELETE_ON_SUCCESS" -eq 1 ]; then
        if [ "$REMOTE_CMD_MODE" = "ssh" ]; then
            timeout 60 scp -o BatchMode=yes -o ConnectTimeout=15 "${INST_NAME}:/tmp/hv22kv_remote.log" "$PROJECT_DIR/outputs/logs/brev_remote.log" </dev/null || true
        else
            timeout 60 brev copy "${INST_NAME}:/tmp/hv22kv_remote.log" "$PROJECT_DIR/outputs/logs/brev_remote.log" </dev/null || true
        fi
        if delete_instance_with_retry; then
            CREATE_ATTEMPTED=0
            REUSE=0
            echo ">>> Verifying remaining Brev instances:"
            timeout 20 bash -c "printf 'n\n' | brev ls" || true
        fi
    fi
    (cd "$PROJECT_DIR" && python3 scripts/run_benchmark_local.py && python3 scripts/generate_report.py)
fi
