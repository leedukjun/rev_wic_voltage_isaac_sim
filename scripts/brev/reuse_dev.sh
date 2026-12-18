#!/usr/bin/env bash
# Reuse an already-running `hv22kv-dev` instance, run full pipeline, and auto-delete on exit/success.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "$SCRIPT_DIR/run_on_brev.sh" \
    --name hv22kv-dev \
    --reuse \
    --mode all \
    --with-benchmark \
    --yes \
    --delete-on-success \
    "$@"
