#!/usr/bin/env bash
# Install portable Blender 4.2.23 LTS (no sudo required) for headless bpy CAD-to-USD export.
# Usage: bash scripts/brev/install_blender.sh [install_dir]
set -euo pipefail

BLENDER_VER="4.2.23"
INSTALL_DIR="${1:-${HV22KV_WORK_DIR:-$HOME/.local/opt}/blender}"
TAR_NAME="blender-${BLENDER_VER}-linux-x64.tar.xz"
URL="https://download.blender.org/release/Blender4.2/${TAR_NAME}"
TMP_TAR="/tmp/${TAR_NAME}"

if [ -x "$INSTALL_DIR/blender" ]; then
    echo ">>> Blender already installed at $INSTALL_DIR/blender"
    "$INSTALL_DIR/blender" --version | head -n 1
    exit 0
fi

mkdir -p "$(dirname "$INSTALL_DIR")"
echo ">>> Downloading Blender ${BLENDER_VER} LTS (~350 MB)..."
curl -fLsS "$URL" -o "$TMP_TAR"
echo ">>> Extracting Blender to $INSTALL_DIR..."
rm -rf "$INSTALL_DIR" "/tmp/blender-${BLENDER_VER}-linux-x64"
tar -xJf "$TMP_TAR" -C /tmp
mv "/tmp/blender-${BLENDER_VER}-linux-x64" "$INSTALL_DIR"
rm -f "$TMP_TAR"
mkdir -p "$HOME/.local/bin"
ln -sf "$INSTALL_DIR/blender" "$HOME/.local/bin/blender"
"$INSTALL_DIR/blender" --version | head -n 1
