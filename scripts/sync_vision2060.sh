#!/usr/bin/env bash
# Sync the remote-vision runtime code from oak into the laptop folder.
# Run on the laptop (Git Bash) from the repo checkout or after scp'ing this file.
set -euo pipefail
DEST=${1:-/e/hy4-vision}
SRC=${HY4_VISION_SRC:-oak-direct:/run/media/oak/10C65D94C65D7B44/hy4flashinfar}
mkdir -p "$DEST/code/engine/vision" "$DEST/code/scripts" "$DEST/model"
scp -q "$SRC"/engine/vision/*.py "$DEST/code/engine/vision/"
scp -q "$SRC"/scripts/check_gpu_vision.py "$DEST/code/scripts/"
scp -q "$SRC"/scripts/vision2060.bat "$DEST/vision2060.bat"
scp -q "$SRC"/scripts/install_vision2060_task.ps1 "$DEST/install_vision2060_task.ps1"
if [[ ! -f "$DEST/model/Hy4.1-flash-vit-BF16.safetensors" ]]; then
    scp -q oak-direct:/mnt/z/llmmodel/hy4.1/Hy4.1-flash-vit-BF16.safetensors "$DEST/model/"
fi
echo "synced remote-vision runtime to $DEST"
