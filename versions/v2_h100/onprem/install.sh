#!/usr/bin/env bash
# One-time install on an Ubuntu server with one NVIDIA H100.
#   bash install.sh              install everything and download the models
#   bash install.sh --no-models  install only (copy runtime/models yourself, then run download_models.py --verify-only)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="${RUNTIME_DIR:-$HERE/runtime}"
FLUXRT="$RUNTIME/FluxRT"
FLUXRT_REVISION="32206e8255b085b9075e05d389781bcbc728d513"
PYTHON="${PYTHON:-python3.12}"
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "== 1/5 check GPU and Python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H100 || { echo "This build only runs on an H100."; exit 1; }
command -v "$PYTHON" >/dev/null || { echo "Python 3.12 not found. Install it or set PYTHON=/path/to/python3.12"; exit 1; }

echo "== 2/5 system packages"
if [ "${SKIP_APT:-0}" = "1" ]; then
  echo "Skipped (SKIP_APT=1): an administrator installed them already."
else
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq git build-essential libgl1 libglib2.0-0 libegl1 libgles2 python3-venv
fi

echo "== 3/5 FluxRT (pinned revision)"
mkdir -p "$RUNTIME"
[ -d "$FLUXRT/.git" ] || git clone -q https://github.com/tensorforger/FluxRT "$FLUXRT"
git -C "$FLUXRT" checkout -q "$FLUXRT_REVISION"

echo "== 4/5 Python packages (the versions that ran on the H100 test)"
[ -x "$RUNTIME/venv/bin/python" ] || "$PYTHON" -m venv "$RUNTIME/venv"
PIP=("$RUNTIME/venv/bin/python" -m pip install --no-cache-dir -q)
printf 'torch==2.11.0\ntorchvision==0.26.0\n' > "$RUNTIME/constraints.txt"
"${PIP[@]}" torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"${PIP[@]}" -c "$RUNTIME/constraints.txt" -r "$FLUXRT/requirements.txt"
"${PIP[@]}" -c "$RUNTIME/constraints.txt" --no-deps -e "$FLUXRT"
"${PIP[@]}" -c "$RUNTIME/constraints.txt" websockets==17.4 huggingface_hub psutil certifi
"${PIP[@]}" --no-deps mediapipe==1.3.0
"${PIP[@]}" -c "$RUNTIME/constraints.txt" absl-py flatbuffers matplotlib
"${PIP[@]}" -c "$RUNTIME/constraints.txt" numpy==2.2.6 diffusers==0.43.0 transformers==5.23.0
"$RUNTIME/venv/bin/python" -m pip freeze > "$RUNTIME/installed-versions.txt"
"$RUNTIME/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('torch', torch.__version__, 'sees', torch.cuda.get_device_name(0))"

echo "== 5/5 models (about 16 GB)"
if [ "${1:-}" = "--no-models" ]; then
  echo "Skipped. Copy the three model folders into $RUNTIME/models, then run:"
  echo "  $RUNTIME/venv/bin/python $HERE/download_models.py --verify-only"
else
  "$RUNTIME/venv/bin/python" "$HERE/download_models.py"
fi
echo "Install finished."
