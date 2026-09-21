#!/usr/bin/env bash
# Stage 0c — one-time environment for the camera-only general VLM (configs/teacher/qwen38_camera.yaml):
# a vLLM venv outside the repo + the FP8 weights in HF_HOME. Long: run in tmux.
set -euo pipefail
cd "$(dirname "$0")/.."
VLM_DIR=${VLM_DIR:-/usr1/home/semathew/vlm-serve}
export HF_HOME=${HF_HOME:-/usr1/home/semathew/hf-cache}
REPO_ID=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/teacher/qwen38_camera.yaml'))['model']['repo_id'])")
VLLM_VERSION=${VLLM_VERSION:-0.29.0}
# Riddle's driver (575) tops out at CUDA 12.9; the default vLLM wheel is CUDA 13 -> use the +cu129 build.
VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v$VLLM_VERSION/vllm-$VLLM_VERSION+cu129-cp38-abi3-manylinux_2_28_x86_64.whl

mkdir -p "$VLM_DIR"; cd "$VLM_DIR"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "$VLLM_WHL" --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match \
  huggingface_hub pyyaml pillow "numpy<2.5"   # numba (vllm dep) rejects numpy 2.5
# uv still resolves torch to the cu130 default; pin the cu129 build explicitly (same torch version).
uv pip install --reinstall "torch==2.13.0+cu129" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu129
hf download "$REPO_ID"
python -c "import vllm; print('vllm', vllm.__version__)"
echo "DONE: $VLM_DIR/.venv  weights for $REPO_ID in $HF_HOME"
