#!/usr/bin/env bash
# Launch the teacher container with the HF cache and data dir mounted from /usr1.
set -euo pipefail
REPO=/usr1/home/semathew/f1tenth
docker run --rm -it --gpus '"device=1"' \
  -v "$REPO":/workspace \
  -v /usr1/home/semathew/hf-cache:/hf-cache \
  -w /workspace \
  f1tenth-teacher:latest "$@"
