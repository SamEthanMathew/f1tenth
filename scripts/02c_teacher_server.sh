#!/usr/bin/env bash
# Serve Alpamayo-1.5 on localhost:8790 for the closed-loop sim driver (sim/nodes/teacher_driver.py).
set -euo pipefail
cd "$(dirname "$0")/.."
ALPAMAYO_DIR=${ALPAMAYO_DIR:-/usr1/home/semathew/alpamayo1.5}
export HF_HOME=/usr1/home/semathew/hf-cache PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$ALPAMAYO_DIR/.venv/bin/python" -m f1tenth_vlm.teacher.server --revision "${ALPAMAYO_REVISION:-7aba8293c09993f2e125c6819df05d7fa3e873ea}" "$@"
