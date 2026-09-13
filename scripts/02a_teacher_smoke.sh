#!/usr/bin/env bash
# Stage 3 pre-check: load Alpamayo-1.5-10B on one 4090 and run a synthetic forward pass.
# Uses the alpamayo1.5 venv (scripts/00_teacher_env.sh), our code via PYTHONPATH.
set -euo pipefail
cd "$(dirname "$0")/.."
ALPAMAYO_DIR=${ALPAMAYO_DIR:-/usr1/home/semathew/alpamayo1.5}
export HF_HOME=/usr1/home/semathew/hf-cache
export PYTHONPATH=src
exec "$ALPAMAYO_DIR/.venv/bin/python" -m f1tenth_vlm.teacher.alpamayo15 \
  --revision "${ALPAMAYO_REVISION:-7aba8293c09993f2e125c6819df05d7fa3e873ea}" "$@"
