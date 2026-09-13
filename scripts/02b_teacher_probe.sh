#!/usr/bin/env bash
# Stage 3 pre-check: run the Alpamayo-1.5 probe grid on an extracted session -> runs/probe_<session>/
# Usage: scripts/02b_teacher_probe.sh <session> [extra args to teacher.probe]
set -euo pipefail
cd "$(dirname "$0")/.."
ALPAMAYO_DIR=${ALPAMAYO_DIR:-/usr1/home/semathew/alpamayo1.5}
export HF_HOME=/usr1/home/semathew/hf-cache PYTHONPATH=src
exec "$ALPAMAYO_DIR/.venv/bin/python" -m f1tenth_vlm.teacher.probe --session "$1" \
  --revision "${ALPAMAYO_REVISION:-7aba8293c09993f2e125c6819df05d7fa3e873ea}" "${@:2}"
