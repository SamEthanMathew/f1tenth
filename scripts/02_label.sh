#!/usr/bin/env bash
# Stage 3: Alpamayo-2 labels data/interim -> data/labels/<session>/*.jsonl
# Long job: run under tmux.  tmux new -s label './scripts/02_label.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${1:-configs/teacher/alpamayo2.yaml}"
export HF_HOME=/usr1/home/semathew/hf-cache
python -m f1tenth_vlm.teacher.run --config "$CFG" "${@:2}"
