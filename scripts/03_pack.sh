#!/usr/bin/env bash
# Stage 4: interim + labels -> train/val shards in data/datasets/<name>/
set -euo pipefail
cd "$(dirname "$0")/.."
python -m f1tenth_vlm.data.pack --config "${1:-configs/data/track_default.yaml}" "${@:2}"
