#!/usr/bin/env bash
# Stage 2: rosbag -> synced samples in data/interim/<session>/
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${1:-configs/data/track_default.yaml}"
python -m f1tenth_vlm.data.extract --config "$CFG" "${@:2}"
