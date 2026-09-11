#!/usr/bin/env bash
# Stage 6: open-loop metrics + closed-loop sim rollout for a run.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m f1tenth_vlm.eval.run --run "${1:-dev}" "${@:2}"
