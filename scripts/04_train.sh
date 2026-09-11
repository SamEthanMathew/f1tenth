#!/usr/bin/env bash
# Stage 5: distill TinyDrive. Long job: run under tmux.
set -euo pipefail
cd "$(dirname "$0")/.."
f1tenth-vlm train --student "${1:-configs/student/tinydrive.yaml}" --run "${2:-dev}"
