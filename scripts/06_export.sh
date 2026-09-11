#!/usr/bin/env bash
# Stage 7: checkpoint -> ONNX (-> TensorRT on the car, trtexec is not on Riddle).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:-dev}"
f1tenth-vlm export --ckpt "checkpoints/$RUN/tinydrive_best.pt" \
                   --out  "checkpoints/$RUN/tinydrive.onnx"
echo "On the car:  trtexec --onnx=tinydrive.onnx --fp16 --saveEngine=tinydrive.plan"
