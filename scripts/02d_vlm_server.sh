#!/usr/bin/env bash
# Serve the camera-only VLM (configs/teacher/qwen38_camera.yaml) two ways, in tmux:
#   vllm   : the model itself, OpenAI-compatible on 127.0.0.1:<serve.port>, split across both GPUs
#   adapter: /predict on 127.0.0.1:<adapter.port> for sim/nodes/teacher_driver.py (frames in, trajectory out)
# Usage: scripts/02d_vlm_server.sh vllm | adapter | once img.png [img2.png]
set -euo pipefail
cd "$(dirname "$0")/.."
VLM_DIR=${VLM_DIR:-/usr1/home/semathew/vlm-serve}
CFG=${CFG:-configs/teacher/qwen38_camera.yaml}
export HF_HOME=/usr1/home/semathew/hf-cache PYTHONPATH=src
# FlashInfer's sampler JIT-compiles (needs ninja + nvcc); vLLM's torch sampler is fine for one stream.
export VLLM_USE_FLASHINFER_SAMPLER=0
PY="$VLM_DIR/.venv/bin/python"
cfg() { "$PY" -c "import yaml,sys;c=yaml.safe_load(open('$CFG'))
for k in sys.argv[1].split('.'): c=c[k]
print(c)" "$1"; }

case "${1:-}" in
  vllm)
    shift
    exec "$PY" -m vllm.entrypoints.openai.api_server \
      --model "$(cfg model.repo_id)" --host 127.0.0.1 --port "$(cfg model.serve.port)" \
      --tensor-parallel-size "$(cfg model.serve.tensor_parallel)" --pipeline-parallel-size "$(cfg model.serve.pipeline_parallel)" \
      --gpu-memory-utilization "$(cfg model.serve.gpu_memory_utilization)" \
      --max-model-len "$(cfg model.serve.max_model_len)" --max-num-seqs "$(cfg model.serve.max_num_seqs)" \
      --limit-mm-per-prompt "{\"image\": $(cfg model.serve.max_images)}" \
      --revision "$(cfg model.revision)" --served-model-name "$(cfg model.repo_id)" \
      $([ "$(cfg model.serve.speculative)" = None ] || echo --speculative-config "$(cfg model.serve.speculative)") "$@" ;;
  adapter) exec "$PY" -m f1tenth_vlm.teacher.vlm_camera --config "$CFG" serve ;;
  once)    shift; exec "$PY" -m f1tenth_vlm.teacher.vlm_camera --config "$CFG" once "$@" ;;
  *) echo "usage: $0 vllm|adapter|once <images>"; exit 2 ;;
esac
