#!/usr/bin/env bash
# Stage 0b — one-time teacher environment: NVlabs/alpamayo1.5 checkout + venv + weights.
# Lives outside the repo (like the AutoDRIVE checkout); weights go to HF_HOME on /usr1.
# flash-attn is skipped on purpose — the model card's sdpa fallback is fine for labelling.
set -euo pipefail

ALPAMAYO_DIR=${ALPAMAYO_DIR:-/usr1/home/semathew/alpamayo1.5}
export HF_HOME=${HF_HOME:-/usr1/home/semathew/hf-cache}
REPO_ID=nvidia/Alpamayo-1.5-10B
REVISION=${ALPAMAYO_REVISION:-7aba8293c09993f2e125c6819df05d7fa3e873ea}   # pinned 2026-09-13

[ -d "$ALPAMAYO_DIR" ] || git clone --depth 1 https://github.com/NVlabs/alpamayo1.5.git "$ALPAMAYO_DIR"
cd "$ALPAMAYO_DIR"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 transformers==4.57.1 accelerate av einops \
  hydra-core hydra-colorlog pandas pillow matplotlib seaborn mediapy huggingface_hub
uv pip install physical-ai-av==0.2.0 || echo "physical-ai-av failed; only needed for NVIDIA's own notebooks"
uv pip install -e . --no-deps
python -c "import alpamayo1_5, torch; print('alpamayo1_5 ok, torch', torch.__version__, 'cuda', torch.cuda.is_available())"
hf download "$REPO_ID" --revision "$REVISION"
echo "DONE: $ALPAMAYO_DIR/.venv  weights in $HF_HOME"
