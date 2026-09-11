#!/usr/bin/env bash
# Environment check. Run this before every stage; it is cheaper than a failed 6-hour job.
set -u
cd "$(dirname "$0")/.."
pass=0; fail=0
chk() { if eval "$2" >/dev/null 2>&1; then echo "  ok    $1"; pass=$((pass+1));
        else echo "  FAIL  $1"; fail=$((fail+1)); fi; }

echo "== host =="
echo "  $(hostname) | $(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
df -h /usr1 | tail -1 | awk '{print "  /usr1: "$4" free ("$5" used)"}'

echo "== env =="
if ! command -v python >/dev/null 2>&1; then
  echo "  FAIL  no \`python\` on PATH — the f1tenth env is not active."
  echo "        mamba env create -f environment.yml && conda activate f1tenth && pip install -e ."
  exit 1
fi
echo "  python: $(command -v python) ($(python -V 2>&1))"
[ "${CONDA_DEFAULT_ENV:-}" = "f1tenth" ] || echo "  WARN  CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-none}, expected f1tenth"

echo "== toolchain =="
chk "python >= 3.10"        'python -c "import sys; assert sys.version_info >= (3,10)"'
chk "torch"                 'python -c "import torch"'
chk "torch cuda"            'python -c "import torch; assert torch.cuda.is_available()"'
chk "transformers"          'python -c "import transformers"'
chk "f1tenth_vlm installed" 'python -c "import f1tenth_vlm"'
chk "mcap-ros2-support"     'python -c "import mcap_ros2"'

echo "== configs =="
for f in configs/teacher/alpamayo2.yaml configs/student/tinydrive.yaml \
         configs/data/track_default.yaml configs/deploy/car.yaml; do
  chk "$f" "python -c \"import yaml;yaml.safe_load(open('$f'))\""
done

echo "== teacher weights =="
chk "cosmos-reason2-2b fallback cached" \
    '[ -d /usr1/home/semathew/hf-cache/hub/models--nvidia--Cosmos-Reason2-2B ]'
if grep -q 'revision: null' configs/teacher/alpamayo2.yaml; then
  echo "  WARN  Alpamayo-2 not pinned yet -> teacher will use the Cosmos-Reason2-2B fallback"
fi

echo "== data =="
n=$(find data/raw -name '*.mcap' -o -name '*.db3' 2>/dev/null | wc -l)
echo "  $n bag(s) in data/raw"

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
