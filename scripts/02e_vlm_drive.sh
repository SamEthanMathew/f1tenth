#!/usr/bin/env bash
# Closed-loop run of the camera-only VLM (needs 02d_vlm_server.sh vllm + adapter up, and the sim).
# Usage: scripts/02e_vlm_drive.sh <run_name> <secs> [extra teacher_driver.py args]
# Log lands in runs/<run_name>/log.jsonl; prints calls / latency / speed / collisions at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?run name}; SECS=${2:-120}; shift 2 || true
CFG=${CFG:-configs/teacher/qwen38_camera.yaml}
FRAME_DT=$(python3 -c "import yaml;print(yaml.safe_load(open('$CFG'))['input']['frame_dt'])")
MAX_SPEED=$(python3 -c "import yaml;print(yaml.safe_load(open('$CFG'))['plan']['max_speed'])")
mkdir -p "runs/$NAME"
docker cp sim/nodes/teacher_driver.py autodrive_devkit:/tmp/teacher_driver.py
docker exec autodrive_devkit /entrypoint.sh python3 /tmp/teacher_driver.py \
  --secs "$SECS" --reset --log "/tmp/$NAME.jsonl" --frame-dt "$FRAME_DT" --max-speed "$MAX_SPEED" \
  --ego-scale 1 --creep 0 --kick 0.5 --thr-per-mps 0.04 --period 0.9 --inflight 2 --auto-exposure 0 --lookahead 0.7 "$@" \
  2>&1 | grep --line-buffered -v "^\[INFO\] \[.*\] \[teacher_driver\]: call" || true
docker cp "autodrive_devkit:/tmp/$NAME.jsonl" "runs/$NAME/log.jsonl"
python3 - "runs/$NAME/log.jsonl" <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
T = [r for r in rows if r["ev"] == "teacher"]; S = [r for r in rows if r["ev"] == "state"]; C = [r for r in rows if r["ev"] == "collision"]
secs = (S[-1]["t"] - S[0]["t"]) if len(S) > 1 else 0
sp = [r["speed"] for r in S]
print(f"run: {secs:.0f} s  calls {len(T)}  latency median {st.median([r['latency_s'] for r in T]) if T else 0:.2f} s  "
      f"speed median {st.median(sp) if sp else 0:.2f} p90 {sorted(sp)[int(0.9*len(sp))] if sp else 0:.2f} m/s  "
      f"collisions {len(C)} ({60*len(C)/max(secs,1):.1f}/min)  path {sum(((S[i]['x']-S[i-1]['x'])**2+(S[i]['y']-S[i-1]['y'])**2)**0.5 for i in range(1,len(S))):.1f} m")
PY
