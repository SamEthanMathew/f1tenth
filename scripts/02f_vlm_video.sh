#!/usr/bin/env bash
# Closed-loop VLM drive with everything recorded for a video: the sim window (chosen camera view),
# the nose camera + odometry (in the container), the adapter's per-call maps/plans, the driver log.
# Then composes runs/<run>/video_<view>.mp4 (screen | nose cam | floor map + reasoning | track map).
# Usage: scripts/02f_vlm_video.sh <run_name> <secs> <drivers_eye|birds_eye|gods_eye|dashcam> [driver args]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?run name}; SECS=${2:-200}; VIEW=${3:-drivers_eye}; shift 3 || true
DISP=${AUTODRIVE_DISPLAY:-7}
CFG=${CFG:-configs/teacher/qwen38_camera.yaml}
CALLS=$(python3 -c "import yaml;print(yaml.safe_load(open('$CFG'))['adapter']['log'])")
PY=/usr1/home/semathew/alpamayo1.5/.venv/bin/python
OUT=runs/$NAME; mkdir -p "$OUT"

DISPLAY=:$DISP sim/.venv/bin/python sim/setview.py "$VIEW"      # exits non-zero if the view could not be selected
N0=$(wc -l < "$CALLS" 2>/dev/null || echo 0)

docker cp sim/nodes/record_frames.py autodrive_devkit:/tmp/record_frames.py
docker exec autodrive_devkit /entrypoint.sh bash -c "rm -rf /tmp/${NAME}_rec; python3 /tmp/record_frames.py --out /tmp/${NAME}_rec --secs $((SECS + 10))" >"$OUT/rec.log" 2>&1 &
REC_PID=$!
date +%s.%N > "$OUT/screen_start.txt"
DISPLAY=:$DISP ffmpeg -hide_banner -loglevel error -y -f x11grab -framerate 15 -video_size 1600x900 -i :$DISP -t $((SECS + 10)) \
  -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "$OUT/screen_$VIEW.mp4" &
FF_PID=$!
sleep 1

scripts/02e_vlm_drive.sh "$NAME" "$SECS" "$@"

wait $FF_PID || true; wait $REC_PID || true
rm -rf "$OUT/rec"; docker cp "autodrive_devkit:/tmp/${NAME}_rec" "$OUT/rec"; docker exec autodrive_devkit rm -rf "/tmp/${NAME}_rec"
tail -n +$((N0 + 1)) "$CALLS" > "$OUT/calls.jsonl"
mkdir -p "$OUT/frames"
python3 - "$OUT" "$(dirname "$CALLS")/frames" <<'PY'
import json, shutil, sys
out, src = sys.argv[1], sys.argv[2]
for l in open(f"{out}/calls.jsonl"):
    c = json.loads(l)["call"]
    try: shutil.copy(f"{src}/call_{c:05d}.jpg", f"{out}/frames/call_{c:05d}.jpg")
    except FileNotFoundError: pass
PY
PYTHONPATH=src $PY -m f1tenth_vlm.teacher.vlm_drive_report --run "$OUT"
PYTHONPATH=src $PY -m f1tenth_vlm.teacher.vlm_video --run "$OUT" --view "$VIEW" --cfg "$CFG"
