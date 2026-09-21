#!/usr/bin/env bash
# Restart only the Unity simulator (after patching the build); bridge, display and noVNC stay up.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
UPSTREAM=${AUTODRIVE_DIR:-/usr1/home/semathew/autodrive_sim_frontcam}
DISPLAY_NUM=${AUTODRIVE_DISPLAY:-7}; GPU_INDEX=${AUTODRIVE_GPU:-1}; VK_DEVICE=$((GPU_INDEX + 1))
LOG=/tmp/autodrive-$USER; PY=$HERE/.venv/bin/python; SESSION=autodrive
pkill -f '^\./AutoDRIVE Simulator\.x86_64' 2>/dev/null || true         # every instance (anchored: not this script)
for _ in $(seq 20); do pgrep -f '^\./AutoDRIVE Simulator\.x86_64' >/dev/null || break; sleep 1; done
pkill -9 -f '^\./AutoDRIVE Simulator\.x86_64' 2>/dev/null || true; sleep 2
tmux send-keys -t "$SESSION:sim" C-c ""
tmux send-keys -t "$SESSION:sim" "cd '$UPSTREAM/autodrive_simulator' && DISPLAY=:$DISPLAY_NUM ./'AutoDRIVE Simulator.x86_64' \
  -force-device-index $VK_DEVICE -screen-fullscreen 0 -screen-width 1600 -screen-height 900 \
  -ip 127.0.0.1 -port 4567 -logFile $LOG/sim.log & echo \$! >$LOG/sim.pid; wait" Enter
for _ in $(seq 60); do DISPLAY=:$DISPLAY_NUM xwininfo -root -tree 2>/dev/null | grep -q 'AutoDRIVE Simulator"' && break; sleep 1; done
sleep 15
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" focus 'AutoDRIVE Simulator'
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 37;  sleep 2
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 342; sleep 3
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 37;  sleep 1
if ss -tn | grep -q ':4567 '; then echo "sim connected to bridge"; else echo "sim NOT connected — click the ≡ menu toggle in noVNC"; fi
sleep 1; DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/ensure_hq.py" ":$DISPLAY_NUM"          # the sim boots in Low Quality (unlit)
