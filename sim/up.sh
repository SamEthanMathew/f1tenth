#!/usr/bin/env bash
# Bring up the AutoDRIVE RoboRacer simulator + ROS 2 devkit for headless/SSH use.
# Everything lands in a tmux session; see sim/README.md for how to view and drive.
#
#   host   : Xvfb :N  -> x11vnc (loopback, VNC password) -> noVNC/websockify :6080 on the LAN (sim window)
#   host   : Unity sim (Vulkan on GPU $AUTODRIVE_GPU), connects to bridge on :4567
#   docker : autodrive_bridge (ROS 2 Humble), foxglove_bridge :8765, teleop_keyboard
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
UPSTREAM=${AUTODRIVE_DIR:-/usr1/home/semathew/AutoDRIVE-RoboRacer-Sim-Racing}
NOVNC_DIR=${NOVNC_DIR:-/usr1/home/semathew/novnc}
DISPLAY_NUM=${AUTODRIVE_DISPLAY:-7}
GPU_INDEX=${AUTODRIVE_GPU:-1}          # nvidia-smi index
NOVNC_PORT=${NOVNC_PORT:-6080}
NOVNC_BIND=${NOVNC_BIND:-0.0.0.0}          # 127.0.0.1 = tunnel-only
VNC_PASS_FILE=${VNC_PASS_FILE:-$HOME/.vnc/autodrive.passwd}   # x11vnc -storepasswd format; never commit
FOXGLOVE_PORT=${FOXGLOVE_PORT:-8765}
SIM_W=1600; SIM_H=900
VK_DEVICE=$((GPU_INDEX + 1))          # Unity/Vulkan enumerates the Ryzen iGPU as device 0
VNC_PORT=$((5900 + DISPLAY_NUM))
IMAGE=autodrive_roboracer_devkit:local
CONTAINER=autodrive_devkit
SESSION=autodrive
PY="$HERE/.venv/bin/python"
LOG=/tmp/autodrive-$USER; mkdir -p "$LOG"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists; run sim/down.sh first (or tmux attach -t $SESSION)"; exit 1
fi
[ -x "$PY" ] || { echo "missing $HERE/.venv — see sim/README.md (setup)"; exit 1; }
if [ ! -f "$VNC_PASS_FILE" ]; then
  mkdir -p "$(dirname "$VNC_PASS_FILE")"; chmod 700 "$(dirname "$VNC_PASS_FILE")"
  VNC_PASS=$("$PY" -c 'import secrets,string; print("".join(secrets.choice(string.ascii_letters+string.digits) for _ in range(8)))')  # VNC auth caps at 8 chars
  x11vnc -storepasswd "$VNC_PASS" "$VNC_PASS_FILE" >/dev/null 2>&1
  echo "$VNC_PASS" >"$VNC_PASS_FILE.txt"; chmod 600 "$VNC_PASS_FILE" "$VNC_PASS_FILE.txt"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || {
  echo "building $IMAGE ..."
  docker build -t "$IMAGE" -f "$HERE/devkit.Dockerfile" "$UPSTREAM/autodrive_devkit"
}

# 1. virtual display + VNC + noVNC (all loopback-only; reach them via an SSH tunnel)
tmux new-session -d -s "$SESSION" -n display -c "$HERE"
tmux send-keys -t "$SESSION:display" "
Xvfb :$DISPLAY_NUM -screen 0 ${SIM_W}x${SIM_H}x24 +extension GLX +render -noreset >$LOG/xvfb.log 2>&1 &
echo \$! >$LOG/xvfb.pid; sleep 2
x11vnc -display :$DISPLAY_NUM -localhost -rfbport $VNC_PORT -rfbauth $VNC_PASS_FILE -forever -shared -noxdamage -quiet >$LOG/x11vnc.log 2>&1 &
echo \$! >$LOG/x11vnc.pid
$PY -m websockify --web $NOVNC_DIR $NOVNC_BIND:$NOVNC_PORT 127.0.0.1:$VNC_PORT >$LOG/novnc.log 2>&1 &
echo \$! >$LOG/novnc.pid
echo 'display up: Xvfb :$DISPLAY_NUM, vnc :$VNC_PORT, novnc :$NOVNC_PORT'; wait" Enter

# 2. ROS 2 bridge (socket.io server on :4567 that the sim connects to)
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
tmux new-window -t "$SESSION" -n bridge -c "$HERE"
tmux send-keys -t "$SESSION:bridge" "docker run --rm -it --name $CONTAINER --network=host --ipc=host \
  -e ROS_LOCALHOST_ONLY=1 -e ROS_DOMAIN_ID=\${ROS_DOMAIN_ID:-0} \
  -v '$UPSTREAM/foxglove:/home/foxglove:ro' \
  $IMAGE ros2 launch autodrive_roboracer bringup_headless.launch.py" Enter
for _ in $(seq 30); do ss -ltn | grep -q ':4567 ' && break; sleep 1; done
ss -ltn | grep -q ':4567 ' || { echo "bridge did not open :4567 — check tmux window 'bridge'"; exit 1; }

# 3. Foxglove bridge (websocket for the sensor dashboard)
tmux new-window -t "$SESSION" -n foxglove -c "$HERE"
tmux send-keys -t "$SESSION:foxglove" "docker exec -it $CONTAINER /entrypoint.sh ros2 launch foxglove_bridge foxglove_bridge_launch.xml address:=127.0.0.1 port:=$FOXGLOVE_PORT" Enter

# 4. simulator (Vulkan on the NVIDIA GPU through Xvfb; -ip/-port prefill the connect dialog)
tmux new-window -t "$SESSION" -n sim -c "$UPSTREAM/autodrive_simulator"
tmux send-keys -t "$SESSION:sim" "DISPLAY=:$DISPLAY_NUM ./'AutoDRIVE Simulator.x86_64' \
  -force-device-index $VK_DEVICE -screen-fullscreen 0 -screen-width $SIM_W -screen-height $SIM_H \
  -ip 127.0.0.1 -port 4567 -logFile $LOG/sim.log & echo \$! >$LOG/sim.pid; wait" Enter

# 5. best-effort auto-connect: open the sim's menu and press the Connect toggle
for _ in $(seq 60); do DISPLAY=:$DISPLAY_NUM xwininfo -root -tree 2>/dev/null | grep -q 'AutoDRIVE Simulator"' && break; sleep 1; done
sleep 15                                                          # scene load
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" focus 'AutoDRIVE Simulator'
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 37;  sleep 2   # hamburger menu
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 342; sleep 3   # Disconnected -> Connected
DISPLAY=:$DISPLAY_NUM "$PY" "$HERE/xclick.py" 63 37;  sleep 1   # close menu
if ss -tn | grep -q ':4567 '; then echo "sim connected to bridge"; else
  echo "sim NOT connected — open noVNC, click the ≡ menu and the 'Disconnected' toggle"; fi

# 6. WASD teleop in its own window (needs keyboard focus: tmux attach, select window 'teleop')
tmux new-window -t "$SESSION" -n teleop -c "$HERE"
tmux send-keys -t "$SESSION:teleop" "docker exec -it $CONTAINER /entrypoint.sh ros2 run autodrive_roboracer teleop_keyboard" Enter
tmux select-window -t "$SESSION:teleop"

cat <<MSG

AutoDRIVE is up in tmux session '$SESSION'.

  sim window   : http://$(hostname -f):$NOVNC_PORT/vnc.html   from any machine on the CMU network
                 VNC password: $(cat "$VNC_PASS_FILE.txt")   (file: $VNC_PASS_FILE.txt)
  sensor view  : needs a tunnel:  ssh -L $FOXGLOVE_PORT:localhost:$FOXGLOVE_PORT $USER@$(hostname -f)
                 then Foxglove -> Open connection -> ws://localhost:$FOXGLOVE_PORT
                 then import layout: $UPSTREAM/foxglove/*.json
  drive (WASD) : tmux attach -t $SESSION    (window 'teleop'; keys go to that pane)
  tear down    : $HERE/down.sh
MSG
