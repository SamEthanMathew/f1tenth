#!/usr/bin/env bash
# Tear down everything sim/up.sh started (PIDs under /tmp/autodrive-$USER, plus a scoped sweep).
LOG=/tmp/autodrive-$USER
DISPLAY_NUM=${AUTODRIVE_DISPLAY:-7}
tmux kill-session -t autodrive 2>/dev/null
docker rm -f autodrive_devkit >/dev/null 2>&1
for p in sim novnc x11vnc xvfb; do
  [ -f "$LOG/$p.pid" ] && { kill "$(cat "$LOG/$p.pid")" 2>/dev/null; rm -f "$LOG/$p.pid"; }
done
sleep 1
pkill -u "$USER" -f "AutoDRIVE Simulator.x86_64" 2>/dev/null
pkill -u "$USER" -f "x11vnc -display :$DISPLAY_NUM " 2>/dev/null
pkill -u "$USER" -f "websockify --web" 2>/dev/null
pkill -u "$USER" -f "Xvfb :$DISPLAY_NUM " 2>/dev/null
echo "autodrive stopped"
