#!/usr/bin/env bash
# Tear down everything sim/up.sh started (PIDs recorded under /tmp/autodrive-$USER).
LOG=/tmp/autodrive-$USER
tmux kill-session -t autodrive 2>/dev/null
docker rm -f autodrive_devkit >/dev/null 2>&1
for p in sim novnc x11vnc xvfb; do
  [ -f "$LOG/$p.pid" ] && { kill "$(cat "$LOG/$p.pid")" 2>/dev/null; rm -f "$LOG/$p.pid"; }
done
echo "autodrive stopped"
