#!/usr/bin/env bash
# Stage 1 (sim): record a rosbag of the AutoDRIVE topics while a human drives with WASD
# (tmux attach -t autodrive, Ctrl-b 5).  Usage: scripts/01a_record_sim.sh <session> [seconds]
# Records inside the devkit container (no host mount), then copies to data/raw/<session>/.
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION=${1:?session name, e.g. sim_probe01}
SECS=${2:-300}
NS=/autodrive/roboracer_1
TOPICS="$NS/front_camera $NS/lidar $NS/odom $NS/imu $NS/ips $NS/throttle $NS/steering $NS/throttle_command $NS/steering_command $NS/collision_count $NS/lap_count"
echo "recording $SECS s -> data/raw/$SESSION (drive now)"
docker exec autodrive_devkit /entrypoint.sh bash -c \
  "rm -rf /tmp/$SESSION && timeout --signal=INT $((SECS+2)) ros2 bag record -o /tmp/$SESSION $TOPICS" || true
mkdir -p data/raw && rm -rf "data/raw/$SESSION"
docker cp "autodrive_devkit:/tmp/$SESSION" "data/raw/$SESSION"
docker exec autodrive_devkit rm -rf "/tmp/$SESSION"
ls -la "data/raw/$SESSION"; cat "data/raw/$SESSION/metadata.yaml" | grep -E "message_count|topic_metadata|name:" | head -30
