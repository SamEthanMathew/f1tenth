"""Stage 2: rosbag -> synced (frame, scan, odom, drive) samples on disk.

Reads .mcap directly via mcap-ros2-support so this runs in the `f1tenth` env without
sourcing ROS. Nearest-neighbour sync against the image stamps, dropping any sample where
a topic is further than sync.max_dt_ms away.

TODO: implement decode + sync once the first real bag exists (stage 1).
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def extract_session(bag_path: Path, cfg: dict, out_root: Path) -> Path:
    raise NotImplementedError(
        "Stage 2 needs a real bag to pin message types against. "
        "Record one lap first, then implement against configs/data/track_default.yaml:bag.topics"
    )


def future_waypoints(odom_xy, odom_yaw, t_idx: int, n: int, dt: float, hz: float):
    """Future poses -> ego-frame waypoints at t_idx. Pure geometry, testable without a bag."""
    import numpy as np

    step = max(1, int(round(dt * hz)))
    idxs = [t_idx + step * (k + 1) for k in range(n)]
    if idxs[-1] >= len(odom_xy):
        return None
    x0, y0 = odom_xy[t_idx]
    c, s = np.cos(-odom_yaw[t_idx]), np.sin(-odom_yaw[t_idx])
    out = []
    for i in idxs:
        dx, dy = odom_xy[i][0] - x0, odom_xy[i][1] - y0
        out.append((c * dx - s * dy, s * dx + c * dy))
    return out
