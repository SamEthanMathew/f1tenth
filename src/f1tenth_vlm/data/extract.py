"""Stage 2: rosbag -> synced (frame, scan, odom, drive) samples on disk.

Reads .db3 or .mcap via `rosbags` (pure Python, no ROS sourcing). Nearest-neighbour sync
against the image stamps, dropping any sample where a required topic is further than
sync.max_dt_ms away. Output contract is docs/DATA_SPEC.md:

  data/interim/<session>/frames/000000.jpg ...
  data/interim/<session>/sync.parquet   t_ns, frame_path, x, y, yaw, speed, steer, throttle, scan_idx
  data/interim/<session>/scans.npy      (N, beams) float32
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _yaw(q) -> float:
    # ZYX yaw from quaternion (x,y,z,w)
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def _nearest(ref_t: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each ref stamp, index of the nearest stamp in t and |dt| in ns."""
    j = np.searchsorted(t, ref_t)
    j0, j1 = np.clip(j - 1, 0, len(t) - 1), np.clip(j, 0, len(t) - 1)
    pick = np.where(np.abs(t[j1] - ref_t) < np.abs(t[j0] - ref_t), j1, j0)
    return pick, np.abs(t[pick] - ref_t)


def read_bag(bag_path: Path, topics: dict[str, str], stamp: str = "bag") -> dict[str, dict]:
    """Decode the topics we care about into numpy arrays keyed by role (image, scan, odom, ...)."""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    by_topic = {v: k for k, v in topics.items()}
    out: dict[str, dict] = {k: {"t": []} for k in topics}

    with Reader(bag_path) as r:
        conns = [c for c in r.connections if c.topic in by_topic]
        missing = set(topics.values()) - {c.topic for c in conns}
        if missing:
            log.warning("topics not in bag: %s", sorted(missing))
        for conn, t_bag, raw in r.messages(connections=conns):
            role = by_topic[conn.topic]
            m = ts.deserialize_cdr(raw, conn.msgtype)
            t = t_bag
            if stamp == "header" and hasattr(m, "header"):
                t = int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec)
            d = out[role]
            d["t"].append(t)
            if role == "image":
                assert m.encoding in ("rgb8", "bgr8"), m.encoding
                img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
                d.setdefault("rgb", []).append(img[..., ::-1].copy() if m.encoding == "bgr8" else img.copy())
            elif role == "scan":
                d.setdefault("ranges", []).append(np.asarray(m.ranges, np.float32))
                d.setdefault("meta", (float(m.angle_min), float(m.angle_max), float(m.range_max)))
            elif role == "odom":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                d.setdefault("xyz", []).append((p.x, p.y, p.z))
                d.setdefault("yaw", []).append(_yaw(q))
                d.setdefault("v", []).append(float(m.twist.twist.linear.x))
            elif role in ("steer", "throttle"):
                d.setdefault("val", []).append(float(m.data))
            # imu etc: stamps only for now
    for d in out.values():
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = np.asarray(v)
    return out


def extract_session(bag_path: Path, cfg: dict, out_root: Path) -> Path:
    import cv2
    import pandas as pd

    session = bag_path.name
    out = out_root / session
    (out / "frames").mkdir(parents=True, exist_ok=True)
    b = cfg["bag"]
    s = cfg["sync"]
    fr = cfg["frames"]

    data = read_bag(bag_path, b["topics"], s.get("stamp", "bag"))
    ref = data[s["ref_topic"]]
    t_ref = ref["t"]
    max_dt = int(s["max_dt_ms"] * 1e6)
    log.info("%s: %d image msgs over %.1f s", session, len(t_ref), (t_ref[-1] - t_ref[0]) / 1e9)

    idx = {}
    keep = np.ones(len(t_ref), bool)
    for role in ("scan", "odom", "steer", "throttle"):
        if role not in data or len(data[role]["t"]) == 0:
            continue
        j, dt = _nearest(t_ref, data[role]["t"])
        idx[role] = j
        keep &= dt <= max_dt
    log.info("sync: keeping %d/%d (max_dt %d ms)", keep.sum(), len(keep), s["max_dt_ms"])

    # Speed from finite-differenced odom position; the bridge's twist field is not trusted yet.
    od = data["odom"]
    xyz, yaw = od["xyz"], od["yaw"]
    t_od = od["t"] / 1e9
    v_fd = np.linalg.norm(np.gradient(xyz[:, :2], axis=0), axis=1) / np.maximum(np.gradient(t_od), 1e-6)

    rows, scans = [], []
    stride = int(fr.get("stride", 1))
    n_out = 0
    for i in range(0, len(t_ref), stride):
        if not keep[i]:
            continue
        img = ref["rgb"][i]
        ae = fr.get("auto_exposure")
        if ae:
            roi = img[int(img.shape[0] * ae.get("meter_from", 0.4)):]           # meter on the road, not the sky
            g = float(np.clip(ae.get("target_p95", 200) / max(float(np.percentile(roi, 95)), 1.0), 1.0 / ae.get("max_gain", 4.0), ae.get("max_gain", 4.0)))
            img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
        if fr.get("resize"):
            img = cv2.resize(img, tuple(fr["resize"]), interpolation=cv2.INTER_AREA)
        fp = out / "frames" / f"{n_out:06d}.jpg"
        cv2.imwrite(str(fp), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(fr["jpeg_quality"])])
        jo = idx["odom"][i]
        rows.append(dict(
            t_ns=int(t_ref[i]), frame_path=f"frames/{n_out:06d}.jpg", src_idx=i,
            x=float(xyz[jo, 0]), y=float(xyz[jo, 1]), yaw=float(yaw[jo]),
            speed=float(v_fd[jo]), speed_twist=float(od["v"][jo]),
            steer=float(data["steer"]["val"][idx["steer"][i]]) if "steer" in idx else np.nan,
            throttle=float(data["throttle"]["val"][idx["throttle"][i]]) if "throttle" in idx else np.nan,
            scan_idx=n_out,
        ))
        scans.append(data["scan"]["ranges"][idx["scan"][i]])
        n_out += 1

    pd.DataFrame(rows).to_parquet(out / "sync.parquet", index=False)
    np.save(out / "scans.npy", np.stack(scans).astype(np.float32))
    # Raw odometry at full rate too — the teacher probe resamples it onto its own 10 Hz grid.
    pd.DataFrame(dict(t_ns=od["t"], x=xyz[:, 0], y=xyz[:, 1], yaw=yaw, speed=v_fd)).to_parquet(
        out / "odom.parquet", index=False)
    meta = dict(session=session, n_samples=n_out, n_images=int(len(t_ref)), scan_meta=data["scan"].get("meta"),
                image_hw=list(ref["rgb"][0].shape[:2]), config=cfg["name"])
    (out / "meta.json").write_text(__import__("json").dumps(meta, indent=2))
    log.info("wrote %d samples -> %s", n_out, out)
    return out


def future_waypoints(odom_xy, odom_yaw, t_idx: int, n: int, dt: float, hz: float):
    """Future poses -> ego-frame waypoints at t_idx. Pure geometry, testable without a bag."""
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


if __name__ == "__main__":
    import argparse

    from f1tenth_vlm import config

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/data/track_default.yaml")
    p.add_argument("--session", required=True, help="name under bag.root, e.g. sim_probe01")
    a = p.parse_args()
    cfg = config.load(a.config)
    bag = config.resolve(cfg["bag"]["root"]) / a.session
    extract_session(bag, cfg, config.resolve(cfg["sync"]["out_root"]))
