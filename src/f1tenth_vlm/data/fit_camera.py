"""Fit the flat-floor camera model (height, pitch) used by teacher/vlm_camera.py against lidar,
from a recording made with sim/nodes/record_frames.py --lidar. For many image columns, the wall's
base row (first non-floor run scanning up from the bottom, floor by colour LUT) is paired with
the lidar range at that column's bearing; row = h/2 + fy*tan(atan(height/X) - pitch) is fitted
by grid search on relative range error. Prints the values
to put under `camera:` in the config (fy is fixed by the configured vfov).

  PYTHONPATH=src python -m f1tenth_vlm.data.fit_camera --rec data/interim/cal_fov60 --vfov 60
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rec", required=True); p.add_argument("--vfov", type=float, required=True)
    p.add_argument("--dark-v", type=int, default=45, help="without --lut: pixel value below which a run counts as the wall base")
    p.add_argument("--lut", default=None, help="floor colour LUT (from fit_floor_lut) to find the floor/wall boundary per column")
    a = p.parse_args()
    D = Path(a.rec); idx = [json.loads(l) for l in (D / "index.jsonl").open()]
    scans = np.load(D / "scans.npy"); meta = json.load((D / "scan_meta.json").open())
    W, H = 640, 360
    fy = (H / 2) / math.tan(math.radians(a.vfov) / 2)
    fx = fy
    lut = np.load(a.lut) if a.lut else None
    cols = np.arange(40, W - 40, 20)
    bearings = np.arctan((W / 2 - cols) / fx)                                   # + = left, = lidar angle (standard ROS)
    kk = np.clip(np.round((bearings - meta["angle_min"]) / (meta["angle_max"] - meta["angle_min"]) * (meta["n"] - 1)), 0, meta["n"] - 1).astype(int)
    rows = []
    for i in range(0, len(idx), 3):
        if idx[i]["scan"] is None:
            continue
        sc = scans[idx[i]["scan"]]
        im = Image.open(D / idx[i]["frame"]).convert("RGB")
        if lut is not None:
            q = np.asarray(im) >> 3; floor = lut[q[..., 0], q[..., 1], q[..., 2]] > 127
        else:
            floor = np.asarray(im.convert("HSV"))[..., 2] >= a.dark_v
        for u, k in zip(cols, kk):
            r = float(np.nanmedian(sc[max(k - 2, 0):k + 3])); rn = sc[max(k - 8, 0):k + 9]
            if not (0.4 < r < 3.5) or (np.nanmax(rn) - np.nanmin(rn)) > 0.15 * r:   # smooth wall at that bearing
                continue
            col = floor[:, max(u - 3, 0):u + 4].mean(1) > 0.5
            run = 0; base = None
            for rr in range(H - 1, 40, -1):
                run = 0 if col[rr] else run + 1
                if run >= 4:
                    base = rr + 4; break
            if base is None or base > H - 12:
                continue
            rows.append((r * math.cos(bearings[list(cols).index(u)]), base))   # along-axis distance X
    rows = np.array(rows)
    best = None
    for hc in np.arange(0.06, 0.40, 0.0025):
        for pitch in np.arange(0.0, 20.0, 0.1):
            dep = np.arctan((rows[:, 1] - H / 2) / fy) + math.radians(pitch)
            pred = np.where(dep > 0.01, hc / np.tan(np.maximum(dep, 0.01)), 99.0)
            err = np.median(np.abs(np.log(pred / rows[:, 0])))
            if best is None or err < best[0]:
                best = (err, hc, pitch)
    err, hc, pitch = best
    dep = np.arctan((rows[:, 1] - H / 2) / fy) + math.radians(pitch); pred = hc / np.tan(np.maximum(dep, 0.01))
    print(f"{len(rows)} wall-ahead samples, fy={fy:.1f}px  ->  height_m: {hc:.3f}  pitch_deg: {pitch:.1f}  (median rel. range error {err:.3f})")
    for lo, hi in ((0.4, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 3.5)):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if m.any():
            print(f"  range {lo}-{hi} m: n={m.sum()}  median pred/lidar {np.median(pred[m] / rows[m, 0]):.2f}")


if __name__ == "__main__":
    main()
