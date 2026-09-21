"""Fit the floor-colour lookup table used by teacher/vlm_camera.py from a lidar-labelled recording
(sim/nodes/record_frames.py --lidar). Every pixel below the horizon maps to a ground point under
the flat-floor camera model; it is 'floor' if that point is nearer than the lidar range at its
bearing (minus a margin), 'not floor' if farther (walls, and everything above the wall base);
pixels above the horizon are 'not floor'. Counts go into a 32^3 RGB histogram; the LUT stores
P(floor | colour) as uint8. Held-out frames report accuracy.

  PYTHONPATH=src python -m f1tenth_vlm.data.fit_floor_lut --rec data/interim/cal_bright01 --out configs/teacher/floor_lut_sim.npy
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rec", required=True); p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/teacher/qwen38_camera.yaml")
    p.add_argument("--margin", type=float, default=0.15); p.add_argument("--stride", type=int, default=2)
    a = p.parse_args()
    cam = yaml.safe_load(open(a.config))["camera"]
    D = Path(a.rec); idx = [json.loads(l) for l in (D / "index.jsonl").open()]
    scans = np.load(D / "scans.npy"); meta = json.load((D / "scan_meta.json").open())
    W, H = 640, 360
    fy = (H / 2) / math.tan(math.radians(cam["vfov_deg"]) / 2); fx = fy
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    dep = np.arctan((v - H / 2) / fy) + math.radians(cam["pitch_deg"])
    below = dep > 1e-3
    X = np.where(below, cam["height_m"] / np.tan(np.where(below, dep, 1)), np.inf)   # along-axis ground distance
    bearing = np.arctan((W / 2 - u) / fx)                                             # + = left, = lidar angle (standard ROS)
    kidx = np.clip(np.round((bearing - meta["angle_min"]) / (meta["angle_max"] - meta["angle_min"]) * (meta["n"] - 1)), 0, meta["n"] - 1).astype(int)
    d_ground = X / np.cos(bearing)                                                    # range to that ground point
    counts = np.zeros((2, 32, 32, 32), np.int64)
    test = []
    for i, row in enumerate(idx):
        if row["scan"] is None:
            continue
        r = scans[row["scan"]][kidx]
        ok = np.isfinite(r) & (r > 0.25)
        floor = below & ok & (d_ground < r - a.margin)
        notfl = (~below) | (ok & below & (d_ground > r + a.margin))
        rgb = np.asarray(Image.open(D / row["frame"]).convert("RGB")) >> 3
        if i % 10 == 0:
            test.append((rgb, floor, notfl)); continue
        if i % a.stride:
            continue
        for c, m in ((1, floor), (0, notfl)):
            q = rgb[m]
            np.add.at(counts[c], (q[:, 0], q[:, 1], q[:, 2]), 1)
    tot = counts.sum(0)
    lut = np.where(tot > 0, counts[1] / np.maximum(tot, 1), 0.0)
    # smooth empty/rare bins from neighbours so unseen colours get a sane prior
    def box3(x):                                       # 3x3x3 box filter, no scipy needed
        x = x.astype(float); out = np.zeros_like(x)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    out += np.roll(np.roll(np.roll(x, dz, 0), dy, 1), dx, 2)
        return out
    num = box3(counts[1]); den = box3(tot)
    lut = np.where(tot >= 20, lut, np.where(den > 0, num / np.maximum(den, 1e-9), 0.0))
    lut8 = np.round(lut * 255).astype(np.uint8)
    np.save(a.out, lut8)
    acc = []
    for rgb, floor, notfl in test:
        pred = lut8[rgb[..., 0], rgb[..., 1], rgb[..., 2]] > 127
        m = floor | notfl
        acc.append(((pred == floor)[m]).mean())
    print(f"floor px {counts[1].sum():,}  non-floor px {counts[0].sum():,}  bins seen {(tot > 0).sum()}  "
          f"held-out pixel accuracy {np.mean(acc):.3f} over {len(test)} frames  -> {a.out}")


if __name__ == "__main__":
    main()
