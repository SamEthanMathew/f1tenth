"""Result videos for the phase-1 probe: closed-loop data video (camera + map + plan + CoC) and the
open-loop slideshow. Frames are drawn with OpenCV and piped to ffmpeg/libx264."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def ffm(path: Path, w: int, h: int, fps: float):
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)


def put(img, text, xy, scale=0.5, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def wrap(text, n=70):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


class MapCanvas:
    def __init__(self, ref_xy: np.ndarray, size=(560, 780), margin=1.0):
        self.w, self.h = size
        lo, hi = ref_xy.min(0) - margin, ref_xy.max(0) + margin
        self.lo = lo; self.scale = min(self.w / (hi[0] - lo[0]), self.h / (hi[1] - lo[1]))
        self.bg = np.full((self.h, self.w, 3), 28, np.uint8)
        for p in self.px(ref_xy):
            cv2.circle(self.bg, tuple(p), 1, (90, 90, 90), -1)

    def px(self, xy):
        xy = np.atleast_2d(xy)
        u = (xy[:, 0] - self.lo[0]) * self.scale; v = self.h - (xy[:, 1] - self.lo[1]) * self.scale
        return np.stack([u, v], -1).astype(int)


def closed_loop(run: Path, interim: Path, ref: Path, out: Path, fps=11.0):
    rows = [json.loads(l) for l in (run / "log.jsonl").open()]
    T = [r for r in rows if r["ev"] == "teacher"]; C = [r["t"] for r in rows if r["ev"] == "collision"]
    sync = pd.read_parquet(interim / "sync.parquet"); od = pd.read_parquet(interim / "odom.parquet")
    refod = pd.read_parquet(ref / "odom.parquet")
    canvas = MapCanvas(refod[["x", "y"]].values)
    t_img = sync.t_ns.values / 1e9; t0 = t_img[0]
    tT = np.array([r["t_recv"] for r in T])
    W, H = 1152, 780
    p = ffm(out, W, H, fps)
    path_pts = []
    for i in range(len(sync)):
        t = t_img[i]
        cam = cv2.imread(str(interim / sync.frame_path.values[i]))
        cam = cv2.resize(cam, (576, 324), interpolation=cv2.INTER_NEAREST)
        frame = np.full((H, W, 3), 22, np.uint8)
        frame[40:364, 8:584] = cam
        # map
        m = canvas.bg.copy()
        x, y, yaw = sync.x.values[i], sync.y.values[i], sync.yaw.values[i]
        path_pts.append((x, y))
        if len(path_pts) > 1:
            cv2.polylines(m, [canvas.px(np.array(path_pts))], False, (200, 120, 255), 2)
        k = np.searchsorted(tT, t) - 1
        cot, lat = "", None
        if k >= 0:
            r = T[k]; pe = np.array(r["pred_ego"]); c, s = np.cos(r["yaw0"]), np.sin(r["yaw0"])
            wx = r["x0"] + c * pe[:, 0] - s * pe[:, 1]; wy = r["y0"] + s * pe[:, 0] + c * pe[:, 1]
            cv2.polylines(m, [canvas.px(np.stack([wx, wy], -1))], False, (255, 200, 60), 2)
            cv2.polylines(m, [canvas.px(np.stack([wx[:10], wy[:10]], -1))], False, (60, 255, 255), 3)
            cot, lat = r["cot"], r["latency_s"]
        for ct in C:
            if ct <= t:
                j = int(np.argmin(np.abs(od.t_ns.values / 1e9 - ct))); q = canvas.px(np.array([[od.x.values[j], od.y.values[j]]]))[0]
                cv2.drawMarker(m, tuple(q), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
        q = canvas.px(np.array([[x, y]]))[0]; d = np.array([np.cos(yaw), np.sin(yaw)]) * 0.35
        tip = canvas.px(np.array([[x + d[0], y + d[1]]]))[0]
        cv2.circle(m, tuple(q), 6, (255, 255, 255), -1); cv2.line(m, tuple(q), tuple(tip), (255, 255, 255), 2)
        frame[0:canvas.h, 592:592 + canvas.w] = m
        ncol = sum(1 for ct in C if ct <= t)
        put(frame, f"Alpamayo-1.5 driving  t={t - t0:5.1f}s   speed {sync.speed.values[i]:.2f} m/s   collisions {ncol}", (10, 26), 0.6)
        put(frame, "front_camera (192x108 chase cam, x3)", (10, 384), 0.45, (170, 170, 170))
        put(frame, "map: grey = autopilot laps, purple = path, cyan = teacher plan 6.4 s (yellow = first 1 s), red x = collision", (10, 404), 0.42, (170, 170, 170))
        if cot:
            put(frame, f"teacher call latency {lat:.2f}s   chain-of-causation:", (10, 440), 0.5, (255, 200, 60))
            for li, line in enumerate(wrap(cot, 60)[:4]):
                put(frame, line, (10, 468 + 24 * li), 0.55, (255, 255, 255))
        p.stdin.write(frame.tobytes())
    p.stdin.close(); p.wait()


def slideshow(session: str, runs: list[tuple[str, str]], out: Path, k=50, seed=0, secs=1.6, fps=10):
    """Vertically stacked overlays for each instant, one config per row (matplotlib -> frames)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from f1tenth_vlm.teacher.probe import load_session, pick_t0s, sample_at, overlay
    interim = Path("data/interim") / session
    sync, od = load_session(interim); idx = pick_t0s(sync, od, k, seed)
    samples = {int(i): sample_at(sync, od, interim, i) for i in idx}
    from f1tenth_vlm.teacher.alpamayo15 import preprocess_frames, load_mask
    mask = load_mask("configs/data/sim_ego_mask.png")
    npz = {r: np.load(Path("runs") / r / "preds.npz") for r, _ in runs}
    cots = {}
    for r, cfg in runs:
        for l in (Path("runs") / r / "results.jsonl").open():
            row = json.loads(l)
            if row["config"] == cfg:
                cots[(r, row["i0"])] = row["cot"][0]
    tmp = out.parent / "_slides"; tmp.mkdir(exist_ok=True)
    W = H = None; p = None
    for n, i0 in enumerate(sorted(samples)):
        s = samples[i0]
        tiles = []
        for r, cfg in runs:
            mode = "crop" if r.endswith("_crop") else "mask" if r.endswith("_mask") else "blank" if r.endswith("_blank") else "raw"
            ss = dict(s); ss["frames"] = preprocess_frames(s["frames"], mode, mask)
            f = tmp / f"{r}_{i0}.png"
            overlay(f, ss, npz[r][f"pred|{cfg}|{i0}"], cots.get((r, i0), ""), f"{cfg} / {mode}   [{n + 1}/{len(samples)}]")
            tiles.append(cv2.imread(str(f)))
        w = min(t.shape[1] for t in tiles); tiles = [t[:, :w] for t in tiles]
        img = np.concatenate(tiles, 0)
        if p is None:
            H, W = img.shape[:2]; W -= W % 2; H -= H % 2; p = ffm(out, W, H, fps)
        img = img[:H, :W]
        for _ in range(int(secs * fps)):
            p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out", default="runs/report/video")
    a.add_argument("--only-closed", action="store_true"); a.add_argument("--only-slides", action="store_true")
    a.add_argument("--run", default="runs/teacher_drive_a"); a.add_argument("--own", default="data/interim/sim_teacher01"); a.add_argument("--ref", default="data/interim/sim_ftg01")
    a.add_argument("--session", default="sim_ftg01"); a.add_argument("--slides", default="probe_sim_ftg01:P0x10,probe_sim_ftg01_crop:P0x10")
    a.add_argument("--tag", default="", help="suffix for output file names")
    a = a.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.only_slides:
        closed_loop(Path(a.run), Path(a.own), Path(a.ref), out / f"closed_loop_data{a.tag}.mp4")
        print(f"closed_loop_data{a.tag}.mp4 done", flush=True)
    if a.only_closed:
        raise SystemExit
    slideshow(a.session, [tuple(x.split(":")) for x in a.slides.split(",")], out / f"openloop_slideshow{a.tag}.mp4")
    print(f"openloop_slideshow{a.tag}.mp4 done")
