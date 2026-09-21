"""Compose the result video of a camera-only VLM drive (scripts/02f_vlm_video.sh):

  left    : the sim window screen recording (driver's / bird's / god's eye or dashcam)
  right   : the nose camera the model sees, and the floor map with the line it drew
  bottom  : the top-down track map (path, current plan, collisions) and the model's reasoning,
            plan, speed and exit decision for the current call

Inputs: <run>/log.jsonl (driver), <run>/calls.jsonl + <run>/frames/call_*.jpg (adapter, copied
by the script), <run>/rec/index.jsonl + frames (sim/nodes/record_frames.py), <run>/screen_*.mp4
+ screen_start.txt (ffmpeg x11grab wall-clock start). Everything is synced on wall-clock time.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from f1tenth_vlm.teacher.videos import MapCanvas, ffm, wrap


def put(img, text, xy, scale=0.5, color=(235, 235, 235), thick=1):
    # no outline pass: cv2 >= 5 renders bold glyphs with different advances, which smears; panels are dark anyway
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

W, H = 1920, 1080
SCREEN = (0, 0, 1280, 662)          # x, y, w, h
CAM = (1288, 0, 632, 356)
MAP = (1288, 364, 632, 580)
TRACK = (0, 670, 360, 410)
TEXT_X = 372


def load_run(run: Path):
    rows = [json.loads(l) for l in (run / "log.jsonl").open()]
    S = [r for r in rows if r["ev"] == "state"]; T = [r for r in rows if r["ev"] == "teacher"]
    C = [r["t"] for r in rows if r["ev"] == "collision" and r["t"] > S[0]["t"]]
    calls = [json.loads(l) for l in (run / "calls.jsonl").open()]
    by_id = {c["call"]: c for c in calls}
    for i, r in enumerate(T):                          # match on the adapter's call id (older logs: by order)
        c = by_id.get(r.get("call_id")) or (calls[i] if i < len(calls) else {"call": -1, "plan": {}, "usage": {}})
        r["call"] = c["call"]; r["plan"] = c["plan"] or {}; r["usage"] = c["usage"]
    rec = [json.loads(l) for l in (run / "rec" / "index.jsonl").open()]
    return S, T, C, rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--view", required=True)
    p.add_argument("--ref", default="data/interim/sim_fc01"); p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--model", default="Qwen3.8-27B (camera only)")
    p.add_argument("--cfg", default="configs/teacher/qwen38_camera.yaml", help="for the floor map's size (bev.*), to crop it out of the debug image")
    a = p.parse_args()
    run = Path(a.run)
    bev = yaml.safe_load(open(a.cfg))["bev"]
    map_aspect = (2 * bev["y_max"]) / (bev["x_max"] - bev["x_min"])       # map width / height
    S, T, C, rec = load_run(run)
    t0 = S[0]["t"]; t_end = S[-1]["t"]
    tT = np.array([r["t_recv"] for r in T])
    ref = pd.read_parquet(Path(a.ref) / "odom.parquet")
    canvas = MapCanvas(ref[["x", "y"]].values, size=(TRACK[2], TRACK[3]), margin=0.8)
    st = pd.DataFrame(S)

    screen = cv2.VideoCapture(str(run / f"screen_{a.view}.mp4"))
    scr_t0 = float((run / "screen_start.txt").read_text().strip())
    scr_fps = screen.get(cv2.CAP_PROP_FPS) or 15.0
    scr_n = int(screen.get(cv2.CAP_PROP_FRAME_COUNT)); scr_i = -1; scr_frame = None

    out = run / f"video_{a.view}.mp4"
    proc = ffm(out, W, H, a.fps)
    rec_t = np.array([r["t"] for r in rec])
    view_name = {"drivers_eye": "Driver's Eye (chase)", "birds_eye": "Bird's Eye", "gods_eye": "God's Eye", "dashcam": "Dashcam", "rearcam": "Rearcam"}.get(a.view, a.view)
    n_frames = int((t_end - t0) * a.fps)
    for fi in range(n_frames):
        t = t0 + fi / a.fps
        frame = np.full((H, W, 3), 18, np.uint8)
        # --- sim screen recording, synced by wall clock
        want = int(round((t - scr_t0) * scr_fps))
        while scr_i < want and scr_i < scr_n - 1:
            ok, f = screen.read()
            if not ok:
                break
            scr_i += 1; scr_frame = f
        if scr_frame is not None:
            x, y, w, h = SCREEN
            frame[y:y + h, x:x + w] = cv2.resize(scr_frame[72:900], (w, h), interpolation=cv2.INTER_AREA)  # drop the title bar
        # --- nose camera (what the model sees)
        k = int(np.searchsorted(rec_t, t)) - 1
        if k >= 0:
            cam = cv2.imread(str(run / "rec" / rec[k]["frame"]))
            if cam is not None:
                x, y, w, h = CAM; frame[y:y + h, x:x + w] = cv2.resize(cam, (w, h), interpolation=cv2.INTER_AREA)
        # --- latest plan
        j = int(np.searchsorted(tT, t)) - 1
        r = T[j] if j >= 0 else None
        if r is not None:
            dbg = cv2.imread(str(run / "frames" / f"call_{r['call']:05d}.jpg"))
            if dbg is not None:                      # right part of the debug image is the map with the line
                mp = dbg[:, dbg.shape[1] - int(dbg.shape[0] * map_aspect):]
                x, y, w, h = MAP
                mh = h; mw = int(mp.shape[1] * mh / mp.shape[0])
                if mw > w:
                    mw = w; mh = int(mp.shape[0] * mw / mp.shape[1])
                frame[y:y + mh, x:x + mw] = cv2.resize(mp, (mw, mh), interpolation=cv2.INTER_NEAREST)
        # --- track map
        m = canvas.bg.copy()
        i_now = int(np.searchsorted(st.t.values, t))
        if i_now > 1:
            cv2.polylines(m, [canvas.px(st[["x", "y"]].values[:i_now])], False, (200, 120, 255), 2)
        if r is not None:
            pe = np.array(r["pred_ego"]); c, s = np.cos(r["yaw0"]), np.sin(r["yaw0"])
            wx = r["x0"] + c * pe[:, 0] - s * pe[:, 1]; wy = r["y0"] + s * pe[:, 0] + c * pe[:, 1]
            cv2.polylines(m, [canvas.px(np.stack([wx, wy], -1))], False, (60, 255, 255), 2)
        for ct in C:
            if ct <= t:
                jj = int(np.argmin(np.abs(st.t.values - ct))); q = canvas.px(np.array([[st.x[jj], st.y[jj]]]))[0]
                cv2.drawMarker(m, tuple(q), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
        if i_now > 0:
            x_, y_, yaw = st.x[i_now - 1], st.y[i_now - 1], st.yaw[i_now - 1]
            q = canvas.px(np.array([[x_, y_]]))[0]; tip = canvas.px(np.array([[x_ + 0.35 * np.cos(yaw), y_ + 0.35 * np.sin(yaw)]]))[0]
            cv2.circle(m, tuple(q), 5, (255, 255, 255), -1); cv2.line(m, tuple(q), tuple(tip), (255, 255, 255), 2)
        x, y, w, h = TRACK; frame[y:y + h, x:x + w] = m
        # --- text
        speed = st.speed[max(i_now - 1, 0)]; ncol = sum(1 for ct in C if ct <= t)
        put(frame, f"{a.model} driving the AutoDRIVE car   |   sim view: {view_name}", (TEXT_X, 690), 0.6, (255, 220, 120))
        put(frame, f"t = {t - t0:5.1f} s     speed {speed:.2f} m/s     collisions {ncol}", (TEXT_X, 720), 0.6)
        put(frame, "nose camera (the only sensor the model gets)", (CAM[0] + 8, CAM[1] + CAM[3] - 10), 0.5, (200, 200, 200))
        cmd_mode = r is not None and "turn" in r["plan"]
        put(frame, "floor map from that frame: white = safe for the car, " + ("cyan = the commanded arc" if cmd_mode else "red = model's line, yellow = after snapping"),
            (MAP[0] + 8, MAP[1] + 18), 0.42, (170, 170, 170))
        put(frame, "track: purple = driven, cyan = current plan, red x = collision", (12, 1070), 0.4, (170, 170, 170))
        if r is not None:
            pl = r["plan"]; age = t - r["t_recv"]
            rev = "   >> REVERSING" if r["pred_ego"][2][0] < -0.02 else ""
            if cmd_mode and "speed_cmd" in pl:       # [speed] [direction] [reasoning] answer (output.format: bracket)
                put(frame, f"call {j + 1}   latency {r['latency_s']:.1f} s   plan age {age:.1f} s   model: [{pl['speed_cmd']:+.2f}] [{pl['dir_cmd']:+.2f}]"
                    f"  ->  {pl['forward']:+.2f} m/s, {'left' if pl['turn'] > 0 else 'right' if pl['turn'] < 0 else 'straight'}{rev}", (TEXT_X, 750), 0.5, (255, 200, 60))
                put(frame, "reasoning (the model's own words):", (TEXT_X, 784), 0.52, (120, 220, 255))
            elif cmd_mode:                           # direct FORWARD/TURN answer (output.mode: command)
                put(frame, f"call {j + 1}   latency {r['latency_s']:.1f} s   plan age {age:.1f} s   FORWARD {pl['forward']:+.2f} m/s   TURN {pl['turn']:+.2f}"
                    f" ({'left' if pl['turn'] > 0 else 'right' if pl['turn'] < 0 else 'straight'}){rev}", (TEXT_X, 750), 0.5, (255, 200, 60))
                put(frame, "what the model read off the map (its own words):", (TEXT_X, 784), 0.52, (120, 220, 255))
            if cmd_mode:
                for li, line in enumerate(wrap(pl.get("scene", ""), 80)[:4]):
                    put(frame, line, (TEXT_X, 812 + 27 * li), 0.6, (255, 255, 255))
                put(frame, ("no path, no snapping: [speed] x max speed, [direction] x 45 deg heading change (then straight); backward = full lock toward the side"
                            if "speed_cmd" in pl else
                            "no path, no snapping: FORWARD is the speed, TURN x 45 deg the heading change (then straight); reverse = full lock toward TURN"),
                    (TEXT_X, 1030), 0.45, (200, 200, 200))
            if not cmd_mode:
                put(frame, f"call {j + 1}   latency {r['latency_s']:.1f} s   plan age {age:.1f} s   speed asked {pl.get('speed_mps', 0):.2f} m/s   exit: {pl.get('exit', '?')}{rev}",
                    (TEXT_X, 750), 0.5, (255, 200, 60))
                put(frame, "reasoning (the model's own words):", (TEXT_X, 784), 0.52, (120, 220, 255))
                for li, line in enumerate(wrap(pl.get("reasoning", ""), 80)[:4]):
                    put(frame, line, (TEXT_X, 812 + 27 * li), 0.6, (255, 255, 255))
                pts = r["usage"].get("path_xy") or []
                put(frame, "line on the map (m ahead, m left): " + "  ".join(f"({p_[0]:.1f},{p_[1]:+.1f})" for p_ in pts), (TEXT_X, 1030), 0.45, (200, 200, 200))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close(); proc.wait(); screen.release()
    print("wrote", out, f"{n_frames / a.fps:.0f} s")


if __name__ == "__main__":
    main()
