"""Camera-only VLM driver: front-camera frame -> Qwen3.8 (vLLM, OpenAI API) -> plan -> trajectory.

The model sees only camera data: the raw frame plus a rectified bird's-eye "free floor" map made
from that same frame (flat-floor inverse perspective with the known nose-camera geometry). It
answers with a short scene/plan text, a polyline on the map and a speed; `rollout` turns that
into the same (64, 3) ego-frame trajectory Alpamayo emits, so sim/nodes/teacher_driver.py and
drive_report.py are unchanged. No odometry, lidar or history reaches the model.

`output.mode: command` (configs/teacher/qwen38_cmd.yaml) is the no-crutch variant: the model
answers "FORWARD: <m/s> / TURN: <-1..1>" and `arc_traj` rolls that out as a constant-steer arc —
no path, no snapping, no re-centring. `input.send_bev: false` withholds the floor map too.

Runs in the vLLM venv (scripts/00b_vlm_env.sh) with PYTHONPATH=src; imports only numpy /
pillow / cv2 / yaml / urllib and prompts.py, nothing else from the package.

  python -m f1tenth_vlm.teacher.vlm_camera --config configs/teacher/qwen38_camera.yaml serve
  python -m f1tenth_vlm.teacher.vlm_camera --config ... once frame.jpg [--out dbg.jpg]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import re
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from f1tenth_vlm.teacher import prompts

log = logging.getLogger(__name__)

DT = 0.1
N_OUT = 64

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 120},
        "path": {"type": "array", "minItems": 2, "maxItems": 5,
                 "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer"}}},
        "speed_mps": {"type": "number"},
        "exit": {"type": "string", "enum": ["ahead", "left", "right"]},
    },
    "required": ["reasoning", "path", "speed_mps", "exit"],
}


@dataclass
class PlanResult:
    traj: np.ndarray                  # (64, 3) ego frame at t0 (of the newest frame), metres
    text: str                         # the model's plan sentence — plays the role of Alpamayo's CoC
    plan: dict | None
    latency_s: float
    raw: str = ""
    meta: dict = field(default_factory=dict)
    bev: Image.Image | None = None    # the map the model saw (for debugging overlays)


# ------------------------------------------------------------------------------------------
# Camera geometry + free-floor map
# ------------------------------------------------------------------------------------------
class FloorMap:
    """Flat-floor inverse perspective of the nose camera. 1 px = `res` m; forward is up; the car
    sits at the bottom centre. Free floor = pixels classed as floor by colour, column-scanned from
    the bottom of the perspective image so anything above the first wall is occluded (black)."""

    def __init__(self, cam: dict, bev: dict, w: int, h: int):
        self.cam, self.w, self.h = cam, w, h
        self.res, self.x_min, self.x_max, self.y_max = bev["res"], bev["x_min"], bev["x_max"], bev["y_max"]
        self.fy = (h / 2) / math.tan(math.radians(cam["vfov_deg"]) / 2)
        self.fx = self.fy
        xs = np.arange(self.x_min, self.x_max, self.res)              # forward
        ys = np.arange(self.y_max, -self.y_max, -self.res)            # left -> right
        X, Y = np.meshgrid(xs, ys, indexing="ij")                     # (nx, ny)
        dep = np.arctan2(cam["height_m"], X) - math.radians(cam["pitch_deg"])
        v = h / 2 + self.fy * np.tan(dep)
        u = w / 2 - self.fx * (Y / X)
        self.ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)   # every X > 0 lies below the horizon
        self.ui = np.clip(u, 0, w - 1).astype(int); self.vi = np.clip(v, 0, h - 1).astype(int)
        self.W, self.H = len(ys), len(xs)                             # map size (cols, rows)
        self.floor_v, self.floor_s_max = bev["floor_v_min"], bev["floor_s_max"]
        self.dark_v, self.dark_s_max = bev["dark_v"], bev["dark_s_max"]
        self.floor_hue = bev["floor_hue"]
        self.warm_hue_max = bev["warm_hue_max"]
        self.bright_v = bev["bright_v"]
        self.lut = np.load(bev["lut"]) if bev.get("lut") else None
        self.clearance_px = int(round(bev.get("clearance_m", 0.0) / self.res))
        self.wall_run = bev["wall_run_px"]

    def floor_pixels(self, im: Image.Image) -> np.ndarray:
        if self.lut is not None:                     # P(floor | colour) fitted from lidar labels (data/fit_floor_lut.py)
            q = np.asarray(im.convert("RGB")) >> 3
            return self.lut[q[..., 0], q[..., 1], q[..., 2]] > 127
        hsv = np.asarray(im.convert("HSV")).astype(int)
        H_, S_, V_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # hand rules (fallback): lit floor is bright and unsaturated; floor in deep shadow is dim but
        # neutral/bluish; barrier faces are brown (warm hue, saturated) or ~black on the shadow side.
        bluish = (H_ >= self.floor_hue[0]) & (H_ <= self.floor_hue[1])
        not_brown = (H_ < self.warm_hue_max) | bluish | (S_ < 30) | (V_ > self.bright_v)
        return ((V_ > self.dark_v) & (S_ < self.floor_s_max) & not_brown) | \
               ((V_ > self.floor_v) & (V_ <= self.dark_v) & ((S_ < self.dark_s_max) | bluish))

    def free_mask_persp(self, im: Image.Image) -> np.ndarray:
        floor = self.floor_pixels(im)
        # column scan from the bottom: floor until `wall_run` consecutive non-floor pixels
        free = np.zeros_like(floor)
        run = np.zeros(floor.shape[1], int); blocked = np.zeros(floor.shape[1], bool)
        for v in range(floor.shape[0] - 1, -1, -1):
            row = floor[v]
            run = np.where(row, 0, run + 1)
            blocked |= run >= self.wall_run
            free[v] = row & ~blocked
        return free

    def render(self, im: Image.Image) -> tuple[Image.Image, np.ndarray]:
        """-> (map image with grid, free mask (H rows far->near, W cols left->right))."""
        free_p = self.free_mask_persp(im)
        free = np.zeros((self.H, self.W), bool)
        free[self.ok] = free_p[self.vi[self.ok], self.ui[self.ok]]
        import cv2
        # denoise (far cells are a few image px) with outside-the-view counted as free: otherwise the
        # cells on the view's edge lose the median vote, and the clearance erosion below grows them into
        # a black notch either side of the car up to ~0.5 m (the model read it as "nose-in to a wall")
        pad = free | ~self.ok                                               # the FOV edge is unknown, not a wall
        pad = cv2.medianBlur(pad.astype(np.uint8) * 255, 7) > 127
        pad = cv2.morphologyEx(pad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        if self.clearance_px > 0:                                           # configuration space: where the car's
            k = 2 * self.clearance_px + 1                                   # centre may go, not where floor is
            pad &= cv2.erode(pad.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        free = pad & self.ok
        rgb = np.full((self.H, self.W, 3), (70, 110, 200), np.uint8)   # outside the camera's view: blue, not grey — the model
                                                                    # read dark-grey wedges beside the car as "a black V in front"
        rgb[self.ok] = 0
        rgb[free] = 235
        rgb = rgb[::-1]; free = free[::-1]                            # rows: far -> near
        bi = Image.fromarray(np.ascontiguousarray(rgb)); d = ImageDraw.Draw(bi)
        for m in np.arange(0.5, self.x_max, 0.5):
            r = self.row_of(m); d.line([(0, r), (self.W, r)], fill=(0, 200, 0), width=1)
            d.text((3, r - 11), f"{m:.1f} m", fill=(0, 255, 0))
        for m in np.arange(-self.y_max + 0.5, self.y_max, 0.5):
            c = self.col_of(m); d.line([(c, 0), (c, self.H)], fill=(0, 200, 0), width=1)
        c0 = self.col_of(0.0); d.polygon([(c0 - 6, self.H - 1), (c0 + 6, self.H - 1), (c0, self.H - 14)], fill=(255, 0, 0))
        return bi, free

    def free_ahead_m(self, free: np.ndarray) -> float:
        """Metres of free floor straight ahead of the car along its own column (the map's centre),
        measured from the first cell the camera actually sees (the map starts at x_min, just below
        the image's bottom edge — scanning from there read 0.0 on every call in run mem_outcome)."""
        c0 = self.col_of(0.0)
        col = free[::-1, c0]; ok = self.ok[:, c0]                # both near -> far
        start = int(np.argmax(ok)) if ok.any() else len(col)
        n = start
        while n < len(col) and col[n]:
            n += 1
        return round(self.x_min + n * self.res, 2) if n > start else 0.0

    def row_of(self, x_m: float) -> int:
        return int(round(self.H - 1 - (x_m - self.x_min) / self.res))

    def col_of(self, y_m: float) -> int:
        return int(round((self.y_max - y_m) / self.res))

    def to_ground(self, col: float, row: float) -> tuple[float, float]:
        return self.x_min + (self.H - 1 - row) * self.res, self.y_max - col * self.res


def snap_to_free(pts_px: list, free: np.ndarray, radius_px: int) -> tuple[list, int]:
    """Points the model put on non-floor are moved to the nearest free cell within radius (or the
    path is cut there). Returns (points, n_moved)."""
    out, moved = [], 0
    H, W = free.shape
    for u, v in pts_px:
        c, r = int(round(np.clip(u, 0, W - 1))), int(round(np.clip(v, 0, H - 1)))
        if free[r, c]:
            out.append((c, r)); continue
        r0, r1, c0, c1 = max(0, r - radius_px), min(H, r + radius_px + 1), max(0, c - radius_px), min(W, c + radius_px + 1)
        sub = free[r0:r1, c0:c1]
        if not sub.any():
            break
        rr, cc = np.nonzero(sub)
        k = int(np.argmin((rr + r0 - r) ** 2 + (cc + c0 - c) ** 2))
        out.append((cc[k] + c0, rr[k] + r0)); moved += 1
    return out, moved


def recentre(pts_px: list, free: np.ndarray, edge_px: int, max_run_px: int) -> tuple[list, int]:
    """A point within edge_px of the side of its white run is moved to the run's centre — the model
    was asked for the middle of the corridor; this enforces it where it matters (runs narrower than
    max_run_px; open areas are left to the model)."""
    out, moved = [], 0
    for c, r in pts_px:
        row = free[r]
        if not row[c]:
            out.append((c, r)); continue
        lo = c
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = c
        while hi < len(row) - 1 and row[hi + 1]:
            hi += 1
        width = hi - lo + 1
        if width <= max_run_px and min(c - lo, hi - c) < edge_px:
            out.append(((lo + hi) // 2, r)); moved += 1
        else:
            out.append((c, r))
    return out, moved


def rollout(pts: list, speed: float, p: dict, dt: float = DT, n: int = N_OUT) -> tuple[np.ndarray, dict]:
    """Ground polyline (near -> far, metres, +y left) -> bicycle rollout that pure-pursuits it with
    lookahead p['lookahead_m'] and stops at its end (the free floor the model saw ends there).
    Speed capped by how far the polyline reaches."""
    pts = [q for q in pts if math.hypot(*q) >= p["min_aim_m"]] or [(p["min_aim_m"], 0.0)]
    length = math.hypot(*pts[-1])
    vel = float(np.clip(speed, p["min_speed"], max(p["min_speed"], min(p["max_speed"], p["speed_per_m"] * length))))
    k_max = math.tan(math.radians(p["max_steer_deg"])) / p["wheelbase"]
    L = min(p["lookahead_m"], max(length / 2, 0.2))   # short paths (hairpins) need a tight lookahead to actually turn
    out = np.zeros((n, 3), np.float32)
    px = py = th = 0.0; j = 0; done = False
    for i in range(n):
        if not done:
            while j < len(pts) - 1 and math.hypot(pts[j][0] - px, pts[j][1] - py) < L:
                j += 1
            gx, gy = pts[j]
            lx = math.cos(-th) * (gx - px) - math.sin(-th) * (gy - py)
            ly = math.sin(-th) * (gx - px) + math.cos(-th) * (gy - py)
            ld2 = max(lx * lx + ly * ly, 1e-4)
            k = float(np.clip(2 * ly / ld2, -k_max, k_max))
            if j == len(pts) - 1 and (lx < 0 or ld2 < 0.01):
                done = True                          # end of the known-free path: hold (tracker -> v 0)
        if done:
            out[i] = (px, py, 0.0); continue
        ds = vel * dt
        th += ds * k; px += ds * math.cos(th); py += ds * math.sin(th)
        out[i] = (px, py, 0.0)
    return out, dict(path_xy=[[round(a, 2), round(b, 2)] for a, b in pts], length=round(length, 2), v=round(vel, 2))


def arc_traj(v: float, turn: float, p: dict, turn_deg: float = 45.0, dt: float = DT, n: int = N_OUT) -> tuple[np.ndarray, dict]:
    """Direct command -> trajectory. TURN (+1 = LEFT, the sim's and the driver's sign) is a heading
    change: the car arcs at curvature turn x max until its heading has changed by |turn| x turn_deg,
    then runs straight — so a "small correction" of 0.3 is a 13 deg nudge, not a 30 deg/s spiral
    (a held steer of -0.3 put run cmd_b into the wall on the first straight). A hairpin takes
    several 1.0s in a row, which the ~1 s re-plan cadence gives it. v < 0 backs up p['reverse_m']
    with the nose swinging toward the TURN side, then holds — the driver recognises a plan that
    starts behind the car."""
    turn = float(np.clip(turn, -1.0, 1.0))
    k = turn * math.tan(math.radians(p["max_steer_deg"])) / p["wheelbase"]
    th_goal = abs(turn) * math.radians(turn_deg)
    if v == 0:                                    # stop: a stationary plan (the driver reads it as "trajectory exhausted")
        return np.zeros((n, 3), np.float32), dict(v=0.0, turn=turn, length=0.0, heading_deg=0.0)
    if v < 0:                                     # reversing: TURN's sign is the side the nose swings to; always full lock
        v = max(v, -p["reverse_speed"])               # (cmd_c: 0.5 -> 20 deg per manoeuvre, 5-10 manoeuvres to get out of a hairpin)
        k = -math.copysign(math.tan(math.radians(p["max_steer_deg"])) / p["wheelbase"], turn) if turn else 0.0
        th_goal = math.pi
    else:
        v = float(np.clip(v, p["min_speed"], p["max_speed"]))
    out = np.zeros((n, 3), np.float32); px = py = th = 0.0; s_run = 0.0
    for i in range(n):
        if v > 0 or s_run < p["reverse_m"]:
            ds = v * dt
            if abs(th) < th_goal:
                th += ds * k
            px += ds * math.cos(th); py += ds * math.sin(th); s_run += abs(ds)
        out[i] = (px, py, 0.0)
    return out, dict(v=round(v, 2), turn=round(turn, 2), length=round(s_run, 2), heading_deg=round(math.degrees(th), 1))


CMD_RE = re.compile(r"FORWARD\s*[:=]\s*([-+]?\d*\.?\d+)\s*(?:m/s)?.*?TURN\s*[:=]\s*([-+]?\d*\.?\d+)", re.I | re.S)
SCENE_RE = re.compile(r"^(?:SCENE|CLEAR|BEND)\s*[:=]\s*(.+)$", re.I | re.M)


def parse_command(raw: str) -> dict | None:
    """'CLEAR: 1.5 / BEND: left / FORWARD: 0.6 m/s / TURN: -0.3' -> dict, or None if the two numbers
    are missing. The read-out lines (CLEAR/BEND, or SCENE in prompt c0.1) become the 'scene' text."""
    m = CMD_RE.search(raw)
    if not m:
        return None
    scene = " ".join(x.strip() for x in SCENE_RE.findall(raw))
    return dict(forward=float(m.group(1)), turn=float(m.group(2)), scene=scene)


BRACKET_RE = re.compile(r"\[\s*([-+]?\d*\.?\d+)\s*\]\s*\[\s*([-+]?\d*\.?\d+)\s*\]\s*\[([^\[\]]*)\]")
BRACKET_RF_RE = re.compile(r"\[([^\[\]]*)\]\s*\[\s*([-+]?\d*\.?\d+)\s*\]\s*\[\s*([-+]?\d*\.?\d+)\s*\]")


def parse_bracket(raw: str, p: dict) -> dict | None:
    """'[speed] [direction] [reasoning]' (speed -1..1 of max_speed / reverse_speed, 0 = stop; direction
    -1 = LEFT .. +1 = RIGHT) -> the same dict as parse_command: forward in m/s (0 allowed), turn with
    the sim's +left sign, scene = the reasoning. Also keeps the raw values for the log/video."""
    m = BRACKET_RE.search(raw)
    if m:
        sp_s, dr_s, why = m.group(1), m.group(2), m.group(3)
    else:                                             # output.reasoning_first: [reasoning] [speed] [direction]
        m = BRACKET_RF_RE.search(raw)
        if not m:
            return None
        why, sp_s, dr_s = m.group(1), m.group(2), m.group(3)
    sp, dr = float(np.clip(float(sp_s), -1, 1)), float(np.clip(float(dr_s), -1, 1))
    if sp > 0:
        fwd = max(sp * p["max_speed"], p["min_speed"])     # below min_speed the car barely creeps (notes/12)
    elif sp < 0:
        fwd = sp * p["reverse_speed"]
    else:
        fwd = 0.0
    return dict(forward=fwd, turn=-dr, scene=why.strip(), speed_cmd=sp, dir_cmd=dr)


def reverse_traj(side: str, p: dict, dt: float = DT, n: int = N_OUT) -> np.ndarray:
    """Nose-in to a wall: back up p['reverse_m'] with full lock so the nose swings toward `side`
    (reversing with the wheels turned RIGHT swings the nose LEFT), then hold. The driver
    recognises a trajectory that starts behind the car and drives it in reverse."""
    k = math.tan(math.radians(p["max_steer_deg"])) / p["wheelbase"]
    k = -k if side == "left" else k                  # path curvature sign = steering sign
    v = -p["reverse_speed"]
    out = np.zeros((n, 3), np.float32); px = py = th = 0.0; s_run = 0.0
    for i in range(n):
        if s_run < p["reverse_m"]:
            ds = v * dt; th += ds * k; px += ds * math.cos(th); py += ds * math.sin(th); s_run += abs(ds)
        out[i] = (px, py, 0.0)
    return out


def _b64(im: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO(); im.save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------------------------------
# Client
# ------------------------------------------------------------------------------------------
class CameraVLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        s = cfg["model"]["serve"]
        self.url = f"http://127.0.0.1:{s['port']}/v1/chat/completions"
        self.model = cfg["model"]["repo_id"]
        w, h = cfg["input"]["resize"]
        self.fm = FloorMap(cfg["camera"], cfg["bev"], w, h)
        self.mode = cfg.get("output", {}).get("mode", "path")          # "path" (draw on the map) | "command" (FORWARD/TURN)
        self.send_bev = bool(cfg["input"].get("send_bev", True))
        self.send_frame = bool(cfg["input"].get("send_frame", True))   # false = the model sees only the floor map (ablation a in notes/12)
        # command mode anchors on "your previous command" (offline: 3/8 corner frames copied the previous
        # answer's side, 1/8 without it) -> off unless output.prev_context is true
        self.prev_context = bool(cfg.get("output", {}).get("prev_context", self.mode != "command"))
        self.fmt = cfg.get("output", {}).get("format", "lines")        # "lines" (CLEAR/BEND/FORWARD/TURN) | "bracket" ([speed] [dir] [reasoning])
        self.history = deque(maxlen=int(cfg.get("history", {}).get("n", 12)))   # the model's own past answers + what followed
        self.memory = cfg.get("history", {}).get("mode", "none")               # lines format: none | counts | outcome
        self.hfov_deg = math.degrees(2 * math.atan((w / h) * math.tan(math.radians(cfg["camera"]["vfov_deg"]) / 2)))
        self.prev = None                              # (plan summary text, wall time) of the last answer

    def _messages(self, frame: Image.Image, bev: Image.Image, speed: float) -> list[dict]:
        p = self.cfg["plan"]
        prev = self.prev if self.prev_context else None
        common = dict(map_w=self.fm.W, map_h=self.fm.H, min_speed=p["min_speed"], max_speed=p["max_speed"],
                      speed=speed, prev_plan=prev[0] if prev else None, prev_age_s=(time.time() - prev[1]) if prev else None)
        if self.mode == "command" and self.fmt == "bracket":
            o = self.cfg["output"]; now = time.time()
            hist = [dict(h, age_s=now - h["t"]) for h in self.history]
            msgs = prompts.build_drive_bracket(map_w=self.fm.W, map_h=self.fm.H, max_speed=p["max_speed"], hfov_deg=self.hfov_deg,
                                               latency_s=o["latency_s"], hold_s=o["hold_s"], turn_deg=o.get("turn_deg", 45.0),
                                               send_bev=self.send_bev, send_frame=self.send_frame, speed=speed, history=hist,
                                               verbatim=int(self.cfg.get("history", {}).get("verbatim", 0)),
                                               reasoning_first=bool(o.get("reasoning_first", False)))
        elif self.mode == "command":
            o = self.cfg["output"]; now = time.time()
            hist = [dict(h, age_s=now - h["t"]) for h in self.history]
            msgs = prompts.build_drive_cmd(reverse_speed=p["reverse_speed"], hfov_deg=self.hfov_deg, latency_s=o["latency_s"],
                                           hold_s=o["hold_s"], turn_deg=o.get("turn_deg", 45.0), send_bev=self.send_bev,
                                           send_frame=self.send_frame, history=hist, memory=self.memory, **common)
        else:
            msgs = prompts.build_drive(**common)
        parts = msgs[-1]["content"]                   # (instructions, status) — images last so the prefix caches
        msgs[-1]["content"] = [{"type": "text", "text": parts[0]}, {"type": "text", "text": parts[1]}]
        if self.send_frame:
            msgs[-1]["content"].append({"type": "image_url", "image_url": {"url": _b64(frame)}})
        if self.send_bev:
            msgs[-1]["content"].append({"type": "image_url", "image_url": {"url": _b64(bev, "PNG")}})
        return msgs

    def plan(self, frames: list[Image.Image], seed: int | None = None, speed: float = 0.0) -> PlanResult:
        g, inp, p = self.cfg["generate"], self.cfg["input"], self.cfg["plan"]
        w, h = inp["resize"]
        frame = frames[-1].convert("RGB")
        if frame.size != (w, h):
            if abs(frame.size[0] / frame.size[1] - w / h) > 0.02:   # the flat-floor model assumes square pixels
                log.warning("frame %s vs input.resize %s: aspect differs — is the sim build the one this config expects?", frame.size, (w, h))
            frame = frame.resize((w, h))
        bev, free = self.fm.render(frame)
        free_ahead = self.fm.free_ahead_m(free)
        # a command's result is the first image taken after it has reached the wheels (~latency_s later)
        t_seen = time.time() - self.cfg.get("output", {}).get("latency_s", 2.5)
        for h in self.history:
            if h.get("outcome") is None and h["t"] <= t_seen:
                h["outcome"] = dict(free_ahead=free_ahead, car_speed=speed)
        if inp.get("gamma", 1.0) != 1.0:              # lift the sim's dark scene for the raw view only
            lut = [int(255 * (i / 255) ** inp["gamma"] + 0.5) for i in range(256)] * 3
            frame = frame.point(lut)
        body = {
            "model": self.model, "messages": self._messages(frame, bev, speed),
            "max_tokens": g["max_tokens"], "temperature": g["temperature"], "top_p": g["top_p"],
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg["model"]["serve"]["enable_thinking"])},
        }
        if self.mode != "command":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": PLAN_SCHEMA}}
        elif g.get("constrain", True):                # command mode: decoded under the prompt's regex
            rx = (prompts.DRIVE_BRACKET_REGEX_RF if self.cfg["output"].get("reasoning_first") else prompts.DRIVE_BRACKET_REGEX) \
                if self.fmt == "bracket" else prompts.DRIVE_CMD_REGEX
            body["structured_outputs"] = {"regex": rx}
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        raw, plan, meta = "", None, {}
        try:
            with urllib.request.urlopen(req, timeout=g["timeout_s"]) as r:
                resp = json.load(r)
            raw = resp["choices"][0]["message"]["content"] or ""
            meta = resp.get("usage", {})
            plan = (parse_bracket(raw, p) if self.fmt == "bracket" else parse_command(raw)) if self.mode == "command" else json.loads(raw)
            if plan is None:
                raise ValueError(f"unparseable answer: {raw[:80]!r}")
        except Exception as e:                        # timeout / server down / bad JSON -> creep straight
            log.warning("vlm call failed: %s", e); meta["error"] = str(e)
        lat = time.perf_counter() - t
        if plan and self.mode == "command":
            traj, geo = arc_traj(plan["forward"], plan["turn"], p, turn_deg=self.cfg["output"].get("turn_deg", 45.0))
            geo.update(forward_raw=plan["forward"], turn_raw=plan["turn"], exit="ahead")
            if plan["forward"] < 0:
                geo["reverse"] = "left" if plan["turn"] > 0 else "right"
            text = plan["scene"]
            self.prev = (f"FORWARD {plan['forward']:.2f} TURN {plan['turn']:.2f} ({text})", time.time())
            self.history.append(dict(t=time.time(), forward=plan["forward"], turn=plan["turn"], car_speed=speed, free_ahead=free_ahead,
                                     reasoning=text, outcome=None, speed_cmd=plan.get("speed_cmd", 0.0), dir_cmd=plan.get("dir_cmd", 0.0)))
            geo["free_ahead"] = free_ahead
        elif plan:
            if p["snap_m"] > 0:                       # the metric crutches: move off-floor points onto floor, centre them
                pts_px, moved = snap_to_free(plan["path"], free, int(p["snap_m"] / self.fm.res))
                pts_px, centred = recentre(pts_px, free, int(p["edge_m"] / self.fm.res), int(p["max_run_m"] / self.fm.res))
            else:                                     # snap_m 0: the model's points stand, on floor or not
                H_, W_ = free.shape
                pts_px = [(int(np.clip(u, 0, W_ - 1)), int(np.clip(v, 0, H_ - 1))) for u, v in plan["path"]]; moved = centred = 0
            pts = [self.fm.to_ground(c, r) for c, r in pts_px]
            pts.sort(key=lambda q: math.hypot(*q))
            speed = min(float(plan["speed_mps"]), p["corrected_speed"]) if moved >= 3 else float(plan["speed_mps"])
            traj, geo = rollout(pts, speed, p)
            geo.update(path_px=plan["path"], path_snapped=[list(map(int, q)) for q in pts_px], moved=moved,
                       centred=centred, exit=plan.get("exit", "ahead"))
            if plan.get("exit") in ("left", "right") and geo["length"] < p["blocked_m"]:
                traj = reverse_traj(plan["exit"], p); geo["reverse"] = plan["exit"]
            text = plan.get("reasoning", "")
            self.prev = (f"{text} (speed {plan.get('speed_mps', 0):.2f}, exit {plan.get('exit', 'ahead')})", time.time())
        else:
            traj, geo = rollout([], p["min_speed"], p)
            text = f"(no plan: {meta.get('error', '?')})"
        meta = {**meta, **geo}
        r = PlanResult(traj=traj, text=text, plan=plan, latency_s=lat, raw=raw, meta=meta, bev=bev)
        r.meta["map_px_of"] = lambda x, y: (self.fm.col_of(y), self.fm.row_of(x))   # for debug_image; stripped before logging
        return r


def debug_image(frame: Image.Image, r: PlanResult) -> Image.Image:
    """Raw frame beside the map with the model's path (red) and the snapped path (yellow)."""
    bev = r.bev.copy(); d = ImageDraw.Draw(bev)
    pp = r.meta.get("path_px", []); ps = r.meta.get("path_snapped", [])
    if len(pp) > 1:
        d.line([tuple(q) for q in pp], fill=(255, 0, 0), width=2)
    if len(ps) > 1:
        d.line([tuple(q) for q in ps], fill=(255, 220, 0), width=2)
    if "turn_raw" in r.meta and r.meta.get("map_px_of"):            # command mode: the arc the driver will track (cyan)
        arc = [r.meta["map_px_of"](x, y) for x, y, _ in r.traj]
        d.line(arc, fill=(0, 220, 255), width=2)
    fr = frame.resize((frame.size[0] * bev.size[1] // frame.size[1], bev.size[1]))
    out = Image.new("RGB", (fr.size[0] + bev.size[0], bev.size[1]))
    out.paste(fr, (0, 0)); out.paste(bev, (fr.size[0], 0))
    tag = f" REVERSE->{r.meta['reverse']}" if r.meta.get("reverse") else ""
    turn = f" turn={r.meta['turn']}" if "turn" in r.meta else ""
    ImageDraw.Draw(out).text((5, 5), f"{r.latency_s:.1f}s v={r.meta.get('v')}{turn}{tag} {r.text[:60]}", fill=(255, 255, 0))
    return out


# ------------------------------------------------------------------------------------------
# /predict adapter
# ------------------------------------------------------------------------------------------
def serve(cfg: dict) -> None:
    """Same /predict npz contract as teacher/server.py: frames (K,H,W,3) uint8 oldest->newest;
    hist_* / nav_text / ego_scale are accepted and ignored — the model is camera-only by design."""
    vlm = CameraVLM(cfg)
    a = cfg["adapter"]
    logp = Path(a["log"]); logp.parent.mkdir(parents=True, exist_ok=True)
    logf = logp.open("a")
    calls = {"n": 0}; lock = threading.Lock()         # the driver keeps up to 2 calls in flight

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            d = np.load(io.BytesIO(self.rfile.read(n)), allow_pickle=True)
            frame = Image.fromarray(d["frames"][-1])
            hx = d["hist_xyz"]                     # 16 poses at 0.1 s: the model gets its own speed, nothing else
            speed = float(np.linalg.norm(hx[-1, :2] - hx[-4, :2]) / 0.3) if "hist_xyz" in d else 0.0
            r = vlm.plan([frame], seed=int(time.time() * 1000) % 100000, speed=speed)
            with lock:
                calls["n"] += 1; n_call = calls["n"]
                usage = {k: v for k, v in r.meta.items() if k != "map_px_of"}
                logf.write(json.dumps(dict(call=n_call, t=time.time(), latency_s=r.latency_s, raw=r.raw,
                                           plan=r.plan, usage=usage)) + "\n"); logf.flush()
            if a.get("dump_frames"):                  # what the model saw + what it answered
                dd = logp.parent / "frames"; dd.mkdir(exist_ok=True)
                debug_image(frame, r).save(dd / f"call_{n_call:05d}.jpg", quality=85)
                if a.get("dump_raw"):
                    frame.save(dd / f"call_{n_call:05d}_raw.png")
            if r.plan and "speed_cmd" in r.plan:
                print(f"call {n_call}: {r.latency_s:.2f}s  [{r.plan['speed_cmd']:+.2f}] [{r.plan['dir_cmd']:+.2f}] -> v={r.meta['v']} "
                      f"turn={r.meta['turn']}{' REVERSE' if r.meta.get('reverse') else ''}  {r.text[:70]}", flush=True)
            elif "turn" in r.meta:
                print(f"call {n_call}: {r.latency_s:.2f}s  FORWARD {r.meta.get('forward_raw')} TURN {r.meta.get('turn_raw')} -> v={r.meta['v']} "
                      f"turn={r.meta['turn']}{' REVERSE' if r.meta.get('reverse') else ''}  {r.text[:60]}", flush=True)
            else:
                print(f"call {n_call}: {r.latency_s:.2f}s  path={r.meta.get('path_px')} moved={r.meta.get('moved')} "
                      f"-> {r.meta.get('path_xy')} v={r.meta.get('v')} exit={r.meta.get('exit')}{' REVERSE' if r.meta.get('reverse') else ''}  {r.text[:60]}", flush=True)
            buf = io.BytesIO()
            np.savez(buf, pred=r.traj[None].astype(np.float32), cot=np.array([r.text]), latency_s=np.float32(r.latency_s), call=np.int64(n_call))
            body = buf.getvalue()
            try:
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            except BrokenPipeError:                   # driver gave up (timeout / exited) mid-call
                pass

    pv = (prompts.DRIVE_BRACKET_PROMPT_VERSION if vlm.fmt == "bracket" else prompts.DRIVE_CMD_PROMPT_VERSION) if vlm.mode == "command" else prompts.DRIVE_PROMPT_VERSION
    print(f"camera-only VLM adapter ({cfg['model']['repo_id']}, mode {vlm.mode}/{vlm.fmt}, prompt {pv}, map {'on' if vlm.send_bev else 'off'}, "
          f"hfov {vlm.hfov_deg:.0f} deg) on 127.0.0.1:{a['port']}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", int(a["port"])), H).serve_forever()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/teacher/qwen38_camera.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    o = sub.add_parser("once"); o.add_argument("images", nargs="+"); o.add_argument("--out", default=None)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = yaml.safe_load(open(a.config))
    if a.cmd == "serve":
        serve(cfg)
    else:
        vlm = CameraVLM(cfg)
        tiles = []
        for path in a.images:
            frame = Image.open(path).convert("RGB")
            vlm.prev = None; vlm.history.clear()      # unrelated frames: no "previous plan" context
            r = vlm.plan([frame])
            print(f"{path}: {r.latency_s:.2f}s  {r.raw!r}\n   -> v={r.meta.get('v')} " +
                  (f"turn={r.meta.get('turn')} length={r.meta.get('length')}" if "turn" in r.meta else f"{r.meta.get('path_xy')} moved={r.meta.get('moved')}"))
            tiles.append(debug_image(frame, r))
        if a.out:
            W, Hh = tiles[0].size
            canvas = Image.new("RGB", (W, Hh * len(tiles)))
            for k, t in enumerate(tiles):
                canvas.paste(t, (0, k * Hh))
            canvas.save(a.out, quality=85)


if __name__ == "__main__":
    main()
