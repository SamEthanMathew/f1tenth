"""Tiny HTTP inference server around Alpamayo15Teacher, so a ROS node in the devkit container
(which has --network=host) can close the loop through the teacher. POST /predict with an .npz body:
  frames uint8 (4,H,W,3), hist_xyz f32 (16,3), hist_yaw f32 (16,), nav_text str, ego_scale f32, n int
Response .npz: pred (n,64,3), cot (n,) str, latency_s.  Research-only, single-threaded, no auth: bind to localhost.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from f1tenth_vlm.teacher.alpamayo15 import Alpamayo15Teacher


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--revision", default=None)
    a = p.parse_args()
    teacher = Alpamayo15Teacher(revision=a.revision, device=a.device)
    teacher.load()
    print("teacher loaded; serving on 127.0.0.1:%d" % a.port, flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            d = np.load(io.BytesIO(self.rfile.read(n)), allow_pickle=True)
            nav = str(d["nav_text"]) if "nav_text" in d and str(d["nav_text"]) not in ("", "None") else None
            scale = float(d["ego_scale"]) if "ego_scale" in d else 1.0
            ns = int(d["n"]) if "n" in d else 1
            mg = int(d["max_gen"]) if "max_gen" in d else 256
            t = time.perf_counter()
            b = teacher.build_batch(d["frames"], d["hist_xyz"].astype(np.float64), d["hist_yaw"].astype(np.float64),
                                    nav_text=nav, ego_scale=scale)
            r = teacher.predict(b, n_samples=ns, ego_scale=scale, max_gen=mg, seed=int(time.time() * 1000) % 100000)
            buf = io.BytesIO()
            np.savez(buf, pred=r.pred_xyz.astype(np.float32), cot=np.array(r.cot), latency_s=np.float32(time.perf_counter() - t))
            body = buf.getvalue()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    HTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
