"""Map + summary for a camera-only VLM closed-loop drive (scripts/02e_vlm_drive.sh log).

  PYTHONPATH=src ~/alpamayo1.5/.venv/bin/python -m f1tenth_vlm.teacher.vlm_drive_report --run runs/vlm_drive_w
Writes <run>/map.png (reference laps, driven path coloured by time, plans, collisions) and <run>/summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(run: Path) -> dict:
    rows = [json.loads(l) for l in (run / "log.jsonl").open()]
    S = [r for r in rows if r["ev"] == "state"]; T = [r for r in rows if r["ev"] == "teacher"]
    C = [r for r in rows if r["ev"] == "collision" and r["t"] > S[0]["t"]]
    secs = S[-1]["t"] - S[0]["t"]
    path = float(sum(np.hypot(S[i]["x"] - S[i - 1]["x"], S[i]["y"] - S[i - 1]["y"]) for i in range(1, len(S))))
    sp = np.array([s["speed"] for s in S])
    return dict(run=run.name, secs=round(secs, 1), calls=len(T), collisions=len(C), collisions_per_min=round(60 * len(C) / secs, 2),
                path_m=round(path, 1), speed_median=round(float(np.median(sp)), 3), speed_p90=round(float(np.percentile(sp, 90)), 3),
                latency_median_s=round(float(np.median([t["latency_s"] for t in T])), 2),
                reverse_calls=int(sum(1 for t in T if t["pred_ego"][2][0] < -0.02)))


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--ref", default="data/interim/sim_fc01")
    a = p.parse_args()
    run = Path(a.run)
    rows = [json.loads(l) for l in (run / "log.jsonl").open()]
    S = [r for r in rows if r["ev"] == "state"]; T = [r for r in rows if r["ev"] == "teacher"]
    C = [r for r in rows if r["ev"] == "collision" and r["t"] > S[0]["t"]]
    st = pd.DataFrame(S); t0 = st.t[0]; t0 = float(t0)
    ref = pd.read_parquet(Path(a.ref) / "odom.parquet")
    fig, ax = plt.subplots(figsize=(6.5, 9))
    ax.plot(ref.x, ref.y, ".", color="0.8", ms=1, label="lidar autopilot laps (reference)")
    for k, r in enumerate(T):
        pe = np.array(r["pred_ego"]); c, s = np.cos(r["yaw0"]), np.sin(r["yaw0"])
        ax.plot(r["x0"] + c * pe[:, 0] - s * pe[:, 1], r["y0"] + s * pe[:, 0] + c * pe[:, 1], "-", color="deepskyblue", lw=0.7,
                alpha=0.8, label="VLM plan (each call)" if k == 0 else None)
    sc = ax.scatter(st.x, st.y, c=st.t - t0, cmap="viridis", s=8, label="driven path (colour = time)")
    for c_ in C:
        i = int(np.argmin(np.abs(st.t.values - c_["t"]))); ax.plot(st.x[i], st.y[i], "rx", ms=11, mew=2)
    ax.plot([], [], "rx", ms=11, mew=2, label=f"collision ({len(C)})")
    summ = summarize(run)
    ax.set_title(f"{run.name}: Qwen3.8-27B camera-only, {summ['secs']:.0f} s, {summ['path_m']} m, "
                 f"{summ['collisions']} collisions, median {summ['speed_median']} m/s", fontsize=9)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left"); fig.colorbar(sc, ax=ax, label="t (s)", shrink=0.6)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.tight_layout(); fig.savefig(run / "map.png", dpi=110); plt.close(fig)
    (run / "summary.json").write_text(json.dumps(summ, indent=2))
    if (run / "calls.jsonl").exists():                 # the model's reasoning, one line per call, human-readable
        calls = [json.loads(l) for l in (run / "calls.jsonl").open()]; by_id = {c["call"]: c for c in calls}
        with (run / "reasoning.txt").open("w") as f:
            for i, r in enumerate(T):
                c = by_id.get(r.get("call_id")) or (calls[i] if i < len(calls) else {"plan": {}, "usage": {}})
                pl = c["plan"] or {}
                rev = "  [REVERSE]" if r["pred_ego"][2][0] < -0.02 else ""
                if "speed_cmd" in pl:                  # output.format: bracket
                    f.write(f"t={r['t0'] - t0:6.1f}s  lat={r['latency_s']:.1f}s  [{pl['speed_cmd']:+.2f}] [{pl['dir_cmd']:+.2f}] -> {pl['forward']:+.2f} m/s{rev}\n  reasoning: {pl.get('scene', '')}\n")
                elif "turn" in pl:                     # output.mode: command
                    f.write(f"t={r['t0'] - t0:6.1f}s  lat={r['latency_s']:.1f}s  FORWARD={pl['forward']:+.2f}  TURN={pl['turn']:+.2f}{rev}\n  read-out: {pl.get('scene', '')}\n")
                else:
                    f.write(f"t={r['t0'] - t0:6.1f}s  lat={r['latency_s']:.1f}s  v={pl.get('speed_mps', 0):.2f}  exit={pl.get('exit', '?')}{rev}\n"
                            f"  reasoning: {pl.get('reasoning', '')}\n  path(px): {pl.get('path')}  -> ground {c['usage'].get('path_xy')}\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
