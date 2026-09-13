"""Figures for a closed-loop teacher drive (sim/nodes/teacher_driver.py log) vs the autopilot session."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/teacher_drive_a"); p.add_argument("--ref", default="data/interim/sim_ftg01"); p.add_argument("--own", default="data/interim/sim_teacher01")
    a = p.parse_args()
    out = Path(a.run)
    rows = [json.loads(l) for l in (out / "log.jsonl").open()]
    T = [r for r in rows if r["ev"] == "teacher"]; S = [r for r in rows if r["ev"] == "state"]; C = [r for r in rows if r["ev"] == "collision"]
    t0 = S[0]["t"]
    ref = pd.read_parquet(Path(a.ref) / "odom.parquet")
    own = pd.read_parquet(Path(a.own) / "odom.parquet")
    st = pd.DataFrame(S); st["tt"] = st.t - t0
    ct = np.array([c["t"] - t0 for c in C])

    # 1) map
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.plot(ref.x, ref.y, ".", color="0.75", ms=2, label="lidar autopilot, 300 s (reference laps)")
    sc = ax.scatter(st.x, st.y, c=st.speed, cmap="plasma", s=10, label="teacher-driven, 150 s (colour = speed)")
    for c in C:
        i = int(np.argmin(np.abs(st.t.values - c["t"]))); ax.plot(st.x[i], st.y[i], "rx", ms=9, mew=2)
    ax.plot([], [], "rx", ms=9, mew=2, label=f"collision ({len(C)})")
    for k, r in enumerate(T[::12]):
        pe = np.array(r["pred_ego"]); c, s = np.cos(r["yaw0"]), np.sin(r["yaw0"])
        wx = r["x0"] + c * pe[:, 0] - s * pe[:, 1]; wy = r["y0"] + s * pe[:, 0] + c * pe[:, 1]
        ax.plot(wx[:20], wy[:20], "-", color="deepskyblue", lw=1.2, alpha=0.9, label="teacher plan (first 2 s)" if k == 0 else None)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left"); fig.colorbar(sc, ax=ax, label="speed (m/s)", shrink=0.6)
    ax.set_title("Closed loop: Alpamayo-1.5 driving the sim car (ego x10, raw frames)"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.tight_layout(); fig.savefig(out / "map.png", dpi=110); plt.close(fig)

    # 2) timeline
    tt = np.array([r["t_recv"] - t0 for r in T]); vp = np.array([r["v_pred_1s"] for r in T])
    fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axs[0].plot(st.tt, st.speed, label="car speed"); axs[0].plot(tt, np.clip(vp, 0, 3), ".", ms=4, label="teacher's implied speed (1 s), clipped 3"); axs[0].plot(st.tt, st.v_t, "--", lw=0.8, label="tracked target"); axs[0].set_ylabel("m/s"); axs[0].legend(fontsize=8)
    axs[1].plot(st.tt, st.steer); axs[1].set_ylabel("steer cmd (+right)"); axs[1].set_ylim(-1.05, 1.05)
    axs[2].plot(st.tt, st.cross_track); axs[2].set_ylabel("dist to plan (m)")
    axs[3].plot(st.tt, st.dmin); axs[3].set_ylabel("nearest wall (m)"); axs[3].set_xlabel("time (s)")
    for ax in axs:
        for c in ct: ax.axvline(c, color="r", alpha=0.25, lw=0.8)
        ax.grid(alpha=0.3)
    axs[0].set_title(f"Teacher closed-loop timeline — red lines = collisions ({len(C)}), teacher calls every ~{np.median(np.diff(tt)):.1f} s")
    fig.tight_layout(); fig.savefig(out / "timeline.png", dpi=110); plt.close(fig)

    # 3) plan vs what happened: 6 snapshots
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    P = st[["t", "x", "y"]].values
    for ax, r in zip(axs.ravel(), T[10::max(1, len(T) // 6)][:6]):
        pe = np.array(r["pred_ego"]); c, s = np.cos(r["yaw0"]), np.sin(r["yaw0"])
        wx = r["x0"] + c * pe[:, 0] - s * pe[:, 1]; wy = r["y0"] + s * pe[:, 0] + c * pe[:, 1]
        m = (P[:, 0] >= r["t0"]) & (P[:, 0] <= r["t0"] + 6.4)
        ax.plot(ref.x, ref.y, ".", color="0.85", ms=1)
        ax.plot(wx, wy, "b-", lw=1.5, label="teacher plan 6.4 s"); ax.plot(wx[:10], wy[:10], "b.", ms=5)
        ax.plot(P[m, 1], P[m, 2], "r-", lw=2, label="what the car did (6.4 s)")
        ax.plot(r["x0"], r["y0"], "k^", ms=9); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlim(r["x0"] - 3, r["x0"] + 3); ax.set_ylim(r["y0"] - 3, r["y0"] + 3)
        ax.set_title(f"t={r['t0']-t0:.0f}s  v={r['speed']:.2f}  CoC: {r['cot'][:38]}…", fontsize=8); ax.legend(fontsize=7)
    fig.suptitle("Teacher plan vs executed motion (pure pursuit on the plan; ego frame at each call)"); fig.tight_layout(); fig.savefig(out / "plans.png", dpi=100); plt.close(fig)

    summary = dict(calls=len(T), collisions=len(C), secs=float(st.tt.iloc[-1]), path_m=float(np.sum(np.hypot(np.diff(st.x), np.diff(st.y)))),
                   speed_mean=float(st.speed.mean()), latency_median=float(np.median([r["latency_s"] for r in T])),
                   v_pred_median=float(np.median(vp)), v_pred_p90=float(np.percentile(vp, 90)), cross_track_median=float(st.cross_track.median()),
                   coc_top=pd.Series([r["cot"] for r in T]).value_counts().head(5).to_dict(),
                   ref_collisions_per_min=6 / 5.0, own_collisions_per_min=len(C) / (st.tt.iloc[-1] / 60))
    (out / "summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
