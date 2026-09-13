"""Teacher probe (notes/10_roadmap.md phase 1): does Alpamayo-1.5 drive sensibly on our frames?

For K sampled instants t0 from an extracted session, run a grid of {nav_text, ego_scale, n_samples}
configs and score the predicted trajectory against the odometry future. Writes:

  runs/<name>/results.jsonl      one row per (config, t0): ADE@1s/2s/6.4s, FDE@1s, heading err, latency, CoC
  runs/<name>/preds.npz          all predictions + GT for re-plotting
  runs/<name>/overlay_*.png      image strip + BEV for a handful of t0s per config
  runs/<name>/summary.png        ADE vs horizon per config, ADE@1s box plot
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from f1tenth_vlm.teacher.alpamayo15 import Alpamayo15Teacher, N_FRAMES, N_HIST, preprocess_frames, load_mask

DT = 0.1
N_FUT = 64

NAV = {
    "P0": None,
    "P1": "Follow the race track. Stay between the walls and take the fastest racing line.",
    "P2": ("Follow the race track. Stay between the walls and take the fastest racing line. "
           "This is a 1/10-scale car on an indoor track; the camera is mounted low; there are no lanes or traffic."),
}


def load_session(interim: Path):
    import pandas as pd
    sync = pd.read_parquet(interim / "sync.parquet")
    od = pd.read_parquet(interim / "odom.parquet")
    t = od.t_ns.values / 1e9
    yaw = np.unwrap(od.yaw.values)
    return sync, dict(t=t, x=od.x.values, y=od.y.values, yaw=yaw, speed=od.speed.values)


def poses_at(od: dict, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.interp(ts, od["t"], od["x"]); y = np.interp(ts, od["t"], od["y"]); yaw = np.interp(ts, od["t"], od["yaw"])
    return np.stack([x, y, np.zeros_like(x)], -1), yaw


def to_ego(xyz: np.ndarray, yaw: np.ndarray, xyz0: np.ndarray, yaw0: float) -> np.ndarray:
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    d = xyz - xyz0
    return np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]], -1)


def pick_t0s(sync, od, k: int, seed: int, min_speed: float = 0.3):
    t_img = sync.t_ns.values / 1e9
    sp = np.interp(t_img, od["t"], od["speed"])
    ok = (sp > min_speed) & (t_img > od["t"][0] + (N_HIST + 1) * DT) & (t_img < od["t"][-1] - (N_FUT + 1) * DT)
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=min(k, len(idx)), replace=False))


def sample_at(sync, od, interim: Path, i0: int):
    import cv2
    t_img = sync.t_ns.values / 1e9
    t0 = t_img[i0]
    frames = []
    for k in range(N_FRAMES):
        tk = t0 - (N_FRAMES - 1 - k) * DT
        j = int(np.argmin(np.abs(t_img - tk)))
        frames.append(cv2.imread(str(interim / sync.frame_path.values[j]))[..., ::-1])
    frames = np.stack(frames)
    hist_xyz, hist_yaw = poses_at(od, t0 + (np.arange(N_HIST) - (N_HIST - 1)) * DT)
    fut_xyz, fut_yaw = poses_at(od, t0 + (np.arange(N_FUT) + 1) * DT)
    gt = to_ego(fut_xyz, fut_yaw, hist_xyz[-1], hist_yaw[-1])
    hist_ego = to_ego(hist_xyz, hist_yaw, hist_xyz[-1], hist_yaw[-1])
    return dict(t0=t0, i0=int(i0), frames=frames, hist_xyz=hist_xyz, hist_yaw=hist_yaw, gt=gt, hist_ego=hist_ego,
                speed=float(np.interp(t0, od["t"], od["speed"])))


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred (n,64,3) gt (64,3). minADE over samples at several horizons, in metres."""
    e = np.linalg.norm(pred[:, :, :2] - gt[None, :, :2], axis=-1)      # (n,64)
    out = {}
    for name, h in (("1s", 10), ("2s", 20), ("6.4s", 64)):
        out[f"ade_{name}"] = float(e[:, :h].mean(1).min())
        out[f"ade_{name}_mean"] = float(e[:, :h].mean())
    out["fde_1s"] = float(e[:, 9].min())
    # heading of the first 0.5 s of pred vs GT
    hp = np.arctan2(pred[:, 4, 1], pred[:, 4, 0]); hg = np.arctan2(gt[4, 1], gt[4, 0])
    out["heading_err_0.5s"] = float(np.abs(np.arctan2(np.sin(hp - hg), np.cos(hp - hg))).min())
    out["spread_1s"] = float(pred[:, :10, :2].std(0).mean()) if len(pred) > 1 else 0.0
    return out


def overlay(path: Path, s: dict, pred: np.ndarray, cot: str, title: str):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 5))
    ax = fig.add_subplot(1, 2, 1); ax.imshow(np.concatenate(list(s["frames"]), 1)); ax.set_axis_off()
    ax.set_title(f"{title}   t0={s['t0']:.1f}s  v={s['speed']:.2f} m/s   (4 frames, oldest→newest)", fontsize=9, loc="left")
    ax = fig.add_subplot(1, 2, 2)
    ax.plot(s["hist_ego"][:, 1] * -1, s["hist_ego"][:, 0], "-", color="0.5", lw=2, label="history 1.6 s")
    ax.plot(-s["gt"][:, 1], s["gt"][:, 0], "g-", lw=2, label="odometry future 6.4 s")
    ax.plot(-s["gt"][:10, 1], s["gt"][:10, 0], "g.", ms=8)
    for k, p in enumerate(pred):
        ax.plot(-p[:, 1], p[:, 0], "b-", alpha=0.6, lw=1.5, label="teacher" if k == 0 else None)
        ax.plot(-p[:10, 1], p[:10, 0], "b.", ms=6, alpha=0.6)
    ax.plot(0, 0, "k^", ms=10); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("left ←  y (m)  → right"); ax.set_ylabel("x forward (m)"); ax.legend(loc="lower right")
    lim = max(3.0, np.abs(s["gt"][:, :2]).max() + 0.5, np.abs(pred[:, :, :2]).max() + 0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-1, lim)
    fig.text(0.01, 0.01, "CoC: " + cot[:300], fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(path, dpi=90); plt.close(fig)


def summary_plot(path: Path, rows: list[dict], preds: dict, gts: dict):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfgs = sorted({r["config"] for r in rows})
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for c in cfgs:
        ks = [r["key"] for r in rows if r["config"] == c]
        err = np.stack([np.linalg.norm(preds[k][:, :, :2] - gts[k][None, :, :2], axis=-1).min(0) for k in ks])  # (K,64) min over samples
        h = (np.arange(64) + 1) * DT
        axs[0].plot(h, np.median(err, 0), label=c)
        axs[0].fill_between(h, np.percentile(err, 25, 0), np.percentile(err, 75, 0), alpha=0.12)
    axs[0].set_xlabel("horizon (s)"); axs[0].set_ylabel("displacement error vs odometry (m), median ± IQR"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
    axs[0].axvline(1.0, color="k", ls="--", lw=0.8); axs[0].set_title("Error vs horizon")
    data = [[r["ade_1s"] for r in rows if r["config"] == c] for c in cfgs]
    axs[1].boxplot(data, tick_labels=cfgs); axs[1].set_ylabel("minADE@1s (m)"); axs[1].tick_params(axis="x", rotation=45); axs[1].grid(alpha=0.3)
    axs[1].axhline(0.3, color="g", ls="--", lw=0.8); axs[1].axhline(0.8, color="r", ls="--", lw=0.8); axs[1].set_title("ADE@1s per config (gate: 0.3 go / 0.8 no-go)")
    data = [[np.degrees(r["heading_err_0.5s"]) for r in rows if r["config"] == c] for c in cfgs]
    axs[2].boxplot(data, tick_labels=cfgs); axs[2].set_ylabel("heading error @0.5 s (deg)"); axs[2].tick_params(axis="x", rotation=45); axs[2].grid(alpha=0.3); axs[2].set_title("Heading error")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--revision", default=None)
    p.add_argument("--configs", default="P0x1,P1x1,P2x1,P0x5,P0x10,P1x10,P1x1n4",
                   help="comma list of <prompt>x<ego_scale>[n<samples>]")
    p.add_argument("--n-overlays", type=int, default=8)
    p.add_argument("--frame-mode", default="raw", choices=["raw", "mask", "crop", "blank"])
    p.add_argument("--mask", default="configs/data/sim_ego_mask.png")
    a = p.parse_args()

    interim = Path("data/interim") / a.session
    out = Path("runs") / (a.name or f"probe_{a.session}")
    out.mkdir(parents=True, exist_ok=True)
    sync, od = load_session(interim)
    t0s = pick_t0s(sync, od, a.k, a.seed)
    samples = [sample_at(sync, od, interim, i) for i in t0s]
    mask = load_mask(a.mask) if a.frame_mode in ("mask", "crop") else None
    for s in samples:
        s["frames"] = preprocess_frames(s["frames"], a.frame_mode, mask)
    print(f"{len(samples)} instants from {a.session}; speeds {np.mean([s['speed'] for s in samples]):.2f} m/s mean")

    configs = []
    for c in a.configs.split(","):
        pr, rest = c.split("x"); n = 1
        if "n" in rest:
            rest, n = rest.split("n"); n = int(n)
        configs.append(dict(name=c, prompt=pr, nav=NAV[pr], ego_scale=float(rest), n=n))

    t = Alpamayo15Teacher(revision=a.revision, device=a.device); t.load()
    rows, preds, gts = [], {}, {}
    overlay_idx = set(np.linspace(0, len(samples) - 1, a.n_overlays).astype(int).tolist())
    for cfg in configs:
        t_cfg = time.time()
        for si, s in enumerate(samples):
            b = t.build_batch(s["frames"], s["hist_xyz"], s["hist_yaw"], nav_text=cfg["nav"], ego_scale=cfg["ego_scale"])
            r = t.predict(b, n_samples=cfg["n"], ego_scale=cfg["ego_scale"], seed=a.seed)
            key = f"{cfg['name']}|{s['i0']}"
            preds[key], gts[key] = r.pred_xyz, s["gt"]
            row = dict(key=key, config=cfg["name"], prompt=cfg["prompt"], ego_scale=cfg["ego_scale"], n=cfg["n"],
                       i0=s["i0"], t0=s["t0"], speed=s["speed"], latency_s=r.latency_s, peak_mem_gb=r.peak_mem_gb,
                       cot=r.cot, **score(r.pred_xyz, s["gt"]))
            rows.append(row)
            if si in overlay_idx:
                overlay(out / f"overlay_{cfg['name']}_{s['i0']:06d}.png", s, r.pred_xyz, r.cot[0], cfg["name"])
        sub = [r for r in rows if r["config"] == cfg["name"]]
        print(f"{cfg['name']:8s} ADE@1s median {np.median([r['ade_1s'] for r in sub]):.3f} m  "
              f"ADE@2s {np.median([r['ade_2s'] for r in sub]):.3f}  heading {np.degrees(np.median([r['heading_err_0.5s'] for r in sub])):.1f} deg  "
              f"lat {np.mean([r['latency_s'] for r in sub]):.2f} s  ({time.time()-t_cfg:.0f} s)", flush=True)
        with (out / "results.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        np.savez_compressed(out / "preds.npz", **{f"pred|{k}": v for k, v in preds.items()}, **{f"gt|{k}": v for k, v in gts.items()})
    summary_plot(out / "summary.png", rows, preds, gts)
    (out / "meta.json").write_text(json.dumps(dict(session=a.session, k=len(samples), seed=a.seed, configs=configs,
                                                   repo="nvidia/Alpamayo-1.5-10B", revision=a.revision, frame_mode=a.frame_mode), indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
