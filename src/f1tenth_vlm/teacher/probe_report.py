"""Aggregate all runs/probe_<session>*/ into one comparison with physics baselines.

Baselines from the 1.6 s ego history alone (no images, no model):
  CV   constant velocity (last 0.2 s)          CTRV constant turn-rate + speed (last 0.5 s)
Outputs runs/probe_<session>_report/{error_vs_horizon.png, ade_box.png, corner_scatter.png, coc_terms.png, table.md, summary.json}
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from f1tenth_vlm.teacher.probe import load_session, pick_t0s, sample_at, DT, N_FUT


def baselines(s: dict) -> dict[str, np.ndarray]:
    h = s["hist_ego"]; yaw = s["hist_yaw"] - s["hist_yaw"][-1]
    v = np.linalg.norm(h[-1, :2] - h[-3, :2]) / (2 * DT)
    t = (np.arange(N_FUT) + 1) * DT
    cv = np.stack([v * t, np.zeros_like(t), np.zeros_like(t)], -1)
    w = (yaw[-1] - yaw[-6]) / (5 * DT)
    v5 = np.linalg.norm(h[-1, :2] - h[-6, :2]) / (5 * DT)
    th = w * t
    if abs(w) < 1e-3:
        ctrv = np.stack([v5 * t, np.zeros_like(t), np.zeros_like(t)], -1)
    else:
        ctrv = np.stack([v5 / w * np.sin(th), v5 / w * (1 - np.cos(th)), np.zeros_like(t)], -1)
    return {"CV": cv[None], "CTRV": ctrv[None]}


def err_curve(pred, gt):
    return np.linalg.norm(pred[:, :, :2] - gt[None, :, :2], axis=-1).min(0)      # (64,)


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(); p.add_argument("--session", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--k", type=int, default=50)
    a = p.parse_args()
    runs = sorted(Path("runs").glob(f"probe_{a.session}*"))
    runs = [r for r in runs if (r / "results.jsonl").exists()]
    out = Path("runs") / f"probe_{a.session}_report"; out.mkdir(exist_ok=True)

    interim = Path("data/interim") / a.session
    sync, od = load_session(interim)
    samples = {int(i): sample_at(sync, od, interim, i) for i in pick_t0s(sync, od, a.k, a.seed)}
    curv = {i: abs(np.arctan2(s["gt"][19, 1], s["gt"][19, 0])) for i, s in samples.items()}   # heading of the 2 s point = "how much corner"

    series: dict[str, dict[int, np.ndarray]] = {}   # label -> i0 -> err(64)
    cots: dict[str, list[str]] = {}
    for r in runs:
        mode = json.loads((r / "meta.json").read_text()).get("frame_mode", "raw") if (r / "meta.json").exists() else r.name.split("_")[-1] if r.name.count("_") > 2 else "raw"
        npz = np.load(r / "preds.npz")
        for line in (r / "results.jsonl").open():
            row = json.loads(line)
            lab = f"{row['config']}/{mode}"
            key = row["key"]
            series.setdefault(lab, {})[row["i0"]] = err_curve(npz[f"pred|{key}"], npz[f"gt|{key}"])
            cots.setdefault(lab, []).extend(row["cot"])
    for name in ("CV", "CTRV"):
        series[name] = {i: err_curve(baselines(s)[name], s["gt"]) for i, s in samples.items()}

    labels = sorted(series, key=lambda l: (l in ("CV", "CTRV"), l))
    h = (np.arange(N_FUT) + 1) * DT
    table = []
    for lab in labels:
        E = np.stack(list(series[lab].values()))
        table.append(dict(config=lab, n=len(E), ade_1s=float(np.median(E[:, :10].mean(1))), ade_2s=float(np.median(E[:, :20].mean(1))),
                          ade_3s=float(np.median(E[:, :30].mean(1))), ade_6s=float(np.median(E.mean(1))), fde_2s=float(np.median(E[:, 19]))))

    # 1) error vs horizon
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for lab in labels:
        E = np.stack(list(series[lab].values()))
        ls = "--" if lab in ("CV", "CTRV") else "-"; lw = 2.2 if lab in ("CV", "CTRV") else 1.4
        ax.plot(h, np.median(E, 0), ls, lw=lw, label=lab)
    ax.set_xlabel("horizon (s)"); ax.set_ylabel("median displacement error vs odometry (m)"); ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"Teacher probe on {a.session}: error vs horizon (K={len(samples)} instants)"); ax.set_xlim(0, 6.4)
    fig.tight_layout(); fig.savefig(out / "error_vs_horizon.png", dpi=110); plt.close(fig)

    # 2) box plots at 1 s / 2 s / 3 s
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (hn, hh) in zip(axs, (("1 s", 10), ("2 s", 20), ("3 s", 30))):
        data = [np.stack(list(series[l].values()))[:, :hh].mean(1) for l in labels]
        ax.boxplot(data, tick_labels=labels, showfliers=False); ax.tick_params(axis="x", rotation=60, labelsize=8); ax.grid(alpha=0.3)
        ax.set_ylabel(f"minADE@{hn} (m)"); ax.set_title(f"ADE@{hn}")
    fig.tight_layout(); fig.savefig(out / "ade_box.png", dpi=110); plt.close(fig)

    # 3) corner scatter: teacher (best raw config, and blank) vs CTRV per instant, coloured by corner-ness
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    pick = [l for l in labels if l.startswith("P0x10/")]
    for ax, hh, hn in zip(axs, (20, 40), ("2 s", "4 s")):
        ctrv = np.array([series["CTRV"][i][:hh].mean() for i in samples])
        for lab, mk in zip(pick, "osd^v"):
            te = np.array([series[lab][i][:hh].mean() for i in samples])
            sc = ax.scatter(ctrv, te, c=[np.degrees(curv[i]) for i in samples], cmap="viridis", marker=mk, s=45, label=lab, edgecolor="k", lw=0.3)
        m = max(ctrv.max(), 1) * 1.05; ax.plot([0, m], [0, m], "k--", lw=0.8); ax.set_xlim(0, m); ax.set_ylim(0, m)
        ax.set_xlabel(f"CTRV extrapolation ADE@{hn} (m)"); ax.set_ylabel(f"teacher ADE@{hn} (m)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.set_title(f"Per-instant: below the diagonal = teacher beats physics (@{hn})")
    fig.colorbar(sc, ax=axs, label="|heading change over 2 s| (deg)  — corner-ness"); fig.savefig(out / "corner_scatter.png", dpi=110); plt.close(fig)

    # 4) CoC vocabulary per mode
    terms = {}
    for lab, cs in cots.items():
        c = Counter()
        for t in cs:
            for w in ("lead vehicle", "lane", "keep", "slow", "stop", "turn left", "turn right", "curve", "wall", "obstacle", "clear", "accelerate", "speed"):
                if w in t.lower():
                    c[w] += 1
        terms[lab] = {w: c[w] / max(len(cs), 1) for w in c}
    fig, ax = plt.subplots(figsize=(12, 5))
    words = sorted({w for d in terms.values() for w in d}); x = np.arange(len(words)); n = len(terms); wdt = 0.8 / max(n, 1)
    for k, (lab, d) in enumerate(sorted(terms.items())):
        ax.bar(x + k * wdt, [d.get(w, 0) for w in words], wdt, label=lab)
    ax.set_xticks(x + 0.4); ax.set_xticklabels(words, rotation=45, ha="right"); ax.set_ylabel("fraction of CoC traces mentioning"); ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.3, axis="y")
    ax.set_title("What the teacher says it sees"); fig.tight_layout(); fig.savefig(out / "coc_terms.png", dpi=110); plt.close(fig)

    md = ["| config | n | ADE@1s | ADE@2s | ADE@3s | ADE@6.4s | FDE@2s |", "|---|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['config']} | {r['n']} | {r['ade_1s']:.3f} | {r['ade_2s']:.3f} | {r['ade_3s']:.3f} | {r['ade_6s']:.3f} | {r['fde_2s']:.3f} |")
    (out / "table.md").write_text("\n".join(md)); (out / "summary.json").write_text(json.dumps(dict(table=table, coc_terms=terms), indent=2))
    print("\n".join(md)); print("wrote", out)


if __name__ == "__main__":
    main()
