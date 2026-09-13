# 10 — Roadmap

Maps onto the pipeline stages in `README.md`. Nothing after phase 1 starts until the probe
set in phase 1 says the teacher is usable (or which fix makes it usable).

## Phase 0 — scaffold alignment (this week)
- [ ] Promote to `docs/DECISIONS.md`:
  - **D6** Teacher = `nvidia/Alpamayo-1.5-10B`, pinned revision. 2-Super is a rented-H100
    ablation only.
  - **D7** Student action head = anchored flow matching; regression and anchor-cls are
    ablations, config-switchable.
  - **D8** Teacher confidence = sample spread, not self-report.
  - **D9** Structured labels (maneuver, line hint) derived geometrically from the teacher
    trajectory; VQA is a cross-check.
  - **Q4 resolved**: closed-loop sim eval is AutoDRIVE (has camera).
- [ ] Config keys (no code yet): `teacher.n_samples`, `teacher.ego_scale`, `teacher.cameras`,
  `model.latent.{enabled,n_queries,dim}`, `model.heads.action: regression|anchor_cls|anchored_flow`,
  `model.heads.n_anchors`, `model.heads.flow_steps`, `model.heads.flow_tau0`,
  `distill.loss_weights.{flow,anchor,line}`, `lidar_encoder.norm: clamp|pressure`.
- [ ] Fill in `docs/HARDWARE.md` — Jetson model decides R7.

## Phase 1 — teacher probe (weeks 1–2)  ← gate
- [ ] Stage 1: record ~3 human laps on the car (or sim if the car isn't ready) with camera,
  lidar, odom. 50-frame probe set with odometry-derived 1.0 s trajectories.
- [ ] `teacher/client.py` v2 against the 1.5 notebooks; 1 camera; N=1; run on the probe set.
- [ ] E6a → E6b (ego ×5, ×10) → decide whether E6c (SFT) is needed. Produce Figure 1.
- [ ] Measure labelling throughput and VRAM; decide N and device_map.

## Phase 2 — data + baselines (weeks 3–4)
- [ ] Stage 1 at scale: 20–30 min driving incl. obstacles. Stage 2 extract/sync. Stage 3 label
  with the phase-1 teacher config. Stage 4 pack with `traj_samples`, `reasoning_embed`,
  derived labels.
- [ ] Student: implement latent bottleneck + three heads behind config; anchors from k-means.
- [ ] Run E1 (supervision source) and E2a/E2b/E2d (heads) open-loop. Sanity-check Figure 4.
- [ ] `06_export.sh` gates on params + TRT latency; measure on the Jetson.

## Phase 3 — closed loop (weeks 5–7)
- [ ] AutoDRIVE track + scenarios + metrics harness (`eval/closed_loop.py`).
- [ ] Run E1/E2/E4 closed-loop in sim. Pick the default config from the results.
- [ ] Car: safety block validated with a dummy policy first, then E1a vs. E1c on the car.
- [ ] E3 (reasoning) sweep, open-loop + sim.

## Phase 4 — DAgger + polish (weeks 8–10)
- [ ] E5: 2 sim rounds, 1–2 real rounds; E5d control.
- [ ] Optional E6d (2-Super on a rented H100) if the E1 gap is positive and we want the scale
  row.
- [ ] Seeds ×3 on everything in the headline table; ×5 on headline rows.
- [ ] Figures 1–6; write-up.

## Definition of done for the paper
Headline table with sim + car closed-loop numbers, E1–E5 ablations with seeds, honest
reporting of E3 and E6 whichever way they go, and a released student checkpoint + labelling
recipe.
