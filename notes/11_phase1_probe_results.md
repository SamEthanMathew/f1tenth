# 11 — Phase 1 probe results (2026-09-13, sim only)

Full report with figures: https://claude.ai/code/artifact/fd1888f4-cdb1-4778-8289-fb0116381223
Data in `runs/probe_sim_ftg01*/`, `runs/teacher_drive_a/`. Reproduce: appendix of the report.

## Result

Zero-shot Alpamayo-1.5-10B on AutoDRIVE RoboRacer frames (192×108, chase-cam):

| | minADE@1 s | @2 s | @6.4 s |
|---|---|---|---|
| teacher, best config (P0, ego×10, raw) | 0.216 m | 0.443 | 2.18 |
| teacher, **blank grey images** | 0.213 m | 0.450 | 2.14 |
| CTRV extrapolation from 1.6 s odometry | **0.187 m** | **0.346** | **1.62** |

- The trajectory head is ego-history extrapolation on this input. Physics beats it at every
  horizon; blank images score the same as real ones. Prompts (P0/P1/P2) change nothing.
- Closed loop (teacher plans, pure pursuit executes, 0.8 m/s cap): **58 collisions in 150 s**
  vs 6 in 300 s for the lidar autopilot with deliberate wobbles.
- **Positive signal**: with the ego car masked/cropped out of the frame, the CoC text names a
  curve on 33/37 real corners and gets the side right 78% (raw frames: 5/50 even mention it).
  Vision reaches the reasoning head, not the action expert.

## Decisions taken

- R1 confirmed as the dominant risk. Do **not** label with zero-shot trajectories.
- E6c (SFT of the action expert on odometry-labelled laps) promoted from fallback to the
  default path for trajectory labels.
- Ego-scale ×10 stays on. Nav prompt: keep P0 (no text) until something shows a difference.
- CV/CTRV baselines are mandatory rows in every open-loop table, student included.
- Reasoning/decision distillation (E3) proceeds independently of the trajectory head.

## Confounds that vanish on the real car

- Sim `front_camera` is a 192×108 chase cam with the ego car in the bottom 55% of the frame
  (not switchable). Mask: `configs/data/sim_ego_mask.png`; modes `raw|mask|crop|blank` in
  `teacher/alpamayo15.py:preprocess_frames`.
- Teacher expects a 120° front-wide camera; sim and RealSense are narrower.

## Sim facts learned (all encoded in `sim/nodes/ftg_autopilot.py`)

- ~~`steering_command` +1 = **right**. `throttle_command` in [-1,1]; 0.3 ≈ 3 m/s, floor ≈ 0.1.~~
  **Both wrong** (measured 2026-09-19, `12`): +1 = **LEFT**, and throttle is a linear speed
  setpoint ≈ 0.04 per m/s (0.02 → 0.5 m/s). Every closed-loop run below steered inverted.
- Lidar array is reversed vs ROS: index 0 = +135° (left). 1081 beams.
- Commands must be republished faster than the 11 Hz sensor tick or throttle is zeroed.
- Track is a ~4 × 15 m loop, corridor ≈ 1.3 m wide; ~25 m per lap.
- N=4 teacher samples OOM on one 4090 beside the sim; needs `device_map="auto"`.

## Next

1. One real-car lap → rerun `scripts/02b_teacher_probe.sh <session>` on 640×480 frames.
2. If still ≤ CTRV: SFT action expert on FTG-lap odometry futures (recipes repo), rerun.
3. Meanwhile: E1a/E2a student baselines on sim data; masked teacher for decision labels only.

## Addendum (same day): nose camera in the sim — done

The compiled Unity scene (`level0`, Unity 2022.3.52) is editable with UnityPy. The published
sensor is camera `Roboracer/Sensors/Cameras/Preview` at (0, 0.20, −0.175) m in the car frame —
17.5 cm *behind* the origin — rendering to RenderTexture "RoboRacer 1 Camera" 192×108. The LIDAR
object is at (0, 0.146, +0.113). `sim/patch_frontcam.py` copies the sim to
`~/autodrive_sim_frontcam`, moves that camera to (0, 0.16, 0.13) pitched 5° down, sets vFOV 42°
(→ ~69° horizontal at 16:9, i.e. a RealSense D435 colour stream) and the RT to 640×360. Start with
`AUTODRIVE_DIR=~/autodrive_sim_frontcam sim/up.sh`. Cost: topic rate drops 11 → ~7.6 Hz.
Lighting: use the menu's "Scene Light" *off* state (even, dim) + auto-exposure in extraction
(`frames.auto_exposure`); the "on" state is one harsh directional light with blown highlights.
Six spectator views exist (Driver's/Bird's/God's Eye, Dashcam, Rearcam, Trackcam); none is a
forward first-person view and none changes the sensor topic.

### Nose-camera probe (session `sim_fc01`, 300 s, 640×360, HQ + Scene Light, road-metered AE)

| | ADE@1 s | @2 s | @3 s | @6.4 s |
|---|---|---|---|---|
| teacher P0 ego×10, real frames | 0.200 | **0.385** | **0.548** | **1.37** |
| teacher P0 ego×10, blank frames | 0.189 | 0.410 | 0.659 | 1.91 |
| CTRV / CV from odometry | 0.228 / 0.233 | 0.476 / 0.456 | 0.687 / 0.639 | 1.74 / 1.79 |

- **First time the teacher beats physics** (~20% at 2–3 s, 21% at 6.4 s) and **real frames beat
  blank frames** (17% at 3 s, 28% at 6.4 s). Vision reaches the trajectory once the camera is a
  camera. The first ~1 s is still history-dominated (blank ≈ real there).
- Ego×10 remains essential (×1 is worse than physics). Prompt text still irrelevant.
- CoC on the nose cam: "curve" on 37/37 real corners (13 false alarms on the 13 straights — it
  says curve always on this track), side correct 74%.
- Closed loop (`runs/teacher_drive_c/d/e`): still not a driver. 27/min collisions raw; 14/min with
  AE in the driver + 1.0 m lookahead + 0.6 m/s, but then a **stationary-prior deadlock** appears
  (v=0 history → "stay stopped" plan); a creep floor fixed the deadlock and brought collisions back
  to 28/min through the PI throttle overshooting. Root causes: first second of the plan is
  history-driven; 0.7 s latency in a 1.3 m corridor; post-collision history corruption.
  Consistent with D1 — the teacher is a labeller, not a controller. Not worth more tracker tuning.
- Sessions differ in difficulty (CTRV 0.35 vs 0.48 @2 s on ftg01 vs fc01); compare within session only.

Decision update: with the nose camera the zero-shot **trajectories are usable as labels beyond
~1.5 s** and the earlier "do not label with zero-shot trajectories" is relaxed to "label, but
report CV/CTRV and prefer the SFT'd expert if it wins on the probe". E6c stays planned.

### Closed-loop knob sweep (nose camera): slower / faster-query / shorter-horizon

User-requested changes on `sim/nodes/teacher_driver.py` (runs `teacher_drive_f`, session `sim_teacher05`):
`--max-speed 0.4 --max-throttle 0.16 --lookahead 0.6 --period 0.1 --max-gen 64 --exec-horizon 2.0`
(execute only the first 2 s of each 6.4 s plan; cap CoC at 64 tokens).

| run | query rate | latency | speed med/p90 | collisions |
|---|---|---|---|---|
| baseline nose (drive_c) | 1.11 Hz | 0.70 s | 0.86 / 1.96 | 26.7/min |
| slow + fast-query + 2 s horizon (drive_f) | 1.25 Hz | 0.71 s | 0.73 / 1.42 | **20.7/min** |

Findings:
- **Latency is a hard floor ~0.70 s** regardless of `--period` or `--max-gen` (64 vs 256 identical):
  it's the VLM forward + diffusion action decode, not CoC length. So the teacher **cannot be
  queried faster than ~1.3–1.4 Hz** at N=1 on one 4090. "Increase query rate" is capped here.
- Lower speed + shorter executed horizon **reduced collisions ~22%** (26.7 → 20.7/min) — real but
  far from a driver. Shorter lookahead (0.6 m) made pure-pursuit steering thrash rail-to-rail
  (timeline), so the horizon cut helped, the lookahead cut hurt.
- Speed still overshoots the cap (p90 1.4–2 m/s vs 0.4 target): the sim throttle→speed curve is
  steep with a friction floor, and post-collision `v_pred` spikes (up to 9 m/s) feed the PI loop.
- Confirms D1 again: the fix is offline labelling + a real controller (pure pursuit tuned for the
  car, or the student itself), not driving the loop with the VLM. No further tracker tuning planned.

### Slowing the car further (to help the VLM), nose camera

Monotonic: slower car → fewer collisions (the ~0.7 s-latency plan stays valid over less distance).

| target speed | actual speed med/p90 | cross-track | collisions |
|---|---|---|---|
| 0.8 m/s (drive_c) | 0.86 / 1.96 | 0.35 | 26.7/min |
| 0.4 m/s (drive_f) | 0.73 / 1.42 | 0.37 | 20.7/min |
| **0.2 m/s (drive_g)** | **0.58 / 1.30** | 0.33 | **13.5/min** |

At 0.2 m/s the teacher-driven path (`runs/teacher_drive_g/map.png`) tracks the reference laps
around the whole figure-8 for the first time; remaining collisions cluster at the two tight
corners and the bottom pinch. Notes:
- Actual speed (0.58) stays above the 0.2 target: the sim throttle→speed curve is steep with a
  friction floor, so the PI loop overshoots, and post-collision `v_pred` spikes feed it.
- A **hard brake governor made it far worse** (drive_h: 56/min): −throttle *reverses* this sim's
  car, so braking above a cap causes violent forward/back thrash. Overspeed handling is now
  coast-only (throttle→0), never negative. This is the only safe way to cap speed here.
- Infra: with the 640×360 render texture the sim uses ~1950 MB on GPU 1, leaving the teacher at
  the 24 GB edge → intermittent OOM. Fixed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  in `scripts/02c_teacher_server.sh`; `--device` selects the GPU.

Takeaway for the VLM: slowing the car is the single most effective closed-loop lever (halved
collisions), because it hides the latency — but it does not make the VLM a controller. The
open-loop labels are already good (teacher > physics); the closed loop is bounded by latency,
not by how well the VLM "responds".
