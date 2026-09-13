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

- `steering_command` +1 = **right**. `throttle_command` in [-1,1]; 0.3 ≈ 3 m/s, floor ≈ 0.1.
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
