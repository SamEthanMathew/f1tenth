# F1TENTH × Driving VLMs: research overview

*Status as of 2026-12-03 · Repo: `SamEthanMathew/f1tenth` · Design notes in `notes/`, one per topic.*

> **One line:** use a large driving vision-language model as an **offline teacher** to label
> F1TENTH track data, then distil those labels into a **small student network (TinyDrive, ≤15M
> params, 50 Hz)**. Only the student runs on the car.

![VLM driving a collision-free lap from the camera alone](../media/gifs/path_mode_clean_lap.gif)

---

## 1. Research direction

**The question.** Can a foundation-model driver produce better training data for a small, fast
robot-car policy than a human or a hand-tuned planner, and if so, which part of its output
matters?

**Why it's open.** Three bodies of work each cover part of this, and none combines them:

| Community | What they do | What's missing |
|---|---|---|
| VLM/VLA → planner distillation (VLM-AD, DiMA, Senna-2, …) | Distil big VLMs into 50–500M-param planners | Full-scale road data, open-loop or CARLA only, no hardware, students too big for a Jetson |
| F1TENTH end-to-end BC (TinyLidarNet, End2Race) | Tiny students driving real cars | Lidar only, cloning a human or rule-based expert, no foundation model |
| Driving VLAs (Alpamayo, EMMA, …) | Reasoning + trajectory output | Never tested at 1/10 scale with a camera 15 cm off the floor, never used as a teacher for a different robot |

**The gap we target:** a ≤15M-param, 50 Hz, camera+lidar student distilled from an open 10B
reasoning VLA across a large scale gap, tested closed-loop on real hardware.

**Research questions**

- **RQ1:** Does VLA supervision beat plain human behaviour cloning at the same student size and data?
- **RQ2:** Which part of the teacher's output helps: the trajectory *distribution*, discrete *decisions* (turn left or right, which racing line), or the *reasoning* embedding?
- **RQ3:** Does a multimodal anchored flow-matching action head beat L1 regression in closed loop?
- **RQ4:** The student also gets lidar, which the teacher never sees. Can it beat its camera-only teacher?
- **RQ5:** The teacher can label any frame, so DAgger needs no human. How many rounds does it take?
- **RQ6:** How badly does a road-trained VLA degrade at 1/10 scale, and which cheap fixes recover it?

**Core design decisions**

- **D1:** The teacher runs offline and the student runs online. A 10B model can't close a 50 Hz loop on a Jetson.
- **D2:** The distillation target is ego-frame waypoints, not raw steering. Pure pursuit does the last step.
- **D3:** Human demos regularise the loss (weight 0.1). They are not the target.
- **D4:** The student sees lidar and the teacher doesn't. This asymmetry is intentional.
- **Safety:** the on-car safety block is hand-written, not learned.

## 2. Pipeline

```
record laps ─▶ extract/sync frames ─▶ TEACHER labels (offline, big GPU) ─▶ pack dataset
     ▲                                                                       │
     │                                                                       ▼
 car / sim ◀── ONNX/TensorRT export ◀── STUDENT: TinyDrive-Flow (≤15M) ◀── distil
     └─────────────── offline DAgger: teacher labels the student's own rollouts ──┘
```

**Built:** configs, label schema, prompts, teacher clients (Alpamayo-1.5 and the Qwen3.8 VLM driver),
student model, losses, training loop, ONNX export, and a headless AutoDRIVE RoboRacer sim on the lab server.
**Stubbed:** bag extraction at scale, dataset packing, the closed-loop eval harness, and on-car TensorRT inference.

---

## 3. What we've done so far (chronological)

### Sep 11: Infrastructure
- Scaffolded the repo with pipeline stages `scripts/00…06`, all knobs in `configs/*.yaml`.
- Brought up the **AutoDRIVE RoboRacer simulator** headless on the shared GPU server: tmux
  orchestration, ROS 2 bridge, Foxglove, and noVNC so the sim window can be watched over the LAN.
- Added a lidar follow-the-gap (FTG) autopilot as a baseline driver and data source.

### Sep 13: Phase-1 gate: does the Alpamayo-1.5-10B teacher transfer to 1/10 scale?
- **Open-loop probe** (50 instants, 3 prompts, 4 frame modes: raw, mask, crop, blank).
- **Negative result on the stock sim camera:** the teacher's trajectories were **pure ego-history
  extrapolation**. A constant-turn-rate physics baseline (CTRV) beat it, and **blank grey images scored the same as real ones**.
- **Fix:** we patched the compiled Unity scene (UnityPy) to add a **nose-mounted 640×360 front
  camera** with auto-exposure metered on the road.
- **Positive result with the nose camera:** this was the first time the teacher **beat physics** (about 20% lower error at 2–3 s and
  21% at 6.4 s), and real frames beat blank frames. The reasoning text names the curve on 37/37 real corners.
- **Closed loop with the teacher as the driver:** not a driver. Latency has a hard floor of about 0.7 s. Slowing the car
  is the biggest lever (26.7 → 13.5 collisions/min at 0.2 m/s). Conclusion: the teacher is a
  **labeller, not a controller**, which confirms D1.

| | ADE@2 s | @3 s | @6.4 s |
|---|---|---|---|
| Teacher, real nose-cam frames | **0.385 m** | **0.548** | **1.37** |
| Teacher, blank frames | 0.410 | 0.659 | 1.91 |
| CTRV physics baseline | 0.476 | 0.687 | 1.74 |

![Error vs horizon](../media/figures/alpamayo_probe_error_vs_horizon.png)

### Sep 19–20: Can a general VLM drive from the camera alone? (Qwen3.8-27B, "path mode")
- Served **Qwen3.8-27B-FP8 via vLLM** across both 4090s (tensor parallel = 2). It's the largest open VLM that fits on the server.
- Perspective alone failed: the model collapsed to the same answer every time and named the bend direction correctly only 6/10 times.
- **What worked:** next to the raw frame, we send a **bird's-eye free-floor map** computed from that same frame
  (calibrated inverse perspective, floor classified by colour, eroded by the car's width). The model
  draws its line on the map, and an adapter snaps the line to free floor, re-centres it, and stops it at the end of known floor.
- **The biggest fixes were sim conventions, not the model:** the steering sign was inverted in all earlier
  runs (+1 is LEFT), and throttle is a speed setpoint (about 0.04 per m/s). Fixing the steering sign alone took collisions from 10–13/min down to 2/min.
- **Result: collision-free full laps** at ~0.2 m/s, across 4 camera views (41–46 m per 195 s run).
- Cut latency from 3.0 s to 1.7 s with prompt caching, integer path points, and 2 requests in flight.

### Sep 21: "Direct-command mode": no snapping, the model answers FORWARD/TURN
- Wide 960×360 camera (114° horizontal FOV), a lap-time goal in the prompt, and a 4-line answer
  (`CLEAR / BEND / FORWARD / TURN`) under a regex constraint. Nothing corrects the model's answer any more.
- **Twice the distance at a third of the latency:** 1.6–2 laps per 195 s (60–75 m), 0.9 s per call,
  0.3–1 collision/min (best run: 1 collision).
- Seven things broke along the way, each found with a run: a black notch in the map, a held steer
  angle vs. a heading change, the perspective view overriding the map, the model copying its previous answer,
  prose answers, reverse geometry, and the launch kick.
- **Memory and output-format ablations:**
  - The `[speed] [direction] [reasoning]` format was **4–10× worse** (12–35 collisions). Numbers emitted
    before the reasoning can't use it, quoted memory gets copied verbatim, and the model chooses 0 (stop) over −1 (reverse).
  - Memory as counts only ≈ no memory. "Reaction" memory made the car faster but not safer.
  - Side finding: the model misreads *distance* on the map more often than *direction*.

| Mode | Collisions / 195 s | Distance | Latency | Corrections |
|---|---|---|---|---|
| Alpamayo teacher, pure pursuit, 0.2 m/s | 13.5/min | most of a lap | 0.7 s | — |
| Qwen path mode (snapped) | **0** | 37–46 m (1 lap) | 2.4–3.0 s | snap, re-centre, stop-at-end |
| Qwen direct FORWARD/TURN | **1–2** | **60–75 m (~2 laps)** | **0.9 s** | none |
| Qwen bracket format + memory | 12–35 | 59–107 m | 1.4–1.8 s | none |

---

## 4. Videos

All videos are in `media/videos/` (H.264, 1280 px, ~real time). Each frame is a composite:
the sim view, the nose camera (the only input the model gets), the floor map with the model's line, its
reasoning text, and the track trace.

| # | File | What it shows |
|---|---|---|
| 1 | `01_path_mode_clean_lap_gods_eye.mp4` | **Headline.** Qwen3.8-27B, camera only, collision-free lap (45.6 m, 0 collisions), overhead view |
| 2 | `02_path_mode_clean_lap_drivers_eye.mp4` | Same configuration, chase-cam view (44.9 m, 0 collisions) |
| 3 | `03_direct_cmd_best_gods_eye.mp4` | Direct FORWARD/TURN mode, no corrections: ~1.6 laps, 1 collision (`cmd_e`) |
| 4 | `04_direct_cmd_2laps_drivers_eye.mp4` | Direct mode, ~2 laps (74.6 m, 2 collisions) (`cmd_f`) |
| 5 | `05_bracket_format_fast_but_crashes.mp4` | Failure case: the bracket format drives fast (107 m) but hits corners (17 collisions) (`cmd_j`) |
| 6 | `06_alpamayo_teacher_closed_loop_0p2mps.mp4` | Alpamayo-1.5 teacher driving through pure pursuit at 0.2 m/s: why it's a labeller, not a driver |
| 7 | `07_alpamayo_openloop_probe_nosecam.mp4` | Open-loop probe: teacher trajectories vs. ground truth on nose-camera frames |
| 8 | `08_lidar_ftg_autopilot_baseline.mp4` | Lidar follow-the-gap autopilot baseline / data source |

![Direct-command mode, driver's-eye view](../media/gifs/direct_cmd_drivers_eye.gif)

![Alpamayo teacher in closed loop](../media/gifs/alpamayo_closed_loop.gif)

**Track traces** (purple = driven path, red × = collision):

![Path-mode clean lap](../media/figures/vlm_lap_gods_eye_map.png)

---

## 5. What we've learned

1. **Driving VLAs don't transfer to 1/10 scale out of the box.** On a chase cam, Alpamayo's trajectory head ignores the image entirely.
   With a proper nose camera, vision does reach the trajectories, and the teacher beats physics beyond about 1.5 s.
2. **The reasoning head sees more than the action head.** Corner calls were right even when the trajectories weren't.
3. **Big VLMs are labellers, not controllers.** At 0.7–3 s latency in a 1.3 m corridor, only slow speeds survive.
   This is the case for distilling into a fast student (D1).
4. **Geometry has to be handed to the model.** A general VLM reads a bird's-eye floor map far better than perspective
   (8/10 vs. 6/10 corners) but still misreads distances.
5. **Prompt and output format matter as much as the model:** reasoning before numbers, no quoted
   memory (the model copies it), and a regex-constrained answer.
6. **Check sim conventions first.** An inverted steering sign silently invalidated a week of closed-loop runs.

## 6. Next steps

- **Get real data (Stage 1):** record laps on the physical car (camera + lidar + odometry), then rerun the teacher probe on real 640×480 frames.
- **Fine-tune Alpamayo's action expert** on odometry-labelled laps (E6c) if zero-shot labels stay at or below the physics baseline.
- **Direct-command driver:** keep stop-at-end-of-floor as a *safety rule*, ask for the bend earlier at hairpin entries, and pass the measured free distance to the model.
- **Run the ablation:** compare the VLM against "drive to the centre of the widest free floor" to isolate what the VLM itself contributes.
- **Student training:** pack labelled data → TinyDrive-Flow → experiments E1 (supervision source) and E2 (action head), open loop, then closed loop in sim.
- **Offline DAgger** rounds in sim, then on the car. Headline table with sim and car closed-loop numbers.

## 7. Where things are

| What | Where |
|---|---|
| Research design (why) | `notes/01…13`, starting with `notes/README.md` |
| Decisions | `docs/DECISIONS.md` |
| Knobs | `configs/` (`teacher/qwen38_camera.yaml`, `teacher/qwen38_cmd.yaml`, …) |
| Pipeline entry points | `scripts/00…06`, `02d/02e/02f` for the VLM driver and videos |
| Sim | `sim/` (`sim/up.sh`, `sim/README.md`) |
| Videos and figures | `media/` |
