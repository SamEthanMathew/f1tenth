# 12 — Camera-only general VLM as the closed-loop driver (Qwen3.8-27B)

Question (2026-09-19): instead of Alpamayo (which needs ego-motion history and, on our frames,
mostly extrapolated it — `11`), can the largest general VLM that fits Riddle drive the sim car
from the front camera *alone*, proposing plans and executing them, without collisions?

**Answer: yes, at ~0.2 m/s.** Two consecutive collision-free 195 s runs, one a full lap
(`runs/vlm_drive_w`, 37 m, `map.png`), after fixing three things that had nothing to do with
the model. Everything below is reproducible with `scripts/00b_vlm_env.sh`, `02d_vlm_server.sh`,
`02e_vlm_drive.sh`; knobs in `configs/teacher/qwen38_camera.yaml`; prompt `d0.11` in
`teacher/prompts.py`.

## Model

`Qwen/Qwen3.8-27B-FP8` @ `017b9c7a` (Aug 2026; dense 27B, natively multimodal, Apache-2.0).
Largest open VLM that runs here: 27B FP8 ≈ 28 GB split over both 4090s with vLLM 0.29
(`+cu129` wheel — the default wheel is CUDA 13 and the 575 driver can't load it), TP=2,
`max_num_seqs 4` (the Gated-DeltaNet state cache is sized per sequence: 256 default = 6 GB
OOM), FlashInfer sampler off (JIT needs ninja/nvcc). ~18 GB per GPU with the sim alongside.
Bigger candidates (Qwen3.5-122B-A10B, GLM-4.6V-106B) don't fit at 4-bit. Thinking mode is
30 s/frame — off. n-gram speculative decoding breaks `json_schema` output (pads whitespace
to `max_tokens`) — off. Latency ≈ 2.4 s/call (~90 output tokens at ~40 tok/s), which sets
the whole design: every plan is anchored at its image time and arrives 2.4 s later.

## Input: raw frame + a floor map made from it (still camera-only)

Perspective alone was not enough. Offline on recorded corner frames the model named the bend
direction correctly 6/10 times; steer-angle and aim-point prompts (`d0.1`–`d0.6`) all
mode-collapsed ("straight, wall ~1.5 m away", `[320,214],[320,190],…`). The camera is 0.16 m
off the floor and the barriers render black on their shadow side, so metric reasoning from
perspective is genuinely hard.

What worked: give the model, next to the raw frame, a **bird's-eye free-floor map** computed
from the same frame (flat-floor inverse perspective with the calibrated camera, 1 px = 1 cm,
0.5 m grid, car at the bottom). Floor is classified by colour (lit floor: V > 60, S < 85;
floor in deep shadow: V 12–60 and bluish hue 140–200 — the barriers are brown, hue ≈ 28, or
black), column-scanned from the image bottom so anything above the first wall is occluded,
then **eroded by 0.24 m** so white = positions the car's centre may occupy. The model draws
its line as 3–6 map points and picks a speed; the adapter projects the points to metres,
snaps any point on black to the nearest white within 0.25 m (else cuts the path), re-centres
points within 0.15 m of a run edge, rolls a bicycle model along the polyline (pure pursuit,
lookahead ≤ length/2) and hands the driver the usual (64, 3) trajectory that **stops at the
end of the known-free floor**. On the map the model reads corners 8/10, and the drawn lines
follow the corridor. It also emits `exit: left|right` when nose-in to a wall; the adapter
then issues a 0.35 m reverse with full lock toward that side.

Camera calibration matters: the patch's nominal 0.16 m / 5° put walls 2× too far. Fitted
against lidar on `sim_fc01` (wall-base row vs. range, 8 % median error): horizon row ≈ 97,
i.e. 0.25 m / 9.4° in the flat-floor model. `bev.*` and `camera.*` in the config.

## What actually caused the collisions (in order of impact)

1. **Steering sign.** `steering_command +1 = LEFT` in this sim (measured with
   `sim/nodes/probe_steer_sign.py` and confirmed on camera). `11` and `ftg_autopilot.py`
   say RIGHT (the old probe drove at throttle 0.2 ≈ 5 m/s for 3 s and read the yaw after
   the car had already hit a wall); the Alpamayo driver steered inverted in every run in `11` — pure pursuit
   pushed the car *away* from the path, which is the "rail-to-rail thrash" reported there.
   Fixing this took the camera-only driver from 10–13 to 2 collisions/min.
2. **Throttle model.** `throttle_command` is a linear speed setpoint, ≈ 0.04 per m/s
   (0.02 → 0.5 m/s, 0.11 → 2.75 m/s, settles in ~0.5 s), not "0.3 ≈ 3 m/s with a floor at
   0.1". The old PI sat below the true floor, then a 0.12 "kick" launched the car at 1.7 m/s.
   Feedforward `thr = 0.04·v` (`--thr-per-mps`) gives a rock-steady 0.5 m/s.
3. **Pure-pursuit end singularity.** When the goal is the last path point and closer than
   the lookahead, `2·ly/ld²` explodes (steer ramped 0.1 → 1.0 with 5 cm cross-track).
   The driver now extends the path along its end tangent for the goal only.
4. Sim reset only fires on a False→True edge and is sometimes ignored; the driver pulses and
   verifies the pose jump. Collision events are counted only as increases after the driver
   takes control (the sim's counter carries over and is zeroed by reset).

## Results (all runs 195 s from the start line, `configs/teacher/qwen38_camera.yaml`)

| run | change | collisions | path | note |
|---|---|---|---|---|
| a–c | steer angles, PI throttle | 14–23/min | | speed lurching 0→2 m/s |
| e–g | scale-cue prompts | 9–13/min | | model direction right, magnitude wrong |
| h–k | aim point / polyline in perspective, floor map | 10–13/min | | mode collapse; horizon bug |
| n | calibrated map, stop-at-end | 10.6/min | | steering ramps into walls |
| **o** | **steering sign fixed** | 2.1/min | 24 m | first clean corner |
| p | earlier reverse trigger | 0.4/min | 29 m | hairpin oscillation |
| t | hue-aware dark floor | 5.4/min | 45 m | fast but scraping walls |
| u | 0.18 m clearance | 2.1/min | 34 m | |
| v | 0.24 m clearance | 1.5/min | 43 m | first full lap |
| **w** | **re-centre near edges** | **0** | **37 m** | **full lap, 0.18 m/s median** |
| **x** | same | **0** | 34 m | ¾ lap (slow S-bend) |

Latency 2.4 s median throughout; ~80 plans per run; 0–2 reverse manoeuvres per clean run.

## Where the "driving" happens — be honest about it in the paper

The VLM chooses the line (which branch of white, how far), the speed and the exit side;
it does not do the metric work. The floor map, snapping, re-centring, speed cap
(`v ≤ 0.15·path length`, so a plan outlasts two latency cycles) and stop-at-end are
hand-written and are what make a 2.4 s-latency planner survivable in a 1.3 m corridor.
Ablations worth running: (a) map only, no raw frame; (b) raw frame only (`d0.6`, 13/min);
(c) replace the VLM with "centre of the widest white run" — if that drives as well, the
VLM's contribution is the exit decision and the speed, not the line.

## Next

- Speed. `plan.max_speed` 0.5 and `speed_per_m` 0.15 are the levers; the straights already
  run at 0.43. The hairpins are latency-bound: 2.4 s × v must stay ≪ the free path.
  Cut latency first: shorter `plan` text, integer path points, `max_tokens` ~100.
- Real car: `camera.*` from the RealSense calibration, `bev.floor_*` from real floor/wall
  colours (the hue rule is sim-specific), and the same driver on `/odom`.
- Use these runs as teacher labels? Not yet — the clean runs are slow and centred, not a
  racing line. Their value is the `exit` decisions and the plans at corners.
