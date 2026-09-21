# 13 — No snapping: the VLM answers FORWARD / TURN directly (Qwen3.8-27B, prompt c0.x)

Question (2026-09-21): `12` was collision-free only because the adapter snapped the model's map
points onto floor, re-centred them and capped speed by path length (39/80 and 41/80 of the last
run's calls were corrected). Can a *better prompt* — wider camera, an explicit lap-time goal, the
latency stated, a direct `FORWARD: <m/s> / TURN: <-1..1>` answer — drive without any of that?

**Answer: almost.** Same model, no path, no snapping, no re-centring: 1.6–1.85 laps in 191 s
(60–68 m vs. 37 m for the clean run in `12`) at 0.9 s/call instead of 2.4 s, with 1–3 collisions
per run (best: `cmd_e`, 1 collision, 0.3/min) — see the run table. Everything is in `configs/teacher/qwen38_cmd.yaml`
(`output.mode: command`), prompt `c0.6` in `teacher/prompts.py`, videos in `runs/cmd_c`,
`runs/cmd_d`, `runs/cmd_e` (`video_gods_eye.mp4`).

## What changed vs. `12`

| | `qwen38_camera.yaml` (`12`) | `qwen38_cmd.yaml` (this note) |
|---|---|---|
| camera | 640x360, 92° h-FOV | 960x360, **114° h-FOV** (same 60° v-FOV, so the lidar-fitted `camera.*` still hold; sim build `~/autodrive_sim_wide`) |
| answer | JSON: reasoning + 3–5 map points + speed + exit | 4 lines: `CLEAR: <m> / BEND: left|right|none / FORWARD: <m/s> / TURN: <-1..1>` under a vLLM regex (`generate.constrain`) |
| adapter | snap, re-centre, speed ≤ 0.22·length, stop at end of floor | **none**: `arc_traj` — turn at curvature TURN·max until the heading has changed by TURN·45°, then straight; FORWARD < 0 = back up 0.35 m at full lock toward TURN |
| goal text | "drive fast and cleanly" | "your goal is LAP TIME … command reaches the wheels ~2.5 s after this image and is held ~1.5 s" |
| max speed | 0.7 | 1.0 |
| output tokens | ~90 (2.4 s) | ~25 (**0.8–0.9 s**) |

The floor map is still sent (`input.send_bev`), because `12` showed perspective alone
mode-collapses; the model just isn't allowed to have its answer corrected any more.

## What it took to get there (each was a run)

1. **The map had a black notch in front of the car** (0.33–0.5 m, both sides of the centre
   column). Cause: the median/opening denoise ran with outside-the-view = 0, so the cells on the
   view's edge lost the vote and the 0.24 m clearance erosion grew them. Harmless in `12` (the
   path prompt never looked there); fatal here — "CLEAR 0.5 → nose-in → reverse" on every
   straight (`cmd_a`, 44 reverses in 60 s). Fixed in `FloorMap.render` (denoise `free | ~ok`).
2. **"Small correction" ≠ held steer.** With TURN as a constant steering command, the model's
   `-0.30 to stay centred` on the first straight was a 30°+ heading swing into the wall
   (`cmd_b`, collision at 3.5 s). TURN now means a *heading change* (1.0 = 45°, 0.3 = 13°) and
   the car runs straight afterwards; a hairpin takes several 1.0s, which the ~1 s cadence allows.
3. **The perspective view overrides the map.** With the car 22 cm off the floor a wall 3 m
   away fills the upper half of the image; the model called an all-white map "CLEAR 0.5",
   reversed straight and backed into the wall behind it (`cmd_b`, 22 s). Asked free-form, it
   also described the dark-grey outside-the-view wedges beside the car as "a black V directly
   in front". Two fixes: outside-the-view is now **blue**, and the prompt says CLEAR / nose-in
   are read off the map, and that white reaching the 1 m line anywhere means drive, not reverse.
4. **Anchoring on "your previous command".** Offline, 3/8 corner frames copied the previous
   answer's bend side (1/8 without it). `output.prev_context: false`.
5. **Prose answers.** ~1 in 10 calls came back as "Based on the floor map, …" and was lost.
   `structured_outputs: {regex: DRIVE_CMD_REGEX}` — the JSON schema did this job in `12`.
6. Reversing at TURN 0.5 swung the nose 20° per 0.35 m manoeuvre; hairpins took 5–10 of them
   (`cmd_c`: 47 reverse calls). A reverse now always uses full lock toward TURN's side (`cmd_d`).
7. **Driver launch.** `teacher_driver.py`'s 0.5 s "kick" published throttle 0.12 — a ~3 m/s
   setpoint under the measured throttle model — so the car met its first plan at 2.4 m/s and hit
   the wall at 2–3 s in `cmd_b`/`cmd_d`. Now `thr_per_mps x max_speed` (`cmd_e`).

## Runs (195 s from the start line, wide build)

| run | change | collisions | path | median v | reverse calls | note |
|---|---|---|---|---|---|---|
| `12` w/x | path mode, snapped | 0 | 37 m | 0.18 | 0–2 | 1 lap, for reference |
| cmd_a | c0.3, notch in map | 2 | — | — | 44/60 s | reversed on the straights; aborted analysis |
| cmd_b | notch fixed, held steer | 7 (2.2/min) | 68.5 m | 0.30 | 14 | ~1.85 laps; hit on straight 1 and backing up |
| cmd_c | heading-change TURN, blue wedges, map-first rule | **3 (0.9/min)** | 68.5 m | 0.30 | 47 | ~1.85 laps; `video_gods_eye.mp4` |
| cmd_d | full-lock reverse | 3 (0.9/min) | 64.3 m | 0.30 | 59 | `video_gods_eye.mp4` |
| cmd_e | driver kick fixed (0.12 throttle was a 3 m/s launch) | **1 (0.3/min)** | 59.7 m | 0.30 | 62 | ~1.6 laps; `video_gods_eye.mp4` |
| cmd_f | same config, driver's-eye capture | 2 (0.6/min) | 74.6 m | 0.30 | — | ~2 laps; `video_drivers_eye.mp4` |

Latency 0.8–0.9 s median throughout (~205 calls per run).

## Reading

- Twice the distance at a third of the latency, but not clean. The collisions that remain are
  of one kind: the car arrives *nose-in* at a hairpin because it turned late, and getting out
  of a nose-in with no rear sensing means blind reversing. In `12` the plan stopped at the end
  of known floor, which is what kept it out of that state; here nothing stops the car except
  the model's own FORWARD.
- The model's FORWARD is conservative: median 0.30 (= `min_speed`), p90 0.55, 1.0 only on the
  long straights. The "drive faster" instruction moves the straights, not the corners.
- What still does metric work for the model: the floor map itself (colour → free floor,
  calibrated inverse perspective) and the arc rollout. The map-only ablation (`input.send_frame:
  false`) reads the *same* all-white map as nose-in — the perspective frame is what stops the
  hallucination, not the map alone.

## Next

- Stop-at-end-of-floor as a *safety* rule (like `deploy/ros_node.py`), not a plan correction:
  cap FORWARD so the arc ends inside the white region. That is the one crutch worth keeping.
- The hairpin entry: ask for BEND at 2 m as well as at the end of CLEAR, so 1.0 comes a
  command earlier.
- Speed: the straights already hit 1.0; raise `min_speed` to 0.4 only after the hairpins are
  clean.
- Real car: `camera.*` from the RealSense calibration, `bev.lut` from real floor/wall colours;
  the command prompt has nothing sim-specific in it except the numbers.

## Addendum (2026-09-21, later): `[speed] [direction] [reasoning]` format + memory

Asked for: (a) memory of the last 10–15 frames, because the car went forward/back at the same wall
for a while; (b) the answer as `[speed -1..1] [direction -1..1] [reasoning]` with 0 = stop, −1 =
full reverse, direction −1 = LEFT / +1 = RIGHT. Both are in `qwen38_cmd.yaml` (`output.format:
bracket`, `history.*`), prompt `b0.x` (`prompts.build_drive_bracket`). What the runs said:

| run | prompt | memory | collisions | path | median v | note |
|---|---|---|---|---|---|---|
| cmd_e/f | c0.6 lines | none | 1–2 | 60–75 m | 0.30 | reference (above) |
| cmd_g | b0.1 numbers first | 12 verbatim | **35** | 105 m | 0.30 (p90 1.16) | copied `[-0.50]` into every answer; 1.8 s/call |
| cmd_h | b0.2 | summary + last 3 verbatim | 21 | 78 m | 0.30 | still copies the quoted lines |
| cmd_i | b0.3 | counts only | 17 | 82 m | 0.30 | "nose-in; backing up" written *after* `[+0.30]` |
| cmd_j | b0.4 reasoning first | counts only | 17 | **107 m** | **0.55** | fast (~2.9 laps); hits corners at 0.8 m/s: rates speed by how far white reaches, not where it bends |
| cmd_k | b0.6 read-out in reasoning | counts only | 16 | 64 m | 0.29 | `[0.00]` ×38, `[-1.00]` ×0 |
| cmd_l | b0.7 "stop is never right" | counts only | 12 | 59 m | 0.29 | `[0.00]` ×52, `[-1.00]` ×0 |

Findings, in order of size:

1. **Memory as text is the only affordable kind** (12 frames ≈ 4k vision tokens, over the
   context, ~5× latency), and *verbatim* memory anchors this model hard: with its own last
   commands quoted it repeats them (cmd_g/h), the same effect as `prev_context` in c0.x, only
   worse. Counts + mean speed (`history.verbatim: 0`) don't anchor, and the stuck line ("averaged
   0.05 m/s — that is stuck") is the intended signal. Whether it helps is unmeasured: every
   bracket run had bigger problems on top of it.
2. **Field order matters more than the fields.** Numbers before reasoning (b0.1–b0.3) means the
   reasoning cannot influence the numbers — the model wrote "nose-in; backing up" after having
   emitted `[+0.30]`. Reasoning first (`output.reasoning_first`) fixed the contradiction and
   doubled the speed, but then the free-text reasoning lacked the `CLEAR/BEND` read-out that
   c0.2 introduced precisely because free text mode-collapsed; putting the read-out back inside
   the bracket (b0.6) restored corner reading (8/8 offline).
3. **The model won't go negative.** With speed on a −1..1 scale it chooses `[0.00]` (stop) at a
   wall, 38–52 times a run, and never `[-1.00]` — whereas as `FORWARD: -0.35 m/s` it reversed
   50–60 times a run. A stopped car at a wall stays there (driver creep is 0), and creeping
   forward from "clear 0.0 m" is what most of cmd_k/l's collisions are.
4. **Sign convention.** −1 = LEFT is against the model's prior; one offline slip ("bends left"
   → `[+0.50]`) went away after restating "left is negative" next to both the field and the
   read-out. Internally everything stays +left; `parse_bracket` flips.

**Recommendation:** drive with `output.format: lines` (c0.6) — 1–3 collisions vs 12–35. If the
bracket contract is required downstream, use `reasoning_first: true` + `history.verbatim: 0` and
expect the stop-instead-of-reverse behaviour until the reverse is triggered by something other
than the model's speed sign (e.g. the adapter turns a `[0.00]` at "clear ≤ 0.5 m" into a reverse
— a rule, not a plan correction). Videos for every run: `runs/cmd_g..l/video_drivers_eye.mp4`.

**Is this a VLA?** No. The model emits text; `vlm_camera.py` parses it and rolls it out as a
6.4 s trajectory anchored at the image time; `teacher_driver.py` tracks that with pure pursuit at
30 Hz and publishes `throttle_command` / `steering_command`. The learned part chooses; a
hand-written loop actuates. A "direct" mode (publish the parsed speed/steer as-is, no tracker)
would still be parsed text, and would lose the latency compensation the anchored rollout gives.

## Addendum 2: memory ablation on the lines format (`history.mode`), 2026-09-21

Same c0.6 prompt, one 195 s run each, driver's-eye videos in `runs/mem_*`. "Stuck" = episodes
of ≥ 6 s with < 0.3 m net progress. `outcome` = for each of the last three commands, whether the
free floor straight ahead on the adapter's own map grew/shrank/stayed after the command landed
and the car's speed then (camera-only; commands worded, not quoted — quoting them makes the
model copy them).

| memory | collisions | path | stuck | reverses | FORWARD=1.0 | repeat | latency |
|---|---|---|---|---|---|---|---|
| none (control; cmd_e/f were 1/2 col, 60–75 m) | 2 | 66 m | 82 s / 9 | 54 | 7 | 46 % | 0.93 s |
| counts (n, fwd/back, mean speed, "stuck" flag) | 2 | 72 m | 56 s / 7 | 50 | 5 | 36 % | 0.99 s |
| outcome (reaction) | 6 | 72 m | 69 s / 8 | 58 | 21 | 34 % | 1.40 s |
| outcome with `free_ahead` bug (always 0.0 → "stuck" every call) | 8 | 64 m | 125 s / 14 | 137 | 14 | 36 % | 1.39 s |

- Counts-only memory is within run-to-run noise of no memory on collisions, and modestly better
  on stuck time and answer repetition. It's the config default now (`history.mode: counts`).
- Reaction memory did not reduce stuck time and tripled FORWARD = 1.0 (21 vs 5–7): "floor ahead
  grew" after a command reads as encouragement, and the extra ~150 un-cached tokens cost 0.4 s
  per call. The stuck loop it was meant to break is not what it broke.
- Side finding worth more than the ablation: the model's `CLEAR` read-out and the map's measured
  free distance straight ahead often disagree (map 3.5 m / model 1.5; map 1.8–2.7 m / model 0.0
  → reverse). The model misreads distance on the map more than it misreads direction. Handing
  it the measured number ("the map shows 1.8 m free straight ahead") is the obvious next test —
  it is the same camera-only quantity it is asked to read, not a plan correction.
- Chain-of-thought vs memory: the in-call read-out (CLEAR/BEND before the numbers) is what
  measurably helps; memory of past answers is few-shot conditioning on stale images and at best
  neutral, at worst (verbatim) a copy machine.
