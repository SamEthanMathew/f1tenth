# 07 — Experiments, ablations, metrics

Every experiment is a row in a config sweep; nothing is a code branch. Each row records
`meta.json` (teacher id/rev, `PROMPT_VERSION`, cam count, ego-scale, N samples) and the student
config hash. Three seeds per row minimum for anything in the main table; five for the
headline rows.

## Evaluation protocol

### Open-loop (cheap, every run)
- **ADE / FDE** of the predicted 10 waypoints vs. (a) teacher mean trajectory, (b) human
  odometry trajectory. Report both — they can disagree, and which one the student tracks is
  itself informative.
- **minADE over top-k anchors** (k=3): does the student have the right mode among its
  candidates even when argmax is wrong?
- **Maneuver accuracy**, **line-hint accuracy** (training-only heads, but they're still a
  readout of whether `z` learned anything).
- **Latency** (TRT fp16 on the Jetson) and **params** — printed by `06_export.sh`, gating.

### Closed-loop, sim (AutoDRIVE, moderate cost)
- Track: the lab track modelled in AutoDRIVE + one held-out layout the student never trained
  on.
- Scenarios: clean lap ×20; static obstacle at 5 positions ×10 each; moving opponent car ×10
  (End2Race's overtaking protocol is the reference: 2,400 overtake episodes, "safety rate" and
  "overtake completion within 8 s").
- Metrics: **lap time**, **completion rate**, **collisions / km**, **off-track events / km**,
  **overtake success rate**, **safety-block activations / km** (how often the hand-written
  layer had to save the net — a good honesty metric).

### Closed-loop, car (expensive, headline rows only)
- 10 laps per row on the lab track, 5 with a static obstacle.
- Metrics: lap time, **human interventions / lap** (dead-man releases), collisions, safety-block
  activations, mean speed.
- Same checkpoint as sim — no per-domain retuning of the controller (D2).

## Experiment grid

### E1 — Supervision source (RQ1)
| Row | teacher weights | human weight | Expect |
|---|---|---|---|
| E1a human-only BC | 0 | 1.0 | Decent on clean laps, brittle at obstacles. This is the TinyLidarNet/End2Race-style baseline with our trunk. |
| E1b teacher-only | default | 0 | H1: ≥ E1a closed-loop; maybe worse open-loop-vs-human (it's tracking a different target). |
| E1c both (default) | default | 0.1 | H1: best of the three. |
| E1d both, human 1.0 | default | 1.0 | Sweep point; if this ≈ E1c, the regulariser weight doesn't matter much. |

### E2 — Action head (RQ3)
| Row | head | Expect |
|---|---|---|
| E2a regression | `regression` | Fine on clean laps; mode-averages at obstacles → collisions. |
| E2b anchor + offset | `anchor_cls` | Fixes the obvious mode-averaging; less precise. |
| E2c anchored flow, N=1 sample | `anchored_flow`, `teacher.n_samples=1` | Isolates "flow head" from "distribution." |
| E2d anchored flow, N=8 (default) | `anchored_flow` | H3: best overtake success; H3b: N=8 > N=1 mainly on minADE and spread calibration. |
| E2e flow steps 1/2/4/8 | sweep | Expect plateau at 2–4. |
| E2f anchors 4/8/16 | sweep | Expect 8 is enough on one track; 16 if held-out layout differs a lot. |

### E3 — Reasoning distillation (RQ2)
| Row | maneuver/line heads | reasoning cos | latent z | Expect |
|---|---|---|---|---|
| E3a none | off | 0 | off | Pure trajectory distillation. |
| E3b decisions | on | 0 | on | VLM-AD-style. H2a: small gain, mostly at obstacles. |
| E3c decisions + reasoning | on | 0.1 / 0.3 / 1.0 | on | H2b (honest): no gain or slight loss at 10M params. If it *does* help, that's the more interesting result. |
| E3d reasoning target = sentence embedding | on | 0.3 | on | Smoother target; compare to E3c. |
| E3e no latent bottleneck | on | 0 | off | Do the aux heads still help when they attach to `h_T` directly? |

### E4 — Modality (RQ4)
| Row | modalities | Expect |
|---|---|---|
| E4a camera-only | `[camera]` | Same sensors as teacher. Upper-bounded by teacher quality on this domain. |
| E4b lidar-only | `[lidar]` | Can't see what the teacher reasoned about; tests whether the labels alone (geometry) carry it. |
| E4c both (default) | `[camera, lidar]` | H4: beats E4a on collisions/off-track; **may beat the teacher itself** on ADE-vs-human (teacher's own zero-shot error on our domain is the reference line). |
| E4d lidar normalisation: clamp vs sigmoid-pressure | minor | Free. |

### E5 — DAgger (RQ5)
| Row | rounds | source | Expect |
|---|---|---|---|
| E5a 0 (=E1c) | 0 | — | — |
| E5b 1, 2, 3 sim | sim | H5a/b |
| E5c 1, 2 real | car | H5c |
| E5d control: E1c + 2× human laps | — | Is more human data as good as one DAgger round? |

### E6 — Teacher (RQ6) — probe set first, full runs only if cheap
| Row | teacher | ego-scale | SFT | Expect |
|---|---|---|---|---|
| E6a 1.5-10B zero-shot, 1 cam | ×1 | no | Baseline teacher quality on 50-frame probe; possibly bad. |
| E6b + ego ×5 / ×10 | ×5, ×10 | no | Cheap fix; measure ADE-vs-odometry on probe. |
| E6c + action-expert SFT on odometry laps | best of above | yes | Should fix most of it. Then rerun E1c with this teacher. |
| E6d 2-Super on rented H100 | best | no | Optional. Does teacher scale reach the student? |
| E6e teacher itself as the driver (open-loop only) | — | — | The reference line for "student beats teacher" claims. |

## Headline table (what the paper's Table 1 probably is)

Rows: TinyLidarNet-style lidar regression (E4b+E2a), End2Race-style GRU regression (E4b+E2a
with pressure tokens), human-BC ours (E1a), teacher-distilled regression (E2a), **TinyDrive-Flow
(E1c/E2d/E3b/E4c)**, + DAgger×2 (E5). Columns: params, Jetson latency, sim lap time, sim
collisions/km, sim overtake success, car interventions/lap.

## Figures we already know we want

1. Teacher zero-shot vs. odometry on the probe set, per horizon step (where does it start
   hallucinating? E6).
2. Distribution of teacher spread `c` over a lap, overlaid on the track map (where is the
   teacher unsure?).
3. Anchor set visualised in the ego frame, and anchor usage histogram per scenario.
4. Regression vs. flow at an obstacle: predicted waypoints overlaid on the image (the
   mode-averaging picture).
5. DAgger rounds: interventions/lap and `recover` label count per round.
6. Latency breakdown on the Jetson (backbone with/without feature caching).
