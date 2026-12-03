# f1tenth-vlm — Alpamayo-2 → mini-policy distillation on the F1/10th track

**Goal:** stand up an environment + pipeline where a large driving VLM (NVIDIA **Alpamayo-2**)
acts as a *teacher* that auto-labels F1/10th track data, and a small student policy
("mini model") is distilled from those labels so it runs in real time on the car's Jetson.

```
   car / sim                teacher (offline, Riddle 4090s)          student (on-car)
  ┌──────────┐   rosbag    ┌──────────────────────────────┐  labels  ┌──────────────┐
  │ camera   │ ─────────▶  │  Alpamayo-2 VLM              │ ───────▶ │ TinyDrive    │
  │ lidar    │  extract    │  frames → reasoning +        │ distill  │ ~5-15M param │
  │ odom     │  + sync     │  waypoints + maneuver class  │          │ 50+ Hz, TRT  │
  └──────────┘             └──────────────────────────────┘          └──────────────┘
```

Only the student ever runs on the car. The teacher is too big/slow for the loop — it is a
label factory, not a controller.

## Pipeline stages

| # | Stage | Entry point | Output |
|---|-------|-------------|--------|
| 0 | Environment check | `scripts/doctor.sh` | pass/fail report |
| 1 | Collect | drive the car or `f1tenth_gym` | `data/raw/*.mcap` |
| 2 | Extract + sync | `scripts/01_extract.sh` | `data/interim/<session>/` |
| 3 | Teacher labeling | `scripts/02_label.sh` | `data/labels/<session>/*.jsonl` |
| 4 | Pack dataset | `scripts/03_pack.sh` | `data/datasets/<name>/` |
| 5 | Distill student | `scripts/04_train.sh` | `checkpoints/<run>/` |
| 6 | Evaluate | `scripts/05_eval.sh` | `runs/<run>/eval.json` |
| 7 | Export + deploy | `scripts/06_export.sh` | `.onnx` / `.plan` + ROS2 node |

## Layout

```
configs/      YAML for teacher / student / data / deploy  (the knobs live here, not in code)
data/         gitignored. raw → interim → labels → datasets
src/f1tenth_vlm/
  data/       rosbag extraction, time sync, torch Dataset
  teacher/    Alpamayo-2 client, prompt templates, label schema + validation
  student/    TinyDrive backbone + heads, distillation losses
  train/      training loop
  eval/       open-loop metrics + closed-loop sim rollout
  deploy/     ONNX/TensorRT export, ROS2 inference node
ros2_ws/src/  f1tenth_vlm_bringup — launch files, params (colcon workspace)
scripts/      numbered shell entry points, one per pipeline stage
docker/       teacher-side image (CUDA + vLLM/transformers)
docs/         mechanical contracts: data spec, hardware, decisions log
notes/        research design: thesis, teacher choice, student arch, ablations, roadmap
docs/RESEARCH_OVERVIEW.md  one-page summary: direction, what we tried, results, videos (media/)
```

## Quickstart

```bash
cd /usr1/home/semathew/f1tenth
mamba env create -f environment.yml      # creates env `f1tenth`
conda activate f1tenth
pip install -e .
./scripts/doctor.sh
```

## Simulator (AI Maker Space)

The AutoDRIVE RoboRacer simulator is set up on the AI Maker Space server (Riddle) with the
ROS 2 bridge, keyboard teleop, and a Foxglove sensor dashboard, all usable over SSH.
**See [`sim/README.md`](sim/README.md)** for access, `sim/up.sh` / `sim/down.sh`, and the topic list.

## Open decisions (see docs/DECISIONS.md)

1. **Alpamayo-2 weights** — the HF repo id in `configs/teacher/alpamayo2.yaml` is a
   placeholder and must be pinned against the real NVIDIA release before stage 3.
   Local fallback already on disk: `~/hf-cache/hub/models--nvidia--Cosmos-Reason2-2B`
   (the Cosmos-Reason family Alpamayo is built on) — enough to develop the whole
   pipeline end-to-end while access is sorted out.
2. **Sim vs. real first** — `f1tenth_gym` gives cheap closed-loop eval but no photoreal
   camera; the real car gives real images but expensive rollouts. Default plan: real
   images for distillation, sim for closed-loop regression tests.
3. **Student input modality** — camera-only, lidar-only, or both. Config-switchable;
   default camera+lidar since the teacher only sees camera.

## Constraints (Riddle)

Writes stay under `/usr1/home/semathew/` and `/tmp`. No `apt`/`sudo` outside Docker.
`/usr0` is ~96% full — keep HF cache and datasets on `/usr1`. Long jobs go in tmux.
