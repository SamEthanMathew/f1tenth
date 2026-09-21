# f1tenth-vlm — working notes for agents

**What this is:** Alpamayo-2 (large driving VLM) labels F1/10th track data offline; a small
student, TinyDrive, is distilled from those labels and is the only thing that runs on the car.

## Rules

- Knobs live in `configs/*.yaml`, never hardcoded in `src/`. Add a config key before adding a flag.
- One shell entry point per pipeline stage in `scripts/`, numbered. Keep them thin.
- `data/`, `checkpoints/`, `runs/` are gitignored. Never commit bags, frames, or weights.
- Changing `src/f1tenth_vlm/teacher/prompts.py` changes the dataset — bump `PROMPT_VERSION`
  and re-label rather than mixing label generations in one dataset.
- The safety block in `deploy/ros_node.py` is hand-written, not learned. Don't "simplify" it away.
- Anything that might run long (labeling, training) goes in tmux.

## Host constraints (Riddle, shared lab server)

- Writes only under `/usr1/home/semathew/` and `/tmp`. `/usr0` is ~96% full — keep
  `HF_HOME=/usr1/home/semathew/hf-cache`.
- No `apt`/`sudo` outside Docker. GPU 1 is the default; check `nvidia-smi` before claiming one.
- No reboots.

## Status

Scaffold only. Implemented: configs, schema, prompts, teacher client, student model, losses,
train loop, ONNX export. Stubbed (`NotImplementedError`): bag extraction, dataset packing,
closed-loop sim eval, on-car TensorRT inference. Stage 1 (record a lap) unblocks the rest.
AutoDRIVE RoboRacer sim is installed and runnable headless via `sim/up.sh` (see `sim/README.md`).
Camera-only general-VLM driver (Qwen3.8-27B via vLLM, `configs/teacher/qwen38_camera.yaml`,
`scripts/00b`/`02d`/`02e`) drives a collision-free lap in the sim at ~0.2 m/s — `notes/12`.
Direct-command variant (`configs/teacher/qwen38_cmd.yaml`: the model answers FORWARD/TURN, nothing
snapped, wide 960x360 build `~/autodrive_sim_wide`) does 1.6–1.85 laps per 195 s at 0.3–1 collision/min — `notes/13`. The `[speed] [direction] [reasoning]`
format + memory variant (`output.format: bracket`) is 4–10x worse; `notes/13` addendum says why.
Sim facts that bit us: `steering_command +1 = LEFT`; throttle is a speed setpoint ≈ 0.04 per m/s.
Research design (why, not how) lives in `notes/` — read `notes/README.md` before changing
architecture, losses, or the teacher.
