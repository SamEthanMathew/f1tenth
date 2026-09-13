# 02 — Teacher: which Alpamayo, and how we use it

## The family, as actually released (checked 2026-09-13)

| Model | Params | Backbone | Action expert | Min VRAM | Notes |
|---|---|---|---|---|---|
| **Alpamayo2-Super** (`nvidia/Alpamayo2-Super`) | 34B (32B VLM + 2.3B) | Cosmos 3 Super Reasoner | diffusion, 10 steps | ~72 GB bf16 (72,115 MiB peak on H100, bs 1) | 6 cams × 4 frames; traj 0.1–6.4 s @ 10 Hz (64 wp); also VQA / 2D grounding / auto-labelling. Released 2026-08-05. |
| **Alpamayo-1.5-10B** (`nvidia/Alpamayo-1.5-10B`) | 10.5B (8.2B + 2.3B) | Cosmos-Reason2 ← Qwen3-VL-8B-Instruct | diffusion / flow matching | **24 GB** single-sample; ~40 GB for 16 sampled trajs; ~60 GB with CFG | 4 cams default (front-wide, front-tele, cross-L, cross-R), 0.4 s history @ 10 Hz; variable camera count supported (`inference_cam_num.ipynb`, accuracy "may degrade with fewer"); nav conditioning; VQA. |
| Alpamayo-R1-10B / Alpamayo-1-10B | 10B | Cosmos-Reason | flow matching | 24 GB | The Alpamayo-R1 paper (arXiv 2511.00088). Superseded by 1.5. |

License for all: OpenMDW-1.1 weights, Apache-2.0 code. Recipes repo (`NVlabs/alpamayo-recipes`)
has SFT (HF Trainer + DeepSpeed) for 1 and 1.5, RL post-training (Cosmos-RL, GRPO) for 1 and
1.5, and quantization (FP8, NVFP4+FP8) for 1.5. No LoRA recipe is documented; SFT is full.

## Decision: **Alpamayo-1.5-10B is the teacher**

- Riddle has 2× RTX 4090 (24 GB each). 2-Super cannot run here at all. 1.5-10B hits the 24 GB
  minimum exactly for single-sample inference; multi-sample needs both GPUs
  (`device_map="auto"`) or FP8 via the quant recipe.
- NVIDIA's own positioning: 1.x Nano is "for cloud-based development and model distillation."
- It has everything we need from the teacher: reasoning text, a sampling action expert, VQA for
  structured labels, SFT recipe for the scale-transfer fallback.
- `configs/teacher/alpamayo2.yaml` must be repointed: `repo_id: nvidia/Alpamayo-1.5-10B`, pin
  `revision`. Keep Cosmos-Reason2-2B as the dev fallback for exercising the pipeline. Bump
  `PROMPT_VERSION` when we switch — it is a different dataset.
- **Optional ablation (E6 in `07`)**: rent one H100 for a single offline labelling pass with
  2-Super. Labelling ~50k frames at ~1 label/s is hours, not days. This gives a
  "does teacher scale matter for the student" row for essentially rental cost. Not on the
  critical path.

## What the teacher emits and what we keep

From the Alpamayo-R1 paper and the 1.5 model card:

- **Trajectory**: 64 waypoints at 10 Hz, 6.4 s horizon, (x, y, z, rotation) in the ego frame.
  During training the trajectory is tokenised as 64 × (acceleration, curvature) = 128 discrete
  tokens; at inference the action expert does flow-matching Euler integration (δt = 0.1, so
  10 steps) conditioned on the KV cache of `[image, egomotion, Reason]`.
- **Reasoning**: variable-length Chain-of-Causation text. In the training data each clip has
  ≤1 longitudinal decision (e.g. "set speed tracking", "lead obstacle following") and ≤1 lateral
  decision (e.g. "lane change", "yield") plus open-set "critical components", composed into a
  natural-language trace over a 2 s history window.
- **API** (1.5 repo): `sample_trajectories_from_data_with_vlm_rollout` (reasoning → action
  expert → trajectories) and `generate_text` (VQA). Exact input dict keys: read the notebooks
  (`inference.ipynb`, `inference_cam_num.ipynb`, `inference_nav.ipynb`, `inference_vqa.ipynb`)
  before writing `teacher/client.py` v2.

**Horizon truncation.** 6.4 s at 3 m/s is ~19 m — multiple corners of an indoor track. The
teacher will extrapolate through walls past ~1.5 s. We keep only the first **10 waypoints
(1.0 s)**, matching `configs/data/track_default.yaml:horizon`. Log the full 64 anyway for
analysis of *where* it starts to go wrong (that's an RQ6 figure).

**Per-frame outputs we store** (extends `teacher/schema.py:TeacherLabel`):

| Field | Source | Notes |
|---|---|---|
| `traj_samples` (N, 10, 2) | action expert, N samples | N = 8 default (fits 2×4090); 16 if FP8 |
| `traj_mean`, `traj_spread` | derived | spread = mean per-waypoint std across samples; **replaces self-reported `confidence`** |
| `reasoning` (str) | VLM rollout | kept verbatim |
| `reasoning_embed` (d,) | mean-pooled last-layer hidden state over the reasoning tokens | for `reasoning_embed_cos`; d ≈ 4096 for Qwen3-VL-8B, store fp16 |
| `maneuver`, `racing_line_hint` | **derived geometrically from `traj_mean`** first; VQA (`generate_text`) as a second opinion | Derived is more reliable than asking a VLM to pick from an enum. Log disagreement rate. |
| `full_traj` (64, 3) | action expert | analysis only, not a training target |

`confidence` in the schema stays as a field but is now populated from `traj_spread`
(monotone map, e.g. `exp(-spread/σ0)`), not from the VLM's JSON.

## Inputs we give it

- Camera: we have one forward RealSense. Run with camera count = 1 via the variable-camera
  path. Expect degradation vs. the 4-cam default; quantify it on the 50-frame probe set (see
  `08`). If the cross-cameras matter a lot, a second cheap wide camera on the car is a
  hardware change worth considering, but not for v1.
- Ego-motion history: 4 poses at 10 Hz (0.4 s) from `/odom`, as 3D translation + 3×3 rotation.
- Text: navigation/prompt conditioning exists (`inference_nav.ipynb`). Use it to inject the
  F1TENTH context ("1/10-scale car, indoor track, walls, no lane markings, race — take the
  racing line"). This is the `prompts.py` surface; it stays versioned.

## Scale transfer (RQ6) — the biggest risk, and the plan

The teacher was trained on ~80k hours of full-size road footage with cameras ~1.5 m up. Ours is
~15 cm up, indoor, no lanes. Four mitigations, in order of cost; test each on the same
50-frame probe set with odometry-derived ground truth before labelling anything at scale:

1. **Prompt only.** Nav/context text as above. Free.
2. **Ego-motion rescaling.** The image carries weak absolute-scale cues; the ego-motion history
   carries strong ones. Feed translations ×10 (speeds ×10) so the egomotion prior sees
   "full-size" dynamics, divide output trajectories by 10. Free; may be surprisingly effective
   or may confuse the visual/egomotion consistency. Try ×5 and ×10.
3. **Sim rendering at recognisable scale.** Render the AutoDRIVE track with a camera at 1.5 m
   virtual height to see whether it's the viewpoint or the environment that breaks it.
   Diagnostic, not a pipeline step.
4. **SFT of the action expert on odometry-labelled human laps.** The recipes repo has full
   SFT. Labels are free: the future odometry *is* a trajectory. Freeze the VLM backbone, tune
   the action expert (and optionally the vision projector) for a few hundred steps on a few
   thousand frames. Reasoning text for those frames can come from the un-tuned teacher or a
   GPT-class labeller as Alpamayo's own CoC pipeline did.

   Reviewer objection to pre-empt: "you fine-tuned the teacher on human laps, so the teacher
   *is* human BC with extra steps." Answer, and it must be backed by E1/E5 in `07`: the
   tuned teacher still (a) generalises to states outside the demo set via pretraining,
   (b) gives a distribution, (c) labels DAgger states no human drove, (d) gives reasoning.
   If E1 shows teacher-supervised ≈ human-only, that's a reportable negative result.

## Compute plan for labelling

- One 4090, single-sample: ~1 label/s expected (unverified; measure). 50k frames ≈ 14 h.
  Label at stride so that ~1 label per 0.1–0.2 s of driving (we don't need every frame).
- Two 4090s with `device_map`: N=8 samples per frame; budget ~2× the time.
- Always in tmux, checkpoint the JSONL every 500 frames, `meta.json` records repo id,
  revision, `PROMPT_VERSION`, camera count, ego-motion scale factor, N samples.
