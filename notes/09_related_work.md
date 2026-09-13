# 09 — Related work (annotated)

Grouped by what we take from each. Checked 2026-09-13; re-verify arXiv IDs before citing.

## Driving VLAs (the teacher)

- **Alpamayo-R1** — Bridging Reasoning and Action Prediction for Generalizable Autonomous
  Driving in the Long Tail. arXiv 2511.00088. https://arxiv.org/abs/2511.00088
  *Take*: the architecture we mirror. VLM (Cosmos-Reason) emits Chain-of-Causation text; a
  flow-matching action expert conditioned on the KV cache of `[image, egomotion, Reason]`
  produces 64 wp @ 10 Hz. Trajectory tokenised as 64×(accel, curvature) during SFT. RL
  post-training with reasoning-quality + reasoning-action-consistency + trajectory rewards
  (+45% reasoning quality, +37% consistency). Up to 12% planning improvement on hard cases
  vs. trajectory-only. Backbone scaling 0.5B→7B helps monotonically — relevant to R5.
- **Alpamayo-1.5-10B** model card / repo. https://huggingface.co/nvidia/Alpamayo-1.5-10B ·
  https://github.com/NVlabs/alpamayo1.5 · recipes https://github.com/NVlabs/alpamayo-recipes
  *Take*: our teacher. 24 GB minimum, variable camera count, nav conditioning, VQA, SFT/RL/quant
  recipes.
- **Alpamayo 2 Super** (34B). https://huggingface.co/nvidia/Alpamayo2-Super ·
  https://github.com/NVlabs/alpamayo2 · https://nvidianews.nvidia.com/news/nvidia-alpamayo-2-super-robotaxis
  *Take*: the "teacher scale" ablation if we rent an H100. 72 GB bf16, 10 diffusion steps,
  6 cams, explicitly supports auto-labelling as a task.
- **EMMA** (Waymo), **OpenEMMA**, **LightEMMA** — VLM emits trajectories as text. *Take*: the
  evidence that text-emitted numerical trajectories are the weak point; justifies using the
  action expert rather than JSON prompting.
- **CarLLaVA** (arXiv 2406.10165), **SimLingo** — camera-only VLM driving in CARLA.
  *Take*: closed-loop evaluation conventions for VLM drivers.

## VLM → E2E-planner distillation (the method family)

- **VLM-AD** — End-to-End Autonomous Driving through Vision-Language Model Supervision.
  arXiv 2412.14446. https://arxiv.org/abs/2412.14446
  *Take*: VLM as offline annotator; unstructured reasoning + structured action labels as
  training-only auxiliary heads; no VLM at inference. Improves planning and collision on
  nuScenes and closed-loop route completion. This is E3b.
- **DiMA** — Distilling Multi-modal Large Language Models for Autonomous Driving. CVPR 2025.
  https://openaccess.thecvf.com/content/CVPR2025/html/Hegde_Distilling_Multi-modal_Large_Language_Models_for_Autonomous_Driving_CVPR_2025_paper.html
  *Take*: latent-space distillation via surrogate tasks; BEAM tokens as the student's
  structured latent that the MLLM also consumes; MLLM discarded at inference. Our latent
  bottleneck `z` is a 1000× smaller version of this idea.
- **Senna-2** — Aligning VLM and End-to-End Driving Policy for Consistent Decision Making and
  Planning. arXiv 2603.11219. https://arxiv.org/pdf/2603.11219
  *Take*: three-level alignment (meta-actions, intermediate features, trajectories); the
  "consistency" framing between VLM decision and policy output. Direct ancestor of E3c.
- **DSDrive** — Distilling LLM for Lightweight E2E AD with Unified Reasoning and Planning.
  arXiv 2505.05360. https://arxiv.org/abs/2505.05360
  *Take*: "waypoint-driven dual-head coordination" — reasoning and planning heads tied through
  waypoints. Closest in spirit to a small student, but still an LLM-based student.
- **Risk Semantic Distillation (RSD)** — arXiv 2511.14499. https://arxiv.org/pdf/2511.14499
  *Take*: distil VLM risk estimates into BEV attention maps (RiskHead), Bench2Drive. Future
  work for our obstacle scenarios.
- **Hydra-MDP / Hydra-MDP++** — arXiv 2406.06978 / 2503.12820.
  https://arxiv.org/abs/2406.06978 · https://arxiv.org/html/2503.12820v1
  *Take*: k-means planning vocabulary (anchors) + multi-target distillation from several
  teachers (human + rule-based). NAVSIM winner. Our anchor set and our
  "teacher + human" loss mixing both come from here.
- **Learning by Cheating** (Chen et al. 2019), **Roach** (Zhang et al. 2021), **TCP**,
  **ThinkTwice** — privileged-teacher → sensorimotor-student in CARLA, with DAgger.
  *Take*: the DAgger-with-offline-expert recipe (`06`); the baseline "privileged oracle
  teacher" we could compare against in AutoDRIVE.

## Multimodal action heads (the student head)

- **DiffusionDrive** — Truncated Diffusion Model for E2E AD. CVPR 2025, arXiv 2411.15139.
  https://arxiv.org/abs/2411.15139 · **DiffusionDriveV2** arXiv 2512.07745.
  *Take*: anchored Gaussian + truncated schedule → 2 denoising steps, real-time, multimodal.
  Our head is this at MLP scale.
- **AnchDrive** — arXiv 2509.20253. https://arxiv.org/pdf/2509.20253
  *Take*: hybrid static+dynamic anchors bootstrapping a diffusion policy.
- **Diffusion Policy** (Chi et al. 2023) — the reference for visuomotor diffusion; too slow
  unmodified (`05`).
- **Flow matching policies** — π0 (Black et al. 2024), Streaming Flow Policy, "From Flow to
  One Step" (arXiv 2603.09415) for one-step distillation if ever needed.
  https://arxiv.org/pdf/2603.09415
- **MultiPath / MultiPath++** — anchor classification + offset regression; E2b.
- **ACT** (Zhao et al. 2023) — action chunking with CVAE; rejected in `05`.

## F1TENTH / RoboRacer end-to-end learning (the platform baselines)

- **TinyLidarNet** — 2D LiDAR-based End-to-End Deep Learning Model for F1TENTH Autonomous
  Racing. arXiv 2410.07447. https://arxiv.org/abs/2410.07447
  *Take*: 1D-CNN over the scan → steer + speed, runs on an MCU, 3rd place at the 12th
  F1TENTH Grand Prix. Our lidar-only regression baseline (E4b+E2a).
- **End2Race** — Efficient End-to-End Imitation Learning for Real-Time F1Tenth Racing.
  arXiv 2509.16894. https://arxiv.org/abs/2509.16894
  *Take*: GRU temporal model + sigmoid "spatial pressure" lidar tokens; <0.5 ms inference;
  94.2% safety / 59.2% overtake completion over 2,400 sim overtakes. Their overtake protocol is
  our closed-loop sim protocol (`07`).
- **RoboRacer (F1TENTH) platform survey** — arXiv 2506.15899.
  https://arxiv.org/pdf/2506.15899
  *Take*: the landscape of learned vs. classical stacks on the platform; confirms no
  VLM-teacher work exists there.
- **AutoDRIVE** simulator — our closed-loop sim (`sim/README.md`).

## Imitation learning theory we lean on

- **DAgger** — Ross, Gordon, Bagnell 2011. Covariate shift; the reason `06` exists.
- **Implicit BC** (Florence et al. 2021) — why unimodal regression fails on multimodal demos;
  the argument behind E2.
