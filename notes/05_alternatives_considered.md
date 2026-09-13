# 05 — Alternatives considered

Kept short on purpose: each row is "what, why not, does it survive as an ablation."

## Student action head

| Head | Multimodal? | Inference cost | Why not the default | Survives as |
|---|---|---|---|---|
| L1 regression (scaffold; ≈ End2Race + camera) | No — mode-averages. Overtake-left + overtake-right → drive into the obstacle. | 1 pass | The failure mode we most want to show we fixed. | **Baseline row E2a** |
| Anchor classification + per-anchor offset regression (Hydra-MDP, MultiPath) | Yes, discrete | 1 pass | Fidelity limited to anchor + linear offset; no distribution learned. | **Ablation E2b** |
| **Anchored / truncated flow matching (DiffusionDrive-style)** | Yes, continuous | 2–4 tiny MLP passes | — | **Default** |
| Full Diffusion Policy (Chi et al.), DDPM 100 steps / DDIM 10 | Yes | 10–100 passes | Latency; overkill at 10×2 outputs. Also known jitter over long horizons — not our problem at 1 s but still. | No |
| One-step distilled flow (IMLE / consistency distillation of our own head) | Yes | 1 pass | Nice follow-up if 4 steps ever becomes the bottleneck; it won't. | Future work line |
| ACT (CVAE action chunking) | Yes-ish | 1 pass | CVAE posterior collapse is a known nuisance; harder to tie to a flow-matching teacher; z-latent isn't interpretable as modes. | No |
| VQ-BeT / discrete AR over action tokens | Yes | 10 AR steps | Awkward for 2D waypoints; AR latency. | No |
| GMM head (MDN) | Yes | 1 pass | Numerically fiddly at small scale; anchors are a fixed-mixture GMM anyway, which is the stable version of this. | No |

## Student trunk

| Trunk | Why not |
|---|---|
| ResNet-18 + 1D-CNN lidar + GRU (default) | — |
| Tiny ViT / FastViT-T8 / MobileViT | Convnets win on Orin at 224×128 fp16; TRT plugin pain. |
| Full BEV (LSS / BEVFormer-lite) | Single camera, 15 cm high, no lanes — BEV lifting has nothing to lift. Lidar already gives geometry. |
| Lidar-only (TinyLidarNet-class) | Kept as **E4 row**, but it can't use the camera-only teacher's visual reasoning at all — good control. |
| Camera-only | Kept as **E4 row**: same sensors as teacher, so it isolates "does lidar let the student beat the teacher." |
| Transformer temporal instead of GRU | Nothing to gain over 4 frames. |
| Tiny VLM as the student (SmolVLM / FastVLM / TinyVLA-class, 200M–500M) | Cannot approach 50 Hz on an Orin Nano; ~5–10 Hz at best with heavy quantisation. Say so explicitly in the paper so reviewers don't ask. |

## Teacher

| Teacher | Why not |
|---|---|
| **Alpamayo-1.5-10B** | — |
| Alpamayo2-Super 34B | 72 GB bf16; not runnable on Riddle. Optional rented-H100 ablation only. |
| Cosmos-Reason2-2B with JSON prompting (current dev fallback) | No action expert; asking a VLM to write waypoints as JSON is what everyone learned not to do (VLM-AD, EMMA all note numerical trajectory emission is the weak point). Keep only as pipeline smoke test. |
| GPT-class API VLM with JSON prompting | Same problem plus cost plus no reasoning embedding access plus can't SFT. |
| Privileged sim oracle (Learning-by-Cheating / Roach style) | Excellent baseline for DAgger and would work in AutoDRIVE, but it is not the paper. Could be an extra teacher row if time allows: "foundation-model teacher vs. privileged-oracle teacher." |
| Human only | **Baseline row E1a.** |

## Distillation signal

| Signal | Status |
|---|---|
| Trajectory samples → flow head | Default |
| Discrete decisions → aux heads (VLM-AD) | Default, ablated in E3 |
| Reasoning hidden-state → cosine (Senna-2 / DiMA) | Ablated in E3, weight 0 by default |
| Teacher trajectory-token logits | Rejected (tokeniser mismatch) |
| Risk / attention maps (RSD) | Future work |
| On-policy distillation (student rollouts scored by teacher) | That's DAgger, `06`. |
