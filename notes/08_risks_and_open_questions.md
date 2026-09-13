# 08 — Risks, ranked, with the fallback for each

| # | Risk | Likelihood | What kills | Detect by | Fallback |
|---|---|---|---|---|---|
| R1 | **Teacher doesn't transfer to 1/10 scale** (RQ6). Road-trained, 1.5 m camera, lanes; ours is 15 cm, indoor, walls. Zero-shot output could be garbage. | High | The whole premise, if unfixable. | 50-frame probe set with odometry GT, *before* any full labelling. ADE at 1.0 s vs. odometry; visual overlay. | Ego-scale ×10 → prompt → action-expert SFT on odometry-labelled laps (`02`). If SFT is needed, the paper's framing shifts to "a lightly adapted VLA as a labeller" — still fine, still novel. |
| R2 | **Single camera degrades the teacher** (it's 4-cam by design). | Medium | Label quality. | Same probe set; compare 1-cam vs. 1-cam + duplicated/black side views vs. sim-rendered 4-cam. | Accept degradation and measure; or add a cheap wide side camera to the car (hardware change, v2). |
| R3 | **1.5-10B doesn't actually fit single-sample on a 24 GB 4090** with our sequence length (4 frames + reasoning). GPU 0 already has 3.4 GB used. | Medium | Labelling throughput. | Try it. | `device_map` across both GPUs; FP8 quant recipe; fewer history frames; N=4 samples. |
| R4 | **Human-only BC is already good enough** on our track (E1a ≈ E1c). | Medium | RQ1 headline. | E1 with 3 seeds. | Push the eval toward obstacles/overtakes/held-out layout, where BC is known to break; DAgger (E5) is then the story. Report the negative result honestly either way. |
| R5 | **Reasoning-embedding distillation does nothing at 10M** (E3c ≈ E3b). | High | Nothing — it's a planned ablation. | E3. | Report it. Try the sentence-embedding target (E3d) and a wider student (25M, off-budget, "capacity ablation") to show where it starts to matter. |
| R6 | **Flow head is jittery closed-loop** (frame-to-frame mode flips at obstacles). | Medium | Real-car behaviour. | Safety-block activation rate; steer-rate histogram. | Deterministic export (ε=0); temporal smoothing of anchor choice (hysteresis on anchor logits); the steer-rate limiter in the safety block already bounds the damage. |
| R7 | **15M / 20 ms budget blown** by ResNet-18 ×4 frames on an Orin Nano. | Low–Med | Deployment claim. | `06_export.sh` gates. | Feature caching across ticks (4× cheaper); RegNetX-400MF; 160×90 input. |
| R8 | **Sim→real for the teacher's labels** (AutoDRIVE images look different; teacher may label sim frames worse or better). | Medium | Sim-DAgger rows. | Probe set in sim vs. real. | Keep sim and real DAgger as separate rows; never mix datasets in one row. |
| R9 | **Derived maneuver labels are wrong** (thresholds on curvature are brittle). | Medium | E3 aux heads. | Agreement with VQA labels + manual spot check of 200 frames. | Tune thresholds on the spot-checked set; or drop `overtake_*` into `turn_*` if obstacle detection is unreliable. |
| R10 | **Alpamayo license / access changes.** OpenMDW-1.1 today. | Low | — | — | Pin revision; keep weights on `/usr1`. |

## Open questions to resolve early (first two weeks)

- Q-A: exact input dict for `sample_trajectories_from_data_with_vlm_rollout` with 1 camera —
  read the notebooks, write the client, run on 5 frames.
- Q-B: which teacher layer / pooling to use for `reasoning_embed`. Start with last-layer mean
  over reasoning tokens; compare to the sentence-embedding alternative later.
- Q-C: anchors from teacher samples vs. from human odometry — if the teacher is bad zero-shot
  (R1), the anchor vocabulary from its samples is bad too. Build anchors from odometry for v0,
  switch to teacher samples once R1 is resolved.
- Q-D: AutoDRIVE track fidelity vs. the real lab track — do we have the real track's
  geometry to import?
- Q-E: Jetson model on the actual car (`docs/HARDWARE.md` is all TBD). Orin Nano vs. Xavier NX
  is a 2× latency difference and decides whether feature caching is optional or mandatory.
