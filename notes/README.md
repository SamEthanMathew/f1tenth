# notes/ — research design for the f1tenth-vlm paper

Working title: **"TinyDrive-Flow: distilling a reasoning driving VLA into a 50 Hz policy for
1/10-scale racing."**

One paragraph: a large open driving VLA (NVIDIA Alpamayo-1.5-10B) labels F1TENTH track
footage *offline* with chain-of-causation reasoning and a **distribution** of future
trajectories. A ≤15M-parameter student with an anchored flow-matching action head is distilled
from those labels (plus lidar the teacher never saw, plus a small human-demo regulariser) and is
the only thing that runs on the car. We then close the loop: the student drives, the teacher
labels the states it got itself into (offline DAgger), and we retrain. The paper asks whether
foundation-model supervision improves behaviour cloning on a small robot at all, which parts
of it matter (trajectory distribution vs. discrete decisions vs. reasoning embeddings), and
whether a student with privileged sensors can exceed its camera-only teacher.

These notes are the source of truth for *why*; `docs/` holds the mechanical contracts
(data spec, hardware) and `configs/` holds the knobs. When a note and the code disagree, fix
one of them in the same commit.

| File | What it covers |
|---|---|
| [01_problem_and_thesis.md](01_problem_and_thesis.md) | What we are trying to do, research questions, claimed contributions, the gap in the literature |
| [02_teacher.md](02_teacher.md) | Alpamayo family facts, why 1.5-10B and not 2-Super, I/O format, labeling pipeline, scale-transfer mitigations |
| [03_student_architecture.md](03_student_architecture.md) | TinyDrive-Flow block by block, param/latency budget, forward pass |
| [04_distillation_and_losses.md](04_distillation_and_losses.md) | Every loss term, anchors, flow-matching training, confidence weighting |
| [05_alternatives_considered.md](05_alternatives_considered.md) | Student heads, teachers, and backbones we rejected, with reasons |
| [06_dagger.md](06_dagger.md) | Offline DAgger with a VLA teacher |
| [07_experiments_and_ablations.md](07_experiments_and_ablations.md) | Ablation grid, metrics, eval protocol, hypotheses per experiment |
| [08_risks_and_open_questions.md](08_risks_and_open_questions.md) | Ranked risks, what kills the paper, and the fallback for each |
| [09_related_work.md](09_related_work.md) | Annotated bibliography with links |
| [10_roadmap.md](10_roadmap.md) | Phased plan mapped onto the pipeline stages |
| [11_phase1_probe_results.md](11_phase1_probe_results.md) | Phase-1 gate result on sim: teacher trajectories = history extrapolation; reasoning sees corners |
| [12_camera_only_vlm.md](12_camera_only_vlm.md) | Qwen3.8-27B drives the sim from the camera alone (floor map + plan polyline); collision-free lap; sim steering/throttle conventions corrected |
| [13_direct_command_vlm.md](13_direct_command_vlm.md) | No snapping: the same VLM answers FORWARD/TURN directly (wide camera, lap-time prompt, 0.9 s/call); ~2 laps per run, ~1 collision/min; what each failure was |

Conventions: ego frame is +x forward, +y left, metres, origin at rear axle (see
`docs/DATA_SPEC.md`). "Teacher" always means the offline VLA; "student" always means the
deployed net. Nothing in these notes is a promise about results — hypotheses are labelled H1…Hn
in `07_experiments_and_ablations.md`.
