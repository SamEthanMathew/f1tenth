# Decisions & open questions

## Decided

**D1 — Teacher is offline, student is online.** Alpamayo-2 is a label factory. A multi-billion
parameter VLM cannot close a 50 Hz loop on a Jetson, and trying to make it would be the
project's main failure mode.

**D2 — Waypoints, not raw steering, as the distillation target.** Steering commands are
vehicle- and speed-specific; ego-frame waypoints transfer between sim and real and let a
classical pure-pursuit controller do the last step. The VLM also reasons about paths more
reliably than about actuator values.

**D3 — Human demo is a regulariser, not the target.** Weight 0.1 in `distill.loss_weights`.
If the student just clones the human it learns the human's mistakes and the VLM adds nothing.

**D4 — Student sees lidar, teacher does not.** The teacher is camera-only (that's what
driving VLMs are trained on), but the deployed student benefits from cheap geometry. This
is intentional asymmetry, not a bug.

**D5 — Repo lives at `/usr1/home/semathew/f1tenth`, not `/usr0`.** Disk.

## Open

**Q1 — Alpamayo-2 access.** `configs/teacher/alpamayo2.yaml:model.repo_id` is a placeholder.
Confirm the real HF repo id, revision, license, and whether it needs NVIDIA NGC credentials.
Until then the Cosmos-Reason2-2B fallback (already cached locally) exercises the whole path.

**Q2 — Does the teacher transfer to 1/10th scale?** Driving VLMs are trained on full-size
road footage from a ~1.5 m camera height. An F1TENTH camera sits ~15 cm up and looks at an
indoor track with no lane markings. Check this early on ~50 frames before labeling a
full dataset — if zero-shot output is garbage, options are (a) prompt engineering with
in-context examples, (b) LoRA the teacher on a few hundred hand-labeled frames,
(c) render the track in sim at a scale the teacher recognises.

**Q3 — How much data?** Unknown until Q2 resolves. Rough target: 20-30 min of driving
(~50k frames at 30 fps), teacher-labeled at ~1 label/s of video.

**Q4 — Sim or real for closed-loop eval?** `f1tenth_gym` has no camera, so a camera-input
student can't be evaluated there without a renderer. Either restrict closed-loop eval to a
lidar-only student variant, or stand up a photoreal sim.
