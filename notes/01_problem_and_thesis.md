# 01 — Problem and thesis

## What we are trying to do

Get a small neural policy to drive an F1TENTH car around an indoor track — including around
obstacles / other cars — at 50 Hz on a Jetson, where the supervision comes primarily from a
large driving VLA rather than from a human driver or a hand-tuned planner.

Plainly: **behaviour cloning, but the "behaviour" being cloned is a foundation model's, not a
person's.** The human demo laps are still recorded (we need them to have a car on the track at
all, and they are a useful regulariser), but the loss is dominated by teacher labels.

## Why this is worth a paper

Three communities have each done half of this and nobody has put them together:

1. **VLM/VLA → E2E-planner distillation** (VLM-AD, DiMA, Senna-2, DSDrive, RSD): all on
   nuScenes / Bench2Drive / NAVSIM, all with students in the 50M–500M range (VAD/UniAD
   scale), almost all evaluated open-loop or in CARLA. None has deployed the student on
   hardware; none has a student small enough to.
2. **F1TENTH end-to-end BC** (TinyLidarNet, End2Race): tiny students, real hardware, real
   closed-loop results — but lidar-only, single-mode regression, and cloning a rule-based or
   human expert. No camera, no language, no foundation model anywhere.
3. **Driving VLAs themselves** (Alpamayo-R1 / 1.5 / 2-Super, EMMA, etc.): trained on
   full-scale road data, evaluated on full-scale road data. Nobody has asked whether they
   transfer to a 1/10-scale car with a camera 15 cm off the floor, or used one as a teacher
   for a different embodiment.

So the gap: **a ≤15M-param, 50 Hz, camera+lidar student, distilled from an open 10B reasoning
VLA across a large embodiment/scale gap, evaluated closed-loop on real hardware.**

## Research questions

- **RQ1 (does it help at all?)** Does VLA supervision produce a better closed-loop driver than
  cloning the human demos alone, at equal student size and data?
- **RQ2 (what part helps?)** Of the three things the teacher gives us — a *distribution* of
  trajectories, discrete *decisions* (maneuver / racing-line side), and a *reasoning*
  embedding — which actually move closed-loop metrics for a 10M-param student?
- **RQ3 (multimodality)** Does an anchored flow-matching head beat L1 regression in the
  closed loop, specifically on obstacle/overtake scenarios where regression mode-averages?
- **RQ4 (student > teacher?)** The student sees lidar; the teacher does not. Can a student
  with privileged cheap sensors exceed the camera-only teacher it was distilled from?
- **RQ5 (covariate shift)** Because the teacher can label *any* frame, we can run DAgger with
  no human in the loop. How many rounds does it take to close the gap, and does it beat
  simply collecting more human laps?
- **RQ6 (scale transfer)** How badly does a road-trained VLA degrade on 1/10-scale indoor
  footage, and which cheap fixes (ego-motion rescaling, light SFT on odometry-labelled laps)
  recover it?

## Claimed contributions (draft)

1. First VLA-teacher → on-car student distillation on the F1TENTH/RoboRacer platform, with
   closed-loop hardware results.
2. **Distribution distillation**: the student's flow-matching head is trained on N sampled
   teacher trajectories per frame, not a single label; teacher sample spread replaces
   self-reported confidence. (Small idea, but clean, and it falls out of the teacher's own
   action-expert design.)
3. **Offline DAgger with a foundation-model teacher**: the student's own rollouts are labelled
   by the VLA with no human or privileged simulator oracle.
4. A careful negative/positive result on reasoning-embedding distillation at the 10M scale,
   which the literature has only tested at ≥50M.
5. Practical recipe for using Alpamayo-1.5-10B as a cross-embodiment labeller on a 24 GB GPU.

## What we are *not* claiming

- Not claiming the student "reasons." It has a latent bottleneck that is *regularised toward*
  the teacher's reasoning embedding. Any language in the paper about the student must be
  hedged accordingly.
- Not claiming SOTA lap times vs. the ETH/PBL race stack or other classical stacks. The
  comparison class is learned end-to-end policies (TinyLidarNet, End2Race, our own
  human-BC baseline).
- Not claiming the teacher is a good F1TENTH driver on its own. It may not be; that's RQ6 and
  it is allowed to be partly negative.

## Decisions carried over from `docs/DECISIONS.md`

D1 teacher offline / student online; D2 waypoints not steering; D3 human demo is a
regulariser (weight 0.1); D4 student has lidar, teacher does not. All still hold. New
decisions proposed by these notes are listed in `10_roadmap.md` for promotion into
`docs/DECISIONS.md`.
