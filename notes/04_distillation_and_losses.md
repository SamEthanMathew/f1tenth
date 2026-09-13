# 04 — Distillation signals and losses

Total loss (weights in `configs/student/tinydrive.yaml:distill.loss_weights`):

```
L = w_flow · L_flow            # trajectory distribution (main signal)
  + w_anchor · L_anchor        # which mode
  + w_speed · L_speed
  + w_man · L_maneuver         # training-only head
  + w_line · L_line            # training-only head
  + w_reason · L_reason        # training-only head, cosine
  + w_human · L_human          # regulariser, 0.1 (D3)
```

All teacher-derived terms are multiplied per-sample by `c = exp(-spread / σ0)` where `spread`
is the teacher's per-frame sample spread (`02`). This is `teacher_confidence_weighting`, now
with a number that means something.

## L_flow — conditional flow matching on teacher samples

For each frame we have N teacher trajectories `{a^(i)}` (10×2). Training step:

1. Pick one sample `a^(i)` uniformly (or all N, batched — cheap at this size).
2. Assign it to its nearest anchor `k*` (in the speed-normalised space, below).
3. Draw `τ ~ U(τ0, 1)`, `ε ~ N(0, I)`, form `a_τ = (1−τ)·(anchor_k* + σε) + τ·a^(i)`.
4. Target velocity `u = a^(i) − (anchor_k* + σε)`. Loss `‖v_θ(a_τ, τ, z, k*) − u‖²`.

Because the source distribution is the *anchor* plus small noise rather than pure noise, the
path is short and 2–4 Euler steps suffice at inference (DiffusionDrive's argument). Using all N
samples means the head learns the teacher's spread, not just its mean — this is the
"distribution distillation" contribution. When N=1 (ablation), this degenerates to
anchor-conditioned regression with noise, which is a fair baseline.

**Speed normalisation for anchors.** Raw waypoints scale with speed, so k-means would cluster
by speed not shape. Normalise each trajectory by its own arc length (or by current speed × 1 s)
before clustering; store the anchors normalised and rescale by the predicted speed head at
inference. Alternative: cluster on (curvature, accel) tokens like the teacher's tokeniser.
Try arc-length normalisation first, it's simpler.

## L_anchor

CE between `anchor_logits` and the nearest-anchor index of the teacher's *mean* trajectory
(or a soft target: the histogram of nearest anchors across the N samples — better, use it).

## L_speed

L1 between speed head and teacher target speed. Teacher target speed = mean over samples of
arc length of the first 1.0 s. Also clip by `reject_if_speed_gt`.

## L_maneuver, L_line

CE on training-only heads. Labels are geometrically derived from the teacher mean trajectory
(curvature sign / magnitude thresholds → straight / turn_left / turn_right; lateral offset of
the 1.0 s point relative to the track centreline from lidar → line hint; overtake_* when a
lidar-detected obstacle lies within the swept corridor and the trajectory deviates around it;
brake when target speed < 0.7 × current speed; recover when the car is off-line by more than a
threshold at t0). Every one of these is a rule; keep them in `teacher/labels_derived.py` with
tests, and log agreement with the VQA-emitted labels as a sanity check on both.

## L_reason — reasoning embedding alignment

`1 − cos(proj_s(z), P·e_t)` where `e_t` is the teacher's mean-pooled reasoning hidden state
and `P` is a fixed 4096→512 projection (PCA fit on the train set, stored with the dataset).
Weight starts at 0 (current config) and is swept in E3. Literature evidence for this helping
is at ≥50M-param students (Senna-2, DiMA, DSDrive); at 10M it may hurt by eating capacity.
Both outcomes are reportable.

Alternative target to try if the hidden-state target is too noisy: a sentence embedding of the
reasoning text (any small text encoder), which is smoother and lower-dimensional.

## L_human — human demo regulariser

Implied steer from the first predicted waypoint vs. the recorded human steer, L1, weight 0.1.
Unchanged from the scaffold. Ablation sweeps it 0 / 0.1 / 1.0 / "human-only" (all teacher
weights 0).

## Confidence weighting

`c = exp(−spread/σ0)`, σ0 = median spread over the dataset so that the median frame gets
`c = e^{−1}`. Frames where the teacher is scattered (it doesn't know) contribute less. Log the
distribution of `c`; if it's bimodal, that's a figure (the teacher is confident on straights
and confused at obstacles, or whatever it turns out to be).

## Augmentation

Colour jitter, random resized crop (0.85–1.0), and horizontal flip — flip must negate
waypoint y, negate steer, mirror the lidar scan, swap left/right maneuver and line classes,
**and mirror the anchors** (or, simpler, only ever compute nearest-anchor after augmentation).
Anchor sets should be built to be mirror-symmetric (run k-means on data ∪ mirrored data).

## What is deliberately not distilled

- Teacher *logits* over trajectory tokens: the student doesn't share the tokeniser. Not worth
  building a bridge for.
- Teacher *attention maps* / visual features: different backbone resolutions and the teacher is
  4-cam by design. RSD-style risk maps are a possible future add for obstacle scenarios; out of
  scope for v1.
