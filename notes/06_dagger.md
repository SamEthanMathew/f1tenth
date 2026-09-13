# 06 — Offline DAgger with a VLA teacher

## Why this is possible here and not in ordinary BC

Behaviour cloning fails on covariate shift: the student drifts to states the demos never
visited and has no idea what to do. DAgger (Ross et al. 2011) fixes it by querying the expert
on the *student's* visited states — which needs an expert who can label arbitrary states. A
human can't label 50k frames; a privileged sim oracle can but only in sim. **A VLA teacher can
label any frame from any source, offline.** So we get DAgger for free on both sim and car.

## Loop

```
round 0: D0 = human laps, labelled by teacher       → train S0
round r: drive S_{r-1} (sim: AutoDRIVE; car: with safety block + human ready to take over)
         record frames; teacher labels them         → D_r = D_{r-1} ∪ new
         train S_r on D_r (from scratch or warm)     → evaluate closed-loop
stop when closed-loop metric plateaus or after R=3
```

Mixing policy: standard DAgger uses β-mixture of expert and learner during rollouts; our expert
can't drive live, so rollouts are pure student. That's "DAgger with a fixed offline expert,"
same as Roach's variant; it works because the teacher labels are what matter, not who drove.

## Practicalities

- **Sim first.** AutoDRIVE gives a camera, so the student can drive there. Rollouts are free
  and crash-safe. Note the sim→real gap in the teacher's labels too: the teacher sees sim
  images. Keep sim-DAgger and real-DAgger as separate rows.
- **Car**: safety block active, human on the dead-man. Log interventions; frames around an
  intervention are the highest-value DAgger frames — upweight them (×3) in D_r.
- **Recovery data.** Because the student will be off-line in early rounds, the teacher labels
  will include "get back to the line" behaviour that human demos never contain. This is
  where `maneuver: recover` finally gets real examples. Count them per round — it's a figure.
- **Data balance**: cap D_r growth so a bad round doesn't swamp D0. Sample per-round
  uniformly at train time.
- **Budget**: each round ≈ 10 min driving (~5k frames at stride) ≈ 1.5 h labelling on one
  4090 ≈ 1 h training. A round is an afternoon.

## Hypotheses (E5 in `07`)

- H5a: 1–2 DAgger rounds beat doubling human demo data at equal student size.
- H5b: DAgger gains concentrate in obstacle/recovery scenarios, not clean laps.
- H5c: Sim-DAgger transfers partially to the car; real-DAgger is needed for the last stretch.
