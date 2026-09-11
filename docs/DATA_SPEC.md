# Data spec

## Frames of reference

Ego frame at time t0: origin at the rear axle, **+x forward, +y left**, metres.
All waypoints, both teacher-emitted and odometry-derived, use this frame.

## Directory contract

```
data/raw/<session>.mcap                    stage 1 — recorded on the car
data/interim/<session>/
  frames/000000.jpg ...                    resized RGB
  sync.parquet                             t_ns, frame_path, speed, steer, scan_ref, odom x/y/yaw
  scans.npy                                (N, beams) float32
data/labels/<session>/labels.jsonl         one TeacherLabel per line (see teacher/schema.py)
data/datasets/<name>/
  train.jsonl  val.jsonl                   packed samples referencing interim paths
  meta.json                                prompt_version, teacher repo/revision, config hash
```

`meta.json` must record the teacher model id + revision and `PROMPT_VERSION`. A dataset
whose provenance is unknown is not usable for a comparison.

## Sample record (packed)

```json
{
  "sample_id": "sess03_001234",
  "frames": ["../../interim/sess03/frames/001231.jpg", "..."],
  "scan_stack": [[...1080 floats...], "..."],
  "proprio": [[speed, steer], "..."],
  "waypoints": [[0.31, 0.02], "... 10 pairs ..."],
  "target_speed": 2.8,
  "maneuver": "turn_left",
  "confidence": 0.82,
  "human_steer": 0.12
}
```

## Rejected samples

Dropped at pack time, counted in `meta.json`: invalid JSON from the teacher, waypoint jumps
> `max_waypoint_jump`, speed above `reject_if_speed_gt`, car below `horizon.min_speed`,
or fewer than `horizon.n_waypoints` future poses available (end of a session).
