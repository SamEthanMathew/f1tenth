# F1/10th hardware notes

Fill in with the lab's actual build — the numbers below are the standard F1TENTH reference
build and must be verified against the car before `configs/deploy/car.yaml` is trusted.

| Item | Reference build | Ours |
|------|-----------------|------|
| Chassis | Traxxas 1/10 scale, wheelbase 0.324 m | TBD |
| Compute | NVIDIA Jetson (Orin Nano / Xavier NX) | TBD |
| Lidar | Hokuyo UST-10LX, 1080 beams, 270 deg | TBD |
| Camera | RealSense D435i, forward-facing | TBD |
| ESC | VESC 6 | TBD |
| Max steer | ~0.41 rad | TBD |
| ROS2 | Humble | TBD |

## To measure before stage 1

- Camera height, pitch, and intrinsics (needed to sanity-check teacher waypoints).
- Actual lidar beam count and angle_min/max (`configs/student/tinydrive.yaml:lidar_encoder.beams`).
- Steering calibration: commanded angle vs. measured.
- Clock sync between camera and lidar (drives `sync.max_dt_ms`).
