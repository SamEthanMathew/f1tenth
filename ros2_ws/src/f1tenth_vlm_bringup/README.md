# f1tenth_vlm_bringup

ROS2 (Humble) package that launches the TinyDrive student on the car.

Planned contents:
- `launch/tinydrive.launch.py` — camera + lidar drivers + `tinydrive_node` + safety mux
- `launch/record.launch.py`    — stage-1 data collection (records the topics in
  `configs/data/track_default.yaml:bag.topics` to mcap)
- `config/params.yaml`         — mirrors `configs/deploy/car.yaml`

Build on the car, not on Riddle:
```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
```
