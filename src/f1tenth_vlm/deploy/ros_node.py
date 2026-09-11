"""On-car ROS2 node. Student inference + hard safety limits.

Runs inside the ROS2 env on the car (not the `f1tenth` conda env).
The safety block is deliberately NOT learned — it is the last line of defence.
"""
from __future__ import annotations

import numpy as np

try:
    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage, LaserScan
except ImportError:  # importable off-car for linting/tests
    Node = object


class TinyDriveNode(Node):  # type: ignore[misc]
    def __init__(self, cfg: dict):
        super().__init__(cfg["ros"]["node_name"])
        self.cfg = cfg
        self.last_scan = None
        self.last_image = None
        self.speed = 0.0
        # TODO: load the TensorRT engine at cfg["runtime"]["engine"]
        self.engine = None

        r, s, p = cfg["ros"], cfg["ros"]["sub"], cfg["ros"]["pub"]
        self.create_subscription(CompressedImage, s["image"], self._on_image, 1)
        self.create_subscription(LaserScan, s["scan"], self._on_scan, 1)
        self.create_subscription(Odometry, s["odom"], self._on_odom, 1)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, p["drive"], 1)
        self.create_timer(1.0 / r["rate_hz"], self._tick)

    def _on_image(self, msg): self.last_image = msg
    def _on_scan(self, msg): self.last_scan = np.asarray(msg.ranges, dtype=np.float32)
    def _on_odom(self, msg): self.speed = float(msg.twist.twist.linear.x)

    def _estop(self) -> bool:
        s = self.cfg["safety"]
        if not s["enable_lidar_estop"] or self.last_scan is None:
            return False
        n = len(self.last_scan)
        half = int(n * (s["estop_cone_deg"] / 360.0) / 2)
        cone = self.last_scan[max(0, n // 2 - half): n // 2 + half]
        cone = cone[np.isfinite(cone)]
        return cone.size > 0 and float(cone.min()) < s["estop_min_range"]

    def _tick(self) -> None:
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.engine is None or self.last_image is None or self._estop():
            msg.drive.speed = 0.0
            msg.drive.steering_angle = 0.0
        else:
            raise NotImplementedError("run the engine, convert waypoints -> pure pursuit steer")
        self.drive_pub.publish(msg)


def main() -> None:
    import sys

    import yaml
    cfg = yaml.safe_load(open(sys.argv[1]))
    rclpy.init()
    node = TinyDriveNode(cfg)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
