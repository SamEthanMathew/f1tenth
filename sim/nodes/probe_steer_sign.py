"""Publish throttle 0.2 + steering +0.5 for a few seconds and report the yaw change from odom."""
import math, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry

class P(Node):
    def __init__(self):
        super().__init__("probe_steer_sign")
        self.yaw = None
        self.create_subscription(Odometry, "/autodrive/roboracer_1/odom", self.cb, 10)
        self.pt = self.create_publisher(Float32, "/autodrive/roboracer_1/throttle_command", 10)
        self.ps = self.create_publisher(Float32, "/autodrive/roboracer_1/steering_command", 10)
        self.pr = self.create_publisher(Bool, "/autodrive/reset_command", 10)
    def cb(self, m):
        q = m.pose.pose.orientation
        self.yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        self.xy = (m.pose.pose.position.x, m.pose.pose.position.y)
    def send(self, t, s, secs):
        end = time.time() + secs
        while time.time() < end:
            self.pt.publish(Float32(data=float(t))); self.ps.publish(Float32(data=float(s)))
            rclpy.spin_once(self, timeout_sec=0.05)

rclpy.init(); n = P()
while n.yaw is None: rclpy.spin_once(n, timeout_sec=0.1)
y0, xy0 = n.yaw, n.xy
n.send(0.2, 0.5, 3.0)
y1, xy1 = n.yaw, n.xy
n.send(0.0, 0.0, 0.5)
dy = math.atan2(math.sin(y1-y0), math.cos(y1-y0))
print(f"yaw0={y0:.3f} yaw1={y1:.3f} dyaw={dy:+.3f} rad  moved={math.dist(xy0, xy1):.2f} m")
print("steer +0.5 turned", "LEFT (CCW, +yaw)" if dy > 0 else "RIGHT (CW, -yaw)")
n.pr.publish(Bool(data=True)); rclpy.spin_once(n, timeout_sec=0.2); n.pr.publish(Bool(data=False))
rclpy.shutdown()
