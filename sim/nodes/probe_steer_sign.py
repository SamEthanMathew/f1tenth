"""Which way does steering_command +x turn the car? Drive slowly with +0.5 then -0.5 and report the yaw change."""
import math, time, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry


def yaw_of(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class P(Node):
    def __init__(s):
        super().__init__("probe_steer_sign"); s.yaw = None; s.xy = None
        s.create_subscription(Odometry, "/autodrive/roboracer_1/odom", s.on, 10)
        s.pt = s.create_publisher(Float32, "/autodrive/roboracer_1/throttle_command", 10)
        s.ps = s.create_publisher(Float32, "/autodrive/roboracer_1/steering_command", 10)
        s.pr = s.create_publisher(Bool, "/autodrive/reset_command", 10)

    def on(s, m): s.yaw = yaw_of(m.pose.pose.orientation); s.xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    def hold(s, thr, st, secs):
        e = time.time() + secs
        while time.time() < e:
            s.pt.publish(Float32(data=float(thr))); s.ps.publish(Float32(data=float(st))); rclpy.spin_once(s, timeout_sec=0.03)

    def reset(s):
        for v, dt in ((False, 0.3), (True, 0.5), (False, 1.5)):
            e = time.time() + dt
            while time.time() < e: s.pr.publish(Bool(data=v)); s.hold(0, 0, 0.05)


rclpy.init(); n = P()
for st in (0.6, -0.6, 0.6, -0.6):
    n.reset(); n.hold(0, 0, 1.0); y0 = n.yaw; p0 = n.xy
    n.hold(0.02, st, 2.0); n.hold(0, 0, 0.5)
    dy = math.degrees(math.atan2(math.sin(n.yaw - y0), math.cos(n.yaw - y0)))
    print(f"steer {st:+.1f}: yaw change {dy:+.0f} deg ({'LEFT/CCW' if dy > 0 else 'RIGHT/CW'}), moved {math.dist(p0, n.xy):.2f} m", flush=True)
n.reset(); rclpy.shutdown()
