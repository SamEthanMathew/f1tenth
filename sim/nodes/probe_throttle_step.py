"""Step response of throttle_command: hold each value for a few seconds from rest, log speed at 10 Hz.
Tells us the friction floor, the steady-state speed per throttle, and the accel/decel time constants."""
import math, sys, time, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry


class P(Node):
    def __init__(s):
        super().__init__("probe_throttle_step"); s.p = None; s.v = 0.0
        s.create_subscription(Odometry, "/autodrive/roboracer_1/odom", s.on_odom, 10)
        s.pt = s.create_publisher(Float32, "/autodrive/roboracer_1/throttle_command", 10)
        s.ps = s.create_publisher(Float32, "/autodrive/roboracer_1/steering_command", 10)
        s.pr = s.create_publisher(Bool, "/autodrive/reset_command", 10)

    def on_odom(s, m):
        t = time.time(); x, y = m.pose.pose.position.x, m.pose.pose.position.y
        if s.p is not None:
            d = math.hypot(x - s.p[1], y - s.p[2]); s.v = d / max(t - s.p[0], 1e-3)
        s.p = (t, x, y)

    def hold(s, thr, secs, label):
        e = time.time() + secs; t0 = time.time(); out = []; nxt = t0
        while time.time() < e:
            s.pt.publish(Float32(data=float(thr))); s.ps.publish(Float32(data=0.0)); rclpy.spin_once(s, timeout_sec=0.02)
            if time.time() >= nxt:
                out.append(round(s.v, 2)); nxt += 0.1
        print(f"{label} thr={thr:.3f}: " + " ".join(f"{v:.2f}" for v in out[::3]), flush=True)

    def reset(s):
        s.hold(0.0, 0.3, "  ."); s.pr.publish(Bool(data=True)); time.sleep(0.3); s.pr.publish(Bool(data=False)); s.hold(0.0, 1.0, "  .")


rclpy.init(); n = P()
for thr in [float(x) for x in sys.argv[1:]] or [0.05, 0.08, 0.10, 0.11, 0.12, 0.15]:
    n.reset(); n.hold(thr, 3.0, "step"); n.hold(0.0, 2.0, "coast")
n.reset(); rclpy.shutdown()
