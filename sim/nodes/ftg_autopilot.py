"""Follow-the-gap autopilot for the AutoDRIVE RoboRacer sim. The "demo driver" when no human is
at the keyboard. Classical, lidar-only, deliberately simple; it is a data collector, not a baseline.

Runs inside the devkit container:  python3 /tmp/ftg_autopilot.py [--secs N] [--throttle T] [--wobble]
Sim conventions: steering_command +1 = LEFT (measured 2026-09-19, sim/nodes/probe_steer_sign.py; this file's
lidar indexing is mirrored the same way, so it still works), throttle in [-1, 1]; lidar 1081 beams, -135..+135 deg.
"""
import argparse, math, random, time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Bool, Int32

FOV_DEG = 270.0


class FTG(Node):
    def __init__(self, a):
        super().__init__("ftg_autopilot")
        self.a = a
        self.t_end = time.time() + a.secs
        self.speed = 0.0
        self.collisions = 0
        self.last_move = time.time()
        self.wobble_until, self.wobble_steer = 0.0, 0.0
        self.n = 0
        self.create_subscription(LaserScan, "/autodrive/roboracer_1/lidar", self.on_scan, 10)
        self.create_subscription(Odometry, "/autodrive/roboracer_1/odom", self.on_odom, 10)
        self.create_subscription(Int32, "/autodrive/roboracer_1/collision_count", self.on_col, 10)
        self.pt = self.create_publisher(Float32, "/autodrive/roboracer_1/throttle_command", 10)
        self.ps = self.create_publisher(Float32, "/autodrive/roboracer_1/steering_command", 10)
        self.pr = self.create_publisher(Bool, "/autodrive/reset_command", 10)
        self.prev_xy = None
        self.last_cmd = (0.0, 0.0)
        self.create_timer(1.0 / self.a.cmd_hz, lambda: self._pub(*self.last_cmd))   # sim seems to want a fresh command faster than the 11 Hz sensor tick

    def on_col(self, m):
        if m.data != self.collisions:
            self.get_logger().warn(f"collision_count -> {m.data}")
        self.collisions = m.data

    def on_odom(self, m):
        p = m.pose.pose.position
        if self.prev_xy is not None:
            d = math.hypot(p.x - self.prev_xy[0], p.y - self.prev_xy[1])
            self.speed = 0.7 * self.speed + 0.3 * d / 0.09
            if d > 0.005:
                self.last_move = time.time()
        self.prev_xy = (p.x, p.y)

    def _pub(self, thr, steer):
        self.pt.publish(Float32(data=float(np.clip(thr, -1, 1))))
        self.ps.publish(Float32(data=float(np.clip(steer, -1, 1))))

    def cmd(self, thr, steer):
        self.last_cmd = (thr, steer)
        self._pub(thr, steer)

    def on_scan(self, m):
        if time.time() > self.t_end:
            self.cmd(0.0, 0.0)
            raise SystemExit
        r = np.asarray(m.ranges, np.float32)
        r = np.where(np.isfinite(r), r, m.range_max)
        n = len(r)
        ang = m.angle_min + np.arange(n) * m.angle_increment
        if self.a.lidar_reversed:
            ang = -ang                                  # sim fills index 0 = +135 deg (left); +ang = left after flip
        # Only consider the front 180 deg for the gap; walls behind are irrelevant.
        front = np.abs(ang) <= math.radians(90)
        rr = np.where(front, np.minimum(r, self.a.clip), 0.0)
        # Bubble around the nearest obstacle in front.
        i_min = int(np.argmax(np.where(front, -rr, -np.inf)))
        d_min = rr[i_min]
        bub = int(math.atan2(self.a.bubble, max(d_min, 0.05)) / m.angle_increment)
        rr[max(0, i_min - bub): i_min + bub + 1] = 0.0
        # Largest free gap (rr > threshold), target = its widest-clearance point.
        free = rr > self.a.free_thresh
        best_len, best = 0, None
        i = 0
        while i < n:
            if free[i]:
                j = i
                while j < n and free[j]:
                    j += 1
                if j - i > best_len:
                    best_len, best = j - i, (i, j)
                i = j
            else:
                i += 1
        d_front = float(np.mean(r[n // 2 - 8: n // 2 + 8]))
        if best is None:
            steer_ang = 0.0
            thr = -0.15                      # nothing free: back up a little
        else:
            i0, i1 = best
            seg = rr[i0:i1]
            # bias toward the gap centre but pull toward the farthest point
            k = i0 + int(0.5 * (i1 - i0 - 1) + 0.5 * (np.argmax(seg)))
            steer_ang = float(ang[k])
            v_t = self.a.speed * float(np.clip(d_front / 2.0, 0.5, 1.0)) * float(1 - 0.4 * min(abs(steer_ang) / 0.5, 1))
            # PI speed loop on odometry-derived speed; throttle->speed in this sim is steep and has a
            # static-friction floor (~0.1), so open-loop throttle is hopeless.
            err = v_t - self.speed
            self.i_err = float(np.clip(getattr(self, "i_err", 0.0) + err * 0.09, -2.0, 2.0))
            thr = 0.08 + 0.02 * v_t + self.a.kp_v * err + self.a.ki_v * self.i_err
            thr = float(np.clip(thr, 0.0, self.a.max_throttle))
            if v_t > 0.1 and self.speed < 0.05:
                thr = max(thr, 0.12)                      # break static friction
        # Steering = gentle gap-heading term + wall-centering term. The corridor is ~1.3 m wide and
        # the car reaches 3 m/s at throttle 0.3, so gains must be small or it ricochets.
        def side(deg):
            sel = np.abs(np.abs(ang) - math.radians(deg)) < math.radians(6)
            l = np.median(r[sel & (ang > 0)]); rt = np.median(r[sel & (ang < 0)])
            return float(min(l, self.a.clip)), float(min(rt, self.a.clip))
        d_l, d_r = side(75)
        centre_err = d_l - d_r                                   # >0: more room on the left
        steer_ang_cmd = self.a.k_gap * steer_ang + self.a.k_centre * centre_err
        steer = float(np.clip(-steer_ang_cmd, -self.a.max_steer, self.a.max_steer))   # sim: + = right
        self.steer_f = 0.6 * getattr(self, "steer_f", 0.0) + 0.4 * steer
        steer = self.steer_f
        # Deliberate "imperfect driver" moves so the dataset contains recovery states.
        now = time.time()
        if self.a.wobble and now > self.wobble_until and random.random() < 0.004:
            self.wobble_until, self.wobble_steer = now + random.uniform(0.3, 0.6), random.choice([-0.35, 0.35])
            self.get_logger().info(f"wobble steer {self.wobble_steer:+.2f}")
        if now < self.wobble_until:
            steer = self.wobble_steer
        # Stuck recovery: no motion for 2.5 s while commanding forward -> reverse straight briefly.
        if now - self.last_move > 2.5 and thr > 0:
            self.get_logger().warn("stuck; reversing")
            for _ in range(12):
                self.cmd(-0.3, -steer); time.sleep(0.09)
            self.last_move = now
            return
        self.cmd(thr, steer)
        self.n += 1
        if self.n % 55 == 0:
            self.get_logger().info(f"t-{self.t_end-now:4.0f}s xy=({self.prev_xy[0]:.1f},{self.prev_xy[1]:.1f}) speed {self.speed:4.2f} dmin {d_min:.2f} dfront {d_front:.1f} steer {steer:+.2f} thr {thr:.2f} col {self.collisions}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--secs", type=float, default=300)
    p.add_argument("--speed", type=float, default=1.0, help="target m/s on a clear straight")
    p.add_argument("--max-throttle", type=float, default=0.3)
    p.add_argument("--kp-v", type=float, default=0.05)
    p.add_argument("--ki-v", type=float, default=0.02)
    p.add_argument("--max-steer", type=float, default=0.45)
    p.add_argument("--cmd-hz", type=float, default=30.0)
    p.add_argument("--k-gap", type=float, default=0.6, help="steer per rad of gap heading")
    p.add_argument("--k-centre", type=float, default=0.5, help="steer per metre of left-right imbalance")
    p.add_argument("--clip", type=float, default=4.0)
    p.add_argument("--bubble", type=float, default=0.35)
    p.add_argument("--free-thresh", type=float, default=0.9)
    p.add_argument("--wobble", action="store_true")
    p.add_argument("--lidar-reversed", type=int, default=1, help="1: index 0 is the LEFT-most beam (measured on the sim)")
    p.add_argument("--reset", action="store_true")
    a = p.parse_args()
    rclpy.init()
    n = FTG(a)
    if a.reset:
        n.pr.publish(Bool(data=True)); time.sleep(0.3); n.pr.publish(Bool(data=False)); time.sleep(1.0)
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    finally:
        n.cmd(0.0, 0.0)
        n.get_logger().info(f"done: {n.n} ticks, collisions {n.collisions}")
        rclpy.shutdown()


if __name__ == "__main__":
    main()
