"""Closed-loop teacher driver: Alpamayo-1.5 drives the AutoDRIVE car (slowly).

Every --period s: 4 camera frames (t-0.3..t) + 16 odom poses (1.6 s @ 10 Hz) -> POST to the host
teacher server -> 64-waypoint trajectory in the t0 ego frame. Between teacher calls the car tracks the
latest trajectory (transformed to the world frame at its t0) with pure pursuit at 30 Hz and a PI speed
loop. Everything is logged to --log (JSONL) for the report. Runs inside the devkit container.
"""
import argparse, io, json, math, threading, time, urllib.request
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Bool, Int32


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Driver(Node):
    def __init__(self, a):
        super().__init__("teacher_driver")
        self.a = a
        self.frames = deque(maxlen=60)      # (t, rgb)
        self.poses = deque(maxlen=200)      # (t, x, y, yaw)
        self.pose = None
        self.speed = 0.0
        self.collisions = 0
        self.dmin = 9.9
        self.traj_world = None              # (64,2) world xy
        self.reverse = False
        self.driving = False
        self.traj_meta = None
        self.i_err = 0.0
        self.last_cmd = (0.0, 0.0)
        self.inflight = 0; self.t_last_query = 0.0
        self.log = open(a.log, "w")
        self.t_end = time.time() + a.secs
        self.n_calls = 0
        self.create_subscription(Image, "/autodrive/roboracer_1/front_camera", self.on_img, 10)
        self.create_subscription(Odometry, "/autodrive/roboracer_1/odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "/autodrive/roboracer_1/lidar", lambda m: setattr(self, "dmin", float(np.nanmin(np.asarray(m.ranges)))), 10)
        self.create_subscription(Int32, "/autodrive/roboracer_1/collision_count", self.on_col, 10)
        self.pt = self.create_publisher(Float32, "/autodrive/roboracer_1/throttle_command", 10)
        self.ps = self.create_publisher(Float32, "/autodrive/roboracer_1/steering_command", 10)
        self.pr = self.create_publisher(Bool, "/autodrive/reset_command", 10)
        self.create_timer(1.0 / 30, self.control)
        self.create_timer(0.05, self.maybe_query)

    def on_col(self, m):
        # the sim's counter carries over between runs and is zeroed by a reset: only count increases
        # after the driver has taken control (self.driving), otherwise just sync to it
        if self.driving and m.data > self.collisions:
            self.get_logger().warn(f"collision_count -> {m.data}")
            self.write(dict(ev="collision", t=time.time(), count=m.data, n=m.data - self.collisions))
        self.collisions = m.data

    def on_img(self, m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if self.a.auto_exposure:                      # same road-metered AE as data/extract.py
            roi = img[int(img.shape[0] * 0.4):]
            g = float(np.clip(200.0 / max(float(np.percentile(roi, 95)), 1.0), 0.25, 4.0))
            img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
        self.frames.append((time.time(), img.copy()))

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = time.time()
        if self.pose is not None:
            d = math.hypot(p.x - self.pose[1], p.y - self.pose[2])
            self.speed = 0.7 * self.speed + 0.3 * d / max(t - self.pose[0], 1e-3)
        self.pose = (t, p.x, p.y, yaw_of(q))
        self.poses.append(self.pose)

    def write(self, d):
        self.log.write(json.dumps(d) + "\n"); self.log.flush()

    def pub(self, thr, steer):
        self.pt.publish(Float32(data=float(np.clip(thr, -1, 1)))); self.ps.publish(Float32(data=float(np.clip(steer, -1, 1))))

    # ---- teacher query (background thread so control keeps running) ----
    def maybe_query(self):
        if self.inflight >= self.a.inflight or self.pose is None or len(self.frames) < 4 or len(self.poses) < 20:
            return
        if time.time() - self.t_last_query < self.a.period:
            return
        self.inflight += 1; self.t_last_query = time.time()
        threading.Thread(target=self.query, daemon=True).start()

    def query(self):
        try:
            t0 = self.frames[-1][0]
            fr_t = np.array([f[0] for f in self.frames]); ids = [int(np.argmin(np.abs(fr_t - (t0 - (3 - k) * self.a.frame_dt)))) for k in range(4)]
            frames = np.stack([self.frames[i][1] for i in ids])
            P = np.array(self.poses)
            ts = t0 + (np.arange(16) - 15) * 0.1
            hx = np.interp(ts, P[:, 0], P[:, 1]); hy = np.interp(ts, P[:, 0], P[:, 2]); hyaw = np.interp(ts, P[:, 0], np.unwrap(P[:, 3]))
            buf = io.BytesIO()
            np.savez(buf, frames=frames, hist_xyz=np.stack([hx, hy, np.zeros(16)], -1).astype(np.float32), hist_yaw=hyaw.astype(np.float32),
                     nav_text=np.array(self.a.nav or ""), ego_scale=np.float32(self.a.ego_scale), n=np.int64(1), max_gen=np.int64(self.a.max_gen))
            req = urllib.request.Request(self.a.server, data=buf.getvalue(), method="POST")
            t_req = time.time()
            with urllib.request.urlopen(req, timeout=30) as resp:
                d = np.load(io.BytesIO(resp.read()), allow_pickle=True)
            pred = d["pred"][0]                         # (64,3) ego frame at t0
            pred = pred[: max(3, int(round(self.a.exec_horizon / 0.1)))]   # execute only the first exec_horizon seconds
            call_id = int(d["call"]) if "call" in d else None
            if self.traj_meta is not None and t0 < self.traj_meta["t0"]:
                self.write(dict(ev="teacher_stale", call_id=call_id, t0=t0, t_recv=time.time()))
                return                                  # a plan from a newer image already arrived (overlapping calls)
            self.reverse = bool(pred[2, 0] < -0.02)      # plan starts behind the car: back-up manoeuvre
            lat = time.time() - t_req
            # ego(t0) -> world
            x0, y0, yaw0 = hx[-1], hy[-1], hyaw[-1]
            c, s = math.cos(yaw0), math.sin(yaw0)
            world = np.stack([x0 + c * pred[:, 0] - s * pred[:, 1], y0 + s * pred[:, 0] + c * pred[:, 1]], -1)
            self.traj_world = world
            self.traj_meta = dict(t0=t0, x0=x0, y0=y0, yaw0=yaw0)
            self.n_calls += 1
            v_pred = float(np.linalg.norm(np.diff(pred[:10, :2], axis=0), axis=1).mean() / 0.1)
            self.write(dict(ev="teacher", call=self.n_calls, call_id=call_id, t0=t0, t_recv=time.time(), latency_s=lat, x0=x0, y0=y0, yaw0=yaw0,
                            speed=self.speed, pred_ego=pred[:, :2].round(3).tolist(), cot=str(d["cot"][0]), v_pred_1s=v_pred, dmin=self.dmin))
            self.get_logger().info(f"call {self.n_calls}: {lat:.2f}s  v_pred {v_pred:.2f} m/s  CoC: {str(d['cot'][0])[:90]}")
        except Exception as e:
            self.get_logger().error(f"teacher query failed: {e}")
        finally:
            self.inflight -= 1

    # ---- 30 Hz pure pursuit on the latest trajectory ----
    def control(self):
        if time.time() > self.t_end:
            self.pub(0.0, 0.0); raise SystemExit
        if self.pose is None or self.traj_world is None:
            self.pub(0.0, 0.0); return
        _, x, y, yaw = self.pose
        d = np.hypot(self.traj_world[:, 0] - x, self.traj_world[:, 1] - y)
        i_near = int(np.argmin(d))
        # lookahead point: first point beyond L ahead of the nearest one
        L = self.a.lookahead
        j = i_near
        while j < len(d) - 1 and d[j] < L:
            j += 1
        gx, gy = self.traj_world[j]
        if d[j] < L:                                          # end of path inside the lookahead: extend it along its
            k = j                                             # final tangent so pure pursuit stays well-conditioned
            while k > 0 and np.hypot(*(self.traj_world[j] - self.traj_world[k - 1])) < 0.05:
                k -= 1
            tv = self.traj_world[j] - self.traj_world[max(k - 1, 0)]
            tn = np.linalg.norm(tv)
            if tn > 1e-6:
                gx, gy = self.traj_world[j] + tv / tn * (L - d[j])
        dx, dy = gx - x, gy - y
        lx = math.cos(-yaw) * dx - math.sin(-yaw) * dy      # goal in car frame
        ly = math.sin(-yaw) * dx + math.cos(-yaw) * dy
        ld = max(math.hypot(lx, ly), 1e-3)
        curv = 2 * ly / (ld * ld)
        steer_ang = math.atan(self.a.wheelbase * curv)       # + = left; same wheel angle drives the arc backwards
        # sim: steering_command +1 = LEFT (verified 2026-09-19 with sim/nodes/probe_steer_sign.py + camera;
        # the earlier "+1 = right" note was wrong and every prior closed-loop run steered inverted)
        steer = float(np.clip(self.a.steer_sign * steer_ang / math.radians(self.a.max_steer_deg), -1, 1))
        # speed: from the teacher's own waypoint spacing, capped
        seg = np.linalg.norm(np.diff(self.traj_world[max(i_near, 0):i_near + 10], axis=0), axis=1)
        v_t = float(np.clip(seg.mean() / 0.1 if len(seg) else 0.0, 0.0, self.a.max_speed))
        if d[-1] < 0.15 or (lx < 0.05 and j >= len(d) - 1 and not self.reverse):
            v_t = 0.0                                        # trajectory exhausted (plans end where the known-free floor ends)
        if self.dmin > self.a.creep_clear:
            v_t = max(v_t, self.a.creep)                     # never sit still: a stationary history makes the teacher predict 'stay stopped'
        if self.a.thr_per_mps > 0:
            # Measured (sim/nodes/probe_throttle_step.py): throttle_command is a linear speed setpoint,
            # ~0.04 per m/s (0.02 -> 0.5 m/s, 0.11 -> 2.75 m/s), settling in ~0.5 s. Feedforward + light P.
            thr = float(np.clip(self.a.thr_per_mps * (v_t + 0.3 * (v_t - self.speed)), 0.0, self.a.max_throttle))
        else:
            err = v_t - self.speed
            self.i_err = float(np.clip(self.i_err + err / 30, -2, 2))
            thr = 0.08 + 0.02 * v_t + 0.05 * err + 0.02 * self.i_err
            thr = float(np.clip(thr, 0.0, self.a.max_throttle))
            if v_t > 0.1 and self.speed < 0.05:
                thr = max(thr, 0.12)
            if self.speed > self.a.coast_ratio * max(v_t, 0.15):
                thr = 0.0                                  # coast when overspeed (braking with -throttle reverses the car; avoid)
        if v_t <= 0.05:
            thr = 0.0
        if self.reverse:                                     # -throttle reverses this sim's car
            thr = -max(abs(thr), self.a.min_thr) if v_t > 0.05 else 0.0
        self.pub(thr, steer)
        self.last_cmd = (thr, steer)
        if int(time.time() * 30) % 6 == 0:                   # ~5 Hz state log
            self.write(dict(ev="state", t=time.time(), x=x, y=y, yaw=yaw, speed=self.speed, v_t=v_t, thr=thr, steer=steer, rev=int(self.reverse),
                            goal_idx=j, near_idx=i_near, cross_track=float(d[i_near]), dmin=self.dmin, col=self.collisions))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8790/predict")
    p.add_argument("--secs", type=float, default=120)
    p.add_argument("--period", type=float, default=0.5, help="min seconds between teacher calls")
    p.add_argument("--inflight", type=int, default=1, help="teacher calls allowed in flight at once (vLLM batches them: 2 ~doubles the plan cadence)")
    p.add_argument("--nav", default=None)
    p.add_argument("--ego-scale", type=float, default=1.0)
    p.add_argument("--lookahead", type=float, default=0.6)
    p.add_argument("--max-speed", type=float, default=1.0)
    p.add_argument("--wheelbase", type=float, default=0.324)
    p.add_argument("--max-steer-deg", type=float, default=30.0)
    p.add_argument("--log", default="/tmp/teacher_drive.jsonl")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--auto-exposure", type=int, default=1)
    p.add_argument("--creep", type=float, default=0.35)
    p.add_argument("--max-gen", type=int, default=256, help="CoC token budget; fewer tokens = lower latency")
    p.add_argument("--exec-horizon", type=float, default=6.4, help="seconds of each plan that pure pursuit is allowed to track")
    p.add_argument("--max-throttle", type=float, default=0.3)
    p.add_argument("--creep-clear", type=float, default=0.25, help="only creep if nearest wall is farther than this (m)")
    p.add_argument("--kick", type=float, default=2.0, help="drive straight this many seconds first so history is non-trivial")
    p.add_argument("--frame-dt", type=float, default=0.1, help="spacing of the 4 frames sent to the teacher (s)")
    p.add_argument("--coast-ratio", type=float, default=1.4, help="PI mode: throttle->0 when speed exceeds this x target")
    p.add_argument("--thr-per-mps", type=float, default=0.0, help="if >0, feedforward throttle = this x target speed (measured 0.04) instead of the PI")
    p.add_argument("--min-thr", type=float, default=0.015, help="smallest |throttle| that moves the car (used when reversing)")
    p.add_argument("--steer-sign", type=float, default=1.0, help="+1: steering_command +1 = left (AutoDRIVE sim, measured); -1 to invert")
    a = p.parse_args()
    rclpy.init(); n = Driver(a)
    if a.reset:                                              # sim resets on the False->True edge: pulse it
        for attempt in range(5):                             # ...and it sometimes ignores the pulse (car in contact)
            while n.pose is None:
                rclpy.spin_once(n, timeout_sec=0.05)
            p0 = n.pose
            for v, dt in ((False, 0.3), (True, 0.5), (False, 1.5)):
                t_end = time.time() + dt
                while time.time() < t_end:
                    n.pr.publish(Bool(data=v)); n.pub(0.0, 0.0); rclpy.spin_once(n, timeout_sec=0.05); time.sleep(0.02)
            if math.hypot(n.pose[1] - p0[1], n.pose[2] - p0[2]) > 0.3 or abs(n.pose[3] - p0[3]) > 0.3:
                break
            n.get_logger().warn(f"reset attempt {attempt + 1} did not move the car; retrying")
        n.get_logger().info(f"start pose x={n.pose[1]:.2f} y={n.pose[2]:.2f} yaw={n.pose[3]:.2f}")
    n.driving = True; n.col0 = n.collisions
    t_kick = time.time() + a.kick
    # gentle straight roll-out. 0.12 dates from the "throttle floor" belief: it is a ~3 m/s setpoint
    # (the car entered its first plan at 2.4 m/s and hit the wall at 2-3 s in runs cmd_b/cmd_d)
    thr_kick = a.thr_per_mps * a.max_speed if a.thr_per_mps > 0 else 0.12
    while time.time() < t_kick:
        n.pub(thr_kick, 0.0); rclpy.spin_once(n, timeout_sec=0.03)
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    finally:
        n.pub(0.0, 0.0); n.log.close()
        n.get_logger().info(f"done: {n.n_calls} teacher calls, collisions {n.collisions - n.col0}")
        rclpy.shutdown()


if __name__ == "__main__":
    main()
