"""Record the front camera (JPEG, <= --hz), odometry and collision count for --secs seconds into
--out (inside the devkit container): frames/000123.jpg + index.jsonl with wall-clock t per frame,
so it can be synced with the driver log and a screen recording. `docker cp` it out afterwards."""
import argparse, json, math, os, time
import numpy as np, rclpy, cv2
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Int32


def yaw_of(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class R(Node):
    def __init__(self, a):
        super().__init__("record_frames"); self.a = a; self.pose = (0.0, 0.0, 0.0); self.speed = 0.0; self.col = 0
        self.last = (0.0, None); self.n = 0; self.t_next = 0.0
        os.makedirs(f"{a.out}/frames", exist_ok=True); self.idx = open(f"{a.out}/index.jsonl", "w")
        self.create_subscription(Image, "/autodrive/roboracer_1/front_camera", self.on_img, 10)
        self.create_subscription(Odometry, "/autodrive/roboracer_1/odom", self.on_odom, 10)
        self.create_subscription(Int32, "/autodrive/roboracer_1/collision_count", lambda m: setattr(self, "col", m.data), 10)
        self.scan = None; self.scans = []; self.scan_meta = None
        if a.lidar:
            self.create_subscription(LaserScan, "/autodrive/roboracer_1/lidar", self.on_scan, 10)

    def on_scan(self, m):
        self.scan = np.asarray(m.ranges, np.float32)
        if self.scan_meta is None:
            self.scan_meta = dict(angle_min=m.angle_min, angle_max=m.angle_max, n=len(m.ranges), range_max=m.range_max)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation; t = time.time()
        if self.last[1] is not None:
            d = math.hypot(p.x - self.last[1][0], p.y - self.last[1][1]); self.speed = 0.7 * self.speed + 0.3 * d / max(t - self.last[0], 1e-3)
        self.last = (t, (p.x, p.y)); self.pose = (p.x, p.y, yaw_of(q))

    def on_img(self, m):
        t = time.time()
        if t < self.t_next:
            return
        self.t_next = t + 1.0 / self.a.hz
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        path = f"frames/{self.n:06d}.jpg"; cv2.imwrite(f"{self.a.out}/{path}", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.idx.write(json.dumps(dict(t=t, frame=path, x=self.pose[0], y=self.pose[1], yaw=self.pose[2], speed=self.speed, col=self.col,
                                       scan=len(self.scans) if self.a.lidar else None)) + "\n")
        if self.a.lidar:
            self.scans.append(self.scan.copy() if self.scan is not None else np.full(1081, np.nan, np.float32))
        self.n += 1


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--secs", type=float, default=200)
    p.add_argument("--hz", type=float, default=10.0); p.add_argument("--lidar", action="store_true", help="also store the latest scan per frame (scans.npy)")
    a = p.parse_args()
    rclpy.init(); n = R(a); t_end = time.time() + a.secs
    while time.time() < t_end:
        rclpy.spin_once(n, timeout_sec=0.05)
    n.idx.close()
    if a.lidar:
        np.save(f"{a.out}/scans.npy", np.stack(n.scans) if n.scans else np.zeros((0, 1081), np.float32))
        json.dump(n.scan_meta, open(f"{a.out}/scan_meta.json", "w"))
    print(f"recorded {n.n} frames to {a.out}", flush=True); rclpy.shutdown()


if __name__ == "__main__":
    main()
