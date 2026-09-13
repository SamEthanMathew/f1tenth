"""Save one front_camera frame as PPM to the path given (container side)."""
import sys, numpy as np, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
rclpy.init(); n = Node("grab_frame"); got = {}
n.create_subscription(Image, "/autodrive/roboracer_1/front_camera", lambda m: got.setdefault("m", m), 10)
while "m" not in got: rclpy.spin_once(n, timeout_sec=0.1)
m = got["m"]; img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
open(sys.argv[1], "wb").write(b"P6\n%d %d\n255\n" % (m.width, m.height) + img.tobytes()); print(m.width, m.height, m.encoding)
