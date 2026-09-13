"""Turn right for 3 s; report which lidar half (low vs high index) got closer. Resets the car after."""
import math, time, numpy as np, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
class P(Node):
    def __init__(s):
        super().__init__("probe_lidar_side"); s.scan=None; s.yaw=None
        s.create_subscription(LaserScan,"/autodrive/roboracer_1/lidar",lambda m: setattr(s,"scan",np.asarray(m.ranges,np.float32)),10)
        s.create_subscription(Odometry,"/autodrive/roboracer_1/odom",s.od,10)
        s.pt=s.create_publisher(Float32,"/autodrive/roboracer_1/throttle_command",10)
        s.ps=s.create_publisher(Float32,"/autodrive/roboracer_1/steering_command",10)
        s.pr=s.create_publisher(Bool,"/autodrive/reset_command",10)
    def od(s,m):
        q=m.pose.pose.orientation; s.yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    def send(s,t,st,secs):
        e=time.time()+secs
        while time.time()<e: s.pt.publish(Float32(data=t)); s.ps.publish(Float32(data=st)); rclpy.spin_once(s,timeout_sec=0.05)
def halves(r):
    r=np.where(np.isfinite(r),r,10.0); n=len(r); return np.median(r[:n//2-100]), np.median(r[n//2+100:])
rclpy.init(); n=P()
n.pr.publish(Bool(data=True)); time.sleep(0.3); n.pr.publish(Bool(data=False)); time.sleep(1.0)
while n.scan is None or n.yaw is None: rclpy.spin_once(n,timeout_sec=0.1)
lo0,hi0=halves(n.scan); y0=n.yaw
n.send(0.25,0.6,3.0); n.send(0.0,0.0,0.3)
lo1,hi1=halves(n.scan); y1=n.yaw
print(f"dyaw={math.atan2(math.sin(y1-y0),math.cos(y1-y0)):+.2f}  low-index half: {lo0:.2f}->{lo1:.2f}   high-index half: {hi0:.2f}->{hi1:.2f}")
print("after a RIGHT turn the closer side is:", "LOW index" if (lo1-lo0)<(hi1-hi0) else "HIGH index")
n.pr.publish(Bool(data=True)); time.sleep(0.3); n.pr.publish(Bool(data=False)); rclpy.shutdown()
