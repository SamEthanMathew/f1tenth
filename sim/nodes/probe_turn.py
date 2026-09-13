import math, time, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
import numpy as np
class P(Node):
    def __init__(s):
        super().__init__("probe_turn"); s.xy=None; s.yaw=0; s.dmin=None
        s.create_subscription(Odometry,"/autodrive/roboracer_1/odom",s.od,10)
        s.create_subscription(LaserScan,"/autodrive/roboracer_1/lidar",lambda m: setattr(s,"dmin",float(np.nanmin(np.asarray(m.ranges)))),10)
        s.pt=s.create_publisher(Float32,"/autodrive/roboracer_1/throttle_command",10)
        s.ps=s.create_publisher(Float32,"/autodrive/roboracer_1/steering_command",10)
        s.pr=s.create_publisher(Bool,"/autodrive/reset_command",10)
    def od(s,m):
        p=m.pose.pose.position; q=m.pose.pose.orientation; s.xy=(p.x,p.y); s.yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    def send(s,t,st,secs,tag=""):
        e=time.time()+secs; last=n.xy; t0=time.time(); nxt=t0+0.5
        while time.time()<e:
            s.pt.publish(Float32(data=t)); s.ps.publish(Float32(data=st)); rclpy.spin_once(s,timeout_sec=0.05)
            if time.time()>=nxt:
                print(f"  {tag} t={time.time()-t0:.1f}s v={math.dist(last,s.xy)/0.5:.2f} m/s yaw={s.yaw:+.2f} dmin={s.dmin:.2f}"); last=s.xy; nxt+=0.5
    def reset(s):
        s.send(0.0,0.0,0.3); s.pr.publish(Bool(data=True)); time.sleep(0.3); s.pr.publish(Bool(data=False)); s.send(0.0,0.0,1.2)
rclpy.init(); n=P()
while n.xy is None or n.dmin is None: rclpy.spin_once(n,timeout_sec=0.1)
print("A) roll straight 2 s then steer 0.6 for 3 s @ thr 0.3"); n.reset(); n.send(0.3,0.0,2.0,"straight"); n.send(0.3,0.6,3.0,"turn")
print("B) from standstill, thr 0.3 steer 0.6 for 4 s"); n.reset(); n.send(0.3,0.6,4.0,"turn0")
print("C) from standstill, thr 0.3 steer -0.6 for 4 s"); n.reset(); n.send(0.3,-0.6,4.0,"turnL")
n.reset(); rclpy.shutdown()
