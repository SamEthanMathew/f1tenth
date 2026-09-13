import math, time, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry
class P(Node):
    def __init__(s):
        super().__init__("probe_throttle"); s.xy=None; s.n=0
        s.create_subscription(Odometry,"/autodrive/roboracer_1/odom",s.od,10)
        s.pt=s.create_publisher(Float32,"/autodrive/roboracer_1/throttle_command",10)
        s.ps=s.create_publisher(Float32,"/autodrive/roboracer_1/steering_command",10)
        s.pr=s.create_publisher(Bool,"/autodrive/reset_command",10)
    def od(s,m): s.xy=(m.pose.pose.position.x,m.pose.pose.position.y); s.n+=1
    def send(s,t,st,secs):
        e=time.time()+secs
        while time.time()<e: s.pt.publish(Float32(data=t)); s.ps.publish(Float32(data=st)); rclpy.spin_once(s,timeout_sec=0.05)
rclpy.init(); n=P()
n.pr.publish(Bool(data=True)); time.sleep(0.3); n.pr.publish(Bool(data=False)); time.sleep(1.0)
while n.xy is None: rclpy.spin_once(n,timeout_sec=0.1)
for thr in (0.2, 0.45, 0.8):
    n.send(0.0,0.0,1.5); a=n.xy; n0=n.n; t0=time.time()
    n.send(thr,0.0,3.0); b=n.xy
    print(f"thr {thr}: moved {math.dist(a,b):.2f} m in 3 s ({math.dist(a,b)/3:.2f} m/s avg), odom msgs {n.n-n0} in {time.time()-t0:.1f}s")
n.send(0.0,0.0,0.5); n.pr.publish(Bool(data=True)); time.sleep(0.3); n.pr.publish(Bool(data=False)); rclpy.shutdown()
