import math, time, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Bool
from nav_msgs.msg import Odometry
class P(Node):
    def __init__(s):
        super().__init__("probe_speed_map"); s.xy=None
        s.create_subscription(Odometry,"/autodrive/roboracer_1/odom",lambda m: setattr(s,"xy",(m.pose.pose.position.x,m.pose.pose.position.y)),10)
        s.pt=s.create_publisher(Float32,"/autodrive/roboracer_1/throttle_command",10)
        s.ps=s.create_publisher(Float32,"/autodrive/roboracer_1/steering_command",10)
        s.pr=s.create_publisher(Bool,"/autodrive/reset_command",10)
    def send(s,t,st,secs):
        e=time.time()+secs
        while time.time()<e: s.pt.publish(Float32(data=t)); s.ps.publish(Float32(data=st)); rclpy.spin_once(s,timeout_sec=0.05)
    def reset(s):
        s.send(0.0,0.0,0.3); s.pr.publish(Bool(data=True)); time.sleep(0.3); s.pr.publish(Bool(data=False)); s.send(0.0,0.0,1.2)
rclpy.init(); n=P()
for thr,st in [(0.3,0.0),(0.3,0.3),(0.3,0.6),(0.3,1.0),(0.6,0.6),(1.0,0.6),(1.0,1.0)]:
    n.reset(); a=n.xy; n.send(thr,st,2.5); b=n.xy
    print(f"thr {thr:.1f} steer {st:.1f}: {math.dist(a,b)/2.5:.2f} m/s avg over 2.5 s")
n.reset(); rclpy.shutdown()
