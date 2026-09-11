# AutoDRIVE RoboRacer devkit (ROS 2 Humble bridge + teleop) + foxglove_bridge.
# Mirrors upstream autodrive_devkit.Dockerfile; build context is the upstream
# autodrive_devkit/ directory (see sim/up.sh).
FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive
ENV XDG_RUNTIME_DIR=/tmp/runtime-root

RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo nano vim curl unzip net-tools python3-pip \
        ros-$ROS_DISTRO-tf-transformations \
        ros-$ROS_DISTRO-imu-tools \
        ros-$ROS_DISTRO-rviz2 \
        ros-$ROS_DISTRO-rqt-graph \
        ros-$ROS_DISTRO-cv-bridge \
        ros-$ROS_DISTRO-foxglove-bridge \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p "$XDG_RUNTIME_DIR" && chmod 700 "$XDG_RUNTIME_DIR"

# Version-pinned websocket stack the simulator bridge depends on (upstream table).
RUN pip3 install --no-cache-dir \
        attrdict numpy==1.22.2 pillow opencv-contrib-python==4.10.0.84 \
        eventlet==0.33.3 Flask==1.1.1 Flask-SocketIO==4.1.0 \
        python-socketio==4.2.0 python-engineio==3.13.0 greenlet==1.1.0 \
        gevent==21.12.0 gevent-websocket==0.10.1 Jinja2==3.0.3 \
        itsdangerous==2.0.1 werkzeug==2.0.3 transforms3d

COPY . /home/autodrive_devkit/src/autodrive_devkit
RUN cd /home/autodrive_devkit && . /opt/ros/humble/setup.sh && colcon build
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc \
    && echo "source /home/autodrive_devkit/install/setup.bash" >> /root/.bashrc

WORKDIR /home/autodrive_devkit
COPY --chmod=755 <<'SH' /entrypoint.sh
#!/bin/bash
source /opt/ros/humble/setup.bash
source /home/autodrive_devkit/install/setup.bash
exec "$@"
SH
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
