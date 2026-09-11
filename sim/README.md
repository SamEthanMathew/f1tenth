# Running the AutoDRIVE RoboRacer simulator on the AI Maker Space

This is the simulation half of the F1/10th project. The simulator is
[AutoDRIVE-RoboRacer-Sim-Racing](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing)
(a Unity sim of the RoboRacer / F1TENTH car with camera, 2D LiDAR, IMU, encoders, odometry),
driven through its ROS 2 Humble bridge. Everything is already installed and tested on the
**AI Maker Space GPU server (Riddle)** — you do not install anything on your laptop except an
SSH client and Foxglove.

You get three things over one SSH tunnel:

1. the simulator's 3D window, in your browser (noVNC) — reachable from any machine on the CMU network, password-protected;
2. every sensor stream live, in Foxglove (LiDAR, front camera, IMU, odometry, lap/collision counters);
3. a terminal where **W/A/S/D drive the car**.

---

## 1. Where everything lives (AI Maker Space)

| What | Where |
|---|---|
| Server | `riddle.autonomy.ri.cmu.edu` (AI Maker Space, 2× RTX 4090) |
| Sam's home directory / drive | `/usr1/home/semathew/` |
| This repo (scripts + docs) | `/usr1/home/semathew/f1tenth/` |
| Simulator checkout (upstream, unmodified) | `/usr1/home/semathew/AutoDRIVE-RoboRacer-Sim-Racing/` |
| ROS 2 devkit Docker image (host-wide, already built) | `autodrive_roboracer_devkit:local` |
| Runtime logs | `/tmp/autodrive-<your-username>/` |

### Getting access

1. **An AI Maker Space account on Riddle.** Request one from the AI Maker Space admins
   (`aimsadmin` on the machine) if you don't have one. Test with
   `ssh <andrewid>@riddle.autonomy.ri.cmu.edu`.
2. **Group membership** — ask the admins to add you to:
   - `docker` — needed to run the ROS 2 bridge container.
   - `vglusers` — owns `/dev/nvidia*`; needed for the simulator to render on a GPU.

   Check with `id`. Without these the scripts will fail at the bridge / sim steps.
3. **Access to Sam's folder.** Sam's home is not world-readable. Sam grants read access with:
   ```bash
   setfacl -m u:<andrewid>:rx /usr1/home/semathew
   setfacl -R -m u:<andrewid>:rx /usr1/home/semathew/AutoDRIVE-RoboRacer-Sim-Racing /usr1/home/semathew/f1tenth
   ```
   Once that is done you can read the simulator binary and this repo directly from Sam's
   drive. **Do not run `sim/up.sh` from inside Sam's checkout** — it writes PID/log state per
   user and only one instance can own the display; instead clone the repo into your own home
   and point it at the shared simulator (see step 2 below).

   *No access yet?* Everything is public upstream — you can clone the simulator into your own
   home instead and skip the ACL step:
   `git clone --depth 1 https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing.git ~/AutoDRIVE-RoboRacer-Sim-Racing`
   (375 MB, contains the Unity binary; `chmod +x "autodrive_simulator/AutoDRIVE Simulator.x86_64"`).

Server etiquette (shared machine): no `sudo`/`apt` on the host, write only under your home and
`/tmp`, `/usr0` (Docker's disk) is nearly full so don't build big images, check `nvidia-smi`
before grabbing a GPU (GPU 1 is our default), never reboot.

---

## 2. One-time setup (per user, ~2 min)

```bash
ssh <andrewid>@riddle.autonomy.ri.cmu.edu
git clone git@github.com:SamEthanMathew/f1tenth.git ~/f1tenth   # this repo
cd ~/f1tenth
python3 -m venv sim/.venv && sim/.venv/bin/pip install websockify python-xlib
```

If you are using Sam's shared simulator checkout, tell the scripts where it is (put this in
your `~/.bashrc`):

```bash
export AUTODRIVE_DIR=/usr1/home/semathew/AutoDRIVE-RoboRacer-Sim-Racing
export NOVNC_DIR=/usr1/home/semathew/novnc          # noVNC web client, also shared
```

The ROS 2 Docker image is already built on the host and is visible to everyone in the `docker`
group. If it ever disappears, `sim/up.sh` rebuilds it from `sim/devkit.Dockerfile`
(needs ~2.3 GB on `/usr0`).

---

## 3. Every session

### On Riddle

```bash
cd ~/f1tenth
sim/up.sh          # ~1 min. Starts everything in a tmux session called "autodrive"
```

`up.sh` starts, in order: a virtual X display + VNC + noVNC, the ROS 2 bridge container,
the Foxglove bridge, the Unity simulator on GPU 1, presses the sim's *Connect* toggle for you,
and finally opens the keyboard-teleop pane. It ends by printing the exact `ssh -L` command
for your laptop.

### On your laptop / any lab machine

| You want | Do this |
|---|---|
| **See the simulator** (no SSH needed) | open **http://riddle.autonomy.ri.cmu.edu:6080/vnc.html** from anywhere on the CMU network (VPN works) → *Connect* → enter the VNC password (`up.sh` prints it; it's in `~/.vnc/autodrive.passwd.txt` of whoever started the stack — ask them). You'll see the car on the track. Click the ≡ icon (top-left) for the sim's own menu (camera view, graphics quality, reset). If the toggle there says *Disconnected*, click it once. Several people can be connected at once; everyone sees and controls the same window. |
| **Drive from the browser** (no SSH needed) | in the sim's ≡ menu click *Autonomous* to switch it to *Manual*, click into the 3D view, and use the sim's own keys (W/A/S/D). Switch back to *Autonomous* to hand control to ROS. |
| **See sensor data live** | this one needs a tunnel (it's an unauthenticated ROS websocket, so it stays on localhost): `ssh -L 8765:localhost:8765 <andrewid>@riddle.autonomy.ri.cmu.edu`, then open Foxglove ([desktop app](https://foxglove.dev/download) or https://app.foxglove.dev) → *Open connection* → `ws://localhost:8765`. Then *Layout → Import* and pick `AutoDRIVE-RoboRacer-Sim-Racing/foxglove/AutoDRIVE RoboRacer Sim Racing League.json` (copy it to your laptop once with `scp`). That layout has LiDAR, camera, IMU, odometry and lap panels wired to the right topics. |
| **Drive through ROS with WASD** | on Riddle: `tmux attach -t autodrive`, then `Ctrl-b 5` to go to the `teleop` window. Keys only work while that pane has focus. `Ctrl-b d` detaches without stopping anything. This is the path that exercises the same topics your autonomy code will use. |

ROS teleop keys:

```
W / S   throttle  +0.2 / -0.2      (range -1..1, it's a setpoint: press W a few times)
A / D   steer     +0.2 / -0.2      (A = left)
Q       zero steering
E       emergency brake (throttle 0)
X       throttle 0 and steering 0
R       soft-reset the simulator (car back to the start line)
Ctrl-C  quit teleop (sends zeros first)
```

### Shutting down

```bash
sim/down.sh        # kills the tmux session, container, sim, VNC, Xvfb
```

Please do this when you're done — the sim holds ~1 GB of GPU memory and the bridge
container owns port 4567, so **only one person can run the stack on Riddle at a time**.
`tmux ls` / `docker ps` / `nvidia-smi` show whether someone already has it up.

---

## 4. ROS 2 topics (for writing your own controller)

Publish `std_msgs/Float32` in `[-1, 1]` to drive; everything else is published by the bridge
at ~11 Hz. Run your node inside the container so it shares the ROS graph:

```bash
docker exec -it autodrive_devkit /entrypoint.sh bash     # then ros2 topic list, etc.
```

| Topic | Type | Direction |
|---|---|---|
| `/autodrive/roboracer_1/throttle_command` | `std_msgs/Float32` | you → car |
| `/autodrive/roboracer_1/steering_command` | `std_msgs/Float32` | you → car |
| `/autodrive/reset_command` | `std_msgs/Bool` | you → sim |
| `/autodrive/roboracer_1/lidar` | `sensor_msgs/LaserScan` | car → you |
| `/autodrive/roboracer_1/front_camera` | `sensor_msgs/Image` | car → you |
| `/autodrive/roboracer_1/imu` | `sensor_msgs/Imu` | car → you |
| `/autodrive/roboracer_1/odom` | `nav_msgs/Odometry` | car → you |
| `/autodrive/roboracer_1/ips` | `geometry_msgs/Point` | car → you (indoor positioning) |
| `/autodrive/roboracer_1/{left,right}_encoder` | `sensor_msgs/JointState` | car → you |
| `/autodrive/roboracer_1/{throttle,steering}` | `std_msgs/Float32` | car → you (applied values) |
| `/autodrive/roboracer_1/{lap_count,collision_count}` | `std_msgs/Int32` | car → you |
| `/autodrive/roboracer_1/{lap_time,last_lap_time,best_lap_time}` | `std_msgs/Float32` | car → you |

To record a run: `docker exec -it autodrive_devkit /entrypoint.sh ros2 bag record -a -o /tmp/run1`
then `docker cp autodrive_devkit:/tmp/run1 .`.

---

## 5. Knobs

Environment variables read by `sim/up.sh`:

| Var | Default | Meaning |
|---|---|---|
| `AUTODRIVE_GPU` | `1` | GPU as numbered by `nvidia-smi` |
| `AUTODRIVE_DISPLAY` | `7` | X display number (VNC port = 5900 + this) |
| `NOVNC_PORT` | `6080` | browser port for the sim window |
| `NOVNC_BIND` | `0.0.0.0` | set to `127.0.0.1` to make the sim window tunnel-only again |
| `VNC_PASS_FILE` | `~/.vnc/autodrive.passwd` | x11vnc password file; generated on first run, plaintext copy in `*.txt`. Not in git. |
| `FOXGLOVE_PORT` | `8765` | Foxglove websocket port |
| `AUTODRIVE_DIR` | `~semathew/AutoDRIVE-RoboRacer-Sim-Racing` | simulator checkout |
| `NOVNC_DIR` | `~semathew/novnc` | noVNC web client |

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `up.sh` says `tmux session 'autodrive' already exists` | someone (maybe you) left it running: `tmux attach -t autodrive` to look, or `sim/down.sh`. |
| `bridge did not open :4567` | `docker ps` — another user's container may own the port. Or you're not in the `docker` group. |
| Sim window is black / sim crashed | `tail /tmp/autodrive-$USER/sim.log`. `Vulkan renderer=[AMD Ryzen…]` means the wrong GPU index; `Couldn't … /dev/nvidia*` means you're not in `vglusers`. |
| Sim shows *Disconnected* and no sensor data | click the ≡ menu → the *Disconnected* toggle. Bridge must already be up (it is, if `up.sh` got past step 2). |
| noVNC page loads but says *Failed to connect* / wrong password | the password is 8 chars, case-sensitive, in `~/.vnc/autodrive.passwd.txt` of the user who ran `up.sh`. Delete both `~/.vnc/autodrive.passwd*` files and re-run `up.sh` to rotate it. |
| Foxglove connects but panels are empty | the sim isn't connected to the bridge (above), or you imported the layout before connecting — reconnect. |
| Keys do nothing | you're not in the `teleop` tmux window, or teleop exited — press Enter there to see its state; re-run `docker exec -it autodrive_devkit /entrypoint.sh ros2 run autodrive_roboracer teleop_keyboard`. |
| Car spins in place / drives into wall | that's you. `R` resets. |

## 7. How it works (for whoever maintains this)

```
 laptop ── ssh -L ──▶ Riddle
                       ├─ Xvfb :7 ─▶ x11vnc :5907 (loopback, VNC password) ─▶ websockify/noVNC 0.0.0.0:6080  (sim window, LAN)
                       ├─ Unity sim  (Vulkan on RTX 4090 #1, window on :7) ──socket.io──▶ :4567
                       └─ docker autodrive_devkit  (--network=host, ROS_LOCALHOST_ONLY=1)
                            ├─ autodrive_bridge   (socket.io server :4567 ⇄ ROS 2 topics)
                            ├─ foxglove_bridge    (:8765 websocket)
                            └─ teleop_keyboard    (WASD → *_command topics)
```

Things that cost time to discover — don't relearn them:

- The shipped sim build is **Vulkan-only**. `-force-glcore` aborts ("shaders will not be
  available"), so VirtualGL/`vglrun` cannot help. The NVIDIA Vulkan driver presents happily on
  a plain `Xvfb`, no real X server needed.
- Unity's `-force-device-index` enumerates the Ryzen iGPU as device 0, so `nvidia-smi` GPU *n*
  is Vulkan device *n+1*. Index 0 crashes.
- `-ip/-port` only prefill the sim's connect dialog; it never auto-connects. `xclick.py` (XTest
  via python-xlib) clicks ≡ at (63,37) and the toggle at (63,342) — valid for the fixed
  1600×900 window `up.sh` requests.
- `docker exec` bypasses the image ENTRYPOINT; prefix commands with `/entrypoint.sh` to get
  `ros2` on PATH.
- The upstream `autodrive_devkit.Dockerfile` lacks `foxglove_bridge`; `sim/devkit.Dockerfile`
  is that file plus the bridge and an entrypoint. Built against upstream commit `3ca34c2`.
