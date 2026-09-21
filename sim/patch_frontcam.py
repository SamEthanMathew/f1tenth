#!/usr/bin/env python3
"""Move the RoboRacer sim's published camera from the tail to the nose (where the LIDAR is) and
enlarge its render texture (and make it sRGB so the published frame is as bright as the
screen). Edits a COPY of the Unity build with UnityPy; the upstream checkout
is never touched. Defaults model a RealSense D435 colour stream (69x42 deg) at 640x360.

  python3 sim/patch_frontcam.py --src ~/AutoDRIVE-RoboRacer-Sim-Racing --dst ~/autodrive_sim_frontcam \
      [--pos 0 0.16 0.13] [--pitch-deg 5] [--vfov 42] [--size 640 360]
Then: AUTODRIVE_DIR=~/autodrive_sim_frontcam sim/up.sh
"""
import argparse, math, shutil
from pathlib import Path
import UnityPy

CAM_PATH_ID = 967        # Roboracer/Sensors/Cameras/Preview  (renders to RT 410 = the published image)
RT_PATH_ID = 410         # "RoboRacer 1 Camera" render texture, 192x108 stock

p = argparse.ArgumentParser()
p.add_argument("--src", default="/usr1/home/semathew/AutoDRIVE-RoboRacer-Sim-Racing")
p.add_argument("--dst", default="/usr1/home/semathew/autodrive_sim_frontcam")
p.add_argument("--pos", type=float, nargs=3, default=[0.0, 0.16, 0.13], help="x right, y up, z forward (m), car frame")
p.add_argument("--pitch-deg", type=float, default=5.0, help="downward pitch")
p.add_argument("--vfov", type=float, default=60.0, help="vertical FOV deg (16:9 -> ~92 horizontal). D435 colour would be 42 (~69 h); wider keeps both walls in view in the hairpins")
p.add_argument("--size", type=int, nargs=2, default=[640, 360])
p.add_argument("--no-srgb", action="store_true", help="keep the stock linear render texture (published image ~gamma-2.2 dark)")
a = p.parse_args()

src, dst = Path(a.src), Path(a.dst)
if not dst.exists():
    print(f"copying {src} -> {dst} ..."); shutil.copytree(src, dst, symlinks=True)
D = dst / "autodrive_simulator" / "Data"
env = UnityPy.load(str(D / "level0"), str(D / "sharedassets0.assets"))
done = set()
for obj in env.objects:
    if obj.type.name == "Camera" and obj.path_id == CAM_PATH_ID:
        cam = obj.read()
        go = cam.m_GameObject.read()
        tr = [c.read() for c in go.m_Components if c.type.name == "Transform"][0]
        print("before:", go.m_Name, tr.m_LocalPosition, tr.m_LocalRotation, "fov", cam.field_of_view)
        tr.m_LocalPosition.x, tr.m_LocalPosition.y, tr.m_LocalPosition.z = a.pos
        h = math.radians(a.pitch_deg) / 2
        tr.m_LocalRotation.x, tr.m_LocalRotation.y, tr.m_LocalRotation.z, tr.m_LocalRotation.w = math.sin(h), 0.0, 0.0, math.cos(h)
        tr.save()
        cam.field_of_view = float(a.vfov); cam.save()
        done.add("cam")
    if obj.type.name == "RenderTexture" and obj.path_id == RT_PATH_ID:
        rt = obj.read(); print("before RT:", rt.m_Name, rt.m_Width, rt.m_Height)
        rt.m_Width, rt.m_Height = a.size
        if not a.no_srgb:
            rt.m_SRGB = True     # stock RT is linear while the project is sRGB-displayed: the published frame came out ~gamma-2.2 dark
        rt.save(); done.add("rt")
assert done == {"cam", "rt"}, done
for name, f in env.files.items():
    out = D / Path(name).name
    data = f.save(); out.write_bytes(data); print("wrote", out, len(data))
print(f"patched. run:  AUTODRIVE_DIR={dst} sim/up.sh")
