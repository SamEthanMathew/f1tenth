#!/usr/bin/env python3
"""Select the AutoDRIVE sim camera view: `setview.py drivers_eye|birds_eye|gods_eye|dashcam|rearcam|trackcam [--display :7]`.
Opens the ≡ menu, reads the camera label by template match (sim/view_templates/), clicks the
toggle until the requested view is up, closes the menu. Also `setview.py current` just reports."""
import subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MENU, TOGGLE = (63, 37), (195, 508)                    # 1600x900 window
ORDER = ["drivers_eye", "birds_eye", "gods_eye", "dashcam", "rearcam", "trackcam"]   # the toggle cycles in this order
disp = sys.argv[sys.argv.index("--display") + 1] if "--display" in sys.argv else ":7"
py = sys.executable


def shot() -> np.ndarray:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "x11grab", "-video_size", "1600x900",
                    "-i", disp, "-frames:v", "1", "/tmp/setview_shot.png"], check=True, env={"DISPLAY": disp})
    return np.asarray(Image.open("/tmp/setview_shot.png").convert("L")).astype(float)


def click(x, y):
    subprocess.run([py, str(HERE / "xclick.py"), str(x), str(y)], check=True, env={"DISPLAY": disp}); time.sleep(0.8)


TPL = {n: np.asarray(Image.open(HERE / "view_templates" / f"{n}.png")).astype(float) for n in ORDER}


def menu_open(img) -> bool:                             # the IP-address text box is pure white when the menu is open
    box = img[145:165, 120:280]                         # (the sky can reach ~215, the box is 255)
    return box.mean() > 245


def current(img) -> str:
    crop = img[490:530, 100:330] > 230                  # the panel is translucent: match the white (255) text only;
    return min(ORDER, key=lambda n: ((TPL[n] > 230) != crop).sum())   # the god's-eye floor shows through at ~205


want = sys.argv[1]
subprocess.run([py, str(HERE / "xclick.py"), "focus", "AutoDRIVE Simulator"], env={"DISPLAY": disp})   # clicks are dropped without focus
for attempt in range(3):
    img = shot()
    if not menu_open(img):
        click(*MENU); img = shot()
    cur = current(img)
    if want != "current":
        for _ in range(len(ORDER)):
            if cur == want:
                break
            click(*TOGGLE); img = shot(); cur = current(img)
    click(*MENU)                                        # close the menu
    if want == "current" or cur == want:
        break
    time.sleep(1.0)
print(cur)
if want != "current" and cur != want:
    sys.exit(f"could not select {want} (got {cur})")
