#!/usr/bin/env python3
"""The sim starts in Low Quality (no lighting) after every launch; flip it to High Quality.
Opens the ≡ menu, template-matches the quality label, clicks it if it says Low, closes the menu."""
import subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent; disp = sys.argv[1] if len(sys.argv) > 1 else ":7"
def shot():
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "x11grab", "-video_size", "1600x900", "-i", disp,
                    "-frames:v", "1", "/tmp/ensure_hq.png"], check=True, env={"DISPLAY": disp})
    return np.asarray(Image.open("/tmp/ensure_hq.png").convert("L")).astype(float)
def click(x, y):
    subprocess.run([sys.executable, str(HERE / "xclick.py"), str(x), str(y)], check=True, env={"DISPLAY": disp}); time.sleep(1.5)
img = shot()
if img[145:165, 120:280].mean() < 245:                     # menu closed -> open it
    click(63, 37); img = shot()
crop = img[572:608, 100:330]
tpl = {n: np.asarray(Image.open(HERE / "view_templates" / f"{n}.png")).astype(float) for n in ("low_quality", "high_quality")}
if min(tpl, key=lambda n: ((tpl[n] > 200) != (crop > 200)).sum()) == "low_quality":   # translucent panel: match text pixels only
    click(195, 590); time.sleep(3); print("switched to High Quality")
else:
    print("already High Quality")
click(63, 37)
