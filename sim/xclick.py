#!/usr/bin/env python3
"""Tiny xdotool stand-in (XTest): `xclick.py X Y` clicks, `xclick.py type TEXT` types,
`xclick.py focus NAME` focuses the top-level window whose title/class starts with NAME."""
import sys, time
from Xlib import X, display
from Xlib.ext import xtest
d = display.Display()
def click(x, y):
    # step the pointer so SDL sees motion, then press/release with human-ish timing
    for i in range(1, 6):
        xtest.fake_input(d, X.MotionNotify, x=x - (5 - i) * 4, y=y); d.sync(); time.sleep(0.03)
    xtest.fake_input(d, X.MotionNotify, x=x, y=y); d.sync(); time.sleep(0.15)
    xtest.fake_input(d, X.ButtonPress, 1); d.sync(); time.sleep(0.12)
    xtest.fake_input(d, X.ButtonRelease, 1); d.sync(); time.sleep(0.1)
def type_text(s):
    for ch in s:
        ks = d.keysym_to_keycode(ord(ch))
        xtest.fake_input(d, X.KeyPress, ks); d.sync(); time.sleep(0.03)
        xtest.fake_input(d, X.KeyRelease, ks); d.sync(); time.sleep(0.03)
def focus(name):
    for w in d.screen().root.query_tree().children:
        cls = w.get_wm_class() or ()
        if name in (w.get_wm_name(), *cls) or any(str(c).startswith(name) for c in cls):
            w.set_input_focus(X.RevertToParent, X.CurrentTime); d.sync(); return
    sys.exit(f'no window named {name!r}')
if sys.argv[1] == 'type': type_text(sys.argv[2])
elif sys.argv[1] == 'focus': focus(sys.argv[2])
else: click(int(sys.argv[1]), int(sys.argv[2]))
