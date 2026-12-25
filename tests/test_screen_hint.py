"""The hint from the screen's colour, in the engine's Python: python tests/test_screen_hint.py (ffmpeg in PATH)"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CK2 = Path(__file__).resolve().parents[1] / "ck2"
sys.path.insert(0, str(CK2))
from screen_hint import matte  # noqa: E402

GREEN, LOG = (0.1, 0.7, 0.1), (0.28, 0.32, 0.275)  # LOG: the screen of a real log clip


def scene(screen):
    im = np.empty((108, 192, 3), np.float32)
    im[:] = screen
    im[30:80, 60:120] = (0.6, 0.4, 0.35)
    return im


for screen in (GREEN, LOG, (0.1, 0.1, 0.7)):
    m = matte(scene(screen), screen, 1.3, 0)
    assert m.dtype == np.uint8 and (m[30:80, 60:120] == 255).all() and m[:25].max() == 0 == m[:, :50].max(), screen
dark = scene(GREEN)
dark[:, 150:] = (0.07, 0.35, 0.07)  # a shadow on the screen: more strength takes it out
assert matte(dark, GREEN, 1.0, 0)[:, 160:].min() > 0 == matte(dark, GREEN, 3.0, 0)[:, 160:].max()
speck = scene(GREEN)
speck[5, 5] = (0.6, 0.4, 0.35)
assert matte(speck, GREEN, 1.3, 0)[5, 5] == 255 and matte(speck, GREEN, 1.3, 20)[5, 5] == 0

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    td = Path(td)
    clip, out, job = td / "é clip.mp4", td / "hint.mp4", td / "job.json"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=0x20B020:s=192x108:r=24,format=yuv444p", "-vf",
                    "drawbox=x=60:y=30:w=60:h=50:c=0xA06050:t=fill", "-frames:v", "12", str(clip)], check=True)
    job.write_text(json.dumps(dict(path=str(clip), linear=False, color=[.125, .69, .125], strength=1.3, clean=4, out=str(out))),
                   encoding="utf-8")
    r = subprocess.run([sys.executable, str(CK2 / "screen_hint.py"), str(job)], capture_output=True, text=True)
    assert r.returncode == 0 and "hint 12/12" in r.stdout, r.stderr
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    v = np.frombuffer(raw, np.uint8).reshape(12, 108, 192)  # every frame of the clip
    assert v[:, 40:70, 70:110].min() > 240 and v[:, :20].max() < 15
print("ok")
