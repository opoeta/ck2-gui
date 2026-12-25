"""A hint from the screen's own colour, without AI: what isn't as green (or blue) as the point that was clicked is the
subject. Run by the engine's own Python; refine.py's worker draws a frame of it for the viewer.
    screen_hint.py JOB     JOB is a JSON file: {path, linear, color, strength, clean, out}; prints "hint i/n" """
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # before cv2 is imported
import cv2  # noqa: E402
import numpy as np  # noqa: E402

LEAST = 0.015  # how much more green than red and blue the point must be, 0 to 1; log footage has as little as 0.04


def spill(im, k: int):
    """How much more of colour k there is than of the other two."""
    a, b = (im[..., i] for i in range(3) if i != k)
    return im[..., k] - np.maximum(a, b)


def matte(im, color, strength: float, clean: float):
    """RGB as on the screen, 0 to 1 -> the hint, uint8. clean: specks and holes up to this many pixels, at 1080 lines."""
    color = np.asarray(color, np.float32)
    k = 2 if color[2] > color[1] else 1
    m = 1 - strength * spill(im, k) / max(LEAST, float(spill(color, k)))
    m = (np.clip((m - 0.1) / 0.8, 0, 1) * 255 + 0.5).astype(np.uint8)
    r = round(clean * im.shape[0] / 1080)
    return cv2.medianBlur(m, 2 * r + 1) if r else m


def main(job: dict):
    from refine import Source, VideoOut, ahead
    src = Source(job, False)
    clip, out = src.clip, Path(job["out"])
    if not clip.n:
        raise SystemExit("[error] no frames")
    first = src.read(0)
    cv2.setNumThreads(1)  # the frames themselves run side by side

    class GreyOut(VideoOut):  # 8 bits of grey as they are: 4 times as fast as the engine's kind of file
        def __init__(self):
            self.target, self.part = out, out.with_name(out.stem + ".part" + out.suffix)
            self.p = subprocess.Popen(
                ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s:v", "{1}x{0}".format(*first.shape),
                 "-r", getattr(clip, "rate", "24"), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                 "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black", str(self.part)], stdin=subprocess.PIPE)

        def put(self, _i, m):
            self.p.stdin.write(m.tobytes())

    writer = GreyOut()

    def one(im):
        return matte(src.fit(im), job["color"], job["strength"], job["clean"])

    try:
        with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            for i, m in enumerate(ahead(pool, one, clip.each(readers), 10)):
                writer.put(i, m)
                print(f"hint {i + 1}/{clip.n}", flush=True)
        writer.close()
    except BaseException:
        writer.abandon()
        raise
    writer.finish()


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
