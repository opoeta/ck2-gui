"""One picture for the engine, which reads frames as OpenEXR in full precision but PNG only in 8 bits.
Run by the engine's own Python (cli.py):
    still.py in PICTURE FRAME.exr       the same values, in float
    still.py out FOLDER PICTURE.png     the one scene-linear frame in FOLDER as a 16-bit sRGB PNG, straight alpha"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402


def read(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)  # cv2.imread fails on "é" on Windows
    if im is None:
        raise SystemExit(f"[error] can't read {path}")
    return im


def write(path, im):
    ok, data = cv2.imencode(Path(path).suffix, im)
    if not ok:
        raise SystemExit(f"[error] can't write {path}")
    data.tofile(path)


def to_frame(im):
    if im.dtype != np.float32:
        im = im.astype(np.float32) / np.iinfo(im.dtype).max
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return im[..., :3]


def to_picture(im):
    im = np.clip(im, 0, 1)
    if im.ndim == 3:  # a matte is no colour
        c = im[..., :3]
        im[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0031308) ** (1 / 2.4) - 0.055)
    return (im * 65535).round().astype(np.uint16)


if __name__ == "__main__":
    way, source, target = sys.argv[1:]
    if way == "in":
        write(target, to_frame(read(source)))
    else:
        write(target, to_picture(read(next(Path(source).glob("*.exr")))))
