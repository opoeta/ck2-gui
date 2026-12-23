"""Added by ck2-gui: gets the training pairs ready (frames out of videos) and checks them,
so a problem is named before the training starts.

    python prepare.py --original PATH --finished PATH --model DIR --resolution N --batch_size N"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def video_info(video: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=height,r_frame_rate,color_space,color_primaries,color_transfer",
                          "-of", "json", str(video)], capture_output=True, text=True, encoding="utf-8")
    streams = json.loads(out.stdout or "{}").get("streams")
    if not streams:
        raise SystemExit(f"[error] {video.name} isn't a video ffmpeg can read")
    return streams[0]


def matrix_of(info: dict) -> str:
    """The YUV matrix: the clip's tag, else the usual one for its size. Used to read and to write."""
    known = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt2020nc": "bt2020"}
    return known.get(info.get("color_space")) or ("bt709" if info.get("height", 0) >= 720 else "bt601")


def extract(video: Path, folder: Path):
    """One 8-bit PNG per frame, none dropped or repeated, so two clips pair up by number."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    print(f"Extracting the frames of {video.name}…", flush=True)
    vf = f"scale=in_color_matrix={matrix_of(video_info(video))},format=rgb24"
    if subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-fps_mode", "passthrough", "-vf", vf,
                       str(folder / "%06d.png")]).returncode:
        raise SystemExit(f"[error] ffmpeg couldn't read {video.name}")


def images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES)


def slices(size: int, resolution: int) -> int:
    """How many tiles train.py cuts along one side (overlap 0.25, as in base.yaml)."""
    stride = resolution - int(resolution * 0.25)
    return (size - resolution + stride - 1) // stride + 1


def check_pairs(original: Path, finished: Path, resolution: int, batch_size: int = 1) -> str | None:
    """Why these two folders can't be trained on (None = fine). Frames pair up by file name."""
    from PIL import Image
    a, b = ({p.name: p for p in images(d)} for d in (original, finished))
    if not a or not b:
        empty = original if not a else finished
        return f"No images in {empty} (PNG, JPEG, TIFF, BMP or WebP)"
    lonely = sorted(set(a) ^ set(b))
    if lonely:
        return (f"{len(lonely)} frames have no partner: both folders need the same file names "
                f"({len(a)} original, {len(b)} finished). For example: {', '.join(lonely[:3])}")
    tiles = 0
    for name in sorted(a):
        try:
            with Image.open(a[name]) as x, Image.open(b[name]) as y:
                size, other = x.size, y.size
        except OSError:
            return f"Can't read {name}: damaged or not an image"
        if size != other:
            return f"{name}: the original is {size[0]}×{size[1]}, the finished one {other[0]}×{other[1]}"
        if min(size) < resolution:
            return (f"{name} is {size[0]}×{size[1]}, smaller than the training size {resolution}. "
                    f"Use larger frames or a smaller size.")
        tiles += slices(size[0], resolution) * slices(size[1], resolution)
    if tiles < batch_size:  # train.py would loop forever without a single batch
        return f"Too few frames for batch size {batch_size}: add frames or lower the batch size"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--finished", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=1)
    a = ap.parse_args()
    folders = []
    for side, path in (("original", a.original), ("finished", a.finished)):
        if path.is_file():
            extract(path, a.model / f"frames_{side}")
            path = a.model / f"frames_{side}"
        if not path.is_dir():
            raise SystemExit(f"[error] {path} doesn't exist")
        folders.append(path)
    why = check_pairs(*folders, a.resolution, a.batch_size)
    if why:
        print(f"[error] {why}")
        return 1
    print(f"{len(images(folders[0]))} frame pairs are ready")
    return 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    sys.exit(main())
