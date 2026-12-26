#!/usr/bin/env python3
"""Fine adjust: the matte and the colour of a clip that is already keyed, worked on without the AI.
Runs in the engine's Python (numpy + OpenCV, CPU only); the window itself only reads DEFAULT from here.

The input is the engine's "negative": alpha + fg (the foreground without despill). One function, refine(),
makes both the viewer's picture and the final files, so they can't differ. Radii are pixels of the full frame.

  refine.py worker       one JSON command per line on stdin, one "@@" + JSON line per answer
      {cmd: frame, alpha, fg, source, settings, frame, view: cutout|alpha, max, single, out}
                         -> {ok, w, h, scale, ms}: the frame as raw RGBA (straight alpha, sRGB) in the file `out`
      quit
  refine.py apply JOB    JOB is a JSON file: {alpha, fg, source, settings, linear, outputs: {alpha|cutout|fg: path},
                         record: path, note}. Writes new files; the engine's are never touched.

`source` (only for "restore source color") = {path, linear, count, mode}: the clip itself and the engine's range."""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
try:
    import cv2
    import numpy as np
    from cv2_paths import patch
    patch(cv2)
except ImportError:  # the window's own Python has neither: it only needs DEFAULT
    cv2 = np = None

# What the engine's own cutout has: despill 0.5 and nothing else.
DEFAULT = dict(
    temporal=0.0, specks=0.0, holes=0.0, black=0.0, white=1.0, gamma=1.0, grow=0.0, soften=0.0,
    screen="green", method="average", despill=0.5, keep=True, restore=0.0, inset=3.0, feather=7.0,
    extend=0.0, edge=0.0)
IMAGES = {".exr", ".png", ".jpg", ".jpeg"}


# ---------------------------------------------------------------- the maths (float32)

def _disk(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _grow(a, r: float):
    """Grey shrink (r < 0) or grow (r > 0); a fraction of a pixel mixes the two radii around it."""
    if abs(r) < 1e-4:
        return a
    op, r = cv2.dilate if r > 0 else cv2.erode, abs(r)
    n = int(r)
    lo = op(a, _disk(n)) if n else a
    return lo if r - n < 1e-4 else cv2.addWeighted(lo, 1 - (r - n), op(a, _disk(n + 1)), r - n, 0)


def _blur(a, radius: float):
    return cv2.GaussianBlur(a, (0, 0), radius / 2) if radius > 0.05 else a


def _clean(a, specks: float, holes: float):
    """Drops islands and fills holes smaller than these areas. What touches the frame's edge is no hole."""
    for on, area, conn, value in ((a > 0.05, specks, 8, 0.0), (a < 0.95, holes, 4, 1.0)):
        if area < 1:
            continue
        _, lab, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=conn)
        small = st[:, cv2.CC_STAT_AREA] < area
        if value:
            x, y, w, h = (st[:, i] for i in range(4))
            small &= (x > 0) & (y > 0) & (x + w < a.shape[1]) & (y + h < a.shape[0])
        small[0] = False  # everything else
        if small.any():
            a = np.where(small[lab], np.float32(value), a)
    return a


def refine_alpha(a, p, scale=1.0, prev=None, nxt=None):
    a = a.astype(np.float32, copy=True)
    if p["temporal"] > 0 and prev is not None and nxt is not None:
        d = cv2.max(cv2.absdiff(a, prev), cv2.absdiff(a, nxt))
        w = np.clip(1 - d / 0.25, 0, 1) * np.float32(p["temporal"])  # flicker is a small difference, movement a big one
        a = a * (1 - w) + (prev + nxt) * (0.5 * w)
    a = _clean(a, p["specks"] * scale * scale, p["holes"] * scale * scale)
    black, white = p["black"], max(p["white"], p["black"] + 1e-4)
    if black > 0 or white < 1:
        a = np.clip((a - black) * (1 / (white - black)), 0, 1)
    if abs(p["gamma"] - 1) > 1e-4:
        a = cv2.pow(a, 1 / p["gamma"])
    return np.clip(_blur(_grow(a, p["grow"] * scale), p["soften"] * scale), 0, 1)


def despill(fg, screen="green", method="average", strength=1.0, keep=True):
    """fg: RGB. The screen's channel is held to a limit made of the other two: their average (the engine's), the
    larger (gentler) or the smaller (stronger). keep gives what was taken back to the other two, half each."""
    if strength <= 0:
        return fg
    k = 1 if screen == "green" else 2
    i, j = (c for c in range(3) if c != k)
    a, b, c = fg[..., i], fg[..., j], fg[..., k]
    limit = (a + b) * 0.5 if method == "average" else cv2.max(a, b) if method == "soft" else cv2.min(a, b)
    spill = cv2.max(c - limit, 0) * strength
    out = fg.copy()
    out[..., k] = c - spill
    if keep:
        out[..., i], out[..., j] = a + spill * 0.5, b + spill * 0.5
    return out


def refine_color(fg, a, src, p, scale=1.0):
    """a: the matte after refine_alpha. The colour is never clipped: an EXR keeps its highlights."""
    if p["restore"] > 0 and src is not None:
        m = _blur(_grow((a > 0.995).astype(np.float32), -p["inset"] * scale), p["feather"] * scale)
        m = (m * np.float32(p["restore"]))[..., None]
        fg = fg * (1 - m) + src * m
    fg = despill(fg, p["screen"], p["method"], p["despill"], p["keep"])
    sigma = p["extend"] * scale
    if sigma > 0.05:
        inner = (a > 0.98).astype(np.float32)
        num = cv2.GaussianBlur(fg * inner[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(inner, (0, 0), sigma)
        fg = np.where(((a < 0.98) & (den > 0.02))[..., None], num / np.maximum(den, 1e-4)[..., None], fg)
    if abs(p["edge"]) > 1e-3:
        fg = fg * np.exp2(np.float32(p["edge"]) * (1 - a))[..., None]
    return fg.astype(np.float32, copy=False)


def refine(alpha, fg, src, p, scale=1.0, prev=None, nxt=None):
    a = refine_alpha(alpha, p, scale, prev, nxt)
    return a, refine_color(fg, a, src, p, scale)


def to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0) + 0.055) / 1.055, 2.4)).astype(np.float32)


def to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055).astype(np.float32)


# ---------------------------------------------------------------- frames

class Clip:
    """The frames of a folder or a video as float32: RGB, or one plane where the file has one."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._run, self._at, self._idle, self._lock = None, None, None, threading.Lock()
        self.files = sorted(f for f in self.path.iterdir() if f.suffix.lower() in IMAGES) if self.path.is_dir() else None
        if self.files is not None:
            self.n, self.exr = len(self.files), bool(self.files) and self.files[0].suffix.lower() == ".exr"
            return
        self.exr = False
        s = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration", "-of", "json", str(path)],
            capture_output=True, text=True, check=True).stdout)["streams"][0]
        rate = next((r for r in (s.get("avg_frame_rate"), s.get("r_frame_rate")) if r and not r.startswith("0")), "24/1")
        a, b = rate.split("/")
        self.rate, self.fps = rate, float(a) / float(b)
        self.w, self.h = int(s["width"]), int(s["height"])
        n = str(s.get("nb_frames"))
        self.n = int(n) if n.isdigit() else round(float(s.get("duration") or 0) * self.fps)

    def _open(self, *before, frames=None):
        # rgb48: the engine's videos have 10 bits, which cv2.VideoCapture would cut to 8
        return subprocess.Popen(
            ["ffmpeg", "-v", "error", *before, "-i", str(self.path), *(["-frames:v", str(frames)] if frames else []),
             "-map", "0:v:0", "-fps_mode", "passthrough", "-sws_flags", "bicubic+accurate_rnd+full_chroma_int",
             "-pix_fmt", "rgb48le", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def _next(self, p):
        data = p.stdout.read(self.w * self.h * 6)
        if len(data) < self.w * self.h * 6:
            return None
        return np.divide(np.frombuffer(data, "<u2").reshape(self.h, self.w, 3), np.float32(65535), dtype=np.float32)

    def stamp(self, i: int) -> tuple:
        f = self.files[i] if self.files is not None else self.path
        st = f.stat()
        return str(f), st.st_mtime_ns, st.st_size, i

    def read(self, i: int):
        if self.files is None:
            im = self._read_video(i)
        else:
            im = cv2.imread(str(self.files[i]), cv2.IMREAD_UNCHANGED)
            if im is not None:
                top = {"uint8": 255, "uint16": 65535}.get(im.dtype.name, 1)
                im = im[..., 2::-1] if im.ndim == 3 else im  # BGR(A) -> RGB
                im = np.ascontiguousarray(im, np.float32) / top if top > 1 else np.ascontiguousarray(im, np.float32)
        if im is None:
            raise RuntimeError(f"can't read frame {i + 1} of {self.path}")
        return im

    def _read_video(self, i: int):
        """One ffmpeg for each frame, but one for all of them while they are asked for in order: starting it takes
        longer than the rest of a frame, and the viewer plays them."""
        with self._lock:
            if self._run is None or i != self._at:
                self._stop()
                p = self._open("-ss", f"{max(0.0, (i - 0.4) / self.fps):.4f}",  # as the viewer does
                               frames=None if i == self._at else 1)
                im = self._next(p)
                if i == self._at:
                    self._run = p
                else:
                    p.stdout.close()
                    p.wait()
            else:
                im = self._next(self._run)
            self._at = i + 1
            if self._run is not None:
                if self._idle:
                    self._idle.cancel()
                self._idle = threading.Timer(1, self._leave)  # an open file can't be replaced on Windows
                self._idle.daemon = True
                self._idle.start()
            return im

    def _leave(self):
        with self._lock:
            if threading.current_thread() is self._idle:  # else a frame was read while this waited
                self._stop()

    def _stop(self):
        if self._run is not None:
            self._run.kill()
            self._run.wait()  # before its pipe closes, or it complains in the log
            self._run.stdout.close()
            self._run = None

    def each(self, pool, first=0):
        """All frames from `first` on, in order, read ahead."""
        if self.files is not None:
            yield from ahead(pool, lambda i: self.read(i), range(first, self.n))
            return
        p = self._open(*(["-ss", f"{(first - 0.4) / self.fps:.4f}"] if first else []))
        try:
            while (im := self._next(p)) is not None:
                yield im
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


def ahead(pool, fn, items, most=8):
    """fn(item) for each item, a few at a time in the pool; results in order."""
    todo = deque()
    for x in items:
        todo.append(pool.submit(fn, x))
        if len(todo) >= most:
            yield todo.popleft().result()
    while todo:
        yield todo.popleft().result()


def plane(im):
    return im if im.ndim == 2 else np.ascontiguousarray(im[..., 1])


class Source:
    """The clip itself, in the colour space of the engine's fg and with its first keyed frame as frame 0."""

    def __init__(self, d: dict, linear_out: bool):
        self.clip, self.linear, self.out = Clip(d["path"]), bool(d.get("linear")), linear_out
        self.first = d.get("first") or 0

    def fit(self, im):
        im = np.repeat(im[..., None], 3, 2) if im.ndim == 2 else im
        linear = self.linear and self.clip.exr
        if self.clip.exr and not linear:
            im = np.clip(im, 0, 1)
        return im if linear == self.out else to_linear(im) if self.out else np.clip(to_srgb(im), 0, 1)

    def read(self, i: int):
        return self.fit(self.clip.read(min(self.clip.n - 1, self.first + i)))


# ---------------------------------------------------------------- preview

class Worker:
    KEEP = 1 << 30  # bytes of frames kept

    def __init__(self):
        self.clips, self.kept, self.size = {}, OrderedDict(), 0
        self.reader = ThreadPoolExecutor(1)

    def clip(self, path, make=None):
        """Read again when the file or folder changed."""
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size, json.dumps(make) if make else "")
        if key not in self.clips:
            self.clips = {k: c for k, c in self.clips.items() if k[0] != path or k[3] != key[3]}
            self.clips[key] = Source(make, make["to_linear"]) if make else Clip(path)
        return self.clips[key]

    def _keep(self, key, make):
        if key not in self.kept:
            im = self.kept[key] = make()
            self.size += im.nbytes
            while self.size > self.KEEP and len(self.kept) > 1:
                self.size -= self.kept.popitem(last=False)[1].nbytes
        self.kept.move_to_end(key)
        return self.kept[key]

    def frame(self, stamp, read, scale):
        full = lambda: self._keep((stamp, 1), read)  # noqa: E731
        if scale == 1:
            return full()
        return self._keep((stamp, scale), lambda: cv2.resize(full(), None, fx=scale, fy=scale,
                                                             interpolation=cv2.INTER_AREA))

    def do_screen(self, m):
        """A frame of the clip with what the hint from the screen's colour leaves of it."""
        from screen_hint import matte
        s = self.clip(m["path"], dict(path=m["path"], linear=m["linear"], to_linear=False))
        if not 0 <= m["frame"] < s.clip.n:
            return dict(ok=False, error="no frame")
        v = matte(self.frame(s.clip.stamp(m["frame"]), lambda: s.read(m["frame"]), 1), m["color"], m["strength"], m["clean"])
        h, w = v.shape
        k = min(1.0, m["max"] / max(w, h)) if m.get("max") else 1.0
        v = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else v
        np.dstack([v, v, v, np.full_like(v, 255)]).tofile(m["out"])
        return dict(ok=True, w=v.shape[1], h=v.shape[0], scale=v.shape[1] / w)

    def do_frame(self, m):
        t0, p = time.perf_counter(), {**DEFAULT, **m["settings"]}
        alpha, fg, i = self.clip(m["alpha"]), self.clip(m["fg"]), m["frame"]
        if not 0 <= i < min(alpha.n, fg.n):
            return dict(ok=False, error="no frame")
        linear = fg.exr or bool(m.get("linear"))
        color = lambda: to_linear(fg.read(i)) if linear and not fg.exr else fg.read(i)  # noqa: E731
        key = (*fg.stamp(i), linear)
        if m["view"] != "alpha" and (key, 1) not in self.kept:
            color = self.reader.submit(color).result  # both files at once: reading is half of the time
        h, w = self.frame(alpha.stamp(i), lambda: plane(alpha.read(i)), 1).shape
        scale = min(1.0, m["max"] / max(w, h)) if m.get("max") else 1.0
        matte = lambda k: self.frame(alpha.stamp(k), lambda: plane(alpha.read(k)), scale)  # noqa: E731
        near = (None, None)  # frames of a test aren't neighbours
        if p["temporal"] > 0 and not m.get("single"):
            near = matte(max(0, i - 1)), matte(min(alpha.n - 1, i + 1))
        a = refine_alpha(matte(i), p, scale, *near)
        if m["view"] == "alpha":
            v = (a * 255 + 0.5).astype(np.uint8)
            im = np.dstack([v, v, v, np.full_like(v, 255)])
        else:
            src = None
            if p["restore"] > 0 and m.get("source"):
                s = self.clip(m["source"]["path"], {**m["source"], "to_linear": linear})
                if s.clip.n:
                    k = min(s.clip.n - 1, s.first + i)
                    src = self.frame((*s.clip.stamp(k), linear, s.linear), lambda: s.read(i), scale)
            c = refine_color(self.frame(key, color, scale), a, src, p, scale)
            im = np.dstack([screen8(c, linear), (a * 255 + 0.5).astype(np.uint8)])
        im.tofile(m["out"])
        return dict(ok=True, w=im.shape[1], h=im.shape[0], scale=im.shape[1] / w,
                    ms=round((time.perf_counter() - t0) * 1000))


_LUT = []


def screen8(c, linear: bool):
    """Colour to 8-bit sRGB, by table where it is linear."""
    if not linear:
        return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)
    if not _LUT:
        _LUT.append((to_srgb(np.linspace(0, 1, 65536, dtype=np.float32)) * 255 + 0.5).astype(np.uint8))
    return _LUT[0][(np.clip(c, 0, 1) * 65535 + 0.5).astype(np.uint16)]


def reply(**kw):
    sys.stdout.write("@@" + json.dumps(kw) + "\n")
    sys.stdout.flush()


def worker():
    w = Worker()
    reply(ready=True, device="CPU", torch="-")
    for line in sys.stdin:
        m = json.loads(line)
        if m["cmd"] == "quit":
            break
        try:
            reply(**(w.do_screen(m) if m.get("view") == "screen" else w.do_frame(m)))
        except Exception as e:
            traceback.print_exc()
            reply(ok=False, error=str(e))


# ---------------------------------------------------------------- the whole clip

def exr_type(f: Path) -> int:
    """OpenCV's flag for the pixel type of an EXR file: cv2.imread turns half into float without a word."""
    head = f.read_bytes()[:4096]
    at = head.index(b"channels\0chlist\0") + 20  # the names, and the attribute's size
    kind = struct.unpack_from("<i", head, head.index(b"\0", at) + 1)[0]
    return cv2.IMWRITE_EXR_TYPE_HALF if kind == 1 else cv2.IMWRITE_EXR_TYPE_FLOAT


class ExrOut:
    def __init__(self, target: Path, key: str, kind: int):
        self.target, self.key, self.kind = target, key, kind
        self.part = target.with_name(target.name + ".part")
        self.part.mkdir(parents=True, exist_ok=True)
        self._drop(self.part)

    def _drop(self, d: Path, first=0):
        """Only files this script names, never the folder's other content."""
        for f in d.iterdir():
            m = re.fullmatch(rf"{self.key}_(\d{{6,}})\.exr", f.name)
            if m and int(m[1]) >= first:
                f.unlink()

    def put(self, i: int, im):
        if self.kind == cv2.IMWRITE_EXR_TYPE_HALF:
            im = np.clip(im, -65504.0, 65504.0)
        im = im[..., [2, 1, 0, 3][:im.shape[2]]] if im.ndim == 3 else im
        if not cv2.imwrite(str(self.part / f"{self.key}_{i:06d}.exr"), np.ascontiguousarray(im),
                           [cv2.IMWRITE_EXR_TYPE, self.kind, cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP]):
            raise RuntimeError(f"can't write into {self.part}")

    def close(self):
        self.done = len(list(self.part.iterdir()))

    def finish(self):
        self.target.mkdir(exist_ok=True)
        for f in sorted(self.part.iterdir()):
            f.replace(self.target / f.name)
        self._drop(self.target, self.done)
        self.part.rmdir()

    def abandon(self):
        self._drop(self.part)
        self.part.rmdir()


class VideoOut:
    """Written with the settings of the engine's own writer (corridorkey/video_io.py): the same kind of file."""

    def __init__(self, target: Path, key: str, clip: Clip, linear: bool):
        self.target, self.four = target, key == "cutout"
        self.part = target.with_name(target.stem + ".part" + target.suffix)
        codec = ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"] if self.four else \
            ["-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv444p10le", "-crf", "12"]
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba64le" if self.four else "rgb48le",
             "-s:v", f"{clip.w}x{clip.h}", "-r", clip.rate, "-i", "pipe:0", "-an", *codec,
             "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "linear" if linear and self.four else "iec61966-2-1", "-movflags", "+write_colr",
             str(self.part)], stdin=subprocess.PIPE)

    def put(self, _i: int, im):
        im = np.repeat(im[..., None], 3, 2) if im.ndim == 2 else im
        self.p.stdin.write((np.clip(im, 0, 1) * 65535 + 0.5).astype("<u2").tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg could not write {self.part}")

    def finish(self):
        self.part.replace(self.target)

    def abandon(self):
        self.p.kill()
        self.p.wait()
        self.part.unlink(missing_ok=True)


def apply(job: dict):
    p, outs = {**DEFAULT, **job["settings"]}, {k: Path(v) for k, v in job["outputs"].items()}
    for k, t in outs.items():
        if "_refined" not in t.name or t in (Path(job["alpha"]), Path(job["fg"])):
            raise SystemExit(f"[error] not a name for an adjusted file: {t}")
    cv2.setNumThreads(1)  # the frames themselves run side by side
    alpha, fg = Clip(job["alpha"]), Clip(job["fg"])
    n = min(alpha.n, fg.n)
    if not n:
        raise SystemExit("[error] no frames")
    exr, linear = fg.exr, fg.exr or bool(job.get("linear"))
    src = Source(job["source"], linear) if p["restore"] > 0 and job.get("source") else None
    record = Path(job["record"])
    kind = exr_type(fg.files[0]) if exr else 0
    made = []

    def one(a):
        i, matte, color, plate, prev, nxt = a
        if linear and not exr:
            color = to_linear(color)
        matte, c = refine(matte, color, src.fit(plate) if src else None, p, 1.0, prev, nxt)
        out = {}
        for k in outs:
            if k == "fg" and linear and not exr:  # the engine's fg video is sRGB, whatever the cutout is
                out[k] = to_srgb(np.clip(c, 0, 1))
            else:
                out[k] = matte if k == "alpha" else c if k == "fg" else np.dstack([c, matte])
        if exr:
            for k, w in writers.items():
                w.put(i, out[k])
        return out

    def items():
        mattes, colors = map(plane, alpha.each(readers)), fg.each(readers)
        plates = src.clip.each(readers, src.first) if src else None
        prev = a = next(mattes)
        for i in range(n):
            nxt = next(mattes, a) if i < n - 1 else a
            yield i, a, next(colors), next(plates) if plates else None, prev, nxt
            prev, a = a, nxt

    try:
        writers = {}
        for k, t in outs.items():
            writers[k] = ExrOut(t, k, kind) if exr else VideoOut(t, k, fg, linear)
            made.append(writers[k])
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(workers) as pool:
            for i, out in enumerate(ahead(pool, one, items(), workers + 2)):
                if not exr:
                    for k, w in writers.items():
                        w.put(i, out[k])
                print(f"refine {i + 1}/{n}", flush=True)
        for w in made:
            w.close()
    except BaseException:
        for w in made:
            w.abandon()
        raise
    record.unlink(missing_ok=True)  # until every file is in place the clip counts as not applied
    for w in made:
        w.finish()
    record.write_text(json.dumps(job["note"], indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker()
    elif sys.argv[1:2] == ["apply"] and len(sys.argv) == 3:
        apply(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        sys.exit(__doc__)
