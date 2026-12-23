#!/usr/bin/env python3
"""The Remove screen without the AI: the mask with what was painted by hand, the clean plate, and the picture put
together from the clip and what fills the hole. Runs in the engine's Python (numpy + OpenCV, CPU only); the window
and roto_worker.py use the bookkeeping at the top.

One function, Take.clean(), makes both the viewer's picture and the final file, so they can't differ.

  clean.py worker       one JSON command per line on stdin, one "@@" + JSON line per answer
      {cmd: frame, take, frame, view: clean|mask, out}  -> {ok, w, h, scale, ms, plate?}: raw RGBA, 8 bits, in `out`
      {cmd: write, take, format: same|mov|png, fps, out}  -> progress..., {ok, out, frames, ms}
      {cmd: shape, view: hint|garbage, mask, picture, width, grow, soften, limit, screen, out}
                            -> {ok, w, h, scale, ms}: what the Mask screen makes of a tracked mask (see shape())
      quit

`take` = {work, source, count, linear, track, strokes, method, first, last, grow, feather, grain, ramp,
          fill: folder of what the AI painted, plate: median|frame|image, at, image, light, align}
In `work`: masks/ (tracked), plate.npz (the clean plate) and fill/ (fill.json, pictures at the AI's size and the
mask each was made with). Strokes are {id, op: add|erase, at, first, last, off, follow, size, soft, points}, in pixels
of the full frame, and are kept apart from the tracked masks. What a stroke draws never changes under its id.

The clean plate is the median over time of the frames where a pixel isn't covered. It needs a camera that stands
still. What it can't do: shadows and light that change with the object, anything else that hides the background in
more than half of the frames."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
try:
    import cv2
    import numpy as np
except ImportError:  # the window's own Python has neither: it only needs the bookkeeping
    cv2 = np = None

RAMP = 12        # most frames that a redone range is mixed over at each end
SEEN = 3         # a pixel seen clean in fewer frames than this has no background to speak of
SAMPLES = 25     # frames the median of a pixel is made of, spread over the ones where it is seen
SHAKE = 0.75     # px the picture may move before the camera counts as moving


# ---------------------------------------------------------------- bookkeeping (no numpy)

def strokes_at(strokes: list[dict], i: int) -> list[dict]:
    return [s for s in strokes if s["first"] <= i <= s["last"] and i not in s.get("off", ())]


def mask_key(track: str, strokes: list[dict], i: int) -> str:
    """Changes when the mask of frame i does: tracked again, or painted."""
    return hashlib.md5(" ".join([track, *(s["id"] for s in strokes_at(strokes, i))]).encode()).hexdigest()[:12]


def load_fill(folder: Path) -> dict:
    """{frames: {"12": {f, m, g, l, k, r, e?, old?}}, ...}: file, method, grow, lines, mask key, run; e: how far the
    frame is inside a range that was redone, old: what it had before."""
    try:
        d = json.loads((Path(folder) / "fill.json").read_text(encoding="utf-8"))
        return d if isinstance(d.get("frames"), dict) else {"frames": {}}
    except (OSError, ValueError, AttributeError):
        return {"frames": {}}


def to_fill(fill: dict, take: dict, method: str, lines: int, first: int, last: int) -> list[int]:
    """The frames of the range that have no fill made with these settings and this mask."""
    out = []
    for i in range(first, last + 1):
        e = fill["frames"].get(str(i))
        if not e or [e["m"], e["g"], e["l"], e["k"]] != [method, take["grow"], lines,
                                                         mask_key(take["track"], take["strokes"], i)]:
            out.append(i)
    return out


def spans(frames: list[int]) -> list[tuple[int, int]]:
    """[3, 4, 5, 9] -> [(3, 5), (9, 9)]"""
    out: list[tuple[int, int]] = []
    for i in frames:
        out[-1:] = [(out[-1][0], i)] if out and i == out[-1][1] + 1 else [*out[-1:], (i, i)]
    return out


def join(frames: dict, new: dict, start: int, end: int):
    """Puts the new pictures of a block in. start..end is what is being redone: where the frame beside it has another
    run's picture, the first frames keep what they had, of that same run if they still know it, to be mixed."""
    for key, e in new.items():
        i, cur = int(key), frames.get(key)
        d, side = min((i - start + 1, str(start - 1)), (end - i + 1, str(end + 1)))
        beside = frames.get(side)
        if cur and beside and d <= RAMP and beside["r"] != e["r"]:
            old = cur["old"] if cur["r"] != beside["r"] and cur.get("old", cur)["r"] == beside["r"] else cur
            e.update(e=d, old={k: v for k, v in old.items() if k not in ("old", "e")})
    frames.update(new)


def save_fill(folder: Path, fill: dict):
    part = folder / "fill.part"
    part.write_text(json.dumps(fill), encoding="utf-8")
    part.replace(folder / "fill.json")
    used = {x["f"] for e in fill["frames"].values() for x in (e, e.get("old")) if x}
    for f in folder.glob("[0-9]*.png"):
        if f.name.removesuffix(".png").removesuffix(".mask") not in used:
            f.unlink()


if cv2 is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from refine import Clip, _blur, _grow, ahead, reply, screen8, to_linear, to_srgb


# ---------------------------------------------------------------- masks

def draw_stroke(m, s: dict, k: float, dx=0.0, dy=0.0):
    """A stroke of the brush (or the eraser) on the mask m, which is k times the full frame. Solid in the middle, and
    over its soft part down to nothing."""
    r = max(s["size"] / 2 * k, .5)
    pts = (np.array(s["points"], np.float32) + (dx, dy)) * k - .5
    h, w = m.shape
    x0, y0 = np.maximum(np.floor(pts.min(0) - r - 1), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(pts.max(0) + r + 2), (w, h)).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    pad = int(r) + 2  # the line itself may lie outside the frame
    line = np.full((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), 255, np.uint8)
    p = np.round(pts - (x0 - pad, y0 - pad)).astype(np.int32)
    cv2.polylines(line, [np.concatenate([p, p[-1:]])], False, 0, 1)
    d = cv2.distanceTransform(line, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[pad:pad + y1 - y0, pad:pad + x1 - x0]
    f = np.clip((r - d) / max(r * s["soft"], 1.0) + (0 if r * s["soft"] >= 1 else .5), 0, 1).astype(np.float32)
    part = m[y0:y1, x0:x1]
    m[y0:y1, x0:x1] = np.minimum(part, 1 - f) if s["op"] == "erase" else np.maximum(part, f)


def cover(m, grow: float, feather: float = 0.0):
    """How much of the new picture shows: all of it up to `grow` px around the mask, then less over `feather` px.
    It fades outwards only, so nothing of the object comes back however soft the seam is."""
    hard = m >= .5
    if not hard.any():
        return m
    d = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    a = np.clip((grow + feather - d) / max(feather, 1.0) + (feather < 1), 0, 1)
    return np.maximum(a * a * (3 - 2 * a), m)


def shape(prob, size, grow: float, soften: float, limit: float = .5):
    """A tracked mask (uint8, SAM's probability) -> float 0..1 at `size` (w, h): cut at `limit`, then grown or shrunk,
    then made soft. The hint, the garbage matte and their previews all come from here."""
    m = (cv2.resize(prob, tuple(size), interpolation=cv2.INTER_LINEAR) >= limit * 256).astype(np.uint8) * 255
    return np.clip(_blur(_grow(m, grow).astype(np.float32) / 255, soften), 0, 1)


def screen_fill(img, keep, screen: str):
    """(colour, "green" or "blue"): the median of the screen outside the area to keep. img: float32 RGB."""
    outside = img[keep < 0.01]
    if outside.shape[0] < 64:
        outside = img.reshape(-1, 3)
    r, g, b = outside[:, 0], outside[:, 1], outside[:, 2]
    if screen == "auto":
        screen = "green" if np.median(g - np.maximum(r, b)) >= np.median(b - np.maximum(r, g)) else "blue"
    ch = 1 if screen == "green" else 2
    others = [c for c in (0, 1, 2) if c != ch]
    sel = outside[(outside[:, ch] > outside[:, others[0]] * 1.15) & (outside[:, ch] > outside[:, others[1]] * 1.15)]
    if sel.shape[0] < 64:
        sel = outside
    return np.median(sel, axis=0).astype(np.float32), screen


def box_of(on, margin: int):
    """Only where the object passes: the rest of the picture is never touched."""
    ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if not len(ys):
        return None
    h, w = on.shape
    return (max(0, int(ys[0]) - margin), min(h, int(ys[-1]) + margin + 1),
            max(0, int(xs[0]) - margin), min(w, int(xs[-1]) + margin + 1))


# ---------------------------------------------------------------- pictures

def compose(src, new, a, gain=1.0, noise=None):
    """src and new: float, sRGB or linear, without a ceiling. Only where a > 0 does anything change."""
    new = new * gain if noise is None else new * gain + noise
    a = a[..., None]
    return np.where(a > 0, src * (1 - a) + new * a, src).astype(np.float32)


def median(stack):
    """Median over the first axis that leaves NaN out; NaN where there is nothing else."""
    def part(rows):
        s = np.sort(stack[:, rows], 0)  # NaN goes to the end
        n = (~np.isnan(s)).sum(0)
        pick = lambda k: np.take_along_axis(s, np.maximum(k, 0)[None], 0)[0]  # noqa: E731
        return (pick((n - 1) // 2) + pick(n // 2)) / 2
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(part, (slice(y, y + 65536) for y in range(0, stack.shape[1], 65536)))))


def close_holes(im):
    """Pixels without a value (NaN) take the colour around them: nothing true, but no hole either."""
    bad = np.isnan(im[..., 0])
    if not bad.any():
        return im
    if bad.all():
        return np.zeros_like(im)
    h, w = bad.shape
    ok = (~bad).astype(np.float32)
    size = max(1, w // 2), max(1, h // 2)
    num = cv2.resize(np.where(bad[..., None], 0, im).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(ok, size, interpolation=cv2.INTER_AREA)[..., None]
    num = num.reshape(*den.shape[:2], -1)  # OpenCV drops a single channel
    small = close_holes(np.where(den > 0, num / np.maximum(den, 1e-6), np.nan).astype(np.float32))
    return np.where(bad[..., None], cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).reshape(im.shape), im)


def light(im, ref, where):
    """How much brighter each channel of a frame is than in `ref`, where the object never is. Something else that
    moves there is left out."""
    a, b = im[where], ref[where]
    if len(a) < 500:
        return np.ones(3, np.float32)
    some = slice(None, None, len(a) // 20000 + 1)
    first = np.median(a[some], 0) / np.maximum(np.median(b[some], 0), 1e-3)
    d = np.abs(a - b * first).mean(1)
    keep = d <= 3 * np.median(d[some]) + 1e-6
    a, b = a[keep].mean(0), b[keep].mean(0)
    return np.where(b > 1e-3, np.clip(a / np.maximum(b, 1e-3), .5, 2), 1).astype(np.float32)


def half(im, m, linear: bool):
    """Grey at half size with the object (m) smoothed away, for moved()."""
    g = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).mean(-1)
    g = to_srgb(np.clip(g, 0, 1)) if linear else g.astype(np.float32)
    m = cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return close_holes(np.where(m, np.nan, g)[..., None].astype(np.float32))[..., 0]


def moved(a, b) -> tuple[float, float, float]:
    """(x, y, how sure 0..1): how far picture b is from a, in pixels of the full frame."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (x, y), sure = cv2.phaseCorrelate(a, b, win)
    x, y = (v * 2 - cv2.getOptimalDFTSize(n) % 2 for v, n in ((x, a.shape[1]), (y, a.shape[0])))  # OpenCV's bias
    return x, y, sure


def shift(im, d, flags=None, border=None):
    return cv2.warpAffine(im, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (im.shape[1], im.shape[0]),
                          flags=cv2.INTER_LANCZOS4 if flags is None else flags,
                          borderMode=cv2.BORDER_REFLECT if border is None else cv2.BORDER_CONSTANT,
                          borderValue=border or 0)


class Grain:
    """Even noise as coarse as the clip's, the same for the same frame every time."""

    def __init__(self, h: int, w: int, coarse: float):
        self.tile = np.random.default_rng(0).standard_normal((h + 256, w + 256, 3), dtype=np.float32)
        if coarse > .05:
            self.tile = cv2.GaussianBlur(self.tile, (0, 0), coarse)
            self.tile /= self.tile.std()

    def at(self, i: int, box):
        dy, dx = np.random.default_rng(i).integers(0, 256, 2)
        y0, y1, x0, x1 = box
        return self.tile[dy + y0:dy + y1, dx + x0:dx + x1]


def grain_of(d, ok):
    """(strength of each channel, coarseness) of the noise in the difference d of two pictures of the same thing."""
    sigma = [float(np.median(np.abs(d[..., c][ok])) * 1.4826) if ok.any() else 0.0 for c in range(3)]
    g = d.mean(-1)
    top = 3 * float(np.median(np.abs(g[ok]))) * 1.4826 if ok.any() else 0
    pair = ok[:, 1:] & ok[:, :-1] & (np.abs(g[:, 1:]) < top) & (np.abs(g[:, :-1]) < top)
    if not pair.any() or top <= 0:
        return sigma, 0.0
    r = float((g[:, 1:][pair] * g[:, :-1][pair]).mean() / max((g[:, :-1][pair] ** 2).mean(), 1e-12))
    return sigma, float(np.sqrt(-1 / (4 * np.log(min(r, .9))))) if r > .05 else 0.0  # a blur of s gives r = exp(-1/4s²)


# ---------------------------------------------------------------- one clip

class Take:
    def __init__(self, t: dict, clip=None, plate=None):
        self.t, self.work = t, Path(t["work"])
        self.clip = clip or open_clip(t["source"])
        self.linear, self.n = bool(t.get("linear")) and self.clip.exr, t["count"]
        self.w, self.h = self.clip.w, self.clip.h
        self._plate, self._middle, self._grain = plate, {}, None

    # ---- mask

    def _center(self, i: int):
        """Of the tracked mask, in pixels of the full frame; None where there is none."""
        if i not in self._middle:
            m = cv2.imread(str(self.work / "masks" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
            c = cv2.moments((m >= 128).astype(np.uint8), True) if m is not None else {"m00": 0}
            self._middle[i] = (c["m10"] / c["m00"] * self.w / m.shape[1], c["m01"] / c["m00"] * self.h / m.shape[0]) \
                if c["m00"] else None
        return self._middle[i]

    def mask(self, i: int, w=0, h=0, base: str | None = None):
        """What was tracked and what was painted: float 0..1."""
        w, h = w or self.w, h or self.h
        im = cv2.imread(str(base or self.work / "masks" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) if base != "" else None
        m = np.zeros((h, w), np.float32) if im is None else \
            (cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR) >= 128).astype(np.float32)
        for s in strokes_at(self.t["strokes"], i):
            dx = dy = 0.0
            if s["follow"] and i != s["at"] and (a := self._center(s["at"])):
                b = self._center(i)
                if b is None:
                    continue  # the object it goes with isn't there
                dx, dy = b[0] - a[0], b[1] - a[1]
            draw_stroke(m, s, w / self.w, dx, dy)
        return m

    # ---- the clean plate

    def _plate_key(self) -> str:
        t = self.t
        src = self.clip.stamp(0)
        k = [src, t["plate"], t["light"], t["align"], self.linear, self._margin()]
        if t["plate"] == "image":
            k += [t["image"], os.stat(t["image"]).st_mtime_ns if t["image"] and Path(t["image"]).is_file() else 0]
        elif t["plate"] == "frame":
            k += [t["at"]]
        return json.dumps([*k, t["track"], t["strokes"]])

    def _margin(self) -> int:
        """Room around the object for "live": the plate is made again only when the edge goes further out."""
        return next((m for m in (40, 120) if self.t["grow"] + self.t["feather"] <= m - 4), 320)

    def plate(self, progress=lambda i, n: None, make=True) -> dict | None:
        key, f = self._plate_key(), self.work / "plate.npz"
        if self._plate is None or self._plate["key"] != key:
            self._plate, self._grain = None, None
            try:
                with np.load(f, allow_pickle=False) as z:
                    if str(z["key"]) == key:
                        self._plate = {k: z[k] for k in z.files}
                        self._plate.update(key=key, box=tuple(int(v) for v in z["box"]), info=json.loads(str(z["info"])))
            except (OSError, ValueError, KeyError):
                pass
            if self._plate is None and make:
                self._plate = self._make_plate(progress)
                self._plate["key"] = key
                part = f.with_name(f"plate.{os.getpid()}.npz")
                try:
                    np.savez(part, **{**self._plate, "info": json.dumps(self._plate["info"])})
                    part.replace(f)
                except OSError as e:  # no room, or another process reads it: it is only there to save time
                    print(f"[clean] the plate was not kept: {e}", flush=True)
                    part.unlink(missing_ok=True)
        return self._plate

    def _covers(self, pool):
        """Every frame's mask, 8 px wider (SAM's masks leave a rim of the object), at the size of the tracked masks."""
        k = min(1.0, 1280 / max(self.w, self.h))
        w, h = round(self.w * k), round(self.h * k)
        r = int(8 * k) + 1
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        return [c for c in pool.map(lambda i: np.packbits(cv2.dilate((self.mask(i, w, h) > .05).astype(np.uint8), disk)),
                                    range(self.n))], (h, w)

    def _make_plate(self, progress) -> dict:
        t, t0, n = self.t, time.perf_counter(), self.n
        kind, align = t["plate"], bool(t["align"])
        steps = n * (2 if align else 1)
        with ThreadPoolExecutor(8) as pool:
            packed, (h, w) = self._covers(pool)
            open_ = lambda i: np.unpackbits(packed[i], count=h * w).reshape(h, w)  # noqa: E731
            union = np.zeros((h, w), np.uint8)
            for i in range(n):
                union |= open_(i)
            if not union.any():
                raise ValueError("the mask is empty on every frame")
            at = min(max(0, t["at"] or 0), n - 1) if kind == "frame" else 0
            if kind == "image":
                ref = self._still(t["image"])
            else:
                ref = self.rgb(self.clip.read(at))
            both = lambda i: open_(i) if kind == "image" else open_(i) | open_(at)  # noqa: E731
            gauge = lambda i, im: (half(ref, both(i), self.linear), half(im, both(i), self.linear))  # noqa: E731
            d, lost = np.zeros((n, 2), np.float32), 0
            if align:
                for i, im in enumerate(self._frames(pool)):
                    d[i] = moved(*gauge(i, im))[:2]
                    if i % 10 == 0:
                        progress(i, steps)
                    if np.abs(d[i]).max() > 60:  # lost: such a camera doesn't shake, it moves
                        d[i] = 0
                        lost += 1
                union[:] = 0
                for i in range(n):
                    c = shift(open_(i), -d[i] * w / self.w, cv2.INTER_NEAREST, 1)
                    union |= c
                    packed[i] = np.packbits(c)
            full = cv2.resize(union, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
            box = box_of(full, self._margin() + (int(np.abs(d).max()) + 1 if align else 0))
            y0, y1, x0, x1 = box
            roi = np.s_[y0:y1, x0:x1]
            hole = full[roi] > 0
            up = lambda i: cv2.resize(open_(i), (self.w, self.h), interpolation=cv2.INTER_NEAREST)[roi] > 0  # noqa: E731
            never = ~hole
            # The camera: 12 frames are enough to tell, wherever it goes.
            looks, drift = set(np.linspace(0, n - 1, min(n, 13)).astype(int).tolist()), []
            info = {}
            if kind == "median":
                # Only the pixels that can be needed, as one row; the rest stays without a value.
                need = np.flatnonzero(cover(full[roi].astype(np.float32), self._margin()) > 0)
                pick = lambda i: cv2.resize(open_(i), (self.w, self.h), interpolation=cv2.INTER_NEAREST)[roi].ravel()[need] == 0  # noqa: E731
                count = sum(1 - open_(i).astype(np.int32) for i in range(n))
                count = cv2.resize(count.astype(np.float32), (self.w, self.h), interpolation=cv2.INTER_NEAREST)[roi].ravel()[need]
                # shortcut: where the object passes over all of a frame bigger than 4K, fewer samples (1.5 GB at most)
                k = max(5, min(SAMPLES, n, (3 << 29) // (len(need) * 12)))
                stack = np.full((k, len(need), 3), np.nan, np.float32)
                found = np.zeros(len(need), np.int32)
                every, last = np.maximum(count / k, 1), np.full(len(need), -1, np.int32)
                for i, im in enumerate(self._frames(pool)):
                    if i in looks:
                        drift.append(self._look(*gauge(i, im)))
                    free = pick(i)
                    slot = (found / every).astype(np.int32)
                    take = np.flatnonzero(free & (slot > last) & (slot < k))
                    if len(take):
                        part = (shift(im, -d[i]) if align else im)[roi]
                        g = light(part[::2, ::2], ref[roi][::2, ::2], never[::2, ::2]) if t["light"] else 1
                        stack[slot[take], take] = part.reshape(-1, 3)[need[take]] / g
                        last[take] = slot[take]
                    found += free
                    if i % 10 == 0:
                        progress(steps - n + i, steps)
                plate, seen = np.full((hole.size, 3), np.nan, np.float32), np.zeros(hole.size, np.int32)
                plate[need], seen[need] = median(stack), found
                plate, seen = plate.reshape(*hole.shape, 3), seen.reshape(hole.shape)
                del stack
            else:
                plate = ref[roi].copy()
                seen = np.full(hole.shape, n, np.int32) if kind == "image" else np.where(up(at), 0, n)
                for i in sorted(looks):
                    drift.append(self._look(*gauge(i, self.rgb(self.clip.read(i)))))
                    progress(steps, steps)
            blind = hole & (seen < min(SEEN, n))
            if kind == "frame":
                plate[blind] = np.nan  # the object itself is there
            known = np.isfinite(plate[..., 0])
            plate = close_holes(plate)
            info.update(unseen=round(100 * float(blind.sum()) / float(hole.sum()), 1),
                        area=round(100 * hole.size / (self.w * self.h)),
                        drift=round(self._steady(drift), 1), lost=lost, frames=n)
            p = dict(plate=plate, blind=blind, never=never, box=box, d=d, ref=ref[roi][::2, ::2], info=info)
            # the clip's own grain: what a few frames differ from the plate by
            noises = []
            for i in np.linspace(0, n - 1, min(n, 5)).astype(int).tolist():
                im = self.rgb(self.clip.read(i))
                im = (shift(im, -d[i]) if align else im)[roi]
                g = light(im[::2, ::2], p["ref"], never[::2, ::2]) if t["light"] else 1
                noises.append(grain_of(im / g - plate, ~up(i) & ~blind & known))
            by = lambda k: np.median([f[k] for f in noises], 0)  # noqa: E731
            # a single frame has grain of its own, which counts twice in the difference and stays under the new one
            p["sigma"] = np.array(by(0), np.float32) / (2 if kind == "frame" else 1)
            p["coarse"] = np.float32(by(1))
            info["seconds"] = round(time.perf_counter() - t0, 1)
        return p

    @staticmethod
    def _steady(drift) -> float:
        """How far the camera went, in px: the look that is far from the first frame in the 3rd farthest place, so
        that one bad measurement doesn't count."""
        d = sorted((v for v in drift if v is not None), reverse=True)
        return d[min(2, len(d) - 1)] if d else 0.0

    @staticmethod
    def _look(a, b):
        """How far this frame is from the reference, by its four quarters: a zoom or a turn moves them differently.
        None: nothing in the picture to hold on to."""
        (h, w), found = a.shape, []
        for ys in (slice(0, h // 2), slice(h - h // 2, h)):
            for xs in (slice(0, w // 2), slice(w - w // 2, w)):
                x, y, sure = moved(a[ys, xs].copy(), b[ys, xs].copy())
                if sure > .15:
                    found.append(float(np.hypot(x, y)))
        return float(np.median(found)) if found else None

    def _still(self, path: str):
        """A picture of the empty set as the plate."""
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path else None
        if im is None:
            raise ValueError("can't read the background picture")
        top = {"uint8": 255, "uint16": 65535}.get(im.dtype.name, 1)
        im = (np.repeat(im[..., None], 3, 2) if im.ndim == 2 else im[..., 2::-1]).astype(np.float32) / top
        if im.shape[:2] != (self.h, self.w):
            im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA if im.shape[1] > self.w else cv2.INTER_CUBIC)
        exr = str(path).lower().endswith(".exr")
        return to_linear(im) if self.linear and not exr else to_srgb(np.clip(im, 0, 1)) if exr and not self.linear else im

    @staticmethod
    def rgb(im):
        return np.repeat(im[..., None], 3, 2) if im.ndim == 2 else im

    def _frames(self, pool):
        """All frames in order; the number has to be the one that was tracked."""
        n, each = 0, self.clip.each(pool)
        with ThreadPoolExecutor(1) as one:  # the next frame is read while this one is worked on
            for im in ahead(one, lambda _: next(each, None), range(self.n + 1), 4):
                if im is not None:
                    n += 1
                    if n <= self.n:
                        yield self.rgb(im)
        if n != self.n:
            raise ValueError(f"the clip has {self.clip.n if n > self.n else n} frames but {self.n} were tracked: press Reload clip and track again")

    # ---- the result

    def clean(self, i: int, src, a=None):
        """Frame i without the object. src: the clip's own frame, float RGB."""
        t = self.t
        if t["method"] == "plate":
            return self._from_plate(i, src) if t["first"] <= i <= t["last"] else src
        e = self.fill["frames"].get(str(i))
        if not e:
            return src
        new = self._from_fill(i, src, e)
        if e.get("old") and e["e"] <= t["ramp"]:  # into what was there before
            w = e["e"] / (t["ramp"] + 1)
            new = self._from_fill(i, src, e["old"]) * (1 - w) + new * w
        return new.astype(np.float32)

    def _put(self, i, src, a, box, new, gain, sigma, coarse):
        y0, y1, x0, x1 = box
        roi = np.s_[y0:y1, x0:x1]
        noise = None
        if self.t["grain"] > 0 and max(sigma) > 0:
            if self._grain is None or self._grain[0] != coarse:
                self._grain = coarse, Grain(self.h, self.w, coarse)
            noise = self._grain[1].at(i, box) * (np.array(sigma, np.float32) * self.t["grain"])
            if self.linear:  # noise of the light, not below black
                noise = np.maximum(noise, -new * .9)
        out = src.copy()
        out[roi] = compose(src[roi], new, a[roi], gain, noise)
        return out

    def _from_plate(self, i, src):
        a = cover(self.mask(i), self.t["grow"], self.t["feather"])
        if not a.any():
            return src
        p = self.plate()
        y0, y1, x0, x1 = p["box"]
        d, new, never, ref = p["d"][i], p["plate"], p["never"][::2, ::2], p["ref"]
        im = src
        if d.any():
            im = shift(src, -d)
            new = shift(new, d)
        gain = light(im[y0:y1:2, x0:x1:2], ref, never) if self.t["light"] else 1.0
        return self._put(i, src, a, p["box"], new, gain, p["sigma"], float(p["coarse"]))

    def _from_fill(self, i, src, e):
        d = Path(self.t["fill"])
        im = cv2.imread(str(d / f"{e['f']}.png"), cv2.IMREAD_COLOR)
        m = cv2.imread(str(d / f"{e['f']}.mask.png"), cv2.IMREAD_GRAYSCALE)
        if im is None or m is None:
            raise ValueError(f"the filled picture of frame {i + 1} is missing")
        a = cover(cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255,
                  e["g"], self.t["feather"])
        box = box_of(a > 0, 0)
        if box is None:
            return src
        y0, y1, x0, x1 = box
        new = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_CUBIC)[y0:y1, x0:x1, ::-1].astype(np.float32) / 255
        if self.linear:
            new = to_linear(new)
        return self._put(i, src, a, box, new, 1.0, self.fill.get("sigma", (0, 0, 0)), self.fill.get("coarse", 0.0))

    @property
    def fill(self) -> dict:
        f = Path(self.t["fill"]) / "fill.json"
        st = f.stat().st_mtime_ns if f.is_file() else 0
        if getattr(self, "_fill", (None,))[0] != st:
            self._fill = st, load_fill(f.parent)
        return self._fill[1]

    def own_grain(self):
        """(sigma, coarseness) without a plate: two neighbours in the middle of the clip, where the mask isn't. What
        moves makes them differ more, so the finest detail of one frame is the ceiling."""
        i = self.n // 2
        a, b = (self.rgb(self.clip.read(k)) for k in (i, max(0, i - 1)))
        ok = cv2.dilate(np.maximum(self.mask(i), self.mask(max(0, i - 1))), np.ones((33, 33))) < .05
        s1, c1 = grain_of((a - b) / np.float32(np.sqrt(2)), ok)
        s2, c2 = grain_of(a - cv2.GaussianBlur(a, (0, 0), 2), ok)
        return (s1, c1) if 0 < sum(s1) <= sum(s2) or not sum(s2) else (s2, c2)

    # ---- what is drawn over the picture where the mask is edited

    def overlay(self, i: int, base: str | None):
        """RGBA at the size of the viewer's frames: tracked in green with a dashed outline, painted in blue with a
        dotted one, without a background in red."""
        k = min(1.0, 1280 / self.w)
        w, h = round(self.w * k), round(self.h * k)
        full = self.mask(i, w, h, base)
        strokes, self.t["strokes"] = self.t["strokes"], []
        try:
            auto = self.mask(i, w, h, base)
        finally:
            self.t["strokes"] = strokes
        out = np.zeros((h, w, 4), np.float32)
        for a, color in ((np.minimum(full, auto), (61, 220, 132)), (np.where(auto > .5, 0, full), (79, 163, 255))):
            out[..., :3] = np.where(a[..., None] > 0, np.float32(color), out[..., :3])
            out[..., 3] = np.maximum(out[..., 3], a * 110)
        p = self.plate(make=False) if self.t["method"] == "plate" and self.t["plate"] != "image" else None
        if p is not None and p["info"]["unseen"] > 0:
            big = np.zeros((self.h, self.w), np.uint8)
            y0, y1, x0, x1 = p["box"]
            big[y0:y1, x0:x1] = p["blind"]
            blind = (cv2.resize(big, (w, h), interpolation=cv2.INTER_NEAREST) > 0) & \
                (cover(full, self.t["grow"] * k, self.t["feather"] * k) > 0)
            out[blind] = 255, 60, 60, 170
        out = np.ascontiguousarray(out.astype(np.uint8))
        for a, color, on, off in ((auto, (255, 213, 79, 255), 9, 5), (np.where(auto > .5, 0, full), (255, 255, 255, 255), 2, 4)):
            for c in cv2.findContours((a > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                for s in range(0, len(c), on + off):
                    cv2.polylines(out, [c[s:s + on]], False, color, 2, cv2.LINE_8)
        return out


def open_clip(path: str) -> Clip:
    clip = Clip(path)
    if clip.files is not None:  # as the screen lists them: the most frequent kind, without the hints beside them
        files = [f for f in clip.files if "_alphahint" not in f.name.lower() and "framehint" not in f.name.lower()]
        kinds = [f.suffix.lower() for f in files]
        clip.files = [f for f in files if f.suffix.lower() == max(set(kinds), key=kinds.count)]
        clip.n, clip.exr = len(clip.files), bool(clip.files) and clip.files[0].suffix.lower() == ".exr"
        clip.h, clip.w = clip.read(0).shape[:2]
    return clip


# ---------------------------------------------------------------- the whole clip

def clip_writer(srcp: Path, kind: str, outp: Path, w: int, h: int, fps: str = "", png: bool = False):
    """(write(i, float32 RGB), close()): ProRes 4444 for a video, else one frame per source frame (EXR stays EXR, the
    rest becomes 16-bit PNG). fps: of a sequence that becomes a video. png: PNG whatever the source is."""
    if kind == "video":
        st = {"r_frame_rate": fps, "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "iec61966-2-1"} \
            if fps else json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=r_frame_rate,color_space,color_primaries,color_transfer", "-of", "json", str(srcp)],
                capture_output=True, text=True).stdout)["streams"][0]
        # Keep the source's colour tags: untagged HD would be read back with the wrong matrix.
        tags = []
        matrix = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601",
                  "bt2020nc": "bt2020"}.get(st.get("color_space"))
        if matrix:
            keep = "".join(f":{opt}={st[key]}" for opt, key in (("color_primaries", "color_primaries"),
                                                                ("color_trc", "color_transfer"))
                           if st.get(key, "unknown") != "unknown")
            tags = ["-vf", f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv444p10le,"
                           f"setparams=colorspace={st['color_space']}{keep}"]
        outp.parent.mkdir(parents=True, exist_ok=True)
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le",
             "-s", f"{w}x{h}", "-framerate", st.get("r_frame_rate", "24/1"), "-i", "pipe:0", *tags,
             "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuv444p10le",
             str(outp)], stdin=subprocess.PIPE)

        def write(i, img):
            enc.stdin.write((np.clip(img, 0, 1) * 65535).round().astype(np.uint16).tobytes())

        def close():
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {outp.name}")
        return write, close
    exts = {".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}  # as roto_worker reads them
    srcs = open_clip(str(srcp)).files if png and srcp.is_dir() else \
        sorted(p for p in srcp.iterdir() if p.suffix.lower() in exts) if srcp.is_dir() else None
    if outp.exists():
        for old in outp.iterdir():
            old.unlink()
    outp.mkdir(parents=True, exist_ok=True)

    def write(i, img):
        p = srcs[i] if srcs else Path(f"{srcp.stem}_{i:06d}.png")
        bgr = np.ascontiguousarray(img[..., ::-1])
        if p.suffix.lower() == ".exr" and not png:
            ok = cv2.imwrite(str(outp / p.name), bgr.astype(np.float32))
        else:
            ok = cv2.imwrite(str(outp / (p.stem + ".png")), (np.clip(bgr, 0, 1) * 65535).round().astype(np.uint16))
        if not ok:
            raise RuntimeError(f"can't write into {outp}")
    return write, lambda: None


class Worker:
    KEEP = 1 << 30  # bytes of frames kept

    def __init__(self):
        self.last, self.clips, self.kept = None, {}, {}

    def take(self, t: dict) -> Take:
        """The clip and its plate stay from one command to the next."""
        src = Path(t["source"])
        key = t["source"], src.stat().st_mtime_ns
        if key not in self.clips:
            self.clips = {key: open_clip(t["source"])}
            self.kept.clear()
        old = self.last
        new = Take(t, self.clips[key], old._plate if old and old.t["work"] == t["work"] else None)
        if old and old.w == new.w and old.h == new.h:
            new._grain = old._grain
            if old.t["track"] == t["track"] and old.t["work"] == t["work"]:
                new._middle = old._middle
        self.last = new
        return new

    def source(self, take: Take, i: int):
        k = take.clip.stamp(i)
        if k not in self.kept:
            im = take.rgb(take.clip.read(i))
            while self.kept and (len(self.kept) + 1) * im.nbytes > self.KEEP:
                self.kept.pop(next(iter(self.kept)))
            self.kept[k] = im
        return self.kept[k]

    def do_frame(self, m):
        t0, take, i = time.perf_counter(), self.take(m["take"]), m["frame"]
        if not 0 <= i < take.n:
            return dict(ok=False, error="no frame")
        more = {}
        if m["view"] == "mask":
            im = take.overlay(i, m.get("base"))
        else:
            if take.t["method"] == "plate":
                more["plate"] = take.plate(lambda d, n: reply(progress=d, total=n))["info"]
            c = take.clean(i, self.source(take, i))
            im = np.dstack([screen8(c, take.linear), np.full(c.shape[:2], 255, np.uint8)])
        im.tofile(m["out"])
        return dict(ok=True, w=im.shape[1], h=im.shape[0], scale=1.0, ms=round((time.perf_counter() - t0) * 1000), **more)

    def do_shape(self, m):
        t0, prob = time.perf_counter(), cv2.imread(m["mask"], cv2.IMREAD_GRAYSCALE)
        pic = cv2.imread(m["picture"], cv2.IMREAD_COLOR)
        if prob is None or pic is None:
            return dict(ok=False, error="no frame")
        k = min(1.0, 1280 / pic.shape[1])
        w, h = (round(v * k) for v in pic.shape[1::-1])
        px = w / m["width"]  # radii are pixels of the clip
        a = shape(prob, (w, h), m["grow"] * px, m["soften"] * px, m["limit"])
        im = np.full((h, w, 4), 255, np.uint8)
        if m["view"] == "hint":
            im[..., :3] = (a * 255 + .5).astype(np.uint8)[..., None]
        else:
            img = cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
            fill, _ = screen_fill(img, a, m["screen"])
            im[..., :3] = ((img * a[..., None] + fill * (1 - a[..., None])) * 255 + .5).astype(np.uint8)
        im.tofile(m["out"])
        return dict(ok=True, w=w, h=h, scale=k, ms=round((time.perf_counter() - t0) * 1000))

    def do_write(self, m):
        t0, take, out = time.perf_counter(), self.take(m["take"]), Path(m["out"])
        video = m["format"] == "mov"
        fps = "" if take.clip.files is None else str(m["fps"])
        write, close = clip_writer(take.clip.path, "video" if video else "frames", out, take.w, take.h, fps,
                                   m["format"] == "png")
        curve = take.linear and m["format"] != "same"  # a video or a PNG isn't linear
        if take.t["method"] == "plate":
            take.plate(lambda d, n: reply(progress=d, total=2 * n))
        cv2.setNumThreads(1)  # the frames themselves run side by side

        def one(a):
            i, im = a
            c = take.clean(i, im)
            c = to_srgb(np.clip(c, 0, 1)) if curve else c
            if not video:
                write(i, c)
            return c
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(4) as readers, ThreadPoolExecutor(workers) as pool:
            if take.t["grain"] > 0:
                take.clean(take.t["first"], take.rgb(take.clip.read(take.t["first"])))  # the grain is made once
            for i, c in enumerate(ahead(pool, one, enumerate(take._frames(readers)), workers + 2)):
                if video:
                    write(i, c)
                if i % 5 == 0:
                    reply(progress=i + 1, total=take.n)
        close()
        return dict(ok=True, out=str(out), frames=take.n, ms=round((time.perf_counter() - t0) * 1000))


def worker():
    w = Worker()
    reply(ready=True, device="CPU", torch="-")
    for line in sys.stdin:
        m = json.loads(line)
        if m["cmd"] == "quit":
            break
        try:
            reply(**getattr(w, "do_" + m["cmd"])(m))
        except Exception as e:
            traceback.print_exc()
            reply(ok=False, error=str(e))


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker()
    else:
        sys.exit(__doc__)
