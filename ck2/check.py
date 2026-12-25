#!/usr/bin/env python3
"""Frames to check: finds, in a matte that is already keyed, the frames that stand out from their neighbours.
No AI. The measuring runs in the engine's Python (numpy + OpenCV, CPU only); the window imports judge(), which
needs neither, so another sensitivity doesn't read the video again.

  check.py measure JOB   JOB is a JSON file: {alpha, stamp, out, parts: [[first, last]] or none}. Writes `out`:
                         {stamp, count, scale, scores: [[area %, edge %, holes px², specks px²] a frame], where px² are
                          of the picture at `scale`, typical: [4],
                          cuts: [frame], boxes: {frame: [x, y, w, h] as parts of the picture}}

  check.py empty ALPHA   Says "empty" if there is nobody in any frame; stops at the first one with somebody, so it
                         takes a moment for a good key.

It is a suggestion, not a verdict. What it can't see: an edge that is bad in one corner only, a defect that lasts
three frames or more, a contour a little thinner while the subject moves fast, the first and the last frame of a
scene, holes and specks smaller than FLOOR."""
from __future__ import annotations

import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the window's own Python has neither: it only needs judge()
    cv2 = np = None

REASONS = ("area", "edge", "holes", "specks")
NOBODY = 2e-4                   # of the picture: less than this is noise
FLOOR = (.5, 2.0, 300.0, 50.0)  # never less than this: a walking person's area leaves its range by .5 % without any
                                # defect, and the holes of moving hair come and go up to 300 px²
K = 6.0                         # times what is typical (75th percentile) of the clip itself
SENSITIVITY = {"low": 2.0, "medium": 1.0, "high": 0.5}  # times the limits
SIZE = 1920                     # the radii and FLOOR are of a picture this wide; a bigger one is measured at this size


def judge(scores, typical, sensitivity: str = "medium") -> dict[int, tuple[str, float]]:
    """{frame: (reason, value)} of the frames worth a look. An area that shrank is negative."""
    limit = [SENSITIVITY[sensitivity] * max(f, K * t) for f, t in zip(FLOOR, typical)]
    found = {}
    for i, s in enumerate(scores):
        k = max(range(4), key=lambda k: abs(s[k]) / limit[k])
        if abs(s[k]) > limit[k]:
            found[i] = REASONS[k], s[k]
    return found


# ---------------------------------------------------------------- one frame, without its neighbours

def _disk(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def features(a):
    """[area; histogram of the half-transparent band (6 parts); loose islands (px²); length of the contour], which
    don't change when the picture only moves; and where the holes inside the subject and the islands are."""
    ff = cv2.copyMakeBorder((a >= .5).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ff, None, (0, 0), 2)  # the background that touches the frame's edge becomes 2
    core = cv2.erode((ff[1:-1, 1:-1] != 2).astype(np.uint8), _disk(20))  # away from the gaps between hairs
    # a gap counts whole (1), and more (2) where it is deep in the subject
    holes = np.where((a < .5) & (ff[1:-1, 1:-1] == 0), 1 + (core > 0), 0).astype(np.float32)
    vis = (a > .25).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(vis, _disk(15)), connectivity=8)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    specks = vis * ((lab != big) & (lab > 0))
    hist = np.histogram(a[(a > .02) & (a < .98)], bins=6, range=(.02, .98))[0].astype(np.float64)
    ff = (a >= .5).astype(np.uint8)
    contour = float((ff - cv2.erode(ff, np.ones((3, 3), np.uint8))).sum())
    return (float(a.sum()), hist, float(specks.sum()), contour), holes, specks


# ---------------------------------------------------------------- the clip

def outside(f, t: int):
    """How far frame t is out of the range of its 4 neighbours (2 on each side), without the neighbour most like it:
    that is what finds a defect of 2 frames. A step (a scene cut, something that comes in and stays) gives zero, so
    does a smooth change, and a defect doesn't spoil the good frame beside it."""
    if t in (0, len(f) - 1):
        return f[t] * 0  # shortcut: the first and the last frame aren't judged, compare with one side if it's missed
    idx = [i for i in (t - 2, t - 1, t + 1, t + 2) if 0 <= i < len(f)]
    v = np.stack([f[i] for i in idx])
    near = np.argmin(np.abs(v - f[t]), 0)
    d = 0
    for drop in range(len(idx)):
        rest = [i for j, i in enumerate(idx) if j != drop]
        if not (any(i < t for i in rest) and any(i > t for i in rest)):
            rest = idx  # one side would be empty
        r = np.stack([f[i] for i in rest])
        d = np.where(near == drop, np.maximum(r.min(0) - f[t], 0) + np.maximum(f[t] - r.max(0), 0), d)
    return d


def scores(feat, seen, pixels: int):
    """seen: what places() found of each frame, in px²: (less, if it is all along the edge; a whole piece less),
    (more, the same way), new holes, specks. A number that stands out must be seen in the picture too: legs that cross
    change the area without any defect.
    An almost empty picture counts as one with a small subject: 20 px of noise aren't 100 % of it."""
    area, hist, specks, contour = (np.array(x) for x in zip(*feat))
    soft = max(float(np.median(hist.sum(1))), pixels * .002)
    step = np.abs(np.diff(area))
    holes = np.array([s[2] for s in seen])
    res = []
    for t, (less, more, _, speck) in enumerate(seen):
        out = float(outside(area, t))
        grew = area[t] > np.median(area[max(0, t - 2):t + 3])
        thin, piece = more if grew else less
        # a piece that comes or goes; or the whole contour thinner or thicker by about half a pixel. In a fast pan that
        # isn't seen (the edge is elsewhere in each frame): there the area must leave its own rhythm
        beat = 1.5 * float(np.sort(step[max(0, t - 4):t + 4])[-3]) if len(step) > 3 else out  # a defect itself makes two steps
        whole = out if max(min(out, thin), out - beat) > .4 * contour[t] else 0
        a = max(min(out, piece), whole) / max(area[t], pixels * .02) * 100
        loose = float(outside(specks, t))
        res.append((a if grew else -a, float(outside(hist, t).max()) / soft * 100, float(outside(holes, t)),
                    min(loose, speck) if speck > .5 * loose else 0))
    return np.array(res)


def cuts(d, stays) -> list[int]:
    """Scene cuts. d: how much each frame differs from the one before; at a cut much more than around it. stays: how
    much the 2 frames after it differ from that one, at least; a defect of 2 frames goes away again."""
    at = lambda i: d[i] if 0 < i < len(d) else 0  # noqa: E731
    found, over = [], 0
    for i in range(1, len(d)):
        if d[i] > .02 and d[i] > 4 * max(at(i - 1), at(i + 1)):
            if stays[i] < .5 * d[i]:
                over = i + 2  # where it ends isn't a cut either
            elif i > over:
                found.append(i)
    return found


def places(five):
    """Where the middle one of 5 small frames has less, and where more, than its neighbours; the one neighbour most
    like it left out, as in outside()."""
    v, a = np.sort(np.stack([f for i, f in enumerate(five) if i != 2]), 0), five[2]
    return np.maximum(v[1] - a, 0), np.maximum(a - v[2], 0)


def box(m) -> list[float] | None:
    """Around what stands out in m, as parts of the picture."""
    m = cv2.blur(m, (5, 5))
    top = float(m.max())
    if top < .02:
        return None
    x, y, w, h = cv2.boundingRect((m > top / 2).astype(np.uint8))
    H, W = m.shape
    return [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)]


def measure(frames, pool, count: int = 0, say=lambda i, n: None, parts=None) -> dict:
    """frames: the mattes in order, float 0–1."""
    from refine import ahead
    feat, seen, boxes, diff, stays, last, scale = [], [], [], [], [], deque(maxlen=5), 1.0

    def one(a):
        nonlocal scale
        s = min(1.0, SIZE / max(a.shape))
        if s < 1:
            scale, a = s, cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        a = np.clip(a, 0, 1)
        h, w = a.shape
        f, holes, specks = features(a)
        quarter = lambda m: cv2.resize(m, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)  # noqa: E731
        return f, h * w, (quarter(a), quarter(holes), quarter(specks * np.float32(1)))

    def place():
        less, more = places([x[0] for x in last])
        # a hole is new when the neighbours have nothing open within 16 px of it: the gap under an arm moves and changes
        near = np.ones((9, 9), np.uint8)
        solid = np.sort(np.stack([cv2.erode(last[i][0], near) for i in (0, 1, 3, 4)]), 0)[1]
        n, lab = cv2.connectedComponents((last[2][1] > .3).astype(np.uint8))
        new = np.bincount(lab.ravel(), solid.ravel(), n) > .5 * np.bincount(lab.ravel(), minlength=n)
        new[0] = False
        holes, specks = np.maximum(last[2][1] - 1, 0) * new[lab], more * last[2][2]
        px = lambda m: float(m.sum()) * 16  # noqa: E731
        edge = cv2.morphologyEx(last[2][0], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > .3
        both = []
        for m in (less, more):
            piece = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            around = float((cv2.dilate(m, np.ones((5, 5), np.uint8))[edge] > .05).sum()) > .5 * edge.sum()
            both.append((px(m) if around else 0.0, px(piece), box(piece if px(piece) > .3 * px(m) else m)))
        seen.append((both[0][:2], both[1][:2], px(holes), px(specks)))
        boxes.append({"less": both[0][2], "more": both[1][2], "edge": box(less + more), "holes": box(holes),
                      "specks": box(specks)})
        stays.append(min(float(np.abs(last[i][0] - last[1][0]).mean()) for i in (3, 4)))

    for i, (f, pixels, small) in enumerate(ahead(pool, one, frames, 6)):
        feat.append(f)
        diff.append(float(np.abs(small[0] - last[-1][0]).mean()) if last else 0.0)
        last.extend([small] * (1 if last else 3))  # the ends stand in for the neighbours they don't have
        if len(last) == 5:
            place()
        say(i + 1, count)
    if not feat:
        raise SystemExit("[error] no frames")
    while len(seen) < len(feat):
        last.append(last[-1])
        if len(last) == 5:
            place()
    s, new = scores(feat, seen, pixels).round(3), cuts(diff, stays)
    for i in new:
        s[i - 1:i + 1] = 0  # the ends of a scene, like the ends of the clip: half of their neighbours show something else
    real = np.ones(len(s), bool)
    if parts:  # only these were keyed: the black between them says nothing about the clip, and each end is one of a scene
        real[:] = False
        for a, b in parts:
            real[a:b + 1] = True
            s[[a, min(b, len(s) - 1)]] = 0
        s[~real] = 0
        new = [i for i in new if real[i] and real[i - 1]]
    typical = np.percentile(np.abs(s[real]), 75, axis=0).tolist()
    empty = max(f[0] for f in feat) < NOBODY * pixels  # nobody in any frame, which no neighbour gives away
    return dict(count=len(feat), empty=empty, scale=scale, scores=s.tolist(), typical=typical, cuts=new,
                boxes={i: b for i, (why, v) in judge(s.tolist(), typical, "high").items()
                       if (b := boxes[i][why if why != "area" else "less" if v < 0 else "more"])})


def is_empty(path: str) -> bool:
    from refine import Clip, plane
    with ThreadPoolExecutor(2) as readers:
        return all(np.clip(plane(f), 0, 1).sum() < NOBODY * f.shape[0] * f.shape[1] for f in Clip(path).each(readers))


def main(job: dict):
    from refine import Clip, plane
    cv2.setNumThreads(1)  # the frames themselves run side by side
    clip, out = Clip(job["alpha"]), Path(job["out"])
    with ThreadPoolExecutor(2) as readers, ThreadPoolExecutor(4) as pool:  # half a machine: people work on meanwhile
        res = measure(map(plane, clip.each(readers)), pool, clip.n, lambda i, n: print(f"check {i}/{n}", flush=True),
                      job.get("parts"))
    part = out.with_name(out.name + ".part")
    part.write_text(json.dumps({"stamp": job["stamp"], **res}), encoding="utf-8")
    part.replace(out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["measure"] and len(sys.argv) == 3:
        main(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    elif sys.argv[1:2] == ["empty"] and len(sys.argv) == 3:
        print("empty" if is_empty(sys.argv[2]) else "filled")
    else:
        sys.exit(__doc__)
