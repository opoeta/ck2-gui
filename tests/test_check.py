"""Frames to check, on made-up mattes: what must be found, and what must not. No AI, no card.
Run with the engine's Python: <engine>/venv/Scripts/python.exe tests/test_check.py"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.path.insert(0, str(ROOT / "ck2"))
import check as C  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

H, W, N = 1080, 1920, 40
cv2.setNumThreads(1)


def person(x, swing=0.0, grow=1.0):
    """Head, body, an arm that leaves a gap, two legs that cross: soft edges. In units of 2 px."""
    a = np.zeros((H, W), np.uint8)
    at = lambda dx, y: (int(round((x + dx * grow) * 32)), int(round((300 + (y - 300) * grow) * 32)))  # noqa: E731
    line = lambda p, q, w: cv2.line(a, p, q, 255, int(2 * w * grow), cv2.LINE_AA, 4)  # noqa: E731
    cv2.circle(a, at(0, 90), int(45 * 32 * grow), 255, -1, cv2.LINE_AA, 4)
    line(at(0, 170), at(0, 300), 110)
    line(at(50, 160), at(110, 230), 26)
    line(at(110, 230), at(50, 300), 26)
    for s in (1, -1):
        line(at(0, 310), at(s * 90 * np.sin(swing), 500), 44)
    return cv2.GaussianBlur(a, (0, 0), 2.0).astype(np.float32) / 255


SCENES = {
    "still": lambda i: person(400),
    "walk": lambda i: person(200 + 11 * i, i / 8),
    "pan": lambda i: person(40 + 24 * i),
    "zoom": lambda i: person(450, .5, .7 + .012 * i),
    "comes in": lambda i: person(-160 + 9 * i, i / 20),
    "leaves": lambda i: person(560 + 16 * i, .4),
    "empty": lambda i: np.zeros((H, W), np.float32),
    "cut, then a zoom": lambda i: person(300, .4) if i < 20 else person(650, .9, .3 + .02 * i),
    "cut": lambda i: person(300, .4) if i < 20 else person(650, .9, .7),
}


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def thin(a, _):
    return cv2.erode(a, disk(1))


def noisy(a, r):
    soft = (a > .02) & (a < .98)
    return np.where(soft, np.clip(a + r.standard_normal(a.shape).astype(np.float32) * .3, 0, 1), a)


def spot(where, radius, value):
    def make(a, r):
        ys, xs = np.nonzero(cv2.erode(where(a).astype(np.uint8), disk(24)))
        k = r.integers(len(ys))
        return cv2.circle(a.copy(), (int(xs[k]), int(ys[k])), radius, value, -1)
    return make


def no_head(a, _):
    y, x = np.nonzero(a > .5)
    a = a.copy()
    a[:y.min() + 120] = 0
    return a


DEFECTS = {"thin": (thin, "area", (8,)), "two thin": (thin, "area", (30, 31)), "a piece gone": (no_head, "area", (24,)),
           "hole": (spot(lambda a: a > .95, 14, 0.0), "holes", (12,)),
           "speck": (spot(lambda a: a < .02, 8, .8), "specks", (16,)), "noise": (noisy, "edge", (35,))}


def run(frames, **kw):
    with ThreadPoolExecutor(4) as pool:
        r = C.measure(iter(frames), pool, **kw)
    json.dumps(r)
    assert r["count"] == len(r["scores"]) == len(frames)
    return r


def test_rule():
    """What the comparison with the neighbours promises, in numbers."""
    one = lambda f: [float(C.outside(np.asarray(f, float), t)) for t in range(len(f))]  # noqa: E731
    assert max(one([1.0] * 10 + [5.0] * 10)) == 0  # a step: a cut, something that comes in and stays
    assert max(one(np.arange(20.0) ** 1.5)[1:-1]) == 0  # a smooth change
    peak = [1.0] * 20
    peak[9] = peak[10] = 3.0
    assert one(peak)[9:11] == [2, 2]  # a defect of two frames
    trend = np.arange(20.0) * 3
    trend[9] -= 10
    assert [i for i, v in enumerate(one(trend)) if v > 0] == [9]  # the good frame beside it isn't blamed
    assert C.cuts([0, 0, .3, 0, 0], [.3] * 5) == [2] and C.cuts([0, 0, .3, .3, 0], [.3] * 5) == []  # a defect: there and back
    assert C.cuts([0, 0, .3, 0, .3, 0, 0], [0, 0, .01, .3, .3, 0, 0]) == []  # the same, of 2 frames
    # a clip that is restless by itself has higher limits, and the sensitivity moves them
    s = [[0, 0, 0, 0], [-1.2, 0, 0, 0], [0, 0, 700, 60]]
    assert C.judge(s, [0] * 4) == {1: ("area", -1.2), 2: ("holes", 700)}
    assert C.judge(s, [0] * 4, "low") == {1: ("area", -1.2), 2: ("holes", 700)}
    assert C.judge(s, [.3, 0, 0, 0]) == {2: ("holes", 700)} and set(C.judge(s, [.3, 0, 100, 5], "high")) == {1, 2}


def test_clean():
    for name, make in SCENES.items():
        r = run([make(i) for i in range(N)])
        found = C.judge(r["scores"], r["typical"])
        assert not found, (name, found)
        assert r["cuts"] == ([20] if name.startswith("cut") else []), (name, r["cuts"])


def test_parts():
    """Ranges with black between them: the black isn't a cut, and the clip's own rhythm is that of the ranges."""
    gap = np.zeros_like(SCENES["walk"](0))
    r = run([SCENES["walk"](i) if i < 16 or i > 30 else gap for i in range(N)], parts=[[0, 15], [31, N - 1]])
    assert not C.judge(r["scores"], r["typical"]) and r["cuts"] == [] and max(r["typical"]) > 0, r


def test_defects():
    for name in ("still", "walk"):
        good = [SCENES[name](i) for i in range(N)]
        bad, want = list(good), {}
        for k, (make, reason, where) in DEFECTS.items():
            for t in where:
                bad[t] = make(good[t], np.random.default_rng(t))
                if (name, k) != ("walk", "two thin"):  # legs that open and close change the area more than that
                    want[t] = k, reason
        r = run(bad)
        found = C.judge(r["scores"], r["typical"])
        missed = {t: w for t, w in want.items() if t not in found}
        assert not missed, (name, missed, [r["scores"][t] for t in missed])
        assert set(found) <= set(want), (name, {t: found[t] for t in found if t not in want})
        for t, (k, reason) in want.items():
            if k in ("noise", "two thin"):  # what changes most isn't always the same thing
                continue
            assert found[t][0] == reason, (name, k, found[t])
            # the place: around what was changed
            x, y, w, h = r["boxes"][t]
            ys, xs = np.nonzero((d := np.abs(bad[t] - good[t])) > d.max() / 2)
            assert x - .02 <= np.median(xs) / W <= x + w + .02 and y - .02 <= np.median(ys) / H <= y + h + .02, (name, k)
        assert found[24][1] < 0 and len(C.judge(r["scores"], r["typical"], "low")) <= len(found) \
            <= len(C.judge(r["scores"], r["typical"], "high"))


def test_gaps():
    """A gap that moves and grows, as between a leg and a suitcase, is nothing; a hole beside it is."""
    def scene(i):
        a = cv2.rectangle(np.zeros((H, W), np.float32), (400, 200), (1300, 900), 1.0, -1)
        return cv2.rectangle(a, (500 + 9 * i, 300), (530 + 12 * i, 420 + 9 * i), 0.0, -1)
    good = [scene(i) for i in range(N)]
    r = run(good)
    assert not C.judge(r["scores"], r["typical"], "high")
    good[14] = cv2.circle(good[14], (1150, 700), 15, 0.0, -1)
    r = run(good)
    assert {t: v[0] for t, v in C.judge(r["scores"], r["typical"]).items()} == {14: "holes"}


def test_short_and_big():
    for n in (1, 2, 3):
        r = run([person(400)] * n)
        assert not C.judge(r["scores"], r["typical"], "high") and not r["cuts"]
    big = [cv2.resize(person(400), (3840, 2160))] * 6
    big[3] = cv2.circle(big[3].copy(), (1600, 900), 60, 0.0, -1)
    r = run(big)
    assert r["scale"] == .5 and C.judge(r["scores"], r["typical"])[3][0] == "holes"
    assert abs(r["scores"][3][2] / r["scale"] ** 2 / (np.pi * 60 ** 2) - 1) < .1  # px² of the picture itself


def test_files():
    """The command itself: a sequence and a video give the same frames, and the file is there only when it is whole."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "a_alpha_exr").mkdir()
        fr = [person(400) for _ in range(12)]
        fr[6] = DEFECTS["hole"][0](fr[6], np.random.default_rng(0))
        for i, a in enumerate(fr):
            assert cv2.imwrite(str(td / "a_alpha_exr" / f"alpha_{i:06d}.exr"), a)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                        "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv444p10le", str(td / "a_alpha.mp4")],
                       input=b"".join((a * 255 + .5).astype(np.uint8).tobytes() for a in fr), check=True)
        for src in ("a_alpha_exr", "a_alpha.mp4"):
            out = td / "r.json"
            (td / "job.json").write_text(json.dumps({"alpha": str(td / src), "stamp": [src, 1], "out": str(out)}))
            p = subprocess.run([sys.executable, str(ROOT / "ck2" / "check.py"), "empty", str(td / src)], capture_output=True, text=True)
            assert p.stdout.split() == ["filled"], p
            p = subprocess.run([sys.executable, str(ROOT / "ck2" / "check.py"), "measure", str(td / "job.json")],
                               capture_output=True, text=True)
            assert p.returncode == 0 and "check 12/12" in p.stdout, p.stderr
            r = json.loads(out.read_text())
            assert r["stamp"] == [src, 1] and list(C.judge(r["scores"], r["typical"])) == [6] and list(r["boxes"]) == ["6"]
            assert not list(td.glob("*.part"))
            out.unlink()


def test_empty():
    """A matte with nobody in any frame has no neighbour that stands out: it is told apart."""
    frames = [np.zeros((H, W), np.float32)] * 8
    assert run(frames)["empty"] and not C.judge(run(frames)["scores"], run(frames)["typical"])
    some = [f.copy() for f in frames]
    some[4][400:500, 800:900] = 1
    assert not run(some)["empty"]


def test_no_hint():
    """The engine's start-up hook: an empty matte is no hint (0), and with none at all the model decides (-1)."""
    import torch

    import empty_hints as E
    hint, q = torch.zeros(1, 3, 1, 64, 64), torch.full((1, 3), .95)
    assert E.drop_empty(hint, q).tolist() == [[-1] * 3]
    hint[0, 1, 0, 10:30, 10:30] = 1
    assert [round(v, 2) for v in E.drop_empty(hint, q)[0].tolist()] == [0, .95, 0]
    assert E.drop_empty(hint * 0, q * 0 - 1).tolist() == [[-1] * 3]


test_rule()
test_empty()
test_no_hint()
test_clean()
test_parts()
test_defects()
test_gaps()
test_short_and_big()
test_files()
print("ok")
