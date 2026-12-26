"""The fine adjust's maths and files, on made-up frames: no AI, no card.
Run with the engine's Python: <engine>/venv/Scripts/python.exe tests/test_refine.py"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.path.insert(0, str(ROOT / "ck2"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import refine as R  # noqa: E402

SCRIPT = ROOT / "ck2" / "refine.py"
H, W, N = 90, 160, 5
rng = np.random.default_rng(1)


def plate(i=0):
    """A soft disc over a green spill, with values above 1 and below 0 as a scene-linear EXR has them."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.clip((32 - np.hypot(x - 70 - 3 * i, y - 45)) / 8 + 0.5, 0, 1)
    fg = np.dstack([0.5 + 0.4 * np.sin(x / 9), 0.7 + 0.5 * np.cos(y / 7), 0.3 + x / W]).astype(np.float32)
    fg[40:44, 60:70] = (2.5, 1.9, 3.1)
    fg[0, 0] = (-0.01, 0.2, 0.1)
    return a.astype(np.float32), fg


def p(**kw):
    return {**R.DEFAULT, "despill": 0.0, **kw}


def test_neutral():
    a, fg = plate()
    a2, c2 = R.refine(a, fg, None, p(), 1.0, a, a)
    assert np.array_equal(a2, a) and np.array_equal(c2, fg)


def test_despill():
    """0.5 is the engine's own despill; the blue screen is the green one with the two channels changed over."""
    _, fg = plate()
    sys.path.insert(0, str(Path(sys.executable).parents[2]))
    try:
        import torch
        from corridorkey.runtime import _despill_average_srgb_torch as engine
        theirs = lambda x, s: engine(torch.from_numpy(x).permute(2, 0, 1)[None], s)[0].permute(1, 2, 0).numpy()  # noqa: E731
    except ImportError:
        print("engine not importable: its formula instead")

        def theirs(x, s):
            sp = np.maximum(x[..., 1] - (x[..., 0] + x[..., 2]) / 2, 0)
            return x * (1 - s) + np.dstack([x[..., 0] + sp / 2, x[..., 1] - sp, x[..., 2] + sp / 2]) * s
    for s in (0.5, 0.8, 1.0):
        assert np.abs(R.despill(fg, strength=s) - theirs(fg, s)).max() <= 3e-4
    assert np.abs(R.refine_color(fg, plate()[0], None, R.DEFAULT) - theirs(fg, 0.5)).max() <= 3e-4
    blue = fg[..., [0, 2, 1]]
    for m in ("average", "soft", "strong"):
        g = R.despill(fg, "green", m, 1.0)
        assert np.allclose(R.despill(blue, "blue", m, 1.0)[..., [0, 2, 1]], g, atol=1e-6)
    out = R.despill(np.full((2, 2, 3), (0.1, 0.2, 0.9), np.float32), "blue", "average", 1.0)
    assert np.allclose(out[0, 0], (0.475, 0.575, 0.15), atol=1e-6)
    assert np.array_equal(R.despill(out, "green", strength=0), out)
    # the gentle limit takes less than the average, the strong one more; without "keep" the others stay
    left = [R.despill(fg, "green", m, 1.0, False)[..., 1].sum() for m in ("soft", "average", "strong")]
    assert left[0] > left[1] > left[2]
    assert np.array_equal(R.despill(fg, "green", "average", 1.0, False)[..., ::2], fg[..., ::2])


def test_controls():
    a, fg = plate()
    area = lambda **kw: float(R.refine_alpha(a, p(**kw)).sum())  # noqa: E731
    sizes = [area(grow=g) for g in (-3, -1.5, -1, -0.4, 0, 0.4, 1, 1.5, 3)]
    assert sizes == sorted(sizes) and len(set(sizes)) == 9, sizes
    assert abs(area(soften=4) - area()) < area() * 0.01 and not np.array_equal(R.refine_alpha(a, p(soften=4)), a)
    b = R.refine_alpha(a, p(black=0.2, white=0.8))
    assert b[a <= 0.2].max() == 0 and b[a >= 0.8].min() >= 1 - 1e-6
    assert area(gamma=1.5) > area() > area(gamma=0.7)
    dirty = a.copy()
    dirty[5:8, 5:8] = 0.8       # an island of 9 px
    dirty[44:46, 70:72] = 0.2   # a hole of 4 px
    c = R.refine_alpha(dirty, p(specks=20, holes=20))
    assert np.array_equal(c, np.where(dirty != a, a, dirty)) and np.array_equal(R.refine_alpha(dirty, p(specks=9, holes=4)), dirty)
    # flicker goes, movement stays
    near, far = np.clip(a - 0.05, 0, 1), np.zeros_like(a)
    assert np.abs(R.refine_alpha(a, p(temporal=1), 1, near, near)[45, 70] - near[45, 70]) < 0.02
    assert np.array_equal(R.refine_alpha(a, p(temporal=1), 1, far, far)[a == 1], a[a == 1])
    src = np.full_like(fg, 0.25)
    r = R.refine_color(fg, a, src, p(restore=1.0, inset=3, feather=4))
    assert np.allclose(r[45, 70], 0.25, atol=1e-3) and np.array_equal(r[a == 0], fg[a == 0])
    e = R.refine_color(fg, a, None, p(edge=1.0))
    assert np.allclose(e[a == 1], fg[a == 1]) and np.allclose(e[a == 0], fg[a == 0] * 2)
    x = R.refine_color(np.repeat(np.where(a > 0.98, np.float32(0.9), np.float32(0.1))[..., None], 3, 2), a, None, p(extend=3))
    assert x[(a > 0.5) & (a < 0.98)].min() > 0.8
    # half the size, half the radius: the preview of a drag is close to the frame it stands for
    small = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # noqa: E731
    q = p(grow=-1.6, soften=2, black=0.05)
    assert np.abs(R.refine_alpha(small(a), q, 0.5) - small(R.refine_alpha(a, q))).mean() < 0.005


def sums(*paths):
    files = [f for x in paths for f in (sorted(x.iterdir()) if x.is_dir() else [x])]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def job(d, alpha, fg, exr, settings, **kw):
    outs = {k: str(d / f"c_{k}_refined{'_exr' if exr else '.mov' if k == 'cutout' else '.mp4'}") for k in ("alpha", "cutout", "fg")}
    j = dict(alpha=str(alpha), fg=str(fg), source=None, settings=settings, linear=False, outputs=outs,
             record=str(d / "c.refine.json"), note={"settings": settings}, **kw)
    (d / "job.json").write_text(json.dumps(j), encoding="utf-8")
    return j, {k: Path(v) for k, v in outs.items()}


def run(d):
    return subprocess.run([sys.executable, str(SCRIPT), "apply", str(d / "job.json")], capture_output=True, text=True)


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, str(SCRIPT), "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert json.loads(self.p.stdout.readline()[2:])["ready"]

    def frame(self, d, j, i, view="cutout", **kw):
        m = dict(cmd="frame", alpha=j["alpha"], fg=j["fg"], source=j["source"], settings=j["settings"], linear=j["linear"],
                 frame=i, view=view, out=str(d / "view.raw"), **kw)
        self.p.stdin.write(json.dumps(m) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline()[2:])
        return r, np.fromfile(d / "view.raw", np.uint8).reshape(r["h"], r["w"], 4) if r["ok"] else None

    def close(self):
        self.p.stdin.write('{"cmd": "quit"}\n')
        self.p.stdin.close()
        assert self.p.wait(20) == 0
        self.p.stdout.close()


ALL = dict(temporal=0.5, specks=20, holes=20, black=0.02, white=0.98, gamma=1.1, grow=-0.6, soften=1.0, despill=0.8,
           extend=2.0, edge=0.15)


def test_exr(td):
    """Half and float folders: nothing clipped, the engine's files untouched, the viewer the same as the file."""
    for half in (True, False):
        d = td / ("half" if half else "float")
        alpha, fg = d / "c_alpha_exr", d / "c_fg_exr"
        alpha.mkdir(parents=True)
        fg.mkdir()
        kind = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF if half else cv2.IMWRITE_EXR_TYPE_FLOAT]
        for i in range(N):
            a, c = plate(i)
            cv2.imwrite(str(alpha / f"alpha_{i:06d}.exr"), a, kind)
            cv2.imwrite(str(fg / f"fg_{i:06d}.exr"), c[..., ::-1], kind)
        before = sums(alpha, fg)
        src = dict(path=str(fg), linear=True, count=-1, mode="begin")
        j, outs = job(d, alpha, fg, True, dict(ALL, restore=0.5))
        j["source"] = src
        (d / "job.json").write_text(json.dumps(j), encoding="utf-8")
        outs["alpha"].mkdir()
        (outs["alpha"] / "alpha_000009.exr").write_bytes(b"left from a longer clip")
        (outs["alpha"] / "mine.txt").write_text("the user's")
        r = run(d)
        assert r.returncode == 0 and f"refine {N}/{N}" in r.stdout, r.stdout + r.stderr
        assert sums(alpha, fg) == before and json.loads((d / "c.refine.json").read_text())["settings"] == j["settings"]
        assert sorted(f.name for f in outs["alpha"].iterdir()) == [f"alpha_{i:06d}.exr" for i in range(N)] + ["mine.txt"]
        assert not list(d.glob("*.part"))
        got = R.Clip(str(outs["cutout"]))
        assert got.n == N and R.exr_type(got.files[0]) == kind[1] == R.exr_type(fg / "fg_000000.exr")
        im = cv2.imread(str(got.files[2]), cv2.IMREAD_UNCHANGED)
        pair = R.Clip(str(alpha)), R.Clip(str(fg))
        a, c = R.refine(pair[0].read(2), pair[1].read(2), pair[1].read(2), {**R.DEFAULT, **j["settings"]}, 1.0,
                        pair[0].read(1), pair[0].read(3))
        want = np.dstack([c[..., ::-1], a])
        assert np.array_equal(im, want.astype(np.float16).astype(np.float32) if half else want) and im[..., :3].max() > 2
        w = Worker()
        for i in (0, 2, N - 1):
            full, view = w.frame(d, j, i)
            f = R.Clip(str(outs["cutout"])).files[i]
            im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            shown = np.dstack([R.screen8(im[..., 2::-1], True), (im[..., 3] * 255 + 0.5).astype(np.uint8)])
            assert full["scale"] == 1 and np.abs(view.astype(int) - shown).max() <= (1 if half else 0)
        small, view = w.frame(d, j, 1, "alpha", max=80)
        assert (small["w"], small["h"]) == (80, 45) and small["scale"] == 0.5 and (view[..., 0] == view[..., 2]).all()
        assert w.frame(d, j, N)[0] == dict(ok=False, error="no frame")
        w.close()


def test_video(td):
    """The engine's 10-bit videos: the same kind of file comes out, at the same rate and length."""
    d = td / "video"
    d.mkdir()
    alpha, fg = d / "c_alpha.mp4", d / "c_fg.mp4"
    clip = type("C", (), dict(w=W, h=H, rate="24000/1001"))
    for f, k in ((alpha, 0), (fg, 1)):
        o = R.VideoOut(f, "alpha" if not k else "fg", clip, False)
        for i in range(N):
            o.put(i, plate(i)[k])
        o.close()
        o.finish()
    before = sums(alpha, fg)
    j, outs = job(d, alpha, fg, False, dict(ALL))
    r = run(d)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sums(alpha, fg) == before and not list(d.glob("*.part*"))
    probe = lambda f: subprocess.run(  # noqa: E731
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,color_transfer",
         "-of", "default=nw=1:nk=1", str(f)], capture_output=True, text=True, check=True).stdout.split()
    assert probe(outs["alpha"]) == probe(alpha) and probe(outs["fg"]) == probe(fg), probe(outs["alpha"])
    c = probe(outs["cutout"])
    assert c[0] == "prores" and c[3].startswith("yuva444p") and str(N) in c and "24000/1001" in c, c
    # frame by frame: random access (the viewer) reads what reading in order (the file) reads
    in_order = R.Clip(str(fg))
    with R.ThreadPoolExecutor(1) as pool:
        for i, im in enumerate(in_order.each(pool)):
            assert np.array_equal(im, in_order.read(i)), i
            assert i == 0 or in_order._run  # asked for in order: one ffmpeg for all of them
        time.sleep(1.5)
        assert in_order._run is None  # and it lets go of the file by itself
        for i, im in reversed(list(enumerate(in_order.each(pool)))):
            assert np.array_equal(im, in_order.read(i)), i
    w = Worker()
    made = R.Clip(str(outs["alpha"]))
    for i in range(N):
        _, view = w.frame(d, j, i, "alpha")
        assert np.abs(view[..., 0].astype(int) - R.plane(made.read(i)) * 255).mean() < 1, i
    w.close()
    # a name that isn't an adjusted file's is refused before anything is written
    j["outputs"]["alpha"] = str(alpha)
    (d / "job.json").write_text(json.dumps(j), encoding="utf-8")
    r = run(d)
    assert r.returncode and "not a name" in r.stderr and sums(alpha, fg) == before


def test_source():
    """Which frame of the clip the first keyed one was, and its colour space."""
    s = R.Source.__new__(R.Source)
    x = np.array([[[0.0, 0.5, 1.0]]], np.float32)
    s.clip, s.linear, s.out = type("C", (), dict(exr=False)), False, True
    assert np.allclose(s.fit(x), [[[0, 0.2140, 1]]], atol=1e-3)
    s.clip.exr, s.linear, s.out = True, True, False
    assert np.allclose(s.fit(np.array([[[0.0, 0.2140, 3.0]]], np.float32)), x, atol=1e-3)
    s.out = True
    assert s.fit(x) is x


with tempfile.TemporaryDirectory() as td:
    test_neutral()
    test_despill()
    test_controls()
    test_exr(Path(td))
    test_video(Path(td))
    test_source()
print("ok")
