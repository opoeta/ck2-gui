"""The Remove screen without the AI (ck2/clean.py): the clean plate, the painted mask, the seam and its grain.
Synthetic: a camera that stands still, grain in every frame, light that goes 1.5 % up and down, an object that comes
in, stays in one place for more than half of the clip and leaves, and its shadow, which the tracking doesn't see.
Run with the engine's Python: <engine>/venv python tests/test_clean.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ck2"))
import clean  # noqa: E402  (first: it turns on OpenCV's EXR support)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

H, W, N, R, K = 540, 960, 48, 45, 25
rng = np.random.default_rng(7)


def background():
    img = np.zeros((H, W, 3), np.float32)
    for s, amp in ((2, .04), (8, .22), (32, .15), (128, .10)):
        n = rng.random((H // s + 2, W // s + 2, 3), dtype=np.float32)
        img += cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC) * amp
    img = img * .9 + .18
    for x in range(30, W + 100, 70):
        cv2.line(img, (x, 0), (x - 40, H), (.15, .2, .3), 2, cv2.LINE_AA)
    return np.clip(img, 0, 1)


def pos(i):  # comes in, stays (frames 11..37), leaves
    return int(150 + 30 * min(i, 11) + 30 * max(0, i - 37)), 260


def make(folder: Path, bg, shake=None, scale=1.0, first=0):
    """The clip as PNG (16 bit), or linear EXR with scale > 1, and the tracked masks. -> light, masks, shadows"""
    (folder / "src").mkdir(parents=True)
    (folder / "work/masks").mkdir(parents=True)
    gains, masks, shadows = [], [], []
    for i in range(N):
        x, y = pos(i)
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (x + 35, y + 58), (75, 19), 0, 0, 360, 1, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 5)
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (x, y), R, 255, -1)
        g = 1 + .015 * np.sin(i * .9)
        img = bg * (1 - .35 * sh[..., None])
        img[m > 0] = (.82, .12, .10)
        if shake is not None:
            img, sh, m = clean.shift(img, shake[i]), clean.shift(sh, shake[i]), clean.shift(m, shake[i], cv2.INTER_NEAREST)
        img = img * g + rng.standard_normal((H, W, 3), dtype=np.float32) * .012
        if scale > 1:
            cv2.imwrite(str(folder / f"src/{i:04d}.exr"), (img * scale)[..., ::-1])
        else:
            cv2.imwrite(str(folder / f"src/{i:04d}.png"), (np.clip(img, 0, 1)[..., ::-1] * 65535).round().astype(np.uint16))
        cv2.imwrite(str(folder / f"work/masks/{i:06d}.png"), m)
        gains.append(g)
        masks.append(m > 0)
        shadows.append(sh > .04)
    return gains, masks, shadows


def job(folder: Path, **more) -> dict:
    return {**dict(work=str(folder / "work"), source=str(folder / "src"), count=N, linear=False, track="1", strokes=[],
                   method="plate", first=0, last=N - 1, grow=4.0, feather=4.0, grain=0.0, ramp=4,
                   fill=str(folder / "work/fill"), plate="median", at=0, image="", light=True, align=False), **more}


def stroke(points, op="add", **more) -> dict:
    return {**dict(id=repr((points, op, more)), op=op, at=0, first=0, last=N - 1, off=[], follow=False, size=40.0, soft=0.0, points=points), **more}


def run(t: dict, i: int = K):
    take = clean.Take(t)
    return take, take.clean(i, take.rgb(take.clip.read(i)))


def test_masks(td: Path):
    m = np.zeros((100, 200), np.float32)
    clean.draw_stroke(m, stroke([[50, 50], [150, 50]], size=40), 1.0)
    assert m[50, 100] == 1 and m[50 + 18, 100] == 1 and m[50 + 22, 100] == 0 and m[50, 50 - 18] == 1 and m[50, 27] == 0
    clean.draw_stroke(m, stroke([[100, 50]], "erase", size=20), 1.0)
    assert m[50, 100] == 0 and m[50, 60] == 1
    clean.draw_stroke(m, stroke([[100, 50]], size=60, soft=1.0), 1.0)
    assert .4 < m[50, 100 + 15] <= 1 and m[50, 100] > .95  # half way down its soft edge, and the later stroke wins
    clean.draw_stroke(m, stroke([[-500, -500]]), 1.0)  # outside the frame
    out = clean.cover((m > .5).astype(np.float32), 4.5, 0)
    assert out.max() == 1 and clean.cover(np.zeros((9, 9), np.float32), 5, 5).max() == 0
    # The seam fades outwards: the object is covered whole, however soft it is.
    disk = np.zeros((300, 300), np.float32)
    cv2.circle(disk, (150, 150), 50, 1, -1)
    a = clean.cover(disk, 8, 40)
    assert (a[disk > 0] == 1).all() and a[150, 150 + 57] == 1 and 0 < a[150, 150 + 75] < 1 and a[150, 150 + 99] == 0
    # What moves with the object: the paint of frame 0 is where the object is on frame 11.
    make(td, background())
    t = job(td, strokes=[stroke([[185, 318]], follow=True, size=60)])
    m = clean.Take(t).mask(11)
    assert m[318, 185 + 330] == 1 and m[318, 185] == 0
    t["strokes"][0].update(follow=False, last=5, off=[3])
    take = clean.Take(t)
    assert take.mask(2)[318, 185] == 1 and take.mask(3)[318, 185] == 0 and take.mask(6)[318, 185] == 0
    # The key of a frame changes with its own mask only.
    a, b = (clean.mask_key("1", s, 4) for s in ([], t["strokes"]))
    assert a != b and a == clean.mask_key("1", t["strokes"], 3) and a != clean.mask_key("2", [], 4)
    assert clean.spans([3, 4, 5, 9]) == [(3, 5), (9, 9)] and clean.spans([]) == []


def test_shape(_td: Path):
    """The hint and the garbage matte: cut at the threshold first, then grown, then softened; fractions count."""
    ramp = np.tile(np.linspace(0, 255, 200, dtype=np.uint8), (100, 1))
    edge = lambda *a: int((clean.shape(ramp, (200, 100), *a)[50] < .5).sum())  # noqa: E731
    assert abs(edge(0, 0) - 100) <= 1 and abs(edge(0, 0, .25) - 50) <= 1 and abs(edge(0, 0, .75) - 150) <= 1
    assert edge(0, 0) - edge(10, 0) == 10 and edge(-10, 0) - edge(0, 0) == 10
    assert abs(edge(10, 12) - edge(10, 0)) <= 1, "softening must not move the edge"
    a, b, c = (clean.shape(ramp, (200, 100), g, 0)[50].sum() for g in (3, 3.5, 4))
    assert a < b < c, "half a pixel must count"


def test_paths(td: Path):
    """Accents in a path: OpenCV on Windows can't open them by itself (cv2_paths.py)."""
    d = td / "José ação"
    d.mkdir()
    im = rng.random((20, 30, 3), dtype=np.float32) * 4
    for ext, data in ((".exr", im), (".png", (im * 60).astype(np.uint8)), (".png", (im * 16000).astype(np.uint16))):
        f = d / f"é{ext}"
        assert cv2.imwrite(str(f), data) and f.is_file()
        assert np.array_equal(cv2.imread(str(f), cv2.IMREAD_UNCHANGED), data), ext
    assert cv2.imread(str(d / "não.png")) is None


def test_plate(td: Path):
    bg = background()
    gains, obj, shadow = make(td, bg)
    truth = bg * gains[K]
    mk, sk = obj[K], shadow[K]
    inside = cv2.erode(mk.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    far = ~cv2.dilate((mk | sk).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    err = lambda im, where: float(np.abs(im - truth)[where].mean()) * 255  # noqa: E731
    tone = lambda im: float(np.abs((im - truth)[inside].mean(0)).max()) * 255  # noqa: E731
    noise = lambda im, where: float((im - truth)[where].std())  # noqa: E731

    take = clean.Take(job(td))
    frames = np.stack([take.rgb(take.clip.read(i)) for i in range(N)])
    src = frames[K]
    assert err(np.median(frames, 0), inside) > 20  # why a plain median isn't enough: the object stays
    _, even = run(job(td))
    (td / "work/plate.npz").unlink()
    _, uneven = run(job(td, light=False))
    assert tone(even) < .25 < tone(uneven), (tone(even), tone(uneven))
    assert err(even, inside) < 1.2, err(even, inside)
    assert (even[far] == src[far]).all()  # the rest of the picture is the clip's own

    x, y = pos(0)
    brush = [stroke([[x - 20, y + 58], [x + 90, y + 58]], follow=True, size=70)]
    take, painted = run(job(td, strokes=brush))
    only = sk & ~mk & ~cv2.dilate(mk.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    assert err(painted, only) < err(even, only) / 4, (err(painted, only), err(even, only))
    assert take.plate()["info"]["unseen"] == 0 and take.plate()["info"]["drift"] < clean.SHAKE, take.plate()["info"]

    _, grained = run(job(td, strokes=brush, grain=1.0))
    k = noise(grained, inside) / noise(src, far), noise(painted, inside) / noise(src, far)
    assert .9 < k[0] < 1.1 and k[1] < .5, k
    assert (grained == run(job(td, strokes=brush, grain=1.0))[1]).all()  # the same noise every time

    # A place that is never seen: the object of half of the clip only.
    half = td / "half"
    half.mkdir()
    for d in ("src", "work/masks"):
        (half / d).mkdir(parents=True)
        for i in range(12, 36):
            f = sorted((td / d).iterdir())[i]
            (half / d / f"{i - 12:06d}{f.suffix}").write_bytes(f.read_bytes())
    take, c = run(job(half, count=24, last=23), 5)
    assert take.plate()["info"]["unseen"] > 70 and np.isfinite(c).all(), take.plate()["info"]
    assert take.plate()["blind"].any()
    # A picture of the empty set puts it right, whatever its light and size are.
    cv2.imwrite(str(half / "empty.png"), (cv2.resize(bg * .9, None, fx=2, fy=2)[..., ::-1] * 65535).clip(0, 65535).astype(np.uint16))
    take, c = run(job(half, count=24, last=23, plate="image", image=str(half / "empty.png")), K - 12)
    assert take.plate()["info"]["unseen"] == 0 and err(c, inside) < 2.5, err(c, inside)
    # So does a frame where the object is somewhere else.
    take, c = run(job(td, plate="frame", at=0))
    assert take.plate()["info"]["unseen"] > 5 and err(c, inside) < 4, (take.plate()["info"], err(c, inside))
    try:
        run(job(half, count=20, last=19), 5)
        raise SystemExit("another number of frames must be refused")
    except ValueError as e:
        assert "24 frames but 20" in str(e)


def test_exr(td: Path):
    """Linear light, up to 2.5: the median is of floats and nothing is cut."""
    bg = background()
    gains, obj, _ = make(td, bg, scale=2.5)
    take, c = run(job(td, linear=True))
    inside = cv2.erode(obj[K].astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    truth = bg * gains[K] * 2.5
    assert float(np.abs(c - truth)[inside].mean()) < .02 and c[inside].max() > 1.2 and truth[inside].max() > 1.2, (
        np.abs(c - truth)[inside].mean(), c[inside].max(), truth[inside].max())
    w = clean.Worker()
    r = w.do_write(dict(take=job(td, linear=True, grain=1.0), format="same", fps="24", out=str(td / "out")))
    assert r["frames"] == N
    back = cv2.imread(str(td / f"out/{K:04d}.exr"), cv2.IMREAD_UNCHANGED)[..., ::-1]
    assert back.max() > 1.2 and (back == run(job(td, linear=True, grain=1.0))[1]).all()


def test_shake(td: Path):
    """3 px of shake: said, and put right when asked."""
    bg = background()
    shake = rng.uniform(-3, 3, (N, 2)).astype(np.float32)
    shake[0] = 0
    gains, obj, _ = make(td, bg, shake)
    inside = cv2.erode(obj[K].astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    truth = clean.shift(bg, shake[K]) * gains[K]
    err = lambda im: float(np.abs(im - truth)[inside].mean()) * 255  # noqa: E731
    take, raw = run(job(td))
    assert take.plate()["info"]["drift"] > clean.SHAKE, take.plate()["info"]
    take, right = run(job(td, align=True))
    assert np.abs(take.plate()["d"] - shake).max() < .5 and err(right) < err(raw) / 2, (
        np.abs(take.plate()["d"] - shake).max(), err(right), err(raw))


def test_files(td: Path):
    """What the viewer shows is what the file has; a range leaves the other frames as they are."""
    make(td, background())
    t = job(td, grain=1.0, first=10, last=30, feather=6.5, grow=5.5)
    p = subprocess.Popen([sys.executable, str(ROOT / "ck2/clean.py"), "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, encoding="utf-8")

    def ask(**m):
        p.stdin.write(json.dumps(m) + "\n")
        p.stdin.flush()
        while True:
            r = json.loads(p.stdout.readline()[2:])
            if "ok" in r:
                return r
    assert json.loads(p.stdout.readline()[2:])["ready"]
    shown = {}
    for i in (K, 5):
        r = ask(cmd="frame", take=t, frame=i, view="clean", out=str(td / "view.raw"))
        assert r["ok"] and r["plate"]["unseen"] == 0, r
        shown[i] = np.fromfile(td / "view.raw", np.uint8).reshape(r["h"], r["w"], 4)[..., :3]
    r = ask(cmd="frame", take=t, frame=K, view="mask", base=None, out=str(td / "view.raw"))
    assert r["ok"] and np.fromfile(td / "view.raw", np.uint8).reshape(r["h"], r["w"], 4)[260, pos(K)[0], 3] > 50
    assert not ask(cmd="frame", take=t, frame=N, view="clean", out=str(td / "view.raw"))["ok"]
    r = ask(cmd="write", take=t, format="same", fps="24", out=str(td / "seq"))
    assert r["ok"] and r["frames"] == N, r
    files = sorted((td / "seq").iterdir())
    assert [f.name for f in files] == [f.name for f in sorted((td / "src").iterdir())]
    read = lambda f: cv2.imread(str(f), cv2.IMREAD_UNCHANGED)[..., ::-1]  # noqa: E731
    for i in (K, 5):
        assert np.abs(np.round(read(files[i]) / 257).astype(int) - shown[i]).max() <= 1
    for i in (0, 9, 31, 47):
        assert (read(files[i]) == read(td / f"src/{i:04d}.png")).all()
    assert (read(files[K]) != read(td / f"src/{K:04d}.png")).any()
    r = ask(cmd="write", take=t, format="mov", fps="24000/1001", out=str(td / "a.mov"))
    assert r["ok"], r
    c = clean.Clip(str(td / "a.mov"))
    assert (c.n, c.rate, c.w, c.h) == (N, "24000/1001", W, H)
    assert np.abs(c.read(K) * 255 - shown[K]).mean() < 2, np.abs(c.read(K) * 255 - shown[K]).mean()
    p.stdin.write('{"cmd": "quit"}\n')
    p.stdin.close()
    assert p.wait(10) == 0


if __name__ == "__main__":
    for fn in [f for n, f in list(globals().items()) if n.startswith("test_") and (not sys.argv[1:] or n in sys.argv)]:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
            print(fn.__name__, "ok", flush=True)
    print("ok")
