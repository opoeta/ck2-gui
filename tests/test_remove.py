"""Object removal's own logic, with a stand-in for ProPainterX (no weights, no GPU needed).
Run with the engine's Python: <engine>/venv python tests/test_remove.py"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CK2_ROTO_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ck2"))
import roto_worker  # noqa: E402  (first: it turns on OpenCV's EXR support)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

FAKE = '''
import numpy as np
class ProPainterXPipeline:
    def __init__(self, *a): pass
    def load(self): pass
    def run(self, frames, masks, on_progress, on_frame_done):
        for i, f in enumerate(frames):
            on_frame_done(i, np.full_like(f, LEVEL[0]))  # sRGB 188 = linear 0.5
            SEEN.append(i)
        CALLS.append((len(frames), [bool(m.any()) for m in masks]))
LEVEL, SEEN, CALLS = [188], [], []
'''

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for d in ("src", "masks", "code/propainterx"):
        (td / d).mkdir(parents=True)
    (td / "code/propainterx/propainterx_pipeline.py").write_text(FAKE)
    (td / "code/weights").mkdir()
    for n in ("ProPainter", "recurrent_flow_completion"):  # old format: re-saved on first use
        torch.save({"n": 1}, td / f"code/weights/{n}.pth", _use_new_zipfile_serialization=False)
    img = np.random.default_rng(0).uniform(0, 4, (270, 480, 3)).astype(np.float32)  # HDR, linear
    mask = np.zeros((270, 480), np.uint8)
    cv2.circle(mask, (240, 135), 40, 255, -1)
    for i in range(3):
        cv2.imwrite(str(td / f"src/a.{i}.exr"), img)
        cv2.imwrite(str(td / f"masks/{i:06d}.png"), mask)
    args = dict(masks_dir=str(td / "masks"), src=str(td / "src"), kind="frames", out=str(td / "out"),
                grow=4, lines=135, code_dir=str(td / "code"), linear=True)
    r = roto_worker.Roto()
    assert r.remove(**args)["frames"] == 3
    out = cv2.imread(str(td / "out/a.2.exr"), cv2.IMREAD_UNCHANGED)
    far = cv2.dilate(mask, np.ones((61, 61))) == 0
    assert np.array_equal(out[far], img[far]), "pixels away from the object must not change"
    assert np.abs(out[mask > 0] - 0.5).max() < 0.01, "the object must be fully replaced"
    (td / "masks/000002.png").unlink()
    try:
        r.remove(**args)
        raise SystemExit("a frame count mismatch must be refused")
    except ValueError as e:
        assert "3 frames but 2" in str(e)

# The fill of the Remove screen: kept as it is, in blocks, and put into the clip by clean.py.
clean = roto_worker.C
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for d in ("src", "work/masks", "code/weights"):
        (td / d).mkdir(parents=True)
    rng = np.random.default_rng(0)
    N, H, W = 60, 96, 160
    pics = rng.uniform(.2, .8, (N, H, W, 3)).astype(np.float32)
    for i in range(N):
        cv2.imwrite(str(td / f"src/{i:04d}.png"), (pics[i][..., ::-1] * 65535).round().astype(np.uint16))
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (30 + i, 48), 12, 255, -1)
        cv2.imwrite(str(td / f"work/masks/{i:06d}.png"), m)
    import propainterx_pipeline as fake
    r = roto_worker.Roto()
    r.pipe, r.BLOCK = fake.ProPainterXPipeline(), 20
    take = dict(work=str(td / "work"), source=str(td / "src"), count=N, linear=False, track="1", strokes=[], method="ai",
                first=0, last=N - 1, grow=4.0, feather=4.0, grain=0.0, ramp=4, fill=str(td / "work/fill"),
                plate="median", at=0, image="", light=True, align=False)

    def fill(a, b, level, **more):
        take.update(more)
        fake.LEVEL[0] = level
        return r.fill(take, a, b, "propainter", 96, str(td / "code"))

    def middle(i, **more):  # the colour in the middle of the object
        c = clean.Take({**take, **more})
        return float(c.clean(i, c.rgb(c.clip.read(i)))[48, 30 + i].mean() * 255)

    # Stopped in the second block: the first one is there, and the next run goes on from it.
    real, fake.ProPainterXPipeline.run = fake.ProPainterXPipeline.run, None
    calls = []

    def stops(self, frames, masks, on_progress, on_frame_done):
        calls.append(len(frames))
        if len(calls) == 2:
            raise RuntimeError("stopped")
        real(self, frames, masks, on_progress, on_frame_done)
    fake.ProPainterXPipeline.run = stops
    try:
        fill(0, N - 1, 100)
        raise SystemExit("the stop must come through")
    except RuntimeError as e:
        assert str(e) == "stopped"
    fake.ProPainterXPipeline.run = real
    d = clean.load_fill(td / "work/fill")
    assert sorted(map(int, d["frames"])) == list(range(20)) and calls == [28, 36], (len(d["frames"]), calls)
    assert clean.spans(clean.to_fill(d, take, "propainter", 96, 0, N - 1)) == [(20, N - 1)]
    assert fill(0, N - 1, 100)["frames"] == 40
    d = clean.load_fill(td / "work/fill")
    assert len(d["frames"]) == N and {e["r"] for e in d["frames"].values()} == {1} and "open" not in d
    assert not any("e" in e for e in d["frames"].values())  # one run: nothing to mix
    assert fill(0, N - 1, 200)["frames"] == 0 and abs(middle(30) - 100) < 1  # made already: left alone

    # Only 20..39 again, with a wider edge: mixed at both ends, and every other frame stays as it was, to the bit.
    keep = {f.name: f.read_bytes() for f in (td / "work/fill").glob("*.png") if not 20 <= int(f.name[:6]) < 40}
    before = {i: middle(i) for i in (0, 19, 40, 59)}
    assert fill(20, 39, 200, grow=6.0)["frames"] == 20
    assert all((td / "work/fill" / n).read_bytes() == b for n, b in keep.items())
    assert {i: middle(i) for i in before} == before
    steps = [middle(i) for i in range(18, 42)]
    assert abs(steps[12] - 200) < 1 and max(abs(a - b) for a, b in zip(steps, steps[1:])) < 100 / 4, steps
    hard = [middle(i, ramp=0) for i in (19, 20, 39, 40)]
    assert abs(hard[1] - hard[0]) > 99 and abs(hard[3] - hard[2]) > 99, hard

    # What was painted on two frames makes only those two old.
    paint = dict(id="a", op="add", at=50, first=50, last=51, off=[], follow=False, size=20, soft=0, points=[[20, 20]])
    take.update(grow=6.0, strokes=[paint])
    assert clean.to_fill(clean.load_fill(td / "work/fill"), take, "propainter", 96, 20, N - 1) == list(range(40, N))
    take["grow"] = 4.0
    assert clean.to_fill(clean.load_fill(td / "work/fill"), take, "propainter", 96, 40, N - 1) == [50, 51]
print("ok")
