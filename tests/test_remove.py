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
            on_frame_done(i, np.full_like(f, 188))  # sRGB 188 = linear 0.5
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
print("ok")
