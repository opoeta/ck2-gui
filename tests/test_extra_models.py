"""Held frames, window blending and the box around the object. Run with the engine's Python."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ck2"))
import extra_models as X  # noqa: E402

# windows + crossfade: every frame once, in order, unchanged when the windows agree
for n in (1, 15, 16, 17, 30, 81, 100):
    parts = [[np.full((2, 2), i, np.float32) for i in range(a, b)] for a, b in X.windows(n, 16, 2)]
    assert [round(float(f[0, 0]), 3) for f in X.crossfade(parts, 2)] == list(range(n)), n

assert X.mask_box([np.zeros((50, 60), np.uint8)], 60, 50) is None
m = np.zeros((50, 60), np.uint8)
m[0:10, 50:60] = 255
assert X.mask_box([m], 60, 50) == (42, 0, 60, 18)

# a drawing on 3s (12 drawings, 36 frames) with noise and masks that wobble by 2 px
rng = np.random.default_rng(1)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for d in ("frames", "masks", "objects/1", "objects/2"):
        (td / d).mkdir(parents=True)
    for i in range(36):
        k = i // 3
        img = np.full((540, 960), 60, np.float32)
        cv2.circle(img, (200 + 25 * k, 270), 90, 200, -1)
        cv2.circle(img, (200 + 25 * k + 30, 250), 25, 30, -1)
        cv2.rectangle(img, (700, 100 + 6 * i), (850, 220 + 6 * i), 150, -1)  # object 2: moves on every frame
        cv2.line(img, (700, 160 + 6 * i), (850, 160 + 6 * i), 20, 14)
        img += rng.normal(0, 2, img.shape)
        cv2.imwrite(str(td / f"frames/{i:06d}.jpg"), img.clip(0, 255).astype(np.uint8))
        a, b = np.zeros((2, 540, 960), np.uint8)
        cv2.circle(a, (200 + 25 * k + i % 3, 270), 90 + i % 2, 255, -1)
        cv2.rectangle(b, (700, 100 + 6 * i), (850, 220 + 6 * i), 255, -1)
        cv2.imwrite(str(td / f"objects/1/{i:06d}.png"), a)
        cv2.imwrite(str(td / f"objects/2/{i:06d}.png"), b)
        cv2.imwrite(str(td / f"masks/{i:06d}.png"), np.maximum(a, b))
    frames = sorted((td / "frames").glob("*.jpg"))
    frozen = X.hold_repeated(frames, [td / "objects/1", td / "objects/2"], td / "masks")

    def read(d, i):
        return cv2.imread(str(td / f"{d}/{i:06d}.png"), 0)
    assert frozen == 24, frozen  # 2 of every 3 frames, object 1 only
    for i in range(0, 36, 3):
        assert (read("objects/1", i) == read("objects/1", i + 2)).all()
        assert (read("masks", i + 1) == np.maximum(read("objects/1", i + 1), read("objects/2", i + 1))).all()
    assert (read("objects/1", 2) != read("objects/1", 3)).any()
    assert (read("objects/2", 0) != read("objects/2", 1)).any()
print("ok")
