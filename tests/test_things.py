"""The wand's outlines and the magnetic lasso (ck2/things.py). Run with the engine's Python; downloads nothing."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "ck2"))
import ck2_masks as M  # noqa: E402
import things as T  # noqa: E402

# A ring and a crumb: one lasso with its hole, and drawing it again gives the same mask.
m = np.zeros((300, 400), np.uint8)
cv2.circle(m, (150, 150), 100, 1, -1)
cv2.circle(m, (150, 150), 40, 0, -1)
ring = m.copy()
cv2.circle(m, (350, 40), 3, 1, -1)
lines = T.outline(m)
assert len(lines) == 1 and lines[0]["op"] == 1 and lines[0]["exact"], lines
again = M.poly_mask(lines[0]["poly"], 400, 300)
assert not again[150, 150] and (again != ring).mean() < .01, (again != ring).mean()
# what was selected before inside the hole stays
both = M.compose(None, [{"poly": [[140, 140], [160, 140], [160, 160], [140, 160]], "op": 1}, *lines], 400, 300)
assert both[150, 150] > .5
assert T.outline(np.zeros((9, 9))) == []
assert np.allclose(T.outline(m, 2)[0]["poly"], np.array(lines[0]["poly"]) * 2)

# The shoe is part of who wears it; two people stay two; the same thing twice is one.
def box(x0, y0, x1, y1):
    a = np.zeros((100, 100), bool)
    a[y0:y1, x0:x1] = True
    return a
got = T.whole([("thing", .9, box(10, 80, 20, 90)), ("person", .8, box(5, 5, 30, 95)), ("person", .9, box(50, 5, 80, 95)),
               ("person", .5, box(51, 5, 80, 95)), ("thing", .9, box(0, 0, 0, 0))])
assert [k for k, *_ in got] == ["person", "person"], got

# A shaky hand up to 10 pixels off a circle: the line ends on it, whole or half drawn.
im = np.full((400, 400, 3), (90, 120, 90), np.uint8)
cv2.circle(im, (200, 200), 120, (150, 90, 110), -1)
edge = T.edges(im)
rng = np.random.default_rng(0)
a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
r = 120 + 7 * np.sin(5 * a) + rng.normal(0, 1.5, 90)
hand = np.stack([200 + r * np.cos(a), 200 + r * np.sin(a)], 1).tolist()
for line, closed in ((hand, True), (hand[:40], False)):
    off = [abs(np.hypot(x - 200, y - 200) - 120) for x, y in T.snap(edge, line, 16, closed)]
    assert len(off) > 10 and np.percentile(off, 95) < 2, (closed, max(off))
# Nothing to stick to: it stays with the hand. A line out of the picture stays in it. One point is no error.
flat = np.zeros((100, 100), np.float32)
assert max(abs(y - 50) for _, y in T.snap(flat, [[10, 50], [90, 50]], 10, False)) < 1
assert all(0 <= v <= 100 for q in T.snap(flat, [[-20, -20], [130, -10], [120, 130]], 10, True) for v in q)
assert T.snap(flat, [[5, 5], [5, 5]], 10, False) == [[5.0, 5.0]]
print("ok")
