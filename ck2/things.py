"""The magic wand and the magnetic lasso of the Mask and Remove screens: people, animals and objects of one frame, each
with its outline; and a line drawn by hand, moved onto the edge next to it. Imported by roto_worker.py (the engine's Python, or the Roto kit's).

D-FINE says what is there and where (Apache 2.0, weights from Hugging Face, 80 MB, once; transformers has its code);
the SAM that is loaded draws the outline. SAM alone answers a click on what D-FINE doesn't know."""
from __future__ import annotations

import ck2_masks as M
import cv2
import numpy as np
import torch

NAME, COMMIT = "ustc-community/dfine-medium-obj365", "f0fa3695138f3886d0da3f8dd17697e2ee8fc00f"
SURE = 0.4
ANIMALS = {"Wild Bird", "Horse", "Dog", "Cow", "Sheep", "Other Fish", "Duck", "Cat", "Elephant", "Pigeon", "Zebra",
           "Giraffe", "Chicken", "Deer", "Goose", "Penguin", "Swan", "Goldfish", "Bear", "Pig", "Camel", "Crab",
           "Antelope", "Parrot", "Seal", "Butterfly", "Donkey", "Lion", "Dolphin", "Jellyfish", "Monkey", "Rabbit",
           "Yak", "Lobster"}
_net = None


def load(device: str):
    global _net
    if _net is None:
        import transformers as T
        for local in (True, False):
            try:
                kw = dict(revision=COMMIT, local_files_only=local)
                net = T.DFineForObjectDetection.from_pretrained(NAME, **kw)
                _net = T.AutoImageProcessor.from_pretrained(NAME, **kw), net.to(device).eval()
                break
            except OSError:
                if not local:
                    raise
                print("[wand] downloading the detector (80 MB, once)", flush=True)
    return _net


def boxes(img, device: str) -> list[tuple[str, float, list[float]]]:
    """[(person | animal | thing, how sure, [x0, y0, x1, y1])] of a PIL image, the surest first."""
    proc, net = load(device)
    out = net(**proc(images=img, return_tensors="pt").to(device))
    r = proc.post_process_object_detection(out, target_sizes=[img.size[::-1]], threshold=SURE)[0]
    names = [net.config.id2label[int(i)] for i in r["labels"]]
    found = [("person" if n == "Person" else "animal" if n in ANIMALS else "thing", float(s), [float(v) for v in b])
             for n, s, b in zip(names, r["scores"], r["boxes"])]
    return sorted(found, key=lambda f: -f[1])


def outline(mask, scale: float = 1.0) -> list[dict]:
    """A 0/1 mask as exact lassos, one for each piece. Crumbs are left out. A hole is part of its piece's line, not a
    lasso that cuts: that would also cut what was selected before."""
    found, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    least = max(16.0, 0.01 * float(mask.sum()))
    lines, holes = {}, []
    for i, c in enumerate(found):
        parent = int(tree[0][i][3])
        if cv2.contourArea(c) >= (least if parent < 0 else least / 3):
            poly = cv2.approxPolyDP(c, 0.7, True)[:, 0].astype(float)
            if len(poly) >= 3 and parent < 0:
                lines[i] = poly
            elif len(poly) >= 3:
                holes.append((parent, poly))
    for parent, hole in holes:
        if parent in lines:  # out along a cut to the hole, around it, and back the same way
            line = lines[parent]
            far = ((line[:, None] - hole[None]) ** 2).sum(2)
            a, b = np.unravel_index(int(far.argmin()), far.shape)
            lines[parent] = np.concatenate([line[:a + 1], hole[b:], hole[:b + 1], line[a:]])
    return [{"poly": (p * scale).round(1).tolist(), "op": 1, "exact": True} for p in lines.values()]


def edges(rgb) -> np.ndarray:
    """How strong the edge is at each pixel, in the colour channel that shows it best."""
    f = cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(np.float32)
    return np.hypot(cv2.Sobel(f, -1, 1, 0), cv2.Sobel(f, -1, 0, 1)).max(axis=2)


def snap(edge, line, reach: float, closed: bool) -> list:
    """The line moved onto the strongest edge within `reach` pixels, in one piece: of all the ways along it, the one
    with the most edge. Where there is no edge it stays where it was drawn."""
    p = np.asarray(line, np.float32)
    if closed:
        p = np.concatenate([p, p[:1]])
    p = p[np.r_[True, (np.diff(p, axis=0) ** 2).sum(1) > 0]]
    if len(p) < 2:
        return [list(map(float, q)) for q in p]
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(2, min(3000, int(at[-1])))
    s = np.linspace(0, at[-1], n, endpoint=not closed)
    p = np.stack([np.interp(s, at, p[:, i]) for i in (0, 1)], 1)
    R = max(2, round(reach))
    extra = min(n, 3 * R) if closed else 0  # so that the ends of a closed line meet
    p = np.concatenate([p[n - extra:], p, p[:extra]])
    pad = np.pad(p, ((R, R), (0, 0)), mode="edge")
    soft = np.stack([np.convolve(pad[:, i], np.ones(2 * R + 1) / (2 * R + 1), "valid") for i in (0, 1)], 1)
    p = soft  # without the tremble of the hand
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
    k = np.arange(-R, R + 1)
    xy = p[:, None] + np.stack([-t[:, 1], t[:, 0]], 1)[:, None] * k[None, :, None]
    e = cv2.remap(edge, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    most = cv2.dilate(e.max(1, keepdims=True), np.ones((2 * R + 1, 1)))
    cost = 1 - e / np.maximum(most, 12) + .25 * (k / R) ** 2
    way, total = np.zeros(cost.shape, np.int8), cost[0].copy()
    for i in range(1, len(cost)):
        near = np.stack([np.r_[np.inf, total[:-1]] + .1, total, np.r_[total[1:], np.inf] + .1])
        way[i] = near.argmin(0)
        total = near.min(0) + cost[i]
    j, best = int(total.argmin()), np.zeros(len(cost), int)
    for i in range(len(cost) - 1, -1, -1):
        best[i] = j
        j += int(way[i, j]) - 1 if i else 0
    q = xy[np.arange(len(cost)), best][extra:extra + n]
    h, w = edge.shape
    q = np.clip(q, 0, [w, h]).astype(np.float32)
    return cv2.approxPolyDP(q[:, None], .5, closed)[:, 0].round(1).tolist()


def whole(found: list[tuple[str, float, np.ndarray]]) -> list[tuple[str, float, np.ndarray]]:
    """One of each: not the same thing twice, nor what is part of another (a shoe that somebody wears)."""
    kept = []
    for kind, sure, m in sorted(found, key=lambda f: -int(f[2].sum())):
        n = int(m.sum())
        if n and not any(int((m & k).sum()) > .7 * n for _, _, k in kept):
            kept.append((kind, sure, m))
    return kept


class Wand:
    """One frame at a time, in a session of its own: the picks of the clip stay as they are."""

    def __init__(self, roto, path):
        from PIL import Image
        with Image.open(path) as im:
            self.full = im.convert("RGB")
        self.small, self.scale = M.sam_copy(self.full)
        self.r = roto
        s = roto.proc.init_video_session(inference_device=roto.device, video_storage_device="cpu", dtype=roto.dtype)
        px = roto.proc.video_processor(videos=[self.small], device=roto.device, return_tensors="pt").pixel_values_videos[0]
        s.add_new_frame(px[0].to("cpu", dtype=roto.dtype))
        s.video_width, s.video_height = self.small.size
        self.s = s

    def _masks(self, n: int, **inputs) -> list[np.ndarray]:
        self.s.reset_inference_session()
        ids = range(1, n + 1)
        self.r.proc.add_inputs_to_inference_session(self.s, 0, list(ids), **inputs)  # it empties the list
        out = self.r.model(inference_session=self.s, frame_idx=0)
        w, h = self.small.size
        return [M.object_prob(self.r.proc, out, self.s, i, w, h) >= .5 for i in ids]

    def all(self) -> list[dict]:
        found = boxes(self.full, self.r.device)[:30]
        if not found:
            return []
        masks = self._masks(len(found), input_boxes=[[[v * self.scale for v in b] for *_, b in found]])
        return [dict(kind=kind, regions=reg) for kind, _, m in whole([(k, s, m) for (k, s, _), m in zip(found, masks)])
                if (reg := outline(m, 1 / self.scale))]

    def at(self, x: float, y: float) -> list[dict]:
        p = [[[[x * self.scale, y * self.scale]]]]
        return outline(self._masks(1, input_points=p, input_labels=[[[1]]])[0], 1 / self.scale)
