"""MiniMax-Remover, VideoMaMa and held frames for roto_worker.py (runs with the engine's Python).

The models' own code is downloaded by ck2/removal.py; this file only drives it. Held frames is
a port of Sammie-Roto 2's duplicate_frame_handler.py (GPL-3.0, like this app)."""
from __future__ import annotations

import gc
import shutil
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch


def _use(code: Path):
    """Make the downloaded code importable. It calls Qt only to keep Sammie's window alive."""
    for p in (str(code / "libs"), str(code)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "PySide6" not in sys.modules:
        widgets = types.ModuleType("PySide6.QtWidgets")
        widgets.QApplication = type("QApplication", (), {"processEvents": staticmethod(lambda *a: None)})
        sys.modules["PySide6"] = types.ModuleType("PySide6")
        sys.modules["PySide6.QtWidgets"] = widgets


def free(device: str):
    gc.collect()
    if device in ("cuda", "xpu", "mps"):
        getattr(torch, device).empty_cache()


def stay_on_gpu(device: str):
    """Running out of the card's memory is an error (fewer lines are tried) instead of a spill
    into shared memory, which Windows allows and is many times slower. As jobs.VRAM_HOOK."""
    if device == "cuda":
        spare, total = torch.cuda.mem_get_info()
        room = spare + torch.cuda.memory_reserved() - (256 << 20)
        torch.cuda.set_per_process_memory_fraction(max(0.05, min(0.98, room / total)))


def windows(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) of windows that cover n frames; neighbours share `overlap` frames."""
    out, a = [], 0
    while True:
        b = min(a + size, n)
        out.append((a, b))
        if b == n:
            return out
        a = b - overlap


def crossfade(chunks, overlap: int):
    """Yields every frame once, in order. chunks: lists of float frames in `windows` order."""
    tail = []
    for k, chunk in enumerate(chunks):
        for i, old in enumerate(tail):
            w = (i + 1) / (len(tail) + 1)
            chunk[i] = old * (1 - w) + chunk[i] * w
        keep = len(chunk) - overlap
        yield from chunk[:keep]
        tail = chunk[keep:]
    yield from tail


# ------------------------------------------------------------------ MiniMax-Remover

def minimax(clip, masks, code: Path, device: str, progress, steps=6, size=81, overlap=8):
    """clip: uint8 RGB frames, masks: uint8 0/255 (sides divisible by 16). Yields the painted
    frames in order. The model was trained on 81 frames, so longer clips go in windows."""
    _use(code)
    stay_on_gpu(device)
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from minimax_remover.pipeline_minimax_remover import Minimax_Remover_Pipeline
    from minimax_remover.transformer_minimax_remover import Transformer3DModel
    w = code / "weights" / "minimax"
    pipe = Minimax_Remover_Pipeline(
        transformer=Transformer3DModel.from_pretrained(str(w / "transformer"), torch_dtype=torch.float16),
        vae=AutoencoderKLWan.from_pretrained(str(w / "vae"), torch_dtype=torch.float16),
        scheduler=UniPCMultistepScheduler.from_pretrained(str(w / "scheduler")))
    pipe.enable_vae_slicing()
    # The pipeline moves its parts to the GPU itself but takes the device from here.
    type(pipe)._execution_device = property(lambda self: torch.device(device))
    wins = windows(len(clip), size, overlap)

    def run():
        for k, (a, b) in enumerate(wins):
            print(f"[remove] MiniMax-Remover: part {k + 1} of {len(wins)}", flush=True)
            progress(a, len(clip))
            n = b - a
            idx = [*range(a, b), *[b - 1] * ((1 - n) % 4)]  # the model needs 4n + 1 frames
            img = torch.from_numpy(np.stack([clip[i] for i in idx])).to(device).half() / 127.5 - 1
            m = torch.from_numpy(np.stack([masks[i] for i in idx]) > 127).to(device).half()[..., None]
            with torch.no_grad():
                out = pipe(images=img, masks=m, num_frames=len(idx), height=m.shape[1], width=m.shape[2],
                           num_inference_steps=steps,
                           generator=torch.Generator(device="cpu").manual_seed(42)).frames[0]
            del img, m
            free(device)
            yield list(out[:n].astype(np.float32) * 255)

    for f in crossfade(run(), overlap):
        yield f.round().clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------ VideoMaMa

def mask_box(masks, w: int, h: int, buffer=0.10):
    """One box around the object over the whole clip, with some room; None if it's empty."""
    u = np.zeros((h, w), bool)
    for m in masks:
        u |= m > 127
    if not u.any():
        return None
    ys, xs = np.flatnonzero(u.any(1)), np.flatnonzero(u.any(0))
    dx, dy = int((xs[-1] - xs[0]) * buffer) + 8, int((ys[-1] - ys[0]) * buffer) + 8
    return (max(0, xs[0] - dx), max(0, ys[0] - dy), min(w, xs[-1] + 1 + dx), min(h, ys[-1] + 1 + dy))


def videomama(frames: list, masks: list, code: Path, device: str, write, progress, size=16, overlap=2):
    """frames: image paths, masks: 0-255 arrays at frame size. write(i, alpha 0..1) once per frame.
    Returns the number of lines it worked at."""
    _use(code)
    stay_on_gpu(device)
    from videomama.pipeline_svd_mask_numpy import VideoInferencePipeline
    h, w = masks[0].shape
    box = mask_box(masks, w, h)
    if box is None:
        raise ValueError("the tracked shape is empty on every frame")
    x1, y1, x2, y2 = box
    root = str(code / "weights" / "videomama")
    pipe = VideoInferencePipeline(root, root, device=device, weight_dtype=torch.float16,
                                  enable_model_cpu_offload=True, vae_encode_chunk_size=4)

    def run(lines):
        k = min(1.0, lines / min(x2 - x1, y2 - y1))
        small = tuple(max(64, round(v * k / 64) * 64) for v in (x2 - x1, y2 - y1))
        carry = None  # the last soft mattes guide the next window

        def part():
            nonlocal carry
            for a, b in windows(len(frames), size, overlap):
                progress(a, len(frames))
                img = [cv2.resize(cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2RGB)[y1:y2, x1:x2],
                                  small, interpolation=cv2.INTER_AREA) for i in range(a, b)]
                m = [((cv2.resize(masks[i][y1:y2, x1:x2], small, interpolation=cv2.INTER_NEAREST) > 127)
                      * 255).astype(np.uint8) for i in range(a, b)]
                m[:len(carry or [])] = carry or []
                out = [o[..., 0] for o in pipe.run(img, m, seed=42)]
                carry = out[-overlap:]
                yield [o.astype(np.float32) / 255 for o in out]

        for i, al in enumerate(crossfade(part(), overlap)):
            full = np.zeros((h, w), np.float32)
            full[y1:y2, x1:x2] = cv2.resize(al, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            write(i, full)

    for lines in (1080, 720, 480):
        try:
            run(lines)
            return lines
        except RuntimeError as e:  # includes OutOfMemoryError
            if "memory" not in str(e).lower() or lines == 480:
                raise
        free(device)
        print(f"[roto] VideoMaMa: not enough GPU memory at {lines} lines, trying fewer", flush=True)


# ------------------------------------------------------------------ held frames (animation on 2s / 3s)

LO, FRAC, MIN_BLOCKS = 0.4, 0.25, 4
DEFAULT_HI, MIN_HI, MAX_HI = 5.0, 2.0, 40.0


def _region(a, b):
    """Blocks to compare: inside both masks, or around both when the object is tiny."""
    k = np.ones((3, 3), np.uint8)
    inside = cv2.erode(((a >= 250) & (b >= 250)).astype(np.uint8), k)
    if inside.sum() >= MIN_BLOCKS:
        return inside > 0, False
    return cv2.dilate(((a > 0) | (b > 0)).astype(np.uint8), k) > 0, True


def _diff(a, b):
    region, small = _region(a[1], b[1])
    return np.abs(a[0][region] - b[0][region]), small


def _threshold(scores) -> float:
    """Neighbouring frames are either held (tiny difference) or new (large): the limit between
    both groups, from 2-means in log space. A fixed value when there are no two groups."""
    if len(scores) >= 10:
        scores = np.array(scores)
        x = np.log(np.maximum(scores, 0.5))
        t = x.mean()
        for _ in range(100):
            low, high = x[x <= t], x[x > t]
            if not len(low) or not len(high):
                break
            new = (low.mean() + high.mean()) / 2
            if abs(new - t) < 1e-5:
                break
            t = new
        low, high = x[x <= t], x[x > t]
        least = max(3, int(0.02 * len(x)))
        if min(len(low), len(high)) >= least and np.exp(high.mean() - low.mean()) >= 3:
            held = scores[x <= t]
            hi = np.clip(np.percentile(held, 97) * 1.5, MIN_HI, max(MIN_HI, np.exp(t)))
            return float(min(hi, max(MIN_HI, 3 * np.median(held)), MAX_HI))
    return DEFAULT_HI


def hold_groups(line, hi: float) -> list[list[int]]:
    """Runs of 2+ frames where the picture inside the object stays the same."""
    groups, i = [], 0
    while i < len(line):
        j = i + 1
        while line[i] is not None and j < len(line) and line[j] is not None:
            d, _ = _diff(line[i], line[j])
            if d.max() > hi or (d > hi * LO).mean() > FRAC:
                break
            j += 1
        if j - i > 1:
            groups.append(list(range(i, j)))
        i = j
    return groups


def hold_repeated(frames: list, object_dirs: list, masks_dir: Path) -> int:
    """Gives each object one mask for as long as its drawing is held, and rebuilds the combined
    masks on those frames. Returns how many masks were frozen."""
    lines = {d: [] for d in object_dirs}
    for f in frames:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        px = max(2, round(8 * img.shape[0] / 1080))
        grid = (max(1, img.shape[1] // px), max(1, img.shape[0] // px))
        blocks = cv2.resize(img.astype(np.float32), grid, interpolation=cv2.INTER_AREA)
        for d, line in lines.items():
            m = cv2.imread(str(d / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None or not (m > 127).any():
                line.append(None)
                continue
            cover = cv2.resize((m > 127).astype(np.float32), grid, interpolation=cv2.INTER_AREA)
            line.append((blocks, np.ceil(cover * 255).astype(np.uint8)))
    scores = []
    for line in lines.values():
        for a, b in zip(line, line[1:], strict=False):
            if a is not None and b is not None:
                d, small = _diff(a, b)
                if not small:
                    scores.append(float(d.max()))
    hi, frozen, touched = _threshold(scores), 0, set()
    for d, line in lines.items():
        for group in hold_groups(line, hi):
            files = [d / f"{frames[i].stem}.png" for i in group]
            pick = [files[i] for i in np.linspace(0, len(files) - 1, min(15, len(files))).astype(int)]
            pick = pick[len(pick) % 2 == 0:]  # an odd number has a real median
            med = np.median(np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in pick]), axis=0)
            for p in files:
                cv2.imwrite(str(p), med.astype(np.uint8))
            frozen += len(group) - 1
            touched.update(group)
    for i in touched:
        name = f"{frames[i].stem}.png"
        parts = [cv2.imread(str(d / name), cv2.IMREAD_GRAYSCALE) for d in object_dirs if (d / name).is_file()]
        cv2.imwrite(str(masks_dir / name), np.max(parts, axis=0))
    return frozen


def clear(d: Path):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)


# ------------------------------------------------------------------ SAM 2.1 trained on anime

ANIME = "Zarxrax/SAM2Anime"
# Meta's names -> transformers' names, in this order (as transformers' own SAM 2 converter does it).
RENAME = [(r"iou_prediction_head\.layers\.0", "iou_prediction_head.proj_in"),
          (r"iou_prediction_head\.layers\.1", "iou_prediction_head.layers.0"),
          (r"iou_prediction_head\.layers\.2", "iou_prediction_head.proj_out"),
          (r"output_upscaling\.0", "upscale_conv1"), (r"output_upscaling\.1", "upscale_layer_norm"),
          (r"output_upscaling\.3", "upscale_conv2"), (r"mask_downscaling\.0", "mask_embed.conv1"),
          (r"mask_downscaling\.1", "mask_embed.layer_norm1"), (r"mask_downscaling\.3", "mask_embed.conv2"),
          (r"mask_downscaling\.4", "mask_embed.layer_norm2"), (r"mask_downscaling\.6", "mask_embed.conv3"),
          ("dwconv", "depthwise_conv"), ("pwconv", "pointwise_conv"), ("fuser", "memory_fuser"),
          ("point_embeddings", "point_embed"),
          (r"pe_layer\.positional_encoding_gaussian_matrix", "shared_embedding.positional_embedding"),
          ("obj_ptr_tpos_proj", "temporal_positional_encoding_projection_layer"),
          ("no_obj_embed_spatial", "occlusion_spatial_embedding_parameter"),
          ("sam_prompt_encoder", "prompt_encoder"), ("sam_mask_decoder", "mask_decoder"),
          ("maskmem_tpos_enc", "memory_temporal_positional_encoding"), ("gamma", "scale"),
          (r"image_encoder\.neck", "vision_encoder.neck"), ("image_encoder", "vision_encoder.backbone"),
          (r"neck\.0", "neck.conv1"), (r"neck\.1", "neck.layer_norm1"), (r"neck\.2", "neck.conv2"),
          (r"neck\.3", "neck.layer_norm2"), ("pix_feat_proj", "feature_projection"),
          (r"patch_embed\.proj", "patch_embed.projection"), ("no_mem_embed", "no_memory_embedding"),
          ("no_mem_pos_enc", "no_memory_positional_encoding"), ("obj_ptr", "object_pointer"),
          (r"\.norm", ".layer_norm"), (r"trunk\.", ""), ("out_proj", "o_proj"),
          *((rf"mask_downsampler\.encoder\.{3 * n + k}\.", f"mask_downsampler.layers.{n}.{part}.")
            for n in range(4) for k, part in enumerate(("conv", "layer_norm"))),
          (r"mask_downsampler\.encoder\.12\.", "mask_downsampler.final_conv."),
          (r"(vision_encoder\.backbone\.blocks\.\d+\.mlp|mask_decoder\.transformer\.layers\.\d+\.mlp)\.layers\.0",
           r"\1.proj_in"),
          (r"(vision_encoder\.backbone\.blocks\.\d+\.mlp|mask_decoder\.transformer\.layers\.\d+\.mlp)\.layers\.1",
           r"\1.proj_out"),
          (r"(pred_obj_score_head|output_hypernetworks_mlps\.\d+|object_pointer_proj)\.layers\.0", r"\1.proj_in"),
          (r"(pred_obj_score_head|output_hypernetworks_mlps\.\d+|object_pointer_proj)\.layers\.1", r"\1.layers.0"),
          (r"(pred_obj_score_head|output_hypernetworks_mlps\.\d+|object_pointer_proj)\.layers\.2", r"\1.proj_out"),
          (r"(vision_encoder\.neck\.convs\.\d+)\.conv\.", r"\1."),
          (r"(memory_encoder)\.o_proj\.", r"\1.projection.")]


def load_anime(device: str, dtype):
    """(model, processor): SAM 2.1 Base+ with the anime weights, converted on the way in."""
    import re

    import transformers as T
    from huggingface_hub import hf_hub_download
    base = "facebook/sam2.1-hiera-base-plus"
    saved = torch.load(hf_hub_download(ANIME, "sam2.1_anime_v1.pt"), map_location="cpu", weights_only=True)
    state = {}
    for key, value in saved["model"].items():
        for a, b in RENAME:
            key = re.sub(a, b, key)
        state[key] = value
    state["shared_image_embedding.positional_embedding"] = \
        state["prompt_encoder.shared_embedding.positional_embedding"]
    state["prompt_encoder.point_embed.weight"] = torch.cat(
        [state.pop(f"prompt_encoder.point_embed.{i}.weight") for i in range(4)])
    model = T.Sam2VideoModel(T.Sam2VideoConfig.from_pretrained(base))
    model.load_state_dict(state)  # strict: a wrong name is an error, not a silent bad mask
    return model.to(device, dtype=dtype).eval(), T.Sam2VideoProcessor.from_pretrained(base)
