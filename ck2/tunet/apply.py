"""Added by ck2-gui: runs a trained model over a clip or a folder of frames.

    python apply.py --checkpoint tunet_latest.pth --input PATH --output PATH

A video comes out as ProRes 422 HQ at the source's frame rate, a folder as PNG frames.
Everything is made in <output>.part first; --output only appears when it is complete."""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from device import pick_device
from inference import NORM_MEAN, NORM_STD, denormalize, load_model_and_config, process_image
from prepare import extract, images, matrix_of, video_info


def encode(frames: Path, source: Path, out: Path):
    info = video_info(source)
    matrix = matrix_of(info)
    space = info.get("color_space") or {"bt709": "bt709", "bt601": "smpte170m"}[matrix]
    keep = "".join(f":{opt}={info[key]}" for opt, key in
                   (("color_primaries", "color_primaries"), ("color_trc", "color_transfer"))
                   if info.get(key, "unknown") != "unknown")
    vf = f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv422p10le,setparams=colorspace={space}{keep}"
    if subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", info.get("r_frame_rate", "24/1"),
                       "-i", str(frames / "%06d.png"), "-vf", vf, "-c:v", "prores_ks", "-profile:v", "3",
                       str(out)]).returncode:
        raise SystemExit(f"[error] ffmpeg couldn't write {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if not a.checkpoint.is_file():
        raise SystemExit(f"[error] No trained model: {a.checkpoint} doesn't exist")
    if a.output.resolve() == a.input.resolve():
        raise SystemExit("[error] The result can't replace the source")
    video = a.input.is_file()
    work = a.output.with_name(a.output.name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    device = torch.device(pick_device())
    model, res = load_model_and_config(str(a.checkpoint), device)
    source = a.input
    if video:
        source = work / "source"
        extract(a.input, source)
    frames = images(source) if source.is_dir() else []
    if not frames:
        raise SystemExit(f"[error] No images in {a.input}")
    done = work / "done"
    transform = T.Compose([T.ToTensor(), T.Normalize(mean=NORM_MEAN, std=NORM_STD)])
    logging.getLogger().setLevel(logging.WARNING)
    for i, f in enumerate(frames, 1):
        out = done / f"{f.stem}.png"
        if out.exists():
            raise SystemExit(f"[error] Two frames are called {f.stem}: keep one file type in the folder")
        with Image.open(f) as img:
            if min(img.size) < res:
                raise SystemExit(f"[error] {f.name} is {img.width}×{img.height}, smaller than the "
                                 f"model's size {res}")
        process_image(model, str(f), str(out), res, res // 2, device, 1, transform, denormalize, False)
        if not out.exists():  # process_image only logs its errors
            raise SystemExit(f"[error] {f.name} failed, see the lines above")
        print(f"frame {i}/{len(frames)}", flush=True)

    if video:
        print("Writing the ProRes clip…", flush=True)
        encode(done, a.input, work / a.output.name)
        (work / a.output.name).replace(a.output)
    else:
        if a.output.exists():
            shutil.rmtree(a.output)
        done.replace(a.output)
    shutil.rmtree(work, ignore_errors=True)
    print(f"Saved {a.output}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
