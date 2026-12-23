"""Extra models from Sammie-Roto 2 (object removal, VideoMaMa edges): what to download and where.

They run in the engine's own venv, so there is only one PyTorch. Their code and weights are
non-commercial, so they aren't part of this app: `--task fetch-extra <kit> <engine>` downloads
a kit into <engine>/removal once the user has accepted its licence."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import tools
from .i18n import N_

SAMMIE_COMMIT = "307e6df1be14a09c734d41df85cde4ca5d703278"
CODE_ZIP = f"https://github.com/Zarxrax/Sammie-Roto-2/archive/{SAMMIE_COMMIT}.zip"
PROPAINTER = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0"
HF = "https://huggingface.co"
# Goes to its own folder (removal/libs): the engine's environment isn't changed.
DIFFUSERS = ("diffusers==0.35.2", "accelerate==1.12.0", "psutil==7.1.3", "importlib_metadata==8.7.0", "zipp==3.23.0")

# code: folder copied from Sammie-Roto 2; configs: its checkpoints/ files (from, to);
# weights: file under removal/weights, URL, MD5 (the ones Sammie-Roto 2 checks)
KITS = {
    "propainter": {
        "name": "ProPainter", "size": "480 MB", "code": "propainterx", "libs": (),
        "marker": "installed.json",
        "credit": N_("ProPainter, by S-Lab, NTU: free for non-commercial use only."),
        "license": N_("<b>ProPainter</b> is made by S-Lab, Nanyang Technological University. Its licence is "
                      "the <b>S-Lab License 1.0</b>. You can use it for free for <b>non-commercial work "
                      "only</b>. For commercial work, such as paid client jobs, you need permission from "
                      "its authors."),
        "url": "https://github.com/sczhou/ProPainter/blob/main/LICENSE",
        "configs": (("propainterx/memfof/config.json", "memfof/config.json"),),
        "weights": (
            ("ProPainter.pth", f"{PROPAINTER}/ProPainter.pth", "83e3941395917f6c1943dcf2f7655454"),
            ("recurrent_flow_completion.pth", f"{PROPAINTER}/recurrent_flow_completion.pth",
             "2879dbdd08fa50c656ff3ff1659dd660"),
            ("memfof/model.safetensors",
             f"{HF}/egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH/resolve/main/model.safetensors",
             "17ca039b45c73b392ab77e3053fde7db")),
    },
    "minimax": {
        "name": "MiniMax-Remover", "size": "3 GB", "code": "minimax_remover", "libs": DIFFUSERS,
        "marker": "minimax.json",
        "credit": N_("MiniMax-Remover, by Bojia Zi and others: free for non-commercial use only."),
        "license": N_("<b>MiniMax-Remover</b> is made by Bojia Zi and others. Its licence is <b>CC BY-NC 4.0</b>. "
                      "You can use it for free for <b>non-commercial work only</b>. For commercial work, such "
                      "as paid client jobs, you need permission from its authors."),
        "url": f"{HF}/zibojia/minimax-remover",
        "configs": tuple((f"minimax/{f}", f"minimax/{f}") for f in
                         ("scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json")),
        "weights": tuple((f"minimax/{d}/diffusion_pytorch_model.safetensors",
                          f"{HF}/zibojia/minimax-remover/resolve/main/{d}/diffusion_pytorch_model.safetensors",
                          md5) for d, md5 in (("transformer", "183c7a631e831f73f8da64c5c4d83e2f"),
                                              ("vae", "3f80444947443d8f36c0ed2497c20c8d"))),
    },
    "videomama": {
        "name": "VideoMaMa", "size": "3 GB", "code": "videomama", "libs": DIFFUSERS,
        "marker": "videomama.json",
        "credit": N_("VideoMaMa, by Sangbeom Lim and others: free for non-commercial use only."),
        "license": N_("<b>VideoMaMa</b> is made by Sangbeom Lim and others. Its licence is <b>CC BY-NC 4.0</b>. "
                      "You can use it for free for <b>non-commercial work only</b>. For commercial work, such "
                      "as paid client jobs, you need permission from its authors. It includes part of Stable "
                      "Video Diffusion, under the Stability AI Community License."),
        "url": f"{HF}/SammyLim/VideoMaMa",
        "configs": tuple((f"videomama/{f}", f"videomama/{f}") for f in
                         ("model_index.json", "scheduler/scheduler_config.json", "unet/config.json",
                          "vae/config.json")),
        "weights": (("videomama/unet/diffusion_pytorch_model.safetensors",
                     f"{HF}/SammyLim/VideoMaMa/resolve/main/unet/diffusion_pytorch_model.safetensors",
                     "c8d457d4d5eb90f274bd441df60c8e47"),
                    ("videomama/vae/diffusion_pytorch_model.fp16.safetensors",
                     f"{HF}/stabilityai/stable-video-diffusion-img2vid-xt/resolve/main/vae/"
                     "diffusion_pytorch_model.fp16.safetensors", "46a0af9a794fb405221988a7e2b1396b")),
    },
}


def removal_dir(engine: Path) -> Path:
    return Path(engine) / "removal"


def installed(engine: Path, kit: str = "propainter") -> bool:
    return (removal_dir(engine) / KITS[kit]["marker"]).is_file()


def _md5(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def install(engine: Path, kit: str = "propainter"):
    k = KITS[kit]
    dest = removal_dir(engine)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / k["marker"]).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as td:
        arc = Path(td) / "sammie.zip"
        tools.download(CODE_ZIP, arc, f"{k['name']} code")
        tools.unpack(arc, Path(td) / "src", strip_top=True)
        src = Path(td) / "src"
        shutil.rmtree(dest / k["code"], ignore_errors=True)
        shutil.copytree(src / k["code"], dest / k["code"])
        for a, b in k["configs"]:
            to = dest / "weights" / b
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "checkpoints" / a, to)
    if k["libs"]:
        from .jobs import venv_python
        from .plat import GPU
        subprocess.run([tools.uv(), "pip", "install", "--python", str(venv_python(Path(engine))), "--no-deps",
                        "--target", str(dest / "libs"), *tools.pip_from(GPU), *k["libs"]], check=True)
    for name, url, md5 in k["weights"]:
        f = dest / "weights" / name
        if f.is_file() and _md5(f) == md5:
            print(f"{name}: already here")
            continue
        tools.download(url, f, f"{k['name']}: {f.name}")
        if _md5(f) != md5:
            f.unlink()
            raise SystemExit(f"{name}: the download is damaged (checksum mismatch), try again")
    (dest / k["marker"]).write_text(json.dumps({"sammie": SAMMIE_COMMIT}))  # last: only when complete
    print(f"{k['name']} is ready in {dest}")
