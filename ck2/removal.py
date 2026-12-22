"""Object removal (ProPainterX, from Sammie-Roto 2): what to download and where it goes.

It runs in the engine's own venv, so there is only one PyTorch. The code and weights are
non-commercial, so they aren't part of this app: `--task fetch-removal <engine>` downloads
them into <engine>/removal once the user has accepted the licence."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from . import tools

SAMMIE_COMMIT = "307e6df1be14a09c734d41df85cde4ca5d703278"
CODE_ZIP = f"https://github.com/Zarxrax/Sammie-Roto-2/archive/{SAMMIE_COMMIT}.zip"
PROPAINTER = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0"
WEIGHTS = (  # file under <engine>/removal/weights, URL, MD5 (the ones Sammie-Roto 2 checks)
    ("ProPainter.pth", f"{PROPAINTER}/ProPainter.pth", "83e3941395917f6c1943dcf2f7655454"),
    ("recurrent_flow_completion.pth", f"{PROPAINTER}/recurrent_flow_completion.pth",
     "2879dbdd08fa50c656ff3ff1659dd660"),
    ("memfof/model.safetensors",
     "https://huggingface.co/egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH/resolve/main/model.safetensors",
     "17ca039b45c73b392ab77e3053fde7db"),
)
LICENSE_URL = "https://github.com/sczhou/ProPainter/blob/main/LICENSE"
MARKER = "installed.json"  # written last: a half-finished download never counts as installed


def removal_dir(engine: Path) -> Path:
    return Path(engine) / "removal"


def installed(engine: Path) -> bool:
    return (removal_dir(engine) / MARKER).is_file()


def _md5(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def install(engine: Path):
    dest = removal_dir(engine)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / MARKER).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as td:
        arc = Path(td) / "sammie.zip"
        tools.download(CODE_ZIP, arc, "ProPainterX code")
        tools.unpack(arc, Path(td) / "src", strip_top=True)
        src = Path(td) / "src"
        shutil.rmtree(dest / "propainterx", ignore_errors=True)
        shutil.copytree(src / "propainterx", dest / "propainterx")
        (dest / "weights" / "memfof").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "checkpoints/propainterx/memfof/config.json", dest / "weights/memfof/config.json")
    for name, url, md5 in WEIGHTS:
        f = dest / "weights" / name
        if f.is_file() and _md5(f) == md5:
            print(f"{name}: already here")
            continue
        tools.download(url, f, name)
        if _md5(f) != md5:
            f.unlink()
            raise SystemExit(f"{name}: the download is damaged (checksum mismatch), try again")
    (dest / MARKER).write_text(json.dumps({"sammie": SAMMIE_COMMIT}))
    print(f"Object removal is ready in {dest}")
