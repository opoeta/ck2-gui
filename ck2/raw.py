"""Camera RAW and MXF: DaVinci Resolve Studio turns them into a movie next to the clip (plugins/shared/ck2_resolve.py)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from . import jobs, tools

STILLS = {".dng", ".ari", ".arx"}  # one file per frame: the folder is the clip
RAW_EXT = {".r3d", ".braw", ".crm", ".mxf", *STILLS}
LINE_RE = re.compile(r"^raw (\d+)/(\d+)$")


def clips(paths: list[Path]) -> list[Path]:
    """The RAW clips among what the user added."""
    out = []
    for p in (Path(p).expanduser().resolve() for p in paths):
        for f in sorted(p.iterdir()) if p.is_dir() else [p]:
            if f.suffix.lower() not in RAW_EXT:
                continue
            split = re.fullmatch(r"(.+_)(\d{3})", f.stem) if f.suffix.lower() == ".r3d" else None
            if split and split[2] != "001" and (f.parent / f"{split[1]}001{f.suffix}").exists():
                continue  # the next piece of a long R3D: Resolve reads it with the first
            clip = f.parent if f.suffix.lower() in STILLS else f
            if clip not in out:
                out.append(clip)
    return out


def job(clip: Path) -> jobs.Job:
    """The clip in the queue. Its movie may still have to be made."""
    j = jobs.Job(source=clip, input=clip, kind="video")
    j.input = jobs.default_out_dir(j, None) / f"{j.name}.mov"
    if clip.is_file():
        jobs.find_hints(j, clip)
    return j


def command(j: jobs.Job, cancel: Path) -> list[str]:
    """Makes j.input. Creating the file `cancel` stops it, and Resolve is left as it was."""
    cancel.unlink(missing_ok=True)
    cancel.parent.mkdir(parents=True, exist_ok=True)
    j.input.parent.mkdir(parents=True, exist_ok=True)
    py = tools.bundled_python(tools.bundled_dir())
    return [str(py) if py.is_file() else sys.executable, "-u",
            str(tools.resource_root() / "plugins" / "shared" / "ck2_resolve.py"), str(j.source), str(j.input), str(cancel)]
