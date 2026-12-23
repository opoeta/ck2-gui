"""Camera RAW and MXF, turned into a movie next to the clip: R3D and BRAW by ck2-raw when it is there (a separate
program, its SDKs aren't free software), everything else by DaVinci Resolve Studio (plugins/shared/ck2_resolve.py)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import jobs, tools
from .i18n import N_, tr

STILLS = {".dng", ".ari", ".arx"}  # one file per frame: the folder is the clip
RAW_EXT = {".r3d", ".braw", ".crm", ".mxf", *STILLS}
READER_EXT = {".r3d", ".braw"}
LINE_RE = re.compile(r"^raw (\d+)/(\d+)$")
# What ck2_resolve.py says when it fails. It runs outside the app and writes English: the log keeps its
# line, the window shows it with tr().
ERRORS = (
    N_("Camera RAW is read through DaVinci Resolve Studio. Open it with a project, check that "
       "Preferences > System > General > External scripting using is Local, and try again."),
    N_("Resolve is rendering. Try again when it's done."),
    N_("Resolve offers no suitable codec to read this clip with."),
    N_("Resolve doesn't tell this clip's resolution."),
    N_("Resolve couldn't make a temporary timeline."),
    N_("Resolve couldn't put the clip in a temporary timeline."),
    N_("Resolve refused the render settings."),
    N_("Resolve couldn't start rendering the clip."),
    N_("Resolve couldn't render the clip."),
    N_("Resolve couldn't make a temporary bin."),
    N_("Resolve can't read this clip."),
    N_("The disk is full."),
    N_("Not enough disk space"),
    N_("ffmpeg couldn't write the file."),
)


def reader(clip: Path) -> str | None:
    """ck2-raw, for the clips it can read. It never comes in our package: CK2_RAW or the data folder."""
    exe = Path(os.environ.get("CK2_RAW") or tools.data_dir() / "ck2-raw" / tools.exe("ck2-raw"))
    return str(exe) if clip.suffix.lower() in READER_EXT and exe.is_file() else None


def resolve_may_read(error: str) -> bool:
    """ck2-raw failed because of its SDK, not because of the disk or a damaged frame."""
    return error.startswith(("The RED SDK", "The Blackmagic RAW SDK", "The camera maker's SDK"))


def fps(clip: Path) -> float:
    p = subprocess.run([reader(clip), "info", str(clip)], capture_output=True, encoding="utf-8", check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    n, d = json.loads(p.stdout)["fps"].split("/")
    return int(n) / int(d)


def explain(error: str) -> str:
    """The failure in the app's language. No text at all: what Resolve needs. An unknown one stays as it came."""
    if error.startswith("Resolve can't read "):  # followed by the clip's path
        return tr("Resolve can't read this clip.")
    damaged = re.match(r"Frame (\d+) can't be read", error)
    if damaged:
        return tr("Frame {n} of this clip is damaged.", n=damaged[1])
    known = next((e for e in ERRORS if error.startswith(e)), "")  # a detail may follow the sentence
    return tr(known) if known else error or tr(ERRORS[0])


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


def job(clip: Path, scale: int = 0, linear: bool = False) -> jobs.Job:
    """The clip in the queue. Its movie may still have to be made. scale: 1, 2, 4, 8, or 0 for the largest up to 4096
    wide. linear: EXR frames instead of a movie. Both only with ck2-raw, and in the name: another choice, another file."""
    j = jobs.Job(source=clip, input=clip, kind="video")
    name, ext = j.name, ".mov"
    if reader(clip):
        name += f"_1-{scale}" if scale else ""
        if linear:
            j.kind, name, ext = "frames", name + "_linear", ""
    j.input = jobs.default_out_dir(j, None) / f"{name}{ext}"
    if clip.is_file():
        jobs.find_hints(j, clip)
    return j


def command(j: jobs.Job, cancel: Path, resolve: bool = False) -> list[str]:
    """Makes j.input. Creating the file `cancel` stops it, and Resolve is left as it was. resolve: not with ck2-raw."""
    cancel.unlink(missing_ok=True)
    cancel.parent.mkdir(parents=True, exist_ok=True)
    j.input.parent.mkdir(parents=True, exist_ok=True)
    exe = None if resolve else reader(j.source)
    if exe:
        scale = re.search(r"_1-([1248])(_linear)?$", j.input.stem[len(j.name):])
        return [exe, "convert", str(j.source), str(j.input), "--cancel", str(cancel), "--ffmpeg", tools.ffmpeg(),
                *(["--scale", scale[1]] if scale else []), *(["--color", "linear"] if j.kind == "frames" else [])]
    py = tools.bundled_python(tools.bundled_dir())
    return [str(py) if py.is_file() else sys.executable, "-u",
            str(tools.resource_root() / "plugins" / "shared" / "ck2_resolve.py"), str(j.source), str(j.input), str(cancel)]
