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
FULL_PART = 4_000_000_000  # bytes; the camera starts the next part at 3.88 GiB (4.16e9)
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
    return rate(json.loads(p.stdout))


def rate(info: dict) -> float:
    """Frames a second, from what `ck2-raw info` says."""
    n, d = info["fps"].split("/")
    return int(n) / int(d)


def auto_scale(info: dict) -> int:
    """What ck2-raw takes when no size is asked for: the largest up to 4096 wide."""
    return next((s for s in info["sizes"] if s["width"] <= 4096), info["sizes"][-1])["scale"]


def _tc_base(info: dict) -> tuple[int, int]:
    """(frames a second the timecode counts, numbers it skips each minute: only drop frame, written with ";")."""
    base = round(rate(info))
    return base, base // 15 if ";" in info.get("timecode", "") else 0


def _tc_count(text: str, base: int, drop: int) -> int | None:
    digits = re.findall(r"\d+", text)
    if len(digits) == 1:  # typed without separators: 23134016
        digits = re.findall(r"..", digits[0].zfill(8)[-8:])
    if not 1 <= len(digits) <= 4:
        return None
    h, m, s, f = [0] * (4 - len(digits)) + [int(x) for x in digits]
    return ((h * 60 + m) * 60 + s) * base + f - drop * (h * 60 + m - (h * 60 + m) // 10)


def timecode(info: dict, frame: int) -> str:
    """The clip's timecode at a frame counted from 0."""
    base, drop = _tc_base(info)
    n = (_tc_count(info.get("timecode", ""), base, drop) or 0) + frame
    if drop:
        tens, rest = divmod(n, base * 600 - 9 * drop)
        n += 9 * drop * tens + drop * max(0, (rest - drop) // (base * 60 - drop))
    s, f = divmod(n, base)
    return f"{s // 3600 % 24:02}:{s // 60 % 60:02}:{s % 60:02}{';' if drop else ':'}{f:02}"


def frame_at(info: dict, text: str) -> int | None:
    """The frame of a typed timecode, the nearest one the clip has. None: not a timecode."""
    base, drop = _tc_base(info)
    n = _tc_count(text, base, drop)
    if n is None:
        return None
    n -= _tc_count(info.get("timecode", ""), base, drop) or 0
    day = _tc_count("24:00:00:00", base, drop)
    return n + day if 0 <= n + day < info["frames"] else min(max(n, 0), info["frames"] - 1)  # past midnight


def missing_part(clip: Path) -> str:
    """A long R3D comes in parts of about 4 GB (_001, _002…). The name of the part that should follow the last one
    here, or "" when nothing seems to be missing."""
    m = re.fullmatch(r"(.+_)(\d{3})", clip.stem) if clip.suffix.lower() == ".r3d" else None
    if not m:
        return ""
    n = int(m[2])
    while (following := clip.with_name(f"{m[1]}{n + 1:03d}{clip.suffix}")).exists():
        n += 1
    last = clip.with_name(f"{m[1]}{n:03d}{clip.suffix}")
    return following.name if last.stat().st_size > FULL_PART else ""


def missing_text(clip: Path, part: str) -> str:
    return tr("{name} may be incomplete: its last part is full (about 4 GB), and {part} isn't next to it. Only the "
              "frames in this folder can be read. If there are more parts on the camera card, copy them here.",
              name=clip.name, part=part)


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


def job(clip: Path, scale: int = 0, linear: bool = False, span: tuple[int, int] | None = None) -> jobs.Job:
    """The clip in the queue. Its movie may still have to be made. scale: 1, 2, 4, 8, or 0 for the largest up to 4096
    wide. linear: EXR frames instead of a movie. span: only these frames, (first, last) from 0. All only with ck2-raw,
    and in the name: another choice, another file."""
    j = jobs.Job(source=clip, input=clip, kind="video")
    name, ext = j.name, ".mov"
    if reader(clip):
        name += (f"_1-{scale}" if scale else "") + (f"_f{span[0]}-{span[1]}" if span else "")
        if linear:
            j.kind, name, ext = "frames", name + "_linear", ""
    j.input = jobs.default_out_dir(j, None) / f"{name}{ext}"
    if clip.is_file() and not (span and span[0]):  # a hint starts at the clip's frame 0: later frames don't match it
        jobs.find_hints(j, clip)
    return j


def command(j: jobs.Job, cancel: Path, resolve: bool = False) -> list[str]:
    """Makes j.input. Creating the file `cancel` stops it, and Resolve is left as it was. resolve: not with ck2-raw."""
    cancel.unlink(missing_ok=True)
    cancel.parent.mkdir(parents=True, exist_ok=True)
    j.input.parent.mkdir(parents=True, exist_ok=True)
    exe = None if resolve else reader(j.source)
    if exe:
        scale, span, linear = j.raw_choice
        return [exe, "convert", str(j.source), str(j.input), "--cancel", str(cancel), "--ffmpeg", tools.ffmpeg(),
                *(["--scale", str(scale)] if scale else []), *(["--color", "linear"] if linear else []),
                *(["--start", str(span[0]), "--count", str(span[1] - span[0] + 1)] if span else [])]
    py = tools.bundled_python(tools.bundled_dir())
    return [str(py) if py.is_file() else sys.executable, "-u",
            str(tools.resource_root() / "plugins" / "shared" / "ck2_resolve.py"), str(j.source), str(j.input), str(cancel)]
