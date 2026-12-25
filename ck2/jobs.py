"""Clip discovery, hint matching and engine argument building.

Pure Python (no Qt) so it can be tested on its own. Two engines:

  cuda: official nikopueringer/CorridorKey2.0 (Linux/Windows + NVIDIA), infer.py
  mlx:  community peterteravskis/corridorkey-v2-mlx (Apple Silicon)

The hint-matching rules mirror CorridorKey 2.0's run_interactive.py:

  shot.mp4  + shot_AlphaHint.mp4   -> full hint video
  shot.mp4  + shotFrameHint.png    -> first-frame hint
  shot.mp4  + shot_AlphaHint.png   -> first-frame hint (legacy naming)
  shot/Input/*.exr + shot/AlphaHint/  -> frame sequence + hint sequence
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

from .i18n import N_, tr

# The engines' licence forbids passing copies on, so they come from their authors, always in the version this app was
# tested with: a change of theirs can't break it. Move the commit only after testing the new one.
REPO_URL = "https://github.com/nikopueringer/CorridorKey2.0"
REPO_COMMIT = "485f5e9ab759ead6138cc990776184b59d6ea971"
PYTHON_VERSION = "3.12"

MLX_REPO_URL = "https://github.com/peterteravskis/corridorkey-v2-mlx"
MLX_REPO_COMMIT = "74065491ebd2eddea494ab34c15a6d84d7415353"
MLX_HF_REPO = {"fp32": "cdelta/CorridorKey-v2-MLX-fp32",
               "fp16": "cdelta/CorridorKey-v2-MLX-fp16",
               "q8": "cdelta/CorridorKey-v2-MLX-8bit"}
MLX_PRECISION_TEXT = {
    "fp32": N_("FP32 – reference quality (~7 GB RAM at 720p)"),
    "fp16": N_("FP16 – near-identical, less memory (~4 GB at 720p)"),
    "q8": N_("8-bit – lowest memory (~3.3 GB at 720p), small matte changes"),
}
# Padded (height, width) shapes the published MLX profiles exist for.
MLX_PROFILES = [(768, 1280), (1024, 1536)]

VIDEO_EXT = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}
FRAME_EXT = {".png", ".jpg", ".jpeg", ".exr"}
# Scene-linear EXR to the sRGB curve (ffmpeg 8 and later have no -apply_trc).
LINEAR_TO_SRGB = "zscale=tin=linear:pin=709:min=gbr:t=iec61966-2-1:p=709:m=gbr"

# Files download_weights.py puts in place; the runtime refuses to start without them.
WEIGHT_FILES = [
    "weights/corridorkey_v2.safetensors",
    "weights/foundation_stats.safetensors",
    "vfms/cradio/C-RADIOv4-SO400M/hf_model.py",
    "vfms/cradio/C-RADIOv4-SO400M/model.safetensors",
    "vfms/moge/model.pt",
    "vfms/rvm/pretrain_rvm_small16_256_204031069.npz",
]

ALL_OUTPUTS = ["alpha", "fg", "checker", "cutout"]
# What was chosen when a camera RAW was converted, at the end of the file's name (raw.job writes it).
RAW_CHOICE = re.compile(r"(?:_1-([1248]))?(?:_f(\d+)-(\d+))?(_linear)?")


# ---------------------------------------------------------------- engine state

def venv_python(engine: Path) -> Path:
    from .tools import venv_python as vp  # venv\Scripts\python.exe on Windows
    return vp(engine)


def missing_weights(engine: Path) -> list[str]:
    return [f for f in WEIGHT_FILES if not (engine / f).is_file()]


def mlx_model_root(engine: Path, precision: str) -> Path:
    """What to pass as --model-root (one download folder per precision)."""
    return engine / "models" / precision


def mlx_profile_root(engine: Path, precision: str) -> Path:
    """Where the profiles really live: the CLI appends fp16/ or q8/."""
    root = mlx_model_root(engine, precision)
    return root if precision == "fp32" else root / precision


def mlx_missing(engine: Path, precision: str) -> list[Path]:
    root = mlx_profile_root(engine, precision)
    need: list[Path] = []
    for h, w in MLX_PROFILES:
        one = root / f"{h}x{w}-t1"
        need.append(one / "stats.json")
        for comp in ("rvm", "foundations", "stage1", "stage2"):
            need += [one / comp / "graph.json", one / comp / "weights.safetensors"]
        four = root / f"{h}x{w}-t4" / "stage1"
        need += [four / "graph.json", four / "weights.safetensors"]
    return [p for p in need if not p.is_file()]


def engine_problem(engine: Path, backend: str = "cuda",
                   precision: str = "fp32") -> str | None:
    """Return a human-readable reason the engine can't run yet, or None."""
    if backend == "mlx":
        if not (engine / "corridorkey_mlx" / "cli.py").is_file():
            return tr("The CorridorKey MLX engine is not installed in {folder}.", folder=engine)
        if not venv_python(engine).exists():
            return tr("The engine is not fully installed yet.")
        if mlx_missing(engine, precision):
            return tr("The {precision} model files are missing.", precision=precision.upper())
        return None
    if not (engine / "infer.py").is_file():
        return tr("CorridorKey 2.0 is not installed in {folder}.", folder=engine)
    if not venv_python(engine).exists():
        return tr("The engine is not fully installed yet.")
    if missing_weights(engine):
        return tr("The model files are missing.")
    return None


# ---------------------------------------------------------------- discovery

@dataclass
class Job:
    source: Path               # what the user added (file or shot folder)
    input: Path                # what gets passed to --input
    kind: str                  # "video" | "frames"
    hint_mode: str = "none"    # "none" | "first" | "video"
    hint_path: Path | None = None
    out_dir: Path | None = None  # per-job override; None = default
    status: str = "queued"     # queued | running | done | failed | cancelled
    note: str = ""
    original_input: Path | None = None  # set when Roto swapped in a garbage-matted copy
    roto_dir: Path | None = None
    empty: bool = False        # the last key came out black from start to end
    made: list[str] | None = None  # the recipe() its outputs were made with
    refine: dict = field(default_factory=dict)  # fine adjust: only what differs from refine.DEFAULT
    marks: list[int] | None = None  # the three frames of the test; None = the default ones
    spans: list[list[int]] | None = None  # the [first, last] frames to key, in order, from 0; None = the whole clip
    name: str = ""             # set once: a file that goes away later doesn't change it
    twin: int = 0              # n: another clip in the queue has its name and folder, so this one gets out_<name>_n
    replaces: Job | None = field(default=None, repr=False, compare=False)  # another part of the RAW, still in the queue

    def __post_init__(self):
        self.name = self.name or (self.source.stem if self.source.is_file() else self.source.name)

    @property
    def span(self) -> list[int] | None:
        """From the first range to the last one: what the output files cover."""
        return [self.spans[0][0], self.spans[-1][1]] if self.spans else None

    @property
    def raw_choice(self) -> tuple[int, tuple[int, int] | None, bool]:
        """(scale, (first, last) frame or None for the whole clip, linear) of a converted camera RAW."""
        made = self.original_input or self.input
        name = made.name.removesuffix(".mov")
        m = RAW_CHOICE.fullmatch(name[len(self.name):]) if made != self.source and name.startswith(self.name) else None
        if not m:
            return 0, None, False
        return int(m[1] or 0), (int(m[2]), int(m[3])) if m[2] else None, bool(m[4])

    @property
    def work_name(self) -> str:
        """The name for what is made from the clip. A part of a camera RAW has its own: masks and outputs
        of other frames never mix with it."""
        span = self.raw_choice[1]
        return self.name + (f"_f{span[0]}-{span[1]}" if span else "")


def is_hint_name(name: str) -> bool:
    n = name.lower()
    return "_alphahint" in n or "framehint" in n


def _frames_in(d: Path) -> list[Path]:
    try:
        return sorted(p for p in d.iterdir()
                      if p.is_file() and p.suffix.lower() in FRAME_EXT)
    except OSError:
        return []


def missing_frames(files: list[Path]) -> tuple[int, str]:
    """How many numbers a sequence skips, and which ("3, 4, 6–9"). (0, "") also for one that isn't numbered, or
    that skips evenly (every second frame, time stamps)."""
    found = [re.fullmatch(r"(.*?)(\d+)", f.stem) for f in files if not is_hint_name(f.name)]
    if len(found) < 2 or None in found or len({m[1] for m in found}) > 1:
        return 0, ""
    nums = sorted({int(m[2]) for m in found})
    steps = [b - a for a, b in zip(nums, nums[1:])]
    if not steps or max(steps) == 1 or len(steps) > 1 and min(steps) == max(steps):
        return 0, ""
    holes = [(a + 1, b - 1) for a, b in zip(nums, nums[1:]) if b - a > 1]
    which = ", ".join(f"{a}" if a == b else f"{a}–{b}" for a, b in holes[:6]) + ("…" if len(holes) > 6 else "")
    return sum(b - a + 1 for a, b in holes), which


def _subdir(d: Path, name: str) -> Path | None:
    try:
        for item in d.iterdir():
            if item.is_dir() and item.name.lower() == name:
                return item
    except OSError:
        pass
    return None


def find_hint_video(clip: Path) -> Path | None:
    prefix = f"{clip.stem.lower()}_alphahint"
    for item in sorted(clip.parent.iterdir()):
        if (item.is_file() and item.suffix.lower() in VIDEO_EXT
                and item.name.lower().startswith(prefix)):
            return item
    return None


def find_frame_hint(clip: Path) -> Path | None:
    base = clip.stem.lower()
    frame_hints, legacy = [], []
    for item in sorted(clip.parent.iterdir()):
        if not (item.is_file() and item.suffix.lower() in FRAME_EXT):
            continue
        stem = item.stem.lower()
        if not stem.startswith(base):
            continue
        rest = stem[len(base):].lstrip("_- ")
        if rest.startswith("framehint"):
            frame_hints.append(item)
        elif rest.startswith("alphahint"):
            legacy.append(item)
    hits = frame_hints or legacy
    return hits[0] if hits else None


def job_for_file(p: Path) -> Job | None:
    if p.suffix.lower() not in VIDEO_EXT or is_hint_name(p.name):
        return None
    job = Job(source=p, input=p, kind="video")
    find_hints(job, p)
    return job


def find_hints(job: Job, p: Path):
    """The matte that lies next to clip p, if any."""
    hv = find_hint_video(p)
    if hv:
        job.hint_mode, job.hint_path = "video", hv
    else:
        fh = find_frame_hint(p)
        if fh:
            job.hint_mode, job.hint_path = "first", fh


def _shot_job(d: Path) -> Job | None:
    """A folder that is itself one shot (Input/ layout or loose frames)."""
    inp = _subdir(d, "input")
    if inp and _frames_in(inp):
        job = Job(source=d, input=inp, kind="frames")
        hint = _subdir(d, "alphahint")
        if hint and _frames_in(hint):
            job.hint_mode, job.hint_path = "video", hint
        return job
    # Loose frames: real frames (not hint images) and no videos alongside,
    # otherwise it's a batch folder that happens to hold a FrameHint.png.
    frames = [f for f in _frames_in(d) if not is_hint_name(f.name)]
    has_video = any(p.is_file() and p.suffix.lower() in VIDEO_EXT for p in d.iterdir())
    if frames and not has_video:
        return Job(source=d, input=d, kind="frames")
    return None


def jobs_for_dir(d: Path) -> list[Job]:
    shot = _shot_job(d)
    if shot:
        return [shot]
    # Batch folder: one level of clips and shot folders.
    jobs: list[Job] = []
    for item in sorted(d.iterdir()):
        if item.is_file():
            j = job_for_file(item)
        elif item.is_dir():
            j = _shot_job(item)
        else:
            j = None
        if j:
            jobs.append(j)
    return jobs


def jobs_from_paths(paths: list[Path]) -> list[Job]:
    jobs: list[Job] = []
    for p in paths:
        p = Path(p).expanduser().resolve()
        if p.is_dir():
            jobs.extend(jobs_for_dir(p))
        elif p.is_file():
            j = job_for_file(p)
            if j:
                jobs.append(j)
    return jobs


# ---------------------------------------------------------------- run settings

@dataclass
class RunSettings:
    temp_dir: Path
    outputs: list[str] = field(default_factory=lambda: ["alpha", "fg"])  # the two that fine adjust works on
    output_format: str = "video"     # video | exr
    exr_dtype: str = "half"          # half | float
    despill: float = 0.5
    cutout_linear: bool = False
    hint_quality: float = 0.95
    carry_hint: bool = True
    carry_hint_quality: float = 0.95
    frame_fps: float = 24.0
    frame_linear: bool = False
    auto_memory: bool = True
    hann_chunk: int = 48
    hann_stride: int = 24
    low_vram: bool = False
    shared_vram: bool = True         # may spill into shared GPU memory (system RAM)
    num_frames: int = -1             # -1 = whole clip; a clip's own range (Job.span) goes first
    out_parent: Path | None = None   # None = next to each clip
    # MLX (Mac) only
    precision: str = "fp32"
    screen: str = "green"
    mlx_window: int = 4              # 4 = temporal profile, 1 = single frame
    mlx_fit: bool = True             # scale clips to a size the model has


def default_out_dir(job: Job, out_parent: Path | None) -> Path:
    parent = out_parent if out_parent else job.source.parent
    return parent / (f"out_{job.name}" + (f"_{job.twin}" if job.twin else ""))


def job_out_dir(job: Job, s: RunSettings) -> Path:
    return job.out_dir or default_out_dir(job, s.out_parent)


def out_key(job: Job, s: RunSettings) -> tuple[str, str]:
    """Clips with the same one write the same files."""
    return os.path.normcase(os.path.abspath(job_out_dir(job, s))), os.path.normcase(raw_clip_name(job.input))


# ---------------------------------------------------------------- GPU memory

# Started before the engine (Python runs sitecustomize.py from PYTHONPATH by itself):
# keeps PyTorch inside the GPU's own memory, so running out of it is an error
# instead of a slow spill into shared GPU memory (system RAM). The engine itself
# isn't changed.
TURN_HOOK = """\
# One engine at a time on this computer, whether the app or a plugin started it: each one counts on all of the GPU.
# The system drops the lock when the process ends, however it ends. The same file as in the OpenFX plugin's runner.
import os
import sys


def wait_turn():
    \"\"\"The open lock file (closing it gives the turn back), or None where there is no place for it.\"\"\"
    import errno
    import time
    try:
        os.makedirs(os.path.expanduser("~/.ck2-gui"), exist_ok=True)
        turn = open(os.path.expanduser("~/.ck2-gui/engine.lock"), "a+b", buffering=0)
    except OSError:
        return None  # go on without waiting
    told = False
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                turn.seek(0)
                msvcrt.locking(turn.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return turn
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EAGAIN):
                return turn  # a disk that can't lock
            if not told:
                print("[ck2] waiting for another key to finish", flush=True)
            told = True
            time.sleep(1)


if any(a.endswith(("infer.py", "apple_gpu.py")) for a in getattr(sys, "orig_argv", ())):
    turn = wait_turn()

"""

VRAM_HOOK = """\
# CorridorKey: keep PyTorch inside the GPU's own memory (no spill into shared GPU memory).
import os
if os.name == "nt" or os.environ.get("CK2_NO_SHARED_VRAM") == "1":
    try:
        import subprocess
        import torch
        ask = torch.cuda.mem_get_info

        def free_now(device=None):
            # On Windows PyTorch doesn't see the memory other programs hold (Resolve, Nuke...): the driver does.
            free, total = ask(device)
            try:
                gpu = "GPU-%s" % torch.cuda.get_device_properties(device or 0).uuid
                out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10, creationflags=0x08000000).stdout
                # Never below 9 GB (a 24-frame window at 1080p): sharing the GPU is slow, but running out fails the key.
                free = min(free, max(int(out) << 20, 9 << 30))
            except Exception:
                pass  # what PyTorch said
            return free, total
        if os.name == "nt":
            torch.cuda.mem_get_info = free_now  # the engine picks its window size from it too
        if os.environ.get("CK2_NO_SHARED_VRAM") == "1" and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                frac = max(0.05, min(0.98, (free - (512 << 20)) / total))
                torch.cuda.set_per_process_memory_fraction(frac, i)
                print("[ck2] shared GPU memory off: GPU %d limited to %.1f of %.1f GB"
                      % (i, frac * total / 2**30, total / 2**30), flush=True)
    except Exception as e:
        print("[ck2] couldn't limit GPU memory: %s" % e, flush=True)
"""

# After cv2_paths.py, in the same file.
PATHS_HOOK = """
if os.name == "nt":
    try:
        import cv2
        patch(cv2)
    except ImportError:
        pass
"""

WINDOW_RE = re.compile(r"window (\d+)/(\d+)")  # the engine's progress lines
FRAME_RE = re.compile(r"\[ck2\] frame (\d+)")  # empty_hints.py's
RANGE_RE = re.compile(r"\[ck2\] range (\d+)/(\d+): (\d+)\+(\d+) of (\d+)")
PROBED_RE = re.compile(r"probed (\d+) frames")
TWO_RE = re.compile(r"frozen VFM prepass: T=(\d+)")  # only with little GPU memory: all windows, then all frames


class Progress:
    """How far the engine is, from what it prints."""

    def __init__(self):
        self.count = 0  # frames to key; of the range, if there are some
        self.range = None  # (which, of how many, frames before it, its frames, frames of all)
        self._start()

    @property
    def at_frame(self) -> tuple[int, int]:
        """How many frames are keyed, or written where that comes after, of how many. (0, 0): not known yet."""
        if self.frames and self.written is None:
            return 0, 0  # all windows go first, and no frame is ready before the last one
        n = self.written if self.written is not None else self.window[3] if self.window else 0
        before, total = (self.range[2], self.range[4]) if self.range else (0, self.count)
        return (min(before + n, total), total) if total else (0, 0)

    def _start(self):
        self.frames = 0  # those of the clip, when they are written after all windows
        self.keyed = False  # the last window is done
        self.window = self.written = None  # (i, n, first frame, last frame) and how many are written

    def feed(self, line: str) -> tuple[int, int] | None:
        """(done, total), or None when the line says nothing about it. total 0: can't be known."""
        if m := RANGE_RE.search(line):
            self._start()
            self.range = tuple(map(int, m.groups()))
            return 1000 * self.range[2] // self.range[4], 1000
        at = self._feed(line)
        if at and self.range:
            _, _, before, count, total = self.range
            return int(1000 * (before + count * (at[0] / at[1] if at[1] else 0)) / total), 1000
        return at

    def _feed(self, line: str) -> tuple[int, int] | None:
        if m := PROBED_RE.search(line):
            self.count = int(m[1])
        elif m := TWO_RE.search(line):
            self.frames, self.keyed = int(m[1]), False
        elif m := WINDOW_RE.search(line):
            i, n = int(m[1]), int(m[2])
            self.keyed = i == n
            self.window = i, n, *(map(int, re.search(r"\[(\d+):(\d+)\]|$", line).groups(0)))
            if self.frames:  # the two halves take about as long
                return self.frames * i // n, 2 * self.frames
            return (i - 1, n) if n > 1 else (0, 0)
        elif self.frames and self.keyed and (m := FRAME_RE.search(line)):
            self.written = min(self.frames, int(m[1]))
            return self.frames + min(self.frames, int(m[1])), 2 * self.frames
        return None


CHUNK_RE = re.compile(r"(?:hann_|stage1: )chunk=(\d+)")
OOM_WORDS = ("out of memory", "outofmemoryerror", "insufficient memory")
CHUNKS = [80, 48, 24, 8, 1]


def engine_hook(shared: bool, hook_dir: Path) -> dict[str, str]:
    """Environment for the engine: images in any folder (cv2_paths.py), and no shared GPU memory if it may not use it."""
    from .tools import resource_root
    hook_dir.mkdir(parents=True, exist_ok=True)
    f = hook_dir / "sitecustomize.py"
    text = TURN_HOOK + VRAM_HOOK + (resource_root() / "ck2" / "cv2_paths.py").read_text(encoding="utf-8") + PATHS_HOOK \
        + (resource_root() / "ck2" / "empty_hints.py").read_text(encoding="utf-8")
    if not f.exists() or f.read_text(encoding="utf-8") != text:
        f.write_text(text, encoding="utf-8")
    old = os.environ.get("PYTHONPATH", "")
    return {**({} if shared else {"CK2_NO_SHARED_VRAM": "1"}),
            "OPENCV_IO_ENABLE_OPENEXR": "1",  # OpenCV looks at it when it is imported: the hook does that before the engine
            "PYTHONPATH": str(hook_dir) + (os.pathsep + old if old else "")}


def smaller_chunk(used: int | None) -> int:
    """The next smaller temporal window after `used` (24 if unknown)."""
    if not used:
        return 24
    for c in CHUNKS:
        if c < used:
            return c
    return 1


def with_less_memory(s: RunSettings, used: int | None) -> RunSettings:
    """The settings to try again with after running out of GPU memory. used: the window it ran with, if known."""
    chunk = smaller_chunk(used or (None if s.auto_memory else s.hann_chunk))
    return replace(s, auto_memory=False, hann_chunk=chunk, hann_stride=max(1, chunk // 2), low_vram=True)


def build_args(job: Job, s: RunSettings, engine: Path) -> list[str]:
    """Arguments for `venv/bin/python <args>` (first item is infer.py)."""
    a = [str(engine / "infer.py"),
         "--input", str(job.input),
         "--output_dir", str(job_out_dir(job, s))]

    if job.hint_mode == "first" and job.hint_path:
        a += ["--hint_first_frame", str(job.hint_path)]
    elif job.hint_mode == "video" and job.hint_path:
        a += ["--hint_video", str(job.hint_path)]
    if job.hint_mode in ("first", "video") and job.hint_path:
        a += ["--hint_quality", f"{s.hint_quality:.3f}"]
    if not s.carry_hint:  # without a hint too: each part of the clip starts with the last one's matte
        a.append("--no_carry_hint")
    elif "--hint_quality" in a or abs(s.carry_hint_quality - .95) > 1e-6:  # the engine's own value goes unsaid
        a += ["--carry_hint_quality", f"{s.carry_hint_quality:.3f}"]

    outputs = [o for o in ALL_OUTPUTS if o in s.outputs] or ["alpha", "fg"]
    a += ["--outputs", *outputs]
    a += ["--output_format", s.output_format]
    if s.output_format == "exr":
        a += ["--exr_dtype", s.exr_dtype]
    a += ["--despill_strength", f"{s.despill:.3f}"]
    if s.cutout_linear and s.output_format == "video" and "cutout" in outputs:
        a.append("--cutout_linear")

    if job.kind == "frames":
        a += ["--frame_dir_fps", f"{s.frame_fps:g}"]
        if s.frame_linear:
            a.append("--frame_dir_linear")

    if not s.auto_memory:
        a += ["--hann_chunk", str(s.hann_chunk), "--hann_stride", str(s.hann_stride)]
        if s.low_vram:
            a.append("--low_vram")
    a += ["--temp_dir", str(s.temp_dir)]

    count = to_key(job, s)[1]
    if count > 0:
        a += ["--num_frames", str(count), "--start_mode", "begin"]  # where it begins: CK2_FIRST_FRAME
    return a


def to_key(job: Job, s: RunSettings) -> tuple[int, int]:
    """(first frame, how many) to key; -1: up to the end."""
    return (job.span[0], job.span[1] - job.span[0] + 1) if job.span else (0, s.num_frames if s.num_frames > 0 else -1)


def ranges(job: Job) -> list[list[int]]:
    """What the engine keys by itself: ranges that touch are one."""
    from .plat import BACKEND
    if BACKEND == "mlx" and job.spans:
        return [job.span]  # the Mac engine can't leave anything out
    res = []
    for a, b in job.spans or []:
        if res and a <= res[-1][1] + 1:
            res[-1][1] = max(b, res[-1][1])
        else:
            res.append([a, b])
    return res


def tidy(spans: list[list[int]], n: int) -> list[list[int]] | None:
    """In order, inside a clip of n frames, and one where they overlap. None: that is the whole clip."""
    res = []
    for a, b in sorted([max(0, min(a, n - 1)), min(b, n - 1)] for a, b in spans if a <= b):
        if res and a <= res[-1][1]:
            res[-1][1] = max(b, res[-1][1])
        else:
            res.append([a, b])
    return res if res and res != [[0, n - 1]] else None


def keyed_parts(job: Job) -> list[list[int]]:
    """The ranges in the files that are there, counted from the first one; between them is only black. []: no such."""
    made = next((x[7:] for x in job.made or [] if x.startswith("ranges=")), "")
    some = [[int(i) for i in x.split("-")] for x in made.split(",") if x]
    return [[a - some[0][0], b - some[0][0]] for a, b in some]


def _parts(job: Job) -> str:
    some = ranges(job)
    return ",".join(f"{a}-{b}" for a, b in some) if len(some) > 1 else ""


def keyed(job: Job, s: RunSettings) -> tuple[int, int]:
    """The same of the files that are there: the range may have changed since."""
    if not job.made:
        return to_key(job, s)
    first = next((int(x[6:]) for x in job.made if x.startswith("first=")), 0)
    return first, int(job.made[job.made.index("--num_frames") + 1]) if "--num_frames" in job.made else -1


def recipe(job: Job, s: RunSettings) -> list[str]:
    """What the clip's outputs depend on. A clip keyed with another recipe is out of date."""
    from .plat import BACKEND
    same = replace(s, temp_dir=Path(), low_vram=False)  # these change how it runs, not the picture
    first = to_key(job, s)[0]
    return [*build_args(replace(job, out_dir=Path()), same, Path()), *([f"first={first}"] if first else []),
            *([f"ranges={_parts(job)}"] if _parts(job) else []),
            *([s.screen, str(s.mlx_window), str(s.mlx_fit), s.precision] if BACKEND == "mlx" else [])]


def key_cmd(job: Job, s: RunSettings, engine: Path) -> tuple[list[str], dict[str, str]]:
    """(argv, environment) that keys one clip with the official engine. Run it in `engine`."""
    from .plat import APPLE_GPU_WRAPPER, BACKEND, WRAPPED
    env = {"TMPDIR": str(s.temp_dir), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    args = build_args(job, s, engine)
    if WRAPPED:
        env.update(CK2_GPU_DEVICE=BACKEND, PYTORCH_ENABLE_MPS_FALLBACK="1")
        args = [str(APPLE_GPU_WRAPPER), str(engine), "infer", *args[1:]]  # the wrapper runs infer.py
    env.update(engine_hook(s.shared_vram or WRAPPED, s.temp_dir / "ck2_vram_hook"))
    if job.hint_mode != "video":  # a black frame of the user's hint video means "nobody here"
        env["CK2_EMPTY_HINTS"] = "1"
    if first := to_key(job, s)[0]:
        env["CK2_FIRST_FRAME"] = str(first)
    if _parts(job):
        env["CK2_RANGES"] = _parts(job)
    return [str(venv_python(engine)), *args], env


# ---------------------------------------------------------------- outputs

def raw_clip_name(path: Path) -> str:
    """Same naming rule as corridorkey/video_io.py."""
    norm = os.path.normpath(str(path))
    name = os.path.splitext(os.path.basename(norm))[0]
    if name.lower() in {"input", "frames", "rgb"}:
        return os.path.basename(os.path.dirname(norm)) or name
    return name


def expected_outputs(job: Job, s: RunSettings) -> dict[str, Path]:
    clip = raw_clip_name(job.input)
    out = job_out_dir(job, s)
    suffix = {
        "alpha": "alpha",
        "fg": "fg",
        "checker": f"checker_comp_despill{int(s.despill * 100):03d}",
        "cutout": "cutout",
    }
    res = {}
    for name in ALL_OUTPUTS:
        if s.output_format == "exr":
            res[name] = out / f"{clip}_{suffix[name]}_exr"
        else:
            ext = ".mov" if name == "cutout" else ".mp4"
            res[name] = out / f"{clip}_{suffix[name]}{ext}"
    return res


def _output_key(stem: str) -> str | None:
    s = stem.lower()
    if s.endswith("_exr"):
        s = s[:-4]
    if s == "raw_fg" or s.endswith("_raw_fg"):
        return None
    for key in ("alpha", "fg", "cutout", "checker"):
        if s == key or s.endswith("_" + key):
            return key
    if "_checker_comp" in s:
        return "checker"
    return None


def find_existing_outputs(out_dir: Path, clip: str) -> dict[str, Path]:
    """Scan an output folder for what either engine made from the input called `clip` (raw_clip_name):
    cuda: <clip>_alpha.mp4 / <clip>_alpha_exr/   mlx: alpha.mp4 / alpha/*.png
    Other frames or sizes of one camera RAW share the folder: their outputs aren't this clip's.
    Of two of a kind (another despill, another format) the newer one."""
    found: dict[str, tuple[float, Path]] = {}
    for item in sorted(out_dir.iterdir()) if out_dir.is_dir() else ():
        if item.name.startswith("."):
            continue  # MLX scratch dirs
        if item.is_dir():
            name, files = item.name, _frames_in(item)[:1]
        else:
            name, files = item.stem, [item] if item.suffix.lower() in VIDEO_EXT else []
        key = _output_key(name)
        if not key or not files or not re.fullmatch(rf"({re.escape(clip)}_)?{key}(_comp.*)?(_exr)?", name, re.I):
            continue
        made = files[0].stat().st_mtime
        if key not in found or made > found[key][0]:
            found[key] = made, item
    return {k: item for k, (_, item) in found.items()}


# ---------------------------------------------------------------- fine adjust (refine.py, run by the engine's Python)

def refine_input(out_dir: Path, clip: str) -> tuple[Path, Path] | None:
    """The matte and the raw colour the engine made of the clip: both videos, or both folders."""
    found = find_existing_outputs(out_dir, clip)
    a, f = found.get("alpha"), found.get("fg")
    return (a, f) if a and f and a.is_dir() == f.is_dir() else None


def refined_outputs(out_dir: Path, clip: str, exr: bool, keys) -> dict[str, Path]:
    """Where the adjusted files go: next to the engine's, which stay as they are."""
    return {k: out_dir / (f"{clip}_{k}_refined" + ("_exr" if exr else ".mov" if k == "cutout" else ".mp4")) for k in keys}


def stamp(path: Path) -> list:
    """Changes when the engine writes the file or the folder of frames again."""
    try:
        st = [e.stat() for e in os.scandir(path)] if path.is_dir() else [path.stat()]
        return [path.name, len(st), sum(x.st_size for x in st), max((x.st_mtime_ns for x in st), default=0)]
    except OSError:
        return [path.name, 0, 0, 0]


def refine_record(out_dir: Path, clip: str) -> Path:
    """What the adjusted files were made of; next to them."""
    return out_dir / f"{clip}.refine.json"


def refine_disk(job: Job, out_dir: Path, keys) -> dict:
    """What there is of the clip: the engine's pair as it is now, the adjusted files and what they were made of."""
    clip = raw_clip_name(job.input)
    pair = refine_input(out_dir, clip)
    files = refined_outputs(out_dir, clip, bool(pair) and pair[0].is_dir(), keys)
    try:
        note = json.loads(refine_record(out_dir, clip).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        note = None
    return {"pair": pair, "engine": [stamp(p) for p in pair or ()], "note": note,
            "files": files if all(p.exists() for p in files.values()) else None, "check": check_read(out_dir, clip)}


def refined(job: Job, disk: dict) -> dict[str, Path] | None:
    """The adjusted files, if they are of the clip's settings of now and of the engine's newest outputs."""
    return disk["files"] if disk["note"] == {"settings": job.refine, "engine": disk["engine"]} else None


def to_refine(job: Job, disk: dict) -> bool:
    """The clip has adjustments (or files with earlier ones) that its adjusted files don't show."""
    return bool(disk["pair"] and (job.refine or disk["note"])) and not refined(job, disk)


def drop_parts(job: Job, s: RunSettings, keys):
    """What a stopped refine.py left half written; the names are its own."""
    for f in refined_outputs(job_out_dir(job, s), raw_clip_name(job.input), False, keys).values():
        f.with_name(f.stem + ".part" + f.suffix).unlink(missing_ok=True)
        shutil.rmtree(f.with_name(f.stem + "_exr.part"), ignore_errors=True)


def refine_source(job: Job, s: RunSettings) -> dict:
    """The clip itself for refine.py ("restore source color"), and which part of it was keyed."""
    return {"path": str(job.input), "linear": job.kind == "frames" and s.frame_linear, "first": keyed(job, s)[0]}


def refine_cmd(job: Job, s: RunSettings, engine: Path, keys) -> list[str]:
    """argv that writes the adjusted files of the whole clip."""
    from .tools import resource_root
    out, clip = job_out_dir(job, s), raw_clip_name(job.input)
    pair = refine_input(out, clip)
    if pair is None:
        raise OSError(tr("Fine adjust needs the alpha and the foreground of this clip. Key it again."))
    s.temp_dir.mkdir(parents=True, exist_ok=True)
    f = s.temp_dir / f"ck2_refine_{os.getpid()}.json"
    f.write_text(json.dumps({
        "alpha": str(pair[0]), "fg": str(pair[1]), "source": refine_source(job, s), "settings": job.refine,
        "linear": s.cutout_linear, "record": str(refine_record(out, clip)),
        "note": {"settings": job.refine, "engine": [stamp(p) for p in pair]},
        "outputs": {k: str(p) for k, p in refined_outputs(out, clip, pair[0].is_dir(), keys).items()}}), encoding="utf-8")
    return [str(venv_python(engine)), str(resource_root() / "ck2" / "refine.py"), "apply", str(f)]


# ---------------------------------------------------------------- frames to check (check.py, run by the engine's Python)

def check_file(out_dir: Path, clip: str) -> Path:
    """What was measured of the clip's matte, and which frames were seen; next to it."""
    return out_dir / f"{clip}.check.json"


def check_read(out_dir: Path, clip: str) -> dict | None:
    """None: not measured yet, or the clip was keyed again since."""
    try:
        d = json.loads(check_file(out_dir, clip).read_text(encoding="utf-8"))
        if d["stamp"] != stamp(find_existing_outputs(out_dir, clip)["alpha"]):
            return None
        # shortcut: the first records don't say it, and a black matte is what never changes at all; a still picture made
        # into a clip would pass for one too, until it is keyed again
        d.setdefault("empty", all(abs(x) < .002 for s in d["scores"] for x in s))
        return d
    except (OSError, ValueError, KeyError, TypeError):
        return None


def check_write(out_dir: Path, clip: str, d: dict):
    f = check_file(out_dir, clip)
    part = f.with_name(f.name + ".part")
    part.write_text(json.dumps(d), encoding="utf-8")
    part.replace(f)


def empty_cmd(job: Job, s: RunSettings, engine: Path) -> list[str] | None:
    """argv that tells whether the matte has anybody in it (quick); None: there is no matte."""
    from .tools import resource_root
    alpha = find_existing_outputs(job_out_dir(job, s), raw_clip_name(job.input)).get("alpha")
    return alpha and [str(venv_python(engine)), str(resource_root() / "ck2" / "check.py"), "empty", str(alpha)]


def check_cmd(job: Job, s: RunSettings, engine: Path) -> list[str] | None:
    """argv that measures the matte the engine made of the clip; None: there is none."""
    from .tools import resource_root
    out, clip = job_out_dir(job, s), raw_clip_name(job.input)
    alpha = find_existing_outputs(out, clip).get("alpha")
    if alpha is None:
        return None
    s.temp_dir.mkdir(parents=True, exist_ok=True)
    f = s.temp_dir / f"ck2_check_{os.getpid()}.json"
    f.write_text(json.dumps({"alpha": str(alpha), "stamp": stamp(alpha), "out": str(check_file(out, clip)),
                             "parts": keyed_parts(job)}), encoding="utf-8")
    return [str(venv_python(engine)), str(resource_root() / "ck2" / "check.py"), "measure", str(f)]


# ================================================================ MLX (Mac)

@dataclass
class MediaInfo:
    width: int
    height: int
    frames: int
    fps: float | None
    is_dir: bool
    ext: str          # dominant frame extension for folders, "" for videos
    has_alpha: bool = False


def _ffprobe_json(path: Path, extra: list[str]) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-of", "json", *extra, str(path)],
                         capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout or "{}")


def _rate(r: str | None) -> float | None:
    try:
        n, d = (r or "").split("/")
        return float(n) / float(d) if float(d) else None
    except ValueError:
        return None


def probe(path: Path) -> MediaInfo | None:
    """Size / frame count / fps via ffprobe. None if unreadable."""
    try:
        if path.is_dir():
            frames = [f for f in _frames_in(path) if not is_hint_name(f.name)]
            if not frames:
                return None
            exts: dict[str, int] = {}
            for f in frames:
                exts[f.suffix.lower()] = exts.get(f.suffix.lower(), 0) + 1
            ext = max(exts, key=exts.get)
            frames = [f for f in frames if f.suffix.lower() == ext]
            st = _ffprobe_json(frames[0], ["-show_entries", "stream=width,height,pix_fmt"])
            s = st["streams"][0]
            return MediaInfo(int(s["width"]), int(s["height"]), len(frames), None, True, ext,
                             "a" in s.get("pix_fmt", "").replace("gray", ""))
        st = _ffprobe_json(path, ["-show_entries",
                                  "stream=width,height,nb_frames,r_frame_rate,pix_fmt"])
        s = st["streams"][0]
        n = s.get("nb_frames")
        if not n or n == "N/A":
            cp = _ffprobe_json(path, ["-count_packets", "-show_entries", "stream=nb_read_packets"])
            n = cp["streams"][0].get("nb_read_packets", 0)
        return MediaInfo(int(s["width"]), int(s["height"]), int(n), _rate(s.get("r_frame_rate")),
                         False, "", "a" in s.get("pix_fmt", "").replace("gray", ""))
    except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired):
        return None


def pad128(n: int) -> int:
    return (n + 127) // 128 * 128


def mlx_target(w: int, h: int) -> tuple[int, int] | None:
    """Size to feed the MLX engine: unchanged if it pads to a published
    profile, else the biggest aspect-preserving scale that does. None if the
    aspect ratio can't fit any profile (roughly outside 1.5:1 – 2:1)."""
    if (pad128(h), pad128(w)) in MLX_PROFILES:
        return (w, h)
    best = None
    for ph, pw in MLX_PROFILES:
        s = min(pw / w, ph / h)
        tw, th = int(w * s) // 2 * 2, int(h * s) // 2 * 2
        if (pad128(th), pad128(tw)) == (ph, pw) and (best is None or tw * th > best[0] * best[1]):
            best = (tw, th)
    return best


@dataclass
class MlxPlan:
    ok: bool
    message: str = ""
    input: Path | None = None
    hint_first: Path | None = None
    hint_video: Path | None = None
    size: tuple[int, int] = (0, 0)       # (w, h) fed to the engine
    profile: tuple[int, int] = (0, 0)    # (h, w) padded profile
    frames: int = 0
    window: tuple[int, int] = (4, 2)
    prep: list[list[str]] = field(default_factory=list)  # ffmpeg argv lists
    prep_dir: Path | None = None
    notes: list[str] = field(default_factory=list)


def _glob_input(d: Path, ext: str) -> list[str]:
    return ["-pattern_type", "glob", "-i", f"{glob.escape(str(d))}/*{ext}"]


def mlx_plan(job: Job, s: RunSettings, prep_root: Path) -> MlxPlan:
    """Decide whether the clip (and hint) need converting before the MLX
    engine can read them, and build the ffmpeg commands that do it."""
    info = probe(job.input)
    if info is None:
        return MlxPlan(False, tr("This file could not be read: {path}. Check that it still exists.", path=job.input))
    target = mlx_target(info.width, info.height)
    native = (pad128(info.height), pad128(info.width)) in MLX_PROFILES
    if not native and not s.mlx_fit:
        return MlxPlan(False, tr("{w}×{h} doesn't match a Mac model size (≈1280×720 or ≈1536×1024). "
                                 "Turn on 'Scale clips to fit the model'.", w=info.width, h=info.height))
    if target is None:
        return MlxPlan(False, tr("{w}×{h}: aspect ratio {ratio}:1 can't fit the Mac models (they cover "
                                 "roughly 1.5:1 to 2:1).", w=info.width, h=info.height,
                                 ratio=f"{info.width / info.height:.2f}"))
    tw, th = target
    scale = (tw, th) != (info.width, info.height)
    first, count = to_key(job, s)
    frames = min(info.frames - first, count) if count > 0 else info.frames
    trim = frames < info.frames
    plan = MlxPlan(True, size=(tw, th), profile=(pad128(th), pad128(tw)), frames=frames)
    plan.prep_dir = prep_root / f"prep-{job.name}-{os.getpid()}"
    vf = ["-vf", f"scale={tw}:{th}:flags=lanczos"] if scale else []
    cut = [f"trim=start_frame={first}", "setpts=PTS-STARTPTS"] if first else []
    limit = ["-frames:v", str(frames)] if trim else []
    fps = info.fps or s.frame_fps
    to_video = s.output_format != "png"  # MLX writes 24 fps for frame folders
    if scale:
        plan.notes.append(tr("Scaling {w}×{h} → {tw}×{th} for the Mac model; outputs will be this size.",
                             w=info.width, h=info.height, tw=tw, th=th))

    def convert(src: Path, si: MediaInfo, name: str, is_hint: bool) -> Path | None:
        """Return the path to feed the engine (converted if needed)."""
        exr = si.is_dir and si.ext == ".exr"
        needs = scale or trim or exr or (si.is_dir and to_video and not is_hint)
        if is_hint and si.is_dir and to_video:
            needs = True  # keep hint and input the same kind/length
        if not needs:
            return src
        chain = [*cut, *([LINEAR_TO_SRGB] if exr and s.frame_linear else []), *vf[1:]]
        curve = ["-vf", ",".join(chain)] if chain else []
        base = ["ffmpeg", "-v", "error", "-stats", "-y"]
        if si.is_dir:
            inp = ["-framerate", f"{fps:g}", *_glob_input(src, si.ext)]
        else:
            inp = ["-i", str(src)]
        if to_video:
            out = plan.prep_dir / f"{name}.mov"
            plan.prep.append([*base, *inp, *limit, *curve, "-an", "-c:v", "prores_ks",
                              "-profile:v", "4", "-pix_fmt", "yuv444p10le", str(out)])
            return out
        out = plan.prep_dir / name
        out.mkdir(parents=True, exist_ok=True)
        plan.prep.append([*base, *inp, *limit, *curve, "-pix_fmt", "rgb48be",
                          "-start_number", "0", str(out / "%06d.png")])
        return out

    plan.input = convert(job.input, info, "input", False)
    if info.is_dir and to_video and info.fps is None and s.frame_fps != 24:
        plan.notes.append(tr("Image sequence converted to a {fps} fps clip so the output videos keep "
                             "that frame rate.", fps=f"{s.frame_fps:g}"))

    if job.hint_mode == "first" and job.hint_path:
        hp = job.hint_path
        if scale or hp.suffix.lower() == ".exr":
            hi = probe(hp)
            pix = "rgba64be" if (hi and hi.has_alpha) else "gray16be"
            out = plan.prep_dir / "hint.png"
            plan.prep.append(["ffmpeg", "-v", "error", "-y", "-i", str(hp), *vf,
                              "-frames:v", "1", "-pix_fmt", pix, str(out)])
            plan.hint_first = out
        else:
            plan.hint_first = hp
    elif job.hint_mode == "video" and job.hint_path:
        hi = probe(job.hint_path)
        if hi is None:
            return MlxPlan(False, tr("This file could not be read: {path}. Check that it still exists.",
                                     path=job.hint_path))
        if (hi.width, hi.height) != (info.width, info.height):
            return MlxPlan(False, tr("The hint and the clip must have the same size. Hint: {hw}×{hh}. "
                                     "Clip: {w}×{h}.", hw=hi.width, hh=hi.height, w=info.width,
                                     h=info.height))
        if hi.frames < first + frames:
            return MlxPlan(False, tr("The hint and the clip must have the same number of frames. "
                                     "Hint: {hint}. Clip: {clip}.", hint=hi.frames, clip=first + frames))
        if hi.frames > frames and not trim:
            limit = ["-frames:v", str(frames)]
            trim = True
        plan.hint_video = convert(job.hint_path, hi, "hint", True)

    w = s.mlx_window
    if w == 4 and frames in (2, 3):
        plan.notes.append(tr("Short clip (frames: {n}): using single-frame mode. The Mac models use "
                             "1-frame or 4-frame windows.", n=frames))
        w = 1
    plan.window = (4, 2) if w == 4 else (1, 1)
    if plan.prep:
        plan.prep_dir.mkdir(parents=True, exist_ok=True)
    else:
        plan.prep_dir = None
    return plan


def build_args_mlx(plan: MlxPlan, job: Job, s: RunSettings, engine: Path) -> list[str]:
    """Arguments for `venv/bin/python <args>`."""
    ph, pw = plan.profile
    outputs = [o for o in ALL_OUTPUTS if o in s.outputs] or ["alpha", "fg"]
    a = ["-m", "corridorkey_mlx",
         "--input", str(plan.input),
         "--output-dir", str(job_out_dir(job, s)),
         "--model-root", str(mlx_model_root(engine, s.precision)),
         "--precision", s.precision,
         "--height", str(ph), "--width", str(pw),
         "--hann-chunk", str(plan.window[0]), "--hann-stride", str(plan.window[1]),
         "--despill-strength", f"{s.despill:.3f}",
         "--screen", s.screen,
         "--outputs", *outputs,
         "--compile"]
    if s.output_format == "png":
        a.append("--image-sequence")
    if plan.hint_first:
        a += ["--hint-first-frame", str(plan.hint_first)]
    if plan.hint_video:
        a += ["--hint-video", str(plan.hint_video)]
    return a
