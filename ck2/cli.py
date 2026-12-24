"""Command line for other programs (Lastro, the Nuke / Flame / Adobe plugins, scripts).

    ck2-task --cli info
    ck2-task --cli key    --input CLIP --output_dir DIR [--outputs alpha fg cutout checker] ...
    ck2-task --cli remove --input CLIP --masks DIR --output FILE ...
    ck2-task --cli train | apply | export ...      (TuNet)

stdout carries one JSON object per line, nothing else:
    {"event": "log", "text": ...}
    {"event": "progress", "done": 3, "total": 10}      total 0 = unknown
    {"event": "done", "outputs": {"alpha": "...", ...}}
    {"event": "error", "message": ...}
Exit code: 0 done, 1 failed, 2 wrong arguments, 3 cancelled. To cancel, write "cancel" and a
newline to stdin. See docs/CLI.md. ~/.ck2-gui/cli.json tells other programs how to start it."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import __version__, jobs, tools

CONTRACT = 1  # raised only when something here stops working the old way


_saying = threading.Lock()  # _window's watcher speaks from its own thread


def say(event: str, **kw):
    with _saying:
        sys.stdout.write(json.dumps({"event": event, **kw}) + "\n")
        sys.stdout.flush()


class Failed(Exception):
    pass


class Runner:
    """Runs programs one after another, forwards their output, stops them on "cancel"."""

    def __init__(self):
        self.proc, self.cancelled = None, False
        self.on_cancel = self._kill  # training saves its work instead
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        for line in sys.stdin or ():
            if line.strip() == "cancel":
                self.cancelled = True
                self.on_cancel()
                return

    def _kill(self):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        if os.name == "nt":  # with its children (ffmpeg)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            os.killpg(p.pid, signal.SIGTERM)

    def run(self, argv, cwd=None, env=None, on_line=lambda line: None, send: str | None = None):
        if self.cancelled:
            return
        p = self.proc = subprocess.Popen(
            [str(a) for a in argv], cwd=cwd, env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if self.cancelled:
            self._kill()
        try:
            if send is not None:
                p.stdin.write(send)
            p.stdin.close()
        except OSError:
            pass  # it already ended; the exit code says why
        why = ""
        for line in p.stdout:  # "\r" progress bars arrive as lines too
            line = line.rstrip()
            if "[error]" in line.lower():
                why = line[line.lower().index("[error]") + 7:].strip()
            if line and on_line(line) is None:
                say("log", text=line)
        if p.wait() and not self.cancelled:
            raise Failed(why or f"{Path(argv[0]).name} ended with code {p.returncode}, see the log lines")


def _engine():
    from .plat import BACKEND
    from .settings import AppSettings
    s = AppSettings()
    why = s.problem()
    if BACKEND == "mlx":
        why = "the command line needs the official engine: Setup → Mac engine"
    if why:
        raise Failed(f"CorridorKey isn't ready: {why.rstrip('.')}. Open the app's Settings.")
    return s


def info(a, run):
    from . import removal
    from .gpu import GPUS
    from .plat import BACKEND, GPU
    from .settings import AppSettings
    s = AppSettings()
    say("done", outputs={}, contract=CONTRACT, version=__version__, gpu=GPUS[GPU][0], backend=BACKEND,
        engine=str(s.engine_dir), problem=s.problem(),
        kits={k: removal.installed(s.engine_dir, k) for k in removal.KITS})


def _clip(path, s, run):
    """The one clip at path; camera RAW is first made into a movie (raw.py)."""
    from . import raw
    found = [raw.job(c) for c in raw.clips([path])] or jobs.jobs_from_paths([path])
    if len(found) != 1:
        raise Failed(f"{path} isn't one clip (a video file or a folder of frames)")
    job = found[0]
    part = raw.missing_part(job.source)
    if part:
        say("log", text=raw.missing_text(job.source, part))
    if not job.input.exists():
        cancel = s.temp_dir / f"raw_cancel_{os.getpid()}"
        argv = raw.command(job, cancel)
        run.on_cancel = cancel.touch  # so that Resolve is left as it was

        def line(t):
            m = raw.LINE_RE.match(t)
            if m:
                say("progress", done=int(m[1]), total=int(m[2]))
                return True
        try:
            run.run(argv, on_line=line)
        finally:
            run.on_cancel = run._kill
            cancel.unlink(missing_ok=True)
    return job


def ui(a, run):
    """Opens the app's window for one clip, and waits until the person sends the cutout back or closes it.
    One picture goes in as a sequence of one EXR frame and comes back as 16-bit PNG files."""
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    clip = a.input.resolve()
    if not (clip.is_file() and clip.suffix.lower() in jobs.FRAME_EXT):
        if a.hint:
            raise Failed("--hint is for one picture only")
        return _window(a, run, clip, out)
    convert = [jobs.venv_python(_engine().engine_dir), tools.resource_root() / "ck2" / "still.py"]
    with tempfile.TemporaryDirectory(dir=out, ignore_cleanup_errors=True) as td:
        shot = Path(td) / clip.stem  # jobs.py finds Input and AlphaHint in it
        (shot / "Input").mkdir(parents=True)
        run.run([*convert, "in", clip, shot / "Input" / "frame.exr"])
        if a.hint:
            (shot / "AlphaHint").mkdir()
            shutil.copyfile(a.hint, shot / "AlphaHint" / "frame.png")
        a.format = "exr"
        made = _window(a, run, shot, out)
    for k, folder in (made or {}).items():
        made[k] = str(out / f"{clip.stem}_{k}.png")
        run.run([*convert, "out", folder, made[k]])
    return made


WAITING = "Key the clip in the CorridorKey window, then send it back"


def _follow(note, ended):
    """Passes on how far the window is (KeyTab._tell_host writes it to note), so that the host can show it."""
    last = None
    while not ended.wait(0.5):
        try:
            p = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # nothing yet, or just being replaced
        if p:
            s = int(max(0, time.time() - p["since"])) // 5 * 5
            now = (p["done"], p["total"], f"{p['text']} \u00b7 {s // 60}:{s % 60:02d}")
        else:
            now = (0, 1, WAITING)  # idle: an empty bar
        if now != last:
            say("progress", done=now[0], total=now[1])
            say("log", text=now[2])
        last = now


def _window(a, run, clip, out):
    answer, note, ended = out / "ck2_answer.json", out / "ck2_progress.json", threading.Event()
    say("log", text=WAITING)
    follower = threading.Thread(target=_follow, args=(note, ended), daemon=True)
    follower.start()
    try:
        run.run(tools.gui_cmd("--host", json.dumps({
            "name": a.host, "out": str(out), "frames": a.frames, "outputs": a.outputs, "format": a.format,
            "fps": a.fps, "linear": a.linear}), str(clip)))
    finally:
        ended.set()
        follower.join()
        note.unlink(missing_ok=True)
    if not answer.exists():
        run.cancelled = True
        return None
    outputs = json.loads(answer.read_text(encoding="utf-8"))
    answer.unlink()
    return outputs


def key(a, run):
    s = _engine()
    job = _clip(a.input, s, run)
    if run.cancelled:
        return None
    if a.hint_first or a.hint_video:
        job.hint_mode, job.hint_path = ("first", a.hint_first) if a.hint_first else ("video", a.hint_video)
        job.hint_path = job.hint_path.resolve()  # the engine runs in its own folder
    job.out_dir = a.output_dir.resolve()
    job.out_dir.mkdir(parents=True, exist_ok=True)
    s.temp_dir.mkdir(parents=True, exist_ok=True)
    rs = jobs.RunSettings(temp_dir=s.temp_dir, outputs=a.outputs, output_format=a.format,
                          despill=a.despill, frame_fps=a.fps, frame_linear=a.linear, low_vram=a.low_vram,
                          num_frames=a.frames, hint_quality=a.hint_quality, carry_hint_quality=a.hint_quality,
                          shared_vram=a.shared_vram)  # off: the host is using the card too, spilling takes hours
    if a.window or a.low_vram:
        rs.auto_memory, rs.hann_chunk = False, a.window or rs.hann_chunk
        rs.hann_stride = max(1, rs.hann_chunk // 2)
    state = {}

    def line(t):
        m = jobs.CHUNK_RE.search(t)
        if m:
            state["chunk"] = int(m[1])
        if any(w in t.lower() for w in jobs.OOM_WORDS):
            state["full"] = True
        m = jobs.WINDOW_RE.search(t)
        if m:
            i, n = int(m[1]), int(m[2])  # window i begins now; a single one says nothing about how far it is
            say("progress", done=i - 1 if n > 1 else 0, total=n if n > 1 else 0)
            return True
    while True:
        state.pop("full", None)
        argv, env = jobs.key_cmd(job, rs, s.engine_dir)
        try:
            run.run(argv, s.engine_dir, env, line)
            break
        except Failed:
            if not state.get("full") or state.get("chunk") == 1:
                raise
            rs = jobs.with_less_memory(rs, state.get("chunk"))
            say("log", text=f"Out of GPU memory: again with a temporal window of {rs.hann_chunk} frames")
    made = jobs.expected_outputs(job, rs)
    return {k: str(made[k]) for k in a.outputs if made[k].exists()}


def remove(a, run):
    from . import removal
    s = _engine()
    if not removal.installed(s.engine_dir, a.method):
        raise Failed(f"{removal.KITS[a.method]['name']} isn't installed: open the app's Remove screen")
    kind = "frames" if a.input.is_dir() else "video"
    out = a.output.resolve()
    if out.exists():
        raise Failed(f"{out} already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = {"cmd": "remove", "masks_dir": str(a.masks.resolve()), "src": str(a.input.resolve()), "kind": kind,
           "out": str(out), "grow": a.grow, "lines": a.lines, "method": a.method, "linear": a.linear,
           "code_dir": str(removal.removal_dir(s.engine_dir))}
    failed = []

    def line(t):
        if not t.startswith("@@"):
            return None
        m = json.loads(t[2:])
        if "progress" in m:
            say("progress", done=m["progress"], total=m["total"])
        elif m.get("ok") is False:
            failed.append(m["error"])
        return True
    run.run([jobs.venv_python(s.engine_dir), tools.resource_root() / "ck2" / "roto_worker.py"],
            s.engine_dir, {}, line, send=json.dumps(cmd) + "\n")
    if failed:
        raise Failed(failed[0])
    return {"clean": str(out)}


def _tunet(a):
    from . import tunet_jobs as T
    s = _engine()
    if not T.installed(s.engine_dir):
        raise Failed("TuNet isn't installed: open the app's Train screen")
    return s.engine_dir, T


def _tunet_line(T, endless=False):
    def line(t):
        m = T.parse_log(t)
        if m:
            say("progress", done=m["step"] if endless else m["done"], total=0 if endless else m["total"],
                **({"loss": m["loss"]} if "loss" in m else {}))
            return True
    return line


def train(a, run):
    """Until "cancel", which saves the model: that is the normal end, so it reports done."""
    eng, T = _tunet(a)
    T.write_config(a.model, a.original, a.finished, resolution=a.resolution, size=a.size,
                   batch_size=a.batch_size, flip=a.flip, affine=a.affine, gamma=a.gamma,
                   loss=T.read_config(a.model).get("training", {}).get("loss", "l1"))  # a trained model can't change it
    argv, env = T.prepare_cmd(eng, a.original, a.finished, a.model, a.resolution, a.batch_size)
    run.run(argv, eng, env, _tunet_line(T))
    if run.cancelled:
        return None
    run.on_cancel = lambda: T.stop_training(a.model)
    argv, env = T.train_cmd(eng, a.model)
    run.run(argv, eng, env, _tunet_line(T, endless=True))
    run.cancelled = False
    return {"model": str(T.checkpoint(a.model.resolve()))}


def apply(a, run):
    eng, T = _tunet(a)
    out = (a.output or T.default_output(a.input)).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise Failed(f"{out} already exists")
    argv, env = T.apply_cmd(eng, a.model, a.input, out)
    run.run(argv, eng, env, _tunet_line(T))
    return {"clip": str(out)}


def export(a, run):
    eng, T = _tunet(a)
    argv, env = T.export_cmd(eng, a.model, a.to)
    run.run(argv, eng, env)
    return {a.to: str(a.model.resolve() / a.to)}


def plugins(a, run):
    """Without the window: the plugins of every program found, or of the ones named."""
    from . import host_plugins as hp
    if a.export:
        return {f.suffix[1:]: str(f) for f in hp.export(a.export.resolve())}
    announce()  # how the plugins find this app
    out = {}
    for host in a.install or [h for h in hp.HOSTS if hp.find(h)]:
        try:
            steps = hp.install(host)
        except hp.HostError as e:
            say("log", text=f"{hp.HOSTS[host]['name']}: {e}", host=host, command=e.command)
            continue
        if host == "premiere" and hp.add_to_premiere():
            steps = [s for s in steps if ".ccx" not in s]
        for s in steps:
            say("log", text=f"{hp.HOSTS[host]['name']}: {s}", host=host)
        out[host] = hp.installed(host)
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ck2-task --cli", description="CorridorKey for other programs")
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("info", help="versions, graphics card, what is installed").set_defaults(fn=info)

    k = sub.add_parser("key", help="key a green / blue screen clip")
    k.add_argument("--input", type=Path, required=True, help="video file or folder of frames")
    k.add_argument("--output_dir", type=Path, required=True)
    k.add_argument("--outputs", nargs="+", choices=jobs.ALL_OUTPUTS, default=["alpha", "fg"])
    k.add_argument("--format", choices=("video", "exr"), default="video")
    k.add_argument("--hint_first", type=Path, help="matte of the first frame")
    k.add_argument("--hint_video", type=Path, help="matte of the whole clip")
    k.add_argument("--hint_quality", type=float, default=0.95, help="how much to trust the matte, 0 to 1")
    k.add_argument("--despill", type=float, default=0.5)
    k.add_argument("--fps", type=float, default=24, help="for folders of frames")
    k.add_argument("--linear", action="store_true", help="the frames are scene-linear")
    k.add_argument("--window", type=int, choices=jobs.CHUNKS, help="temporal window, in frames (default: by free memory)")
    k.add_argument("--low_vram", action="store_true")
    k.add_argument("--shared_vram", action="store_true", help="may go on in shared GPU memory when the card's is full")
    k.add_argument("--frames", type=int, default=-1, help="only the first N frames")
    k.set_defaults(fn=key)

    u = sub.add_parser("ui", help="open the app's window for one clip; ends when the cutout is sent back")
    u.add_argument("--input", type=Path, required=True, help="video file, folder of frames or one picture")
    u.add_argument("--hint", type=Path, help="for one picture: its matte (PNG), white = keep")
    u.add_argument("--output_dir", type=Path, required=True)
    u.add_argument("--outputs", nargs="+", choices=jobs.ALL_OUTPUTS, default=["cutout"],
                   help="what you need; the person can add others")
    u.add_argument("--format", choices=("video", "exr"), default="video")
    u.add_argument("--fps", type=float, default=24, help="for folders of frames")
    u.add_argument("--linear", action="store_true", help="the frames are scene-linear")
    u.add_argument("--host", default="", help="name of the program that asks")
    u.add_argument("--frames", type=int, default=-1, help="only the first N frames")
    u.set_defaults(fn=ui)

    r = sub.add_parser("remove", help="paint an object out")
    r.add_argument("--input", type=Path, required=True, help="video file or folder of frames")
    r.add_argument("--masks", type=Path, required=True, help="folder with one PNG mask per frame, white = erase")
    r.add_argument("--output", type=Path, required=True, help=".mov for a video, a folder for frames")
    r.add_argument("--method", choices=("propainter", "minimax"), default="propainter")
    r.add_argument("--lines", type=int, default=480)
    r.add_argument("--grow", type=int, default=8)
    r.add_argument("--linear", action="store_true")
    r.set_defaults(fn=remove)

    t = sub.add_parser("train", help="TuNet: learn a look from pairs of frames, until cancelled")
    t.add_argument("--original", type=Path, required=True, help="folder of frames, or a video")
    t.add_argument("--finished", type=Path, required=True, help="the same frames, finished")
    t.add_argument("--model", type=Path, required=True, help="folder for the model; continues if it has one")
    t.add_argument("--resolution", type=int, choices=(512, 1024), default=512)
    t.add_argument("--size", type=int, choices=(64, 128, 256, 512), default=64)
    t.add_argument("--batch_size", type=int, default=2)
    for name in ("flip", "affine", "gamma"):
        t.add_argument(f"--{name}", action="store_true")
    t.set_defaults(fn=train)

    u = sub.add_parser("apply", help="TuNet: use a trained model on a clip")
    u.add_argument("--model", type=Path, required=True)
    u.add_argument("--input", type=Path, required=True)
    u.add_argument("--output", type=Path, help="default: next to the clip")
    u.set_defaults(fn=apply)

    e = sub.add_parser("export", help="TuNet: write the model for Nuke or Flame")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--to", choices=("nuke", "flame"), required=True)
    e.set_defaults(fn=export)

    g = sub.add_parser("plugins", help="install the plugins for Nuke, Flame, After Effects, Premiere, Photoshop and Resolve")
    g.add_argument("--install", nargs="*", choices=("nuke", "flame", "aftereffects", "premiere", "photoshop", "resolve"),
                   default=[], help="default: every program found")
    g.add_argument("--export", type=Path, help="only write the two Adobe plugins as files into this folder")
    g.set_defaults(fn=plugins)
    return p


def main(argv: list[str]) -> int:
    for f in (sys.stdout, sys.stdin):
        if f is not None:
            f.reconfigure(encoding="utf-8")
    tools.fix_path()
    a = parser().parse_args(argv)
    run = Runner()
    try:
        outputs = a.fn(a, run)
        if run.cancelled:
            say("error", message="cancelled")
            return 3
        if outputs is not None:
            say("done", outputs=outputs)
        return 0
    except Failed as e:
        say("error", message=str(e))
        return 1
    except Exception as e:  # a program is reading this: never a bare traceback
        say("error", message=f"{type(e).__name__}: {e}")
        return 1


def announce(language: str = ""):
    """Tell plugins and other programs how to start this command line, and the app's language.
    The command line has none of its own: without `language` the app's last one stays."""
    if tools.FROZEN:
        appimage = os.environ.get("APPIMAGE")  # its unpacked folder is gone after closing the app
        argv = [appimage, "--cli"] if appimage else \
            [str(Path(sys.executable).with_name(tools.exe("ck2-task"))), "--cli"]
    else:
        argv = [sys.executable, str(tools.resource_root() / "ck2_gui.py"), "--cli"]
    f = Path.home() / ".ck2-gui" / "cli.json"
    try:
        f.parent.mkdir(exist_ok=True)
        if not language:
            try:
                language = json.loads(f.read_text(encoding="utf-8")).get("language", "")
            except (OSError, ValueError, AttributeError):
                pass
        f.write_text(json.dumps({"cli": argv, "contract": CONTRACT, "version": __version__,
                                 "language": language or "en"}), encoding="utf-8")
    except OSError:
        pass  # only the plugins need it
