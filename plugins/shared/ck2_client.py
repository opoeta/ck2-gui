"""Starts the CorridorKey app's command line and follows its JSON lines.
Used by the Nuke, Flame and Resolve plugins, so: Python 3.7+, standard library only."""
import json
import os
import queue
import subprocess
import threading
import time


class Failed(Exception):
    """The message is meant for the artist."""


class Cancelled(Exception):
    pass


_texts = None


def t(text, **values):
    """The text in the app's language (cli.json names it, ck2_texts.json next to this file has the words).
    English when either is missing."""
    global _texts
    if _texts is None:
        _texts = {}
        try:
            with open(os.path.join(os.path.expanduser("~"), ".ck2-gui", "cli.json"), encoding="utf-8") as fh:
                language = json.load(fh).get("language", "")
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ck2_texts.json"), encoding="utf-8") as fh:
                _texts = json.load(fh).get(language) or {}
        except (OSError, ValueError, AttributeError):
            pass
    text = _texts.get(text) or text
    return text.format(**values) if values else text


def command():
    """How to start the command line; the app writes this file every time it starts."""
    f = os.path.join(os.path.expanduser("~"), ".ck2-gui", "cli.json")
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)["cli"]
    except (OSError, ValueError, KeyError):
        raise Failed(t("CorridorKey not found: open the CorridorKey app once, then try again."))


def clean_env():
    """The host's own Python and libraries must not leak into the app."""
    drop = ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__", "QT_PLUGIN_PATH")
    lib = ("LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_")
    return {k: v for k, v in os.environ.items() if k not in drop and not k.startswith(lib)}


def percent(done, total):
    """For a bar without a busy look of its own: while total is 0 (unknown) it goes back and forth."""
    if total:
        return 100.0 * done / total
    t = time.time() % 4 / 2
    return 100 * (2 - t if t > 1 else t)


def run(args, tick=lambda done, total, text: False, argv=None):
    """Runs one command and returns its outputs ({"alpha": path, ...}).
    tick(done, total, text) is called about 3 times a second; return True to cancel. total 0 = unknown."""
    try:
        p = subprocess.Popen([str(a) for a in list(argv or command()) + list(args)], env=clean_env(),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:
        raise Failed(t("CorridorKey didn't start ({error}). Open the app once, then try again.", error=e))
    lines = queue.Queue()

    def read():
        for raw in p.stdout:
            lines.put(raw.decode("utf-8", "replace").strip())
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()

    done, total, text, tail, outputs, error, stopping = 0, 1, t("Starting CorridorKey"), [], None, None, False
    while True:
        try:
            line = lines.get(timeout=0.3)
        except queue.Empty:
            line = ""
        if line is None:
            break
        if line:
            try:
                e = json.loads(line)
                kind = e["event"]
            except (ValueError, KeyError, TypeError):  # not from the contract, e.g. a crash of the program itself
                kind, e = "log", {"text": line}
            if kind == "progress":
                done, total = e["done"], e["total"]
            elif kind == "done":
                outputs = e["outputs"]
            elif kind == "error":
                error = e["message"]
            elif kind == "log":
                tail = (tail + [e["text"]])[-8:]
                text = t(e["text"])  # the app's own few lines are known; the engine's stay as they are
        if tick(done, total, text) and not stopping:
            stopping = True
            try:
                p.stdin.write(b"cancel\n")
                p.stdin.flush()
            except OSError:
                pass  # it has just ended
    code = p.wait()
    p.stdin.close()
    p.stdout.close()
    if stopping or code == 3:
        raise Cancelled()
    if error or outputs is None:
        raise Failed("\n".join([error or t("CorridorKey ended with code {code}", code=code)] + tail))
    return outputs


def new_folder(parent, name):
    """<parent>/CorridorKey/<name>_001, _002, ...: results never overwrite each other."""
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "clip"
    n = 1
    while True:
        d = os.path.join(parent, "CorridorKey", "%s_%03d" % (name, n))
        try:
            os.makedirs(d)
            return d
        except FileExistsError:
            n += 1


def sequence(folder):
    """(pattern with %06d, first number, last number) of a folder of frames written by the app."""
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".exr", ".png")))
    if not files:
        raise Failed(t("CorridorKey wrote no frames in {folder}", folder=folder))

    def number(f):
        return int(os.path.splitext(f)[0][-6:])
    stem, ext = os.path.splitext(files[0])
    return os.path.join(folder, stem[:-6] + "%06d" + ext).replace("\\", "/"), number(files[0]), number(files[-1])
