"""Starts the CorridorKey app's command line and follows its JSON lines.
Used by the Nuke, Flame and Resolve plugins, so: Python 3.7+, standard library only."""
import json
import os
import queue
import subprocess
import threading


class Failed(Exception):
    """The message is meant for the artist."""


class Cancelled(Exception):
    pass


def command():
    """How to start the command line; the app writes this file every time it starts."""
    f = os.path.join(os.path.expanduser("~"), ".ck2-gui", "cli.json")
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)["cli"]
    except (OSError, ValueError, KeyError):
        raise Failed("CorridorKey not found: open the CorridorKey app once, then try again.")


def clean_env():
    """The host's own Python and libraries must not leak into the app."""
    drop = ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__", "QT_PLUGIN_PATH")
    lib = ("LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_")
    return {k: v for k, v in os.environ.items() if k not in drop and not k.startswith(lib)}


def run(args, tick=lambda done, total, text: False, argv=None):
    """Runs one command and returns its outputs ({"alpha": path, ...}).
    tick(done, total, text) is called about 3 times a second; return True to cancel. total 0 = unknown."""
    try:
        p = subprocess.Popen([str(a) for a in list(argv or command()) + list(args)], env=clean_env(),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as e:
        raise Failed("CorridorKey didn't start (%s). Open the app once, then try again." % e)
    lines = queue.Queue()

    def read():
        for raw in p.stdout:
            lines.put(raw.decode("utf-8", "replace").strip())
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()

    done, total, text, tail, outputs, error, stopping = 0, 0, "Starting CorridorKey", [], None, None, False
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
                text = e["text"]
                tail = (tail + [text])[-8:]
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
        raise Failed("\n".join([error or "CorridorKey ended with code %s" % code] + tail))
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
        raise Failed("CorridorKey wrote no frames in " + folder)

    def number(f):
        return int(os.path.splitext(f)[0][-6:])
    stem, ext = os.path.splitext(files[0])
    return os.path.join(folder, stem[:-6] + "%06d" + ext).replace("\\", "/"), number(files[0]), number(files[-1])
