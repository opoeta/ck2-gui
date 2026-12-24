"""Our own small plugins (the plugins/ folder) for Nuke, Flame, After Effects, Premiere, Photoshop and Resolve:
find the programs, install and remove. No Qt. Plugins from GitHub are in dcc_plugins.py."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import zipfile
from pathlib import Path

from . import tools
from .i18n import N_, tr
from .tools import IS_LINUX, IS_MAC, IS_WIN

PREMIERE_ID = "io.github.roosaramendis.ck2.premiere"  # same as in plugins/premiere/manifest.json

HOSTS = {
    "nuke": {"name": "Nuke", "os": ("windows", "macos", "linux"),
             "use": N_("Restart Nuke, select a Read, then CorridorKey > Key selected Read…")},
    "flame": {"name": "Autodesk Flame", "os": ("macos", "linux"),
              "use": N_("Restart Flame, right-click a clip in the Media Panel > CorridorKey > Key")},
    "aftereffects": {"name": "Adobe After Effects", "os": ("windows", "macos"),
                     "use": N_("Restart After Effects, then Window > CorridorKey App.jsx"),
                     "effect": N_("As an effect, without this window: Effect > Keying > CorridorKey")},
    "premiere": {"name": "Adobe Premiere Pro", "os": ("windows", "macos"),
                 "use": N_("Window > UXP Plugins > CorridorKey App"),
                 "effect": N_("As an effect, without this window: Effects panel > Video Effects > Keying > CorridorKey")},
    "photoshop": {"name": "Adobe Photoshop", "os": ("windows", "macos"),
                  "use": N_("File > Scripts > Browse…, then choose CorridorKey.jsx in the folder .ck2-gui/photoshop of "
                            "your user folder")},
    "resolve": {"name": "DaVinci Resolve", "os": ("windows", "macos", "linux"),
                "use": N_("On the Edit page: Workspace > Scripts > CorridorKey App")},
}
TESTED = {"nuke", "resolve", "aftereffects", "premiere"}  # opened in the real program; the others only ran against stand-ins


def effect_there() -> bool:
    """CorridorKey as an effect of After Effects and Premiere (a separate plugin) is installed."""
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    return any(p.exists() for p in (Path(pf, "Adobe/Common/Plug-ins/7.0/MediaCore/CorridorKey.aex"),
                                    Path("/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/CorridorKey.plugin")))


class HostError(Exception):
    """The message says what the user can do about it. command: what the administrator has to run, or ""."""
    command = ""


# ---------------------------------------------------------------- the programs

def _os() -> str:
    return "windows" if IS_WIN else "macos" if IS_MAC else "linux"


def _patterns(host: str) -> list[str]:
    pf = os.environ.get("ProgramFiles", r"C:\Program Files").replace("\\", "/")
    return {
        ("nuke", "windows"): [f"{pf}/Nuke[0-9]*"],
        ("nuke", "macos"): ["/Applications/Nuke[0-9]*"],
        ("nuke", "linux"): ["/usr/local/Nuke[0-9]*", "/opt/Nuke[0-9]*", f"{Path.home()}/Nuke[0-9]*"],
        ("flame", "macos"): ["/opt/Autodesk/fla[mr]e*_20*"],
        ("flame", "linux"): ["/opt/Autodesk/fla[mr]e*_20*"],
        ("aftereffects", "windows"): [f"{pf}/Adobe/Adobe After Effects*"],
        ("aftereffects", "macos"): ["/Applications/Adobe After Effects*"],
        ("premiere", "windows"): [f"{pf}/Adobe/Adobe Premiere*"],
        ("premiere", "macos"): ["/Applications/Adobe Premiere*"],
        ("photoshop", "windows"): [f"{pf}/Adobe/Adobe Photoshop [0-9(]*"],  # not Photoshop Elements
        ("photoshop", "macos"): ["/Applications/Adobe Photoshop [0-9(]*"],
        ("resolve", "windows"): [f"{pf}/Blackmagic Design/DaVinci Resolve"],
        ("resolve", "macos"): ["/Applications/DaVinci Resolve/DaVinci Resolve*.app"],
        ("resolve", "linux"): ["/opt/resolve"],
    }.get((host, _os()), [])


def find(host: str) -> list[tuple[str, Path]]:
    """Installed versions as (version, folder); version is "" when the folder name doesn't say it."""
    out = []
    for pattern in _patterns(host):
        root = Path(pattern).anchor
        for p in sorted(Path(root).glob(pattern[len(root):])):
            m = re.search(r"\d+(\.\d+)*(v\d+)?", p.name)
            out.append((m[0] if m else "", p))
    return out


# ---------------------------------------------------------------- where things go

def _app_dir(host: str) -> Path:
    return Path.home() / ".ck2-gui" / host


def _nuke_dir() -> Path:
    home = os.environ.get("HOME") if IS_WIN else None  # Nuke on Windows prefers HOME when it is set
    return Path(home or Path.home()) / ".nuke"


def _appdata() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")


def where(host: str) -> list[Path]:
    """What the program loads: one file or folder, or one per version (After Effects)."""
    if _os() not in HOSTS[host]["os"]:
        raise HostError(tr("{program} doesn't exist for this system.", program=HOSTS[host]["name"]))
    if host == "nuke":
        return [_nuke_dir() / "CorridorKey"]
    if host == "flame":
        # Older versions have no folder of the user's own that every one of them reads.
        old = any(v < "2026" for v, _ in find("flame"))
        folder = (Path("/opt/Autodesk/shared/python") if old else
                  Path.home() / ("Library/Preferences/Autodesk/flame/python" if IS_MAC else "flame/python"))
        return [folder / "ck2_flame.py"]
    if host == "aftereffects":
        base = _appdata() / "Adobe/After Effects" if IS_WIN else \
            Path.home() / "Library/Preferences/Adobe/After Effects"
        versions = sorted(d for d in base.glob("*") if re.fullmatch(r"\d+\.\d+", d.name))
        if not versions:
            raise HostError(tr("Open After Effects once, so that its settings folder exists, then install again."))
        return [d / "Scripts" / "ScriptUI Panels" / "CorridorKey App.jsx" for d in versions]
    if host == "premiere":
        return [_app_dir(host) / "CorridorKey.ccx"]
    if host == "photoshop":  # its own Scripts folder belongs to the administrator; Browse runs it from anywhere
        return [_app_dir(host) / "CorridorKey.jsx"]
    base = (_appdata() / "Blackmagic Design/DaVinci Resolve/Support/Fusion" if IS_WIN else
            Path.home() / ("Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion" if IS_MAC
                           else ".local/share/DaVinciResolve/Fusion"))
    return [base / "Scripts" / "Edit" / "CorridorKey App.py"]  # the effect is called CorridorKey


def _texts_js(src: Path) -> bytes:
    """The plugins' words (shared/ck2_texts.json) for the ones that run JavaScript. Only ASCII: After Effects
    reads a script without a byte order mark in the system's own encoding."""
    words = json.loads((src / "shared/ck2_texts.json").read_text(encoding="utf-8"))
    return (f"var ck2Texts = {json.dumps(words, sort_keys=True)};\n"
            'if (typeof module !== "undefined") module.exports = ck2Texts;\n').encode("ascii")


def _ccx(src: Path) -> bytes:
    """Adobe's plugin installer format: a plain, unsigned ZIP. Same input, same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in (src / "premiere/manifest.json", src / "premiere/index.html", src / "premiere/main.js",
                  src / "shared/ck2_job.js"):
            z.writestr(zipfile.ZipInfo(f.name), f.read_bytes())
        z.writestr(zipfile.ZipInfo("ck2_texts.js"), _texts_js(src))
    return buf.getvalue()


def _jsx(src: Path, host: str) -> bytes:
    """The After Effects panel or the Photoshop script as one file, so that it also works when it's copied by hand."""
    return b"\n".join((_texts_js(src), (src / "shared/ck2_job.js").read_bytes(),
                       (src / host / "CorridorKey.jsx").read_bytes()))


def export(folder: Path) -> list[Path]:
    """The After Effects and Premiere plugins as files, to install by hand or on another computer."""
    src, folder = tools.resource_root() / "plugins", Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {folder / "CorridorKey App.jsx": _jsx(src, "aftereffects"), folder / "CorridorKey.ccx": _ccx(src)}
    for f, data in out.items():
        f.write_bytes(data)
    return list(out)


def add_to_premiere() -> bool:
    """Hands the .ccx to Adobe's own installer (part of the Creative Cloud app). False: the user opens the file."""
    name = "UnifiedPluginInstallerAgent"
    agent = Path("Adobe/Adobe Desktop Common/RemoteComponents/UPI") / name
    agent = (Path(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files")) / agent / f"{name}.exe" if IS_WIN
             else Path("/Library/Application Support") / agent / f"{name}.app/Contents/MacOS" / name)
    try:
        subprocess.run([str(agent), "/install" if IS_WIN else "--install", str(where("premiere")[0])], timeout=120,
                       capture_output=True, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return False
    return _in_creative_cloud()


def _files(host: str) -> dict[Path, bytes]:
    """Everything the plugin consists of: {destination: content}."""
    src, app = tools.resource_root() / "plugins", _app_dir(host)
    client, texts = src / "shared" / "ck2_client.py", src / "shared" / "ck2_texts.json"  # the client reads the texts
    to = where(host)
    if host == "nuke":
        return {to[0] / f.name: f.read_bytes() for f in (src / "nuke/ck2_nuke.py", src / "nuke/menu.py", client, texts)}
    if host == "premiere":
        return {to[0]: _ccx(src), app / "run.command": (src / "premiere/run.command").read_bytes().replace(b"\r\n", b"\n")}
    if host == "aftereffects":
        return {t: _jsx(src, host) for t in to}
    if host == "photoshop":
        return {to[0]: _jsx(src, host), app / "run.command": (src / "premiere/run.command").read_bytes().replace(b"\r\n", b"\n")}
    script = (src / host / to[0].name.replace(" App", "")).read_bytes()
    out = {app / f.name: f.read_bytes() for f in (client, texts)}
    if host == "resolve":
        out[app / "ck2_resolve.py"] = (src / "shared/ck2_resolve.py").read_bytes()
    if host == "flame":
        out[app / to[0].name] = script  # for the sudo command: root can't read inside an AppImage
    return {**out, to[0]: script}


# ---------------------------------------------------------------- Nuke's init.py

START, END = b"# >>> CorridorKey (added by the CorridorKey app) >>>\n", b"# <<< CorridorKey <<<\n"
BLOCK = START + b'import nuke\nnuke.pluginAddPath("./CorridorKey")\n' + END


def _without_block(data: bytes) -> bytes:
    a, b = data.find(START), data.find(END)
    if a < 0 or b < a:
        return data
    before, after = data[:a], data[b + len(END):]
    if before.endswith(b"\n"):
        before = before[:-1]  # the block begins with this newline
    if after and before and not before.endswith(b"\n"):
        before += b"\n"  # the user wrote below the block
    return before + after


def _edit_init(add: bool):
    f = _nuke_dir() / "init.py"
    old = f.read_bytes() if f.exists() else None
    if add:
        new = BLOCK if old is None or old == BLOCK else _without_block(old) + b"\n" + BLOCK
    else:
        if old is None or START not in old:
            return
        new = None if old == BLOCK else _without_block(old)  # just the block: the file is ours
    if new == old:
        return
    if new is None:
        f.unlink()
        return
    if old is not None and START not in old:
        _backup(f)
    f.write_bytes(new)
    if not add:
        for b in f.parent.glob("init.py.ck2-backup*"):
            if b.read_bytes() == new:
                b.unlink()


# ---------------------------------------------------------------- install / uninstall

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _backup(f: Path) -> Path:
    n, b = 1, f.with_name(f.name + ".ck2-backup")
    while b.exists():
        n += 1
        b = f.with_name(f"{f.name}.ck2-backup{n}")
    b.write_bytes(f.read_bytes())
    return b


def _record(host: str) -> dict[str, dict]:
    """What install() wrote: {file: {"sha": ..., "backup": the user's file that was there, or None}}."""
    try:
        return json.loads((_app_dir(host) / "installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remove(f: Path, entry: dict):
    if f.exists():
        if _sha(f.read_bytes()) != entry["sha"]:
            _backup(f)  # the user changed it
        f.unlink()
    if entry.get("backup") and Path(entry["backup"]).exists():
        Path(entry["backup"]).replace(f)


def _needs_admin(e: PermissionError, host: str, command: str) -> HostError:
    if IS_LINUX or IS_MAC:
        err = HostError(tr("{file} belongs to the administrator. Run this in a terminal:", file=e.filename)
                        + "\n" + command)
        err.command = command
        return err
    return HostError(tr("Windows doesn't allow writing {file}. Close {program} and check the folder's permissions.",
                        file=e.filename, program=HOSTS[host]["name"]))


def install(host: str) -> list[str]:
    """Install or update. Returns what the user still has to do (always at least how to open the plugin)."""
    files, old, new = _files(host), _record(host), {}
    app = _app_dir(host)
    app.mkdir(parents=True, exist_ok=True)
    try:
        for f, data in files.items():
            entry = old.get(str(f), {})
            backup, now = entry.get("backup"), f.read_bytes() if f.exists() else None
            if now not in (None, data) and _sha(now) != entry.get("sha"):
                backup = str(_backup(f))
            if now != data:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(data)
            if f.suffix == ".command":
                f.chmod(0o755)
            new[str(f)] = {"sha": _sha(data), "backup": backup}
        if host == "nuke":
            _edit_init(True)
        for f in old.keys() - new.keys():  # of an older version of the plugin
            _remove(Path(f), old.pop(f))
    except PermissionError as e:
        to = where(host)[0]
        raise _needs_admin(e, host, f"sudo mkdir -p {shlex.quote(str(to.parent))} && sudo cp "
                                    f"{shlex.quote(str(app / to.name))} {shlex.quote(str(to))}") from e
    finally:
        (app / "installed.json").write_text(json.dumps({**old, **new}, indent=1), encoding="utf-8")
    todo = []
    if host == "aftereffects":
        todo = [tr("In After Effects turn on Preferences > Scripting & Expressions > "
                   "Allow Scripts to Write Files and Access Network.")]
    if host == "premiere":
        todo = [tr("In Premiere turn on Settings > Plugins > Enable developer mode (Adobe asks for it for every plugin "
                   "from outside its Marketplace) and close Premiere."),
                tr("Double-click {file} and choose Install in the Creative Cloud window.", file=where(host)[0]),
                tr("The first time, allow CorridorKey to open its script.")]
    return todo + [tr(HOSTS[host]["use"])]


def uninstall(host: str) -> list[str]:
    """Remove the plugin and give back what was there before. Returns what the user still has to do."""
    app, left = _app_dir(host), _record(host)
    try:
        ours = _files(host)
    except HostError:  # e.g. After Effects' settings are gone
        ours = {}
    for f, data in ours.items():  # copied by hand with the sudo command
        if str(f) not in left and f.exists() and f.read_bytes() == data:
            left[str(f)] = {"sha": _sha(data)}
    if host == "nuke":
        _edit_init(False)
    try:
        for f in list(left):
            _remove(Path(f), left[f])
            del left[f]
    except PermissionError as e:
        raise _needs_admin(e, host, f"sudo rm {shlex.quote(str(e.filename))}") from e
    finally:
        if left:
            (app / "installed.json").write_text(json.dumps(left, indent=1), encoding="utf-8")
    for name in ("installed.json", "job.cmd", "job.sh", "events.jsonl", "exit.txt", "cancel.txt"):
        (app / name).unlink(missing_ok=True)
    for d in (app, _nuke_dir() / "CorridorKey" if host == "nuke" else app):
        cache = d / "__pycache__"
        for f in cache.glob("*.pyc") if cache.is_dir() else ():
            f.unlink()
        for x in (cache, d):
            try:
                x.rmdir()
            except OSError:
                pass  # not there, or the user keeps something in it
    if host == "premiere" and _in_creative_cloud():
        return [tr("Creative Cloud app > Stock & Marketplace > Plugins > Manage plugins: uninstall CorridorKey.")]
    return []


def _in_creative_cloud() -> bool:
    base = _appdata() if IS_WIN else Path.home() / "Library/Application Support"
    manifest = json.loads((tools.resource_root() / "plugins/premiere/manifest.json").read_text(encoding="utf-8"))
    return (base / "Adobe/UXP/Plugins/External" / f"{PREMIERE_ID}_{manifest['version']}").is_dir()  # this version


def installed(host: str) -> str:
    """"" = no, "current", "outdated" (install() updates it), "pending" (Premiere: the user hasn't opened the .ccx)."""
    try:
        files = _files(host)
    except HostError:
        return ""
    same = [f.exists() and f.read_bytes() == data for f, data in files.items()]
    if host == "nuke":
        init = _nuke_dir() / "init.py"
        same.append(init.exists() and BLOCK in init.read_bytes())
    if not all(same):
        return "outdated" if _record(host) else ""
    return "pending" if host == "premiere" and not _in_creative_cloud() else "current"
