"""The CorridorKey effect (OpenFX) for DaVinci Resolve and Nuke. It comes inside the app (effect/), so nothing is
downloaded to install it. No Qt here."""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

from . import tools
from .tools import IS_MAC, IS_WIN

BUNDLE = "CorridorKey2.ofx.bundle"


def os_key() -> str:
    return "windows" if IS_WIN else "macos" if IS_MAC else "linux"


def package() -> Path:
    """The effect ready for this system. Missing only when running from source without packaging/build_effect.sh."""
    return tools.resource_root() / "effect" / "prebuilt" / f"CorridorKey2-ofx-{os_key()}.zip"


def ofx_dir() -> Path:
    """The system folder that Resolve and Nuke read; the installers in effect/ write there."""
    if IS_WIN:
        return Path(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files"), "OFX", "Plugins")
    return Path("/Library/OFX/Plugins" if IS_MAC else "/usr/OFX/Plugins")


def state() -> str:
    """"" (not installed), "current", or "outdated" (another version than the one inside the app)."""
    if not (ofx_dir() / BUNDLE).is_dir():
        return ""
    if not package().is_file():
        return "current"
    try:
        with zipfile.ZipFile(package()) as z:
            same = all((ofx_dir() / i.filename).read_bytes() == z.read(i) for i in z.infolist() if not i.is_dir())
    except OSError:
        same = False
    return "current" if same else "outdated"


def prepare() -> Path:
    """A copy to run the installer from: it unpacks next to itself, and the app's own folder may be read-only."""
    dest = tools.data_dir() / "effect"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(tools.resource_root() / "effect", dest,
                    ignore=shutil.ignore_patterns("src", "build", "__pycache__"))
    return dest


def install_argv(engine: str, ffmpeg: str) -> list[str]:
    if IS_WIN:
        return [*_POWERSHELL, "-Engine", engine, "-Ffmpeg", ffmpeg]
    return ["bash", "install.sh", "--gui", "--engine", engine, "--ffmpeg", ffmpeg]


def uninstall_argv() -> list[str]:
    return [*_POWERSHELL, "-Uninstall"] if IS_WIN else ["bash", "install.sh", "--gui", "--uninstall"]


_POWERSHELL = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "install.ps1"]
