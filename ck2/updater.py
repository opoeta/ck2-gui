"""New versions of this app: asks GitHub which release is the newest, downloads the file for this system, checks it.
No Qt here: runs as `ck2-task --task update-check | update-get`; update_panel.py shows it and installs."""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, tools

REPO = "opoeta/ck2-gui"
API = f"https://api.github.com/repos/{REPO}/releases/latest"  # never a draft or a pre-release
FILES = f"https://github.com/{REPO}/releases/download/"
PAGE = f"https://github.com/{REPO}/releases"


def order(version: str) -> tuple:
    """1.2.3 as numbers. What has a suffix (0.7.0-dev, 0.0.0-dev.8) comes before the version itself."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(-.+)?", version.strip())
    if not m:
        raise ValueError(f"not a version: {version!r}")
    return (*map(int, m.groups()[:3]), not m[4])


def newer(version: str, than: str = __version__) -> bool:
    return order(version) > order(than)


def file_name(version: str) -> str:
    return (f"CK2-Setup-{version}.exe" if tools.IS_WIN else f"CK2-{version}-macOS-arm64.dmg" if tools.IS_MAC
            else f"CK2-{version}-x86_64.AppImage")


def read(release: dict) -> dict | None:
    """GitHub's answer -> {version, notes, url, sha, name}; None if it isn't newer or has no file for this system (yet:
    the three files of a release don't arrive together). The file must be of this repository and have a checksum."""
    version = release["tag_name"].removeprefix("v")
    if not newer(version):
        return None
    for a in release.get("assets") or []:
        sha = str(a.get("digest") or "").removeprefix("sha256:")
        if (a["name"] == file_name(version) and a["browser_download_url"].startswith(FILES)
                and re.fullmatch("[0-9a-f]{64}", sha)):
            return {"version": version, "notes": (release.get("body") or "").strip(), "name": a["name"],
                    "url": a["browser_download_url"], "sha": sha}
    return None


def check() -> dict | None:
    req = urllib.request.Request(API, headers={"User-Agent": tools.USER_AGENT, "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=20, context=tools._ssl_context()) as r:
            return read(json.load(r))
    except urllib.error.HTTPError as e:
        if e.code == 404:  # nothing published yet
            return None
        raise


def folder() -> Path:
    return tools.data_dir() / "updates"


def get(url: str, name: str, sha: str) -> Path:
    """Downloads into folder(), which holds one file. A file that isn't the published one is deleted."""
    if not url.startswith(FILES) or Path(name).name != name:
        raise SystemExit(f"not a file of {REPO}: {url}")
    dest = folder() / name
    if not (dest.is_file() and _sha(dest) == sha):
        for old in folder().glob("CK2-*"):
            old.unlink()
        tools.download(url, dest)
    if _sha(dest) != sha:
        dest.unlink()
        raise SystemExit("the file that arrived is not the published one")
    return dest


def _sha(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tidy():
    """The installer of the version that runs now isn't needed any more."""
    for old in folder().glob("CK2-*"):
        try:
            old.unlink()
        except OSError:  # it may still be at its last step; next time
            pass


def can_install() -> bool:
    """Not from source, nor from an unpacked Linux build: those open the page instead."""
    return tools.FROZEN and (not tools.IS_LINUX or bool(os.environ.get("APPIMAGE")))


def replace_appimage(new: Path, old: Path):
    """The new one under the old one's name, so menu entries still work. The one that runs keeps its own copy open."""
    part = old.with_name(old.name + ".new")
    try:
        with open(new, "rb") as a, open(part, "wb") as b:
            while chunk := a.read(1 << 20):
                b.write(chunk)
        part.chmod(0o755)
        os.replace(part, old)
    finally:
        part.unlink(missing_ok=True)
    new.unlink(missing_ok=True)
