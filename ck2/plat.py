"""Platform differences: which engine backend to use, PATH, notifications,
and the app-menu / Applications launcher."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

import sys

from PySide6.QtCore import QProcess

from . import gpu, tools
from .i18n import N_, tr
from .tools import FROZEN, IS_LINUX, IS_MAC, IS_WIN

APP_ROOT = tools.resource_root()

# "cuda" = official CorridorKey2.0 engine on NVIDIA, or AMD: ROCm answers as CUDA (Linux, Windows)
# "xpu", "cpu" = official engine on Intel Arc / the processor, through apple_gpu.py too
# "mps"  = official CorridorKey2.0 engine on the Apple GPU via apple_gpu.py
#          (any resolution; the default on Macs)
# "mlx"  = community MLX port (Apple Silicon; faster, ≈1280×720 / 1536×1024 only)
# CK2_BACKEND=cuda|xpu|cpu|mps|mlx overrides (used for testing other UIs on any OS).
MAC_ENGINES = {"mps": N_("Official engine on Apple GPU – any resolution (recommended)"),
               "mlx": N_("MLX port – faster, but max ≈1536×1024 (1080p+ is scaled down)")}


def _mac_engine() -> str:
    from PySide6.QtCore import QSettings
    v = QSettings("ck2-gui", "ck2-gui").value("mac_engine", "mps")
    return v if v in MAC_ENGINES else "mps"


def _gpu() -> str:
    from PySide6.QtCore import QSettings
    return gpu.detect(str(QSettings("ck2-gui", "ck2-gui").value("gpu", "auto")))


GPU = _gpu()  # a key of gpu.GPUS
BACKEND = os.environ.get("CK2_BACKEND") or (_mac_engine() if IS_MAC else gpu.GPUS[GPU][4])
WRAPPED = BACKEND in ("mps", "xpu", "cpu")  # the engine runs through apple_gpu.py
MAC_UI = IS_MAC or BACKEND in MAC_ENGINES   # Homebrew setup, engine picker
APPLE_GPU_WRAPPER = APP_ROOT / "ck2" / "apple_gpu.py"


def fix_path():
    tools.fix_path()


def apple_silicon() -> bool:
    """True on M-series hardware, even if this Python runs under Rosetta."""
    if not IS_MAC:
        return False
    try:
        out = subprocess.run(["sysctl", "-n", "hw.optional.arm64"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return out == "1"
    except (OSError, subprocess.TimeoutExpired):
        return platform.machine() == "arm64"


def mac_hardware() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=5).stdout.strip())
        return tr("{chip}  ·  {size} GB unified memory", chip=chip, size=f"{mem / 2**30:.0f}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return platform.machine()


def notify(title: str, msg: str):
    if IS_MAC:
        safe = msg.replace('"', "'")
        QProcess.startDetached("osascript", [
            "-e", f'display notification "{safe}" with title "{title}"'])
    elif IS_WIN:
        return  # the window flashes in the taskbar instead (see key_tab)
    elif shutil.which("notify-send"):
        QProcess.startDetached("notify-send", ["-a", title, "-i", "video-display", title, msg])


def open_path_cmd() -> str:
    return "open" if IS_MAC else "explorer" if IS_WIN else "xdg-open"


def app_command() -> str:
    """How to start this app from a menu entry / shortcut."""
    if os.environ.get("APPIMAGE"):
        return os.environ["APPIMAGE"]
    if FROZEN:
        return sys.executable
    return str(APP_ROOT / ("ck2-gui.bat" if IS_WIN else "ck2-gui"))


def install_launcher() -> str:
    """Create a KDE menu entry (Linux) or an app in ~/Applications (macOS).
    Returns a message for the log."""
    launcher = app_command()
    if IS_WIN:
        lnk = Path(os.environ.get("APPDATA", Path.home())) / "Microsoft/Windows/Start Menu/Programs/CorridorKey 2.0.lnk"
        ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
              f"$s.TargetPath='{launcher}';$s.WorkingDirectory='{Path(launcher).parent}';$s.Save()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
        if r.returncode != 0:
            return "[error] " + tr("The shortcut could not be created: {error}", error=r.stderr.strip())
        return tr("Created {path}. It shows up in the Start menu as \"CorridorKey 2.0\".", path=lnk)
    if IS_MAC and FROZEN:
        return tr("The app is already an application: drag it to Applications if it isn't there.")
    if IS_MAC:
        app = Path.home() / "Applications" / "CorridorKey 2.0.app"
        macos = app / "Contents" / "MacOS"
        macos.mkdir(parents=True, exist_ok=True)
        (app / "Contents" / "Info.plist").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
            '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0"><dict>\n'
            '  <key>CFBundleName</key><string>CorridorKey 2.0</string>\n'
            '  <key>CFBundleIdentifier</key><string>local.ck2-gui</string>\n'
            '  <key>CFBundleExecutable</key><string>launch</string>\n'
            '  <key>CFBundlePackageType</key><string>APPL</string>\n'
            '  <key>LSMinimumSystemVersion</key><string>13.0</string>\n'
            '  <key>NSHighResolutionCapable</key><true/>\n'
            '</dict></plist>\n')
        exe = macos / "launch"
        exe.write_text(
            "#!/bin/bash\n"
            'export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"\n'
            f'exec "{launcher}" "$@"\n')
        exe.chmod(0o755)
        return tr("Created {path}. Open it from Launchpad/Spotlight as \"CorridorKey 2.0\".", path=app)
    data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    apps = data / "applications"
    apps.mkdir(parents=True, exist_ok=True)
    icon = data / "icons" / "ck2-gui.svg"  # copy: an AppImage's own files vanish when it exits
    icon.parent.mkdir(parents=True, exist_ok=True)
    if (APP_ROOT / "ck2-gui.svg").exists():
        shutil.copy2(APP_ROOT / "ck2-gui.svg", icon)
    f = apps / "ck2-gui.desktop"
    f.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=CorridorKey 2.0\n"
        f"GenericName={tr('AI Green Screen Keyer')}\n"
        f"Comment={tr('Key green/blue screen footage with CorridorKey 2.0')}\n"
        f"Exec=\"{launcher}\" %F\n"
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=AudioVideo;Video;Graphics;\n"
        "MimeType=video/mp4;video/quicktime;video/x-matroska;video/webm;inode/directory;\n"
        "StartupWMClass=ck2-gui\n")
    return tr("Created {path}. It shows up in your app menu as \"CorridorKey 2.0\".", path=f)
