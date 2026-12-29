#!/bin/bash
# Builds dist/CK2-<version>-x86_64.AppImage. Run it as root inside Rocky Linux 8, from the repo root: Flame and
# Resolve run on Rocky 8 and 9, and a program built on a newer system asks for a glibc those don't have.
#   docker run --rm -v "$PWD:/src" -w /src rockylinux/rockylinux:8 bash packaging/build_linux.sh 1.0.0
set -euo pipefail
VER="${1:?usage: build_linux.sh <version>}"
cd "$(dirname "$0")/.."
export QT_QPA_PLATFORM=offscreen PYTHONUTF8=1 APPIMAGE_EXTRACT_AND_RUN=1
git config --global --add safe.directory '*' 2>/dev/null || true

dnf -q -y install epel-release
dnf -q -y install python3.12 python3.12-pip gcc-toolset-13-gcc-c++ cmake git make binutils file which findutils xz \
    mesa-libGL mesa-libEGL libglvnd-devel fontconfig freetype dbus-libs glib2 libX11-xcb libxkbcommon-x11 \
    xcb-util-cursor xcb-util-wm xcb-util-keysyms xcb-util-image xcb-util-renderutil
python3.12 -m venv /tmp/ck2-build
. /tmp/ck2-build/bin/activate
pip install -q pyinstaller "PySide6>=6.7" certifi pillow   # the newest PySide6 for this glibc: 6.9

python packaging/make_icons.py
python packaging/vendor.py
(set +u; . /opt/rh/gcc-toolset-13/enable; bash packaging/build_effect.sh)
pyinstaller --noconfirm --distpath dist --workpath build/pyi packaging/ck2-gui.spec

# The build's own check: nothing inside may ask for a newer glibc than Rocky 8's.
python - <<'PY'
import re, sys
from pathlib import Path
new = {}
for f in Path("dist/ck2-gui").rglob("*"):
    if f.is_file() and not f.is_symlink() and f.open("rb").read(4) == b"\x7fELF":
        m = max((int(v) for v in re.findall(rb"GLIBC_2\.(\d+)\0", f.read_bytes())), default=0)
        if m > 28:
            new[str(f)] = m
sys.exit("needs a newer glibc: " + str(new) if new else 0)
PY

curl -fsSL -o /usr/local/bin/appimagetool https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
chmod +x /usr/local/bin/appimagetool
bash packaging/build_appimage.sh "$VER"
