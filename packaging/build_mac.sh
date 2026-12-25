#!/bin/bash
# Builds CorridorKey 2.0 on this Mac, installs it in Applications, and installs its plugins in every
# Nuke, Flame, DaVinci Resolve, After Effects and Premiere found. Nothing has to be installed first.
#
#   bash packaging/build_mac.sh             build and install
#   bash packaging/build_mac.sh --plugins   only the plugins, with the app that is installed already
#   bash packaging/build_mac.sh --dmg       only build, and make dist/CK2-<version>-macOS-arm64.dmg
set -euo pipefail

say() { printf '\n\033[1m▶ %s\033[0m\n' "$*"; }
die() { printf '\n\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

MODE="${1:-}"
case "$MODE" in ""|--plugins|--dmg) ;; *) die "Unknown option $MODE (use --plugins or --dmg)" ;; esac
[ "$(uname -s)" = Darwin ] || die "This script is for macOS."
[ "$(uname -m)" = arm64 ] || die "PyTorch no longer supports Intel Macs: an Apple Silicon Mac is needed. (In a Rosetta terminal, run: arch -arm64 bash $0)"
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || die "macOS 14 or newer is needed."
[ "$(id -u)" -ne 0 ] || die "Run it without sudo: the plugins go into your own user folder."

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
[ -f "$ROOT/packaging/ck2-gui.spec" ] || die "Keep this script in the packaging folder of ck2-gui."
cd "$ROOT"
NAME="CorridorKey 2.0.app"
WORK="$ROOT/build/mac"
mkdir -p "$WORK"

APPS=/Applications
[ -w "$APPS" ] || APPS="$HOME/Applications"
for d in /Applications "$HOME/Applications"; do
    if [ -d "$d/$NAME" ] && [ -w "$d" ]; then APPS="$d"; break; fi
done
APP="$APPS/$NAME"

if [ "$MODE" != --plugins ]; then
    if [ -z "$MODE" ] && pgrep -f "$NAME/Contents/MacOS/" >/dev/null; then
        die "CorridorKey is open. Close it and run this again."
    fi

    say "Build tools"
    UV="$WORK/uv"
    if [ ! -x "$UV" ]; then
        curl -fL --retry 3 --progress-bar https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz |
            tar xz -C "$WORK" --strip-components 1
    fi
    export UV_PYTHON_INSTALL_DIR="$WORK/python"
    "$UV" venv --quiet --clear --managed-python --python 3.12 "$WORK/venv"
    "$UV" pip install --quiet --python "$WORK/venv/bin/python" pyinstaller "PySide6>=6.7" certifi pillow

    say "Icons, ffmpeg and Python for inside the app"
    QT_QPA_PLATFORM=offscreen "$WORK/venv/bin/python" packaging/make_icons.py
    "$WORK/venv/bin/python" packaging/vendor.py

    say "The effect for Resolve and Nuke"
    if xcode-select -p >/dev/null 2>&1; then
        "$UV" pip install --quiet --python "$WORK/venv/bin/python" cmake
        PATH="$WORK/venv/bin:$PATH" bash packaging/build_effect.sh
    elif [ "$MODE" = --dmg ]; then
        die "Apple's compiler is missing. Run: xcode-select --install"
    else
        echo "Left out: it needs Apple's compiler. Run 'xcode-select --install', then this script again."
    fi

    say "Building the app"
    "$WORK/venv/bin/pyinstaller" --noconfirm --log-level WARN --distpath dist --workpath "$WORK/pyi" packaging/ck2-gui.spec
    BUILT="$ROOT/dist/$NAME"
    "$BUILT/Contents/MacOS/ck2-task" --cli plugins --export dist/plugins >/dev/null || die "The new app doesn't start."

    if [ "$MODE" = --dmg ]; then
        VERSION="${VERSION:-$(sed -n 's/^__version__ = "\(.*\)"/\1/p' ck2/__init__.py)}"
        rm -rf "$WORK/dmg" && mkdir "$WORK/dmg"
        ditto "$BUILT" "$WORK/dmg/$NAME"
        ln -s /Applications "$WORK/dmg/Applications"
        hdiutil create -volname "CorridorKey 2.0" -srcfolder "$WORK/dmg" -ov -format UDZO "dist/CK2-$VERSION-macOS-arm64.dmg"
        exit 0
    fi

    say "Installing in $APPS"
    mkdir -p "$APPS"
    if [ -d "$APP" ]; then  # the old one is kept until the next build
        rm -rf "$WORK/previous.app" && mv "$APP" "$WORK/previous.app"
    fi
    ditto "$BUILT" "$APP"
fi

[ -x "$APP/Contents/MacOS/ck2-task" ] || die "CorridorKey isn't installed yet: run this without --plugins."
say "Plugins"
OUT="$WORK/plugins.jsonl"
"$APP/Contents/MacOS/ck2-task" --cli plugins </dev/null >"$OUT" || { cat "$OUT"; die "The plugins were not installed."; }
field() { local v; if v="$(plutil -extract "$1" raw -o - - 2>/dev/null)"; then printf %s "$v"; fi; }  # reads JSON too
while IFS= read -r line; do
    text="$(printf %s "$line" | field text)"
    command="$(printf %s "$line" | field command)"
    if [ -n "$command" ]; then  # Flame before 2026: a folder of the administrator
        echo "• This needs your Mac's password: $command"
        /bin/bash -c "$command" </dev/tty || echo "  Not done. You can run that line later."
    elif [ -n "$text" ]; then
        echo "• $text"
    fi
done <"$OUT"
grep -q '"host"' "$OUT" || echo "• None of the programs was found in its usual folder."

say "Done"
if [ -z "$MODE" ]; then
    echo "In the app, open Setup and press 'Install / repair everything' once (about 8 GB: PyTorch and the models)."
    open "$APP"
fi
