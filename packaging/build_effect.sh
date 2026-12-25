#!/bin/bash
# Builds the effect for Resolve and Nuke (effect/) for this Linux or Mac: effect/prebuilt/CorridorKey2-ofx-<system>.zip.
# Needs cmake, git and a C++ compiler. The two libraries it uses come in fixed versions (effect/CMakeLists.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
OS=linux; [ "$(uname -s)" != Darwin ] || OS=macos
cmake -S effect -B build/effect -DCMAKE_BUILD_TYPE=Release
cmake --build build/effect --config Release --parallel
[ $OS = linux ] || codesign --force --deep --sign - build/effect/CorridorKey2.ofx.bundle
mkdir -p effect/prebuilt
rm -f "effect/prebuilt/CorridorKey2-ofx-$OS.zip"
python3 - build/effect "effect/prebuilt/CorridorKey2-ofx-$OS.zip" <<'PY'
import sys, zipfile
from pathlib import Path
root = Path(sys.argv[1])
with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "CorridorKey2.ofx.bundle").rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(root).as_posix())
PY
echo "ready: effect/prebuilt/CorridorKey2-ofx-$OS.zip"
