"""Puts uv, ffmpeg and Python 3.12 for this computer's system into packaging/vendor/, so the
packaged app has everything it needs to set itself up (ck2-gui.spec picks the folder up).

    python packaging/vendor.py            uv + ffmpeg + Python
    python packaging/vendor.py pack nvidia    + every Python package for that graphics card, in
                                              packaging/offline/ (for an installer that needs no
                                              internet for them; see README)
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ck2 import gpu, jobs, removal, tools  # noqa: E402

VENDOR = ROOT / "packaging" / "vendor"
PACK = ROOT / "packaging" / "offline"


def programs():
    VENDOR.mkdir(parents=True, exist_ok=True)
    tools.tools_dir = lambda: VENDOR        # the app's own downloader, other folder
    tools.find_tool = lambda name: str(VENDOR / tools.exe(name)) if (VENDOR / tools.exe(name)).is_file() else None
    tools.fetch_uv()
    tools.fetch_ffmpeg()
    (VENDOR / tools.exe("uvx")).unlink(missing_ok=True)
    if not (VENDOR / "python").is_dir():
        with tempfile.TemporaryDirectory(dir=VENDOR) as td:
            subprocess.run([tools.uv(), "python", "install", jobs.PYTHON_VERSION, "--install-dir", td,
                            "--no-bin", *(["--no-registry"] if tools.IS_WIN else [])], check=True)
            # The other cpython-* entry is only a link to the full version.
            full = max((d for d in Path(td).glob("cpython-*") if not d.is_symlink() and not d.is_junction()),
                       key=lambda d: len(d.name))
            shutil.move(str(full), VENDOR / "python")
    print("ready:", VENDOR)


def pack(card: str):
    """One consistent set of wheels for the engine, the extra models and TuNet."""
    from ck2 import tunet_jobs
    py = tools.bundled_python(VENDOR)
    PACK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        req = Path(td) / "requirements.txt"
        tools.download(f"{jobs.REPO_URL.replace('github.com', 'raw.githubusercontent.com')}/{jobs.REPO_COMMIT}/requirements.txt",
                       req, "the engine's package list")
        req = tools.requirements_without_git(Path(td))
        spec = gpu.GPUS[card]
        index = ["--index-url", spec[3], "--extra-index-url", "https://pypi.org/simple"] if spec[3] else []
        pip = [str(py), "-m", "pip", "--disable-pip-version-check", "wheel", "--wheel-dir"]
        main = Path(td) / "main"
        subprocess.run([*pip, str(main), *index, *spec[2], "-r", str(req)], check=True)
        names = [wheel_name(w) for w in sorted(main.glob("*.whl"))]
        extra = Path(td) / "extra"
        subprocess.run([*pip, str(extra), "--no-deps", *removal.DIFFUSERS, *tunet_jobs.LIBS], check=True)
        for w in [*main.glob("*.whl"), *extra.glob("*.whl")]:
            shutil.move(str(w), PACK / w.name)
    (PACK / "requirements.txt").write_text("\n".join(f"{n}=={v}" for n, v in names) + "\n")
    (PACK / "pack.json").write_text(json.dumps({"gpu": card, "torch": spec[1]}))
    mb = sum(f.stat().st_size for f in PACK.iterdir()) >> 20
    print(f"ready: {PACK} ({len(names)} packages, {mb} MB)")


def wheel_name(w: Path) -> tuple[str, str]:
    n, v = w.name.split("-")[:2]
    return re.sub(r"[_.]+", "-", n), v


if __name__ == "__main__":
    programs()
    if len(sys.argv) > 2 and sys.argv[1] == "pack":
        pack(sys.argv[2])
