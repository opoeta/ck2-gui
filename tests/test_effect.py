"""The effect for Resolve and Nuke comes from inside the app: its state, and its installer in a stand-in folder.
Run: python tests/test_effect.py"""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ck2 import dcc_plugins as dp, jobs, tools  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    tools.data_dir = lambda: td / "data"
    dp.ofx_dir = lambda: td / "ofx"
    assert dp.state() == ""
    with zipfile.ZipFile(ROOT / "effect/prebuilt/CorridorKey2-ofx-windows.zip") as z:
        name, = z.namelist()
        z.extractall(td / "ofx")
    dp.package = lambda: ROOT / "effect/prebuilt/CorridorKey2-ofx-windows.zip"
    assert dp.state() == "current"
    (td / "ofx" / name).write_bytes(b"an older one")
    assert dp.state() == "outdated"
    (td / "ofx" / name).unlink()
    assert dp.state() == "outdated"  # half installed: offer to put it right
    (td / "data").mkdir()
    folder = dp.prepare()
    assert dp.prepare() == folder and (folder / "support/roto_daemon.py").is_file() and not (folder / "src").exists()
    if tools.IS_WIN:
        eng = td / "engine é"
        (eng / "venv/Scripts").mkdir(parents=True)
        (eng / "infer.py").touch()
        (eng / "venv/Scripts/python.exe").touch()
        root = td / "root"
        argv = [*dp.install_argv(str(eng), "ffmpeg"), "-Root", str(root)]
        r = subprocess.run(argv, cwd=folder, capture_output=True, text=True, errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        dp.ofx_dir = lambda: root / "CommonFiles/OFX/Plugins"
        assert dp.state() == "current"
        assert "engine é" in (root / "AppData/ck2-davinci-plugin/ofx.conf").read_text(encoding="utf-8")
        r = subprocess.run([*dp.uninstall_argv(), "-Root", str(root)], cwd=folder, capture_output=True)
        assert r.returncode == 0 and dp.state() == ""

# nothing comes from a moving version of somebody else's repository
for commit in (jobs.REPO_COMMIT, jobs.MLX_REPO_COMMIT):
    assert len(commit) == 40 and int(commit, 16)
for f in (ROOT / "ck2").glob("*.py"):
    assert "github.com/roosaramendis" not in f.read_text(encoding="utf-8"), f
print("ok")
