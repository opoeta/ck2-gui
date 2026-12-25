"""The engine from any frame of the clip, and kept open between tests; without the engine or the card.
Run: python tests/test_range.py"""
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer  # noqa: E402

from ck2 import empty_hints, jobs  # noqa: E402
from ck2.procs import Cmd, KeptEngine  # noqa: E402


class Hints:  # as in corridorkey/video_io.py
    def __init__(self, path, meta):
        self.paths = list(range(10))
        if len(self.paths) < meta["num_frames"]:
            raise RuntimeError("only 10 hint frames")


def engine_module():
    clip = list(range(10))
    count = lambda n: min(n, 10) if n > 0 else 10  # noqa: E731
    return types.SimpleNamespace(
        probe_video_meta=lambda path, *, num_frames: {"start_frame": 0, "num_frames": count(num_frames)},
        probe_frame_dir_meta=lambda path, *, num_frames: {"start_frame": 0, "frame_paths": clip[:count(num_frames)],
                                                          "num_frames": count(num_frames)},
        SequentialHintFrameDirWindowReader=Hints)


def test_first():
    m = engine_module()
    empty_hints.patch_video_io(m, 3)
    assert m.probe_video_meta("x", num_frames=4) == {"start_frame": 3, "num_frames": 4}
    assert m.probe_video_meta("x", num_frames=99)["num_frames"] == m.probe_video_meta("x", num_frames=-1)["num_frames"] == 7
    d = m.probe_frame_dir_meta("x", num_frames=4)
    assert d["frame_paths"] == [3, 4, 5, 6] and d["num_frames"] == 4 and d["start_frame"] == 3
    assert m.SequentialHintFrameDirWindowReader("x", d).paths[:4] == [3, 4, 5, 6]
    m = engine_module()
    empty_hints.patch_video_io(m, 10)
    try:
        m.probe_video_meta("x", num_frames=1)
    except RuntimeError:
        return
    raise AssertionError("no such frame")


def test_progress():
    """With little GPU memory the frames are written after all windows, and the bar goes on through them."""
    p = jobs.Progress()
    assert p.feed("Hann stage1: chunk=24, stride=12") is None
    assert p.feed("window 1/1 [0:9]") == (0, 0) and p.feed("window 3/4 [0:9]") == (2, 4)
    assert p.feed("[ck2] frame 40") is None  # written along with the windows
    p.feed("    frozen VFM prepass: T=855, grid=120x72, chunk=1")
    seen = [p.feed(x) for x in ("window 1/71 [0:24]", "window 71/71 [831:855]", "[ck2] frame 4", "[ck2] frame 855")]
    assert seen == [(12, 1710), (855, 1710), (859, 1710), (1710, 1710)], seen

    class Writer:
        def write_many(self, frames):
            pass
    said, print_ = [], print
    import builtins
    import time
    clock, time.monotonic = time.monotonic, iter(range(0, 99, 3)).__next__
    builtins.print = lambda *a, **k: said.append(a[0])
    try:
        empty_hints.patch_writers(types.SimpleNamespace(ThreadedVideoWriter=Writer))
        w = Writer()
        w.write_many([0] * 4), w.write_many([0] * 3)
    finally:
        builtins.print, time.monotonic = print_, clock
    assert said == ["[ck2] frame 4", "[ck2] frame 7"], said


def test_kept(td):
    """One model for all tests; another environment, or an error, starts another process."""
    eng = td / "engine"
    eng.mkdir()
    (eng / "torch.py").write_text("class cuda:\n    empty_cache = staticmethod(lambda: None)\n", encoding="utf-8")
    (eng / "infer.py").write_text(
        "import sys\nclass Model:\n    def cpu(self): print('gpu free')\n"
        "def load_model():\n    print('loading')\n    return Model()\n"
        "def main():\n    load_model()\n    print('args', sys.argv[1:])\n    if 'bad' in sys.argv: raise SystemExit('broken')\n",
        encoding="utf-8")
    k, said, ended = KeptEngine(), [], []
    k.output.connect(said.append)
    k.finished.connect(ended.append)

    def run(*args, **env):
        said.clear()
        k.run([Cmd([sys.executable, "infer.py", *args], eng, {**jobs.engine_hook(True, td / "hook"), "HOME": str(td),
                                                               "USERPROFILE": str(td), **env})])
        assert k.running
        loop = QEventLoop()
        k.finished.connect(loop.quit)
        QTimer.singleShot(20000, loop.quit)
        loop.exec()
        assert not k.running
        return "".join(said), ended.pop()

    text, ok = run("--a", "é 1")
    assert ok and "loading" in text and "é 1" in text and "gpu free" in text, text
    pid = k._proc.processId()
    text, ok = run("--b")
    assert ok and "loading" not in text and "--b" in text and k._proc.processId() == pid, text
    text, ok = run("--b", CK2_EMPTY_HINTS="1")
    assert ok and "loading" in text and k._proc.processId() != pid, text
    text, ok = run("bad", CK2_EMPTY_HINTS="1")
    assert not ok and "broken" in text and k._proc is None, text
    text, ok = run("--c", CK2_EMPTY_HINTS="1")
    assert ok and "loading" in text, text
    p = k._proc
    k.close()
    assert not k.running and p.waitForFinished(10000)  # ends by itself


app = QCoreApplication([])
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    test_first()
    test_progress()
    test_kept(Path(td).resolve())
print("ok")
