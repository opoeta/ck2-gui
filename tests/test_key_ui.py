"""The Key screen's new logic, without the engine, the card or a display: the viewer's ffmpeg arguments,
the slider, the test of one frame, and what goes back to the program that opened the window.
Nothing of the user's is touched: settings and logs go to a temporary folder. Run: python tests/test_key_ui.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import ck2.settings as S  # noqa: E402
from ck2 import jobs, raw, tools, ui  # noqa: E402
from ck2.preview import Info, curve, frame_args, parse_probe  # noqa: E402


def test_pure(td):
    v, info = td / "a.mp4", Info(24, 24.0, 1920, 1080)
    assert frame_args(v, info, 0) == ["-ss", "0.0000", "-i", str(v)]
    assert frame_args(v, info, 12) == ["-ss", f"{11.6 / 24:.4f}", "-i", str(v)]  # a little before frame 12
    assert frame_args(v, info, 24) is None and frame_args(v, info, -1) is None
    seq = Info(2, 24.0, frames=[td / "f0.exr", td / "f1.png"])
    assert frame_args(td, seq, 0) == ["-i", str(td / "f0.exr")]
    assert frame_args(td, seq, 1) == ["-i", str(td / "f1.png")] and frame_args(td, seq, 2) is None
    assert curve(True, seq) == [jobs.LINEAR_TO_SRGB] and curve(False, seq) == curve(True, info) == []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64,format=gbrpf32le", "-frames:v", "1",
                    "-vf", jobs.LINEAR_TO_SRGB, "-f", "null", "-"], check=True)  # the filter exists in this ffmpeg
    p = parse_probe(json.dumps({"streams": [{"avg_frame_rate": "24000/1001", "width": 1920, "height": 1080,
                                             "duration": "2.0"}]}).encode())
    assert (p.n, p.w, p.h) == (48, 1920, 1080) and abs(p.fps - 23.976) < 0.001, p
    assert parse_probe(b'{"streams": [{"nb_frames": "7", "r_frame_rate": "25/1", "width": 4, "height": 2}]}').n == 7
    assert parse_probe(b"") is None and parse_probe(b'{"streams": []}') is None and parse_probe(b"x") is None

    # What Resolve's helper says, for the window: one sentence, an unknown one as it came.
    assert raw.explain("") == raw.ERRORS[0] and "Preferences > System > General" in raw.ERRORS[0]
    assert raw.explain("Resolve can't read D:/x/A001.R3D") == "Resolve can't read this clip."
    assert raw.explain(raw.ERRORS[1] + " (codec)") == raw.ERRORS[1] and raw.explain("new failure") == "new failure"


def test_slider():
    s, seen = ui.Slider(0, 100, 95, scale=100), []
    s.valueChanged.connect(seen.append)
    assert s.value() == 95 and abs(s.field.value() - 0.95) < 1e-9 and not s.reset.isEnabled()
    s.field.setValue(0.5)  # typed
    assert s.value() == 50 and seen == [50] and s.reset.isEnabled()
    s.reset.click()
    assert s.value() == 95 and not s.reset.isEnabled()
    px = ui.Slider(-30, 30, 4, 0, suffix=" px")
    px.setValue(99)
    assert px.value() == 30 and px.field.text() == "30 px" and px.reset.isEnabled() and px.default == 0


def test_wrap():
    """A long text breaks into lines instead of widening its pane; a list shrinks and ends in …"""
    from PySide6.QtGui import QFontMetrics
    from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget
    fm, text = QFontMetrics(QApplication.font()), "Reuse the last matte as the next hint"
    w = ui.wrapped(text, fm, 120)
    assert "\n" in w and w.replace("\n", " ") == text and all(fm.horizontalAdvance(x) <= 120 for x in w.split("\n"))
    assert ui.wrapped("short", fm, 500) == "short"
    assert "\n" in ui.wrapped("切り抜き動画をリニアで出力", fm, 60)  # no spaces: breaks anywhere
    pane, box = QWidget(), QCheckBox(text)
    QVBoxLayout(pane).addWidget(box)
    ui.Wrap(box)
    assert pane.minimumSizeHint().width() < box.fontMetrics().horizontalAdvance(text)
    pane.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    pane.resize(170, 200)
    pane.show()
    QApplication.processEvents()
    assert "\n" in box.text() and box.text().replace("\n", " ") == text and box.sizeHint().width() <= box.width()
    pane.resize(600, 200)
    QApplication.processEvents()
    assert box.text() == text
    pane.close()
    c = ui.Combo()
    c.addItem("No hint – the model picks the subject by itself")
    assert c.minimumSizeHint().width() <= 96 < c.sizeHint().width()


def frames(folder: Path, n=3) -> Path:
    folder.mkdir()
    for i in range(n):
        im = QImage(8, 8, QImage.Format.Format_RGB32)
        im.fill(0xFF00B000 + i)
        assert im.save(str(folder / f"f{i:04d}.png"))
    return folder


def test_frame(td, K, s):
    """The test keys a copy of one frame in its own folder: the clip's state and outputs stay."""
    clip = frames(td / "clip")
    k = K.KeyTab(s)
    k.add_paths([clip])
    j = k.jobs[0]
    j.status = "done"
    real = jobs.job_out_dir(j, k.run_settings())
    assert str(td) in str(real) and not real.exists()
    ran = []
    k._can_run = lambda: True
    k.test_runner.run = ran.append
    key_cmd, jobs.key_cmd = jobs.key_cmd, lambda tj, ts, eng: (["engine", str(tj.input), str(tj.out_dir)], {})
    try:
        k.preview.count, k.preview.frame = 3, 1
        k.test_frame()
        t = k._test
        assert t and t["frame"] == 1 and ran == [[]], ran  # a sequence: the frame is copied, nothing for ffmpeg
        assert k.stop_btn.isEnabled() and not k.preview.test_btn.isEnabled() and not k.start_btn.isEnabled()
        k.test_frame()  # a second press while it runs does nothing
        k.start()
        assert k._test is t and len(ran) == 1 and not k._running
        tj, ts = t["tj"], t["ts"]
        assert tj.input == k._test_dir / j.name and tj.out_dir == k._test_dir / "out" and tj.kind == "frames"
        assert [f.read_bytes() for f in tj.input.iterdir()] == [(clip / "f0001.png").read_bytes()]
        assert ts.num_frames == -1 and ts.out_parent is None and {"alpha", "cutout"} <= set(ts.outputs)
        k._test_step(True)  # the frame is there: now the engine
        assert ran[1][0].argv == ["engine", str(tj.input), str(tj.out_dir)] and k._test is t
        (tj.out_dir / "clip_alpha.mp4").touch()
        (tj.out_dir / "clip_cutout.mov").touch()
        k._test_step(True)
        assert k._test is None and k._test_job is j and [x.at for x in k._test_srcs] == [1, 1]
        assert not k.stop_btn.isEnabled()
        assert j.status == "done" and not real.exists() and k.preview.mode == "wipe"
        # a failure says so, and still leaves the clip alone
        k.preview.count, k.preview.frame = 3, 2
        k.test_frame()
        k._test_step(False)
        assert k._test is None and j.status == "done" and not real.exists() and len(ran) == 3
    finally:
        jobs.key_cmd = key_cmd
        k.shutdown()
    assert not k._test_dir.exists()


def test_host(td, K, s):
    """Opened by a plugin: the queue isn't saved, and only a run that ended well sends itself."""
    clip, out = frames(td / "plate"), td / "host out"
    out.mkdir()
    s.set("key/queue", "kept")
    k = K.KeyTab(s, host=dict(name="Nuke", out=str(out), frames=2, outputs=["alpha", "fg"], format="exr",
                              fps=24.0, linear=True))
    k.add_paths([clip])
    j, sent = k.jobs[0], []
    assert j.out_dir == out and s.get("key/queue", "") == "kept" and not k.send_btn.isEnabled()
    rs = k.run_settings()
    assert (sorted(rs.outputs), rs.output_format, rs.num_frames) == (["alpha", "fg"], "exr", 2), rs
    k._send = lambda: sent.append(1)
    for status, stopped, want in (("done", False, 1), ("done", True, 0), ("failed", False, 0), ("cancelled", False, 0)):
        sent.clear()
        j.status, k._stop_all = status, stopped
        k._set_running(True)
        assert k.stop_btn.isEnabled() and not k.start_btn.isEnabled() and not k.send_btn.isEnabled()
        k._all_finished()
        assert len(sent) == want and not k.stop_btn.isEnabled(), (status, stopped, sent)
    del k._send  # "Send finished result": the answer lists what exists
    j.status, k._stop_all = "done", False
    frames(jobs.expected_outputs(j, rs)["alpha"], 1)
    k._actions()
    got = []
    k.sent.connect(lambda: got.append(1))
    assert k.send_btn.isEnabled()
    k.send_btn.click()
    answer = json.loads((out / "ck2_answer.json").read_text(encoding="utf-8"))
    assert list(answer) == ["alpha"] and Path(answer["alpha"]).is_dir() and got == [1], answer
    k.shutdown()
    assert s.get("key/queue", "") == "kept"


with tempfile.TemporaryDirectory() as td:
    td = Path(td).resolve()
    ini = QSettings.Format.IniFormat

    class Q(QSettings):  # not the registry / the user's own file
        def __init__(self, *a):
            super().__init__(str(td / "settings.ini"), ini)
    S.QSettings = Q
    tools.log_dir = lambda: td / "none"  # no such folder: the screens keep no log file open
    app = QApplication(sys.argv)
    import ck2.key_tab as K  # noqa: E402
    K.notify = lambda *a, **k: None
    s = S.AppSettings()
    s.temp_dir = td / "tmp"
    test_pure(td)
    test_slider()
    test_wrap()
    test_frame(td, K, s)
    test_host(td, K, s)
    del s  # QSettings writes its file when it goes: before the folder does
print("ok")
