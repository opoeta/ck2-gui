"""The Key screen's new logic, without the engine, the card or a display: the viewer's ffmpeg arguments,
the slider, the test of one frame, and what goes back to the program that opened the window.
Nothing of the user's is touched: settings and logs go to a temporary folder. Run: python tests/test_key_ui.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QMouseEvent  # noqa: E402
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

    env = jobs.engine_hook(False, td / "hook")  # what the engine starts with
    compile((td / "hook" / "sitecustomize.py").read_text(encoding="utf-8"), "hook", "exec")
    assert env["CK2_NO_SHARED_VRAM"] == "1" and env["PYTHONPATH"].startswith(str(td / "hook"))
    assert "CK2_NO_SHARED_VRAM" not in jobs.engine_hook(True, td / "hook")
    from ck2.train_tab import Rate
    assert all(abs(Rate.rate(Rate.steps(x)) / x - 1) < .06 for x in (1e-5, 3e-5, 1e-4, 2e-4, 5e-4))
    r = subprocess.run([sys.executable, str(ROOT / "ck2_gui.py"), "--version"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip()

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

    # The gestures every slider has: keys, wheel, drag, double click, and what can be typed.
    from PySide6.QtCore import QLocale
    from PySide6.QtTest import QTest
    mod, key = Qt.KeyboardModifier, Qt.Key
    s.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    s.resize(300, 30)
    s.show()
    s.activateWindow()
    s.bar.setFocus()
    s.setValue(50)
    for k, m, want in ((key.Key_Right, mod.NoModifier, 51), (key.Key_Right, mod.ShiftModifier, 61),
                       (key.Key_Left, mod.ControlModifier, 60.9), (key.Key_PageDown, mod.NoModifier, 50.9),
                       (key.Key_End, mod.NoModifier, 100), (key.Key_Delete, mod.NoModifier, 95)):
        QTest.keyClick(s.bar, k, m)
        assert s.value() == want, (k, m, s.value(), want)
    for typed, want in (("0,35", 35), ("0.355", 35.5), ("0.5", 50)):
        for loc in ("pt_BR", "en_US"):
            s.field.setLocale(QLocale(loc))
            s.setValue(10)
            s.field.setFocus()
            s.field.selectAll()
            QTest.keyClicks(s.field, typed)
            QTest.keyClick(s.field, key.Key_Return)
            assert s.value() == want, (typed, loc, s.value())
    assert s.text() == "0.50"
    QTest.keyClick(s.field, key.Key_Up, mod.ControlModifier)
    assert s.value() == 50.1 and s.text() == "0.501"
    s.field.selectAll()
    QTest.keyClicks(s.field, "0.7")
    QTest.keyClick(s.field, key.Key_Escape)
    QTest.keyClick(s.field, key.Key_Return)
    assert s.value() == 50.1
    left, mid = Qt.MouseButton.LeftButton, s.bar.rect().center()
    s.setValue(10)
    QTest.mouseClick(s.bar, left, pos=mid)
    assert 45 < s.value() < 55 and s.value() % 1 == 0, s.value()
    at = s.value()
    QTest.mousePress(s.bar, left, mod.ControlModifier, mid)
    moved = QMouseEvent(QEvent.Type.MouseMove, QPointF(mid.x() + 20, mid.y()), s.bar.mapToGlobal(QPointF(mid.x() + 20, mid.y())),
                        Qt.MouseButton.NoButton, left, mod.ControlModifier)
    QApplication.sendEvent(s.bar, moved)
    assert 0 < s.value() - at < 3, (at, s.value())  # 20 px would be about 15 steps
    QTest.mouseRelease(s.bar, left, mod.NoModifier, mid)
    QTest.mouseDClick(s.bar, left, pos=mid)
    assert s.value() == 95
    s.close()


def turn(w, by=-120):
    """One notch of the wheel over the widget."""
    from PySide6.QtTest import QTest
    QTest.wheelEvent(w.window().windowHandle(), QPointF(w.mapTo(w.window(), w.rect().center())), QPoint(0, by))
    QApplication.processEvents()


def test_wheel():
    """Over a control without the focus the wheel scrolls the pane; with the focus it changes the control."""
    from PySide6.QtWidgets import QScrollArea, QSpinBox, QVBoxLayout, QWidget
    ui.apply_theme(QApplication.instance())
    page, area = QWidget(), QScrollArea()
    sl, combo, spin = ui.Slider(0, 100, 50, scale=100), ui.Combo(), QSpinBox()
    combo.addItems(["a", "b", "c"])
    combo.setCurrentIndex(1)
    spin.setValue(5)
    lay = QVBoxLayout(page)
    for w in (sl, combo, spin):
        lay.addWidget(w)
    lay.addStretch()
    page.setFixedHeight(2000)
    area.setWidget(page)
    area.resize(300, 300)
    area.show()
    area.activateWindow()
    area.setFocus()
    now = lambda: (sl.value(), combo.currentIndex(), spin.value())  # noqa: E731
    for w in (sl.bar, sl.field, combo, spin, spin.lineEdit()):
        area.verticalScrollBar().setValue(0)
        turn(w)
        assert now() == (50, 1, 5) and area.verticalScrollBar().value() > 0, (w, now())
        assert not w.focusPolicy() & Qt.FocusPolicy.WheelFocus & ~Qt.FocusPolicy.StrongFocus
    for w in (sl.bar, combo, spin):
        area.verticalScrollBar().setValue(0)
        w.setFocus()
        turn(w)
    assert now() == (49, 2, 4), now()
    area.close()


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
    folder.mkdir(parents=True)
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
    k.test_runner.run = k.kept.run = ran.append  # the frame, then the open engine
    key_cmd, jobs.key_cmd = jobs.key_cmd, lambda tj, ts, eng: (["engine", str(tj.input), str(tj.out_dir)], {})
    try:
        k.preview.count, k.preview.frame = 3, 1
        k.test_frame()
        t = k._test
        assert t and t["frames"] == (1,) and ran == [[]], ran  # a sequence: the frame is copied, nothing for ffmpeg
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
        assert k._test is None and k._test_job is j and [x.at for x in k._test_srcs] == [(1,), (1,)]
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


def test_span(td, K, s):
    """I and O: the clip's own range, what the engine is told, and where its files begin in the viewer."""
    s.set("key/queue", "[]")
    k = K.KeyTab(s)
    k.add_paths([frames(td / "ranged", 10)])
    j = k.jobs[0]
    k.preview.count, rs = 10, k.run_settings()
    whole = jobs.recipe(j, rs)
    k.preview.frame = 3
    k._span_end(False)
    k.preview.frame = 6
    k._span_end(True)
    assert j.span == [3, 6] and k.span.value() == (3, 6) and k.preview.spans == [[3, 6]] and k.whole.isEnabled()
    assert "4–7" in k.clip_meta(j, 10) and k._marks(j) == [3, 4, 6]
    argv, env = jobs.key_cmd(j, rs, td)
    assert argv[argv.index("--num_frames") + 1] == "4" and env["CK2_FIRST_FRAME"] == "3"
    k._save_queue()
    assert json.loads(s.get("key/queue_span")) == {str(j.input): [3, 6]}
    j.status, j.made = "done", jobs.recipe(j, rs)
    out = jobs.job_out_dir(j, rs)
    out.mkdir(parents=True)
    for x in ("alpha", "fg"):
        (out / f"{j.name}_{x}.mp4").write_bytes(b"engine")
    k._disks.clear()
    k._update_preview(j)
    pane = k.preview
    assert [(x.kind, x.first) for x in pane.sources()] == [("input", 0), ("alpha", 3), ("fg", 3), ("cutout", 3), ("alpha", 3)]
    assert not k._outdated(j) and k.clip_state(j)[0] == "ok"
    pane.count, pane.frame = 10, 5
    pane.resize(1300, 700)
    pane._fit_bar()
    # a button shows the adjusted picture where there is one, and frame 5 of the clip is frame 2 of the file
    assert pane.show_kind("alpha") and pane.current().fine and pane._slots()[1][1] == 2
    assert pane.show_kind("fg") and pane.views.current() == "fg" and pane.combo.isHidden() and not pane.show_kind("hint")
    pane.resize(480, 700)  # too narrow for the names: the list
    pane._fit_bar()
    assert pane.views.isHidden() and not pane.combo.isHidden() and pane.combo.currentText().endswith("Foreground")
    k._set_spans([[0, 9]])
    assert j.span is None and jobs.recipe(j, rs) == whole and k._outdated(j)
    assert jobs.keyed(j, rs) == (3, 4)  # the files are still of the range
    k.preview.frame = 8
    k._span_end(False)
    k.preview.frame = 2
    k._span_end(True)
    assert j.spans == [[0, 2], [8, 9]]  # O outside, with none before it: from the start
    for at, last in ((8, True), (4, False), (5, True)):  # I between two starts another one, up to the next
        k.preview.goto(at)
        k._span_end(last)
    assert j.spans == [[0, 2], [4, 5], [8, 8]] and k.preview.spans == j.spans
    assert k.span.value() == (4, 5) and "3" in k.span_note.text() and k.preview.drop_btn.isEnabled()
    assert k._marks(j) == [0, 2, 5] and "6" in k.clip_meta(j, 10)
    strip = k.preview.strip
    strip.resize(1020, 54)  # 100 px a frame
    assert strip._edge_at(412) == (1, False) and strip._edge_at(607) == (1, True) and strip._edge_at(450) is None
    k._span_drag(1, True, 9)
    assert j.spans[1] == [4, 7]  # as far as the next one
    k._span_drag(1, True, 5)
    k._save_queue()
    again = K.KeyTab(s)
    assert again.jobs[0].spans == [[0, 2], [4, 5], [8, 8]]
    again.shutdown()
    j.made = jobs.recipe(j, rs)
    assert jobs.keyed_parts(j) == [[0, 2], [4, 5], [8, 8]] and jobs.keyed(j, rs) == (0, 9)
    assert k._measured_n(j) == 6
    # between two ranges the viewer says why there is no picture, and a run ends on a frame that was keyed
    j.status, pane.count = "done", 10
    k._disks.clear()
    pane.frame = 3
    k._update_preview(j)
    assert all(bool(x.parts) == (x.kind != "input") for x in pane.sources())
    assert pane.show_kind("cutout") and "between two ranges" in pane.msg[1] and pane.img[1] is None
    k._show_result(j)
    assert pane.frame == 4
    k.preview.goto(4)
    k.preview.span_drop.emit()
    assert j.spans == [[0, 2], [8, 8]] and not k.preview.drop_btn.isEnabled()
    k._set_range(1, 9)  # over another one: they become one
    assert j.spans == [[1, 9]], j.spans
    k._running = True
    k._span_end(True)
    k._running = False
    assert j.spans == [[1, 9]]
    k.whole.click()
    assert j.spans is None
    k.shutdown()


def test_screen(td, K, s):
    """The hint from the screen's colour: only a green or blue point counts, and the clip gets the file."""
    s.set("key/queue", "[]")
    k = K.KeyTab(s)
    k.add_paths([frames(td / "greenish", 3)])
    j, asked, ran = k.jobs[0], [], []
    k._can_run, k.refiner.ask, k.hinter.run = lambda: True, lambda *a: asked.append(a[2]), ran.append
    k.preview.count = 3
    k._screen_open()
    p = k.screen_panel
    assert k.preview.picking and not p.isHidden() and not p.make.isEnabled()
    k.preview.color_picked.emit([.5, .5, .5])
    assert p.color is None and not p.make.isEnabled()
    k.preview.color_picked.emit([.1, .7, .1])
    assert p.make.isEnabled() and k.preview.current().kind == "hint" and k.preview.mode == "side"
    assert asked[-1]["view"] == "screen" and asked[-1]["color"] == [.1, .7, .1] and asked[-1]["strength"] == 1.3
    p.strength.setValue(200)
    assert asked[-1]["strength"] == 2 and len([x for x in k.preview.sources() if x.kind == "hint"]) == 1
    p.make.click()
    job = json.loads(Path(ran[0][0].argv[-1]).read_text(encoding="utf-8"))
    assert job["path"] == str(j.input) and job["strength"] == 2
    Path(job["out"]).touch()
    k._hint_made(True)
    assert (j.hint_mode, str(j.hint_path)) == ("video", job["out"]) and p.isHidden() and not k.preview.picking
    assert k.preview.current().kind == "hint" and not k.preview.current().fine
    k.shutdown()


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
    k._send, k._check_next, checks = lambda: sent.append(1), lambda: checks.append(1), []
    for status, stopped, want in (("done", False, 1), ("done", True, 0), ("failed", False, 0), ("cancelled", False, 0)):
        sent.clear()
        checks.clear()
        j.status, k._stop_all = status, stopped
        k._set_running(True)
        assert k.stop_btn.isEnabled() and not k.start_btn.isEnabled() and not k.send_btn.isEnabled()
        k._all_finished()
        assert len(sent) == want and not k.stop_btn.isEnabled(), (status, stopped, sent)
        assert len(checks) == 1 - want  # what goes back doesn't wait for the frames to check
    sent.clear()
    j.status, j.empty, k._stop_all = "done", True, False
    k._set_running(True)
    k._all_finished()
    assert not sent and not k.mark_btn.isHidden() and k.clip_state(j)[0] == "warn"  # black from start to end: not sent by itself
    j.empty = False
    note = lambda: json.loads((out / "ck2_progress.json").read_text(encoding="utf-8"))
    k._set_running(True)
    k._phase = 'clip'
    for line, want in (("window 1/1", (0, 0)), ("window 1/4", (0, 4)), ("window 3/4", (2, 4))):
        k._parse_line(line)
        k._tell_host()
        assert (note()["done"], note()["total"]) == want and note()["since"], (line, note())
    k._set_running(False)
    k._tell_host()
    assert note() == {}
    # adjusted, but the adjusted files aren't there: they are written first, and the end of that sends
    j.refine, k._stop_all, applied = {"grow": -1.0}, False, []
    out_a, out_f = (jobs.expected_outputs(j, rs)[x] for x in ("alpha", "fg"))
    frames(out_a, 1)
    frames(out_f, 1)
    k._disks.clear()
    del k._send
    j.status, j.made = "done", jobs.recipe(j, rs)
    k._apply = applied.append
    k._send()
    assert applied == [[j]] and not (out / "ck2_answer.json").exists()
    del k._apply
    files = jobs.refined_outputs(out, j.name, True, k._refine_keys())
    assert sorted(files) == ["alpha", "cutout", "fg"]  # Nuke joins the matte and the foreground by itself
    for f in files.values():
        f.mkdir()
    jobs.refine_record(out, j.name).write_text(json.dumps(
        {"settings": j.refine, "engine": [jobs.stamp(out_a), jobs.stamp(out_f)]}), encoding="utf-8")
    k._disks.clear()
    for deliver in (True, False):
        k.deliver.setChecked(deliver)
        k._send()
        answer = json.loads((out / "ck2_answer.json").read_text(encoding="utf-8"))
        assert answer["alpha"] == str(files["alpha"] if deliver else out_a), answer
    (out / "ck2_answer.json").unlink()
    for f in (*files.values(), out_f):
        shutil.rmtree(f)
    shutil.rmtree(out_a)
    jobs.refine_record(out, j.name).unlink()
    j.refine = {}
    k._disks.clear()
    # "Send finished result": the answer lists what exists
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


def test_outdated(td, K, s):
    """Another hint setting after the key: the row, the status and the button say so, also after a restart."""
    k = K.KeyTab(s)
    k.hint_q.setValue(95)
    k.add_paths([frames(td / "old")])
    j = k.jobs[-1]
    j.hint_mode, j.hint_path = "first", td / "hint.png"
    k._cur, k._cur_settings, k._run_list = j, k.run_settings(), []
    j.status = "running"
    k._on_job_finished(True)
    out = jobs.job_out_dir(j, k.run_settings())
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{j.name}_alpha.mp4").touch()  # keyed is what has its files there
    row = k.jobs.index(j)
    assert k.clip_state(j) == ("ok", "Keyed") and k.start_btn.text() == "Key again", (k.clip_state(j), k.start_btn.text())
    k.hint_q.setValue(90.5)
    assert k.clip_state(j) == ("warn", "Settings changed") and k.start_btn.text() == "Key all clips"
    assert "Settings changed" in k.list.item(row).text() and "Settings changed" in k.status.text()
    k.low_vram.toggle()  # doesn't change the picture
    k.hint_q.setValue(95)
    assert k.clip_state(j)[0] == "ok"
    k.fine.sliders["despill"].setValue(80)  # the fine adjust never asks for a new key
    assert k.clip_state(j)[0] == "ok" and "0.500" in " ".join(jobs.build_args(j, k.run_settings(), td))
    k.hint_q.setValue(80)
    k._save_queue()
    k.save_settings()
    k.shutdown()
    k = K.KeyTab(s)
    assert k.clip_state(k.jobs[row])[0] == "warn" and k.jobs[row].refine == {"despill": 0.8}
    # keyed by an earlier version, when the despill was the engine's: it is a fine adjust now
    j = k.jobs[row]
    k.hint_q.setValue(95)
    j.refine = {}
    j.made[j.made.index("--despill_strength") + 1] = "0.700"
    j.made.remove("fg")
    k.save_settings()
    k._save_queue()
    k.shutdown()
    k = K.KeyTab(s)
    assert k.clip_state(k.jobs[row])[0] == "ok" and k.jobs[row].refine == {"despill": 0.7}
    empty(k)
    k.save_settings()
    k.shutdown()


def test_folders(td, K, s):
    """Two clips with one name, a result that is gone, a sequence with holes, a temp folder that is the user's."""
    f = lambda *n: [Path(f"a.{i:04d}.exr") for i in n]  # noqa: E731
    assert jobs.missing_frames(f(1, 2, 3)) == (0, "") and jobs.missing_frames(f(1, 3, 5)) == (0, "")
    assert jobs.missing_frames(f(1, 2, 5, 6, 8)) == (3, "3–4, 7") and jobs.missing_frames(f(4)) == (0, "")
    assert jobs.missing_frames([Path("a.exr"), Path("b.exr")]) == (0, "")

    k = K.KeyTab(s)
    row = len(k.jobs)
    k._set_out_parent(str(td / "saida"), True)
    k.add_paths([frames(td / "cena1" / "shot")])
    k.add_paths([frames(td / "cena2" / "shot")])
    a, b = k.jobs[row:]
    where = lambda j: jobs.job_out_dir(j, k.run_settings())  # noqa: E731
    assert where(a).name == "out_shot" and where(b).name == "out_shot_2", (where(a), where(b))
    k.list.setCurrentRow(row)
    where(b).mkdir(parents=True)
    (where(b) / "shot_alpha.mp4").touch()
    a.status = b.status = "done"
    a.made = b.made = jobs.build_args(b, k.run_settings(), td)
    k._save_queue()
    k.save_settings()
    k.shutdown()
    k = K.KeyTab(s)
    a, b = k.jobs[row:]
    assert (a.status, b.status) == ("queued", "done") and where(b).name == "out_shot_2"  # a's files are not there
    k._set_out_parent(str(td / "outra"), True)
    k._out_picked()
    assert b.status == "queued"
    k._set_out_parent(str(td / "saida"), True)
    k._out_picked()
    assert b.status == "done"
    clip = td / "some.mp4"
    clip.touch()
    gone = jobs.Job(clip, clip, "video")
    clip.unlink()
    assert gone.name == "some"
    k._set_out_parent("", False)
    k._out_picked()
    empty(k)
    k.save_settings()
    k.shutdown()

    old, mine = s.temp_dir, td / "documentos"
    s.temp_dir = mine
    assert s.temp_dir == mine / "corridorkey-tmp"
    s.temp_dir = s.temp_dir
    assert s.temp_dir == mine / "corridorkey-tmp"
    s.temp_dir = old


def empty(k):
    k.list.clear()
    k.jobs.clear()
    k.jobs_changed.emit()


def test_fine(td, K, s):
    """Fine adjust: each clip keeps its own, undo, presets, copy and paste, and what is still to be applied."""
    from PySide6.QtTest import QTest
    k = K.KeyTab(s)
    k.show()
    clips = [td / "one.mp4", td / "two.mp4"]
    for c in clips:
        c.write_bytes(b"x")
    k.add_paths(clips)
    a, b = k.jobs[-2:]
    rows = [k.jobs.index(a), k.jobs.index(b)]
    asked = []
    k.refiner.ask = lambda python, slot, cmd, cb: asked.append((cmd, cb))
    rs = k.run_settings()
    assert {"alpha", "fg"} <= set(rs.outputs) and rs.despill == 0.5  # what the fine adjust works on
    for j in (a, b):
        out = jobs.job_out_dir(j, rs)
        out.mkdir(parents=True)
        for x in ("alpha", "fg"):
            (out / f"{j.name}_{x}.mp4").write_bytes(b"engine")
        j.status, j.made = "done", jobs.recipe(j, rs)
    k.list.setCurrentRow(rows[0])
    k._select_job(rows[0])
    P, sl = k.fine, k.fine.sliders
    assert P.settings() == {} and not k._to_apply()
    k.tabs.setCurrentIndex(1)
    assert k.preview.current().label == "Adjusted: Cutout" and not k.preview.before_btn.isEnabled()
    assert k.preview.combo.currentText() == "Cutout" and not k.preview.pair()  # nothing is adjusted: it isn't called so
    a.empty = True  # nothing came out: the next step is marking, not the same key again
    k._idle_status()
    assert k.mark_btn.objectName() == "primary" and not k.start_btn.objectName()
    a.empty = False
    k._idle_status()
    assert k.start_btn.objectName() == "primary" and k.mark_btn.isHidden()

    # one drag is one step of undo; small pictures while it moves, the whole size after it
    asked.clear()
    for v in (-2, -4, -6):
        sl["grow"].setValue(v)
        k.fine._moved()
    k.preview.count = 3
    k.preview.adjusted()
    assert asked[-1][0]["max"] == 960 and asked[-1][0]["settings"] == {"grow": -0.6}
    P._settle(True)
    assert asked[-1][0]["max"] == 0 and a.refine == {"grow": -0.6}
    assert [x.name for x in k._to_apply()] == ["one"] and k.start_btn.text() == "Apply to clip"
    assert k.preview.combo.currentText() == "Adjusted: Cutout" and k.preview.pair() and k.preview.before_btn.isEnabled()
    assert "not applied yet" in k.status.text() and "with fine adjust" in k.clip_meta(a, 3)
    sl["despill"].setValue(70)
    P._settle(True)
    P.undo()
    assert a.refine == {"grow": -0.6}
    P.undo()
    assert a.refine == {} and not k._to_apply()
    P.undo(redo=True)
    P.undo(redo=True)
    assert a.refine == {"grow": -0.6, "despill": 0.7}

    # "Before", held: the engine's picture, and the adjusted one again
    asked.clear()
    QTest.keyPress(k, Qt.Key.Key_Backslash)
    assert k.preview.before and asked[-1][0]["settings"] == {}
    QTest.keyRelease(k, Qt.Key.Key_Backslash)
    assert not k.preview.before and asked[-1][0]["settings"] == a.refine
    k.activateWindow()
    k.preview.canvas.setFocus()
    QApplication.processEvents()
    QTest.keyPress(k, Qt.Key.Key_Backslash)
    assert k.preview.before
    k.list.setFocus()  # the key is let go somewhere else: another window, a dialog
    assert not k.preview.before

    # the other clip has its own; copy and paste; undo of a paste
    k._copy_fine()
    k.list.setCurrentRow(rows[1])
    assert P.settings() == b.refine == {}
    sl["edge"].setValue(50)
    P._settle(True)
    assert b.refine == {"edge": 0.5} and a.refine == {"grow": -0.6, "despill": 0.7}
    k._paste_fine()
    assert b.refine == a.refine and b.refine is not a.refine
    P.undo()
    assert b.refine == {"edge": 0.5}

    # another clip a moment after a change: each keeps what is its own
    sl["soften"].setValue(20)
    assert P.moving
    k.list.setCurrentRow(rows[0])
    assert b.refine == {"edge": 0.5, "soften": 2.0} and P.settings() == a.refine == {"grow": -0.6, "despill": 0.7}
    k.list.setCurrentRow(rows[1])
    P.undo()
    assert b.refine == {"edge": 0.5}

    # presets
    P.save_preset("Hair")
    assert P.preset.currentText() == "Hair"
    P.put({})
    assert P.preset.currentText() == "Default" and not P.restore_all.isEnabled()
    P._preset_picked(P.preset.findText("Hair"))
    assert b.refine == {"edge": 0.5}
    sl["gamma"].setValue(110)
    assert P.preset.currentIndex() == -1 and "Hair" in P.preset.placeholderText()
    P._settle(True)
    from ck2 import fine
    assert fine.load_presets() == {"Hair": {"edge": 0.5}}
    gone, old_ask = P.preset.findData("-"), fine.ask
    can = lambda: P.preset.model().item(P.preset.findData("-")).isEnabled()  # noqa: E731
    P.save_preset("Other")
    assert can()
    fine.ask = lambda *x: False
    P._preset_picked(P.preset.findData("-"))
    assert "Other" in fine.load_presets()
    fine.ask = lambda *x: True
    P._preset_picked(P.preset.findData("-"))
    fine.ask = old_ask
    assert list(fine.load_presets()) == ["Hair"] and b.refine == {"edge": 0.5, "gamma": 1.1} and P.preset.findText("Other") < 0
    P.put({})
    assert not can() and gone > 0  # "Default" isn't the user's to delete
    P.put({"edge": 0.5, "gamma": 1.1})

    # applied: the files, and the record of what made them; another value and it is old again
    ran = []
    k.runner.run = ran.append
    k.start()
    assert k._running and "apply" in ran[0][0].argv and "infer.py" not in " ".join(ran[0][0].argv)
    job = json.loads(Path(ran[0][0].argv[-1]).read_text(encoding="utf-8"))
    assert all("_refined" in Path(f).name for f in job["outputs"].values()) and job["settings"] == b.refine
    for f in job["outputs"].values():
        Path(f).write_bytes(b"new")
    Path(job["record"]).write_text(json.dumps(job["note"]), encoding="utf-8")
    k._on_job_finished(True)
    assert not k._running and not k._to_apply() and "applied" in k.status.text(), k.status.text()
    assert all((jobs.job_out_dir(b, rs) / f"two_{x}.mp4").read_bytes() == b"engine" for x in ("alpha", "fg"))
    assert next(x for x in k.preview.sources() if x.label == "Adjusted: Cutout").done == Path(job["outputs"]["cutout"])
    sl["gamma"].setValue(120)
    P._settle(True)
    assert k._to_apply() == [b]
    k._save_queue()
    k.shutdown()
    k = K.KeyTab(s)
    assert [x.refine for x in k.jobs[-2:]] == [a.refine, b.refine]  # after a restart too
    empty(k)
    k.shutdown()


def test_check(td, K, s):
    """Frames to check: after the key and apart from it, another sensitivity without reading again, seen, a new key."""
    from PySide6.QtTest import QTest
    k = K.KeyTab(s)
    k.show()
    clip = td / "check.mp4"
    clip.write_bytes(b"x")
    k.add_paths([clip])
    j, rs, ran = k.jobs[-1], k.run_settings(), []
    k.list.setCurrentRow(k.jobs.index(j))
    k.refiner.ask = lambda *x: None
    k.checker.run = ran.append
    k.tabs.setCurrentIndex(1)
    P, V = k.fine, k.preview
    assert not P.check_note.isHidden() and P.check_btn.isHidden() and P.level_row.isHidden()
    out = jobs.job_out_dir(j, rs)
    out.mkdir(parents=True, exist_ok=True)
    for x in ("alpha", "fg"):
        (out / f"check_{x}.mp4").write_bytes(b"engine")
    # it starts by itself once the run is over, not before
    k._cur, k._cur_settings, k._run_list, j.status = j, rs, [], "running"
    k._run_list, proof = [], []
    k.prover.run = proof.append
    k._on_job_finished(True)
    assert proof[0][0].argv[-2:] == ["empty", str(out / "check_alpha.mp4")] and not ran
    k._job_ended(True)
    assert not k._running and len(ran) == 1 and "check.py" in ran[0][0].argv[1] and P.check_btn.text() == "Stop checking"
    job = json.loads(Path(ran[0][0].argv[-1]).read_text(encoding="utf-8"))
    assert Path(job["alpha"]).name == "check_alpha.mp4" and Path(job["out"]) == out / "check.check.json"
    k._check_output("check 12/60\ncheck 13/60\n")
    assert "13/60" in P.check_note.text()
    # stopped by the user; asked for again
    k._check_asked()
    assert k._check is None and not k._check_todo and P.check_btn.text() == "Check this clip"
    k._check_asked()
    assert len(ran) == 2
    # a new key goes first, and the check comes after it
    k._hold_check()
    assert k._check is None and k._check_todo == [j]
    k._check_next()
    assert len(ran) == 3
    scores = [[0, 0, 0, 0] for _ in range(60)]
    scores[10], scores[20], scores[21], scores[50] = [-1.84, 0, 0, 0], [0, 0, 640, 0], [0, 0, 410, 0], [0, 1.4, 0, 0]
    Path(job["out"]).write_text(json.dumps(dict(stamp=job["stamp"], count=60, scale=1, scores=scores, typical=[0] * 4,
                                                cuts=[40], boxes={"20": [.4, .4, .1, .1]})), encoding="utf-8")
    k._checked(True)
    V.count = 60
    rows = lambda: [P.check_list.item(r).text() for r in range(P.check_list.count())]  # noqa: E731
    assert rows() == ["11, Area, shrank 1.8 %", "21, Holes, 640 px²", "22, Holes, 410 px²"], rows()
    assert "3 of 60" in k.status.text() and V.cuts == [40] and not V.check_nav.isHidden() and V.test_btn.isHidden()
    assert "Frames to check in check: 3 of 60" in k.log.toPlainText()
    P.level.buttons["high"].click()
    assert len(rows()) == 4 and s.get("key/check_level", "") == "high" and len(ran) == 3
    P.level.buttons["medium"].click()
    # N, Shift+N, X
    V.goto(0)
    k.activateWindow()
    V.canvas.setFocus()
    QTest.keyClick(V.canvas, Qt.Key.Key_N)
    assert V.frame == 10 and P.check_list.currentRow() == 0 and V.check_txt.text() == "Check 1 of 3"
    QTest.keyClick(V.canvas, Qt.Key.Key_X)
    assert "seen" in rows()[0] and "(seen: 1)" in k.status.text() and V.checks[0].seen
    QTest.keyClick(V.canvas, Qt.Key.Key_N)
    QTest.keyClick(V.canvas, Qt.Key.Key_N)
    assert V.frame == 21
    QTest.keyClick(V.canvas, Qt.Key.Key_N)
    assert V.frame == 20  # around the end, without the one that was seen
    QTest.keyClick(V.canvas, Qt.Key.Key_N, Qt.KeyboardModifier.ShiftModifier)
    assert V.frame == 21
    P.check_list.setCurrentRow(1)
    assert V.frame == 20 and V.check_here().box
    QTest.keyClick(P.check_list, Qt.Key.Key_X)  # with the focus in the list too
    assert V.checks[1].seen
    # V, held: the neighbours in turns; let go: the frame it was
    QTest.keyPress(V.canvas, Qt.Key.Key_V)
    assert V.frame == 19
    V._show_near()
    V._show_near()
    assert V.frame == 21
    QTest.keyRelease(V.canvas, Qt.Key.Key_V)
    assert V.frame == 20 and not V._near.isActive()
    k.tabs.setCurrentIndex(0)
    assert V.check_nav.isHidden() and not V.test_btn.isHidden()
    k._save_queue()
    k.shutdown()
    # kept beside the outputs; gone when the matte is another one
    k = K.KeyTab(s)
    k.list.setCurrentRow(len(k.jobs) - 1)
    assert [c.seen for c in k.preview.checks] == [True, True, False]
    (out / "check_alpha.mp4").write_bytes(b"keyed again")
    k._select_job(k.list.currentRow())
    assert k.preview.checks == [] and k.fine.check_btn.text() == "Check this clip"
    # files of an earlier key that are black from start to end don't pass for a result, but they do count once keyed
    fine = lambda: [x for x in k.preview.sources() if x.fine]  # noqa: E731
    j = k.jobs[k.list.currentRow()]
    j.status = "queued"
    k._select_job(k.list.currentRow())
    assert fine()
    record = dict(stamp=jobs.stamp(out / "check_alpha.mp4"), count=60, scale=1, scores=[[0, -.001, 0, 0]] * 60,
                  typical=[0] * 4, cuts=[], boxes={})  # as the first ones were: they don't say it is empty
    Path(job["out"]).write_text(json.dumps(record), encoding="utf-8")
    k._select_job(k.list.currentRow())
    k._idle_status()
    assert not fine() and "came out empty" in k.status.text() and not k.fine.note.isHidden()
    j.status = "done"
    k._select_job(k.list.currentRow())
    assert fine() and k._is_empty(j)
    empty(k)
    k.shutdown()


def test_licenses(td, K, s):
    """The seals: every model with terms of its own is in the table, its text is there, free ones have none."""
    from ck2 import licenses as L, mask_tab, removal, roto_tab
    from ck2.remove_tab import RemoveTab
    assert set(removal.KITS) | set(mask_tab.SOFT) <= set(L.LICENSES) and roto_tab.SAM3[0] in L.LICENSES
    assert not {m for m, _ in roto_tab.MODELS} & set(L.LICENSES)
    folder = ROOT / "ck2" / "licenses"
    assert {x.file for x in L.LICENSES.values() if x.file} == {f.name for f in folder.iterdir()}
    first = {"s-lab.txt": "S-Lab License 1.0", "cc-by-nc-4.0.txt": "Attribution-NonCommercial 4.0 International",
             "corridorkey.txt": "CORRIDOR KEY LICENCE"}
    assert all(t in (folder / f).read_text(encoding="utf-8")[:80] for f, t in first.items())
    for key, lic in L.LICENSES.items():
        d = L.LicenseDialog(lic)
        assert lic.name in d.windowTitle() and bool(lic.file) == bool(d.findChildren(L.QPlainTextEdit)), key
    k = K.KeyTab(s)
    r = RemoveTab(s, k)
    for i in range(r.method.count()):
        r.method.setCurrentIndex(i)
        if r.method.itemData(i) == "plate":  # no model in it
            assert r.license.isHidden() and r.uses.isHidden()
            continue
        name = L.LICENSES[r.method.itemData(i)].name
        assert r.license.key == r.method.itemData(i) and name in r.uses.text.text() and not r.uses.isHidden()
    t = mask_tab.MaskTab(s, k)
    t._kit = lambda: True
    old, mask_tab.matanyone_installed = mask_tab.matanyone_installed, lambda e: True
    pick = lambda e: (t.edges.setCurrentIndex(t.edges.findData(e)), t._update_enabled())  # noqa: E731
    pick("matanyone")
    assert t.uses.isHidden()  # the final matte isn't wanted
    t.matte.box.setChecked(True)
    assert not t.license.isHidden() and "MatAnyone 2" in t.uses.text.text() and not t.uses.isHidden()
    pick("sam")
    assert t.license.isHidden() and t.uses.isHidden()
    pick("videomama")  # not installed: the edges would come from SAM
    assert t.uses.isHidden() and not t.license.isHidden() and "VideoMaMa" in t.edges_lbl.text()
    t.edges_used = "videomama"  # the edges that are there were made with it
    t._update_enabled()
    assert not t.uses.isHidden()
    mask_tab.matanyone_installed = old
    for x in (r, t):
        x.close()
    roto_tab.RotoTab._tabs.clear()
    k.shutdown()


def test_three(td, K, s):
    """The three test frames: kept per clip, one run of the engine, the clip's outputs stay."""
    clip = frames(td / "long", 21)
    k = K.KeyTab(s)
    k.add_paths([clip])
    j, ran = k.jobs[-1], []
    k._can_run = lambda: True
    k.test_runner.run = k.kept.run = ran.append
    k.refiner.ask = lambda *x: None
    k.preview.count, k.preview.frame = 21, 0
    assert k._marks(j) == [2, 10, 18]
    from PySide6.QtTest import QTest
    k.show()
    k.activateWindow()
    QApplication.processEvents()
    for key, i in ((Qt.Key.Key_1, 5), (Qt.Key.Key_3, 1)):  # they stay in the clip's order
        k.preview.frame = i
        QTest.keyClick(k, key, Qt.KeyboardModifier.ShiftModifier)
    k.preview.frame = 0
    assert j.marks == [1, 5, 10], j.marks
    key_cmd, jobs.key_cmd = jobs.key_cmd, lambda tj, ts, eng: (["engine", str(tj.input), str(tj.out_dir)], {})
    try:
        k.tabs.setCurrentIndex(1)
        k.sections["frames3"].set_open(True)
        k._show_marks()
        assert k.preview.strip.marks == [1, 5, 10] and k.preview.test_btn.text() == "Test 3 frames"
        k.preview.test_btn.click()
        t = k._test
        tj, ts = t["tj"], t["ts"]
        assert t["frames"] == (1, 5, 10) and len(ran) == 1
        assert [f.read_bytes() for f in sorted(tj.input.iterdir())] == [(clip / f"f{i:04d}.png").read_bytes() for i in (1, 5, 10)]
        assert (ts.auto_memory, ts.hann_chunk, ts.hann_stride, ts.carry_hint) == (False, 1, 1, False)
        k._test_step(True)
        assert len(ran) == 2 and len(ran[1]) == 1  # one run of the engine for the three
        for n in ("alpha.mp4", "fg.mp4", "cutout.mov"):
            (tj.out_dir / f"{tj.input.name}_{n}").touch()
        k._test_step(True)
        p = k.preview
        assert p.mode == "three" and p.current().at == (1, 5, 10) and p.current().fine and not p.three_btn.isHidden()
        assert p.frame == 5 and p.order() == [1, 0, 2] and len(p.canvas.areas()) == 3
        assert "all three" in p.meta.text()
        p.pick(2)
        assert p.frame == 10 and p.order() == [2, 0, 1] and p.mode == "three"
        assert j.status != "done" and k.start_btn.text() == "Key this clip" and "Test of 3 frames" in k.status.text()
        assert not jobs.job_out_dir(j, k.run_settings()).exists()
        p.goto(7)  # not a test frame: the clip itself
        assert p.mode == "single" and p.current().label == "Input"
        k._save_queue()
        assert json.loads(s.get("key/queue_fine", ""))[str(clip)]["marks"] == [1, 5, 10]
    finally:
        jobs.key_cmd = key_cmd
        empty(k)
        k.shutdown()


def test_blue(td, K, s):
    """A clip with a blue screen is told to choose Blue; a green one isn't."""
    ims = []
    for col in ("#2040c0", "#30b040", "#808080"):
        ims.append(QImage(40, 22, QImage.Format.Format_RGB32))
        ims[-1].fill(QColor(col))
    assert [K.blue_screen(im) for im in (*ims, None)] == [True, False, False, False]
    k = K.KeyTab(s)
    k.add_paths([frames(td / "blue"), frames(td / "green")])
    for j, im in zip(k.jobs[-2:], ims):
        k.clip_data(j)[1] = im
    for back, blue in ((1, False), (2, True)):
        k.list.setCurrentRow(len(k.jobs) - back)
        k._note_blue()
        assert k.fine.blue.isHidden() is not blue
    k.fine.put({"screen": "blue"})  # done as the note says
    assert k.fine.blue.isHidden()
    empty(k)
    k.shutdown()


def test_outputs(td, K):
    """The cutout has straight alpha, and each part of a RAW finds only its own outputs."""
    from ck2.preview import _for_screen
    im = QImage(1, 1, QImage.Format.Format_RGBA8888)
    im.setPixelColor(0, 0, QColor(200, 100, 50, 128))
    c = _for_screen(im).pixel(0, 0)  # premultiplied: what is painted over the background
    assert abs((c >> 16 & 255) - 100) <= 1 and abs((c & 255) - 25) <= 1, hex(c)
    out = td / "outs"
    out.mkdir()
    for i, n in enumerate(("A_alpha.mp4", "A_f5-9_alpha.mp4", "A_checker_comp_despill050.mp4",
                           "A_checker_comp_despill080.mp4", "A_cutout.mov")):
        (out / n).touch()
        os.utime(out / n, (1000 + i, 1000 + i))
    made = {x.label: x.path.name for x in K.KeyTab._outputs(out, Path("A.mov"), K.OUTPUT_VIEW)}
    assert made == {"Output: Alpha": "A_alpha.mp4", "Output: Checkerboard": "A_checker_comp_despill080.mp4",
                    "Output: Cutout": "A_cutout.mov"}, made
    part = K.KeyTab._outputs(out, Path("A_f5-9.mov"), K.OUTPUT_VIEW)
    assert [x.path.name for x in part] == ["A_f5-9_alpha.mp4"], part


FAKE_RAW = r'''
import json, struct, sys, zlib
from pathlib import Path
a = sys.argv[1:]
with open(Path(__file__).with_name("calls.txt"), "a") as f:
    f.write(json.dumps(a) + "\n")
if a[0] == "info":
    if Path(a[1]).name.startswith("new"):
        sys.exit("[error] The RED SDK can't open it")
    print(json.dumps(dict(format="R3D", width=3840, height=2160, frames=3494, fps="24000/1001", timecode="23:13:01:00",
                          camera="V-RAPTOR", sizes=[dict(scale=s, width=3840 // s, height=2160 // s) for s in (1, 2, 4, 8)])))
elif a[0] == "frame":
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    Path(a[3]).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 9, 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(bytes(17 * 9))) + chunk(b"IEND", b""))
else:
    Path(a[2]).write_bytes(b"movie")
    print("raw 5/5")
'''


def wait(until, what, seconds=20):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, what
        QApplication.processEvents()
        time.sleep(0.01)


def test_raw(td, K, s):
    """The part, size and colour of a camera RAW: names, timecode, the window, the queue."""
    from PySide6.QtTest import QTest
    info = dict(frames=3494, fps="24000/1001", timecode="23:13:01:00", sizes=[dict(scale=1, width=8192), dict(scale=2, width=4096)])
    assert raw.auto_scale(info) == 2
    assert raw.timecode(info, 952) == "23:13:40:16" and raw.timecode(info, 2222) == "23:14:33:14"
    assert [raw.frame_at(info, t) for t in ("23:13:40:16", "23134016", "23.14.33.14", "1", "no", "23:59:00:00")] == \
        [952, 952, 2222, 0, None, 3493]
    late = dict(info, timecode="23:59:59:00")
    assert raw.timecode(late, 24) == "00:00:00:00" and raw.frame_at(late, "00:00:00:05") == 29
    drop = dict(info, fps="30000/1001", timecode="00:00:59;28", frames=40000)
    assert raw.timecode(drop, 2) == "00:01:00;02" and raw.timecode(dict(drop, timecode="00:00:00;00"), 17982) == "00:10:00;00"
    assert all(raw.frame_at(drop, raw.timecode(drop, n)) == n for n in range(0, 40000, 7))

    d = td / "card"
    d.mkdir()
    (d / "fake.py").write_text(FAKE_RAW, encoding="utf-8")
    exe = d / ("ck2-raw.cmd" if os.name == "nt" else "ck2-raw")
    exe.write_text(f'@"{sys.executable}" "%~dp0fake.py" %*\n' if os.name == "nt" else
                   f'#!/bin/sh\nexec "{sys.executable}" "{d / "fake.py"}" "$@"\n')
    exe.chmod(0o755)
    clips = [d / f"{n}_001.R3D" for n in ("A", "B", "C")]
    for c in clips:
        c.write_bytes(b"x" * 20)
    (d / "A_001FrameHint.png").touch()
    old_exe, os.environ["CK2_RAW"], full, raw.FULL_PART = os.environ.get("CK2_RAW"), str(exe), raw.FULL_PART, 15
    calls = lambda verb: [c for c in map(json.loads, (d / "calls.txt").read_text().splitlines()) if c[0] == verb]  # noqa: E731
    k = K.KeyTab(s)
    try:
        # names: another choice, another file; without a part the names of before
        name = lambda *a: raw.job(clips[0], *a).input.name  # noqa: E731
        assert [name(), name(2), name(2, True), name(0, False, (5, 9)), name(4, True, (5, 9))] == \
            ["A_001.mov", "A_001_1-2.mov", "A_001_1-2_linear", "A_001_f5-9.mov", "A_001_1-4_f5-9_linear"]
        j = raw.job(clips[0], 4, True, (5, 9))
        assert j.raw_choice == (4, (5, 9), True) and j.work_name == "A_001_f5-9" and j.hint_mode == "none"
        assert raw.job(clips[0], 0, False, (0, 9)).hint_mode == raw.job(clips[0]).hint_mode == "first"
        argv = raw.command(j, td / "stop")
        assert argv[argv.index("--start"):] == ["--start", "5", "--count", "5"] and "linear" in argv and "4" in argv
        assert "--start" not in raw.command(raw.job(clips[0]), td / "stop")
        # a full last part and nothing after it
        assert raw.missing_part(clips[0]) == "A_002.R3D"
        (d / "A_002.R3D").write_bytes(b"x")
        assert raw.missing_part(clips[0]) == "" and raw.missing_part(d / "x.braw") == ""

        k.add_paths(clips)
        wait(lambda: k._raw_dlg, "no window")
        w = k._raw_dlg
        assert w.reader.clip == clips[0] and w.span is None and w.whole.isChecked() and not w.rest.isHidden()
        assert w.reader.scale == 8
        w.nums[0].setValue(952)
        w.tcs[1].setText("23:14:33:14")
        w.tcs[1].editingFinished.emit()
        assert w.span == (952, 2222) and "1271 of 3494" in w.sum.text() and "53.0 s" in w.sum.text() and not w.whole.isChecked()
        w.nums[1].setValue(900)  # the end before the start: the start goes along
        assert w.span == (900, 900)
        for i, side in enumerate((-1, 1)):  # one frame: each handle can be taken, and taking it moves nothing
            at = QPoint(round(w.strip._x(900 + i) + 5 * side), 20)
            QTest.mousePress(w.strip, Qt.MouseButton.LeftButton, pos=at)
            QTest.mouseMove(w.strip, at)
            assert w.span == (900, 900), w.span
            QTest.mouseMove(w.strip, at + QPoint(50 * side, 0))
            QTest.mouseRelease(w.strip, Qt.MouseButton.LeftButton, pos=at)
            assert w.span[1 - i] == 900 and w.span[i] != 900, w.span
            w._set(900, 900)
        w.whole.click()
        assert w.span is None and w.go.text() == "Convert the whole clip"
        w.whole.click()
        assert w.span == (900, 900)
        w._set(952, 2222)
        w._read()
        wait(lambda: {952, 2222, *w.strip.cells()} <= set(w.reader.images), "no pictures")
        assert not w.reader.images[952].isNull() and all("--cpu" in c for c in calls("frame"))
        w.size_combo.setCurrentIndex(w.size_combo.findData(2))
        w.rest.setChecked(True)
        w.accept()
        wait(lambda: len(k.jobs) == 3, "not converted")
        assert [x.input.name for x in k.jobs] == ["A_001_1-2_f952-2222.mov", "B_001_1-2.mov", "C_001_1-2.mov"]
        assert calls("convert")[0][-4:] == ["--start", "952", "--count", "1271"] and len(calls("convert")) == 3
        assert k.clip_meta(k.jobs[0], 1271).startswith("frames 952–2222 of 3494")
        assert "A_001FrameHint.png isn't used" in k.log.toPlainText() and "B_002.R3D" in k.log.toPlainText()

        # another part of the clip in the queue takes its place; the choice of before is offered
        k.list.setCurrentRow(0)
        k.raw_btn.click()
        wait(lambda: k._raw_dlg, "no window")
        w = k._raw_dlg
        assert w.choice == (2, False, (952, 2222)) and w.rest.isHidden() and w.go.text() == "Add to the queue"
        w.size_combo.setCurrentIndex(0)  # the size ck2-raw takes by itself: the name without a size
        w._set(10, 19)
        w.accept()
        wait(lambda: k.jobs[0].input.name == "A_001_f10-19.mov", "not replaced")
        assert len(k.jobs) == 3 and k.list.count() == 3
        # what was converted before is used again
        k._remove_selected()
        k.add_paths([clips[0]])
        wait(lambda: k._raw_dlg, "no window")
        assert k._raw_dlg.span == (10, 19)
        k._raw_dlg.accept()
        assert k.jobs[-1].input.name == "A_001_f10-19.mov" and len(calls("convert")) == 4
        # cancelled: nothing joins, and nothing keeps running
        k.add_paths([clips[0]])
        wait(lambda: k._raw_dlg, "no window")
        r = k._raw_dlg.reader
        k._raw_dlg.reject()
        assert len(k.jobs) == 3 and not r._procs and k._raw_dlg is None and not k._raw_ask
        # a camera the SDK doesn't know: no window, Resolve gets the clip as before
        ran = []
        k.raw_runner.run = ran.append
        new = d / "new_001.R3D"
        new.write_bytes(b"x")
        k.add_paths([new])
        wait(lambda: ran, "not converted")
        assert k._raw_dlg is None and ran[0][0].argv[1] == "convert" and "--start" not in ran[0][0].argv
    finally:
        k.jobs.clear()
        k.list.clear()
        k.jobs_changed.emit()
        k.shutdown()
    h = K.KeyTab(s, host=dict(name="Nuke", out=str(td / "h"), frames=-1, outputs=["cutout"], format="exr", fps=24.0,
                              linear=False))
    ran = []
    h.raw_runner.run = ran.append
    h.add_paths([clips[1]])  # opened by a plugin: no window, the whole clip
    assert not h._raw_ask and "--start" not in ran[0][0].argv and h._raw[0].input.name == "B_001.mov"
    h.shutdown()
    raw.FULL_PART = full
    if old_exe is None:
        del os.environ["CK2_RAW"]
    else:
        os.environ["CK2_RAW"] = old_exe


def test_wand(td, K, s):
    """The wand adds what is under the click, whole; the magnetic lasso adds the line that the edge gave it."""
    from PySide6.QtCore import QPointF
    from ck2.mask_tab import MaskTab
    (td / "wand").mkdir()
    k = K.KeyTab(s)
    k.add_paths([frames(td / "wand" / "clip")])
    t = MaskTab(s, k)
    t.job, t.dir, t.nframes, t.frame, sent = k.jobs[-1], td / "wand" / "roto", 2, 0, []
    t._ready_for_prompts = t._sam_open = lambda: True
    t._prompts_changed = lambda: None
    t.worker.send = lambda cb, **cmd: sent.append((cb, cmd))
    square = lambda a, b: [{"poly": [[a, a], [b, a], [b, b], [a, b]], "op": 1, "exact": True}]
    t._set_tool("wand")
    t._find_things()
    t._find_things()  # one at a time
    (cb, cmd), = sent
    assert cmd == {"cmd": "things", "frame": 0}
    cb({"ok": True, "things": [{"kind": "person", "regions": square(0, 90)}, {"kind": "animal", "regions": square(10, 30)}]})
    assert len(t.view._things) == 2 and t.view.thing(QPointF(20, 20))[1] == square(10, 30)  # the small one in front
    regions = lambda: t._entry()["regions"]
    t._on_click(20, 20, 1)
    t._on_click(60, 60, 0)
    assert regions() == square(10, 30) + [dict(square(0, 90)[0], op=0)] and not t._entry()["points"]
    t._on_click(95, 95, 1)  # nothing known there: SAM is asked
    cb, cmd = sent.pop()
    assert cmd == {"cmd": "thing_at", "frame": 0, "x": 95, "y": 95}
    cb({"ok": True, "regions": []})
    assert len(regions()) == 2
    cb({"ok": True, "regions": square(92, 99)})
    assert len(regions()) == 3
    t.frame = 1
    cb({"ok": True, "regions": square(92, 99)})  # an answer for the frame of before
    assert not regions()
    t._show_things()
    assert not t.view._things
    sent.clear()
    t._find_things()
    sent.pop()[0]({"ok": False, "error": "offline"})  # no endless tries
    t._find_things()
    assert not sent
    t._set_tool("magnet")
    drawn = [[0, 0], [9, 0], [9, 9]]
    t._on_drawing(drawn)
    t._on_drawing(drawn + [[0, 9]])
    t._on_drawing(drawn + [[0, 9], [0, 5]])
    (cb, cmd), = sent
    assert cmd["cmd"] == "snap" and cmd["line"] == drawn and not cmd["closed"]
    cb({"ok": True, "line": drawn})
    assert len(sent) == 2 and len(sent[1][1]["line"]) == 5  # only the newest of those that waited
    t._on_lasso(drawn, 1)
    assert sent[-1][1]["closed"]
    sent[-1][0]({"ok": True, "line": [[1, 1], [8, 1], [8, 8]]})
    sent[-1][0]({"ok": False, "error": "stopped"})  # the line of the hand is kept
    assert [r["poly"] for r in regions()] == [[[1, 1], [8, 1], [8, 8]], drawn] and all(r["exact"] for r in regions())
    t._set_tool("point")
    del t.worker.send
    t.shutdown()
    k.jobs.clear()
    k._save_queue()
    k.shutdown()


def test_visit(td, K, s):
    """A look at Mask or Remove starts no model and makes no folder; a click in the viewer does."""
    from PySide6.QtTest import QTest
    from ck2 import roto_tab
    from ck2.mask_tab import MaskTab
    from ck2.remove_tab import RemoveTab
    (td / "visit").mkdir()
    clip = frames(td / "visit" / "clip")
    k = K.KeyTab(s)
    k.add_paths([clip])
    j = k.jobs[-1]
    for t, name in ((MaskTab(s, k), "clip_roto"), (RemoveTab(s, k), "clip_remove")):
        asked = []
        t.available, t.load_clip = lambda: None, lambda force=False: asked.append(force)
        t.refresh_clips()
        assert t.clip_info.isHidden()  # "Add clips in the Key screen…" is for an empty queue
        t.show()
        for _ in range(5):
            QApplication.processEvents()
        assert not asked and [f.name for f in clip.parent.iterdir()] == ["clip"] and not t.worker.running()
        assert t.view.msg_item.toPlainText().startswith("clip") and t.view.start_btn.text() == "Start marking" and t.load_btn.text() == "Load clip"
        t._refresh()
        assert t.apply_btn.text() == "Start marking" and t.apply_btn.isEnabled()  # never a grey "Track clip" without a reason
        QTest.mouseClick(t.view.viewport(), Qt.MouseButton.LeftButton)
        assert asked == [False] and t.asked is j
        t._auto_load()  # asked for once: after a stop it opens again by itself
        assert len(asked) == 2
        assert t._roto_dir(j) == clip.parent / "out_clip" / name
        old = clip.parent / name  # a project of an earlier version stays where it is
        old.mkdir()
        assert t._roto_dir(j) == old
        old.rmdir()
        t.release()
        assert t.asked is None
        t._auto_load()
        assert len(asked) == 2
        (old / "frames").mkdir(parents=True)  # a selection from before opens by itself, and SAM doesn't
        (old / "frames" / "000000.jpg").write_bytes(b"x")
        (old / "roto.json").write_text(json.dumps({"prompts": {"1": {"0": {"points": [[1, 1]], "labels": [1]}}}}))
        t._auto_load()
        assert len(asked) == 3 and t.asked is None
        del t.load_clip
        t._auto_load()
        assert t.nframes == 1 and not t.worker.running()
        t._refresh()
        assert t.apply_btn.isEnabled() and t.apply_btn.text() != "Start marking"
        t.shutdown()  # what draws the matte
        shutil.rmtree(old)
        t.close()
    roto_tab.RotoTab._tabs.clear()
    k.shutdown()


def test_mask(td, K, s):
    """The Mask screen: the projects of the two old screens open unchanged, and what each destination needs."""
    from ck2 import roto_tab
    from ck2.mask_tab import FINAL, GARBAGE, MaskTab
    clip = frames(td / "shot", 6)
    k = K.KeyTab(s)
    k.add_paths([clip])
    j = k.jobs[-1]
    pick = {"1": {"2": {"points": [[5, 5], [9, 9]], "labels": [1, 1], "box": None, "regions": []}}}
    for n, (name, w, edges) in enumerate((("shot_roto", 32, ""), ("shot_rotomatte", 64, "sam"))):
        for sub, ext in (("frames", "jpg"), ("masks", "png")):
            (td / name / sub).mkdir(parents=True)
            for i in range(6):
                im = QImage(w, w * 3 // 4, QImage.Format.Format_RGB32)
                im.fill(QColor("white" if sub == "masks" else "green"))
                im.save(str(td / name / sub / f"{i:06d}.{ext}"))
        f = td / name / "roto.json"
        f.write_text(json.dumps({"prompts": pick, "obj": "1", "tracked": True, "stale": False, "edges": edges, "model": "x"}))
        os.utime(f, (n + 1, n + 1))  # the second one is newer
    files = lambda: {f: f.read_bytes() for d in ("shot_roto", "shot_rotomatte") for f in (td / d).rglob("*") if f.is_file()}  # noqa: E731
    before = files()
    s.set("roto/garbage", True)  # off unless the user ticked it
    t = MaskTab(s, k)
    for w in t.drawers:
        w.ask = lambda *a: None  # no engine here: nothing is drawn
    t.clip_combo.setCurrentIndex(t.clip_combo.count() - 1)
    t.open_clip()
    wait(lambda: t.nframes == 6, "the old project")
    t.full = (64, 48)
    assert t.dir.name == "shot_rotomatte" and t._wanted() == ["matte"] and t.edges.currentData() == "sam"
    assert not t.work_box.isHidden() and t.work_combo.count() == 2 and t.frame == 2
    for name in t.SHOWS:
        t._show(name)
    t._save_state()
    t.work_combo.setCurrentIndex(0)
    t._work_picked()
    wait(lambda: t.nframes == 6, "the other project")
    t.full = (64, 48)
    assert t.dir.name == "shot_roto" and t._wanted() == ["hint", "garbage"] and t._ready() and not t._needs_full()
    t.want_hint()
    t._save_state()
    t._reopen()
    assert files() == before and not t.worker.running()  # opening and looking wrote nothing

    # A slider shows what it changes and is kept, in this project only.
    t.margin.setValue(90)
    assert t._shown() == GARBAGE
    t.sliders["grow"].setValue(-10)
    assert t._shown() == FINAL and t._fine() == {"grow": -1.0}
    t._save_state()
    after = files()
    assert {f.name for f in after if after[f] != before.get(f)} == {"roto.json"}
    assert after[td / "shot_rotomatte" / "roto.json"] == before[td / "shot_rotomatte" / "roto.json"]
    assert json.loads((td / "shot_roto" / "roto.json").read_text())["destinos"]["margin"] == 90

    # The hint and the garbage matte are made of what is tracked; the worker's answers move the clip on.
    sent = []
    t._ensure_worker = lambda: True
    t.worker.send = lambda cb=None, **c: sent.append((cb, c))
    done = []
    t.applied.connect(done.append)
    t.deliver()
    assert [c["cmd"] for _, c in sent] == ["export_hint"] and sent[0][1]["limit"] == .5 and t.working()
    sent[0][0]({"ok": True, "out": str(td / "h")})
    assert sent[1][1]["cmd"] == "garbage" and sent[1][1]["margin"] == 90
    sent[1][0]({"ok": True, "out": str(td / "g"), "screen": "green"})
    assert done == [j] and j.hint_path == td / "h" and j.input == td / "g" and j.original_input == clip and not t.working()
    assert t._source(j) == clip

    # A step that fails ends the chain and changes nothing.
    sent.clear()
    t.deliver()
    sent[0][0]({"ok": False})
    assert len(sent) == 1 and len(done) == 1 and not t.working()

    # The final matte wants the clip's own resolution.
    t.matte.box.setChecked(True)
    t.edges.setCurrentIndex(t.edges.findData("sam"))
    t._refresh()
    assert t._needs_full() and "32 px" in t.state.text.text()
    t._scale_prompts(2)
    assert t.prompts["1"]["2"]["points"] == [[10, 10], [18, 18]]
    t.matte.box.setChecked(False)
    t.stale = True
    t._refresh()
    assert not t._needs_full() and "tracked again" in t.state.text.text()
    for x in (t, k):
        x.shutdown()
    roto_tab.RotoTab._tabs.clear()


def test_drop(td, s):
    """Files can be dropped anywhere on the window: also on the clip column while it is empty, on Train and on Settings."""
    from PySide6.QtCore import QMimeData, QProcess, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent
    from ck2 import app as A
    real, A.AppSettings = A.AppSettings, lambda: s
    s.set("key/queue", None)
    s.engine_dir = td / "none"  # Settings would check the real one
    try:
        w = A.MainWindow([])
        w.resize(1500, 900)
        w.show()
        copy, left, none = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

        def drop(clip: Path, x: int, y: int):
            m = QMimeData()
            m.setUrls([QUrl.fromLocalFile(str(clip))])
            to = w.childAt(x, y)
            while to:  # as Qt does: the first one, from the inside out, that takes it
                e = QDragEnterEvent(to.mapFrom(w, QPoint(x, y)), copy, m, left, none)
                e.ignore()
                if to.acceptDrops():
                    QApplication.sendEvent(to, e)
                if e.isAccepted():
                    QApplication.sendEvent(to, QDropEvent(QPointF(e.position()), copy, m, left, none))
                    return
                to = to.parentWidget()
            raise AssertionError(f"nothing takes files at {x}, {y}")
        for i, (tab, x) in enumerate(((w.key, 185), (w.mask, 185), (w.key, 800), (w.train, 700), (w.setup, 700))):
            w.tabs.setCurrentWidget(tab)
            QApplication.processEvents()
            drop(frames(td / f"drop{i}", 2), x, 585)
            assert len(w.key.jobs) == i + 1, (i, len(w.key.jobs))
            assert w.tabs.currentWidget() is (w.mask if tab is w.mask else w.key)
        w.key.kept.close()
        wait(lambda: not any(p.state() != QProcess.ProcessState.NotRunning for p in w.findChildren(QProcess)), "the pictures")
        w.hide()
    finally:
        A.AppSettings = real


def test_install_all(td, s):
    """Everything is installed with one press: the engine, then Train and the fills whose licences were accepted."""
    from PySide6.QtWidgets import QMessageBox
    from ck2 import removal, setup_tab as T, tunet_jobs
    t, there, ran, pick = T.SetupTab(s), set(), [], [None]
    real = T.BACKEND, removal.installed, tunet_jobs.installed, QMessageBox.exec, QMessageBox.clickedButton, T.notify
    T.BACKEND, T.notify = "cuda", lambda *a: None
    removal.installed, tunet_jobs.installed = lambda eng, k: k in there, lambda eng: "tunet" in there
    asked = []
    QMessageBox.exec = lambda box: asked.append(box.text())
    QMessageBox.clickedButton = lambda box: next((b for b in box.buttons() if b.text() == pick[0]), None)
    t.steps = [T.Step("system", "Tools", "", lambda: [T.Cmd(["engine"])], check_fn=lambda: "engine" in there)]
    broken = set()

    def run(cmds):
        kit = cmds[0].argv[-2] if "fetch-extra" in cmds[0].argv else "engine"
        ran.append(kit)
        if kit not in broken:
            there.add(kit)
        t._on_runner_finished(kit not in broken)
    t.runner.run = run
    try:
        t.install_all()  # Cancel
        assert not ran and len(asked) == 1 and "ProPainter" in asked[0] and "MiniMax" in asked[0]
        pick[0] = "Install without them"
        t.install_all()
        assert ran == ["engine", "tunet"], ran
        pick[0] = "Accept"
        broken.add("propainter")
        ran.clear()
        t.install_all()
        assert ran == ["propainter", "minimax"], ran  # one that fails doesn't stop the next
        assert "wasn't installed: ProPainter" in t.log.toPlainText() and t.run_all_btn.isEnabled()
        broken.clear()
        ran.clear()
        t.install_all()
        assert ran == ["propainter"] and "MiniMax" not in asked[-1], ran
        n = len(asked)
        t.install_all()
        assert ran == ["propainter"] and len(asked) == n and t.log.toPlainText().rstrip().endswith("Key screen.")
        T.BACKEND = "mlx"
        there.clear()
        assert t._optional_steps() == []
    finally:
        (T.BACKEND, removal.installed, tunet_jobs.installed, QMessageBox.exec, QMessageBox.clickedButton, T.notify) = real


def test_remove(td, K, s):
    """The Remove screen's bookkeeping: old projects, the painting, the range, and the names of the clips it saves."""
    from ck2 import roto_tab
    from ck2.remove_tab import RemoveTab
    clip = frames(td / "take", 40)
    k = K.KeyTab(s)
    k.add_paths([clip])
    work = td / "take_remove"
    for sub, ext in (("frames", "jpg"), ("masks", "png")):
        (work / sub).mkdir(parents=True)
        for i in range(40):
            im = QImage(64, 48, QImage.Format.Format_RGB32)
            im.fill(QColor("white" if sub == "masks" else "green"))
            im.save(str(work / sub / f"{i:06d}.{ext}"))
    old = {"prompts": {"1": {"3": {"points": [[5, 5]], "labels": [1], "box": None, "regions": []}}}, "obj": "1", "tracked": True}
    (work / "roto.json").write_text(json.dumps(old))  # written before there was a brush, or options

    r = RemoveTab(s, k)
    for w in (r.painter, r.masker):
        w.ask = lambda *a: None  # no engine here: nothing is drawn
    r.clip_combo.setCurrentIndex(r.clip_combo.count() - 1)
    r.open_clip()
    wait(lambda: r.nframes == 40, "the old project")
    assert r.tracked and r.prompts == old["prompts"] and r.strokes == [] and r._ready()
    assert r.method.currentData() == "plate" and r.range.value() == (0, 39)
    assert r.pages.currentIndex() == 1  # tracked: the result is what comes next

    # A stroke is kept in pixels of the clip, apart from the masks, and each one can be undone.
    r.span.set(10, 20)
    r.goto(15)
    r._painted([[1, 1], [9, 9]], 1)
    r._painted([[2, 2]], 0)
    assert [(x["op"], x["first"], x["last"]) for x in r.strokes] == [("add", 10, 20), ("erase", 10, 20)]
    r._undo()
    assert len(r.strokes) == 1 and r._painted_frames() == list(range(10, 21))
    r.goto(21)
    r._copy_paint()
    assert r._painted_frames() == list(range(10, 22))
    r.goto(12)
    r._clear_paint()
    assert 12 not in r._painted_frames() and 13 in r._painted_frames()
    r.goto(30)
    r._painted([[1, 1]], 1)  # outside the frames it applies to: only where it was painted
    assert 30 in r._painted_frames() and 29 not in r._painted_frames()
    painted = r._painted_frames()

    # Tracking again changes the masks, never the painting; the next opening finds both, and the range.
    os.utime(work / "masks" / "000000.png", ns=(1, 10 ** 18))
    r._update_track_status()
    assert r._track_id == str(10 ** 18) and r._painted_frames() == painted
    r.range.set(4, 9)
    r._changed()
    r._save_state()
    r2 = RemoveTab(s, k)
    for w in (r2.painter, r2.masker):
        w.ask = lambda *a: None
    r2.clip_combo.setCurrentIndex(r2.clip_combo.count() - 1)
    r2.open_clip()
    wait(lambda: r2.nframes == 40, "the project again")
    assert r2.strokes == r.strokes and r2.range.value() == (4, 9)

    # With the AI only the frames of the range that lack a result are asked for.
    r2.method.setCurrentIndex(r2.method.findData("propainter"))
    assert r2._todo() == list(range(4, 10))
    from ck2 import clean
    for i in range(40):
        r2._fill["frames"][str(i)] = dict(f="x", r=1, m="propainter", g=r2.grow.value() / 2, l=r2.lines.currentData(),
                                          k=clean.mask_key(r2._track_id, r2.strokes, i))
    assert r2._todo() == []
    r2.grow.setValue(r2.grow.value() + 4)
    assert r2._todo() == list(range(4, 10))

    # What exists is never replaced, whatever its kind.
    names, saved = [], r2._save_dir()
    assert saved.name.startswith("out_")
    saved.mkdir(exist_ok=True)
    for made in ("take_clean", "take_clean_v2.mov", None):
        names.append(r2._next_out().stem)
        if made:
            (saved / made).mkdir() if "." not in made else (saved / made).write_bytes(b"x")
    assert names == ["take_clean", "take_clean_v2", "take_clean_v3"], names
    for x in (r, r2, k):
        x.shutdown()
    roto_tab.RotoTab._tabs.clear()


with tempfile.TemporaryDirectory() as td:
    td = Path(td).resolve()
    ini = QSettings.Format.IniFormat

    class Q(QSettings):  # not the registry / the user's own file
        def __init__(self, *a):
            super().__init__(str(td / "settings.ini"), ini)
    S.QSettings = Q
    tools.log_dir = lambda: td / "none"  # no such folder: the screens keep no log file open
    tools.data_dir = lambda: td  # the presets
    app = QApplication(sys.argv)
    import ck2.key_tab as K  # noqa: E402
    K.notify = lambda *a, **k: None
    s = S.AppSettings()
    s.temp_dir = td / "tmp"
    test_pure(td)
    test_slider()
    test_wheel()
    test_wrap()
    test_frame(td, K, s)
    test_span(td, K, s)
    test_screen(td, K, s)
    test_host(td, K, s)
    test_outdated(td, K, s)
    test_folders(td, K, s)
    test_fine(td, K, s)
    test_check(td, K, s)
    test_licenses(td, K, s)
    test_three(td, K, s)
    test_blue(td, K, s)
    test_outputs(td, K)
    test_raw(td, K, s)
    test_wand(td, K, s)
    test_visit(td, K, s)
    test_mask(td, K, s)
    test_remove(td, K, s)
    test_install_all(td, s)
    test_drop(td, s)
    del s  # QSettings writes its file when it goes: before the folder does
print("ok")
