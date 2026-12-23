"""Train tab: teach TuNet a look from before / after frames, apply it to clips, export it.

The work is in ck2/tunet (run by the engine's Python); tunet_jobs builds the command lines."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QSpinBox, QVBoxLayout, QWidget)

from . import jobs, tunet_jobs, ui
from .i18n import tr
from .procs import Cmd, CommandRunner, LogView, ask

VIDEOS = " ".join(f"*{e}" for e in sorted(jobs.VIDEO_EXT))


class _Status(QLabel):
    """A line of state in a form, which takes no room while it is empty."""

    def __init__(self, form: QFormLayout):
        super().__init__()
        self.setWordWrap(True)
        self.setObjectName("note")
        self._form = form
        form.addRow(self)
        form.setRowVisible(self, False)

    def setText(self, text: str):
        super().setText(text)
        self._form.setRowVisible(self, bool(text))


def _wrap_label(text: str = "", grey: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if grey:
        label.setObjectName("note")
    return label


class Preview(QLabel):
    """train.py's preview picture, scaled to whatever room there is."""

    def __init__(self):
        super().__init__(tr("The preview appears here while training."))
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumHeight(200)
        self._full: QPixmap | None = None
        self._seen = None

    def load(self, path: Path | None):
        try:
            seen = (path, path.stat().st_mtime_ns)
        except (OSError, AttributeError):
            if path is None or (self._seen and self._seen[0] != path):
                self._full = self._seen = None
                self.setText(tr("The preview appears here while training."))
            return
        if seen == self._seen:
            return
        pix = QPixmap(str(path))
        if pix.isNull():
            return  # still being written: the next tick reads it
        self._full, self._seen = pix, seen
        self._scale()

    def _scale(self):
        if self._full:
            self.setPixmap(self._full.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._scale()


class TrainTab(QWidget):
    run_started = Signal()  # like KeyTab: the other tabs free their GPU memory

    def __init__(self, settings, key_tab, parent=None):
        super().__init__(parent)
        self.s, self.key = settings, key_tab
        self.phase = ""  # install | prepare | train | apply | export
        self._saving = False  # Stop pressed once: training is saving, the button now forces it
        self._then: Cmd | None = None  # training, after prepare
        self._line = self._error = ""
        self._out: Path | None = None
        self.runner = CommandRunner(self)
        self.runner.output.connect(self._on_output)
        self.runner.finished.connect(self._on_finished)
        self.tick = QTimer(self, interval=2000)
        self.tick.timeout.connect(self._show_preview)
        self._build_ui()
        self._update_enabled()
        self._show_preview()

    # ------------------------------------------------------------ UI

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------------- left: the picture train.py writes, and the log
        left = QVBoxLayout()
        left.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 0, 10, 0)
        title = QLabel(tr("Training preview"))
        font = title.font()
        font.setWeight(QFont.Weight.DemiBold)
        title.setFont(font)
        bl.addWidget(title)
        left.addWidget(bar)
        left.addWidget(ui.line())
        self.preview = Preview()
        self.preview.setObjectName("viewer")
        left.addWidget(self.preview, 1)
        left.addWidget(ui.line())
        caption = ui.muted(tr("Left: original · middle: finished · right: the model's attempt"), note=True)
        caption.setContentsMargins(10, 0, 10, 0)
        caption.setFixedHeight(26)
        left.addWidget(caption)
        self.log = LogView()
        self.log.persist("train")
        self.log_panel = ui.LogPanel(self.log)
        left.addWidget(self.log_panel)
        root.addLayout(left, 1)
        root.addWidget(ui.line(vertical=True))

        # ---------------- right: the steps
        right = QWidget()
        right.setFixedWidth(320)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(ui.PaneHeader(tr("Train")))
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        self.install_box = QWidget()
        ol = QVBoxLayout(self.install_box)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(0)
        il = QVBoxLayout()
        il.setContentsMargins(12, 10, 12, 10)
        il.setSpacing(6)
        ol.addLayout(il)
        ol.addWidget(ui.line())
        self.install_btn = QPushButton(tr("Install TuNet packages ({size})", size=tunet_jobs.SIZE))
        self.install_btn.clicked.connect(self.install)
        il.addWidget(self.install_btn)
        self.install_status = _wrap_label(grey=True)
        il.addWidget(self.install_status)
        pl.addWidget(self.install_box)

        f = ui.step(pl, tr("1 · Examples"))
        self.original = self._path_row(f, tr("Original:"), "train/original", video=True)
        self.finished_edit = self._path_row(f, tr("Finished:"), "train/finished", video=True)
        self.model = self._path_row(f, tr("Model folder:"), "train/model")
        f.addRow(_wrap_label(tr("Frames pair up by file name. Two videos pair up frame by frame."), grey=True))

        f = ui.step(pl, tr("2 · Train"))
        self.resolution = self._combo(f, tr("Training size:"), (512, 1024), "train/resolution", "{} px",
                                      tr("Size of the tiles the model learns from. 1024 keeps more detail "
                                         "and needs much more GPU memory."))
        self.size = self._combo(f, tr("Model size:"), (64, 128, 256, 512), "train/size", "{}",
                                tr("A bigger model can learn more detail, but trains slower and needs more GPU "
                                   "memory. Start with 64."))
        self.advanced_btn = QPushButton(tr("Advanced"))
        self.advanced_btn.setObjectName("quiet")
        self.advanced_btn.setCheckable(True)
        self.advanced_btn.setIcon(ui.icon("chev", ui.C["acc"], on=ui.C["acc"]))
        f.addRow(self.advanced_btn)
        self.advanced = QWidget()
        a = QFormLayout(self.advanced)
        a.setContentsMargins(0, 0, 0, 0)
        a.setVerticalSpacing(6)
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        self.batch.setValue(self.s.get("train/batch", 2))
        self.batch.setToolTip(tr("Tiles per step. Lower it if the GPU runs out of memory."))
        a.addRow(ui.label(tr("Batch size:")), self.batch)
        self.amp = self._check(a, tr("Mixed precision (less GPU memory)"), "train/amp", True)
        self.flip = self._check(a, tr("Augment: mirror"), "train/flip")
        self.affine = self._check(a, tr("Augment: move, scale and rotate"), "train/affine")
        self.gamma = self._check(a, tr("Augment: vary the original's gamma"), "train/gamma")
        f.addRow(self.advanced)
        f.setRowVisible(self.advanced, False)  # a hidden widget alone would keep the row's spacing
        self.advanced_btn.toggled.connect(lambda on, f=f: (
            f.setRowVisible(self.advanced, on),
            self.advanced_btn.setIcon(ui.icon("down" if on else "chev", ui.C["acc"], on=ui.C["acc"]))))
        self.start_btn = QPushButton(tr("Train"))
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(ui.icon("play", ui.C["onacc"], on=ui.C["onacc"]))
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", ui.C["t1"]))
        self.stop_btn.clicked.connect(self.stop)
        f.addRow(ui.Row(self.start_btn, self.stop_btn))
        self.train_status = _Status(f)

        f = ui.step(pl, tr("3 · Use it"))
        self.source = self._path_row(f, tr("Clip:"), "train/source", video=True)
        self.apply_btn = QPushButton(tr("Apply to clip"))
        self.apply_btn.clicked.connect(self.apply)
        f.addRow(self.apply_btn)
        self.nuke_btn = QPushButton(tr("Export for {app}", app="Nuke"))
        self.nuke_btn.clicked.connect(lambda: self.export("nuke"))
        self.flame_btn = QPushButton(tr("Export for {app}", app="Flame"))
        self.flame_btn.clicked.connect(lambda: self.export("flame"))
        f.addRow(ui.Row(self.nuke_btn, self.flame_btn))
        self.use_why = _Status(f)  # why the three buttons above are off
        self.use_status = _Status(f)
        f.addRow(_wrap_label(tr("TuNet by Thiago Porto, Apache-2.0."), grey=True))
        pl.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rl.addWidget(scroll, 1)
        root.addWidget(right)
        ui.align_labels(panel)
        self.model.textChanged.connect(lambda _: self._model_changed())
        self._model_changed()

    def _path_row(self, form: QFormLayout, label: str, key: str, video: bool = False) -> QLineEdit:
        edit = QLineEdit(self.s.get(key, ""))
        edit.editingFinished.connect(lambda: self.s.set(key, edit.text()))
        edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(edit, 1)

        def pick(file: bool):
            start = edit.text() or self.model.text()
            title = label.rstrip(":：")
            path = (QFileDialog.getOpenFileName(self, title, start, tr("Videos") + f" ({VIDEOS})")[0] if file
                    else QFileDialog.getExistingDirectory(self, title, start))
            if path:
                edit.setText(str(Path(path)))
                self.s.set(key, edit.text())
        edit.setAccessibleName(label.rstrip(":："))
        for text, file in ((tr("Folder…"), False), (tr("Video…"), True))[:2 if video else 1]:
            b = ui.IconButton("file" if file else "folder", text)
            b.setAccessibleName(tr("{field} {button}", field=label, button=text))
            b.clicked.connect(lambda _=False, file=file: pick(file))
            row.addWidget(b)
        if not video:  # the fields of the pane end at the same place: an unseen button keeps the second one's room
            ghost = ui.IconButton("file", "")
            keep = ghost.sizePolicy()
            keep.setRetainSizeWhenHidden(True)
            ghost.setSizePolicy(keep)
            ghost.hide()
            row.addWidget(ghost)
        form.addRow(ui.label(label), row)
        return edit

    def _combo(self, form, label, values, key, text, tip) -> QComboBox:
        box = ui.Combo()
        for v in values:
            box.addItem(text.format(v), v)
        box.setCurrentIndex(max(0, box.findData(self.s.get(key, values[0]))))
        box.setToolTip(tip)
        lbl = ui.label(label)
        lbl.setToolTip(tip)
        form.addRow(lbl, box)
        return box

    def _check(self, form, text, key, default=False) -> QCheckBox:
        box = QCheckBox(text)
        ui.Wrap(box)
        box.setChecked(self.s.get(key, default))
        form.addRow(box)
        return box

    # ------------------------------------------------------------ state

    @property
    def busy(self) -> bool:
        return self.runner.running

    def _model_dir(self) -> Path | None:
        text = self.model.text().strip()
        return Path(text) if text else None

    def _trained(self) -> bool:
        d = self._model_dir()
        return bool(d and tunet_jobs.checkpoint(d).is_file())

    def _model_changed(self):
        """A folder with a checkpoint resumes, with the model size it was trained with."""
        if self._trained():
            saved = tunet_jobs.read_config(self._model_dir())
            for box, section, name in ((self.size, "model", "model_size_dims"),
                                       (self.resolution, "data", "resolution")):
                i = box.findData(saved.get(section, {}).get(name))
                if i >= 0:
                    box.setCurrentIndex(i)
        self.preview.load(None)
        self._update_enabled()
        self._show_preview()

    def _update_enabled(self):
        busy, trained = self.busy, self._trained()
        d = self._model_dir()
        installed = tunet_jobs.installed(self.s.engine_dir)
        self.install_btn.setVisible(not installed)
        self.install_box.setVisible(not installed or bool(self.install_status.text()))
        self.install_btn.setEnabled(not busy)
        self.start_btn.setText(tr("Resume") if trained else tr("Train"))
        self.start_btn.setToolTip(tr("Resume training") if trained else tr("Start training"))
        self.start_btn.setEnabled(installed and not busy)
        self.stop_btn.setEnabled(busy)
        if not busy:
            self._saving = False
            self.stop_btn.setText(tr("Stop"))
        for b in (self.apply_btn, self.nuke_btn, self.flame_btn):
            b.setEnabled(installed and trained and not busy)
        self.use_why.setText("" if trained or busy else
                             tr("Train a model, or choose the folder of a trained one, to use it."))
        # the model's own size can't change once it has weights
        self.size.setEnabled(not busy and not (trained and tunet_jobs.read_config(d)))

    def showEvent(self, e):
        super().showEvent(e)
        self._update_enabled()  # the engine may have changed in Setup

    def _show_preview(self):
        if d := self._model_dir():
            self.preview.load(d / tunet_jobs.PREVIEW)

    # ------------------------------------------------------------ run

    def _engine_ready(self) -> bool:
        if jobs.venv_python(self.s.engine_dir).exists():
            return True
        QMessageBox.information(self, tr("Train"),
                                tr("The engine's Python isn't set up yet. Open Settings first."))
        return False

    def _gpu_free(self) -> bool:
        if self.key.busy:
            QMessageBox.information(self, tr("Train"),
                                    tr("The Key screen is using the GPU. Wait for it or stop it first."))
            return False
        self.run_started.emit()
        return True

    def _run(self, phase: str, cmd: Cmd):
        self.phase, self._line, self._error = phase, "", ""
        self.runner.run([cmd])
        self._update_enabled()

    @staticmethod
    def _cmd(argv_env) -> Cmd:
        argv, env = argv_env
        return Cmd(argv, env=env)

    def install(self):
        if self.busy or not self._engine_ready():
            return
        self.install_status.setText(tr("Installing…"))
        self._run("install", Cmd(tunet_jobs.install_cmd(self.s.engine_dir)))

    def start(self):
        if self.busy or not self._engine_ready():
            return
        paths = [e.text().strip() for e in (self.original, self.finished_edit, self.model)]
        if not all(paths):
            self.train_status.setText(tr("Choose the original frames, the finished frames and a model folder."))
            return
        original, finished, model = map(Path, paths)
        missing = [p for p in (original, finished) if not p.exists()]
        if missing:
            self.train_status.setText(tr("{path} doesn't exist.", path=missing[0]))
            return
        if model.resolve() in (original.resolve(), finished.resolve()) or model.is_file():
            self.train_status.setText(tr("The model folder must be a folder of its own, not one of the examples."))
            return
        if not self._gpu_free():
            return
        for key, value in (("train/original", paths[0]), ("train/finished", paths[1]), ("train/model", paths[2]),
                           ("train/resolution", self.resolution.currentData()),
                           ("train/size", self.size.currentData()), ("train/batch", self.batch.value()),
                           ("train/amp", self.amp.isChecked()), ("train/flip", self.flip.isChecked()),
                           ("train/affine", self.affine.isChecked()), ("train/gamma", self.gamma.isChecked())):
            self.s.set(key, value)
        engine, res, batch = self.s.engine_dir, self.resolution.currentData(), self.batch.value()
        try:
            tunet_jobs.write_config(model, original, finished, resolution=res, size=self.size.currentData(),
                                    batch_size=batch, amp=self.amp.isChecked(), flip=self.flip.isChecked(),
                                    affine=self.affine.isChecked(), gamma=self.gamma.isChecked())
        except OSError as e:
            self.train_status.setText(tr("The model folder could not be written: {error}", error=e))
            return
        self._then = self._cmd(tunet_jobs.train_cmd(engine, model))
        self.train_status.setText(tr("Checking the frames…"))
        self._run("prepare", self._cmd(tunet_jobs.prepare_cmd(engine, original, finished, model, res, batch)))

    def apply(self):
        if self.busy or not self._engine_ready():
            return
        source = Path(self.source.text().strip())
        if not self.source.text().strip() or not source.exists():
            self.use_status.setText(tr("Choose a clip or an image sequence folder first."))
            return
        out = tunet_jobs.default_output(source.resolve())
        if out.exists() and not ask(
                self, tr("Replace the existing result?"),
                tr("{out} already exists. The new result will replace it.", out=out), tr("Replace"), tr("Cancel")):
            return
        if not self._gpu_free():
            return
        self.s.set("train/source", str(source))
        self._out = out
        self.use_status.setText(tr("Applying…"))
        self._run("apply", self._cmd(tunet_jobs.apply_cmd(self.s.engine_dir, self._model_dir(), source, out)))

    def export(self, target: str):
        if self.busy or not self._engine_ready():
            return
        self._out = self._model_dir().resolve() / target
        self.use_status.setText(tr("Exporting for {app}…", app=target.title()))
        self._run("export", self._cmd(tunet_jobs.export_cmd(self.s.engine_dir, self._model_dir(), target)))

    def stop(self):
        if not self.busy:
            return
        if self.phase == "train" and not self._saving:
            tunet_jobs.stop_training(self._model_dir())  # it saves first, then ends
            self._saving = True
            self.stop_btn.setText(tr("Force stop"))
            self.train_status.setText(tr("Saving a last checkpoint…"))
        else:
            self.runner.stop()

    def shutdown(self):
        if not self.busy:
            return
        if self.phase == "train":
            self.stop()
            if self.runner.wait(60000):
                return
        self.runner.stop()
        self.runner.wait(5000)

    def _on_output(self, text: str):
        self.log.feed(text)
        *lines, self._line = (self._line + text.replace("\r", "\n")).split("\n")
        for line in lines:
            if "[error]" in line.lower():
                self._error = line[line.lower().index("[error]") + 7:].strip()
            m = tunet_jobs.parse_log(line)
            if not m:
                continue
            if self.phase == "train":
                if not self._saving:
                    self.train_status.setText(tr("Step {step} · loss {loss} (average {average}). Stop whenever "
                                                 "it looks right.", step=m["step"], loss=f"{m['loss']:.4f}",
                                                 average=f"{m['average']:.4f}"))
            else:
                self.use_status.setText(tr("Applying: frame {i} of {n}", i=m["done"], n=m["total"]))

    def _on_finished(self, ok: bool):
        phase, stopped = self.phase, self.runner._stopping
        why = (tr("Stopped.") if stopped else tr("Failed: {error}", error=self._error) if self._error
               else tr("Failed. Details are in the log."))
        self.phase = ""
        if phase == "prepare" and ok:
            self.train_status.setText(tr("Starting the training…"))
            self.tick.start()
            self._run("train", self._then)
            return
        if phase == "install":
            if ok:
                tunet_jobs.mark_installed(self.s.engine_dir)
            self.install_status.setText(tr("Installed.") if ok
                                        else tr("The download failed (see the log). Try again."))
        elif phase in ("prepare", "train"):
            self.tick.stop()
            self._show_preview()
            if not ok:
                self.train_status.setText(why)
            elif self._trained():
                self.train_status.setText(tr("Stopped. The model is saved: resume any time, or use it below."))
            else:
                self.train_status.setText(tr("Stopped before the first step: nothing was saved."))
        elif phase == "apply":
            if ok:
                self.use_status.setText("✓ " + tr("Saved {path}", path=self._out))
            else:
                self.use_status.setText(why)
                part = self._out.with_name(self._out.name + ".part")
                QTimer.singleShot(2000, lambda: shutil.rmtree(part, ignore_errors=True))
        elif phase == "export":
            self.use_status.setText("✓ " + tr("Exported to {path}", path=self._out) if ok else why)
        self._update_enabled()
