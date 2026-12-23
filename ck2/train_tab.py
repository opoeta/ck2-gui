"""Train tab: teach TuNet a look from before / after frames, apply it to clips, export it.

The work is in ck2/tunet (run by the engine's Python); tunet_jobs builds the command lines."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from . import jobs, tunet_jobs
from .procs import Cmd, CommandRunner, LogView

VIDEOS = "Videos (" + " ".join(f"*{e}" for e in sorted(jobs.VIDEO_EXT)) + ")"


def _wrap_label(text: str = "", grey: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if grey:
        label.setStyleSheet("color:#9a9a9a")
    return label


class Preview(QLabel):
    """train.py's preview picture, scaled to whatever room there is."""

    def __init__(self):
        super().__init__("The preview appears here while training.")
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
                self.setText("The preview appears here while training.")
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
        left = QWidget()
        pl = QVBoxLayout(left)

        self.install_btn = QPushButton(f"Install TuNet packages ({tunet_jobs.SIZE})")
        self.install_btn.clicked.connect(self.install)
        pl.addWidget(self.install_btn)
        self.install_status = _wrap_label()
        pl.addWidget(self.install_status)

        g = QGroupBox("1 · Examples")
        f = QFormLayout(g)
        self.original = self._path_row(f, "Original:", "train/original", video=True)
        self.finished_edit = self._path_row(f, "Finished:", "train/finished", video=True)
        self.model = self._path_row(f, "Model folder:", "train/model")
        f.addRow(_wrap_label("Frames pair up by file name. Two videos pair up frame by frame.", grey=True))
        pl.addWidget(g)

        g = QGroupBox("2 · Train")
        f = QFormLayout(g)
        self.resolution = self._combo(f, "Training size:", (512, 1024), "train/resolution", "{} px",
                                      "Size of the tiles the model learns from. 1024 keeps more detail "
                                      "and needs much more GPU memory.")
        self.size = self._combo(f, "Model size:", (64, 128, 256, 512), "train/size", "{}",
                                "A bigger model can learn more, trains slower and needs more GPU memory. "
                                "Start with 64.")
        self.advanced_btn = QPushButton("Advanced ▸")
        self.advanced_btn.setCheckable(True)
        self.advanced_btn.setFlat(True)
        f.addRow(self.advanced_btn)
        self.advanced = QWidget()
        a = QFormLayout(self.advanced)
        a.setContentsMargins(0, 0, 0, 0)
        self.batch = QSpinBox()
        self.batch.setRange(1, 64)
        self.batch.setValue(self.s.get("train/batch", 2))
        self.batch.setToolTip("Tiles per step. Lower it if the GPU runs out of memory.")
        a.addRow("Batch size:", self.batch)
        self.amp = self._check(a, "Mixed precision (less GPU memory)", "train/amp", True)
        self.flip = self._check(a, "Augment: mirror", "train/flip")
        self.affine = self._check(a, "Augment: move, scale and rotate", "train/affine")
        self.gamma = self._check(a, "Augment: vary the original's gamma", "train/gamma")
        self.advanced.setVisible(False)
        self.advanced_btn.toggled.connect(lambda on: (
            self.advanced.setVisible(on), self.advanced_btn.setText("Advanced ▾" if on else "Advanced ▸")))
        f.addRow(self.advanced)
        self.start_btn = QPushButton("Start training")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        f.addRow(self.start_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        f.addRow(self.stop_btn)
        self.train_status = _wrap_label()
        f.addRow(self.train_status)
        pl.addWidget(g)

        g = QGroupBox("3 · Use it")
        f = QFormLayout(g)
        self.source = self._path_row(f, "Clip:", "train/source", video=True)
        self.apply_btn = QPushButton("Apply to clip")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.apply)
        f.addRow(self.apply_btn)
        row = QHBoxLayout()
        self.nuke_btn = QPushButton("Export for Nuke")
        self.nuke_btn.clicked.connect(lambda: self.export("nuke"))
        self.flame_btn = QPushButton("Export for Flame")
        self.flame_btn.clicked.connect(lambda: self.export("flame"))
        row.addWidget(self.nuke_btn)
        row.addWidget(self.flame_btn)
        f.addRow(row)
        self.use_status = _wrap_label()
        f.addRow(self.use_status)
        f.addRow(_wrap_label("TuNet by Thiago Porto, Apache-2.0.", grey=True))
        pl.addWidget(g)
        pl.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(460)

        right = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        self.preview = Preview()
        tl.addWidget(self.preview, 1)
        caption = _wrap_label("Left: original · middle: finished · right: the model's attempt", grey=True)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl.addWidget(caption)
        right.addWidget(top)
        self.log = LogView()
        self.log.persist("train")
        right.addWidget(self.log)
        right.setSizes([600, 200])

        root = QHBoxLayout(self)
        root.addWidget(scroll)
        root.addWidget(right, 1)
        self.model.textChanged.connect(lambda _: self._model_changed())
        self._model_changed()

    def _path_row(self, form: QFormLayout, label: str, key: str, video: bool = False) -> QLineEdit:
        edit = QLineEdit(self.s.get(key, ""))
        edit.editingFinished.connect(lambda: self.s.set(key, edit.text()))
        row = QHBoxLayout()
        row.addWidget(edit, 1)

        def pick(file: bool):
            start = edit.text() or self.model.text()
            path = (QFileDialog.getOpenFileName(self, label.rstrip(":"), start, VIDEOS)[0] if file
                    else QFileDialog.getExistingDirectory(self, label.rstrip(":"), start))
            if path:
                edit.setText(str(Path(path)))
                self.s.set(key, edit.text())
        for text, file in (("Folder…", False), ("Video…", True))[:2 if video else 1]:
            b = QPushButton(text)
            b.setAccessibleName(f"{label} {text}")
            b.clicked.connect(lambda _=False, file=file: pick(file))
            row.addWidget(b)
        form.addRow(label, row)
        return edit

    def _combo(self, form, label, values, key, text, tip) -> QComboBox:
        box = QComboBox()
        for v in values:
            box.addItem(text.format(v), v)
        box.setCurrentIndex(max(0, box.findData(self.s.get(key, values[0]))))
        box.setToolTip(tip)
        form.addRow(label, box)
        return box

    def _check(self, form, text, key, default=False) -> QCheckBox:
        box = QCheckBox(text)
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
        self.install_btn.setEnabled(not busy)
        self.start_btn.setText("Resume training" if trained else "Start training")
        self.start_btn.setEnabled(installed and not busy)
        self.stop_btn.setEnabled(busy)
        if not busy:
            self.stop_btn.setText("Stop")
        for b in (self.apply_btn, self.nuke_btn, self.flame_btn):
            b.setEnabled(installed and trained and not busy)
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
        QMessageBox.information(self, "Train", "The engine's Python isn't set up yet. Open the Setup tab first.")
        return False

    def _gpu_free(self) -> bool:
        if self.key.busy:
            QMessageBox.information(self, "Train", "The Key tab is using the GPU. Wait for it or stop it first.")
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
        self.install_status.setText("Installing…")
        self._run("install", Cmd(tunet_jobs.install_cmd(self.s.engine_dir)))

    def start(self):
        if self.busy or not self._engine_ready():
            return
        paths = [e.text().strip() for e in (self.original, self.finished_edit, self.model)]
        if not all(paths):
            self.train_status.setText("Choose the original frames, the finished frames and a model folder.")
            return
        original, finished, model = map(Path, paths)
        missing = [p for p in (original, finished) if not p.exists()]
        if missing:
            self.train_status.setText(f"{missing[0]} doesn't exist.")
            return
        if model.resolve() in (original.resolve(), finished.resolve()) or model.is_file():
            self.train_status.setText("The model folder must be a folder of its own, not one of the examples.")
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
            self.train_status.setText(f"Can't write to the model folder: {e}")
            return
        self._then = self._cmd(tunet_jobs.train_cmd(engine, model))
        self.train_status.setText("Checking the frames…")
        self._run("prepare", self._cmd(tunet_jobs.prepare_cmd(engine, original, finished, model, res, batch)))

    def apply(self):
        if self.busy or not self._engine_ready():
            return
        source = Path(self.source.text().strip())
        if not self.source.text().strip() or not source.exists():
            self.use_status.setText("Choose a clip or a folder of frames first.")
            return
        out = tunet_jobs.default_output(source.resolve())
        if out.exists() and QMessageBox.question(
                self, "Apply", f"{out} already exists. Replace it?") != QMessageBox.StandardButton.Yes:
            return
        if not self._gpu_free():
            return
        self.s.set("train/source", str(source))
        self._out = out
        self.use_status.setText("Applying…")
        self._run("apply", self._cmd(tunet_jobs.apply_cmd(self.s.engine_dir, self._model_dir(), source, out)))

    def export(self, target: str):
        if self.busy or not self._engine_ready():
            return
        self._out = self._model_dir().resolve() / target
        self.use_status.setText(f"Exporting for {target.title()}…")
        self._run("export", self._cmd(tunet_jobs.export_cmd(self.s.engine_dir, self._model_dir(), target)))

    def stop(self):
        if not self.busy:
            return
        if self.phase == "train" and self.stop_btn.text() == "Stop":
            tunet_jobs.stop_training(self._model_dir())  # it saves first, then ends
            self.stop_btn.setText("Force stop")
            self.train_status.setText("Saving a last checkpoint…")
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
                if self.stop_btn.text() == "Stop":
                    self.train_status.setText(f"Step {m['step']} · loss {m['loss']:.4f} "
                                              f"(average {m['average']:.4f}). Stop whenever it looks right.")
            else:
                self.use_status.setText(f"Applying: frame {m['done']} of {m['total']}")

    def _on_finished(self, ok: bool):
        phase, stopped = self.phase, self.runner._stopping
        why = "Stopped." if stopped else f"Failed: {self._error or 'see the log.'}"
        self.phase = ""
        if phase == "prepare" and ok:
            self.train_status.setText("Starting the training…")
            self.tick.start()
            self._run("train", self._then)
            return
        if phase == "install":
            if ok:
                tunet_jobs.mark_installed(self.s.engine_dir)
            self.install_status.setText("Installed." if ok else "The download failed (see the log). Try again.")
        elif phase in ("prepare", "train"):
            self.tick.stop()
            self._show_preview()
            if not ok:
                self.train_status.setText(why)
            elif self._trained():
                self.train_status.setText("Stopped. The model is saved: resume any time, or use it below.")
            else:
                self.train_status.setText("Stopped before the first step: nothing was saved.")
        elif phase == "apply":
            if ok:
                self.use_status.setText(f"✓ Saved {self._out}")
            else:
                self.use_status.setText(why)
                part = self._out.with_name(self._out.name + ".part")
                QTimer.singleShot(2000, lambda: shutil.rmtree(part, ignore_errors=True))
        elif phase == "export":
            self.use_status.setText(f"✓ Exported to {self._out}" if ok else why)
        self._update_enabled()
