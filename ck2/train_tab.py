"""Train tab: teach TuNet a look from before / after frames, apply it to clips, export it.

The work is in ck2/tunet (run by the engine's Python); tunet_jobs builds the command lines."""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from PySide6.QtCore import QPointF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF, QValidator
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
        if not self._full:
            return
        pix = self._full.scaled(self.size() * self.devicePixelRatioF(), Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(self.devicePixelRatioF())
        p, w = QPainter(pix), pix.deviceIndependentSize().width() / 3  # three columns: train.py's order
        font = p.font()
        font.setPixelSize(10)
        font.setBold(True)
        p.setFont(font)
        for i, name in enumerate((tr("Original"), tr("Finished"), tr("Model's attempt"))):
            r = p.fontMetrics().boundingRect(name.upper()).size()
            p.fillRect(int(i * w) + 8, 8, r.width() + 12, r.height() + 4, QColor(0, 0, 0, 184))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(int(i * w) + 14, 10, r.width() + 4, r.height(), Qt.AlignmentFlag.AlignVCenter, name.upper())
        p.end()
        self.setPixmap(pix)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._scale()


class Rate(ui.Number):
    """The learning rate. The value counts in factors of 1.1 from 1e-4, so the slider's bar is logarithmic."""

    @staticmethod
    def rate(v: float) -> float:
        return float(f"{min(max(1e-4 * 1.1 ** v, 1e-5), 5e-4):.1e}")

    @staticmethod
    def steps(rate: float) -> float:
        return math.log(rate / 1e-4, 1.1)

    def textFromValue(self, v: float) -> str:
        return self._point(f"{self.rate(v):.1e}".replace("e-0", "e-"))

    def valueFromText(self, text: str) -> float:
        try:
            return self.steps(float(text.replace(",", ".")))
        except (ValueError, OverflowError):
            return self.value()

    def validate(self, text: str, pos: int):
        try:
            ok = 1e-5 <= float(text.replace(",", ".")) <= 5e-4
        except ValueError:
            ok = False
        return QValidator.State.Acceptable if ok else QValidator.State.Intermediate, text, pos

    def fixup(self, _text: str) -> str:
        return self.textFromValue(self.value())


class Curve(QWidget):
    """The loss of each step, and its average."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(104)
        self.points: list[tuple[int, float, float]] = []

    def add(self, step: int, loss: float, average: float):
        if self.points and step <= self.points[-1][0]:
            self.points.clear()
        self.points.append((step, loss, average))
        if len(self.points) > 4000:  # a day of training: half of them says the same
            del self.points[:-1:2]
        self.update()

    def clear(self):
        self.points.clear()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = self.rect().adjusted(64, 8, -10, -8)
        p.setPen(QColor(ui.C["line2"]))
        p.setBrush(QColor(ui.C["bg0"]))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QColor(ui.C["t2"]))
        text = lambda y, s: p.drawText(0, y - 8, 56, 16, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, s)  # noqa: E731
        text(box.center().y(), tr("loss"))
        if len(self.points) < 2:
            return
        values = [v for q in self.points for v in q[1:]]
        lo, hi = min(values), max(values)
        text(box.top() + 6, self.locale().toString(hi, "f", 3))
        text(box.bottom() - 6, self.locale().toString(lo, "f", 3))
        first, last = self.points[0][0], self.points[-1][0]
        box.adjust(2, 5, -2, -5)
        x = lambda s: box.left() + (s - first) / (last - first) * box.width()  # noqa: E731
        y = lambda v: box.bottom() - (v - lo) / ((hi - lo) or 1) * box.height()  # noqa: E731
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i, color, width in ((1, ui.C["t3"], 1), (2, ui.C["acc"], 2)):
            p.setPen(QPen(QColor(color), width))
            p.drawPolyline(QPolygonF([QPointF(x(q[0]), y(q[i])) for q in self.points]))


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
        bl.addStretch()
        self.step_lbl = ui.muted(wrap=False)
        self.step_lbl.setFont(ui.mono())
        bl.addWidget(self.step_lbl)
        left.addWidget(bar)
        left.addWidget(ui.line())
        self.preview = Preview()
        self.preview.setObjectName("viewer")
        left.addWidget(self.preview, 1)
        left.addWidget(ui.line())
        self.curve = Curve()
        left.addWidget(self.curve)
        for text in (tr("Left: original · middle: finished · right: the model's attempt · curve: loss per step (blue = average)"),
                     tr("Stop when the attempt looks like the finished frame and the curve is flat. The model is saved, and "
                        "training can go on later.")):
            left.addWidget(ui.line())
            caption = ui.muted(text, note=True)
            caption.setContentsMargins(10, 6, 10, 6)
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
        head = ui.PaneHeader(tr("Train"))
        rl.addWidget(head)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        what = _wrap_label(tr("Retouch a few frames by hand; the app learns it and repeats it on the whole clip."), grey=True)
        what.setContentsMargins(12, 10, 12, 10)
        pl.addWidget(what)
        pl.addWidget(ui.line())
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
        self.resolution = self._combo(f, tr("Training size:"), {512: tr("Normal"), 1024: tr("High (slower)")}, "train/resolution",
                                      tr("Size of the tiles the model learns from. 1024 keeps more detail "
                                         "and needs much more GPU memory."))
        self.advanced = ui.Section(tr("Advanced"), False)
        a = self.advanced.form()
        a.setContentsMargins(0, 2, 0, 0)
        g = self.s.get
        self.size = self._combo(a, tr("Model size:"), {n: str(n) for n in (64, 128, 256, 512)}, "train/size",
                                tr("A bigger model can learn more detail, but trains slower and needs more GPU "
                                   "memory. Start with 64."))
        self.batch = self._number(a, tr("Batch size:"), "train/batch", 2, 1, 64,
                                  tip=tr("Tiles per step. Lower it if the GPU runs out of memory."))
        self.lr = ui.Slider(-25, 17, round(Rate.steps(g("train/lr", 1e-4))), 0, title=tr("Learning rate"), sub=10, field=Rate(1))
        self.lr.title.setToolTip(tr("Lower is slower and steadier. The bar is logarithmic."))
        a.addRow(self.lr)
        self.loss = ui.Combo()
        self.loss.addItem(tr("L1 (color)"), "l1")
        self.loss.addItem(tr("L1 + LPIPS (texture)"), "l1+lpips")
        self.loss.setCurrentIndex(max(0, self.loss.findData(g("train/loss", "l1"))))
        self.loss.setToolTip(tr("What the attempt is compared by. LPIPS also compares textures: sharper, slower and with more "
                                "GPU memory. A trained model keeps the one it started with."))
        a.addRow(ui.label(tr("Loss:")), self.loss)
        self.lpips = ui.Slider(0, 40, round(g("train/lpips", 1.0) * 20), 20, scale=20, sub=5, digits=2, title=tr("LPIPS weight"))
        a.addRow(self.lpips)
        lpips_note = _wrap_label(tr("The first training with LPIPS downloads the VGG-16 network (528 MB)."), grey=True)
        a.addRow(lpips_note)
        self.epoch = self._number(a, tr("Steps per epoch:"), "train/epoch", 500, 100, 2000, 50,
                                  tr("A checkpoint is saved at the end of each epoch."))
        self.overlap = ui.Slider(0, 15, round(g("train/overlap", .25) * 20), 5, scale=20, sub=5, digits=2,
                                 title=tr("Overlap of the tiles"))
        self.overlap.title.setToolTip(tr("More overlap makes more examples out of the same frames."))
        a.addRow(self.overlap)
        self.keep = self._number(a, tr("Checkpoints to keep:"), "train/keep", 4, 1, 20)
        self.every = self._number(a, tr("Preview every:"), "train/every", 35, 5, 500, 5, suffix=" " + tr("steps"))
        self.amp = self._check(a, tr("Mixed precision (less GPU memory)"), "train/amp", True)
        self.flip = self._check(a, tr("Augment: mirror"), "train/flip")
        self.affine = self._check(a, tr("Augment: move, scale and rotate"), "train/affine")
        self.gamma = self._check(a, tr("Augment: vary the original's gamma"), "train/gamma")
        a.addRow(_wrap_label(tr("These count from the moment training starts or resumes."), grey=True))
        f.addRow(self.advanced)

        def texture():
            on = self.loss.currentData() != "l1"
            a.setRowVisible(self.lpips, on)
            a.setRowVisible(lpips_note, on)
        self.loss.currentIndexChanged.connect(lambda _: texture())
        texture()

        f = ui.step(pl, tr("3 · Use it"))
        self.source = self._path_row(f, tr("Clip:"), "train/source", video=True)
        self.queue_btn = QPushButton(tr("Use the clip of the queue"))
        self.queue_btn.setToolTip(tr("The one selected on the Key screen."))
        self.queue_btn.clicked.connect(self._from_queue)
        f.addRow(self.queue_btn)
        self.apply_btn = QPushButton(tr("Apply to clip"))
        self.apply_btn.clicked.connect(self.apply)
        f.addRow(self.apply_btn)
        self.nuke_btn = QPushButton(tr("Export for {app}", app="Nuke"))
        self.nuke_btn.clicked.connect(lambda: self.export("nuke"))
        self.flame_btn = QPushButton(tr("Export for {app}", app="Flame"))
        self.flame_btn.clicked.connect(lambda: self.export("flame"))
        other = ui.Section(tr("Use in another program"), False)
        o = other.form()
        o.setContentsMargins(0, 2, 0, 0)
        o.addRow(ui.Row(self.nuke_btn, self.flame_btn))
        self.use_why = _Status(f)  # why the three buttons above are off
        self.use_status = _Status(f)
        f.addRow(other)
        f.addRow(_wrap_label(tr("TuNet by Thiago Porto, Apache-2.0."), grey=True))
        pl.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rl.addWidget(scroll, 1)
        rl.addWidget(ui.line())
        foot = QWidget()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(12, 10, 12, 12)
        fl.setSpacing(6)
        self.train_status = ui.StatusLine()
        self.train_status.hide()
        self.bar = ui.Bar()
        self.bar.setRange(0, 0)  # training has no end of its own
        self.bar.setAccessibleName(tr("Progress"))
        self.start_btn = QPushButton(tr("Train"))
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(ui.icon("play", ui.C["onacc"], on=ui.C["onacc"]))
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", ui.C["t1"]))
        self.stop_btn.clicked.connect(self.stop)
        for w in (self.train_status, self.bar, ui.Row(self.start_btn, self.stop_btn)):
            fl.addWidget(w)
        rl.addWidget(foot)
        root.addWidget(right)
        ui.align_labels(panel)
        self.model.textChanged.connect(lambda _: self._model_changed())
        self._model_changed()

    def _from_queue(self):
        j = self.key._sel()
        if j:
            self.source.setText(str(j.input))
            self.s.set("train/source", self.source.text())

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
        if key == "train/model":
            self._model_row = [row.itemAt(i).widget() for i in range(row.count())]
        form.addRow(ui.muted(label.rstrip(":："), wrap=False))  # above: a path needs the pane's whole width
        form.addRow(row)
        return edit

    def _combo(self, form, label, values: dict, key, tip) -> QComboBox:
        box = ui.Combo()
        for v, text in values.items():
            box.addItem(text, v)
        box.setCurrentIndex(max(0, box.findData(self.s.get(key, next(iter(values))))))
        box.setToolTip(tip)
        box.setAccessibleName(label.rstrip(":："))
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

    def _number(self, form, label, key, default, lo, hi, step=1, tip="", suffix="") -> QSpinBox:
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        box.setValue(self.s.get(key, default))
        box.setToolTip(tip)
        box.setAccessibleName(label.rstrip(":："))
        lbl = ui.label(label)
        lbl.setToolTip(tip)
        form.addRow(lbl, box)
        return box

    def _say(self, kind: str, text: str):
        self.train_status.set(kind, text)
        self.train_status.setVisible(bool(text))

    def _options(self) -> dict:
        """write_config's, from the screen."""
        return dict(resolution=self.resolution.currentData(), size=self.size.currentData(), batch_size=self.batch.value(),
                    lr=Rate.rate(self.lr.value()), loss=self.loss.currentData(), lpips_weight=self.lpips.value() / 20,
                    epoch=self.epoch.value(), overlap=self.overlap.value() / 20, keep=self.keep.value(), preview=self.every.value(),
                    **{k: getattr(self, k).isChecked() for k in ("amp", "flip", "affine", "gamma")})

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
        """A folder with a checkpoint resumes, with the settings it was trained with."""
        if self._trained():
            saved = tunet_jobs.read_config(self._model_dir())
            for box, section, name in ((self.size, "model", "model_size_dims"), (self.resolution, "data", "resolution"),
                                       (self.loss, "training", "loss")):
                i = box.findData(saved.get(section, {}).get(name))
                if i >= 0:
                    box.setCurrentIndex(i)
            for box, section, name, steps in (
                    (self.batch, "training", "batch_size", int), (self.lr, "training", "lr", Rate.steps),
                    (self.lpips, "training", "lambda_lpips", lambda v: v * 20), (self.epoch, "training", "iterations_per_epoch", int),
                    (self.overlap, "data", "overlap_factor", lambda v: v * 20), (self.keep, "saving", "keep_last_checkpoints", int),
                    (self.every, "logging", "preview_batch_interval", int)):
                v = saved.get(section, {}).get(name)
                if isinstance(v, (int, float)):
                    box.setValue(steps(v))
        self.preview.load(None)
        self.curve.clear()
        self.step_lbl.setText("")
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
        for w in self._model_row:  # what runs works in this folder
            w.setEnabled(not busy)
        self.bar.setVisible(busy)
        if not busy:
            self._saving = False
            self.stop_btn.setText(tr("Stop"))
        for b in (self.apply_btn, self.nuke_btn, self.flame_btn):
            b.setEnabled(installed and trained and not busy)
        self.use_why.setText("" if trained or busy else
                             tr("Train a model, or choose the folder of a trained one, to use it."))
        # these can't change once the model has weights
        for w in (self.size, self.loss):
            w.setEnabled(not busy and not (trained and bool(tunet_jobs.read_config(d))))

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
            self._say("warn", tr("Choose the original frames, the finished frames and a model folder."))
            return
        original, finished, model = map(Path, paths)
        missing = [p for p in (original, finished) if not p.exists()]
        if missing:
            self._say("warn", tr("{path} doesn't exist.", path=missing[0]))
            return
        if model.resolve() in (original.resolve(), finished.resolve()) or model.is_file():
            self._say("warn", tr("The model folder must be a folder of its own, not one of the examples."))
            return
        if not self._gpu_free():
            return
        o = self._options()
        for key, value in (("original", paths[0]), ("finished", paths[1]), ("model", paths[2]), ("batch", o["batch_size"]),
                           ("lpips", o["lpips_weight"]), ("every", o["preview"]),
                           *((k, o[k]) for k in ("resolution", "size", "lr", "loss", "epoch", "overlap", "keep", "amp", "flip",
                                                 "affine", "gamma"))):
            self.s.set(f"train/{key}", value)
        engine, res, batch = self.s.engine_dir, o["resolution"], o["batch_size"]
        try:
            tunet_jobs.write_config(model, original, finished, **o)
        except OSError as e:
            self._say("err", tr("The model folder could not be written: {error}", error=e))
            return
        self._then, self._dir = self._cmd(tunet_jobs.train_cmd(engine, model)), model
        self._say("run", tr("Checking the frames…"))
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
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.use_status.setText(str(e))
            return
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
            tunet_jobs.stop_training(self._dir)  # it saves first, then ends
            self._saving = True
            self.stop_btn.setText(tr("Force stop"))
            self._say("run", tr("Saving a last checkpoint…"))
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
                self.curve.add(m["step"], m["loss"], m["average"])
                values = dict(step=m["step"], loss=f"{m['loss']:.4f}", average=f"{m['average']:.4f}")
                self.step_lbl.setText(tr("Step {step} · loss {loss} (average {average})", **values))
                if not self._saving:
                    self._say("run", tr("Step {step} · loss {loss} (average {average}). Stop whenever "
                                        "it looks right.", **values))
            else:
                self.use_status.setText(tr("Applying: frame {i} of {n}", i=m["done"], n=m["total"]))

    def _on_finished(self, ok: bool):
        phase, stopped = self.phase, self.runner._stopping
        why = (tr("Stopped.") if stopped else tr("Failed: {error}", error=self._error) if self._error
               else tr("Failed. Details are in the log."))
        self.phase = ""
        if phase == "prepare" and ok:
            self._say("run", tr("Starting the training…"))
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
                self._say("err", why)
            elif self._trained():
                self._say("ok", tr("Stopped. The model is saved: resume any time, or use it below."))
            else:
                self._say("halt", tr("Stopped before the first step: nothing was saved."))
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
