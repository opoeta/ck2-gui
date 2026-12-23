"""Key tab: clip queue, CorridorKey settings, run/progress, preview."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QPushButton, QRadioButton, QScrollArea, QSlider, QSpinBox, QSplitter,
    QVBoxLayout, QWidget,
)

from . import jobs, raw
from .i18n import N_, tr
from .jobs import Job, RunSettings
from .preview import PreviewPane
from .plat import BACKEND, WRAPPED, notify
from .procs import Cmd, CommandRunner, LogView, ask
from .settings import AppSettings

STATUS_ICON = {"queued": "○", "running": "◉", "done": "✓", "failed": "✗", "cancelled": "■"}
STATUS_COLOR = {"queued": "#d0d0d0", "running": "#7fb0ff", "done": "#6fcf6f",
                "failed": "#ff6b6b", "cancelled": "#e0a040"}
HINT_TEXT = {"none": N_("No hint"), "first": N_("First-frame hint"), "video": N_("Hint video")}
KIND_TEXT = {"frames": N_("image sequence"), "video": N_("video")}
# Keys of the preview's "Show:" list (N_ texts).
OUTPUT_VIEW = {"alpha": N_("Output: Alpha"), "fg": N_("Output: Foreground"),
               "checker": N_("Output: Checkerboard"), "cutout": N_("Output: Cutout")}
WINDOW_PRESETS = [(80, 40), (48, 24), (24, 12), (8, 4), (1, 1)]

WINDOW_RE = jobs.WINDOW_RE
CHUNK_RE = jobs.CHUNK_RE
MLX_RE = re.compile(r"^(Features|Export) (\d+)/(\d+)")
FFMPEG_RE = re.compile(r"frame=\s*(\d+)")
MLX = BACKEND == "mlx"   # MLX port UI (fixed sizes, no EXR)
MPS = BACKEND == "mps"   # official engine on the Apple GPU
PHASES = [
    ("Loading CorridorKey v2", N_("Loading model…")),
    ("Auto VRAM:", None),  # shown verbatim
    ("RVM continuous prepass", N_("Analysing the clip…")),
    ("frozen VFM prepass", N_("Analysing the clip…")),
    ("Hann stage1", N_("Keying…")),
    ("wrote ", N_("Finished")),
]


class DropList(QListWidget):
    paths_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
            self.paths_dropped.emit(paths)
            e.acceptProposedAction()
        else:
            super().dropEvent(e)


def _slider(lo=0, hi=100, val=95) -> tuple[QSlider, QLabel, QWidget]:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    lbl = QLabel(f"{val / 100:.2f}")
    lbl.setMinimumWidth(34)
    s.valueChanged.connect(lambda v: lbl.setText(f"{v / 100:.2f}"))
    lay.addWidget(s, 1)
    lay.addWidget(lbl)
    return s, lbl, w


class KeyTab(QWidget):
    request_setup = Signal()
    jobs_changed = Signal()
    run_started = Signal()
    sent = Signal()  # the cutout went back to the program that opened this window

    def __init__(self, settings: AppSettings, parent=None, host: dict | None = None):
        """host: what cli.ui passes when a plugin opened this window for one clip (cli.ui)."""
        super().__init__(parent)
        self.s, self.host = settings, host
        self._raw: list[Job] = []  # camera RAW that Resolve still has to turn into a movie, the first one now
        self._raw_error = ""
        self._raw_cancel = settings.temp_dir / f"raw_cancel_{os.getpid()}"
        self.raw_runner = CommandRunner(self)
        self.raw_runner.output.connect(self._raw_output)
        self.raw_runner.finished.connect(self._raw_done)
        self.jobs: list[Job] = []
        self.runner = CommandRunner(self)
        self.runner.output.connect(self._on_output)
        self.runner.finished.connect(self._on_job_finished)
        self._run_list: list[Job] = []
        self._cur: Job | None = None
        self._cur_settings: RunSettings | None = None
        self._retry: RunSettings | None = None  # this clip runs again with these (out of memory)
        self._retried: set[int] = set()
        self._oom = False
        self._used_chunk: int | None = None
        self._stop_all = False
        self._linebuf = ""
        self._done_count = 0
        self._loading_job = False
        self.others_working = lambda: ""  # set by the window: name of a busy tab

        self._build_ui()
        self._load_settings()
        if not host:  # the queue belongs to the normal window
            self._load_queue()
        self.jobs_changed.connect(self._save_queue)
        self.setAcceptDrops(True)
        self.refresh_engine()

    # ================================================================ UI

    def _build_ui(self):
        root = QVBoxLayout(self)

        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(
            "background:#4a3a14; color:#ffd27f; padding:8px; border-radius:4px")
        self.banner.setTextFormat(Qt.TextFormat.RichText)
        self.banner.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                            | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.banner.linkActivated.connect(lambda _: self.request_setup.emit())
        root.addWidget(self.banner)
        if self.host:
            row = QHBoxLayout()
            text = QLabel(tr("This clip came from {name}. Adjust it and key it, then send the cutout back.",
                             name=self.host["name"]))
            text.setWordWrap(True)
            self.send_btn = QPushButton(tr("Send to {name}", name=self.host["name"]))
            self.send_btn.setObjectName("primary")
            self.send_btn.setEnabled(False)
            self.send_btn.clicked.connect(self._send)
            row.addWidget(text, 1)
            row.addWidget(self.send_btn)
            root.addLayout(row)

        main = QSplitter(Qt.Orientation.Horizontal)

        # ---------------- left: queue + clip details
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        head = QLabel(f"<b>{tr('Clips')}</b>  <span style='color:#9a9a9a'>"
                      f"{tr('drop videos, image sequences or a batch folder')}</span>")
        head.setWordWrap(True)
        ll.addWidget(head)
        self.list = DropList()
        self.list.setAccessibleName(tr("Clip queue"))
        self.list.paths_dropped.connect(self.add_paths)
        self.list.currentRowChanged.connect(self._select_job)
        ll.addWidget(self.list, 1)
        row = QGridLayout()  # two rows: four translated labels don't fit side by side
        self._idle_btns = []  # not during a run
        for i, (text, fn, always) in enumerate((
                (tr("Add files…"), self._add_files, True), (tr("Add folder…"), self._add_folder, True),
                (tr("Remove clip"), self._remove_selected, False), (tr("Clear"), self._clear, False))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
            if not always:
                self._idle_btns.append(b)
        ll.addLayout(row)
        self._del_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), self.list)
        self._del_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._del_shortcut.activated.connect(self._remove_selected)

        self.clip_box = QGroupBox(tr("Selected clip"))
        cf = QFormLayout(self.clip_box)
        self.clip_info = QLabel(tr("No clip selected"))
        self.clip_info.setWordWrap(True)
        self.clip_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cf.addRow(self.clip_info)
        self.hint_mode = QComboBox()
        self.hint_mode.addItem(tr("No hint – model picks the subject"), "none")
        self.hint_mode.addItem(tr("First-frame matte"), "first")
        self.hint_mode.addItem(tr("Hint video / matte sequence"), "video")
        self.hint_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.hint_mode.currentIndexChanged.connect(self._job_edited)
        cf.addRow(QLabel(tr("Hint:")))
        cf.addRow(self.hint_mode)  # own row: the longest item needs the whole width
        self.hint_path = QLineEdit()
        tip = tr("A hint is a black-and-white matte. White = subject, black = background.")
        self.hint_mode.setToolTip(tip)
        self.hint_path.setToolTip(tip)
        self.hint_path.setAccessibleName(tr("Hint file"))
        self.hint_path.editingFinished.connect(self._job_edited)
        hb = QHBoxLayout()
        hb.addWidget(self.hint_path, 1)
        b = QPushButton(tr("File…"))
        b.setAccessibleName(tr("Choose hint file"))
        b.clicked.connect(self._browse_hint_file)
        hb.addWidget(b)
        b = QPushButton(tr("Folder…"))
        b.setAccessibleName(tr("Choose hint folder"))
        b.clicked.connect(self._browse_hint_dir)
        hb.addWidget(b)
        cf.addRow(tr("Hint file:"), hb)
        self.job_out = QLineEdit()
        self.job_out.setAccessibleName(tr("Output folder for this clip"))
        self.job_out.editingFinished.connect(self._job_edited)
        ob = QHBoxLayout()
        ob.addWidget(self.job_out, 1)
        b = QPushButton("…")
        b.setAccessibleName(tr("Choose output folder"))
        b.clicked.connect(self._browse_job_out)
        ob.addWidget(b)
        cf.addRow(tr("Output:"), ob)
        ll.addWidget(self.clip_box)
        left.setMinimumWidth(340)
        main.addWidget(left)

        # ---------------- middle: settings
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.setContentsMargins(4, 0, 4, 0)

        g = QGroupBox(tr("Hints"))
        f = QFormLayout(g)
        self.hint_q, _, w = _slider(val=95)
        self.hint_q.setToolTip(tr("How much to trust the hint.\n0.95 = clean matte / roto\n"
                                  "0.75 = rough automated hint\n0.50 or less = loose scribble"))
        self.hint_q.setAccessibleName(tr("Hint trust"))
        f.addRow(tr("Hint trust:"), w)
        self.carry = QCheckBox(tr("Reuse the last matte as the next hint"))
        self.carry.setToolTip(tr("On by default. Turn off if your hint video is authoritative "
                                 "and should be used literally on every frame."))
        f.addRow(self.carry)
        self.carry_q, _, w = _slider(val=95)
        self.carry_q.setAccessibleName(tr("Carry trust"))
        f.addRow(tr("Carry trust:"), w)
        self.carry.toggled.connect(self.carry_q.setEnabled)
        if MLX:
            for wdg in (self.hint_q.parentWidget(), self.carry, self.carry_q.parentWidget()):
                f.setRowVisible(wdg, False)
            note = QLabel(tr("The Mac engine always trusts hints at 0.95 and reuses its own "
                             "matte as the next hint. Set the hint per clip on the left."))
            note.setWordWrap(True)
            note.setStyleSheet("color:#9a9a9a")
            f.addRow(note)
        sl.addWidget(g)

        g = QGroupBox(tr("Outputs"))
        f = QFormLayout(g)
        self.out_checks: dict[str, QCheckBox] = {}
        labels = {"alpha": tr("Alpha (matte)"),
                  "fg": tr("Foreground (FG), despilled") if MLX else tr("Foreground (FG), no despill"),
                  "checker": tr("Checkerboard preview"), "cutout": tr("Cutout (premultiplied RGBA)")}
        for key in jobs.ALL_OUTPUTS:
            cb = QCheckBox(labels[key])
            self.out_checks[key] = cb
            f.addRow(cb)
        self.fmt = QComboBox()
        if MLX:
            self.fmt.addItem(tr("Video (H.264, cutout as ProRes 4444)"), "video")
            self.fmt.addItem(tr("16-bit PNG sequences"), "png")
        else:
            self.fmt.addItem(tr("Video (preview quality, no HDR)"), "video")
            self.fmt.addItem(tr("EXR sequences (scene-linear, HDR)"), "exr")
        self.fmt.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        f.addRow(QLabel(tr("Format:")))
        f.addRow(self.fmt)
        self.screen = QComboBox()
        self.screen.addItem(tr("Green screen"), "green")
        self.screen.addItem(tr("Blue screen"), "blue")
        self.screen.setToolTip(tr("Which colour the despill removes"))
        f.addRow(tr("Screen:"), self.screen)
        if not MLX:
            f.setRowVisible(self.screen, False)
        self.exr_dtype = QComboBox()
        self.exr_dtype.addItem(tr("16-bit half float"), "half")
        self.exr_dtype.addItem(tr("32-bit float"), "float")
        f.addRow(tr("EXR bit depth:"), self.exr_dtype)
        self.despill, _, w = _slider(val=50)
        self.despill.setToolTip(tr("Applied to foreground, checkerboard and cutout; the matte is unchanged")
                                if MLX else tr("Applied to checkerboard and cutout only"))
        self.despill.setAccessibleName(tr("Despill"))
        f.addRow(tr("Despill:"), w)
        self.cutout_linear = QCheckBox(tr("Cutout video in linear (not sRGB)"))
        f.addRow(self.cutout_linear)
        if MLX:
            f.setRowVisible(self.exr_dtype, False)
            f.setRowVisible(self.cutout_linear, False)
        self.fmt.currentIndexChanged.connect(self._fmt_changed)
        sl.addWidget(g)

        g = QGroupBox(tr("Output location"))
        f = QFormLayout(g)
        self.out_next = QRadioButton(tr("Next to each clip (out_<name>/)"))
        self.out_custom = QRadioButton(tr("Inside this folder:"))
        grp2 = QButtonGroup(self)
        grp2.addButton(self.out_next)
        grp2.addButton(self.out_custom)
        f.addRow(self.out_next)
        f.addRow(self.out_custom)
        self.out_parent = QLineEdit()
        self.out_parent.setAccessibleName(tr("Folder for all outputs"))
        ob = QHBoxLayout()
        ob.addWidget(self.out_parent, 1)
        b = QPushButton("…")
        b.setAccessibleName(tr("Choose folder for all outputs"))
        b.clicked.connect(self._browse_out_parent)
        ob.addWidget(b)
        f.addRow(ob)
        self.out_custom.toggled.connect(self.out_parent.setEnabled)
        self.out_next.toggled.connect(lambda _: self._refresh_job_out())
        self.out_parent.editingFinished.connect(self._refresh_job_out)
        sl.addWidget(g)
        g = QGroupBox(tr("Image sequences"))
        f = QFormLayout(g)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 240)
        self.fps.setDecimals(3)
        self.fps.setLocale(QLocale.c())  # a point, like every other number here
        f.addRow(tr("Frame rate:"), self.fps)
        self.frame_linear = QCheckBox(tr("Frames are scene-linear (EXR)"))
        self.frame_linear.setToolTip(tr("Without this, EXR frames are treated as display-coded "
                                        "and clipped to 0–1 before keying."))
        if MLX:
            self.frame_linear.setText(tr("EXR frames are scene-linear"))
            self.frame_linear.setToolTip(tr("The Mac engine reads PNG/JPEG only, so EXR frames "
                                            "are converted to 16-bit PNG with the sRGB curve first."))
        f.addRow(self.frame_linear)
        sl.addWidget(g)

        g = QGroupBox(tr("GPU memory"))
        f = QFormLayout(g)
        self.mem_auto = QRadioButton(tr("Automatic (recommended)"))
        self.mem_auto.setToolTip(tr("Picks the settings from the free GPU memory."))
        self.mem_manual = QRadioButton(tr("Manual"))
        grp = QButtonGroup(self)
        grp.addButton(self.mem_auto)
        grp.addButton(self.mem_manual)
        f.addRow(self.mem_auto)
        f.addRow(self.mem_manual)
        self.window = QComboBox()
        for c, st in WINDOW_PRESETS:
            self.window.addItem(tr("Single frame") if c == 1 else tr("{c} frames, step {st}", c=c, st=st),
                                (c, st))
        tip = tr("How many frames the model looks at together, and how far it moves each step. "
                 "Larger = steadier matte, more GPU memory.")
        self.window.setToolTip(tip)
        f.addRow(tr("Temporal window:"), self.window)
        self.low_vram = QCheckBox(tr("Low-memory mode (slower)"))
        self.low_vram.setToolTip(tr("Uses the temp cache instead of GPU memory."))
        f.addRow(self.low_vram)
        self.shared_vram = QCheckBox(tr("Use shared GPU memory"))
        self.shared_vram.setToolTip(tr(
            "When the GPU's own memory is full, keep going in shared GPU memory (system RAM). "
            "Slower, but it doesn't stop.\nOff: running out of GPU memory retries once with "
            "Low-memory mode and a smaller temporal window."))
        f.addRow(self.shared_vram)
        self.mem_manual.toggled.connect(self.window.setEnabled)
        self.mem_manual.toggled.connect(self.low_vram.setEnabled)
        self.model_lbl = QLabel()
        self.model_lbl.setWordWrap(True)
        f.addRow(tr("Model:"), self.model_lbl)
        self.mlx_window = QComboBox()
        self.mlx_window.addItem(tr("4-frame window (steadier)"), 4)
        self.mlx_window.addItem(tr("Single frame (no temporal window)"), 1)
        self.mlx_window.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        f.addRow(tr("Temporal window:"), self.mlx_window)
        self.mlx_fit = QCheckBox(tr("Scale clips to fit the model"))
        self.mlx_fit.setToolTip(tr(
            "The Mac models exist for ≈1280×720 and ≈1536×1024. 1080p/4K (and other "
            "≈1.5:1–2:1 sizes) get scaled down with ffmpeg first; outputs are that size."))
        f.addRow(self.mlx_fit)
        if MPS:
            g.setTitle(tr("Memory (Apple GPU, unified)"))
            self.mem_auto.setToolTip(tr("Picks the settings from the available unified memory."))
        if MLX:
            g.setTitle(tr("Engine (Apple Silicon)"))
            for wdg in (self.mem_auto, self.mem_manual, self.window, self.low_vram):
                f.setRowVisible(wdg, False)
        if MLX or WRAPPED:  # one memory pool on a Mac; Intel has no such switch
            f.setRowVisible(self.shared_vram, False)
        if not MLX:
            for wdg in (self.model_lbl, self.mlx_window, self.mlx_fit):
                f.setRowVisible(wdg, False)
        sl.addWidget(g)

        g = QGroupBox(tr("Range"))
        f = QFormLayout(g)
        self.whole = QCheckBox(tr("Whole clip"))
        f.addRow(self.whole)
        self.nframes = QSpinBox()
        self.nframes.setRange(1, 1_000_000)
        f.addRow(tr("Frame count:"), self.nframes)
        self.start_mode = QComboBox()
        self.start_mode.addItem(tr("From the start"), "begin")
        self.start_mode.addItem(tr("Middle of the clip"), "middle")
        self.start_mode.addItem(tr("Random segment"), "random_middle")
        f.addRow(tr("Segment:"), self.start_mode)
        if MLX:
            f.setRowVisible(self.start_mode, False)  # Mac: always from the start
        self.whole.toggled.connect(lambda on: (self.nframes.setEnabled(not on),
                                               self.start_mode.setEnabled(not on)))
        sl.addWidget(g)

        sl.addStretch()

        scroll.setWidget(sw)
        self.settings_panel = QWidget()
        self.settings_panel.setMinimumWidth(384)
        pl = QVBoxLayout(self.settings_panel)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(QLabel(f"<b>{tr('Settings')}</b>  <span style='color:#9a9a9a'>{tr('for all clips')}</span>"))
        pl.addWidget(scroll, 1)
        main.addWidget(self.settings_panel)

        # ---------------- right: preview
        self.preview = PreviewPane()
        main.addWidget(self.preview)
        main.setStretchFactor(0, 2)
        main.setStretchFactor(1, 0)
        main.setStretchFactor(2, 4)
        main.setSizes([360, 380, 760])

        # ---------------- bottom: run bar + log
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        run = QHBoxLayout()
        self.start_btn = QPushButton("▶  " + tr("Key all clips"))
        self.start_btn.setAccessibleName(tr("Key all clips"))
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.progress.setAccessibleName(tr("Progress"))
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        self.status = QLabel(tr("Ready"))
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(320)
        run.addWidget(self.start_btn)
        run.addWidget(self.stop_btn)
        run.addWidget(self.progress, 1)
        run.addWidget(self.status)
        bl.addLayout(run)
        self.log = LogView()
        self.log.persist("key")
        bl.addWidget(self.log, 1)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.addWidget(main)
        vsplit.addWidget(bottom)
        vsplit.setStretchFactor(0, 4)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([650, 200])
        root.addWidget(vsplit, 1)

        self._select_job(-1)

    # ================================================================ settings

    def _load_settings(self):
        g = self.s.get
        self.hint_q.setValue(g("key/hint_q", 95))
        self.carry.setChecked(g("key/carry", True))
        self.carry_q.setValue(g("key/carry_q", 95))
        self.carry_q.setEnabled(self.carry.isChecked())
        outs = g("key/outputs", None, list) or ["alpha", "fg"]
        for k, cb in self.out_checks.items():
            cb.setChecked(k in outs)
        self.fmt.setCurrentIndex(max(0, self.fmt.findData(g("key/fmt", "video"))))
        self.screen.setCurrentIndex(max(0, self.screen.findData(g("key/screen", "green"))))
        self.mlx_window.setCurrentIndex(max(0, self.mlx_window.findData(g("key/mlx_window", 4))))
        self.mlx_fit.setChecked(g("key/mlx_fit", True))
        self.exr_dtype.setCurrentIndex(max(0, self.exr_dtype.findData(g("key/exr_dtype", "half"))))
        self.despill.setValue(g("key/despill", 100 if MLX else 50))
        self.cutout_linear.setChecked(g("key/cutout_linear", False))
        self.fps.setValue(g("key/fps", 24.0))
        self.frame_linear.setChecked(g("key/frame_linear", False))
        auto = g("key/mem_auto", True)
        self.mem_auto.setChecked(auto)
        self.mem_manual.setChecked(not auto)
        self.window.setCurrentIndex(min(g("key/window", 1), len(WINDOW_PRESETS) - 1))
        self.low_vram.setChecked(g("key/low_vram", False))
        self.shared_vram.setChecked(g("key/shared_vram", True))
        self.window.setEnabled(not auto)
        self.low_vram.setEnabled(not auto)
        whole = g("key/whole", True)
        self.whole.setChecked(whole)
        self.nframes.setValue(g("key/nframes", 100))
        self.start_mode.setCurrentIndex(max(0, self.start_mode.findData(g("key/start_mode", "begin"))))
        self.nframes.setEnabled(not whole)
        self.start_mode.setEnabled(not whole)
        custom = g("key/out_custom", False)
        self.out_custom.setChecked(custom)
        self.out_next.setChecked(not custom)
        self.out_parent.setText(g("key/out_parent", ""))
        self.out_parent.setEnabled(custom)
        self._fmt_changed()

    def save_settings(self):
        st = self.s.set
        st("key/hint_q", self.hint_q.value())
        st("key/carry", self.carry.isChecked())
        st("key/carry_q", self.carry_q.value())
        st("key/outputs", [k for k, cb in self.out_checks.items() if cb.isChecked()])
        st("key/fmt", self.fmt.currentData())
        st("key/screen", self.screen.currentData())
        st("key/mlx_window", self.mlx_window.currentData())
        st("key/mlx_fit", self.mlx_fit.isChecked())
        st("key/exr_dtype", self.exr_dtype.currentData())
        st("key/despill", self.despill.value())
        st("key/cutout_linear", self.cutout_linear.isChecked())
        st("key/fps", self.fps.value())
        st("key/frame_linear", self.frame_linear.isChecked())
        st("key/mem_auto", self.mem_auto.isChecked())
        st("key/window", self.window.currentIndex())
        st("key/low_vram", self.low_vram.isChecked())
        st("key/shared_vram", self.shared_vram.isChecked())
        st("key/whole", self.whole.isChecked())
        st("key/nframes", self.nframes.value())
        st("key/start_mode", self.start_mode.currentData())
        st("key/out_custom", self.out_custom.isChecked())
        st("key/out_parent", self.out_parent.text().strip())

    # The list survives closing the app (and a crash).
    _QUEUE = ("source", "input", "hint_path", "out_dir", "original_input", "roto_dir")

    def _save_queue(self):
        if self.host:
            return
        self.s.set("key/queue", json.dumps([
            {"kind": j.kind, "hint_mode": j.hint_mode, "status": j.status, "note": j.note,
             **{k: str(getattr(j, k)) for k in self._QUEUE if getattr(j, k)}} for j in self.jobs]))

    def _load_queue(self):
        try:
            saved = json.loads(self.s.get("key/queue", "[]"))
        except ValueError:
            return
        for d in saved:
            j = Job(**{k: Path(v) if k in self._QUEUE else v for k, v in d.items()})
            if not j.source.exists() or not j.input.exists():
                self.log.line(tr("{name} was in the queue but the file is gone: {path}", name=j.name,
                                 path=j.input))
                continue
            j.status = "queued" if j.status == "running" else j.status
            self.jobs.append(j)
            self.list.addItem(QListWidgetItem())
            self._paint_item(self.list.count() - 1)
        if self.jobs:
            self.list.setCurrentRow(0)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])
        e.acceptProposedAction()

    def _fmt_changed(self):
        exr = self.fmt.currentData() == "exr"
        self.exr_dtype.setEnabled(exr)
        self.cutout_linear.setEnabled(not exr)

    def run_settings(self) -> RunSettings:
        chunk, stride = self.window.currentData()
        parent = self.out_parent.text().strip()
        s = RunSettings(
            temp_dir=self.s.temp_dir,
            outputs=[k for k, cb in self.out_checks.items() if cb.isChecked()],
            output_format=self.fmt.currentData(),
            exr_dtype=self.exr_dtype.currentData(),
            despill=self.despill.value() / 100,
            cutout_linear=self.cutout_linear.isChecked(),
            hint_quality=self.hint_q.value() / 100,
            carry_hint=self.carry.isChecked(),
            carry_hint_quality=self.carry_q.value() / 100,
            frame_fps=self.fps.value(),
            frame_linear=self.frame_linear.isChecked(),
            auto_memory=self.mem_auto.isChecked(),
            hann_chunk=chunk, hann_stride=stride,
            low_vram=self.low_vram.isChecked(),
            shared_vram=self.shared_vram.isChecked() or MLX or WRAPPED,
            num_frames=-1 if self.whole.isChecked() else self.nframes.value(),
            start_mode=self.start_mode.currentData(),
            out_parent=Path(parent).expanduser() if (self.out_custom.isChecked() and parent)
            else None,
            precision=self.s.precision,
            screen=self.screen.currentData(),
            mlx_window=self.mlx_window.currentData(),
            mlx_fit=self.mlx_fit.isChecked(),
        )
        if self.host:  # what the plugin can use; the host needs the card's memory too
            h = self.host
            s = replace(s, outputs=[*{*s.outputs, *h["outputs"]}], output_format=h["format"], cutout_linear=False,
                        frame_fps=h["fps"], frame_linear=h["linear"], num_frames=h["frames"], start_mode="begin",
                        shared_vram=MLX or WRAPPED)
        return s

    # ================================================================ engine state

    def refresh_engine(self):
        problem = self.s.problem()
        if problem:
            text = tr("{problem} <a href='#'>Open the Setup tab</a> and press "
                      "<b>Install / repair everything</b>.", problem=html.escape(problem))
            self.banner.setText("⚠  " + text.replace("<a href='#'>", "<a href='#' style='color:#ffe2a8'>"))
            self.banner.show()
        else:
            self.banner.hide()
        if not self.runner.running:
            self.start_btn.setEnabled(problem is None)
        if MLX:
            self.model_lbl.setText(tr(jobs.MLX_PRECISION_TEXT[self.s.precision])
                                   + f"  <span style='color:#9a9a9a'>{tr('(change in Setup)')}</span>")

    # ================================================================ queue

    def add_paths(self, paths: list[Path]):
        known = {j.input for j in self.jobs} | {j.source for j in self.jobs} | {j.source for j in self._raw}
        raws = [raw.job(c) for c in raw.clips(paths) if c not in known]
        new = [j for j in jobs.jobs_from_paths(paths) if j.input not in known]
        new += [j for j in raws if j.input.exists()]  # converted earlier
        todo = [j for j in raws if not j.input.exists()]
        if not new and not todo:
            self.log.line(tr("Nothing usable found in what was added (videos: mp4/mov/mkv/avi/webm; "
                             "camera RAW: r3d/braw/arriraw/dng/mxf; image sequences: exr/png/jpg)."))
            return
        self._raw += todo
        if todo and not self.raw_runner.running:
            self._raw_next()
        if new:
            self._add_jobs(new)

    def _add_jobs(self, new: list[Job]):
        if self.host:
            new[0].out_dir = Path(self.host["out"])
        self.jobs.extend(new)
        for j in new:
            item = QListWidgetItem()
            self.list.addItem(item)
            self._paint_item(self.list.count() - 1)
            self.log.line(f"+ {j.name} ({tr(KIND_TEXT[j.kind])}, {tr(HINT_TEXT[j.hint_mode])}"
                          f"{': ' + j.hint_path.name if j.hint_path else ''})")
        if self.runner.running:
            self.log.line(tr("Added to the queue. Press Key all clips again when this run ends."))
        else:
            self.list.setCurrentRow(self.list.count() - len(new))
        self.jobs_changed.emit()

    # ---------------------------------------------------------------- camera RAW

    def _raw_next(self):
        self.stop_btn.setEnabled(bool(self._raw) or self.runner.running)
        if self._raw:
            self._raw_error = ""
            j = self._raw[0]
            self.status.setText(tr("DaVinci Resolve is reading {name}…", name=j.name))
            try:
                self.raw_runner.run([Cmd(raw.command(j, self._raw_cancel))])
            except OSError as e:  # a read-only camera card
                self._raw_error = str(e)
                self._raw_done(False)

    def _raw_output(self, text: str):
        for line in text.splitlines():
            m = raw.LINE_RE.match(line.strip())
            if m and not self.runner.running:
                self.progress.setRange(0, int(m[2]))
                self.progress.setValue(int(m[1]))
            elif not m:
                self.log.line(line)
                if line.startswith("[error] "):
                    self._raw_error = line[8:]

    def _raw_done(self, ok: bool):
        j = self._raw.pop(0)
        if not self.runner.running:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status.setText(tr("Ready"))
        if self._raw_cancel.exists():
            self._raw.clear()
        elif ok and j.input.exists():
            self._add_jobs([j])
        else:
            QMessageBox.warning(self, tr("Can't read {name}", name=j.name),
                                tr("The app reads camera RAW through DaVinci Resolve Studio. Open Resolve with a "
                                   "project, then add the clip again.") + "\n\n" + self._raw_error)
        self._raw_next()

    def stop_raw(self, wait_ms: int = 0):
        """Resolve deletes its temporary timeline itself, so it is asked instead of killed."""
        if self.raw_runner.running:
            self._raw_cancel.touch()
            if wait_ms:
                self.raw_runner.wait(wait_ms)

    # ---------------------------------------------------------------- back to the plugin

    def _send(self):
        j = self.jobs[0]
        made = {k: str(p) for k, p in jobs.expected_outputs(j, self.run_settings()).items() if p.exists()}
        Path(self.host["out"], "ck2_answer.json").write_text(json.dumps(made), encoding="utf-8")
        self.sent.emit()

    def _paint_item(self, row: int):
        j = self.jobs[row]
        item = self.list.item(row)
        extra = f" — {tr(j.note)}" if j.note else ""  # notes are stored as N_ keys
        item.setText(f"{STATUS_ICON[j.status]}  {j.name}    "
                     f"[{tr(KIND_TEXT[j.kind])} · {tr(HINT_TEXT[j.hint_mode])}]{extra}")
        item.setForeground(QBrush(QColor(STATUS_COLOR[j.status])))
        item.setToolTip(str(j.input))

    def job_updated(self, j: Job):
        """Called when another tab (Roto) changed a job's hint or input."""
        if j in self.jobs:
            self._save_queue()
            r = self.jobs.index(j)
            self._paint_item(r)
            if self.list.currentRow() == r:
                self._select_job(r)

    def _add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, tr("Add clips"), self.s.get("key/last_dir", str(Path.home())),
            tr("Video") + " (*.mp4 *.mov *.mkv *.avi *.webm "
            + " ".join(f"*{e}" for e in sorted(raw.RAW_EXT)) + ");;" + tr("All files") + " (*)")
        if files:
            self.s.set("key/last_dir", str(Path(files[0]).parent))
            self.add_paths([Path(f) for f in files])

    def _add_folder(self):
        d = QFileDialog.getExistingDirectory(
            self, tr("Add an image sequence, shot folder or batch folder"),
            self.s.get("key/last_dir", str(Path.home())))
        if d:
            self.s.set("key/last_dir", str(Path(d).parent))
            self.add_paths([Path(d)])

    def _remove_selected(self):
        if self.runner.running:
            return
        rows = sorted({i.row() for i in self.list.selectedIndexes()}, reverse=True)
        for r in rows:
            self.list.takeItem(r)
            del self.jobs[r]
        self._select_job(self.list.currentRow())
        self.jobs_changed.emit()

    def _clear(self):
        if self.runner.running:
            return
        if len(self.jobs) > 1 and not ask(
                self, tr("Clear the queue?"),
                tr("This takes all clips off the queue ({n}). Files on disk are not deleted.", n=len(self.jobs)),
                tr("Clear queue"), tr("Cancel")):
            return
        self.list.clear()
        self.jobs.clear()
        self._select_job(-1)
        self.jobs_changed.emit()

    # ================================================================ selected clip

    def _sel(self) -> Job | None:
        r = self.list.currentRow()
        return self.jobs[r] if 0 <= r < len(self.jobs) else None

    def _select_job(self, row: int):
        j = self.jobs[row] if 0 <= row < len(self.jobs) else None
        self.clip_box.setEnabled(j is not None and not self.runner.running)
        self._loading_job = True
        if j is None:
            self.clip_info.setText(tr("No clip selected"))
            self.hint_mode.setCurrentIndex(0)
            self.hint_path.clear()
            self.job_out.clear()
            self.preview.set_sources([])
        else:
            self.clip_info.setText(f"<b>{html.escape(j.name)}</b><br><span style='color:#9a9a9a'>"
                                   f"{html.escape(str(j.input))}</span>")
            self.hint_mode.setCurrentIndex(self.hint_mode.findData(j.hint_mode))
            self.hint_path.setText(str(j.hint_path) if j.hint_path else "")
            self.hint_path.setEnabled(j.hint_mode != "none")
            self._refresh_job_out()
            self._update_preview(j)
        self._loading_job = False

    def _refresh_job_out(self):
        j = self._sel()
        if not j:
            return
        default = jobs.default_out_dir(j, self.run_settings().out_parent)
        self.job_out.setPlaceholderText(str(default))
        self.job_out.setText(str(j.out_dir) if j.out_dir else "")

    def _job_edited(self):
        if self._loading_job:
            return
        j = self._sel()
        if not j:
            return
        before = (j.hint_mode, j.hint_path, j.out_dir)
        j.hint_mode = self.hint_mode.currentData()
        txt = self.hint_path.text().strip()
        j.hint_path = Path(txt).expanduser() if txt else None
        self.hint_path.setEnabled(j.hint_mode != "none")
        out = self.job_out.text().strip()
        j.out_dir = Path(out).expanduser() if out else None
        if j.hint_mode != "none" and j.hint_path and not j.hint_path.exists():
            self.log.line("[warn] " + tr("Hint file not found: {path}", path=j.hint_path))
        if j.status == "done" and before != (j.hint_mode, j.hint_path, j.out_dir):
            j.status = "queued"  # so the next run does it again
        self._save_queue()
        self._paint_item(self.list.currentRow())
        self._update_preview(j)

    def _browse_hint_file(self):
        j = self._sel()
        if not j:
            return
        mode = self.hint_mode.currentData()
        filt = (tr("Matte image") + " (*.png *.jpg *.jpeg *.exr)" if mode != "video"
                else tr("Hint video") + " (*.mp4 *.mov *.mkv *.avi *.webm)")
        f, _ = QFileDialog.getOpenFileName(self, tr("Hint"), str(j.source.parent),
                                           filt + ";;" + tr("All files") + " (*)")
        if f:
            if mode == "none":
                is_vid = Path(f).suffix.lower() in jobs.VIDEO_EXT
                self.hint_mode.setCurrentIndex(self.hint_mode.findData(
                    "video" if is_vid else "first"))
            self.hint_path.setText(f)
            self._job_edited()

    def _browse_hint_dir(self):
        j = self._sel()
        if not j:
            return
        d = QFileDialog.getExistingDirectory(self, tr("Matte image sequence folder"), str(j.source.parent))
        if d:
            self.hint_mode.setCurrentIndex(self.hint_mode.findData("video"))
            self.hint_path.setText(d)
            self._job_edited()

    def _browse_job_out(self):
        j = self._sel()
        if not j:
            return
        d = QFileDialog.getExistingDirectory(self, tr("Output folder for this clip"),
                                             str(j.source.parent))
        if d:
            self.job_out.setText(d)
            self._job_edited()

    def _browse_out_parent(self):
        d = QFileDialog.getExistingDirectory(self, tr("Put all outputs inside"),
                                             self.out_parent.text() or str(Path.home()))
        if d:
            self.out_parent.setText(d)
            self.out_custom.setChecked(True)
            self._refresh_job_out()

    def _update_preview(self, j: Job, prefer: str | None = None):
        s = self.run_settings()
        src: list[tuple[str, Path, bool]] = [
            (N_("Input"), j.input, j.kind == "frames" and s.frame_linear)]
        if j.hint_mode != "none" and j.hint_path:
            src.append((N_("Hint"), j.hint_path, False))
        found = jobs.find_existing_outputs(jobs.job_out_dir(j, s))
        for key in jobs.ALL_OUTPUTS:
            if key in found:
                p = found[key]
                linear = p.is_dir() and key != "alpha"  # EXR outputs are scene-linear
                src.append((OUTPUT_VIEW[key], p, linear))
        self.preview.set_sources(src, prefer)

    # ================================================================ running

    def _set_running(self, on: bool):
        if self.host:
            self.send_btn.setEnabled(not on and bool(self.jobs) and self.jobs[0].status == "done")
        self.start_btn.setEnabled(not on and self.s.problem() is None)
        self.stop_btn.setEnabled(on or self.raw_runner.running)
        self.settings_panel.setEnabled(not on)
        self.clip_box.setEnabled(not on and self._sel() is not None)
        for b in self._idle_btns:
            b.setEnabled(not on)

    def start(self):
        problem = self.s.problem()
        if problem:
            QMessageBox.warning(self, tr("Engine not ready"),
                                tr("{problem}\nOpen the Setup tab first.", problem=problem))
            return
        if not shutil.which("ffmpeg") or (MLX and not shutil.which("ffprobe")):
            QMessageBox.warning(self, tr("ffmpeg is missing"),
                                tr("ffmpeg is missing. Open the Setup tab and run step 1, Helper tools."))
            return
        s = self.run_settings()
        if not s.outputs:
            QMessageBox.warning(self, tr("No outputs"), tr("Select at least one output."))
            return
        bad = [j.name for j in self.jobs
               if j.hint_mode != "none" and (not j.hint_path or not j.hint_path.exists())]
        if bad:
            QMessageBox.warning(self, tr("Missing hint"),
                                tr("These clips are set to use a hint, but the hint file is missing. "
                                   "Choose a hint file for each, or set Hint to 'No hint':")
                                + "\n" + "\n".join(bad))
            return
        todo = [j for j in self.jobs if j.status != "done"]
        if not todo:
            if not self.jobs:
                QMessageBox.information(self, tr("Nothing to do"),
                                        tr("Add clips first. Drag them into the queue or press Add files."))
                return
            if not ask(self, tr("Key all clips again?"), tr("Every clip in the queue is already keyed."),
                       tr("Key again"), tr("Cancel")):
                return
            todo = list(self.jobs)
        other = self.others_working()
        if other and not ask(
                self, tr("Stop the other job?"),
                tr("{name} is still working and needs the GPU. Stop it and start keying?", name=tr(other)),
                tr("Stop and key"), tr("Cancel")):
            return
        self.save_settings()
        s.temp_dir.mkdir(parents=True, exist_ok=True)
        self._cur_settings = s
        self._retry = None
        self._retried = set()
        self._run_list = todo
        for j in todo:
            j.status, j.note = "queued", ""
        for r in range(len(self.jobs)):
            self._paint_item(r)
        self._stop_all = False
        self._done_count = 0
        self._total = len(todo)
        self._set_running(True)
        self.run_started.emit()
        self._run_next()

    def _run_next(self):
        if self._stop_all or not self._run_list:
            self._all_finished()
            return
        j = self._run_list.pop(0)
        self._cur = j
        j.status = "running"
        self._paint_item(self.jobs.index(j))
        s, self._retry = (self._retry or self._cur_settings), None
        self._oom, self._used_chunk = False, None
        out = jobs.job_out_dir(j, s)
        out.mkdir(parents=True, exist_ok=True)
        eng = self.s.engine_dir
        py = str(jobs.venv_python(eng))
        self.progress.setRange(0, 0)
        self.progress.setFormat("%p%")
        self._phase = tr("Clip {i}/{n}: {name}", i=self._done_count + 1, n=self._total, name=j.name)
        self.status.setText(self._phase + " · " + tr("starting…"))
        self.log.line("═" * 70)
        self.log.line(f"Keying {j.name}  →  {out}")
        self._linebuf = ""
        env = {"TMPDIR": str(s.temp_dir), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if not MLX:
            argv, env = jobs.key_cmd(j, s, eng)
            self.runner.run([Cmd(argv, cwd=eng, env=env)])
            return
        self.status.setText(self._phase + " · " + tr("checking clip…"))
        plan = jobs.mlx_plan(j, s, s.temp_dir)
        if not plan.ok:
            self.log.line(f"[error] {plan.message}")
            j.note = plan.message[:60] + ("…" if len(plan.message) > 60 else "")
            self._on_job_finished(False)
            return
        for n in plan.notes:
            self.log.line(tr("Note: {note}", note=n))
        self._prep_dir = plan.prep_dir
        self._prep_total = plan.frames
        cmds = [Cmd(a) for a in plan.prep]
        cmds.append(Cmd([py, *jobs.build_args_mlx(plan, j, s, eng)], cwd=eng, env=env))
        if plan.prep:
            self.status.setText(self._phase + " · " + tr("preparing frames (ffmpeg)…"))
        self.runner.run(cmds)

    def _on_output(self, text: str):
        self.log.feed(text)
        self._linebuf += text.replace("\r", "\n")
        *lines, self._linebuf = self._linebuf.split("\n")
        for line in lines:
            self._parse_line(line.strip())

    def _parse_line(self, line: str):
        if not line:
            return
        m = MLX_RE.search(line)
        if m:  # Mac engine: "Features i/N" then "Export i/N"
            stage, i, n = m.group(1), int(m.group(2)), int(m.group(3))
            self.progress.setRange(0, 2 * n)
            self.progress.setValue(i if stage == "Features" else n + i)
            self.progress.setFormat(tr("Analysing frames {i}/{n} (%p%)", i=i, n=n) if stage == "Features"
                                    else tr("Keying {i}/{n} (%p%)", i=i, n=n))
            self.status.setText(f"{self._phase} · " + (tr("analysing frames") if stage == "Features"
                                                       else tr("keying + writing")))
            return
        m = FFMPEG_RE.search(line)
        if m and MLX:
            total = getattr(self, "_prep_total", 0)
            self.status.setText(f"{self._phase} · "
                                + (tr("preparing frame {i}/{n}", i=m.group(1), n=total) if total
                                   else tr("preparing frame {i}", i=m.group(1))))
            return
        m = CHUNK_RE.search(line)
        if m:
            self._used_chunk = int(m.group(1))
        if any(w in line.lower() for w in jobs.OOM_WORDS):
            self._oom = True
        m = WINDOW_RE.search(line)
        if m:
            i, n = int(m.group(1)), int(m.group(2))
            self.progress.setRange(0, n)
            self.progress.setValue(i)
            self.progress.setFormat(tr("Temporal window {i}/{n} (%p%)", i=i, n=n))
            if i == n and self._cur_settings and self._cur_settings.low_vram:
                self.progress.setRange(0, 0)
                self.status.setText(self._phase + " · " + tr("stage 2: rendering frames…"))
            else:
                self.status.setText(self._phase + " · " + tr("keying"))
            return
        for needle, label in PHASES:
            if needle in line:
                self.status.setText(f"{self._phase} · {tr(label) if label else line}")
                if needle == "wrote ":
                    self.progress.setRange(0, 1)
                    self.progress.setValue(1)
                return
        if "out of memory" in line.lower() or "insufficient memory" in line.lower():
            self.log.line(
                tr("Tip: out of memory. Choose FP16 or 8-bit in Model precision, or a single-frame "
                   "temporal window.") if MLX else
                tr("Tip: out of memory. Set GPU memory to Manual with a smaller temporal window and "
                   "Low-memory mode, and close other heavy apps.") if WRAPPED else
                tr("Tip: the GPU ran out of memory. Close other GPU apps, or set GPU memory to Manual "
                   "with a smaller temporal window and Low-memory mode."))

    def _on_job_finished(self, ok: bool):
        j = self._cur
        if self._retry_out_of_memory(ok, j):
            return
        self._cur = None
        prep = getattr(self, "_prep_dir", None)
        self._prep_dir = None
        if prep is not None:
            shutil.rmtree(prep, ignore_errors=True)
        if j is None:
            return
        if ok:
            j.status = "done"
        elif self._stop_all:
            j.status = "cancelled"
        else:
            j.status, j.note = "failed", (j.note or N_("see log"))
        self._done_count += 1
        self._paint_item(self.jobs.index(j))
        if self._sel() is j:
            self._update_preview(j, prefer=OUTPUT_VIEW["alpha"])
        self._run_next()

    def _retry_out_of_memory(self, ok: bool, j: Job | None) -> bool:
        """Shared GPU memory off and the clip ran out of memory: run it once more with
        Low-VRAM mode and a smaller window. True if it was queued again."""
        s = self._cur_settings
        if ok or j is None or self._stop_all or not self._oom or s is None or s.shared_vram \
                or MLX or WRAPPED or id(j) in self._retried:
            return False
        used = self._used_chunk or (None if s.auto_memory else s.hann_chunk)
        if used == 1:
            return False  # already as small as it gets
        self._retried.add(id(j))
        self._retry = jobs.with_less_memory(s, used)
        self.log.line(tr("Out of GPU memory: trying {name} again with Low-memory mode and a temporal "
                         "window of {n} frames.", name=j.name, n=self._retry.hann_chunk))
        self._cur = None
        self._run_list.insert(0, j)
        self._run_next()
        return True

    def _all_finished(self):
        done = sum(1 for j in self.jobs if j.status == "done")
        failed = sum(1 for j in self.jobs if j.status == "failed")
        self._set_running(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if not failed and not self._stop_all else 0)
        self.progress.setFormat("%p%")
        if self._stop_all:
            msg = (tr("Stopped. Done: {done}. Failed: {failed}.", done=done, failed=failed) if failed
                   else tr("Stopped. Done: {done}.", done=done))
        else:
            msg = (tr("Finished. Done: {done}. Failed: {failed}.", done=done, failed=failed) if failed
                   else tr("Finished. Done: {done}.", done=done))
        self.status.setText(msg)
        self.log.line(msg)
        self._save_queue()
        notify("CorridorKey 2.0", msg)
        QApplication.alert(QWidget.window(self))  # self.window is a menu here; taskbar flash / dock bounce if the window is in the back
        j = self._sel()
        if j:
            self._update_preview(j, prefer=OUTPUT_VIEW["alpha"])

    def stop(self):
        self.stop_raw()
        self._stop_all = True
        self._run_list = []
        self.status.setText(tr("Stopping… (cleaning up temp files)"))
        self.runner.stop()

    @property
    def busy(self) -> bool:
        return self.runner.running
