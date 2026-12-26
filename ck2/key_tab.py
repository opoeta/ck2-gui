"""Key screen: clip queue, viewer, the settings of CorridorKey, and the run with its result."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QLocale, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox,
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QMenu, QPushButton, QRadioButton, QScrollArea, QSlider, QStackedWidget, QStyle,
    QStyledItemDelegate, QTabBar, QVBoxLayout, QWidget,
)

from . import jobs, raw, tools, ui
from .check import SENSITIVITY, judge
from .fine import FinePanel, Refiner, check_text, picture
from .i18n import N_, tr
from .jobs import Job, RunSettings
from .licenses import LicenseRow
from .preview import Check, Info, Media, PreviewPane, Src, _frames, frame_args, is_still
from .plat import BACKEND, WRAPPED, notify
from .procs import Cmd, CommandRunner, KeptEngine, LogView, ask
from .remove_tab import Frames
from .screen_panel import ScreenPanel
from .raw_dialog import RawDialog, Reader as RawReader
from .settings import AppSettings
from .ui import C

# Icon and text of a clip's state: never colour alone.
STATUS = {"queued": ("queue", N_("Queued")), "running": ("run", N_("Keying")), "done": ("ok", N_("Keyed")),
          "changed": ("warn", N_("Settings changed")),  # keyed, but not with the settings of now
          "empty": ("warn", N_("Came out empty")), "part": ("warn", N_("Keyed, only a part")),
          "failed": ("err", N_("Failed")), "cancelled": ("halt", N_("Stopped"))}
HINT_TEXT = {"none": N_("No hint"), "first": N_("First-frame hint"), "video": N_("Hint video")}
KIND_TEXT = {"frames": N_("image sequence"), "video": N_("video")}
# Keys of the preview's "Show:" list (N_ texts).
OUTPUT_VIEW = {"alpha": N_("Output: Alpha"), "fg": N_("Output: Foreground"),
               "checker": N_("Output: Checkerboard"), "cutout": N_("Output: Cutout")}
TEST_VIEW = {"alpha": N_("Test: Alpha"), "fg": N_("Test: Foreground"),
             "checker": N_("Test: Checkerboard"), "cutout": N_("Test: Cutout")}
FINE_VIEW = {"cutout": N_("Adjusted: Cutout"), "alpha": N_("Adjusted: Alpha")}
# What the program that opened the window gets back: (format, how it comes back), by the name its plugin gives.
_PRORES = N_("ProRes 4444 video with alpha")
_TRACK = N_("Keyed clip on the first free track above; the original is disabled")
HOST_TEXT = {
    "Nuke": (N_("EXR sequences, in the script's working space"),
             N_("Two Reads (foreground and matte) joined by Copy and Premult")),
    "Flame": (N_("EXR sequences, scene-linear"), N_("Two new clips next to the original: foreground and matte")),
    "DaVinci Resolve": (_PRORES, _TRACK),
    "Premiere": (_PRORES, _TRACK),
    "Photoshop": (N_("16-bit PNG with transparency"), N_("New layer above the original, or a mask on a copy of it")),
    "After Effects": (_PRORES, N_("Keyed layer above the original, with the same trim, transform and effects; "
                                  "the original is hidden")),
}
WINDOW_PRESETS = [(80, 40), (48, 24), (24, 12), (8, 4), (1, 1)]

WINDOW_RE = jobs.WINDOW_RE
CHUNK_RE = jobs.CHUNK_RE
MLX_RE = re.compile(r"^(Features|Export) (\d+)/(\d+)")
FFMPEG_RE = re.compile(r"frame=\s*(\d+)")
MLX = BACKEND == "mlx"   # MLX port UI (fixed sizes, no EXR)
MPS = BACKEND == "mps"   # official engine on the Apple GPU
FINE = not MLX           # the Mac port hands out a foreground that is despilled already: nothing to work on
REFINE_RE = re.compile(r"^refine (\d+)/(\d+)")
CHECK_RE = re.compile(r"^check (\d+)/(\d+)\s*$", re.M)
PHASES = [
    ("waiting for another key", N_("Waiting: another key is using the GPU. This one starts by itself after it.")),
    ("Loading CorridorKey v2", N_("Loading model…")),
    ("Auto VRAM:", N_("Fitting to the GPU's memory…")),
    ("RVM continuous prepass", N_("Analysing the clip…")),
    ("frozen VFM prepass", N_("Analysing the clip…")),
    ("Hann stage1", N_("Keying…")),
    ("wrote ", N_("Finished")),
]


def clock(s: float) -> str:
    m, s = divmod(int(s), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m}:{s:02d}"


def blue_screen(im: QImage | None) -> bool:
    """A guess from the row's small picture: a third of it is much more blue than red or green.
    shortcut: a deep blue sky counts too, which only shows a note; read the hint's outside if it ever decides more."""
    if im is None or im.isNull():
        return False
    im = im.scaled(32, 18)
    px = [im.pixelColor(x, y) for x in range(32) for y in range(18)]
    return sum(c.blue() > 40 and c.blue() > 1.4 * max(c.red(), c.green()) for c in px) > len(px) / 3


class DropList(QListWidget):
    paths_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def setCurrentRow(self, row: int):
        """Qt's own keeps the rows of before selected: Remove clip would then take those too."""
        self.selectionModel().setCurrentIndex(self.model().index(row, 0), QItemSelectionModel.SelectionFlag.ClearAndSelect)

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

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Space) or e.text().upper() in tuple("123FNTVX"):
            e.ignore()  # the viewer's keys: a list of one column has no use for them
        else:
            super().keyPressEvent(e)


class ClipRow(QStyledItemDelegate):
    """One clip of the queue: picture, name, frames and hint, state as icon and text."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab

    def sizeHint(self, option, index):
        return QSize(120, 59)

    def paint(self, p: QPainter, option, index):
        tab, r = self.tab, QRectF(option.rect)
        if index.row() >= len(tab.jobs):
            return
        j = tab.jobs[index.row()]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        sel = bool(option.state & QStyle.StateFlag.State_Selected) or index.row() == tab.list.currentRow()
        if sel:
            p.fillRect(r, QColor(C["bg3"]))
            p.fillRect(QRectF(r.left(), r.top(), 2, r.height()), QColor(C["acc"]))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            p.fillRect(r, QColor(C["bg2"]))
        frames, im = tab.clip_data(j)[:2]
        th = QRectF(r.left() + 12, r.center().y() - 21.5, 76, 43)
        p.fillRect(th, QColor("#000000"))
        if im is not None:
            s = max(th.width() / im.width(), th.height() / im.height())
            w, h = th.width() / s, th.height() / s
            p.drawImage(th, im, QRectF((im.width() - w) / 2, (im.height() - h) / 2, w, h))
        p.setPen(QColor(255, 255, 255, 26))
        p.drawRect(th.adjusted(0.5, 0.5, -0.5, -0.5))
        x, w = th.right() + 10, r.right() - 10 - th.right() - 10
        bold = QFont(option.font)
        bold.setWeight(QFont.Weight.DemiBold)
        small = QFont(option.font)
        small.setPixelSize(11)
        p.setFont(bold)
        fm = p.fontMetrics()
        p.setPen(QColor(C["t1"]))
        p.drawText(QRectF(x, r.top() + 7, w, 16), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(j.name, Qt.TextElideMode.ElideMiddle, int(w)))
        p.setFont(small)
        fm = p.fontMetrics()
        p.setPen(QColor(C["t2"]))
        p.drawText(QRectF(x, r.top() + 23, w, 15), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(tab.clip_meta(j, frames), Qt.TextElideMode.ElideRight, int(w)))
        icon, text = tab.clip_state(j)
        col = ui.STATE_COLOR[icon]
        p.drawPixmap(QRectF(x, r.top() + 40, 12, 12).toRect(), ui.pixmap(icon, col, 36))
        p.setPen(QColor(col))
        p.drawText(QRectF(x + 16, r.top() + 38, w - 16, 15), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(text, Qt.TextElideMode.ElideRight, int(w) - 16))
        p.restore()


def _with_button(field: QWidget, *buttons: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(4)
    row.addWidget(field, 1)
    for b in buttons:
        row.addWidget(b)
    return row


class KeyTab(QWidget):
    request_setup = Signal()
    request_hint = Signal(object)  # Job: make its hint on the Mask screen
    log_wanted = Signal()          # something failed: the log should be on screen
    jobs_changed = Signal()
    run_started = Signal()
    now = Signal(str)  # what runs, how far it is and how long it still takes, for the bar at the bottom
    sent = Signal()  # the cutout went back to the program that opened this window

    def __init__(self, settings: AppSettings, parent=None, host: dict | None = None):
        """host: what cli.ui passes when a plugin opened this window for one clip (cli.ui)."""
        super().__init__(parent)
        self.s, self.host = settings, host
        self._since, self._told = 0.0, {}
        self._ended = ""  # how the last run ended, while nothing runs
        self._measured = (0, 0)  # frames of the check that runs
        self._clock = QTimer(self, interval=1000)  # the time under the bar, while something runs
        self._clock.timeout.connect(self._show_time)
        self._began = self._part = 0.0
        self._ends, self._seen = 0.0, (0, 0)
        if host:
            self._teller = QTimer(self, interval=500)
            self._teller.timeout.connect(self._tell_host)
            self._teller.start()
        self._raw: list[Job] = []  # camera RAW that Resolve still has to turn into a movie, the first one now
        self._raw_error = ""
        self._raw_ask: list[Path] = []  # camera RAW whose part, size and colour the user still has to choose
        self._raw_dlg: RawDialog | None = None
        self._raw_info: RawReader | None = None
        self._spans: dict[str, list[int]] | None = None
        self._raw_cancel = settings.temp_dir / f"raw_cancel_{os.getpid()}"
        self.raw_runner = CommandRunner(self)
        self.raw_runner.output.connect(self._raw_output)
        self.raw_runner.finished.connect(self._raw_done)
        self.jobs: list[Job] = []
        self.runner = CommandRunner(self)
        self.runner.output.connect(self._on_output)
        self.runner.finished.connect(self._on_job_finished)
        self.test_runner = CommandRunner(self)  # "Test this frame"
        self.test_runner.output.connect(self._test_output)
        self.test_runner.finished.connect(self._test_step)
        self.kept = KeptEngine(self)  # the engine for tests, open between them
        self.kept.output.connect(self._test_output)
        self.kept.finished.connect(self._test_step)
        self.hinter = CommandRunner(self)  # the hint from the screen's colour
        self.hinter.output.connect(self._hint_output)
        self.hinter.finished.connect(self._hint_made)
        self._hint_job: tuple[Job, Path] | None = None
        self._test: dict | None = None      # the test that is running
        self._test_job: Job | None = None   # whose result the viewer still offers
        self._test_srcs: list[Src] = []
        self.refiner = Refiner(self)
        self.refiner.log.connect(lambda t: self.log.feed(t))
        self.prover = CommandRunner(self)  # is there anybody in the matte: before the run says it went well
        self.prover.output.connect(lambda t: self._proof.append(t))
        self.prover.finished.connect(lambda _: self._job_ended(True))
        self._proof: list[str] = []
        self.checker = CommandRunner(self)  # looks for frames to check, after the key: it holds nothing up
        self.checker.output.connect(self._check_output)
        self.checker.finished.connect(self._checked)
        self._check: tuple[Job, float] | None = None  # the clip it is on, since when
        self._check_todo: list[Job] = []
        self._disks: dict[int, dict] = {}   # what jobs.refine_disk found, until something is written
        self._applying = False  # the run writes adjusted files now, it doesn't key
        self._apply_only = False
        self._not_applied: list[str] = []
        self.preview_files: set[Path] = set()
        self._clipboard: dict | None = None  # copied adjustments
        self._test_dir = settings.temp_dir / f"ck2_test_{os.getpid()}"
        self.media = Media(self)
        self._clips: dict[Path, list] = {}  # clip -> [frames, small picture]
        self._run_list: list[Job] = []
        self._cur: Job | None = None
        self._cur_settings: RunSettings | None = None
        self._retry: RunSettings | None = None  # this clip runs again with these (out of memory)
        self._retried: set[int] = set()
        self._oom = False
        self._used_chunk: int | None = None
        self._engine_at = jobs.Progress()
        self._stop_all = False
        self._linebuf = ""
        self._done_count = 0
        self._loading_job = False
        self._running = False
        self._last: Job | None = None  # keyed last
        self._total = 0
        self._out_use = False
        self._fail: tuple[str, bool] | None = None  # clip that failed, and whether memory ran out
        self.others_working = lambda: ""  # set by the window: name of a busy tab

        self._build_ui()
        self._load_settings()
        if not host:  # the queue belongs to the normal window
            self._load_queue()
        self.jobs_changed.connect(self._save_queue)
        self.jobs_changed.connect(self._queue_changed)
        self._queue_changed()
        self.setAcceptDrops(True)
        self.refresh_engine()

    # ================================================================ UI

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.banner_box = QFrame()
        self.banner_box.setObjectName("banner")
        bl = QHBoxLayout(self.banner_box)
        bl.setContentsMargins(12, 7, 12, 7)
        bl.setSpacing(10)
        ic = QLabel()
        ic.setPixmap(ui.pixmap("warn", "#F2D58A", 48))
        ic.setScaledContents(True)
        ic.setFixedSize(16, 16)
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setTextFormat(Qt.TextFormat.RichText)
        self.banner.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                            | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.banner.linkActivated.connect(lambda _: self.request_setup.emit())
        bl.addWidget(ic)
        bl.addWidget(self.banner, 1)
        root.addWidget(self.banner_box)
        if self.host:
            box = QFrame()
            box.setObjectName("hostbanner")
            hl = QHBoxLayout(box)
            hl.setContentsMargins(12, 7, 12, 7)
            hl.setSpacing(10)
            ic = QLabel()
            ic.setPixmap(ui.pixmap("plug", "#D6E7FF", 48))
            ic.setScaledContents(True)
            ic.setFixedSize(16, 16)
            text = QLabel(tr("Opened by <b>{name}</b>. This clip came from {name}: adjust it, key it and send it "
                             "back. Closing the window cancels.", name=html.escape(self.host["name"])))
            text.setWordWrap(True)
            hl.addWidget(ic)
            hl.addWidget(text, 1)
            root.addWidget(box)

        body = QHBoxLayout()
        body.setSpacing(0)
        root.addLayout(body, 1)
        left = QVBoxLayout()  # the log opens under the queue and the viewer; the inspector keeps its height
        left.setSpacing(0)
        body.addLayout(left, 1)
        top = QHBoxLayout()
        top.setSpacing(0)
        left.addLayout(top, 1)

        # ---------------- left: the queue
        self.queue_pane = QWidget()
        ql = QVBoxLayout(self.queue_pane)
        ql.setContentsMargins(0, 0, 0, 0)
        ql.setSpacing(0)
        head = ui.PaneHeader(tr("Clips"))
        self.count_lbl = ui.muted(wrap=False)
        head.lay.addWidget(self.count_lbl)
        head.lay.addStretch()
        self._idle_btns = []  # not during a run
        for icon, tip, fn in (("trash", tr("Remove clip") + " (Delete)", self._remove_selected),
                              ("clear", tr("Clear queue"), self._clear)):
            b = ui.IconButton(icon, tip)
            b.clicked.connect(fn)
            b.setVisible(not self.host)  # a plugin sent one clip, and gets one back
            head.lay.addWidget(b)
            self._idle_btns.append(b)
        ql.addWidget(head)
        self.list = DropList()
        self.list.setAccessibleName(tr("Clip queue"))
        self.list.setItemDelegate(ClipRow(self))
        self.list.setMouseTracking(True)
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setAcceptDrops(not self.host)
        self.list.paths_dropped.connect(self.add_paths)
        self.list.currentRowChanged.connect(self._select_job)
        self.list.itemSelectionChanged.connect(self._actions)  # "Apply" is for all the selected clips
        if FINE:
            self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.list.customContextMenuRequested.connect(self._queue_menu)
        drop = QWidget()
        dl = QVBoxLayout(drop)
        dl.setContentsMargins(12, 12, 12, 12)
        box = QFrame()
        box.setObjectName("drop")
        bx = QVBoxLayout(box)
        bx.setContentsMargins(14, 18, 14, 18)
        bx.setSpacing(8)
        pic = QLabel()
        pic.setPixmap(ui.pixmap("folderplus", C["t2"], 60))
        pic.setScaledContents(True)
        pic.setFixedSize(20, 20)
        bx.addWidget(pic, 0, Qt.AlignmentFlag.AlignHCenter)
        txt = QLabel(tr("The queue is empty.\nDrop clips here or on the viewer."))
        txt.setWordWrap(True)
        txt.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        bx.addWidget(txt)
        dl.addWidget(box)
        dl.addStretch()
        self.queue_stack = QStackedWidget()
        self.queue_stack.addWidget(drop)
        self.queue_stack.addWidget(self.list)
        ql.addWidget(self.queue_stack, 1)
        ql.addWidget(ui.line())
        foot = QHBoxLayout()
        foot.setContentsMargins(10, 8, 10, 8)
        foot.setSpacing(6)
        nat = QKeySequence.SequenceFormat.NativeText
        self.add_btn = QPushButton(tr("Add files…"))
        self.add_btn.setIcon(ui.icon("plus", C["t1"]))
        self.add_btn.setToolTip(QKeySequence("Ctrl+O").toString(nat))
        self.add_btn.clicked.connect(self._add_files)
        b = ui.IconButton("folderplus", tr("Add folder…") + f" ({QKeySequence('Ctrl+Shift+O').toString(nat)})")
        b.clicked.connect(self._add_folder)
        foot.addWidget(self.add_btn, 1)
        foot.addWidget(b)
        if self.host:
            self.add_btn.hide()
            b.hide()
            foot.setContentsMargins(0, 0, 0, 0)
        ql.addLayout(foot)
        self._del_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), self.list)
        self._del_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._del_shortcut.activated.connect(self._remove_selected)
        top.addWidget(self.queue_pane)  # the main window takes it out, to show it on Mask and Remove too
        self.queue_line = ui.line(vertical=True)
        top.addWidget(self.queue_line)

        # ---------------- middle: the viewer
        self.preview = PreviewPane(self.media)
        self.preview.add_files.connect(self._add_files)
        self.preview.add_folder.connect(self._add_folder)
        self.preview.test_frame.connect(self.test_frame)
        self.preview.test_marks.connect(self.test_marks)
        self.preview.strip.marked.connect(self._mark)
        self.preview.refine = self._draw_fine
        self.preview.seen.connect(self._check_seen)
        self.preview.span_end.connect(self._span_end)
        self.preview.span_drop.connect(self._span_drop)
        self.preview.strip.ranged.connect(self._span_drag)
        self.preview.range_btns.setVisible(not self.host)
        self.preview.moved.connect(self._show_span)  # how long the clip is comes later than the clip
        self.preview.color_picked.connect(lambda c: self.screen_panel.pick(c))
        QApplication.instance().focusChanged.connect(self._let_go)
        top.addWidget(self.preview, 1)
        self.log = LogView()
        self.log.persist("key")
        self.log_panel = ui.LogPanel(self.log)
        left.addWidget(self.log_panel)
        body.addWidget(ui.line(vertical=True))

        # ---------------- right: inspector (what changes the result) and delivery (where it goes)
        self.insp_pane = QWidget()
        il = QVBoxLayout(self.insp_pane)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(0)
        head = ui.PaneHeader(tr("Inspector"))
        self.clip_info = ui.Elided(mode=Qt.TextElideMode.ElideMiddle)
        self.clip_info.setObjectName("muted")
        self.clip_info.setAlignment(Qt.AlignmentFlag.AlignRight)
        head.lay.addWidget(self.clip_info, 1)
        head.lay.setContentsMargins(12, 0, 12, 0)
        il.addWidget(head)
        self.tabs, self.pages = QTabBar(), QStackedWidget()  # what the engine does, what is done after it, what is written
        self.tabs.setAccessibleName(tr("Parts of the inspector"))
        self.tabs.setExpanding(True)
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self._dots: dict[str, QLabel] = {}
        cols: dict[str, QVBoxLayout] = {}

        def page(key: str, title: str, body: QWidget):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(body)
            self.pages.addWidget(scroll)
            i = self.tabs.addTab(title)
            self.tabs.setTabData(i, key)
            self._dots[key] = dot = QLabel()
            dot.setFixedSize(8, 8)
            dot.setScaledContents(True)
            self.tabs.setTabButton(i, QTabBar.ButtonPosition.RightSide, dot)
            dot.hide()

        def column(key: str, title: str):
            w = QWidget()
            cols[key] = lay = QVBoxLayout(w)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)
            page(key, title, w)

        self.sections: dict[str, ui.Section] = {}
        self._clip_widgets: list[QWidget] = []  # about the selected clip only

        def collapsible(key: str, title: str, lay: QVBoxLayout, open: bool = False) -> ui.Section:
            g = ui.Section(title, bool(self.s.get(f"ui/sec_{key}", open, typ=bool)))
            g.toggled.connect(lambda on, k=key: self.s.set(f"ui/sec_{k}", on))
            self.sections[key] = g
            lay.addWidget(g)
            return g

        def section(key: str, title: str, open: bool, on: str = "key"):
            g = collapsible(key, title, cols[on], open)
            return g, g.form()

        column("key", tr("Keyer"))
        if FINE:
            self.fine = FinePanel(collapsible)
            self._check_hand = False  # the user opened or closed "Frames to check": it stays like that
            self.fine.check.head.clicked.connect(lambda: setattr(self, "_check_hand", True))
            self.fine.changed.connect(self._fine_changed)
            self.fine.copied.connect(self._copy_fine)
            self.fine.marked.connect(self._mark)
            self.fine.unmarked.connect(lambda: self._mark(None))
            level = self.s.get("key/check_level", "medium")
            self.fine.level.set(level if level in SENSITIVITY else "medium")
            self.fine.check_level.connect(self._check_level)
            self.fine.check_go.connect(self.preview.goto)
            self.fine.check_next.connect(lambda: self.preview.step_check(1))
            self.fine.check_seen.connect(lambda: self._check_seen(self.preview.frame))
            self.fine.check_run.connect(self._check_asked)
            self.preview.moved.connect(self.fine.check_at)
            page("fine", tr("Fine adjust"), self.fine)
        column("out", tr("Output"))

        def note(text: str) -> QLabel:
            return ui.muted(text, note=True)

        def lab(text: str) -> QLabel:
            return ui.label(text, 104)

        if MLX:  # elsewhere the despill is live, in the fine adjust
            g, f = section("key", tr("Keyer"), True)
            self.despill = w = ui.Slider(0, 100, 50, 100, scale=100)
            self.despill.setToolTip(tr("Applied to foreground, checkerboard and cutout; the matte is unchanged"))
            self.despill.setAccessibleName(tr("Despill"))
            f.addRow(lab(tr("Despill:")), w)
            self.screen = ui.Combo()
            self.screen.addItem(tr("Green screen"), "green")
            self.screen.addItem(tr("Blue screen"), "blue")
            self.screen.setToolTip(tr("Which colour the despill removes"))
            f.addRow(lab(tr("Screen:")), self.screen)

        g, f = section("range", tr("Ranges"), False)
        self.span = Frames(tr("Range"))
        self.span.setToolTip(tr("Only the frames of the ranges are keyed. I starts one at the frame on screen, O ends it, D "
                                "removes it. There can be several."))
        self.span.asked.connect(self._span_end)
        self.span.changed.connect(lambda: self._set_range(*self.span.value()))
        f.addRow(self.span)
        self.span_note = ui.muted()
        f.addRow(self.span_note)
        self.whole = QPushButton(tr("Whole clip"))
        self.whole.clicked.connect(lambda: self._set_spans([]))
        f.addRow(self.whole)
        g.setVisible(not self.host)  # a plugin says itself how much it wants
        self._clip_widgets += [self.span, self.whole]

        g, f = section("hint", tr("Hint (optional)"), False)
        self.hint_mode = ui.Combo()
        for mode, text in HINT_TEXT.items():
            self.hint_mode.addItem(tr(text), mode)
        self.hint_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.hint_mode.setAccessibleName(tr("Hint type"))
        self.hint_mode.currentIndexChanged.connect(self._job_edited)
        f.addRow(note(tr("Use one when the key takes the wrong thing or comes out empty.")))
        f.addRow(lab(tr("Type")), self.hint_mode)
        self.hint_path = QLineEdit()
        tip = tr("A hint is a black-and-white matte. White = subject, black = background.")
        self.hint_mode.setToolTip(tip)
        self.hint_path.setToolTip(tip)
        self.hint_path.setAccessibleName(tr("Hint file"))
        self.hint_path.setPlaceholderText(tr("Hint file or folder"))
        self.hint_path.editingFinished.connect(self._job_edited)
        b1 = ui.IconButton("file", tr("Choose hint file"))
        b1.clicked.connect(self._browse_hint_file)
        b2 = ui.IconButton("folder", tr("Choose hint folder"))
        b2.clicked.connect(self._browse_hint_dir)
        f.addRow(_with_button(self.hint_path, b1, b2))
        self.hint_q = w = ui.Slider(0, 100, 95, scale=100)
        self.hint_q.setToolTip(tr("How much to trust the hint.\n0.95 = clean matte / roto\n"
                                  "0.75 = rough automated hint\n0.50 or less = loose scribble"))
        self.hint_q.setAccessibleName(tr("Hint trust"))
        f.addRow(lab(tr("Hint trust:")), w)
        self.carry = QCheckBox(tr("Reuse the last matte as the next hint"))
        self.carry.setToolTip(tr("On by default. Turn off if your hint video is authoritative "
                                 "and should be used literally on every frame."))
        ui.Wrap(self.carry)
        f.addRow(self.carry)
        self.carry_q = w = ui.Slider(0, 100, 95, scale=100)
        self.carry_q.setAccessibleName(tr("Carry trust"))
        lbl = lab(tr("Carry trust:"))
        lbl.setContentsMargins(22, 0, 0, 0)
        f.addRow(lbl, w)
        self.carry.toggled.connect(lambda _: self._lock())
        if MLX:
            for wdg in (self.hint_q, self.carry, self.carry_q):
                f.setRowVisible(wdg, False)
            f.addRow(note(tr("The Mac engine always trusts hints at 0.95 and reuses its own "
                             "matte as the next hint.")))
        self.hint_link = QPushButton(tr("Make or redo the hint on the Mask screen"))
        self.hint_link.setObjectName("quiet")
        self.hint_link.setIcon(ui.icon("hint", C["acc"]))
        self.hint_link.clicked.connect(lambda: self._sel() and self.request_hint.emit(self._sel()))
        ui.Wrap(self.hint_link)
        self.screen_btn = QPushButton(tr("Make the hint from the screen's colour"))
        self.screen_btn.setObjectName("quiet")
        self.screen_btn.setIcon(ui.icon("brush", C["acc"]))
        self.screen_btn.setToolTip(tr("No AI, in seconds. For a green or blue screen all around the subject; with "
                                      "other things in the picture use the Mask screen."))
        self.screen_btn.clicked.connect(self._screen_open)
        ui.Wrap(self.screen_btn)
        self.screen_panel = ScreenPanel()
        self.screen_panel.hide()
        self.screen_panel.changed.connect(self._screen_show)
        self.screen_panel.asked.connect(self._screen_make)
        self.screen_panel.closed.connect(self._screen_close)
        f.addRow(self.hint_link)
        if FINE:  # drawn by the same process as the fine adjust
            f.addRow(self.screen_btn)
            f.addRow(self.screen_panel)
        # the whole section is about the selected clip's hint, also the two trust values kept for all clips
        self._clip_widgets += [self.hint_mode, self.hint_path, b1, b2, self.hint_link, self.screen_btn,
                               self.hint_q, self.carry]

        g, f = section("memory", tr("GPU memory"), False)
        self.mem_auto = QRadioButton(tr("Automatic (recommended)"))
        self.mem_auto.setToolTip(tr("Picks the settings from the free GPU memory."))
        self.mem_manual = QRadioButton(tr("Manual"))
        grp = QButtonGroup(self)
        grp.addButton(self.mem_auto)
        grp.addButton(self.mem_manual)
        f.addRow(self.mem_auto)
        f.addRow(self.mem_manual)
        self.window = ui.Combo()
        for c, st in WINDOW_PRESETS:
            self.window.addItem(tr("Single frame") if c == 1 else tr("{n} frames", n=c),
                                (c, st))
        tip = tr("How many frames the model looks at together, and how far it moves each step. "
                 "Larger = steadier matte, more GPU memory.")
        self.window.setToolTip(tip)
        f.addRow(lab(tr("Temporal window:")), self.window)
        self.low_vram = QCheckBox(tr("Low-memory mode (slower)"))
        self.low_vram.setToolTip(tr("Uses the temp cache instead of GPU memory."))
        ui.Wrap(self.low_vram)
        f.addRow(self.low_vram)
        self.shared_vram = QCheckBox(tr("Use shared GPU memory"))
        self.shared_vram.setToolTip(tr(
            "When the GPU's own memory is full, keep going in shared GPU memory (system RAM). "
            "Slower, but it doesn't stop.\nOff: running out of GPU memory retries once with "
            "Low-memory mode and a smaller temporal window."))
        ui.Wrap(self.shared_vram)
        f.addRow(self.shared_vram)
        self.mem_manual.toggled.connect(self.window.setEnabled)
        self.mem_manual.toggled.connect(self.low_vram.setEnabled)
        self.model_lbl = QLabel()
        self.model_lbl.setWordWrap(True)
        f.addRow(lab(tr("Model:")), self.model_lbl)
        self.mlx_window = ui.Combo()
        self.mlx_window.addItem(tr("4-frame window (steadier)"), 4)
        self.mlx_window.addItem(tr("Single frame (no temporal window)"), 1)
        self.mlx_window.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        f.addRow(lab(tr("Temporal window:")), self.mlx_window)
        self.mlx_fit = QCheckBox(tr("Scale clips to fit the model"))
        self.mlx_fit.setToolTip(tr(
            "The Mac models exist for ≈1280×720 and ≈1536×1024. 1080p/4K (and other "
            "≈1.5:1–2:1 sizes) get scaled down with ffmpeg first; outputs are that size."))
        ui.Wrap(self.mlx_fit)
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

        g, f = section("raw", tr("Camera RAW (R3D, BRAW)"), False)
        g.setVisible(raw.reader(Path("x.r3d")) is not None and not self.host)
        self.raw_btn = QPushButton(tr("Choose the part…"))
        self.raw_btn.setToolTip(tr("Which frames of the camera RAW to use, and in which size and color. "
                                   "The clip in the queue is replaced."))
        self.raw_btn.clicked.connect(self._raw_again)
        f.addRow(self.raw_btn)

        g, f = section("outputs", tr("Outputs"), True, "out")
        self.out_checks: dict[str, QCheckBox] = {}
        labels = {"alpha": tr("Alpha"),
                  "fg": tr("Foreground (FG), despilled") if MLX else tr("Foreground (FG), no despill"),
                  "checker": tr("Checkerboard preview"), "cutout": tr("Cutout (RGBA, straight alpha)")}
        for key in jobs.ALL_OUTPUTS:
            cb = QCheckBox(labels[key])
            self.out_checks[key] = cb
            ui.Wrap(cb)
            f.addRow(cb)
        if FINE:
            for key in ("alpha", "fg"):
                self.out_checks[key].setEnabled(False)
            f.addRow(note(tr("The alpha and the foreground are what the fine adjust works on: they are always kept.")))
        self.exr_dtype = ui.Combo()
        self.exr_dtype.addItem(tr("16-bit half float"), "half")
        self.exr_dtype.addItem(tr("32-bit float"), "float")
        f.addRow(lab(tr("EXR bit depth:")), self.exr_dtype)
        self.cutout_linear = QCheckBox(tr("Cutout video in linear (not sRGB)"))
        ui.Wrap(self.cutout_linear)
        f.addRow(self.cutout_linear)
        if MLX:
            f.setRowVisible(self.exr_dtype, False)
            f.setRowVisible(self.cutout_linear, False)
        self.job_out = QLineEdit()
        self.job_out.setAccessibleName(tr("Output folder for this clip"))
        self.job_out.editingFinished.connect(self._job_edited)
        b = ui.IconButton("folder", tr("Choose output folder"))
        b.clicked.connect(self._browse_job_out)
        f.addRow(lab(tr("This clip's folder")), _with_button(self.job_out, b))
        self._clip_widgets += [self.job_out, b]

        if FINE:
            g, f = section("refined", tr("Adjusted files"), True, "out")
            g.set_summary(tr("Suffix {suffix}", suffix="_refined"))
            f.addRow(note(tr("The fine adjust writes new files, with {suffix} in the name, next to the engine's. "
                             "The engine's files are never changed.", suffix="_refined")))
            self.deliver = QCheckBox(tr("Give the adjusted file to the program that opened this window"))
            ui.Wrap(self.deliver)
            f.addRow(self.deliver)
            self.deliver.setVisible(bool(self.host))

        g, f = section("frames", tr("Image sequences"), False, "out")
        self.fps = ui.Number(2, 1)
        self.fps.setRange(1, 240)
        self.fps.setLocale(QLocale.c())  # a point, like every other number here
        f.addRow(lab(tr("Frame rate:")), self.fps)
        self.frame_linear = QCheckBox(tr("Frames are scene-linear (EXR)"))
        self.frame_linear.setToolTip(tr("Without this, EXR frames are treated as display-coded "
                                        "and clipped to 0–1 before keying."))
        if MLX:
            self.frame_linear.setText(tr("EXR frames are scene-linear"))
            self.frame_linear.setToolTip(tr("The Mac engine reads PNG/JPEG only, so EXR frames "
                                            "are converted to 16-bit PNG with the sRGB curve first."))
        ui.Wrap(self.frame_linear)
        f.addRow(self.frame_linear)

        row = QVBoxLayout()  # the engine keys every clip: its licence is told once, under its settings
        row.setContentsMargins(26, 10, 12, 10)
        row.addWidget(LicenseRow(self, "engine"))
        cols["key"].addLayout(row)
        for lay in cols.values():
            lay.addStretch()
            ui.align_labels(lay.parentWidget())
        self.tabs.currentChanged.connect(self._tab_changed)
        il.addWidget(self.tabs)
        il.addWidget(ui.line())
        il.addWidget(self.pages, 1)

        # ---------------- delivery: always in view under the inspector
        box = QFrame()
        box.setObjectName("deliver")
        dv = QVBoxLayout(box)
        dv.setContentsMargins(0, 0, 0, 12)
        dv.setSpacing(8)
        dh = QHBoxLayout()
        dh.setContentsMargins(12, 0, 12, 0)
        dh.setSpacing(5)
        t = ui.head(tr("Delivery"))
        t.setFixedHeight(29)
        dh.addWidget(t)
        dh.addStretch()
        dv.addLayout(dh)
        dv.addWidget(ui.line())
        inner = QVBoxLayout()
        inner.setContentsMargins(12, 0, 12, 0)
        inner.setSpacing(8)
        dv.addLayout(inner)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.fmt = ui.Combo()
        if MLX:
            self.fmt.addItem(tr("Video (H.264, cutout as ProRes 4444)"), "video")
            self.fmt.addItem(tr("16-bit PNG sequences"), "png")
        else:
            self.fmt.addItem(tr("MP4 video (light, 8-bit)"), "video")
            self.fmt.addItem(tr("EXR sequence (best quality)"), "exr")
            self.fmt.setToolTip(tr("Video: preview quality, no HDR.\nEXR: image sequences, scene-linear, with HDR."))
        self.fmt.setAccessibleName(ui.label(tr("Format:")).text())
        self.fmt.currentIndexChanged.connect(self._fmt_changed)
        self.out_where = ui.Combo()  # data: None = next to each clip, a path, or "…" = choose one
        self.out_where.setAccessibleName(tr("Output folder"))
        self.out_where.addItem(tr("Next to each clip"), None)
        self.out_where.setItemData(0, tr("In a folder beside the clip: out_ and the clip's name"), Qt.ItemDataRole.ToolTipRole)
        self.out_where.addItem(tr("Choose a folder…"), "…")
        self.out_where.activated.connect(self._out_where_picked)
        for cb in (self.fmt, self.out_where):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
        if self.host:
            ic = QLabel()
            ic.setPixmap(ui.pixmap("plug", C["t1"], 48))
            ic.setScaledContents(True)
            ic.setFixedSize(16, 16)
            dh.addWidget(ic)
            dh.addWidget(QLabel(self.host["name"]))
            fmt_text, back = HOST_TEXT.get(self.host["name"], ("", ""))
            if not fmt_text:  # a program this version doesn't know by name
                fmt_text = (N_("EXR sequences, scene-linear") if self.host.get("format") == "exr" else _PRORES)
            rows = [(tr("Format:"), tr(fmt_text))] + ([(tr("Comes back as"), tr(back))] if back else [])
            for r, (name, value) in enumerate(rows):
                v = QLabel(value)
                v.setWordWrap(True)
                grid.addWidget(ui.label(name), r, 0, Qt.AlignmentFlag.AlignTop)
                grid.addWidget(v, r, 1)
        else:
            grid.addWidget(ui.label(tr("Format:")), 0, 0)
            grid.addWidget(self.fmt, 0, 1)
            grid.addWidget(ui.label(tr("Folder:")), 1, 0)
            grid.addWidget(self.out_where, 1, 1)
        inner.addLayout(grid)
        self.alert = QFrame()
        self.alert.setObjectName("alert")
        al = QHBoxLayout(self.alert)
        al.setContentsMargins(8, 8, 8, 8)
        al.setSpacing(8)
        ic = QLabel()
        ic.setPixmap(ui.pixmap("err", C["err"], 48))
        ic.setScaledContents(True)
        ic.setFixedSize(16, 16)
        self.alert_text = QLabel()
        self.alert_text.setWordWrap(True)
        self.alert_text.setTextFormat(Qt.TextFormat.RichText)
        self.alert_text.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                                | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.alert_text.linkActivated.connect(self._open_memory)
        al.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        al.addWidget(self.alert_text, 1)
        self.alert.hide()
        inner.addWidget(self.alert)
        self.status_line = ui.StatusLine(tr("Ready"))
        self.status_line.setMinimumHeight(34)
        self.status = self.status_line.text  # the text; the icon beside it tells the same state
        self.status.setAccessibleName(tr("Status"))
        inner.addWidget(self.status_line)
        self.mark_btn = QPushButton(tr("Mark the subject on the Mask screen"))  # what to do about an empty matte
        self.mark_btn.setIcon(ui.icon("hint", C["t1"]))
        self.mark_btn.clicked.connect(lambda: self.request_hint.emit(self._marks_job))
        self.mark_btn.hide()
        inner.addWidget(self.mark_btn)
        pr = QHBoxLayout()
        pr.setSpacing(10)
        self.progress = ui.Bar()
        self.progress.setAccessibleName(tr("Progress"))
        self.progress.setFormat("%p%")
        self.progress_txt = ui.muted(note=True, wrap=False)
        self.progress.changed.connect(lambda t: (self.progress_txt.setText(t), self.progress_txt.setVisible(bool(t))))
        self.progress_txt.hide()
        pr.addWidget(self.progress, 1)
        pr.addWidget(self.progress_txt)
        pr.addStrut(self.progress_txt.sizeHint().height())  # the delivery doesn't jump when the text appears
        inner.addLayout(pr)
        self.time_lbl = ui.muted(note=True, wrap=False)
        self.time_lbl.hide()
        inner.addWidget(self.time_lbl)
        nat_run = QKeySequence("Ctrl+Return").toString(nat)
        self.start_btn = QPushButton(tr("Key and send") if self.host else tr("Key all clips"))
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(ui.icon("send" if self.host else "play", C["onacc"], on=C["onacc"]))
        self.start_btn.setToolTip((tr("Keys the clip and sends the result to {name}", name=self.host["name"])
                                   if self.host else tr("Key all clips")) + f" ({nat_run})")
        self.start_btn.clicked.connect(lambda: self.start())
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", C["t1"]))
        self.stop_btn.setToolTip("Esc")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.open_btn = QPushButton(tr("Open folder"))
        self.open_btn.setIcon(ui.icon("folder", C["t1"]))
        self.open_btn.setToolTip(tr("Open folder"))
        self.open_btn.setAccessibleName(tr("Open folder"))
        self.open_btn.clicked.connect(self._open_out)
        self.open_btn.hide()
        acts = QHBoxLayout()
        acts.setSpacing(8)
        acts.addWidget(self.stop_btn)
        acts.addWidget(self.open_btn)
        if self.host:
            self.start_btn.setProperty("big", True)
            inner.addWidget(self.start_btn)
            self.send_btn = QPushButton(tr("Send the finished result"))
            self.send_btn.setToolTip(tr("Sends {name} the cutout that already exists, without keying again",
                                        name=self.host["name"]))
            self.send_btn.setEnabled(False)
            self.send_btn.clicked.connect(self._send_asked)
            acts.addWidget(self.send_btn, 1)
        else:
            acts.addWidget(self.start_btn, 1)
        inner.addLayout(acts)
        il.addWidget(box)
        body.addWidget(self.insp_pane)

        for w in (self.fps, self.hint_q, self.carry_q, *([self.despill] if MLX else [])):
            w.valueChanged.connect(self._settings_changed)
        for w in (self.mem_auto, self.carry, self.cutout_linear, self.frame_linear, self.mlx_fit,
                  *self.out_checks.values()):
            w.toggled.connect(self._settings_changed)
        for w in (self.fmt, self.exr_dtype, self.window, self.mlx_window, *([self.screen] if MLX else [])):
            w.currentIndexChanged.connect(self._settings_changed)
        self._widths()
        if FINE:
            self.sections["frames3"].toggled.connect(self._show_marks)
            ctx = Qt.ShortcutContext.WidgetWithChildrenShortcut
            for keys, fn in (("Ctrl+Z", self.fine.undo), ("Ctrl+Shift+Z", lambda: self.fine.undo(redo=True)),
                             ("Ctrl+Shift+C", self._copy_fine), ("Shift+T", self.test_marks),
                             *((f"Shift+{k + 1}", lambda k=k: self._mark(k, self.preview.frame)) for k in range(3))):
                QShortcut(QKeySequence(keys), self, context=ctx).activated.connect(fn)
        self._select_job(-1)

    def _widths(self):
        """Below 1400 px (1280x720, or a full-HD screen at 150 %) the side panes are narrower."""
        small = QWidget.window(self).width() < 1400  # self.window is the frames list
        self.queue_pane.setFixedWidth(232 if small else 264)
        self.insp_pane.setFixedWidth(304 if small else 320)
        self.open_btn.setText("" if small else tr("Open folder"))  # room for the button beside it
        self.preview.set_small(small)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._widths()

    def keyPressEvent(self, e):
        if not self.preview.key(e):
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self._let_go()
        super().keyReleaseEvent(e)

    def _let_go(self, *_):
        """What is held ends with the key, and with the focus: a key let go in another window isn't heard here."""
        self.preview.hold_before(False)
        self.preview.hold_near(False)

    def _settings_changed(self, *_):
        self._summaries()
        for r in range(len(self.jobs)):
            self._say_item(r)
        self.list.viewport().update()
        self._actions()
        if not self._running and self._test is None and not self.raw_runner.running:
            self._idle_status()

    def _outdated(self, j: Job) -> bool:
        """Keyed with other settings than the ones on screen. shortcut: a clip keyed before the app kept
        its settings counts as up to date."""
        return j.status == "done" and bool(j.made) and j.made != jobs.recipe(j, self.run_settings())

    def _summaries(self):
        """What a closed section of the inspector holds."""
        j, s = self._sel(), self.sections
        if MLX:
            s["key"].set_summary(f"{tr('Despill')} {self.despill.text()}")
        else:
            self._dot("key", "warn" if j and self._outdated(j) else "", tr("Something changed that needs a new key"))
            self._dot("fine", "acc" if j and j.refine else "", tr("This clip has adjustments"))
        s["hint"].set_summary(tr(HINT_TEXT[j.hint_mode]) if j else "")
        outs = [ui.after_colon(tr(OUTPUT_VIEW[k])) for k, cb in self.out_checks.items() if cb.isChecked()]
        s["outputs"].set_summary(" · ".join(o[:1].upper() + o[1:] for o in outs))
        s["frames"].set_summary(f"{self.fps.value():g} fps")
        s["raw"].set_summary(self._raw_summary(j))
        s["memory"].set_summary("" if MLX else tr("Automatic") if self.mem_auto.isChecked() else tr("Manual"))
        s["range"].set_summary(self._spans_text(j) if j and j.spans else tr("Whole clip"))

    # ================================================================ the queue's rows

    def clip_data(self, j: Job) -> list:
        """[frames, small picture, size, numbers the sequence skips, warning] of a clip: asked for once, painted
        when they arrive."""
        m = self._clips.get(j.input)
        if m is None:
            m = self._clips[j.input] = [0, None, (0, 0), 0, ""]

            def pictured(im):
                m[1] = im
                self._note_blue()
                self.list.viewport().update()

            def known(inf: Info | None):
                if inf:
                    m[0], m[2] = inf.n, (inf.w, inf.h)
                    m[4] = self._tiny(j)
                    m[3], which = jobs.missing_frames(inf.frames or [])
                    if m[3]:
                        m[4] = tr("{name}: the sequence skips frames ({which}). The result has no gap there, so it "
                                  "gets out of step with the original.", name=j.name, which=which)
                    self.media.thumb(j.input, j.kind == "frames" and self.frame_linear.isChecked(),
                                     inf.n // 2, 86, pictured)
                elif shutil.which("ffprobe"):
                    m[4] = tr("This file could not be read: {path}. Check that it still exists.", path=j.input)
                if m[4]:
                    self.log.line("[warn] " + m[4])
                    if not self._running and self._test is None:
                        self._idle_status()
                self.list.viewport().update()
            self.media.info(j.input, known)
        return m

    def _tiny(self, j: Job) -> str:
        """Measured: with 301 x 169 and 302 x 170 the engine kept a strip of the background; from 320 x 180 on it didn't."""
        w, h = self.clip_data(j)[2]
        return tr("{name} is only {w} × {h} pixels. In a picture this small the key can keep part of the background: "
                  "enlarge the clip first.", name=j.name, w=w, h=h) if 0 < min(w, h) < 180 else ""

    def _dot(self, tab: str, color: str, tip: str):
        d = self._dots[tab]
        d.setVisible(bool(color))
        if color:
            d.setPixmap(ui.pixmap("diamond" if color == "warn" else "spot", C[color], 48))
            d.setToolTip(tip)

    def _note_blue(self):
        """The despill takes green out until it is told that the screen is blue."""
        if FINE:
            j = self._sel()
            self.fine.blue.setVisible(bool(j and j.refine.get("screen") != "blue" and blue_screen(self.clip_data(j)[1])))

    def clip_meta(self, j: Job, frames: int) -> str:
        kind = tr(KIND_TEXT["frames"]) if j.kind == "frames" and j.hint_mode == "none" else tr(HINT_TEXT[j.hint_mode])
        count = tr("1 frame") if frames == 1 else tr("{n} frames", n=frames) if frames else ""
        span = j.raw_choice[1]
        part = self._part_of(j, frames)
        if part:
            count = tr("{n} of {total} frames", n=part, total=frames)
        if j.span:
            count = self._spans_text(j, frames)
        elif span:
            total = self._raw_spans().get(str(j.source), [0, 0, 0])[2]
            count = tr("frames {a}–{b} of {total}", a=span[0], b=span[1], total=total) if total else \
                tr("frames {a}–{b}", a=span[0], b=span[1])
        if self.clip_data(j)[3]:
            count = tr("{n} frames, {missing} missing", n=frames, missing=self.clip_data(j)[3])
        return " · ".join(x for x in (count, tr("with fine adjust") if j.refine else kind) if x)

    @staticmethod
    def _spans_text(j: Job, frames: int = 0) -> str:
        if len(j.spans) > 1:
            return tr("{n} ranges", n=len(j.spans)) + ", " + (
                tr("{n} of {total} frames", n=sum(b - a + 1 for a, b in j.spans), total=frames) if frames else
                ", ".join(f"{a + 1}–{b + 1}" for a, b in j.spans))
        a, b = (x + 1 for x in j.span)
        return tr("frames {a}–{b} of {total}", a=a, b=b, total=frames) if frames else tr("frames {a}–{b}", a=a, b=b)

    def _part_of(self, j: Job, frames: int) -> int:
        """How many frames were keyed, if that isn't the whole clip; else 0."""
        made = [] if self.host else j.made or []  # a plugin says itself how much it wants
        n = int(made[made.index("--num_frames") + 1]) if j.status == "done" and "--num_frames" in made else 0
        return n if n < frames and not j.span else 0  # a range is what was asked for

    def _is_empty(self, j: Job) -> bool:
        return j.status == "done" and (j.empty or bool(FINE and (self._disk(j)["check"] or {}).get("empty")))

    def _was_empty(self, j: Job) -> bool:
        """Files of an earlier key are there, black from start to end: on screen they would pass for this clip's result."""
        return bool(FINE and j.status not in ("done", "running") and (self._disk(j)["check"] or {}).get("empty"))

    def clip_state(self, j: Job) -> tuple[str, str]:
        icon, text = STATUS["changed" if self._outdated(j) else "empty" if self._is_empty(j) else
                            "part" if self._part_of(j, self.clip_data(j)[0]) else j.status]
        text = tr(text)
        now = self._applying and j is self._cur
        if now:
            icon, text = "run", tr("Applying")
        if (now or j.status == "running") and self.progress.maximum() > 0:
            text += f" {100 * self.progress.value() // self.progress.maximum()}%"
        return icon, text

    def _queue_changed(self):
        self._clips = {j.input: self._clips[j.input] for j in self.jobs if j.input in self._clips}
        self.queue_stack.setCurrentIndex(1 if self.jobs else 0)
        self.count_lbl.setText(str(len(self.jobs)) if self.jobs else "")
        if self._check and self._check[0] not in self.jobs:
            self._hold_check()
        self._actions()
        if not self._running and self._test is None:
            self._idle_status()

    def _lead(self, mark: bool):
        """The blue button is the next step: after an empty result that is marking, not the same key again."""
        self.mark_btn.setVisible(mark)
        for b, on, icon in ((self.mark_btn, mark, "hint"), (self.start_btn, not mark, "")):
            if b.objectName() != ("primary" if on else ""):
                b.setObjectName("primary" if on else "")
                b.style().unpolish(b)
                b.style().polish(b)
            if icon:
                b.setIcon(ui.icon(icon, C["onacc"], on=C["onacc"]))
        self._actions()

    def _idle_status(self):
        """What the delivery says while nothing runs."""
        self._lead(False)
        if self.jobs and self.s.problem():
            self.status_line.set("warn", tr("Install the engine in Settings first."))
            return
        n, done = len(self.jobs), sum(j.status == "done" for j in self.jobs)
        old = list(filter(self._outdated, self.jobs))
        j = self._sel()
        if self._to_apply():
            n, part = self.clip_data(j)[0], jobs.keyed(j, self.run_settings())[1]
            n = min(n, part) if n and part > 0 else n  # only a part of it was keyed
            self.status_line.set("eye", f"<b>{tr('Preview, not applied yet.')}</b> " + (
                tr("The viewer shows the adjustment already. Frames to write, without the AI: {n}.", n=n) if n else
                tr("The viewer shows the adjustment already. The files are still to be written.")))
            return
        if old:
            text = tr("Settings changed since the last key. Clips to key again: {n}.", n=len(old))
            if any(x.refine for x in old):
                text += " " + tr("The fine adjust is applied again by itself at the end.")
            self.status_line.set("warn", text)
            return
        if j and j is self._test_job and len(self._test_srcs[0].at) > 1:
            text = f"<b>{tr('Test of {n} frames.', n=len(self._test_srcs[0].at))}</b> " + tr("The fine adjust works on all of them.")
            self.status_line.set("eye", text + (" " + tr("The clip isn't keyed yet.") if j.status != "done" else ""))
            return
        if j and self.clip_data(j)[4]:
            self.status_line.set("warn", self.clip_data(j)[4])
            return
        found = self._found(j) if j and j.status == "done" else None
        if j and self._is_empty(j):
            self._say_empty(j)
            return
        if j and self._was_empty(j):
            self.status_line.set("warn", tr("An earlier key of this clip came out empty, so it isn't shown. Key the clip again."))
            return
        if found and not all(c.seen for c, *_ in found):
            total, seen = self._measured_n(j), sum(c.seen for c, *_ in found)
            self.status_line.set("warn", tr("Keyed. <b>Frames to check: {n} of {total}</b> (seen: {seen}).", n=len(found),
                                            total=total, seen=seen) if seen else
                                 tr("Keyed. <b>Frames to check: {n} of {total}</b>.", n=len(found), total=total))
            return
        self.status_line.set("", tr("Ready to key.") if self.host and n else tr("Add clips to start.") if not n
                             else tr("Ready. Clips keyed: {done} of {n}.", done=done, n=n) if done
                             else tr("Ready. Clips in the queue: {n}.", n=n))

    def _lock(self):
        """What is about the selected clip works with a clip selected, outside a run."""
        on = self._sel() is not None and not self._running
        for w in self._clip_widgets:
            w.setEnabled(on)
        self.carry_q.setEnabled(on and self.carry.isChecked())
        self.raw_btn.setEnabled(on and self._sel().input != self._sel().source
                                and raw.reader(self._sel().source) is not None)

    def _actions(self):
        """Which buttons of the delivery make sense now."""
        running, testing = self._running, self._test is not None  # set before their processes start
        ready = self.s.problem() is None
        done = [j for j in self.jobs if j.status == "done"]
        for b in self._idle_btns:
            b.setEnabled(bool(self.jobs) and not running)
        making = self.hinter.running
        self.stop_btn.setEnabled(running or testing or making or self.raw_runner.running)
        opens = bool(done) and not self.stop_btn.isEnabled() and not self.host
        self.open_btn.setVisible(opens)
        self.stop_btn.setVisible(not opens)
        self.start_btn.setEnabled(ready and not running and not testing and not making and bool(self.jobs))
        self.stop_btn.setIcon(ui.icon("stop", C["t1"]) if self.stop_btn.isEnabled() else QIcon())
        applies = self._to_apply()
        ink = C["onacc" if self.start_btn.objectName() else "t1"]
        self.start_btn.setIcon(ui.icon("check" if applies else "send" if self.host else "play", ink, on=ink))
        if FINE:
            self.fine.setEnabled(self._sel() is not None and not running)
        if applies:
            self.start_btn.setText(tr("Apply and send") if self.host else tr("Apply to clip") if len(applies) == 1
                                   else tr("Apply to clips ({n})", n=len(applies)))
        elif self.host:
            self.start_btn.setText(tr("Key and send"))
        elif self._only_this():
            self.start_btn.setText(tr("Key this clip"))
        else:
            self.start_btn.setText(tr("Key again") if self.jobs and len(done) == len(self.jobs) and not any(map(self._outdated, done))
                                   else tr("Key all clips"))
        if self.host:
            self.send_btn.setEnabled(not running and not testing and bool(self.jobs)
                                     and self.jobs[0].status == "done" and not self._is_empty(self.jobs[0]))
        self.preview.test_btn.setEnabled(ready and not running and not testing and not making and self._sel() is not None)
        if self.progress.maximum() > 0 and self.progress.value() == self.progress.maximum() and not running:
            self.progress.set_state("ok")
        else:
            self.progress.set_state("")

    def _open_out(self):
        j = self._sel()
        j = j if j and j.status == "done" else next((x for x in self.jobs if x.status == "done"), None)
        if j:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(jobs.job_out_dir(j, self.run_settings()))))

    # ================================================================ settings

    def _load_settings(self):
        g = self.s.get
        self.hint_q.setValue(g("key/hint_q", 95.0))
        self.carry.setChecked(g("key/carry", True))
        self.carry_q.setValue(g("key/carry_q", 95.0))
        self._lock()
        outs = g("key/outputs", None, list) or ["alpha", "fg"]
        for k, cb in self.out_checks.items():
            cb.setChecked(k in outs or FINE and k in ("alpha", "fg"))
        self.fmt.setCurrentIndex(max(0, self.fmt.findData(g("key/fmt", "video"))))
        if MLX:
            self.screen.setCurrentIndex(max(0, self.screen.findData(g("key/screen", "green"))))
            self.despill.setValue(g("key/despill", 100.0))
        else:
            self.deliver.setChecked(g("key/deliver_refined", True))
        self.mlx_window.setCurrentIndex(max(0, self.mlx_window.findData(g("key/mlx_window", 4))))
        self.mlx_fit.setChecked(g("key/mlx_fit", True))
        self.exr_dtype.setCurrentIndex(max(0, self.exr_dtype.findData(g("key/exr_dtype", "half"))))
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
        self._set_out_parent(g("key/out_parent", ""), g("key/out_custom", False))
        self._fmt_changed()
        self._summaries()

    def _out_changed(self):
        """After anything that changes where outputs go. Two clips with one name in one folder would write over each
        other: the later one gets a folder of its own. And a clip is keyed as long as its files are there.
        shortcut: only the clips in the queue are compared; a clip that left it can still be written over."""
        s, used = self.run_settings(), {}
        for j in self.jobs:
            before = j.twin
            while not j.out_dir and jobs.out_key(j, s) in used:
                j.twin = max(2, j.twin + 1)
            used[jobs.out_key(j, s)] = j
            if j.twin != before:
                self.log.line(tr("Another clip in the queue is called {name} too: this one is saved in {folder}.",
                                 name=j.name, folder=jobs.job_out_dir(j, s)))
            if not self._running and (j.status == "done" or j.status == "queued" and j.made):
                there = jobs.find_existing_outputs(jobs.job_out_dir(j, s), jobs.raw_clip_name(j.input))
                j.status = "done" if there else "queued"
        self._disks.clear()
        self._refresh_job_out()

    def _out_picked(self):
        self._out_changed()
        self._save_queue()
        self._settings_changed()
        if self._sel():
            self._update_preview(self._sel())

    def _set_out_parent(self, folder: str, use: bool):
        """The "Folder" list: next to each clip, the folder chosen before (if any), and "choose a folder"."""
        self.out_where.blockSignals(True)
        while self.out_where.count() > 2:
            self.out_where.removeItem(1)
        if folder:
            self.out_where.insertItem(1, tr("Inside this folder:") + " " + folder, folder)
            self.out_where.setItemData(1, folder, Qt.ItemDataRole.ToolTipRole)
        self._out_use = bool(folder) and use
        self.out_where.setCurrentIndex(1 if self._out_use else 0)
        self.out_where.blockSignals(False)
        self._refresh_job_out()

    def _out_parent(self) -> str:
        return self.out_where.itemData(1) if self.out_where.count() > 2 else ""

    def _out_where_picked(self, i: int):
        if self.out_where.itemData(i) == "…":
            d = QFileDialog.getExistingDirectory(self, tr("Put all outputs inside"),
                                                 self._out_parent() or str(Path.home()))
            self._set_out_parent(d or self._out_parent(), bool(d) or self._out_use)
        else:
            self._out_use = i == 1
        self._out_picked()

    def save_settings(self):
        st = self.s.set
        st("key/hint_q", self.hint_q.value())
        st("key/carry", self.carry.isChecked())
        st("key/carry_q", self.carry_q.value())
        st("key/outputs", [k for k, cb in self.out_checks.items() if cb.isChecked()])
        st("key/fmt", self.fmt.currentData())
        if MLX:
            st("key/screen", self.screen.currentData())
            st("key/despill", self.despill.value())
        else:
            st("key/deliver_refined", self.deliver.isChecked())
        st("key/mlx_window", self.mlx_window.currentData())
        st("key/mlx_fit", self.mlx_fit.isChecked())
        st("key/exr_dtype", self.exr_dtype.currentData())
        st("key/cutout_linear", self.cutout_linear.isChecked())
        st("key/fps", self.fps.value())
        st("key/frame_linear", self.frame_linear.isChecked())
        st("key/mem_auto", self.mem_auto.isChecked())
        st("key/window", self.window.currentIndex())
        st("key/low_vram", self.low_vram.isChecked())
        st("key/shared_vram", self.shared_vram.isChecked())
        st("key/out_custom", self._out_use)
        st("key/out_parent", self._out_parent())

    # The list survives closing the app (and a crash).
    _QUEUE = ("source", "input", "hint_path", "out_dir", "original_input", "roto_dir")

    def _save_queue(self):
        if self.host:
            return
        self.s.set("key/queue", json.dumps([
            {"kind": j.kind, "hint_mode": j.hint_mode, "status": j.status, "note": j.note,
             **{k: str(getattr(j, k)) for k in self._QUEUE if getattr(j, k)}} for j in self.jobs]))
        # apart: an older version of the app doesn't open a queue with a field it doesn't know
        self.s.set("key/queue_made", json.dumps({str(j.input): j.made for j in self.jobs if j.made}))
        self.s.set("key/queue_twin", json.dumps({str(j.input): j.twin for j in self.jobs if j.twin}))
        self.s.set("key/queue_fine", json.dumps({str(j.input): {"refine": j.refine, "marks": j.marks} for j in self.jobs
                                                 if j.refine or j.marks}))
        self.s.set("key/queue_span", json.dumps({str(j.input): j.span for j in self.jobs if j.span}))  # an older version reads it
        self.s.set("key/queue_spans", json.dumps({str(j.input): j.spans for j in self.jobs if j.spans}))

    def _load_queue(self):
        try:
            saved = json.loads(self.s.get("key/queue", "[]"))
            made = json.loads(self.s.get("key/queue_made", "{}"))
            fine = json.loads(self.s.get("key/queue_fine", "{}"))
            twins = json.loads(self.s.get("key/queue_twin", "{}"))
            spans = {k: [v] for k, v in json.loads(self.s.get("key/queue_span", "{}")).items()}
            spans.update(json.loads(self.s.get("key/queue_spans", "{}")))
        except ValueError:
            return
        for d in saved:
            j = Job(**{k: Path(v) if k in self._QUEUE else v for k, v in d.items()})
            if not j.source.exists() or not j.input.exists():
                self.log.line(tr("{name} was in the queue but the file is gone: {path}", name=j.name,
                                 path=j.input))
                continue
            j.status = "queued" if j.status == "running" else j.status
            j.made, j.twin, j.spans = made.get(str(j.input)), twins.get(str(j.input), 0), spans.get(str(j.input))
            j.refine, j.marks = (fine.get(str(j.input), {}).get(k, v) for k, v in (("refine", {}), ("marks", None)))
            if FINE and j.made and "--despill_strength" in j.made:
                # the despill used to be the engine's: what the clip had is a fine adjust now, not a reason to key again
                i = j.made.index("--despill_strength") + 1
                if j.made[i] != "0.500":
                    j.refine = {"despill": round(float(j.made[i]), 3), **j.refine}
                    j.made[i] = "0.500"
                # nor are the alpha and the foreground, which could be left out then: the fine adjust says if it needs them
                i = j.made.index("--outputs") + 1
                n = next((n for n, x in enumerate(j.made[i:]) if x.startswith("--")), len(j.made) - i)
                j.made[i:i + n] = [x for x in jobs.ALL_OUTPUTS if x in ("alpha", "fg", *j.made[i:i + n])]
            self.jobs.append(j)
            self.list.addItem(QListWidgetItem())
        self._out_changed()
        for r in range(len(self.jobs)):
            self._paint_item(r)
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
        parent = self._out_parent()
        s = RunSettings(
            temp_dir=self.s.temp_dir,
            outputs=[k for k, cb in self.out_checks.items() if cb.isChecked()],
            output_format=self.fmt.currentData(),
            exr_dtype=self.exr_dtype.currentData(),
            despill=self.despill.value() / 100 if MLX else 0.5,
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
            out_parent=Path(parent).expanduser() if (self._out_use and parent)
            else None,
            precision=self.s.precision,
            screen=self.screen.currentData() if MLX else "green",
            mlx_window=self.mlx_window.currentData(),
            mlx_fit=self.mlx_fit.isChecked(),
        )
        if self.host:  # what the plugin can use; the host needs the card's memory too
            h = self.host
            s = replace(s, outputs=[*{*s.outputs, *h["outputs"]}], output_format=h["format"], cutout_linear=False,
                        frame_fps=h["fps"], frame_linear=h["linear"], num_frames=h["frames"],
                        shared_vram=MLX or WRAPPED)
        return s

    # ================================================================ engine state

    def refresh_engine(self):
        problem = self.s.problem()
        if problem:
            text = tr("{problem} <a href='#'>Open Settings</a> and press "
                      "<b>Install / repair everything</b>.", problem=html.escape(problem))
            self.banner.setText(text.replace("<a href='#'>", "<a href='#' style='color:#FFE7AE'>"))
        self.banner_box.setVisible(bool(problem))
        self._actions()
        if MLX:
            self.model_lbl.setText(tr(jobs.MLX_PRECISION_TEXT[self.s.precision])
                                   + f"  <span style='color:{C['t2']}'>{tr('(change in Settings)')}</span>")

    # ================================================================ queue

    def add_paths(self, paths: list[Path]):
        known = {j.input for j in self.jobs} | {j.source for j in self.jobs} | {j.source for j in self._raw}
        clips, found = list(raw.clips(paths)), jobs.jobs_from_paths(paths)
        # A clip ck2-raw reads is asked about, also when it is in the queue: another part of it can join.
        ask_about = [c for c in clips if raw.reader(c) and not self.host and c not in self._raw_ask]
        raws = [raw.job(c) for c in clips if c not in ask_about and c not in known]
        new = [j for j in found if j.input not in known]
        if not ask_about and not raws and not new:
            self.log.line(tr("Already in the queue.") if clips or found else
                          tr("Nothing usable found in what was added (videos: mp4/mov/mkv/avi/webm; "
                             "camera RAW: r3d/braw/arriraw/dng/mxf; image sequences: exr/png/jpg)."))
            return
        self._raw_ask += ask_about
        self._add_raws(raws, new)
        self._raw_ask_next()

    def _add_raws(self, raws: list[Job], new: list[Job] = ()):
        """Into the queue: at once when it was converted earlier, else after the conversion."""
        new = [*new, *(j for j in raws if j.input.exists())]
        for j in raws:
            part = raw.missing_part(j.source)
            if part:
                self.log.line("[warn] " + raw.missing_text(j.source, part))
        self._raw += [j for j in raws if not j.input.exists()]
        if self._raw and not self.raw_runner.running:
            self._raw_next()
        if new:
            self._add_jobs(new)

    def _add_jobs(self, new: list[Job]):
        if self.host:
            new[0].out_dir = Path(self.host["out"])
        row = self.list.count()
        for j in new:
            old, j.replaces = j.replaces, None
            j.twin = old.twin if old else j.twin
            row = self.jobs.index(old) if old in self.jobs and not self._running else len(self.jobs)
            if row < len(self.jobs):  # another part of the same RAW takes its place
                self.jobs[row] = j
            else:
                self.jobs.append(j)
                self.list.addItem(QListWidgetItem())
            self._paint_item(row)
            self.log.line(f"+ {j.name} ({tr(KIND_TEXT[j.kind])}, {tr(HINT_TEXT[j.hint_mode])}"
                          f"{': ' + j.hint_path.name if j.hint_path else ''})")
        self._out_changed()
        if self.runner.running:
            self.log.line(tr("Added to the queue. Press Key all clips again when this run ends."))
        else:
            row = row if len(new) == 1 else self.list.count() - len(new)
            if self.list.currentRow() == row:
                self._select_job(row)
            self.list.setCurrentRow(row)
        self.jobs_changed.emit()

    # ---------------------------------------------------------------- camera RAW

    def _raw_spans(self) -> dict[str, list[int]]:
        """{clip: [first, last, frames of the whole clip]}: the part chosen last."""
        if self._spans is None:
            try:
                self._spans = json.loads(self.s.get("key/raw_spans", "{}"))
            except ValueError:
                self._spans = {}
        return self._spans

    def _raw_summary(self, j: Job | None) -> str:
        if j is None or j.input == j.source or not raw.reader(j.source):
            return ""
        span = j.raw_choice[1]
        return tr("frames {a}–{b}", a=span[0], b=span[1]) if span else tr("Whole clip")

    def _raw_again(self):
        """Another part, size or colour for a clip that is in the queue."""
        j = self._sel()
        if j and not self._raw_dlg and not self._raw_info:
            self._raw_ask.insert(0, j.source)
            self._raw_ask_next(j)

    def _raw_ask_next(self, old: Job | None = None):
        """Asks about the next camera RAW: what it is comes from ck2-raw, then the window opens."""
        if self._raw_dlg or self._raw_info or not self._raw_ask:
            return
        clip = self._raw_ask[0]
        self._raw_info = RawReader(clip, self)
        if not self._running and not self.raw_runner.running:
            self.status.setText(tr("Reading {name}…", name=clip.name))
        self._raw_info.info(lambda info, error: self._raw_asked(info, error, old))

    def _raw_asked(self, info: dict | None, error: str, old: Job | None):
        reader, self._raw_info = self._raw_info, None
        clip = self._raw_ask.pop(0)
        if not self._running and not self.raw_runner.running:
            self._idle_status()
        if info is None:
            reader.deleteLater()
            if raw.resolve_may_read(error):  # as before: ck2-raw says so again, and Resolve gets the whole clip
                if clip not in {j.source for j in [*self.jobs, *self._raw]}:
                    self._add_raws([raw.job(clip)])
            else:
                QMessageBox.warning(self, tr("Can't read {name}", name=clip.name), raw.explain(error))
            self._raw_ask_next()
            return
        g, last = self.s.get, self._raw_spans().get(str(clip))
        scale, linear, span = g("key/raw_scale", 0), g("key/raw_linear", False), tuple(last[:2]) if last else None
        if old:
            scale, span, linear = old.raw_choice
        self._raw_dlg = RawDialog(reader, info, scale, linear, span, 0 if old else len(self._raw_ask), self)
        self._raw_dlg.finished.connect(lambda ok: self._raw_chosen(bool(ok), clip, info, old))
        self._raw_dlg.open()

    def _raw_chosen(self, ok: bool, clip: Path, info: dict, old: Job | None):
        dlg, self._raw_dlg = self._raw_dlg, None
        scale, linear, span = dlg.choice
        rest, self._raw_ask = (self._raw_ask, []) if dlg.rest.isChecked() or not ok else ([], self._raw_ask)
        dlg.deleteLater()
        if ok:
            self.s.set("key/raw_scale", scale)
            self.s.set("key/raw_linear", linear)
            spans = self._raw_spans()
            spans.pop(str(clip), None)
            spans[str(clip)] = [*(span or (0, info["frames"] - 1)), info["frames"]]
            for k in list(spans)[:-200]:
                del spans[k]
            self.s.set("key/raw_spans", json.dumps(spans))
            new = [raw.job(clip, scale, linear, span), *(raw.job(c, scale, linear) for c in rest)]
            if span and span[0] and clip.is_file():
                jobs.find_hints(probe := Job(source=clip, input=clip, kind="video"), clip)
                if probe.hint_path:
                    self.log.line("[warn] " + tr("{hint} isn't used: it starts at the clip's first frame, and this part "
                                                 "starts at frame {n}.", hint=probe.hint_path.name, n=span[0]))
            there = {j.original_input or j.input for j in [*self.jobs, *self._raw]}
            new = [j for j in new if j.input not in there]
            if not new:
                self.log.line(tr("Already in the queue."))
            elif old:
                new[0].out_dir, new[0].replaces, new[0].refine = old.out_dir, old, dict(old.refine)
            self._add_raws(new)
        elif rest:
            self.log.line(tr("Not added: {names}", names=", ".join(c.name for c in [clip, *rest])))
        self._raw_ask_next()

    def _raw_next(self, resolve: bool = False):
        self._actions()
        if self._raw:
            self._raw_error = ""
            j = self._raw[0]
            self.status.setText(tr("Reading {name}…", name=j.name) if raw.reader(j.source) and not resolve else
                                tr("DaVinci Resolve is reading {name}…", name=j.name))
            try:
                self.raw_runner.run([Cmd(raw.command(j, self._raw_cancel, resolve))])
                self._actions()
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
            if j.kind == "frames":  # a folder of frames doesn't tell the app either of these
                self.frame_linear.setChecked(True)
                self.fps.setValue(raw.fps(j.source))
            self._add_jobs([j])
        elif raw.resolve_may_read(self._raw_error):  # a camera newer than ck2-raw's SDK
            if j.raw_choice[1]:
                self.log.line("[warn] " + tr("DaVinci Resolve converts the whole clip, not only the chosen part."))
            whole = raw.job(j.source)
            j.kind, j.input = "video", whole.input
            j.hint_mode, j.hint_path = whole.hint_mode, whole.hint_path
            if j.input.exists():
                self._raw.insert(0, j)
                self._raw_done(True)
                return
            self._raw.insert(0, j)
            self._raw_next(resolve=True)
            return
        else:
            QMessageBox.warning(self, tr("Can't read {name}", name=j.name), raw.explain(self._raw_error))
        self._raw_next()

    def stop_raw(self, wait_ms: int = 0):
        """Resolve deletes its temporary timeline itself, so it is asked instead of killed."""
        if self.raw_runner.running:
            self._raw_cancel.touch()
            if wait_ms:
                self.raw_runner.wait(wait_ms)

    # ---------------------------------------------------------------- back to the plugin

    def _send_asked(self):
        if not self._outdated(self.jobs[0]) or ask(
                self, tr("Send the earlier result?"),
                tr("The settings changed after this clip was keyed. The result still has the earlier ones."),
                tr("Send it anyway"), tr("Cancel")):
            self._send()

    def _clock_part(self):
        """What the bar counts starts now: a clip, or its fine adjust."""
        self._part, self._ends, self._seen = time.monotonic(), 0.0, (0, 0)

    def _clock_start(self):
        self._began = time.monotonic()
        self._clock_part()
        self._clock.start()
        self._show_time()

    def _show_time(self):
        """How long it runs, and about how long the clip still takes, by the pace so far."""
        on = self._running or self._test is not None
        self.time_lbl.setVisible(on)
        if not on:
            self._clock.stop()
            return
        now, at = time.monotonic(), (self.progress.value(), self.progress.maximum())
        if at[1] < 2 or at[0] < 1:
            self._ends = 0.0
        elif at != self._seen:
            self._ends = now + (now - self._part) * (at[1] - at[0]) / at[0]
        self._seen = at
        left = round(self._ends - now)
        self.time_lbl.setText(tr("{time} · about {left} left in this clip", time=clock(now - self._began), left=clock(left))
                              if left > 0 else clock(now - self._began))
        self._say_now()

    def _say_now(self):
        """One line for every screen: the stage, the window, the frame, the part done and the time; or how it ended."""
        if self._running and self._cur is None and self._test is None:
            return  # between two clips
        if self._running or self._test is not None:
            done, total = self._engine_at.at_frame
            parts = [self.status.text(), self.progress.text() if self.progress.maximum() else "",
                     tr("{n} of {total} frames", n=done, total=total) if total else "", self.time_lbl.text()]
        elif self._check:
            i, n = self._measured
            left = (time.monotonic() - self._check[1]) * (n - i) / i if i else 0
            parts = [tr("Measuring the frames…"), f"{i}/{n} ({100 * i // n}%)" if n else "",
                     tr("about {left} left", left=clock(left)) if left >= 1 else ""]
        else:
            parts = [self._ended]
        self.now.emit(" · ".join(x for x in parts if x))

    def _tell_host(self):
        """How far the run is, for the bar of the plugin that opened this window (cli._follow reads it)."""
        now = {}
        if self.stop_btn.isEnabled():
            self._since = self._since or time.time()
            now = {"done": max(0, self.progress.value()), "total": max(0, self.progress.maximum()),
                   "text": self.status.text(), "since": self._since}
        else:
            self._since = 0.0
        if now == self._told:
            return
        note = Path(self.host["out"], "ck2_progress.json")
        try:
            part = note.with_suffix(".part")
            part.write_text(json.dumps(now), encoding="utf-8")
            os.replace(part, note)
            self._told = now
        except OSError:
            pass  # being read right now: the next tick writes it

    def _send(self):
        j = self.jobs[0]
        made = {k: str(p) for k, p in jobs.expected_outputs(j, self.run_settings()).items() if p.exists()}
        if FINE and j.refine and self.deliver.isChecked():
            files = jobs.refined(j, self._disk(j))
            if files is None and jobs.to_refine(j, self._disk(j)):
                self._apply([j])  # its end sends
                return
            made.update({k: str(p) for k, p in (files or {}).items()})
        Path(self.host["out"], "ck2_answer.json").write_text(json.dumps(made), encoding="utf-8")
        self.sent.emit()

    def _paint_item(self, row: int):
        self._say_item(row)
        self._actions()

    def _say_item(self, row: int):
        j = self.jobs[row]
        item = self.list.item(row)
        extra = f" — {tr(j.note)}" if j.note else ""  # notes are stored as N_ keys
        # ClipRow paints the row; this is what a screen reader says
        item.setText(f"{j.name}, {self.clip_meta(j, self.clip_data(j)[0])}, {self.clip_state(j)[1]}{extra}")
        item.setToolTip(f"{j.input}{extra}")

    def job_updated(self, j: Job):
        """Called when another tab (Roto) changed a job's hint or input."""
        if j in self.jobs:
            self._save_queue()
            r = self.jobs.index(j)
            self._paint_item(r)
            if self.list.currentRow() == r:
                self._select_job(r)

    def _add_files(self):
        if self.host:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, tr("Add clips"), self.s.get("key/last_dir", str(Path.home())),
            tr("Video") + " (*.mp4 *.mov *.mkv *.avi *.webm "
            + " ".join(f"*{e}" for e in sorted(raw.RAW_EXT)) + ");;" + tr("All files") + " (*)")
        if files:
            self.s.set("key/last_dir", str(Path(files[0]).parent))
            self.add_paths([Path(f) for f in files])

    def _add_folder(self):
        if self.host:
            return
        d = QFileDialog.getExistingDirectory(
            self, tr("Add an image sequence, shot folder or batch folder"),
            self.s.get("key/last_dir", str(Path.home())))
        if d:
            self.s.set("key/last_dir", str(Path(d).parent))
            self.add_paths([Path(d)])

    def _remove_selected(self):
        if self.host:
            return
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
        self._lock()
        if not self.screen_panel.isHidden():
            self._screen_close()
        if j is not self._test_job:
            self._test_job, self._test_srcs = None, []
        self._loading_job = True
        if j is None:
            self.clip_info.setText(tr("no clip"))
            self.hint_mode.setCurrentIndex(0)
            self.hint_path.clear()
            self.job_out.clear()
            self.preview.set_sources([])
            if FINE:
                self.fine.load(None, {})
            self._show_checks()
        else:
            self._disks.clear()
            if FINE and self.fine.key != str(j.input):
                changed = self.fine.moving
                self.fine.load(str(j.input), j.refine)
                if changed:
                    self._save_queue()
            self.clip_info.setText(j.name)
            self.clip_info.setToolTip(str(j.input))
            self.hint_mode.setCurrentIndex(self.hint_mode.findData(j.hint_mode))
            self.hint_path.setText(str(j.hint_path) if j.hint_path else "")
            self._refresh_job_out()
            self._update_preview(j)
        self._loading_job = False
        self._note_blue()
        self._show_marks()
        self._summaries()
        self._actions()
        if not self._running and self._test is None and not self.raw_runner.running:
            self._idle_status()
        self.list.viewport().update()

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
        txt = self.hint_path.text().strip()
        path = Path(txt).expanduser() if txt else None
        if path and path != j.hint_path and self.hint_mode.currentData() == "none":
            # a file typed into a clip without hint: the kind follows the file, as with the two buttons
            self._loading_job = True
            self.hint_mode.setCurrentIndex(self.hint_mode.findData(
                "video" if path.is_dir() or path.suffix.lower() in jobs.VIDEO_EXT else "first"))
            self._loading_job = False
        j.hint_mode = self.hint_mode.currentData()
        j.hint_path = path
        out = self.job_out.text().strip()
        j.out_dir = Path(out).expanduser() if out else None
        if j.hint_mode != "none" and j.hint_path and not j.hint_path.exists():
            self.log.line("[warn] " + tr("Hint file not found: {path}", path=j.hint_path))
        if j.status == "done" and before != (j.hint_mode, j.hint_path, j.out_dir):
            j.status, j.made = "queued", None  # so the next run does it again
        self._out_changed()
        self._save_queue()
        self._paint_item(self.list.currentRow())
        self._summaries()
        self._update_preview(j)

    # ---- the range to key

    def _range_at(self, last: bool | None = None) -> int:
        """Which range the frame on screen belongs to; else the nearest, or -1. last: only one that O could end."""
        j, at = self._sel(), self.preview.frame
        far = lambda k: max(j.spans[k][0] - at, at - j.spans[k][1], 0)  # noqa: E731
        some = [k for k in range(len(j.spans or []) if j else 0)
                if last is None or not far(k) or last and j.spans[k][1] < at]
        return min(some, key=far) if some else -1

    def _span_end(self, last: bool):
        """I and O: a range starts, or ends, at the frame on screen. Outside all of them I starts another one, up to
        the next; O makes the one before it longer."""
        j, at = self._sel(), self.preview.frame
        if j is None or not self.preview.count:
            return
        k, spans = self._range_at(last), [list(x) for x in j.spans or []]
        if k >= 0:
            spans[k][last] = at
        elif last:
            spans.append([0, at])
        else:
            spans.append([at, min((a for a, _ in spans if a > at), default=self.preview.count) - 1])
        self._set_spans(spans)

    def _span_drop(self):
        j, at = self._sel(), self.preview.frame
        if j and j.spans:
            self._set_spans([x for x in j.spans if not x[0] <= at <= x[1]])

    def _span_drag(self, k: int, last: bool, frame: int):
        """A bracket on the timeline: up to its other end and to the next range, so that none gets lost on the way."""
        j = self._sel()
        if j is None or k >= len(j.spans or []):
            return
        spans = [list(x) for x in j.spans]
        low = spans[k][0] if last else spans[k - 1][1] + 1 if k else 0
        high = spans[k][1] if not last else spans[k + 1][0] - 1 if k + 1 < len(spans) else self.preview.count - 1
        frame = max(low, min(high, frame))
        if frame == spans[k][last]:
            return
        spans[k][last] = frame
        self._set_spans(spans, keep=True)

    def _set_range(self, a: int, b: int):
        """The two numbers: of the range on screen, or the first one there is."""
        k, spans = self._range_at(), [list(x) for x in self._sel().spans or []] if self._sel() else []
        spans[k:k + 1 if k >= 0 else None] = [[a, b]]
        self._set_spans(spans)

    def _set_spans(self, spans: list[list[int]], keep: bool = False):
        """keep: a bracket is being dragged, so the whole clip is still a range."""
        j, n = self._sel(), self.preview.count
        if j is None or not n or self._running or self.host:
            return
        j.spans = jobs.tidy(spans, n) or (spans if keep else None)
        self._show_span()
        self._show_marks()
        self._save_queue()
        self._paint_item(self.list.currentRow())
        self._settings_changed()

    def _show_span(self, *_):
        j, n = self._sel(), self.preview.count
        for w in self.span.ends:
            w.blockSignals(True)
            w.setRange(1, max(1, n))
            w.blockSignals(False)
        k = self._range_at()
        self.span.set(*(j.spans[k] if k >= 0 else (0, max(0, n - 1))))
        self.span_note.setText(tr("Range {i} of {n}. The frames between the ranges come out empty.", i=k + 1, n=len(j.spans))
                               if k >= 0 and len(j.spans) > 1 else "")
        self.span_note.setVisible(bool(self.span_note.text()))
        self.whole.setEnabled(bool(j and j.spans))
        self.preview.set_spans(j.spans if j else None, bool(j) and not self._running and not self.host)

    # ---- the hint from the screen's colour

    def _screen_open(self):
        j = self._sel()
        if j is None or self._running or self._test or self.hinter.running or not self._can_run():
            return
        self.screen_btn.hide()
        self.screen_panel.start()
        self.screen_panel.show()
        self.preview.set_mode("single")
        self.preview.show_kind("input")
        self.preview.pick_color(True)

    def _screen_close(self):
        self.screen_panel.hide()
        self.screen_btn.show()
        self.preview.pick_color(False)
        j = self._sel()
        if j and any(x.fine and x.fine["view"] == "screen" for x in self.preview.sources()):
            self._update_preview(j)

    def _screen_job(self, j: Job) -> dict:
        return dict(self.screen_panel.options(), path=str(j.input), linear=j.kind == "frames" and self.run_settings().frame_linear)

    def _screen_show(self):
        """The viewer beside the clip: the colour can be taken again on the left."""
        j = self._sel()
        if j is None or self.screen_panel.color is None:
            return
        there = next((x for x in self.preview.sources() if x.fine and x.fine["view"] == "screen"), None)
        if there:
            there.fine.update(self._screen_job(j))
            self.preview.adjusted()
            return
        self.preview.set_sources([*self.preview.sources(), Src(N_("Hint"), j.input, fine=dict(self._screen_job(j), view="screen"),
                                            tag=N_("Hint"), kind="hint")])
        self.preview.combo.setCurrentIndex(self.preview.combo.count() - 1)
        self.preview.set_mode("side")

    def _screen_make(self):
        j, s = self._sel(), self.run_settings()
        if j is None or self.screen_panel.color is None or self.hinter.running:
            return
        out = jobs.job_out_dir(j, s) / f"{jobs.raw_clip_name(j.input)}_screen_hint.mp4"
        job = s.temp_dir / f"ck2_screen_{os.getpid()}.json"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            job.parent.mkdir(parents=True, exist_ok=True)
            job.write_text(json.dumps(dict(self._screen_job(j), out=str(out))), encoding="utf-8")
        except OSError as e:
            self.status_line.set("err", str(e))
            return
        self.preview_files.add(job)
        self._hint_job = j, out
        self.screen_panel.setEnabled(False)
        self.status_line.set("run", tr("Making the hint…"))
        self.hinter.run([Cmd([str(jobs.venv_python(self.s.engine_dir)), str(tools.resource_root() / "ck2" / "screen_hint.py"),
                              str(job)])])
        self._actions()

    def _hint_output(self, text: str):
        if "hint " not in text:
            self.log.feed(text)
        elif m := re.findall(r"^hint (\d+)/(\d+)", text, re.M):
            self.progress.setRange(0, int(m[-1][1]))
            self.progress.setValue(int(m[-1][0]))

    def _hint_made(self, ok: bool):
        (j, out), self._hint_job = self._hint_job, None
        self.screen_panel.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        if ok and j in self.jobs:
            j.hint_mode, j.hint_path = "video", out
            if j.status == "done":
                j.status, j.made = "queued", None  # the same file name may hold another hint now
            self._save_queue()
            self._paint_item(self.jobs.index(j))
            if self._sel() is j:
                self._screen_close()
                self._select_job(self.jobs.index(j))
                self.preview.show_kind("hint")
            self.status_line.set("ok", tr("Hint ready. Test a frame or key the clip."))
        elif not self.hinter._stopping:
            self.status_line.set("err", tr("The hint could not be made. See the log."))
            self.log_wanted.emit()
        else:
            self._idle_status()
        self._actions()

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

    def _update_preview(self, j: Job, prefer: str | None = None):
        s = self.run_settings()
        first = jobs.keyed(j, s)[0]
        src = [Src(N_("Input"), j.input, j.kind == "frames" and s.frame_linear, kind="input", tag=N_("Original"))]
        if j.hint_mode != "none" and j.hint_path:
            src.append(Src(N_("Hint"), j.hint_path, kind="hint", first=j.span[0] if j.span and j.hint_mode == "first" else 0))
        old = self._was_empty(j)
        src += [] if old else self._outputs(jobs.job_out_dir(j, s), j.input, OUTPUT_VIEW, first=first)
        pair = self._disk(j)["pair"] if FINE and not old else None
        if pair:
            src += [self._fine_src(FINE_VIEW[k], k, pair, jobs.refine_source(j, s), first=first) for k in FINE_VIEW]
        if parts := jobs.keyed_parts(j):
            for x in src:
                if x.kind not in ("input", "hint"):
                    x.parts = parts
        if j is self._test_job:
            src += self._test_srcs
        if FINE:
            self.fine.note.setVisible(not any(x.fine for x in src))
        self._show_span()
        self.preview.set_adjusts(bool(j.refine))
        self.preview.set_sources(src, prefer)
        if prefer is None and self._tab() == "fine":
            self._show_fine()
        self._say_done()
        self._show_checks()

    def _show_result(self, j: Job):
        """The subject over the checkerboard after a run (the matte if that wasn't asked for), on a frame that was keyed:
        a short range ends before a playhead further on."""
        made = jobs.find_existing_outputs(jobs.job_out_dir(j, self.run_settings()), jobs.raw_clip_name(j.input))
        best = "alpha" if self._is_empty(j) else next((k for k in ("cutout", "checker") if k in made), "alpha")
        live = FINE and not self._is_empty(j) and self._disk(j)["pair"]  # made of the alpha and the foreground as it plays
        self._update_preview(j, prefer=FINE_VIEW["cutout"] if live or self._tab() == "fine" else OUTPUT_VIEW[best])
        first, n = jobs.keyed(j, self.run_settings())
        if j.status == "done" and n > 0 and not first <= self.preview.frame < first + n:
            self.preview.goto(first if self.preview.frame < first else first + n - 1)
        parts, at = jobs.keyed_parts(j), self.preview.frame - first
        if j.status == "done" and parts and not any(a <= at <= b for a, b in parts):
            self.preview.goto(first + next(a for a, _ in parts if a > at))

    @staticmethod
    def _outputs(folder: Path, clip: Path, names: dict, at: tuple[int, ...] | None = None, first: int = 0) -> list[Src]:
        found = jobs.find_existing_outputs(folder, jobs.raw_clip_name(clip))
        # EXR outputs are scene-linear
        return [Src(names[k], found[k], found[k].is_dir() and k != "alpha", k == "cutout", at,
                    kind="cutout" if k == "checker" else k, first=first)
                for k in jobs.ALL_OUTPUTS if k in found]

    # ================================================================ fine adjust

    def _tab(self) -> str:
        return self.tabs.tabData(self.tabs.currentIndex())

    def _tab_changed(self, i: int):
        self.pages.setCurrentIndex(i)
        self._show_marks()
        self._show_checks()
        if self._tab() == "fine":
            self._show_fine()

    def _show_fine(self):
        """The fine adjust is seen on an adjusted picture: the matte's, if a matte is on screen."""
        cur = self.preview.current()
        if cur is None or cur.fine:
            return
        kind = "alpha" if cur.label == OUTPUT_VIEW["alpha"] else "cutout"
        self.preview.show_source(lambda x: x.fine is not None and x.fine["view"] == kind)

    @staticmethod
    def _fine_src(label: str, view: str, pair: tuple[Path, Path], source: dict, at: tuple[int, ...] | None = None,
                  first: int = 0) -> Src:
        return Src(label, pair[1], pair[1].is_dir(), view == "cutout", at,
                   dict(alpha=str(pair[0]), fg=str(pair[1]), source=source, view=view, single=at is not None),
                   kind=view, first=first)

    def _draw_fine(self, slot: int, src: Src, frame: int, before: bool, quick: bool, answer):
        """A frame of the viewer from refine.py. Small while a hand is on a control, else as the file will have it."""
        out = self.s.temp_dir / f"ck2_view_{os.getpid()}_{slot}.raw"
        self.s.temp_dir.mkdir(parents=True, exist_ok=True)
        self.preview_files.add(out)

        def drawn(m: dict):
            if not m["ok"]:
                answer(None, tr("This output has no frame here.") if m["error"] == "no frame" else
                       tr("This frame could not be read.") + "\n" + m["error"][-200:])
                return
            answer(picture(out, m), "")
        if src.fine["view"] == "screen":
            self.refiner.ask(jobs.venv_python(self.s.engine_dir), slot, dict(
                src.fine, cmd="frame", frame=frame, out=str(out), max=960 if quick else 0), drawn)
            return
        self.refiner.ask(jobs.venv_python(self.s.engine_dir), slot, dict(
            src.fine, cmd="frame", frame=frame, settings={} if before else self.fine.settings(), out=str(out),
            linear=self.run_settings().cutout_linear, max=960 if quick or self.fine.moving else 0), drawn)

    def _disk(self, j: Job) -> dict:
        d = self._disks.get(id(j))
        if d is None:
            d = self._disks[id(j)] = jobs.refine_disk(j, jobs.job_out_dir(j, self.run_settings()), self._refine_keys())
        return d

    def _refine_keys(self) -> list[str]:
        """The adjusted files: the matte and the cutout; the foreground too for a program that joins them itself."""
        return ["alpha", "cutout", *(["fg"] if self.host and "fg" in self.host["outputs"] else [])]

    def _to_apply(self) -> list[Job]:
        """The selected clips whose adjusted files are missing or old. Empty if the clip in the viewer isn't one."""
        def needs(j):
            return j is not None and j.status == "done" and not self._outdated(j) and jobs.to_refine(j, self._disk(j))
        if not FINE or not needs(self._sel()):
            return []
        rows = {i.row() for i in self.list.selectedIndexes()} | {self.list.currentRow()}
        return [self.jobs[r] for r in sorted(rows) if r < len(self.jobs) and needs(self.jobs[r])]

    def _only_this(self) -> bool:
        """The test frames of a clip that isn't keyed are on screen: the next step is that clip."""
        j = self._sel()
        return bool(FINE and j and j is self._test_job and len(self._test_srcs[0].at) > 1 and j.status != "done")

    def _fine_changed(self, final: bool):
        j = self._sel()
        if j is None:
            return
        j.refine = self.fine.settings()
        self._show_fine()
        self.preview.adjusted()
        self._note_blue()
        self._summaries()
        self._say_done()
        self.preview.set_adjusts(bool(j.refine))
        self._actions()
        if not self._running and self._test is None:
            self._idle_status()
        if final:
            self._say_item(self.list.currentRow())
            self.list.viewport().update()
            self._save_queue()

    def _say_done(self):
        """The viewer plays the adjusted file where it is what the settings of now would make."""
        j = self._sel()
        if FINE and j:
            files = jobs.refined(j, self._disk(j)) or {}
            for x in self.preview.sources():
                if x.fine and x.at is None:
                    x.done = files.get(x.fine["view"])

    def _copy_fine(self):
        if self._sel():
            self._clipboard = dict(self.fine.settings())
            self.log.line(tr("Adjustments of {name} copied.", name=self._sel().name))

    def _paste_fine(self):
        cur = self._sel()
        for j in [self.jobs[i.row()] for i in self.list.selectedIndexes()]:
            if j is cur:
                self.fine.put(self._clipboard)
            elif j.refine != self._clipboard:
                self.fine.note_step(str(j.input), j.refine)
                j.refine = dict(self._clipboard)
                self._say_item(self.jobs.index(j))
        self._save_queue()
        self._settings_changed()

    def _queue_menu(self, pos):
        if self._sel() is None:
            return
        m = QMenu(self)
        m.addAction(tr("Copy adjustments"), self._copy_fine)
        m.addAction(tr("Paste adjustments"), self._paste_fine).setEnabled(
            self._clipboard is not None and not self._running)
        m.exec(self.list.viewport().mapToGlobal(pos))

    def _apply(self, todo: list[Job]):
        """Writes the adjusted files of these clips; nothing is keyed and the card isn't used."""
        self.preview.pause()
        self._fail = None
        self.alert.hide()
        self.save_settings()
        self._cur_settings, self._retry, self._retried = self.run_settings(), None, set()
        self._run_list, self._apply_only = todo, True
        self._hold_check()
        self._stop_all, self._done_count, self._total, self._not_applied = False, 0, len(todo), []
        self._set_running(True)
        self._run_next()

    def _apply_one(self, j: Job):
        self._cur, self._applying = j, True
        self._clock_part()
        self.status_line.set("run")
        self._phase = tr("Clip {i}/{n}: {name}", i=self._done_count + 1, n=self._total, name=j.name)
        self.status.setText(self._phase + " · " + tr("applying the fine adjust"))
        self._engine_at = jobs.Progress()  # the engine's frames are no longer what is counted
        self.progress.setRange(0, 0)
        self.progress.setFormat("%p%")
        self._linebuf = ""
        self.log.line(tr("Fine adjust of {name}: {values}", name=j.name, values=json.dumps(j.refine)))
        try:
            self.runner.run([Cmd(jobs.refine_cmd(j, self._cur_settings, self.s.engine_dir, self._refine_keys()), quiet=True)])
        except OSError as e:
            self.log.line(f"[error] {e}")
            self._applied(False)

    def _applied(self, ok: bool):
        j, self._cur, self._applying = self._cur, None, False
        self._disks.clear()
        if not ok:
            jobs.drop_parts(j, self._cur_settings, self._refine_keys())
            if not self._stop_all:
                self._not_applied.append(j.name)
                self._fail = (j.name, False)
        self._done_count += 1
        self._paint_item(self.jobs.index(j))
        if self._sel() is j:
            self._say_done()
        self._run_next()

    # ---------------------------------------------------------------- the three test frames

    def _marks(self, j: Job) -> list[int]:
        """Where they are, or the default: 10, 50 and 90 % of the clip (its very ends are often a slate or empty)."""
        n = max(1, self.preview.count)
        if j.marks:
            return [min(i, n - 1) for i in j.marks]
        some = [i for a, b in j.spans or [[0, n - 1]] for i in range(a, b + 1)]  # never between two ranges
        return [some[min(len(some) - 1, round(some[0] + f * (len(some) - 1)) - some[0])] for f in (0.1, 0.5, 0.9)]

    def _mark(self, k: int | None, frame: int = 0):
        """Test frame k goes to this frame (None: all back to the default). They keep the clip's order."""
        j = self._sel()
        if j is None or not self.preview.count or self._running:
            return
        if k is None:
            j.marks = None
        else:
            at = self._marks(j)
            at[k] = frame
            j.marks = sorted(at)
            if self.preview.strip._mark is not None:
                self.preview.strip._mark = j.marks.index(frame)
        self.sections["frames3"].set_open(True)
        self._show_marks()
        self._save_queue()

    def _show_marks(self, *_):
        """On the timeline while they are being chosen, or their result is on screen."""
        if not FINE:
            return
        j, pane = self._sel(), self.preview
        on = bool(j and pane.count and (pane.mode == "three" or self._tab() == "fine" and self.sections["frames3"].is_open()))
        if j and pane.count:
            self.fine.show_marks(self._marks(j), pane.count, bool(j.marks))
        pane.set_marks(self._marks(j) if on else [])

    def test_marks(self):
        j = self._sel()
        if j and FINE:
            self.test_frame(tuple(dict.fromkeys(self._marks(j))))

    # ---------------------------------------------------------------- frames to check

    def _say_empty(self, j: Job):
        self.status_line.set("warn", self._empty_text(j))
        self._marks_job = j
        self._lead(True)
        self.sections["hint"].set_open(True)

    @staticmethod
    def _empty_text(j: Job) -> str:
        return tr("{name}: the matte is black from start to end. Mark the subject in the Mask screen and use it as the "
                  "hint.", name=j.name)

    def _found(self, j: Job) -> list[tuple[Check, str, str]] | None:
        """The clip's frames that stand out at the sensitivity of now, each with its reason and value. None: not checked."""
        d = self._disk(j)["check"] if FINE else None
        if d is None:
            return None
        seen, res, first = d.get("seen", ()), [], jobs.keyed(j, self.run_settings())[0]
        for i, (reason, value) in judge(d["scores"], d["typical"], self.fine.level.current()).items():
            name, much = check_text(reason, value, d["scale"])
            res.append((Check(first + i, f"{name} {much}", d["boxes"].get(str(i)), i in seen), name, much))
        return res

    def _show_checks(self):
        if not FINE:
            return
        j = self._sel()
        d, found = self._disk(j)["check"] if j else None, self._found(j) if j else None
        note, button = tr("Key the clip to have its frames checked."), ""
        if found is not None:
            note = " ".join([*([] if found else [tr("No frame stands out.")]), tr(
                "A suggestion, not a verdict: each frame of the engine's matte, without the fine adjust, is compared with its "
                "4 neighbours. A scene cut (grey line) doesn't count.")])
        elif j and (self._check and self._check[0] is j or j in self._check_todo):
            note, button = tr("Measuring the frames…"), tr("Stop checking")
        elif j and self._disk(j)["pair"]:
            note, button = tr("This clip wasn't checked yet."), tr("Check this clip")
        left = sum(not c.seen for c, *_ in found or ())
        self.fine.show_check(found, self.preview.frame, note, button,
                             tr("To check: {n}", n=left) if left else "" if found is None else tr("Nothing to check"))
        if not self._check_hand:
            self.fine.check.set_open(bool(found))
        first = jobs.keyed(j, self.run_settings())[0] if d else 0
        self.preview.set_checks([c for c, *_ in found or ()], [first + i for i in d["cuts"]] if d else [], self._tab() == "fine")

    def _measured_n(self, j: Job) -> int:
        """The frames that were keyed: those between two ranges are only black in the file."""
        return sum(b - a + 1 for a, b in jobs.keyed_parts(j)) or self._disk(j)["check"]["count"]

    def _check_next(self):
        """The next clip that was keyed, once nothing else runs: neither the key nor what goes back to another
        program waits for this."""
        while self._check_todo and not (self._check or self.checker.running or self._running):
            j = self._check_todo.pop(0)
            if j not in self.jobs or self._disk(j)["check"]:
                continue
            try:
                argv = jobs.check_cmd(j, self.run_settings(), self.s.engine_dir)
            except OSError as e:
                self.log.line(f"[error] {e}")
                continue
            if argv:
                self._check = j, time.monotonic()
                self._measured = 0, 0
                self.checker.run([Cmd(argv, quiet=True)])
        self._show_checks()
        self._say_now()

    def _hold_check(self):
        """Something more important starts, or the clip left the queue. What is still to check goes on after it."""
        if self._check:
            self._check_todo.insert(0, self._check[0])
            self._check = None  # before stop(): its end isn't a failure
            self.checker.stop()

    def _check_asked(self):
        """The section's button: check the clip, or stop."""
        j = self._sel()
        if self._check and self._check[0] is j or j in self._check_todo:
            self._hold_check()
            self._check_todo.clear()
            self._show_checks()
        else:
            self._check_todo.insert(0, j)
            self._check_next()

    def _check_output(self, text: str):
        if self._check is None:
            return
        at = CHECK_RE.findall(text)
        if at:
            self._measured = tuple(map(int, at[-1]))
            self._say_now()
        if at and self._sel() is self._check[0]:
            self.fine.check_note.setText(tr("Measuring the frames…") + " {}/{}".format(*at[-1]))
        rest = CHECK_RE.sub("", text)
        if rest.strip():
            self.log.feed(rest)

    def _checked(self, ok: bool):
        now, self._check = self._check, None
        if now:
            j = now[0]
            self._disks.pop(id(j), None)
            found = self._found(j) if ok else None
            if found is None:
                self.log.line(tr("The frames of {name} could not be checked. The key itself is fine.", name=j.name))
            else:
                self.log.line(tr("Frames to check in {name}: {n} of {total} (measured in {s} s).", name=j.name, n=len(found),
                                 total=self._measured_n(j), s=round(time.monotonic() - now[1])))
                empty = self._disk(j)["check"].get("empty")
                if empty and not j.empty:
                    self.log.line("[warn] " + self._empty_text(j))
                if (found or empty) and self._sel() is j and not self._running and self._test is None and not self._fail:
                    self._idle_status()
        self._check_next()

    def _check_seen(self, frame: int):
        j = self._sel()
        d = self._disk(j)["check"] if j else None
        if d is None or frame not in [c.frame for c in self.preview.checks]:
            return
        d["seen"] = sorted(set(d.get("seen", ())) ^ {frame - jobs.keyed(j, self.run_settings())[0]})
        try:
            jobs.check_write(jobs.job_out_dir(j, self.run_settings()), jobs.raw_clip_name(j.input), d)
        except OSError as e:
            self.log.line(f"[error] {e}")  # it stays seen until the clip is chosen again
        self._checks_changed()

    def _check_level(self):
        self.s.set("key/check_level", self.fine.level.current())
        self._checks_changed()

    def _checks_changed(self):
        self._show_checks()
        if not self._running and self._test is None:
            self._idle_status()

    # ================================================================ running

    def _set_running(self, on: bool):
        """During a run only Stop works: the inspector and the queue's edit buttons are locked."""
        self._running = on
        if on:
            self.mark_btn.hide()
            self._clock_start()
        self._show_time()
        self._show_span()
        for g in self.sections.values():
            g.body.setEnabled(not on)
        for w in (self.fmt, self.out_where):
            w.setEnabled(not on)
        self._lock()
        self._actions()

    def _can_run(self) -> bool:
        """The engine and ffmpeg are there, and no other screen keeps the GPU (asked)."""
        problem = self.s.problem()
        if problem:
            QMessageBox.warning(self, tr("Engine not ready"),
                                tr("{problem}\nOpen Settings first.", problem=problem))
            return False
        if not shutil.which("ffmpeg") or (MLX and not shutil.which("ffprobe")):
            QMessageBox.warning(self, tr("ffmpeg is missing"),
                                tr("ffmpeg is missing. Open Settings and run step 1, Helper tools."))
            return False
        other = self.others_working()
        return not other or ask(
            self, tr("Stop the other job?"),
            tr("{name} is still working and needs the GPU. Stop it and start keying?", name=tr(other)),
            tr("Stop and key"), tr("Cancel"))

    def key_clip(self, j: Job):
        """From the Mask screen: this clip, with the hint just made for it."""
        if j in self.jobs:
            self.list.setCurrentRow(self.jobs.index(j))
            self.start(j)

    def start(self, only: Job | None = None):
        if self._running or self._test:
            return
        todo = self._to_apply()
        if todo:
            self._apply(todo)
            return
        problem = self.s.problem()
        if problem:
            QMessageBox.warning(self, tr("Engine not ready"),
                                tr("{problem}\nOpen Settings first.", problem=problem))
            return
        if not shutil.which("ffmpeg") or (MLX and not shutil.which("ffprobe")):
            QMessageBox.warning(self, tr("ffmpeg is missing"),
                                tr("ffmpeg is missing. Open Settings and run step 1, Helper tools."))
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
        todo = [only] if only else [self._sel()] if self._only_this() else [j for j in self.jobs if j.status != "done" or self._outdated(j)]
        if not todo:
            if not self.jobs:
                QMessageBox.information(self, tr("Nothing to do"),
                                        tr("Add clips first. Drag them into the queue or press Add files."))
                return
            if not ask(self, tr("Key all clips again?"), tr("Every clip in the queue is already keyed."),
                       tr("Key again"), tr("Cancel")):
                return
            todo = list(self.jobs)
        used: dict = {}
        for j in self.jobs:
            used.setdefault(jobs.out_key(j, s), []).append(j)
        clash = [j.name for same in used.values() if len(same) > 1 and any(j in todo for j in same) for j in same]
        if clash:
            QMessageBox.warning(self, tr("Same files"), tr(
                "These clips would write over each other. Choose another folder for one of them, under Outputs, "
                "This clip's folder:") + "\n" + "\n".join(clash))
            return
        other = self.others_working()
        if other and not ask(
                self, tr("Stop the other job?"),
                tr("{name} is still working and needs the GPU. Stop it and start keying?", name=tr(other)),
                tr("Stop and key"), tr("Cancel")):
            return
        self.preview.pause()
        self._fail = None
        self.alert.hide()
        self.status_line.set("run")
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
        self._apply_only, self._not_applied = False, []
        self._hold_check()
        self.refiner.stop_worker()  # its frames take memory the engine can use
        self.kept.close()
        self._set_running(True)
        self.run_started.emit()
        self._run_next()

    def _run_next(self):
        if self._stop_all or not self._run_list:
            self._all_finished()
            return
        j = self._run_list.pop(0)
        if self._apply_only:
            self._apply_one(j)
            return
        self._cur = j
        j.status, j.made, j.empty = "running", None, False  # what is there is written over now
        self._paint_item(self.jobs.index(j))
        s, self._retry = (self._retry or self._cur_settings), None
        self._oom, self._used_chunk, self._engine_at = False, None, jobs.Progress()
        self._clock_part()
        if not j.input.exists():
            self.log.line("[error] " + tr("This file could not be read: {path}. Check that it still exists.", path=j.input))
            self._on_job_finished(False)
            return
        out = jobs.job_out_dir(j, s)
        out.mkdir(parents=True, exist_ok=True)
        eng = self.s.engine_dir
        py = str(jobs.venv_python(eng))
        self.progress.setRange(0, 0)
        self.progress.setFormat("%p%")
        self._phase = tr("Clip {i}/{n}: {name}", i=self._done_count + 1, n=self._total, name=j.name)
        self.status.setText(self._phase + " · " + tr("starting…"))
        self.log.line("═" * 70)
        self.log.line(tr("Keying {name}  →  {folder}", name=j.name, folder=out))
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
        self.list.viewport().update()  # the running clip's row shows the percentage

    def _parse_line(self, line: str):
        if not line:
            return
        m = REFINE_RE.search(line)
        if m:
            self.progress.setRange(0, int(m[2]))
            self.progress.setValue(int(m[1]))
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
        at, m = self._engine_at.feed(line), WINDOW_RE.search(line)
        if at:
            self.progress.setRange(0, at[1])
            self.progress.setValue(at[0])
            if jobs.RANGE_RE.search(line):
                self.progress.setFormat("%p%")
            if self._engine_at.frames and self._engine_at.keyed:  # little GPU memory: the frames come after the windows
                n = self._engine_at.frames
                self.progress.setFormat(tr("Keying {i}/{n} (%p%)", i=self._engine_at.written or 0, n=n))
                self.status.setText(self._phase + " · " + tr("stage 2: rendering frames…"))
                return
        if m:
            i, n = int(m.group(1)), int(m.group(2))
            self.progress.setFormat(tr("Temporal window {i}/{n} (%p%)", i=i, n=n))
            self.status.setText(self._phase + " · " + tr("keying"))
            return
        for needle, label in PHASES:
            if needle in line:
                self.status.setText(f"{self._phase} · {tr(label)}")
                if needle == "wrote ":
                    self.progress.setRange(0, 1)
                    self.progress.setValue(1)
                return
        if "out of memory" in line.lower() or "insufficient memory" in line.lower():
            self.log.line(self._oom_tip(), advice=True)

    @staticmethod
    def _oom_tip() -> str:
        return (tr("Tip: out of memory. Choose FP16 or 8-bit in Model precision, or a single-frame "
                   "temporal window.") if MLX else
                tr("Tip: out of memory. Set GPU memory to Manual with a smaller temporal window and "
                   "Low-memory mode, and close other heavy apps.") if WRAPPED else
                tr("Tip: the GPU ran out of memory. Close other GPU apps, or set GPU memory to Manual "
                   "with a smaller temporal window and Low-memory mode."))

    def _test_output(self, text: str):
        self.log.feed(text)
        if PHASES[0][0] in text:
            self.status.setText(tr(PHASES[0][1]))

    def _open_memory(self, *_):
        """From the box of a clip that ran out of memory."""
        self.tabs.setCurrentIndex(next(i for i in range(self.tabs.count()) if self.tabs.tabData(i) == "key"))
        g = self.sections["memory"]
        g.set_open(True)
        QTimer.singleShot(0, self, lambda: self.pages.currentWidget().ensureWidgetVisible(g))
        g.head.setFocus()

    def _on_job_finished(self, ok: bool):
        if self._applying:
            self._applied(ok)
            return
        j = self._cur
        if self._retry_out_of_memory(ok, j):
            return
        self._proof = []
        argv = jobs.empty_cmd(j, self._cur_settings, self.s.engine_dir) if ok and FINE and j else None
        if argv:
            self.status_line.set("run", tr("Checking the result…"))
            self.prover.run([Cmd(argv, quiet=True)])
        else:
            self._job_ended(ok)

    def _job_ended(self, ok: bool):
        j = self._last = self._cur
        self._cur = None
        prep = getattr(self, "_prep_dir", None)
        self._prep_dir = None
        if prep is not None:
            shutil.rmtree(prep, ignore_errors=True)
        if j is None:
            return
        if ok:
            j.status, j.made = "done", jobs.recipe(j, self._cur_settings)
            j.empty = "".join(self._proof).split() == ["empty"]
            if FINE and j not in self._check_todo:
                self._check_todo.append(j)
        elif self._stop_all:
            j.status = "cancelled"
        else:
            j.status, j.note = "failed", (j.note or N_("see log"))
            self._fail = (j.name, self._oom)
        self._disks.clear()
        self._paint_item(self.jobs.index(j))
        if self._sel() is j:
            self._show_result(j)
        if ok and FINE and jobs.to_refine(j, self._disk(j)):  # adjusted before it was keyed (again)
            self._apply_one(j)
            return
        self._done_count += 1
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
        failed = sum(1 for j in self.jobs if j.status == "failed") + len(self._not_applied)
        self._set_running(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if not failed and not self._stop_all else 0)
        self.progress.setFormat("%p%")
        if self._stop_all:
            msg = (tr("Stopped. Done: {done}. Failed: {failed}.", done=done, failed=failed) if failed
                   else tr("Stopped. Done: {done}.", done=done))
        elif self._apply_only and not failed:
            msg = tr("Adjustments applied. Clips: {n}.", n=self._total)
        else:
            msg = (tr("Finished. Done: {done}. Failed: {failed}.", done=done, failed=failed) if failed
                   else tr("Finished. Done: {done}.", done=done))
        blank = [] if self._apply_only or self._stop_all else [j for j in self.jobs if self._is_empty(j)]
        if blank:
            self.progress.setValue(0)
            msg = self._empty_text(blank[0]) if len(blank) == 1 else tr(
                "Clips that came out empty: {names}. Mark the subject on the Mask screen.", names=", ".join(j.name for j in blank))
        elif not failed and not self._stop_all and not self._apply_only and self._total == 1 and self._last:
            files = jobs.expected_outputs(self._last, self._cur_settings)
            msg = tr("Keyed. Files: {files}. Folder: {folder}", files=", ".join(p.name for p in files.values() if p.exists()),
                     folder=jobs.job_out_dir(self._last, self._cur_settings))
        self.status_line.set("halt" if self._stop_all else "warn" if failed or blank else "ok", ui.foldable(msg))
        if blank:
            self._say_empty(blank[0])
            self.status_line.set("warn", msg)
        if failed and self._fail and not self._stop_all:  # the same failure in three places: row, here, log
            name = html.escape(self._fail[0])
            self.alert_text.setText(
                f"<b>{name}</b><br>{html.escape(self._oom_tip())}" + (
                    "" if MLX else f"<br><a href='#' style='color:{C['acc']}'>{tr('Open GPU memory')}</a>")
                if self._fail[1] else tr("<b>{name}</b> failed. The log is open with the details.", name=name))
            self.alert.show()
            if not self._fail[1]:
                self.log_wanted.emit()
        self._ended = msg.split(". ")[0].rstrip(".") if self._stop_all or failed or blank else \
            tr("Finished in {time}", time=clock(time.monotonic() - self._began))
        self._actions()
        self.log.line(msg)
        self._say_now()
        self._save_queue()
        notify("CorridorKey 2.0", msg)
        QApplication.alert(QWidget.window(self))  # self.window is a menu here; taskbar flash / dock bounce if the window is in the back
        j = self._sel()
        if j:
            self._show_result(j)
        if self.host and not self._stop_all and not failed and not blank and self.jobs and self.jobs[0].status == "done":
            self._send()  # "Key and send": only a run that ended well goes back by itself
        else:
            self._check_next()

    def stop(self):
        self.stop_raw()
        for r in (self.test_runner, self.kept, self.hinter):
            if r.running:
                r.stop()
        if self.prover.running:  # the key itself is done
            self._stop_all, self._run_list = True, []
            self.prover.stop()
            return
        if not self.runner.running:
            return
        self._stop_all = True
        self._run_list = []
        self.status.setText(tr("Stopping… (cleaning up temp files)"))
        self.runner.stop()

    # ================================================================ test of one frame

    def test_frame(self, frames: tuple[int, ...] = ()):
        """Keys only the frame in the viewer (or these), with the same engine and settings, in a temporary folder.
        The clip's outputs and its state in the queue stay as they are.
        shortcut: a frame goes to the engine as one image (a video frame through ffmpeg), so it has no
        neighbours for the temporal window; edges can flicker less in the real run than the test suggests."""
        j, at = self._sel(), frames or (self.preview.frame,)
        if j is None or self._running or self._test or not self.preview.count or not self._can_run():
            return
        self.preview.pause()
        s, d, fps = self.run_settings(), self._test_dir, self.preview.fps
        shutil.rmtree(d, ignore_errors=True)
        src = d / j.name
        src.mkdir(parents=True, exist_ok=True)
        cmds: list[Cmd] = []

        def one(path: Path, i: int, to: Path) -> Path | None:
            """Frame i of path: copied from a sequence, read by ffmpeg from a video."""
            if path.is_dir():
                fr = _frames(path)
                if not 0 <= i < len(fr):
                    return None
                to = to.with_name(to.stem + fr[i].suffix)
                shutil.copy2(fr[i], to)
                return to
            if is_still(path):
                return path if i == 0 else None
            args = frame_args(path, Info(0, fps), i)
            cmds.append(Cmd(["ffmpeg", "-v", "error", "-y", *args, "-frames:v", "1", str(to)], quiet=True))
            return to

        hint, mode = None, "none"
        try:
            if None in [one(j.input, i, src / f"frame_{k:06d}.png") for k, i in enumerate(at)]:
                return
            if j.hint_mode == "none" or not j.hint_path:
                pass
            elif j.hint_mode == "first" or len(at) == 1:
                begins = j.span[0] if j.span and j.hint_mode == "first" else 0
                hint, mode = one(j.hint_path, at[0] - begins, d / "hint.png"), "first"
            else:  # each frame with its own hint
                hint, mode = d / "hint", "video"
                hint.mkdir()
                if None in [one(j.hint_path, i, hint / f"hint_{k:06d}.png") for k, i in enumerate(at)]:
                    hint = None
        except OSError as e:
            self.status_line.set("err", str(e))
            return
        if j.hint_mode == "first" and hint is None:
            self.log.line(tr("The test leaves the first-frame hint out: it belongs to frame {n}.", n=(j.span or [0])[0] + 1))
        tj = Job(source=src, input=src, kind="frames", hint_mode=mode if hint else "none", hint_path=hint,
                 out_dir=d / "out")
        ts = replace(s, outputs=[k for k in jobs.ALL_OUTPUTS if k in s.outputs or k in ("alpha", "cutout")],
                     num_frames=-1, out_parent=None, cutout_linear=False, mlx_window=1,
                     frame_linear=j.kind == "frames" and s.frame_linear)
        if len(at) > 1:  # they aren't neighbours: no window over them, and no matte of one as the hint of the next
            ts = replace(ts, auto_memory=False, hann_chunk=1, hann_stride=1, carry_hint=False,
                         low_vram=s.low_vram and not s.auto_memory)
        self.mark_btn.hide()
        self.run_started.emit()  # the other screens give the GPU back
        self.refiner.stop_worker()  # it may still read the test of before
        shown = ", ".join(str(i + 1) for i in at)
        self._test = dict(job=j, frames=at, tj=tj, ts=ts, t0=time.monotonic(), phase="read")
        self._clock_start()
        self.alert.hide()
        self.status_line.set("run", tr("Testing frame {n}…", n=shown) if len(at) == 1 else tr("Testing frames {n}…", n=shown))
        self.progress.setRange(0, 0)
        self.log.line("═" * 70)
        self.log.line(tr("Test of {name}, frame {n}  →  {folder}", name=j.name, n=shown, folder=d))
        self._actions()
        s.temp_dir.mkdir(parents=True, exist_ok=True)
        self.test_runner.run(cmds)

    def _test_step(self, ok: bool):
        t = self._test
        if t is None:
            return
        if ok and t["phase"] == "read":  # the frame is on disk: now the engine
            t["phase"] = "key"
            tj, ts, eng = t["tj"], t["ts"], self.s.engine_dir
            (t["tj"].out_dir).mkdir(parents=True, exist_ok=True)
            if MLX:
                plan = jobs.mlx_plan(tj, ts, ts.temp_dir)
                if not plan.ok:
                    self.log.line(f"[error] {plan.message}")
                    return self._test_step(False)
                t["prep"] = plan.prep_dir
                env = {"TMPDIR": str(ts.temp_dir), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                cmds = [Cmd(a) for a in plan.prep] + [Cmd(
                    [str(jobs.venv_python(eng)), *jobs.build_args_mlx(plan, tj, ts, eng)], cwd=eng, env=env)]
            else:
                argv, env = jobs.key_cmd(tj, ts, eng)
                cmds = [Cmd(argv, cwd=eng, env=env)]
                # what stays set in an open engine: the other ways of running, and the limit on the GPU's memory
                if not WRAPPED and ts.shared_vram and not (ts.low_vram and not ts.auto_memory):
                    self.kept.run(cmds)
                    return
            self.test_runner.run(cmds)
            return
        self._test = None
        self._show_time()
        if t.get("prep"):
            shutil.rmtree(t["prep"], ignore_errors=True)
        at, j = t["frames"], t["job"]
        n, many = ", ".join(str(i + 1) for i in at), len(at) > 1
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        srcs = self._outputs(t["tj"].out_dir, t["tj"].input, TEST_VIEW, at) if ok else []
        pair = jobs.refine_input(t["tj"].out_dir, jobs.raw_clip_name(t["tj"].input)) if FINE else None
        if pair:  # the test shows the clip's adjustments too
            src = jobs.refine_source(t["tj"], t["ts"])
            srcs = [self._fine_src(x.label, k, pair, src, at) if (k := next((k for k in FINE_VIEW if x.label == TEST_VIEW[k]), ""))
                    else x for x in srcs]
        if srcs:
            took = round(time.monotonic() - t["t0"])
            msg = (tr("Test of frames {n} ready in {s} s. The clip's outputs were not changed.", n=n, s=took) if many else
                   tr("Test of frame {n} ready in {s} s. The clip's outputs were not changed.", n=n, s=took))
            self.status_line.set("ok", msg)
            self._test_job, self._test_srcs = j, srcs
            if self._sel() is j:
                self._update_preview(j, prefer=TEST_VIEW["cutout"])
                self.preview.set_mode("three" if many else "wipe")
                self._show_marks()
                if many:
                    self._idle_status()
        else:
            stopped = self.test_runner._stopping or self.kept._stopping
            msg = tr("Test of frame {n} stopped.", n=n) if stopped else tr("Test of frame {n} failed. See the log.", n=n)
            self.status_line.set("halt" if stopped else "err", msg)
            if not stopped:
                self.log_wanted.emit()
        self.log.line(msg)
        self._actions()

    def shutdown(self):
        """Closing the window: nothing of this screen keeps running, and the test folder goes away."""
        self._test = None
        if FINE and self.fine.moving:
            self._save_queue()
        if self.test_runner.running:
            self.test_runner.stop()
            self.test_runner.wait(5000)
        if self.kept.running:
            self.kept.stop()
        self.kept.close()
        if self.hinter.running:
            self.hinter.stop()
            self.hinter.wait(5000)
        self._raw_ask = []
        if self._raw_info:
            self._raw_info.stop()
        if self._raw_dlg:
            self._raw_dlg.reject()
        self._hold_check()
        self._check_todo.clear()
        if self.prover.running:
            self._stop_all, self._run_list = True, []
            self.prover.stop()
        self.checker.wait(3000)
        self.preview.cleanup()
        self.refiner.stop_worker()
        for f in self.preview_files:
            f.unlink(missing_ok=True)
        shutil.rmtree(self._test_dir, ignore_errors=True)

    @property
    def busy(self) -> bool:
        return self.runner.running

    @property
    def working(self) -> bool:
        """Anything at all: a test and a camera RAW too, which busy leaves out."""
        return self._running or self._test is not None or self.raw_runner.running or self.checker.running or self.hinter.running
