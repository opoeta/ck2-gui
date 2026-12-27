"""Main window: rail of screens on the left, the screen, and a bar with the log, the engine and the GPU."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QProcess, QRectF, QSize, Qt, QTimer, QTranslator, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from . import i18n, ui
from .i18n import tr
from .key_tab import KeyTab
from .mask_tab import MaskTab
from .procs import ask
from .remove_tab import RemoveTab
from .settings import AppSettings
from . import cli
from .gpu import GPUS
from .plat import APP_ROOT, BACKEND, GPU, IS_MAC, fix_path, mac_hardware
from .setup_tab import SetupTab
from .tools import resource_root
from .tour import Stop, Tour
from .train_tab import TrainTab

apply_dark_theme = ui.apply_theme  # the name the test scripts know


RAIL = 82  # wide enough for "Configurações" and "Einstellungen"


class RailButton(QAbstractButton):
    """One screen of the rail: icon and name, what it is for in the tooltip. The active one has a
    lighter square and a bar at the window's edge, so it isn't told by colour alone."""

    def __init__(self, icon: str, name: str, tip: str, parent=None, label: str = ""):
        super().__init__(parent)
        self._icon, self._label = icon, label
        self.setFixedSize(RAIL, 56 if label else 44)
        f = self.font()
        f.setPixelSize(11)
        self.setFont(f)
        self.setToolTip(tip)
        self.setAccessibleName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(4, 2, RAIL - 8, self.height() - 4)
        on = self.isChecked()
        if on or self.underMouse():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(ui.C["bg3"] if on else ui.C["bg2"]))
            p.drawRoundedRect(box, 6, 6)
        if on:
            p.setBrush(QColor(ui.C["acc"]))
            p.drawRoundedRect(QRectF(0, box.center().y() - 12, 2, 24), 1, 1)
        col = "#FFFFFF" if on else ui.C["t1"] if self.underMouse() else ui.C["t2"]
        p.drawPixmap(QRectF(RAIL / 2 - 10, 10 if self._label else 12, 20, 20).toRect(), ui.pixmap(self._icon, col, 60))
        if self._label:
            p.setPen(QColor(col))
            text = self.fontMetrics().elidedText(self._label, Qt.TextElideMode.ElideRight, RAIL - 10)
            p.drawText(QRectF(4, 33, RAIL - 8, 18), Qt.AlignmentFlag.AlignCenter, text)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ui.C["acc"]), 2))
            p.drawRoundedRect(box.adjusted(1, 1, -1, -1), 5, 5)


class GpuMonitor(QLabel):
    """Polls nvidia-smi every 3 s while the window is visible."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("muted")
        self._p: QProcess | None = None
        self._t = QTimer(self, interval=3000)
        self._t.timeout.connect(self._poll)
        if IS_MAC:
            self.setText(mac_hardware())
        elif shutil.which("nvidia-smi"):
            self._t.start()
            self._poll()
        else:
            self.setText(tr("GPU readout: NVIDIA only"))

    def _poll(self):
        if self._p is not None or not self.window().isVisible():
            return
        p = QProcess(self)
        p.finished.connect(self._done)
        p.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._done(-1, None))
        self._p = p
        p.start("nvidia-smi", ["--query-gpu=name,memory.used,memory.total,utilization.gpu,"
                               "temperature.gpu", "--format=csv,noheader,nounits"])

    def _done(self, code, _):
        out = bytes(self._p.readAllStandardOutput()).decode(errors="replace").strip()
        self._p.deleteLater()
        self._p = None
        if code != 0 or not out:
            self.setText(tr("GPU readout unavailable"))
            return
        name, used, total, util, temp = (["", *(x.strip() for x in out.splitlines()[0].split(","))] + [""] * 5)[1:6]
        name = name.replace("NVIDIA GeForce ", "")
        try:
            used, total = (f"{int(x) / 1024:.1f}" for x in (used, total))
        except ValueError:  # "[N/A]": a virtual GPU, or a driver that doesn't tell
            self.setText(f"{name}  ·  " + tr("GPU readout unavailable") if name else tr("GPU readout unavailable"))
            return
        # some drivers give a temperature with decimals, or none
        util, temp = (x.split(".")[0] if x[:1].isdigit() else "–" for x in (util, temp))
        self.setText(tr("{name}  ·  GPU memory {used}/{total} GB  ·  {load}%  ·  {temp}°C", name=name, used=used,
                        total=total, load=util, temp=temp))


class MainWindow(QMainWindow):
    def __init__(self, initial_paths: list[Path], host: dict | None = None):
        super().__init__()
        from . import __version__
        self.setWindowTitle(f"CorridorKey 2.0  ·  {host['name'] if host else __version__}")
        icon = APP_ROOT / "ck2-gui.svg"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1600, 900)
        self.setMinimumSize(1100, 620)
        self.setAcceptDrops(not host)  # what the screens leave: the clip column, Train, Settings
        self.s = AppSettings()

        self.tabs = QTabWidget()
        self.setup = SetupTab(self.s)
        self.host, self._tour = host, None
        self.key = KeyTab(self.s, host=host)
        self.key.sent.connect(self.close)
        self.mask = MaskTab(self.s, self.key)      # tracks a selection: hint, garbage matte, final matte, shapes
        self.remove = RemoveTab(self.s, self.key)  # paints tracked objects out of the clip
        self.train = TrainTab(self.s, self.key)    # TuNet: learns a look from example frames
        nat = QKeySequence.SequenceFormat.NativeText
        rail = QFrame()
        rail.setObjectName("railbox")
        rail.setFixedWidth(RAIL)
        rl = QVBoxLayout(rail)
        rl.setContentsMargins(0, 8, 0, 8)
        rl.setSpacing(0)
        self.rail = QButtonGroup(self)
        for i, (tab, icon, name, digits, what) in enumerate((  # Mask took the place of two screens and kept both their keys
                (self.key, "key", tr("Key"), "1", tr("There is a green or blue screen: takes it out.")),
                (self.mask, "hint", tr("Mask"), "23", tr("There is no screen, or the key needs help: click what stays and track it.")),
                (self.remove, "remove", tr("Remove"), "4", tr("Erases an object and fills in the background.")),
                (self.train, "train", tr("Train"), "5", tr("Repeats on the whole clip a retouch made on a few frames.")),
                (self.setup, "setup", tr("Settings"), "6", ""))):
            self.tabs.addTab(tab, name)
            keys = [QKeySequence(f"Ctrl+{d}") for d in digits]
            b = RailButton(icon, name, f"{name} ({', '.join(k.toString(nat) for k in keys)})" + (f"\n{what}" if what else ""),
                           label=name)
            b.setVisible(not (host and tab in (self.remove, self.train)))  # a plugin sent one clip to be keyed
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, i=i: self.tabs.setCurrentIndex(i))
            for k in keys:
                QShortcut(k, self).activated.connect(lambda i=i: self.tabs.setCurrentIndex(i))
            self.rail.addButton(b, i)
            rl.addWidget(b)
        rl.addStretch()
        self.help_btn = RailButton("help", tr("Help"), tr("Help") + f" ({QKeySequence(Qt.Key.Key_F1).toString(nat)})")
        self.help_btn.clicked.connect(self._help_menu)
        QShortcut(QKeySequence(Qt.Key.Key_F1), self).activated.connect(self.open_manual)
        rl.addWidget(self.help_btn)
        bug = RailButton("bug", tr("Report a bug"), tr("Report a bug") + "\n" + tr(
            "Collects your logs and opens a GitHub issue (you check it before sending)"))
        bug.clicked.connect(self.report_bug)
        rl.addWidget(bug)
        self.tabs.tabBar().hide()
        self.tabs.setDocumentMode(True)
        for t in (self.mask, self.remove):
            self.key.jobs_changed.connect(t.refresh_clips)
            self.key.run_started.connect(t.release)
            self.train.run_started.connect(t.release)
            t.request_key.connect(self._key_clip)
            t.request_setup.connect(lambda: self.tabs.setCurrentWidget(self.setup))
        self.key.others_working = self._busy_sam
        self.setup.can_restart = lambda: not (self.key.working or self.setup.busy or self._busy_sam())
        self.setup.hosted = bool(host)
        self.setup.updates_box.setVisible(not host)  # a plugin waits for this window
        self.train.run_started.connect(self.key.kept.close)
        self.setup.runner.busy_changed.connect(lambda on: on and self.key.kept.close())  # it may replace the engine
        self.key.run_started.connect(self.train.shutdown)  # asked first; training is saved
        self.mask.applied.connect(self.key.job_updated)
        self.setup.roto_models_changed.connect(self.mask.refresh_clips)

        self.setup.open_screen.connect(lambda name: self.tabs.setCurrentWidget(getattr(self, name)))
        self.setup.engine_changed.connect(self.key.refresh_engine)
        self.key.request_setup.connect(lambda: self.tabs.setCurrentWidget(self.setup))
        self.key.request_hint.connect(self._hint_for)
        self.tabs.currentChanged.connect(self._tab_changed)
        for x in (self.tabs, *self.findChildren(QScrollArea)):
            x.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Tab stops on controls; an area scrolls to the one it reaches

        # ---- the bar at the bottom: log (closed: its last line), engine, GPU
        bar = QFrame()
        bar.setObjectName("sbar")
        bar.setFixedHeight(26)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(4, 0, 10, 0)
        bl.setSpacing(12)
        self.log_btn = QPushButton(tr("Log"))
        self.log_btn.setObjectName("logt")
        self.log_btn.setCheckable(True)
        self.log_btn.setToolTip(tr("Show or hide the log") + f" ({QKeySequence('Ctrl+L').toString(nat)})")
        self.log_btn.toggled.connect(self.set_log)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(self.log_btn.toggle)
        self.last_lbl = ui.Elided()
        self.last_lbl.setObjectName("muted")
        self.last_lbl.setFont(ui.mono(11))
        self.engine_ic = QLabel()
        self.engine_ic.setFixedSize(14, 14)
        self.engine_ic.setScaledContents(True)
        self.engine_lbl = ui.Elided(mode=Qt.TextElideMode.ElideMiddle)
        self.engine_lbl.setObjectName("muted")
        self.engine_lbl.natural = True  # its own width; the last log line gives way first
        self.engine_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        gpu = GpuMonitor(self)
        self.now_lbl = ui.Elided()  # what runs and how long it still takes, on every screen
        self.now_lbl.natural = True
        self.now_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.now_lbl.setAccessibleName(tr("Status"))
        self.now_lbl.hide()
        self.key.now.connect(lambda text: (self.now_lbl.setText(text), self.now_lbl.setVisible(bool(text))))
        bl.addWidget(self.log_btn)
        bl.addWidget(self.now_lbl)
        bl.addWidget(self.last_lbl, 1)
        self.new_btn = QPushButton()  # a new version; Settings has the rest
        self.new_btn.setObjectName("logt")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.clicked.connect(lambda: self.tabs.setCurrentWidget(self.setup))
        self.new_btn.hide()
        self.setup.updates.found.connect(lambda v: (self.new_btn.setText(tr("Version {version} is available", version=v)),
                                                    self.new_btn.setVisible(bool(v))))
        bl.addWidget(self.new_btn)
        bl.addWidget(ui.line(vertical=True))
        eng = QHBoxLayout()
        eng.setSpacing(5)
        eng.addWidget(self.engine_ic)
        eng.addWidget(self.engine_lbl)
        bl.addLayout(eng)
        bl.addWidget(ui.line(vertical=True))
        bl.addWidget(gpu)
        for t in self._screens():
            t.log.last_raw = t is self.setup  # elsewhere only the app's own lines: the engine's stay in the log
            t.log.last.connect(lambda line, t=t: self.tabs.currentWidget() is t and self.last_lbl.setText(line))
            t.log_panel.closed.connect(lambda: self.log_btn.setChecked(False))
        self.key.log_wanted.connect(lambda: self.log_btn.setChecked(True))
        self.set_log(False)

        page = QVBoxLayout()
        page.setSpacing(0)
        page.addWidget(self.tabs, 1)
        page.addWidget(ui.line())
        page.addWidget(bar)
        central = QWidget()
        central.setObjectName("page")
        cl = QHBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(rail)
        cl.addWidget(ui.line(vertical=True))
        cl.addLayout(page, 1)
        inner = QHBoxLayout()  # one list of clips for the screens that work on one
        inner.setSpacing(0)
        inner.addWidget(self.key.queue_pane)
        inner.addWidget(self.key.queue_line)
        page.removeWidget(self.tabs)
        inner.addWidget(self.tabs, 1)
        page.insertLayout(0, inner, 1)
        self.key.list.currentRowChanged.connect(lambda _: self._follow_list())
        self.key.jobs_changed.connect(self._follow_list)
        self.key.list.itemClicked.connect(lambda _: self._follow_list(True))
        self.key.list.itemActivated.connect(lambda _: self._follow_list(True))
        self.setCentralWidget(central)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(lambda: self._to_key(self.key._add_files))
        QShortcut(QKeySequence("Ctrl+Shift+O"), self).activated.connect(lambda: self._to_key(self.key._add_folder))
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self).activated.connect(
                lambda: self.tabs.currentWidget() is self.key and self.key.start_btn.isEnabled()
                and self.key.start())
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self).activated.connect(
            lambda: self.tabs.currentWidget() is self.key and self.key.stop_btn.isEnabled() and self.key.stop())
        self._update_engine_lbl()
        self.setup.engine_changed.connect(self._update_engine_lbl)
        self.setup.checked.connect(self._update_engine_lbl)
        self._tab_changed(0)

        if self.s.problem():
            self.tabs.setCurrentWidget(self.setup)  # triggers check_all via _tab_changed
        if initial_paths:
            self.key.add_paths(initial_paths)
            if not self.s.problem():
                self.tabs.setCurrentWidget(self.key)

    def report_bug(self):
        from .bugreport import BugReportDialog
        logs = {"setup": self.setup.log.toPlainText(), "key": self.key.log.toPlainText(),
                "mask": self.mask.log.toPlainText(), "remove": self.remove.log.toPlainText(), "train": self.train.log.toPlainText()}
        BugReportDialog(self.s, logs, self).exec()

    def _screens(self):
        return self.key, self.mask, self.remove, self.train, self.setup

    def set_log(self, on: bool):
        """One switch for every screen: the log of the screen in view opens at its bottom."""
        pm = QPixmap(96, 48)  # chevron and log icon, as one icon of the button
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.drawPixmap(0, 6, 36, 36, ui.pixmap("down" if on else "chev", ui.C["t2"], 36))
        p.drawPixmap(48, 0, 48, 48, ui.pixmap("log", ui.C["t2"], 48))
        p.end()
        pm.setDevicePixelRatio(3)
        self.log_btn.setIcon(QIcon(pm))
        self.log_btn.setIconSize(QSize(32, 16))
        for t in self._screens():
            t.log_panel.setVisible(on)

    def _key_clip(self, job):
        self.tabs.setCurrentWidget(self.key)
        self.key.key_clip(job)

    def _help_menu(self):
        m = QMenu(self)
        m.addAction(tr("User manual"), self.open_manual).setShortcut(QKeySequence(Qt.Key.Key_F1))
        if not self.host:
            m.addAction(tr("Guided tour"), self.start_tour)
        m.exec(self.help_btn.mapToGlobal(self.help_btn.rect().topRight()))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.host:
            e.acceptProposedAction()

    def dropEvent(self, e):
        """Files dropped outside the screens that take them: into the queue, and open on the screen that shows them."""
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        e.acceptProposedAction()
        tab = self.tabs.currentWidget()
        if tab in (self.mask, self.remove) and not tab.working():
            tab._add_clip(paths)
            return
        if tab in (self.train, self.setup):
            self.tabs.setCurrentWidget(self.key)
        self.key.add_paths(paths)

    def open_manual(self):
        folder = resource_root() / "manual"
        page = folder / f"{i18n.current}.html"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(page if page.exists() else folder / "en.html")))

    def first_tour(self):
        """Once, and only when the engine can already do what the tour shows."""
        if not (self.host or self.s.get("tour/seen", False) or self.s.problem()):
            self.start_tour()

    def start_tour(self):
        if self._tour or self.host:
            return
        k, nat = self.key, QKeySequence.SequenceFormat.NativeText
        here = lambda: self.tabs.setCurrentWidget(k)  # noqa: E731
        self._tour = Tour(self, [
            Stop(tr("Start here"), tr("Drop a clip with a green or blue screen on this list, or click Add files."),
                 lambda: k.queue_pane, here),
            Stop(tr("Take out the background"), tr("This button does it. The format and the folder are already chosen. {keys} does the same.",
                 keys=QKeySequence("Ctrl+Enter").toString(nat)), lambda: k.start_btn, here),
            Stop(tr("Check the result"), tr("The checkerboard shows what became transparent. Curtain compares before and after."),
                 lambda: k.preview, here),
            Stop(tr("Find your files"), tr("They go into a folder beside the clip. When the key ends, Open folder shows them."),
                 lambda: k.out_where, here),
            Stop(tr("Empty, or the wrong thing?"), tr("Mark the person or the object on the Mask screen and key again."),
                 lambda: self.rail.button(1), here),
            Stop(tr("The rest, when you need it"), tr("Fine adjust corrects edges and green spill. Remove erases objects. Train repeats "
                 "a retouch. Plugins are in Settings. The manual and this tour are here."), lambda: self.help_btn, here)])
        self._tour.done.connect(self._tour_done)

    def _tour_done(self):
        self._tour = None
        self.s.set("tour/seen", True)

    def _to_key(self, fn):
        self.tabs.setCurrentWidget(self.key)
        fn()

    def _hint_for(self, job):
        """From the inspector's link: the Mask screen with that clip, and the hint ticked."""
        if job in self.key.jobs:
            self.key.list.setCurrentRow(self.key.jobs.index(job))
        self.tabs.setCurrentWidget(self.mask)
        i = self.mask.clip_combo.findData(self.key.jobs.index(job)) if job in self.key.jobs else -1
        if i >= 0:
            self.mask.clip_combo.setCurrentIndex(i)
            self.mask.open_clip()
            if self.mask.job is job:
                self.mask.want_hint()

    def _update_engine_lbl(self):
        prob = self.s.problem()
        kind = "MLX" if BACKEND == "mlx" else tr("Apple GPU") if BACKEND == "mps" else tr(GPUS[GPU][0])
        if prob:
            text = tr("Engine: not ready. {problem}", problem=prob)
        elif self.setup.needed:
            text = tr("Install step to run: {step}  ·  {gpu}  ·  {folder}", step=self.setup.needed, gpu=kind,
                      folder=self.s.engine_dir)
        else:
            text = tr("Engine: ready  ·  {gpu}  ·  {folder}", gpu=kind, folder=self.s.engine_dir)
        self.engine_lbl.setText(text if prob or self.setup.needed else tr("Ready"))
        self.engine_lbl.setToolTip(text)
        bad = bool(prob or self.setup.needed)  # icon and words: not colour alone
        self.engine_ic.setPixmap(ui.pixmap("warn" if bad else "ok", ui.C["warn" if bad else "ok"], 42))

    def _busy_sam(self) -> str:
        return next((t.name for t in (self.mask, self.remove) if t.working()),
                    "Train" if self.train.busy else "")

    def _follow_list(self, asked: bool = False):
        """Mask and Remove work on the clip selected in the list. asked: with a click, which also opens it; a selection
        that changes by itself (a clip was added) doesn't take away the one that is open."""
        row = self.key.list.currentRow()
        for t in (self.mask, self.remove):
            here = t is self.tabs.currentWidget()
            if row < 0 or t.working() or here and t.nframes and not asked:
                continue
            t.clip_combo.setCurrentIndex(t.clip_combo.findData(row))
            if here and asked and not t.available():
                t.open_clip()
            elif here and not t.nframes:
                t.refresh_clips()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.key._widths()  # the list is on other screens too

    def _tab_changed(self, i):
        shared = self.tabs.currentWidget() in (self.key, self.mask, self.remove)
        self.key.queue_pane.setVisible(shared)
        self.key.queue_line.setVisible(shared)
        self.rail.button(i).setChecked(True)
        self.last_lbl.setText(self.tabs.currentWidget().log.last_line)
        if self.tabs.currentWidget() is self.setup and not self.setup.busy:
            self.setup.refresh_fast()
            self.setup.check_all()  # slower import checks run in the background
        if self.tabs.currentWidget() is self.key:
            self.key.refresh_engine()
        if self.tabs.currentWidget() in (self.mask, self.remove):
            self.tabs.currentWidget().refresh_clips()
            self._follow_list()

    def closeEvent(self, e):
        other = self._busy_sam()
        if self.key.busy or self.setup.busy or other:
            if other == "Train" and not (self.key.busy or self.setup.busy):
                text = tr("Training is still running. If you quit now, it saves a checkpoint and stops.")
            else:
                text = tr("A job is still running. If you quit now, it stops and its output stays incomplete.")
            if not ask(self, tr("Stop the job and quit?"), text, tr("Stop and quit"), tr("Keep working")):
                e.ignore()
                return
            self.key.stop()
            self.setup.stop()
            # Give Python a moment to delete its temp feature files.
            self.key.runner.wait(10000)
            self.setup.runner.wait(3000)
        self.key.stop_raw(8000)
        self.key.save_settings()
        self.key.shutdown()
        self.mask.shutdown()
        self.remove.shutdown()
        self.train.shutdown()
        self.setup.updates.shutdown()
        e.accept()


def _log_crashes():
    """Uncaught errors go to <app data>/logs/crash.log (included in bug reports)."""
    from . import tools
    old = sys.excepthook

    def hook(t, v, tb):
        import traceback
        try:
            with open(tools.log_dir() / "crash.log", "a", encoding="utf-8") as f:
                f.write("".join(traceback.format_exception(t, v, tb)) + "\n")
        except OSError:
            pass
        old(t, v, tb)
    sys.excepthook = hook


def load_language(app: QApplication, s: AppSettings):
    """Before any window exists. Qt's own translator covers OK / Cancel and text-field menus."""
    choice = s.get("language", "auto")
    i18n.load(i18n.pick(choice, QLocale.system().name()))
    qt = QTranslator(app)
    if qt.load(f"qtbase_{i18n.current}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(qt)


def main() -> int:
    fix_path()
    _log_crashes()
    QApplication.setApplicationName("ck2-gui")
    QApplication.setDesktopFileName("ck2-gui")
    app = QApplication(sys.argv)
    ui.apply_theme(app)
    load_language(app, AppSettings())
    cli.announce(i18n.current)  # the plugins speak the app's language
    args, host = sys.argv[1:], None
    if args[:1] == ["--host"]:  # opened by a plugin, see cli.ui
        host, args = json.loads(args[1]), args[2:]
    paths = [Path(a) for a in args if Path(a).exists()]
    w = MainWindow(paths, host)
    w.show()
    QTimer.singleShot(600, w.first_tour)
    if not host:
        QTimer.singleShot(3000, w.setup.updates.daily)
    if host:
        w.raise_()
        w.activateWindow()
    return app.exec()
