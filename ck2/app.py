"""Main window: Setup + Key tabs, dark theme, live GPU readout."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QProcess, Qt, QTimer, QTranslator
from PySide6.QtGui import QColor, QIcon, QPalette
from PySide6.QtWidgets import (
    QApplication, QLabel, QMainWindow, QPushButton, QTabWidget,
)

from . import i18n
from .i18n import tr
from .key_tab import KeyTab
from .procs import ask
from .remove_tab import RemoveTab
from .roto_tab import RotoTab
from .settings import AppSettings
from . import cli
from .gpu import GPUS
from .plat import APP_ROOT, BACKEND, GPU, IS_MAC, fix_path, mac_hardware
from .setup_tab import SetupTab
from .train_tab import TrainTab

ACCENT = "#46b46e"


def apply_dark_theme(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    base, window, text = QColor("#1e1e1e"), QColor("#2a2a2a"), QColor("#e6e6e6")
    for role, col in (
        (QPalette.ColorRole.Window, window), (QPalette.ColorRole.WindowText, text),
        (QPalette.ColorRole.Base, base), (QPalette.ColorRole.AlternateBase, window),
        (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Button, QColor("#353535")),
        (QPalette.ColorRole.ButtonText, text), (QPalette.ColorRole.ToolTipBase, base),
        (QPalette.ColorRole.ToolTipText, text), (QPalette.ColorRole.Highlight, QColor(ACCENT)),
        (QPalette.ColorRole.HighlightedText, QColor("#101010")),
        (QPalette.ColorRole.Link, QColor("#7fd0a0")),
        (QPalette.ColorRole.PlaceholderText, QColor("#9a9a9a")),
    ):
        p.setColor(role, col)
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText,
                 QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor("#6a6a6a"))
    app.setPalette(p)
    app.setStyleSheet(f"""
        QGroupBox {{ border:1px solid #3a3a3a; border-radius:5px; margin-top:14px;
                     padding:8px 6px 6px 6px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left:8px; padding:0 4px;
                            color:#bdbdbd; font-weight:600; }}
        QPushButton {{ padding:5px 10px; }}
        QPushButton#primary {{ background:{ACCENT}; color:#0e0e0e; font-weight:700;
                               border-radius:4px; padding:6px 14px; }}
        QPushButton#primary:disabled {{ background:#3c4a40; color:#777; }}
        QPushButton#primary:focus {{ border:2px solid #0e0e0e; padding:4px 12px; }}
        QProgressBar {{ border:1px solid #3a3a3a; border-radius:4px; text-align:center;
                        height:20px; background:#141414; color:#e6e6e6; }}
        QProgressBar::chunk {{ background:#2b7245; border-radius:3px; }}
        QListWidget:focus, QPlainTextEdit:focus, QGraphicsView:focus {{ border:1px solid {ACCENT}; }}
        QCheckBox, QRadioButton {{ border:1px solid transparent; border-radius:3px; padding:1px; }}
        QCheckBox:focus, QRadioButton:focus {{ border:1px solid {ACCENT}; }}
        QCheckBox::indicator:unchecked, QRadioButton::indicator:unchecked {{
            border:1px solid #8c8c8c; background:#1e1e1e; width:12px; height:12px; }}
        QRadioButton::indicator:unchecked {{ border-radius:7px; }}
        QToolButton:checked {{ background:{ACCENT}; color:#0e0e0e; border:1px solid {ACCENT};
                               border-radius:3px; }}
        QTabBar::tab {{ background:#333333; color:#bdbdbd; border:1px solid #1e1e1e; border-bottom:none;
                        padding:5px 12px; margin-right:1px; border-top-left-radius:3px;
                        border-top-right-radius:3px; }}
        QTabBar::tab:selected {{ background:#2a2a2a; color:#ffffff; border-top:2px solid {ACCENT}; }}
        QTabBar::tab:selected:focus {{ border:1px solid #e6e6e6; border-top:2px solid {ACCENT};
                                       border-bottom:none; }}
        QListWidget {{ font-size:10.5pt; }}
        QListWidget::item {{ padding:4px 2px; }}
    """)


class GpuMonitor(QLabel):
    """Polls nvidia-smi every 3 s while the window is visible."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("color:#9a9a9a; padding:0 6px")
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
        name, used, total, util, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        name = name.replace("NVIDIA GeForce ", "")
        self.setText(tr("{name}  ·  GPU memory {used}/{total} GB  ·  {load}%  ·  {temp}°C", name=name,
                        used=f"{int(used) / 1024:.1f}", total=f"{int(total) / 1024:.1f}", load=util,
                        temp=temp))


class MainWindow(QMainWindow):
    def __init__(self, initial_paths: list[Path], host: dict | None = None):
        super().__init__()
        from . import __version__
        self.setWindowTitle(f"CorridorKey 2.0  ·  {__version__}")
        icon = APP_ROOT / "ck2-gui.svg"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1500, 920)
        self.s = AppSettings()

        self.tabs = QTabWidget()
        self.setup = SetupTab(self.s)
        self.key = KeyTab(self.s, host=host)
        self.key.sent.connect(self.close)
        self.hint = RotoTab(self.s, self.key)              # helper matte for CorridorKey's Hint input
        self.roto = RotoTab(self.s, self.key, matte=True)  # real roto: soft matte + editable shapes
        self.remove = RemoveTab(self.s, self.key)          # paints tracked objects out of the clip
        self.train = TrainTab(self.s, self.key)            # TuNet: learns a look from example frames
        self.tabs.addTab(self.key, tr("Key"))
        self.tabs.addTab(self.hint, tr("Hint"))
        self.tabs.addTab(self.roto, tr("Roto"))
        self.tabs.addTab(self.remove, tr("Remove"))
        self.tabs.addTab(self.train, tr("Train"))
        self.tabs.addTab(self.setup, tr("Setup"))
        for t in (self.hint, self.roto, self.remove):
            self.key.jobs_changed.connect(t.refresh_clips)
            self.key.run_started.connect(t.release)
            self.train.run_started.connect(t.release)
            t.request_setup.connect(lambda: self.tabs.setCurrentWidget(self.setup))
        self.key.others_working = self._busy_sam
        self.key.run_started.connect(self.train.shutdown)  # asked first; training is saved
        self.hint.applied.connect(self.key.job_updated)
        self.setup.roto_models_changed.connect(self.roto.refresh_clips)
        self.setCentralWidget(self.tabs)
        bug = QPushButton(tr("Report a bug"))
        bug.setToolTip(tr("Collects your logs and opens a GitHub issue (you check it before sending)"))
        bug.clicked.connect(self.report_bug)
        self.tabs.setCornerWidget(bug, Qt.Corner.TopRightCorner)

        self.setup.engine_changed.connect(self.key.refresh_engine)
        self.key.request_setup.connect(lambda: self.tabs.setCurrentWidget(self.setup))
        self.tabs.currentChanged.connect(self._tab_changed)

        sb = self.statusBar()
        self.engine_lbl = QLabel()
        sb.addWidget(self.engine_lbl, 1)
        sb.addPermanentWidget(GpuMonitor(self))
        self._update_engine_lbl()
        self.setup.engine_changed.connect(self._update_engine_lbl)
        self.setup.checked.connect(self._update_engine_lbl)

        if self.s.problem():
            self.tabs.setCurrentWidget(self.setup)  # triggers check_all via _tab_changed
        if initial_paths:
            self.key.add_paths(initial_paths)
            if not self.s.problem():
                self.tabs.setCurrentWidget(self.key)

    def report_bug(self):
        from .bugreport import BugReportDialog
        logs = {"setup": self.setup.log.toPlainText(), "key": self.key.log.toPlainText(),
                "hint": self.hint.log.toPlainText(), "roto": self.roto.log.toPlainText(),
                "remove": self.remove.log.toPlainText(), "train": self.train.log.toPlainText()}
        BugReportDialog(self.s, logs, self).exec()

    def _update_engine_lbl(self):
        prob = self.s.problem()
        kind = "MLX" if BACKEND == "mlx" else tr("Apple GPU") if BACKEND == "mps" else tr(GPUS[GPU][0])
        if prob:
            text = tr("Engine: not ready. {problem}", problem=prob)
        elif self.setup.needed:
            text = tr("Setup step to run: {step}  ·  {gpu}  ·  {folder}", step=self.setup.needed, gpu=kind,
                      folder=self.s.engine_dir)
        else:
            text = tr("Engine: ready  ·  {gpu}  ·  {folder}", gpu=kind, folder=self.s.engine_dir)
        self.engine_lbl.setText(text)

    def _busy_sam(self) -> str:
        return next((t.name for t in (self.hint, self.roto, self.remove) if t.worker.working()),
                    "Train" if self.train.busy else "")

    def _tab_changed(self, _):
        if self.tabs.currentWidget() is self.setup and not self.setup.busy:
            self.setup.refresh_fast()
            self.setup.check_all()  # slower import checks run in the background
        if self.tabs.currentWidget() is self.key:
            self.key.refresh_engine()
        if self.tabs.currentWidget() in (self.hint, self.roto, self.remove):
            self.tabs.currentWidget().refresh_clips()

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
        self.key.preview.cleanup()
        self.hint.shutdown()
        self.roto.shutdown()
        self.remove.shutdown()
        self.train.shutdown()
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
    i18n.load(i18n.match(QLocale.system().name()) if choice == "auto" else choice)
    qt = QTranslator(app)
    if qt.load(f"qtbase_{i18n.current}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(qt)


def main() -> int:
    fix_path()
    _log_crashes()
    cli.announce()
    QApplication.setApplicationName("ck2-gui")
    QApplication.setDesktopFileName("ck2-gui")
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    load_language(app, AppSettings())
    args, host = sys.argv[1:], None
    if args[:1] == ["--host"]:  # opened by a plugin, see cli.ui
        host, args = json.loads(args[1]), args[2:]
    paths = [Path(a) for a in args if Path(a).exists()]
    w = MainWindow(paths, host)
    w.show()
    if host:
        w.raise_()
        w.activateWindow()
    return app.exec()
