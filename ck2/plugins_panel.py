"""Settings: "Built-in plugin (effect)" – install the CorridorKey effect that works inside DaVinci Resolve and Nuke.
It comes with the app (dcc_plugins.py)."""
from __future__ import annotations

import html
import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from . import dcc_plugins as dp
from . import jobs, tools
from .i18n import tr
from .plat import BACKEND
from .procs import Cmd, CommandRunner, LogView, ask
from .ui import C

DIM, OK, WARN = C["t2"], C["ok"], C["warn"]


class PluginsPanel(QGroupBox):
    def __init__(self, settings, log: LogView, parent=None):
        super().__init__(parent)
        self.s = settings
        self.log = log
        self.runner = CommandRunner(self)
        self.runner.output.connect(self.log.feed)
        self.runner.finished.connect(self._finished)
        self._failed = self._ok = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        self.text = QLabel()
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setWordWrap(True)
        lay.addWidget(self.text)
        row = QHBoxLayout()
        self.install_btn, self.uninstall_btn = QPushButton(), QPushButton(tr("Uninstall"))
        self.install_btn.clicked.connect(self.install)
        self.uninstall_btn.clicked.connect(self.uninstall)
        row.addWidget(self.install_btn)
        row.addWidget(self.uninstall_btn)
        row.addStretch()
        lay.addLayout(row)
        self._render()

    def _render(self):
        state, there = dp.state(), dp.package().is_file()
        values, why = self.engine_values()
        if not there:
            why = tr("This copy of the app came without the effect for this system.")
        text, color = {"": (tr("Not installed."), DIM), "current": ("✓ " + tr("Installed."), OK),
                       "outdated": ("⚠ " + tr("An update is ready."), WARN)}[state]
        rows = [(tr("Key, guide and roto effects inside the program. The key is made once and kept, so playback "
                    "stays light."), DIM),
                (tr("It comes inside this app. Install puts it into the program and connects it to your engine."), DIM),
                (text, color)]
        if state:
            rows += [(tr("In Resolve: Color page > Effects > Keying > CorridorKey"), C["t1"]),
                     (tr("In Nuke: Tab key in the node graph, then CorridorKey"), C["t1"])]
        if why:
            rows.append((why, WARN))
        self.text.setText("<br>".join([f"<b>{html.escape(tr('CorridorKey for DaVinci Resolve and Nuke'))}</b>",
                                       *(f"<span style='color:{c}'>{html.escape(t)}</span>" for t, c in rows)]))
        self.install_btn.setText(tr("Update") if state == "outdated" else tr("Reinstall") if state else tr("Install"))
        self.install_btn.setToolTip(why)
        self.install_btn.setEnabled(not why and not self.busy)
        self.uninstall_btn.setVisible(bool(state))
        self.uninstall_btn.setEnabled(not self.busy)

    def engine_values(self) -> tuple[tuple[str, str] | None, str]:
        """(engine folder, ffmpeg) for the installer, or None and what is missing."""
        if BACKEND == "mlx":
            eng = self.s.get("engine_dir_mps", "")
            if not eng:
                return None, tr("Plugins need the official engine. Set Mac engine to 'Official engine on "
                                "Apple GPU', install it, then come back.")
            eng = Path(eng).expanduser()
        else:
            eng = self.s.engine_dir
        if not (eng / "infer.py").is_file() or not jobs.venv_python(eng).exists():
            return None, tr("Install the engine first: press Install / repair everything.")
        return (str(eng), shutil.which(tools.ffmpeg()) or tools.ffmpeg()), ""

    @property
    def busy(self) -> bool:
        return self.runner.running

    def install(self):
        values, _ = self.engine_values()
        if values is None:
            return self._render()
        self._run(dp.install_argv(*values),
                  tr("Installing the effect. You will be asked for your password or to allow changes, because it "
                     "goes into a system folder."),
                  tr("Done. Restart the other program to load the plugin."),
                  tr("The plugin was not installed. See the lines above, then press Report a bug to send them."))

    def uninstall(self):
        if ask(self, tr("Uninstall {name}?", name=tr("CorridorKey for DaVinci Resolve and Nuke")),
               tr("This removes the plugin from the other program. The engine stays installed."),
               tr("Uninstall"), tr("Cancel")):
            self._run(dp.uninstall_argv(), "", tr("Uninstalled."),
                      tr("The uninstall failed. See the lines above."))

    def _run(self, argv: list[str], about: str, ok: str, failed: str):
        self._ok, self._failed = ok, failed
        self.log.line("─" * 60)
        if about:
            self.log.line("▶ " + about)
        try:
            folder = dp.prepare()
        except OSError as e:
            self.log.line(f"[error] {e}")
            return self._finished(False)
        self.runner.run([Cmd(argv, cwd=folder)])
        self._render()

    def _finished(self, ok: bool):
        self.log.line("✓ " + self._ok if ok else "[error] " + self._failed)
        self._render()

    def stop(self):
        self.runner.stop()
