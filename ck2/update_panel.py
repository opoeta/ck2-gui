"""Settings > Updates: looks for a new version once a day, downloads it when asked, and installs it."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from . import __version__, tools, ui, updater
from .i18n import tr
from .procs import Cmd, CommandRunner

DAY = 24 * 3600


def others() -> int:
    """How many more windows (or jobs of a plugin) of this installation are open: the installer replaces their files."""
    here = str(Path(sys.executable).parent).replace("'", "''")
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"@(Get-Process ck2-gui,ck2-task -ErrorAction SilentlyContinue | Where-Object {{ $_.Id -ne {os.getpid()} "
                        f"-and $_.Path -and $_.Path.StartsWith('{here}\\', 'OrdinalIgnoreCase') }}).Count"],
                       capture_output=True, text=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    return int(r.stdout.strip() or 0)


class UpdatePanel(QWidget):
    found = Signal(str)  # the version to tell about at the bottom of the window; "" for none

    def __init__(self, settings, can_restart, parent=None):
        super().__init__(parent)
        self.s, self.can_restart = settings, can_restart
        self.info: dict | None = None
        self.file: Path | None = None
        self._out, self._job, self._asked = "", "", False
        self.runner = CommandRunner(self)
        self.runner.output.connect(self._read)
        self.runner.finished.connect(self._ended)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        self.state = ui.StatusLine()
        self.state.text.setObjectName("note")
        v.addWidget(self.state)
        self.notes = QLabel()
        self.notes.setObjectName("note")
        self.notes.setTextFormat(Qt.TextFormat.PlainText)
        self.notes.setWordWrap(True)
        v.addWidget(self.notes)
        self.bar = QProgressBar()
        self.bar.setAccessibleName(tr("Download"))
        self.bar.setTextVisible(False)  # the line above says it
        v.addWidget(self.bar)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.go_btn = QPushButton(tr("Update"))
        self.go_btn.setObjectName("primary")
        self.go_btn.clicked.connect(self.go)
        self.later_btn = QPushButton(tr("Not now"))
        self.later_btn.clicked.connect(self.later)
        self.page_btn = QPushButton(tr("What's new"))
        self.page_btn.clicked.connect(self._open_page)
        self.stop_btn = QPushButton(tr("Cancel"))
        self.stop_btn.clicked.connect(lambda: self.runner.stop())
        self.check_btn = QPushButton(tr("Check now"))
        self.check_btn.clicked.connect(lambda: self.check(True))
        for b in (self.go_btn, self.later_btn, self.page_btn, self.stop_btn, self.check_btn):
            row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        self.auto = QCheckBox(tr("Look for a new version once a day"))
        self.auto.setToolTip(tr("Asks GitHub for the newest version number. Nothing about you or your clips is sent, "
                                "and nothing is downloaded until you press Update."))
        self.auto.setChecked(self.s.get("update/auto", True))
        self.auto.toggled.connect(lambda on: self.s.set("update/auto", on))
        ui.Wrap(self.auto)
        v.addWidget(self.auto)
        self._tick = QTimer(self, interval=1000)  # the work it waits for may end
        self._tick.timeout.connect(lambda: self._waiting(True))
        self._show("", tr("Version {version}", version=__version__))

    # ================================================================ looking

    def daily(self):
        """When the app opens."""
        if not self.auto.isChecked():
            return
        try:
            known = json.loads(self.s.get("update/found", "null"))
            if known and updater.newer(known["version"]):
                self._offer(known)
            else:
                updater.tidy()
        except (ValueError, KeyError, TypeError):
            pass
        if not 0 <= time.time() - self.s.get("update/last", 0.0) < DAY:
            self.check()

    def check(self, asked: bool = False):
        if self._job == "get":
            return
        self._asked = asked or self._asked and bool(self._job)
        if asked:
            self._show("run", tr("Looking for a new version…"))
        if self.runner.running:  # the daily look, which now answers the button too
            return
        self._run("check", "update-check")

    def _run(self, job: str, *args: str):
        self._job, self._out = job, ""
        self.runner.run([Cmd(tools.self_cmd(*args), quiet=True)])

    def _read(self, text: str):
        self._out = (self._out + text)[-200_000:]
        if self._job == "get":
            seen = re.findall(r"(\d+)% of", text)
            if seen:
                self.bar.setRange(0, 100)
                self.bar.setValue(int(seen[-1]))
                self.state.set("run", tr("Downloading version {version}…", version=self.info["version"]) + f" {seen[-1]}%")

    def _ended(self, ok: bool):
        job, self._job = self._job, ""
        lines = [x.split("\r")[-1].strip() for x in self._out.strip().split("\n")]
        last = ([x for x in lines if x and not x.startswith("[exit code")] or [""])[-1]
        if job == "get":
            if ok:
                self.file = updater.folder() / self.info["name"]
                self._install()
            else:
                self._offer(self.info, "" if self.runner._stopping else tr("The download failed: {error}", error=last))
            return
        try:
            info = json.loads(last) if ok else None
        except ValueError:
            ok = False
        if not ok:
            if self._asked:
                self._show("warn", tr("Could not ask GitHub for the newest version. Check the internet connection."))
            return
        self.s.set("update/last", time.time())
        self.s.set("update/found", json.dumps(info))
        if info:
            self._offer(info)
        else:
            self.info = None
            self.found.emit("")
            if self._asked:
                self._show("ok", tr("Version {version} is the newest.", version=__version__))

    # ================================================================ showing

    def _show(self, icon: str, text: str, *buttons, notes: str = "", bar: bool = False):
        self._tick.stop()
        self.state.set(icon, text)
        self.notes.setText(notes)
        self.notes.setVisible(bool(notes))
        self.bar.setVisible(bar)
        for b in (self.go_btn, self.later_btn, self.page_btn, self.stop_btn, self.check_btn):
            b.setVisible(b in (buttons or (self.check_btn,)))
        self.check_btn.setEnabled(icon != "run")
        self.go_btn.setEnabled(True)

    def _offer(self, info: dict, problem: str = ""):
        self.info = info
        lines = [re.sub(r"[*#`]+", "", x).strip() for x in info["notes"].splitlines()]
        notes = "\n".join([x for x in lines if x][:6])[:600]
        self.go_btn.setText(tr("Update") if updater.can_install() else tr("Open the download page"))
        self._show("warn" if problem else "ok", problem or tr("Version {new} is available. You have {old}.", new=info["version"],
                                                              old=__version__),
                   self.go_btn, self.later_btn, self.page_btn, notes=notes)
        self.found.emit("" if self.s.get("update/skip", "") == info["version"] else info["version"])

    def later(self):
        """Not told again about this version at the bottom of the window; it stays here."""
        self.s.set("update/skip", self.info["version"])
        self.found.emit("")

    def _open_page(self):
        QDesktopServices.openUrl(QUrl(f"{updater.PAGE}/tag/v{self.info['version']}"))

    # ================================================================ installing

    def go(self):
        if not updater.can_install():
            self._open_page()
        elif self.file:
            self._install()
        elif not self.runner.running:
            self._show("run", tr("Downloading version {version}…", version=self.info["version"]), self.stop_btn, bar=True)
            self.bar.setRange(0, 0)
            self._run("get", "update-get", self.info["url"], self.info["name"], self.info["sha"])

    def _waiting(self, ticking: bool = False) -> bool:
        """Never in the middle of a key, a tracking or a training."""
        free = self.can_restart()
        if not free and not ticking:
            self.go_btn.setText(tr("Install and restart"))
            self._show("warn", tr("Version {version} is downloaded. Wait for the work in progress to end, or stop it, then "
                                  "install.", version=self.info["version"]), self.go_btn, self.page_btn)
            self._tick.start()
        self.go_btn.setEnabled(free)
        return not free

    def _install(self):
        if self._waiting():
            return
        try:
            if tools.IS_MAC:  # not signed with an Apple account: macOS wants the user to put it in place
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.file)))
                self._show("ok", tr("Quit CorridorKey, then drag the new one to Applications in the window that opened."),
                           self.go_btn, self.page_btn)
                self.go_btn.setText(tr("Open it again"))
                return
            if tools.IS_WIN and others():
                self.go_btn.setText(tr("Install and restart"))
                self._show("warn", tr("Another CorridorKey window or plugin job is open. Close it, then install."),
                           self.go_btn, self.page_btn)
                return
            os.environ["PYINSTALLER_RESET_ENVIRONMENT"] = "1"  # what opens next is another app, not a part of this one
            if tools.IS_WIN:
                cmd = [str(self.file), "/SILENT", "/SP-", "/NORESTART", "/RELAUNCH=1"]
            else:
                updater.replace_appimage(self.file, Path(os.environ["APPIMAGE"]))
                cmd = tools.gui_cmd()
            started = QProcess.startDetached(cmd[0], cmd[1:])
            if not (started[0] if isinstance(started, tuple) else started):
                raise OSError(cmd[0])
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            os.environ.pop("PYINSTALLER_RESET_ENVIRONMENT", None)
            self.file = None
            self._offer(self.info, tr("Could not install: {error}", error=e))
            return
        QApplication.quit()

    def shutdown(self):
        if self.runner.running:
            self.runner.stop()
            self.runner.wait(3000)
