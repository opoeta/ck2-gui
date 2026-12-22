"""The "Install…" button of a downloadable model: asks for its licence, downloads, reports."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from . import removal, tools
from .procs import Cmd, CommandRunner


class KitInstaller(QWidget):
    def __init__(self, kit: str, tab, changed):
        """tab: has .s (settings) and .log; changed: called when a download starts or ends."""
        super().__init__()
        self.tab, self.changed = tab, changed
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn = QPushButton()
        self.btn.clicked.connect(self._install)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setVisible(False)
        lay.addWidget(self.btn)
        lay.addWidget(self.status)
        self.runner = CommandRunner(self)
        self.runner.output.connect(lambda t: self.tab.log.feed(t))
        self.runner.finished.connect(self._done)
        self.set_kit(kit)

    def set_kit(self, kit: str):
        self.kit = kit
        self.btn.setText(f"Install {removal.KITS[kit]['name']}…")

    def installed(self) -> bool:
        return removal.installed(self.tab.s.engine_dir, self.kit)

    def refresh(self, wanted: bool):
        self.btn.setVisible(wanted and not self.installed())
        self.btn.setEnabled(not self.runner.running)

    def _say(self, text: str):
        self.status.setText(text)
        self.status.setVisible(True)

    def _install(self):
        k = removal.KITS[self.kit]
        box = QMessageBox(QMessageBox.Icon.Information, f"{k['name']} licence",
                          f"<p><b>{k['name']}</b> {k['license']}.</p>"
                          f"<p>ck2-gui doesn't include it: <b>Accept</b> downloads it from its authors "
                          f"and from Sammie-Roto 2 (about {k['size']}).</p>"
                          f"<p><a href='{k['url']}'>Read the full licence</a></p>", parent=self)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        accept = box.addButton("Accept", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not accept:
            return
        self._say(f"Downloading {k['name']}…")
        self.runner.run([Cmd(tools.self_cmd("fetch-extra", self.kit, str(self.tab.s.engine_dir)))])
        self.changed()

    def _done(self, ok: bool):
        self._say("Installed." if ok else "The download failed (see the log). Try again.")
        self.changed()
