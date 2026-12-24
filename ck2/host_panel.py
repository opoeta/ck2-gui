"""Setup tab: "Plugins" – this app's own small plugins for Nuke, Flame, After Effects, Premiere, Photoshop and Resolve."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QWidget

from . import host_plugins as hp
from .dcc_plugins import os_key
from .i18n import tr
from .procs import LogView, ask
from .ui import C, line as _line

DIM, OK, WARN = C["t2"], C["ok"], C["warn"]


class HostPanel(QGroupBox):
    def __init__(self, log: LogView, parent=None):
        super().__init__(parent)
        self.log = log
        self.todo: dict[str, list[str]] = {}  # what the last install left for the user
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 4, 0, 0)
        self.grid.setVerticalSpacing(4)
        self.render_rows()

    def render_rows(self):
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        for i, (host, h) in enumerate((k, v) for k, v in hp.HOSTS.items() if os_key() in v["os"]):
            state, there = hp.installed(host), hp.find(host)
            text, color = {
                "": (tr("Not installed."), DIM),
                "current": ("✓ " + tr("Installed."), OK),
                "outdated": ("⚠ " + tr("An update is ready."), WARN),
                "pending": ("⚠ " + tr("One more step: open the plugin file and install it in Creative Cloud."), WARN),
            }[state]
            if not there:
                text, color = tr("{program} was not found on this computer.", program=h["name"]), DIM
            lines = [f"<b>{h['name']}</b>", f"<span style='color:{color}'>{html.escape(text)}</span>"]
            if there and host not in hp.TESTED:
                note = tr("Not tested in {program} yet. If it doesn't open, use Report a bug.", program=h["name"])
                lines.append(f"<span style='color:{DIM}'>{html.escape(note)}</span>")
            steps = self.todo.get(host) or ([tr(h["use"])] if state else [])
            if there and "effect" in h and hp.effect_there():
                steps = [*steps, tr(h["effect"])]
            lines += [html.escape(s).replace("\n", "<br>") for s in steps]
            lbl = QLabel("<br>".join(lines))
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)  # the sudo command
            self.grid.addWidget(lbl, i * 3, 0)

            box = QWidget()
            btns = QHBoxLayout(box)
            btns.setContentsMargins(0, 0, 0, 8)
            if state == "pending":
                self._button(btns, tr("Open plugin file"), h["name"],
                             lambda host=host: QDesktopServices.openUrl(QUrl.fromLocalFile(str(hp.where(host)[0]))))
            b = self._button(btns, tr("Update") if state == "outdated" else tr("Reinstall") if state else tr("Install"),
                             h["name"], lambda host=host: self.install(host))
            b.setEnabled(bool(there))
            if state:
                self._button(btns, tr("Uninstall"), h["name"], lambda host=host: self.uninstall(host))
            btns.addStretch()  # under the text: the column is narrow
            self.grid.addWidget(box, i * 3 + 1, 0)
            self.grid.addWidget(_line(), i * 3 + 2, 0)

    @staticmethod
    def _button(row, text, program, action) -> QPushButton:
        b = QPushButton(text)
        b.setAccessibleName(f"{text}: {program}")
        b.clicked.connect(lambda _=False: action())
        row.addWidget(b)
        return b

    def _do(self, host: str, action):
        try:
            self.todo[host] = action(host)
        except (hp.HostError, OSError) as e:
            self.todo[host] = [str(e)]
            self.log.line(f"[error] {hp.HOSTS[host]['name']}: {e}")
        else:
            self.log.line(f"✓ {hp.HOSTS[host]['name']}: " + " · ".join(self.todo[host] or [tr("Uninstalled.")]))
        self.render_rows()

    def install(self, host: str):
        self._do(host, hp.install)
        if hp.installed(host) == "pending" and hp.add_to_premiere():
            self.todo[host] = [s for s in self.todo[host] if ".ccx" not in s]
            self.render_rows()

    def uninstall(self, host: str):
        name = hp.HOSTS[host]["name"]
        if ask(self, tr("Uninstall {name}?", name=name),
               tr("This removes the plugin from the other program. The engine stays installed."),
               tr("Uninstall"), tr("Cancel")):
            self._do(host, hp.uninstall)
