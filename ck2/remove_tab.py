"""Remove tab: pick an object, track it with SAM 2.1 and paint it out with ProPainterX.

Same picking and tracking as the Hint tab, in the engine's own venv. The cleaned clip is a
new file next to the original and joins the Key queue as its own clip."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel, QMessageBox,
                               QPushButton)

from . import removal, tools
from .jobs import Job
from .procs import Cmd, CommandRunner
from .roto_tab import RotoTab, _slider

LICENSE_TEXT = (
    "<p><b>ProPainter</b> is made by S-Lab, Nanyang Technological University, and is licensed "
    "under the <b>S-Lab License 1.0</b>: free for <b>non-commercial use only</b>. Commercial "
    "work, such as paid client jobs, needs permission from its authors.</p>"
    "<p>ck2-gui doesn't include it: <b>Accept</b> downloads it from its authors and from "
    "Sammie-Roto 2 (about 480 MB).</p>"
    f"<p><a href='{removal.LICENSE_URL}'>Read the full licence</a></p>")


def _discard(part: Path):
    if part.is_dir():
        shutil.rmtree(part, ignore_errors=True)
        return
    try:
        part.unlink(missing_ok=True)
    except OSError:
        pass  # still open: the next run overwrites it


class RemoveTab(RotoTab):
    NAME, NS = "Remove", "remove"
    PICK, UNPICK = "erase", "leave"

    def _build_hint_ui(self, pl):
        g = QGroupBox("4 · Erase it")
        f = QFormLayout(g)
        self.grow, w = _slider(0, 60, int(self.s.get("remove/grow", 8)))
        self.grow.setToolTip("Erase a little more than the tracked shape. Raise it when an outline "
                             "or shadow of the object stays visible.")
        f.addRow("Grow:", w)
        self.lines = QComboBox()
        self._narrow(self.lines)
        # Measured with 40 frames of 1080p: 480 peaked at 7 GB, 720 filled a 16 GB card, 1080 didn't fit.
        for n, need in ((480, "8 GB GPU"), (720, "16 GB GPU"), (1080, "more than 16 GB")):
            self.lines.addItem(f"{n} lines ({need})", n)
        self.lines.setCurrentIndex(max(0, self.lines.findData(self.s.get("remove/lines", 480))))
        self.lines.setToolTip("Resolution of the painted area. The rest of the picture always "
                              "keeps the clip's full resolution.")
        f.addRow("Detail:", self.lines)
        self.to_queue = QCheckBox("Add the cleaned clip to the Key queue")
        self.to_queue.setChecked(self.s.get("remove/to_queue", True))
        f.addRow(self.to_queue)
        note = QLabel("ProPainter, by S-Lab, NTU: free for non-commercial use only.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9a9a")
        f.addRow(note)
        pl.addWidget(g)
        self.install_btn = QPushButton("Install object removal…")
        self.install_btn.clicked.connect(self._install)
        pl.addWidget(self.install_btn)
        self.apply_btn = QPushButton("Erase from the whole clip")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.remove)
        pl.addWidget(self.apply_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self.worker.kill)  # remove()'s callback cleans up
        pl.addWidget(self.stop_btn)
        self.apply_status = QLabel("")
        self.apply_status.setWordWrap(True)
        pl.addWidget(self.apply_status)
        self.runner = CommandRunner(self)
        self.runner.output.connect(lambda t: self.log.feed(t))
        self.runner.finished.connect(self._install_done)

    # ------------------------------------------------------------ what differs from Hint

    def _roto_dir(self, j: Job) -> Path:
        return j.source.parent / f"{j.name}_remove"

    def _mark(self, j: Job) -> str:
        return "  ✓ tracked" if (self._roto_dir(j) / "masks").is_dir() else ""

    def _save_options(self):
        self.s.set("remove/grow", self.grow.value())
        self.s.set("remove/lines", self.lines.currentData())
        self.s.set("remove/to_queue", self.to_queue.isChecked())

    def _update_enabled(self):
        super()._update_enabled()
        have = removal.installed(self.s.engine_dir)
        self.install_btn.setVisible(not have)
        self.install_btn.setEnabled(not self.available() and not self.runner.running)
        self.apply_btn.setEnabled(self.apply_btn.isEnabled() and have)

    # ------------------------------------------------------------ install

    def _install(self):
        box = QMessageBox(QMessageBox.Icon.Information, "ProPainter licence", LICENSE_TEXT, parent=self)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        accept = box.addButton("Accept", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not accept:
            return
        self.apply_status.setText("Downloading object removal…")
        self.runner.run([Cmd(tools.self_cmd("fetch-removal", str(self.s.engine_dir)))])
        self._update_enabled()

    def _install_done(self, ok: bool):
        self.apply_status.setText("Object removal is installed." if ok
                                  else "The download failed (see the log). Try again.")
        self._update_enabled()

    # ------------------------------------------------------------ erase

    def remove(self):
        if not self.tracked or self.stale:
            QMessageBox.information(self, "Erase", "Track (or re-track) the object first.")
            return
        j, src = self.job, self._source(self.job)
        out = j.source.parent / (f"{j.name}_clean.mov" if j.kind == "video" else f"{j.name}_clean")
        if out.exists() and QMessageBox.question(
                self, "Erase", f"{out} already exists. Replace it?") != QMessageBox.StandardButton.Yes:
            return
        part = out.with_name(f"{j.name}_clean.part{out.suffix}")
        self._save_state()
        self.worker.stop_worker()  # a fresh worker: SAM's GPU memory goes to ProPainterX
        if not self._ensure_worker():
            return

        def done(r):
            self.stop_btn.setVisible(False)
            self.clip_combo.setEnabled(True)
            self.prog.setValue(self.prog.maximum() if r.get("ok") else 0)
            if not r.get("ok"):
                self.apply_status.setText(f"Not finished: {r.get('error', 'see the log')}")
                QTimer.singleShot(2000, lambda: _discard(part))  # after a Stop, ffmpeg closes it first
            else:
                try:
                    if out.is_dir():
                        shutil.rmtree(out)
                    part.replace(out)
                except OSError as e:  # e.g. the old clip is open in another program
                    self.apply_status.setText(f"Finished, but {out.name} couldn't be replaced ({e}). "
                                              f"The new clip is {part}")
                else:
                    self.apply_status.setText(f"✓ {r['frames']} frames cleaned: {out}")
                    self.log.line(f"Cleaned clip: {out}")
                    if self.to_queue.isChecked():
                        self.key.add_paths([out])
            QTimer.singleShot(0, self._reopen)

        self.apply_status.setText("Erasing… this takes a while on long clips.")
        self.stop_btn.setVisible(True)
        self.clip_combo.setEnabled(False)
        self.worker.send(done, cmd="remove", masks_dir=str(self.dir / "masks"), src=str(src),
                         kind=j.kind, out=str(part), grow=self.grow.value(),
                         lines=self.lines.currentData(), code_dir=str(removal.removal_dir(self.s.engine_dir)),
                         linear=j.kind == "frames" and self.key.frame_linear.isChecked())
        self._update_enabled()

    def _reopen(self):
        """Back to picking: ProPainterX's memory is freed and SAM opens the clip again."""
        self.worker.stop_worker()
        self.nframes = 0  # when another tab is in front, the clip opens on the way back
        self._auto_load()
