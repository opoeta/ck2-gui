"""Remove tab: pick an object, track it with SAM 2.1 and paint it out with ProPainterX or MiniMax-Remover.

Same picking and tracking as the Hint tab, in the engine's own venv. The cleaned clip is a
new file next to the original and joins the Key queue as its own clip."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel, QMessageBox,
                               QPushButton)

from . import removal
from .jobs import Job
from .kit_installer import KitInstaller
from .roto_tab import RotoTab, _slider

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
        self.method = QComboBox()
        self._narrow(self.method)
        self.method.addItem("ProPainter – copies the background from other frames", "propainter")
        self.method.addItem("MiniMax-Remover – invents what was never visible", "minimax")
        self.method.setCurrentIndex(max(0, self.method.findData(self.s.get("remove/method", "propainter"))))
        self.method.currentIndexChanged.connect(lambda _: self._update_enabled())
        f.addRow("Method:", self.method)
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
        self.credit = QLabel()
        self.credit.setWordWrap(True)
        self.credit.setStyleSheet("color:#9a9a9a")
        f.addRow(self.credit)
        self.kit = KitInstaller(self.method.currentData(), self, self._update_enabled)
        f.addRow(self.kit)
        pl.addWidget(g)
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
    # ------------------------------------------------------------ what differs from Hint

    def _roto_dir(self, j: Job) -> Path:
        return j.source.parent / f"{j.name}_remove"

    def _mark(self, j: Job) -> str:
        return "  ✓ tracked" if (self._roto_dir(j) / "masks").is_dir() else ""

    def _save_options(self):
        self.s.set("remove/grow", self.grow.value())
        self.s.set("remove/method", self.method.currentData())
        self.s.set("remove/lines", self.lines.currentData())
        self.s.set("remove/to_queue", self.to_queue.isChecked())

    def _update_enabled(self):
        super()._update_enabled()
        self.kit.set_kit(self.method.currentData())
        self.credit.setText(removal.KITS[self.kit.kit]["credit"])
        self.kit.refresh(not self.available())
        self.apply_btn.setEnabled(self.apply_btn.isEnabled() and self.kit.installed())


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
                         method=self.method.currentData(),
                         linear=j.kind == "frames" and self.key.frame_linear.isChecked())
        self._update_enabled()

    def _reopen(self):
        """Back to picking: ProPainterX's memory is freed and SAM opens the clip again."""
        self.worker.stop_worker()
        self.nframes = 0  # when another tab is in front, the clip opens on the way back
        self._auto_load()
