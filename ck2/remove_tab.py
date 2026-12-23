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
from .i18n import N_, tr
from .jobs import Job
from .kit_installer import KitInstaller
from .procs import ask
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
    NAME, NS = N_("Remove"), "remove"
    GROUP_TEXT = N_("2 · Select what to remove")
    POINT_TIP = N_("Click what you want to remove. Right-click to take an area out of the selection.")
    ADD_TIP = N_("Add another object to remove.")
    EMPTY_TEXT = N_("Select what to remove with a point, a box or a lasso.")
    FIRST_TEXT = N_("Select what to remove first.")
    _stopped_by_user = False

    def _build_hint_ui(self, pl):
        g = QGroupBox(tr("4 · Remove"))
        f = QFormLayout(g)
        self.grow, w = _slider(0, 60, int(self.s.get("remove/grow", 8)))
        self.grow.setToolTip(tr("Remove a little more than the tracked mask. Increase it if an outline "
                                "or shadow of the object is still visible."))
        self.grow.setAccessibleName(tr("Grow"))
        f.addRow(tr("Grow:"), w)
        self.method = QComboBox()
        self._narrow(self.method)
        self.method.addItem(tr("ProPainter – reuses other frames"), "propainter")
        self.method.addItem(tr("MiniMax-Remover – generates new background"), "minimax")
        self.method.setCurrentIndex(max(0, self.method.findData(self.s.get("remove/method", "propainter"))))
        self.method.currentIndexChanged.connect(lambda _: self._update_enabled())
        f.addRow(tr("Method:"), self.method)
        self.lines = QComboBox()
        self._narrow(self.lines)
        # Measured with 40 frames of 1080p: 480 peaked at 7 GB, 720 filled a 16 GB card, 1080 didn't fit.
        for n, text in ((480, tr("480p (needs 8 GB GPU memory)")), (720, tr("720p (needs 16 GB)")),
                        (1080, tr("1080p (needs more than 16 GB)"))):
            self.lines.addItem(text, n)
        self.lines.setCurrentIndex(max(0, self.lines.findData(self.s.get("remove/lines", 480))))
        self.lines.setToolTip(tr("Resolution of the removed area. The rest of the picture keeps the full "
                                 "resolution of the clip."))
        f.addRow(tr("Resolution:"), self.lines)
        self.to_queue = QCheckBox(tr("Add the clean clip to the Key queue"))
        self.to_queue.setChecked(self.s.get("remove/to_queue", True))
        f.addRow(self.to_queue)
        self.credit = QLabel()
        self.credit.setWordWrap(True)
        self.credit.setStyleSheet("color:#9a9a9a")
        f.addRow(self.credit)
        self.kit = KitInstaller(self.method.currentData(), self, self._update_enabled)
        f.addRow(self.kit)
        pl.addWidget(g)
        self.apply_btn = QPushButton(tr("Remove from the whole clip"))
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.remove)
        self.apply_status = QLabel("")
        self.apply_status.setWordWrap(True)

    # ------------------------------------------------------------ what differs from Hint

    def _roto_dir(self, j: Job) -> Path:
        return j.source.parent / f"{j.name}_remove"

    def _mark(self, j: Job) -> str:
        return "  ✓ " + tr("tracked") if (self._roto_dir(j) / "masks").is_dir() else ""

    def _save_options(self):
        self.s.set("remove/grow", self.grow.value())
        self.s.set("remove/method", self.method.currentData())
        self.s.set("remove/lines", self.lines.currentData())
        self.s.set("remove/to_queue", self.to_queue.isChecked())

    def _update_enabled(self):
        super()._update_enabled()
        self.kit.set_kit(self.method.currentData())
        self.credit.setText(tr(removal.KITS[self.kit.kit]["credit"]))
        self.kit.refresh(not self.available())
        self.apply_btn.setEnabled(self.apply_btn.isEnabled() and self.kit.installed())


    # ------------------------------------------------------------ remove

    def remove(self):
        if not self.tracked or self.stale:
            QMessageBox.information(self, tr("Remove"), tr("Track the clip first. If you changed the "
                                                           "selection, press Track clip again."))
            return
        j, src = self.job, self._source(self.job)
        out = j.source.parent / (f"{j.name}_clean.mov" if j.kind == "video" else f"{j.name}_clean")
        if out.exists() and not ask(
                self, tr("Replace the existing clean clip?"),
                tr("{out} already exists. The new result will replace it.", out=out), tr("Replace"), tr("Cancel")):
            return
        part = out.with_name(f"{j.name}_clean.part{out.suffix}")
        self._save_state()
        self.worker.stop_worker()  # a fresh worker: SAM's GPU memory goes to ProPainterX
        if not self._ensure_worker():
            return

        self._stopped_by_user = False

        def done(r):
            self.prog.setValue(self.prog.maximum() if r.get("ok") else 0)
            if not r.get("ok"):
                self.apply_status.setText(tr("Stopped. No clip was saved.") if self._stopped_by_user else
                                          tr("The object was not removed. Details are in the log."))
                QTimer.singleShot(2000, lambda: _discard(part))  # after a Stop, ffmpeg closes it first
            else:
                try:
                    if out.is_dir():
                        shutil.rmtree(out)
                    part.replace(out)
                except OSError as e:  # e.g. the old clip is open in another program
                    self.apply_status.setText(tr("Finished, but {name} could not be replaced ({error}). "
                                                 "The new clip is {path}", name=out.name, error=e, path=part))
                else:
                    self.apply_status.setText("✓ " + tr("Clean clip saved: {out} (frames: {n})", out=out,
                                                         n=r["frames"]))
                    self.log.line(f"Cleaned clip: {out}")
                    if self.to_queue.isChecked():
                        self.key.add_paths([out])
            self._reopen_timer.start()  # ProPainterX's memory goes back to SAM

        self.track_status.setText("")
        self.apply_status.setText(tr("Removing… Long clips take a while."))
        self.worker.send(done, cmd="remove", masks_dir=str(self.dir / "masks"), src=str(src),
                         kind=j.kind, out=str(part), grow=self.grow.value(),
                         lines=self.lines.currentData(), code_dir=str(removal.removal_dir(self.s.engine_dir)),
                         method=self.method.currentData(),
                         linear=j.kind == "frames" and self.key.frame_linear.isChecked())
        self._update_enabled()
