"""Remove tab: pick an object, track it with SAM 2.1, correct the mask with a brush, and take the object out: with a
clean plate made from the clip (no AI, no GPU), or painted by ProPainterX or MiniMax-Remover.

Same picking and tracking as the Mask tab, in the engine's own venv. clean.py draws what the viewer shows and writes
the clean clip, a new file next to the original that joins the Key queue as its own clip."""
from __future__ import annotations

import copy
import itertools
import json
import math
import shutil
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QWidget,
)

from . import clean, jobs, licenses, removal, ui
from .fine import Refiner, picture
from .i18n import N_, tr
from .jobs import Job
from .kit_installer import KitInstaller
from .preview import Src
from .roto_tab import UNDO_KEY, RotoTab, RotoWorker
from .tools import resource_root

SCRIPT = resource_root() / "ck2" / "clean.py"  # a plain file in the packaged app too
CONTEXT = 8  # frames the AI looks at on each side of a range (Roto.CONTEXT)
STRETCH = 24  # frames of a test
GPU = {480: "7", 720: "16", 1080: "> 16"}  # GB, measured with ProPainter
METHODS = {"plate": N_("Clean plate"), "propainter": "ProPainter", "minimax": "MiniMax-Remover"}
FORMATS = {"same": N_("As the original (EXR)"), "mov": N_("ProRes 4444 (.mov)"), "png": N_("PNG sequence, 16-bit")}
TOOLS = ("brush", "eraser")


def _discard(part: Path):
    if part.is_dir():
        shutil.rmtree(part, ignore_errors=True)
        return
    try:
        part.unlink(missing_ok=True)
    except OSError:
        pass  # still open: it stays, under its own name



class Frames(QWidget):
    """From this frame to that one, with a button for each that takes the frame on screen. Counts from 0."""
    changed = Signal()
    asked = Signal(bool)  # a button: True for the last frame

    def __init__(self, title: str):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        name = ui.muted(title, wrap=False)
        lay.addWidget(name)
        lay.addStretch()
        self.ends = []
        for text in (tr("First frame"), tr("Last frame")):
            if self.ends:
                lay.addWidget(ui.muted(tr("to"), wrap=False))
            w = ui.Number(0)
            w.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            w.setRange(1, 1)
            w.setFixedWidth(50)
            w.setAccessibleName(f"{title}: {text}")
            w.valueChanged.connect(lambda _, w=w: self._typed(w))
            lay.addWidget(w)
            self.ends.append(w)
        for icon, tip, last in (("first", tr("Starts at this frame"), False), ("last", tr("Ends at this frame"), True)):
            b = ui.IconButton(icon, tip)
            b.clicked.connect(lambda _=False, last=last: self.asked.emit(last))
            lay.addWidget(b)

    def value(self) -> tuple[int, int]:
        a, b = (int(w.value()) - 1 for w in self.ends)
        return a, b

    def _typed(self, w):
        a, b = self.value()
        if a > b:  # the end that wasn't touched goes along
            self.set(*((a, a) if w is self.ends[0] else (b, b)))
        self.changed.emit()

    def set(self, a: int, b: int):
        for w, v in zip(self.ends, (a, b)):
            w.blockSignals(True)
            w.setValue(v + 1)
            w.blockSignals(False)

    def set_count(self, n: int):
        for w in self.ends:
            w.blockSignals(True)
            w.setMaximum(max(1, n))
            w.blockSignals(False)


class RemoveTab(RotoTab):
    NAME, NS = N_("Remove"), "remove"
    GROUP_TEXT = N_("1 · Select what to remove")
    POINT_TIP = N_("Click what you want to remove. Right-click to take an area out of the selection.")
    ADD_TIP = N_("Add another object to remove.")
    EMPTY_TEXT = N_("Select what to remove with a point, a box, a lasso or the wand.")
    FIRST_TEXT = N_("Select what to remove first.")
    RESET_TEXT = N_("This deletes the selection, the tracked masks, the painting and what the AI made for {name}. "
                    "Clips you saved stay. You cannot undo this.")
    WORK = (*RotoTab.WORK, "fill", "test")
    FOLDER, AFTER = "_remove", (4,)
    SHOWS, RESULT = (N_("Mask"), N_("Original"), N_("Clean")), ("Clean",)

    def _build_ui(self):
        self.strokes: list[dict] = []
        self.testing: tuple[int, int] | None = None  # the frames of the last test, while they are what is shown
        self.plate: dict | None = None  # what clean.py says of the clean plate
        self._fill: dict = {"frames": {}}
        self._saved: tuple[str, Path] | None = None  # the settings of the clip saved last, and where it is
        self._at, self._image, self._range, self._format = 0, "", None, ""
        self.painter, self.masker = Refiner(self, SCRIPT), Refiner(self, SCRIPT)
        self.writer = RotoWorker(self)
        self.drawers = [self.painter, self.masker]
        for w in (self.painter, self.masker, self.writer):
            w.log.connect(lambda t: self.log.feed(t))
        for w in (self.painter, self.writer):
            w.progress.connect(self._on_progress)
        super()._build_ui()

        for tool, text, tip in (("brush", tr("Brush") + "  N", tr("Paint what the automatic mask missed, a shadow for example.")),
                                ("eraser", tr("Eraser") + "  E", tr("Take away from the mask, painted or automatic."))):
            self.tool_btns[tool] = self.tool_seg.add(tool, text, "remove" if tool == "eraser" else tool, tip)
        self.pane.before_btn.setToolTip(tr("Hold to see the original (\\)"))
        self.view.mask_item.setOpacity(1)
        self.legend.setText(tr("Mask: automatic (dashed) + painted (dotted)").upper())
        self.view.painted.connect(self._painted)
        self.view.sized.connect(lambda w: self.size.setValue(max(1, round(w * self._per_px()))))
        self.test_btn = QPushButton(tr("Test this stretch"))
        self.test_btn.setIcon(ui.icon("test", ui.C["t1"]))
        self.test_btn.setToolTip(tr("Removes the object on {n} frames around this one, to see the result and how long the "
                                    "clip will take. The rest stays as it is (T)", n=STRETCH))
        self.test_btn.clicked.connect(self.test)
        self.nav.insertWidget(5, self.test_btn)
        self.key.frame_linear.toggled.connect(lambda _: (self._go(False), self._go(True)) if self.pages.currentIndex() else None)
        self._set_options(self._defaults())
        self._brush()
        self._arrange()
        self._set_tool(self.view.tool)

    def _step_opened(self, i: int):
        if i:
            self._go(i >= 4 and self._ready())  # nothing selected yet: the picture and its tools stay

    # ================================================================ the steps after tracking

    def _build_steps(self, pl):
        sec = ui.Section(tr("Correct the mask"), False)
        self.steps.append(sec)
        sel = self.steps[1].body.layout()
        sel.insertRow(sel.getWidgetPosition(self.steps[0])[0], sec)
        f = self._inner(sec)
        self.size = ui.Slider(1, 300, 40, 40, suffix=" px", title=tr("Brush size"), most=(1, 1000))
        self.size.setToolTip(tr("In pixels of the clip. [ and ] change it, and so does Shift + drag on the picture."))
        self.soft = ui.Slider(0, 100, 50, 50, scale=100, title=tr("Softness"))
        for w in (self.size, self.soft):
            w.valueChanged.connect(lambda _: self._brush())
            f.addRow(w)
        self.span = Frames(tr("Applies to"))
        self.span.asked.connect(self._span_end)
        self.span.setToolTip(tr("The frames that a stroke is painted on. One frame: the one on screen."))
        f.addRow(self.span)
        self.follow = QCheckBox(tr("Follow the movement of the object"))
        self.follow.setToolTip(tr("On the other frames the stroke moves as the tracked object does."))
        self.follow.setChecked(True)
        ui.Wrap(self.follow)
        f.addRow(self.follow)
        self.copy_btn = QPushButton(tr("Copy from previous"))
        self.copy_btn.setToolTip(tr("The painting of the frame before, on this one too."))
        self.copy_btn.clicked.connect(self._copy_paint)
        self.wipe_btn = QPushButton(tr("Clear this frame"))
        self.wipe_btn.setToolTip(tr("Takes the painting off this frame only."))
        self.wipe_btn.clicked.connect(self._clear_paint)
        f.addRow(ui.Row(self.copy_btn, self.wipe_btn))
        f.addRow(ui.muted(tr("The painting is kept apart from the automatic selection. Tracking again doesn't erase it."),
                          note=True))

        f = self._step(pl, tr("2 · Remove"))
        self.method = ui.Combo()
        self._narrow(self.method)
        self.method.addItem(tr("Still camera – background from other frames"), "plate")
        self.method.addItem(tr("Moving camera – copies other frames (ProPainter)"), "propainter")
        self.method.addItem(tr("Background never seen – makes a new one (MiniMax)"), "minimax")
        self.method.currentIndexChanged.connect(lambda _: self._method_changed())
        f.addRow(ui.label(tr("Method:"), 84), self.method)
        licenses.seal_items(self.method)
        self.license = licenses.LicenseRow(self, "")
        f.addRow(self.license)
        self._exr = False
        self.eight = ui.StatusLine()
        self.eight.set("warn", tr("The AI fills in 8 bits: brightness above 1.0 is cut in the removed area. The rest of the "
                                  "picture keeps it."))
        f.addRow(self.eight)
        self.source = ui.Combo()
        self._narrow(self.source)
        self.source.addItem(tr("Median of the clip (automatic)"), "median")
        self.source.addItem(tr("Chosen frame"), "frame")
        self.source.addItem(tr("Picture…"), "image")
        self.source.setToolTip(tr("Where the background comes from. The median takes each pixel from the frames where the "
                                  "object isn't in front of it."))
        self.source.activated.connect(self._source_picked)
        self._source_lbl = ui.label(tr("Background:"), 84)
        f.addRow(self._source_lbl, self.source)
        self.source_btn = QPushButton()
        self.source_btn.clicked.connect(self._pick_source)
        f.addRow(self.source_btn)
        self.grow = ui.Slider(0, 120, 16, 16, scale=2, suffix=" px", title=tr("Grow"), most=(0, 400), sub=1, digits=1)
        self.grow.setToolTip(tr("Remove a little more than the tracked mask. Increase it if an outline "
                                "or shadow of the object is still visible."))
        f.addRow(self.grow)
        self.again = ui.StatusLine(tr("needs to be removed again"))
        self.again.set("warn")
        f.addRow(self.again)
        self.lines = ui.Combo()
        self._narrow(self.lines)
        # Measured with 40 frames of 1080p: 480 peaked at 7 GB, 720 filled a 16 GB card, 1080 didn't fit.
        for n, text in ((480, tr("480p (needs 8 GB GPU memory)")), (720, tr("720p (needs 16 GB)")),
                        (1080, tr("1080p (needs more than 16 GB)"))):
            self.lines.addItem(text, n)
        self.lines.setToolTip(tr("Resolution of the removed area. The rest of the picture keeps the full "
                                 "resolution of the clip."))
        self._lines_lbl = ui.label(tr("Resolution:"), 84)
        f.addRow(self._lines_lbl, self.lines)
        self.range = Frames(tr("Range"))
        self.range.setToolTip(tr("Only these frames are changed. I and O set the ends."))
        self.range.asked.connect(self._range_end)
        f.addRow(self.range)
        self.note = ui.StatusLine()
        self.note.text.setObjectName("note")
        f.addRow(self.note)
        self.light = QCheckBox(tr("Match the light of each frame"))
        self.light.setToolTip(tr("Makes the plate as bright as the frame, measured where the object never is."))
        self.align = QCheckBox(tr("Camera shakes a little: align the frames"))
        self.align.setToolTip(tr("For a camera on a tripod that trembles. A camera that pans, tilts or zooms needs the AI."))
        for w in (self.light, self.align):
            ui.Wrap(w)
            f.addRow(w)
            w.toggled.connect(self._changed)
        self.kit = KitInstaller("propainter", self, self._update_enabled)
        f.addRow(self.kit)

        sec = ui.Section(tr("Finish"), False)
        self.steps.append(sec)
        f.addRow(sec)
        f = self._inner(sec)
        self.feather = ui.Slider(0, 80, 8, 8, scale=2, suffix=" px", title=tr("Soften the seam"), most=(0, 200), sub=1,
                                 digits=1)
        self.grain = ui.Slider(0, 40, 20, 20, scale=20, suffix=" ×", title=tr("Grain"), sub=1, digits=2)
        self.grain.setToolTip(tr("Noise like the clip's own, on what was put in. 1.00 is as much as the clip has."))
        self.ramp = ui.Slider(0, clean.RAMP, 4, 4, title=tr("Mix at the ends"))
        self.ramp.setToolTip(tr("Frames. Where a range was removed again, its first and last frames go over into what was there."))
        for w in (self.feather, self.grain, self.ramp):
            f.addRow(w)
        for w in (self.grow, self.feather, self.grain, self.ramp):
            w.valueChanged.connect(self._changed)
        f.addRow(ui.muted(tr("Live: puts the result together again, without the AI."), note=True))
        for w in (self.lines, self.source):
            w.currentIndexChanged.connect(self._changed)
        self.range.changed.connect(self._changed)

        f = self._step(pl, tr("3 · Save"))
        self.format = ui.Combo()
        self._narrow(self.format)
        self.format.currentIndexChanged.connect(lambda _: self._changed())
        f.addRow(ui.label(tr("Format:"), 84), self.format)
        self.folder = QLineEdit()
        self.folder.setPlaceholderText(tr("With the clip's other outputs"))
        self.folder.setAccessibleName(tr("Folder"))
        self.folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.folder.textChanged.connect(self._changed)
        b = ui.IconButton("folder", tr("Choose export folder"))
        b.clicked.connect(self._browse_out)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        f.addRow(ui.label(tr("Folder:"), 84), row)
        self.out_note = ui.muted(note=True)
        f.addRow(self.out_note)
        self.to_queue = QCheckBox(tr("Add the clean clip to the Key queue"))
        ui.Wrap(self.to_queue)
        self.to_queue.toggled.connect(self._changed)
        f.addRow(self.to_queue)

    # ================================================================ settings

    def _defaults(self) -> dict:
        g = self.s.get
        return dict(method=g("remove/how", "plate"), plate="median", at=0, image="", light=g("remove/light", True, typ=bool),
                    align=False, grow=g("remove/grow", 8.0), lines=g("remove/lines", 480), range=None,
                    feather=g("remove/feather", 4.0), grain=g("remove/grain", 1.0), ramp=g("remove/ramp", 4),
                    format="", folder="", to_queue=g("remove/to_queue", True, typ=bool))

    def _options(self) -> dict:
        a, b = self.range.value()
        whole = (a, b) == (0, self.nframes - 1)
        return dict(method=self.method.currentData(), plate=self.source.currentData(), at=self._at, image=self._image,
                    light=self.light.isChecked(), align=self.align.isChecked(), grow=self.grow.value() / 2,
                    lines=self.lines.currentData(), range=self._range if not self.nframes else None if whole else [a, b],
                    feather=self.feather.value() / 2, grain=self.grain.value() / 20, ramp=self.ramp.value(),
                    format=self.format.currentData() if self.nframes else self._format, folder=self.folder.text().strip(),
                    to_queue=self.to_queue.isChecked())

    def _set_options(self, o: dict):
        self._quiet, was = True, self._quiet
        for w, k in ((self.method, "method"), (self.source, "plate"), (self.lines, "lines")):
            w.setCurrentIndex(max(0, w.findData(o[k])))
        self._at, self._image, self._range = o["at"], o["image"], o["range"]
        for w, k in ((self.light, "light"), (self.align, "align"), (self.to_queue, "to_queue")):
            w.setChecked(o[k])
        for w, k, by in ((self.grow, "grow", 2), (self.feather, "feather", 2), (self.grain, "grain", 20), (self.ramp, "ramp", 1)):
            w.setValue(round(o[k] * by))
        self._format = o["format"]
        self.folder.setText(o["folder"])
        self._method_shown()
        self._quiet = was

    def _save_options(self):
        o = self._options()
        self.s.set("remove/how", o["method"])
        for k in ("light", "grow", "lines", "feather", "grain", "ramp", "to_queue"):
            self.s.set(f"remove/{k}", o[k])

    def _state(self) -> dict:
        return {**super()._state(), "strokes": self.strokes, "remove": self._options()}

    def _load_state(self) -> dict:
        st = super()._load_state()
        self.strokes = st.get("strokes") or []
        self.testing = self.plate = self._saved = None
        self._fill = clean.load_fill(self.dir / "fill")
        self._set_options({**self._defaults(), **(st.get("remove") or {})})
        return st

    def _ai(self) -> bool:
        return self.method.currentData() != "plate"

    def _ready(self) -> bool:
        """There is a mask of now: tracked, painted, or both."""
        return self.nframes > 0 and (self.tracked and not self.stale or bool(self.strokes) and not self._clean_prompts())

    def _take(self, frame: int | None = None) -> dict:
        """What clean.py has to know. frame: for the viewer, which may show a test."""
        o, (a, b) = self._options(), self.range.value()
        test = frame is not None and self._ai() and self.testing and self.testing[0] <= frame <= self.testing[1]
        return dict({k: o[k] for k in ("plate", "at", "image", "light", "align", "grow", "feather", "grain", "ramp")},
                    work=str(self.dir), source=str(self._source(self.job)), count=self.nframes, track=self._track_id,
                    linear=self.job.kind == "frames" and self.key.frame_linear.isChecked(), strokes=self.strokes,
                    method="ai" if self._ai() else "plate", first=a, last=b, fill=str(self.dir / ("test" if test else "fill")))

    def _todo(self) -> list[int]:
        a, b = self.range.value()
        return clean.to_fill(self._fill, self._take(), self.method.currentData(), self.lines.currentData(), a, b)

    def _changed(self, *_):
        if self._quiet or not self.nframes:
            return
        self.apply_status.setText("")
        if self.pages.currentIndex():
            self.pane.adjusted()
        self._save_timer.start()
        self._tick.start()

    def _method_changed(self):
        self._method_shown()
        self.testing = None
        self._update_enabled()
        self._changed()

    def _method_shown(self):
        ai = self._ai()
        for w in (self._source_lbl, self.source, self.light, self.align):
            w.setVisible(not ai)
        for w in (self._lines_lbl, self.lines, self.ramp, self.test_btn):
            w.setVisible(ai)
        self.eight.setVisible(ai and self._exr)
        kind = self.source.currentData()
        self.source_btn.setVisible(not ai and kind != "median")
        self.source_btn.setText(tr("Frame {n} · use the one on screen", n=self._at + 1) if kind == "frame" else
                                Path(self._image).name if self._image else tr("Choose a picture of the empty set…"))

    def _source_picked(self, _=0):
        if self.source.currentData() == "median" or self.source.currentData() == "image" and self._image:
            self._method_shown()
        else:
            self._pick_source()

    def _pick_source(self):
        if self.source.currentData() == "frame":
            self._at = self.frame
        else:
            f, _ = QFileDialog.getOpenFileName(self, tr("Choose a picture of the empty set…"), str(self.job.source.parent) if self.job else "",
                                               tr("Images") + " (*.exr *.png *.jpg *.jpeg *.tif *.tiff);;" + tr("All files") + " (*)")
            if f:
                self._image = f
            elif not self._image:
                self.source.setCurrentIndex(0)
        self._method_shown()
        self._changed()

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, tr("Export folder"), self.folder.text() or str(Path.home()))
        if d:
            self.folder.setText(d)

    # ================================================================ what differs from Mask

    def _mark(self, j: Job) -> str:
        return "  ✓ " + tr("tracked") if (self._roto_dir(j) / "masks").is_dir() else ""

    def working(self) -> bool:
        return self.worker.working() or self.writer.working()

    def _update_enabled(self):
        super()._update_enabled()
        kit = self.method.currentData()
        self.license.set(kit)
        licenses.warn(self.uses, kit)
        if self._ai():
            self.kit.set_kit(kit)
        self.kit.setVisible(self._ai())
        self.kit.refresh(self._ai() and not self.available())

    def _frames_ready(self):
        size = jobs.probe(self._source(self.job))
        count = len(list((self.dir / "frames").glob("*.jpg")))
        for w in (self.span, self.range):
            w.set_count(count)
        a, b = self._range or (0, count - 1)
        self.range.set(a, min(b, count - 1))
        self._quiet, was = True, self._quiet
        self.format.clear()
        self._exr = exr = bool(self.job.kind == "frames" and size and size.ext == ".exr")
        self._method_shown()
        for k in ("same", "mov", "png") if exr else ("mov", "png") if self.job.kind == "video" else ("png", "mov"):
            self.format.addItem(tr(FORMATS[k]), k)
        self.format.setCurrentIndex(max(0, self.format.findData(self._format)))
        self._quiet = was
        super()._frames_ready()
        self._brush()
        if self._ready():
            self._go(True)
        self._refresh()

    def goto(self, i: int, force=False):
        super().goto(i, force)
        if self.nframes and self.span.value()[0] == self.span.value()[1]:
            self.span.set(self.frame, self.frame)

    def _reset_all(self):
        if super()._reset_all():
            self.strokes, self.testing = [], None
            self._fill = clean.load_fill(self.dir / "fill")
            self._go(False)
            self._paint_shown()

    # ================================================================ painting

    def _brush(self):
        self.view.set_brush(self.size.value() / self._per_px(), self.soft.value() / 100)

    def _remember_paint(self):
        self.undo.append(("paint", str(self.frame), copy.deepcopy(self.strokes)))

    def _painted(self, points: list, op: int):
        if not self.nframes:
            return
        a, b = self.span.value()
        if not a <= self.frame <= b:
            a = b = self.frame
        k = self._per_px()
        self._remember_paint()
        self.strokes.append(dict(
            id=uuid.uuid4().hex[:12], op="add" if op else "erase", at=self.frame, first=a, last=b, off=[],
            follow=self.follow.isChecked(), size=self.size.value(), soft=self.soft.value() / 100,
            points=[[round(x * k, 1), round(y * k, 1)] for x, y in points]))
        self._paint_shown()

    def _copy_paint(self):
        """Goes on from the frame before: a stroke that ends there reaches this frame too."""
        f = self.frame
        before = [s for s in clean.strokes_at(self.strokes, f - 1) if s not in clean.strokes_at(self.strokes, f)]
        if not before:
            self.apply_status.setText(tr("The frame before has no painting that this one lacks."))
            return
        self._remember_paint()
        for s in before:
            if f in s["off"]:
                s["off"].remove(f)
            else:
                s["last"] = f
        self._paint_shown()

    def _clear_paint(self):
        here = clean.strokes_at(self.strokes, self.frame)
        if not here:
            return
        self._remember_paint()
        for s in here:
            s["off"].append(self.frame)
        self.strokes = [s for s in self.strokes if len(set(s["off"])) <= s["last"] - s["first"]]
        self._paint_shown()

    def _paint_shown(self):
        self._show_overlay()
        self._save_timer.start()
        self._update_enabled()

    def _undo(self):
        if not self.nframes or not self.undo or self.working() or self.undo[-1][0] != "paint":
            super()._undo()
            return
        self._go(False)
        _, f, self.strokes = self.undo.pop()
        self.goto(int(f))
        self._paint_shown()

    def _painted_frames(self) -> list[int]:
        return [i for i in range(self.nframes) if clean.strokes_at(self.strokes, i)] if self.strokes else []

    def _span_end(self, last: bool):
        a, b = self.span.value()
        one = a == b
        self.span.set(*((min(a, self.frame), self.frame) if last else
                        (self.frame, self.nframes - 1 if one else max(b, self.frame))))

    def _range_end(self, last: bool):
        a, b = self.range.value()
        self.range.set(*((min(a, self.frame), self.frame) if last else (self.frame, max(b, self.frame))))
        self._changed()

    # ================================================================ the picture

    def _set_tool(self, tool: str):
        if tool in TOOLS and tool in self.tool_btns:
            self.tool_btns[tool].setChecked(True)
            self.view.set_tool(tool)
            self._show_things()
            self._go(False)
            self._help()
            if not self._quiet:
                for sec in self.steps[4:]:  # room for the brush's own controls
                    sec.set_open(False)
                self.steps[1].set_open(True)
                self.steps[3].set_open(True)
        else:
            super()._set_tool(tool)

    def _help(self):
        undo = QKeySequence(UNDO_KEY).toString(QKeySequence.SequenceFormat.NativeText)
        if self.pages.currentIndex():
            text = self._keys((tr("Space"), tr("play")), ("I / O", tr("mark the range")),
                              *([("T", tr("test the stretch around this frame"))] if self._ai() else []),
                              ("\\", tr("hold to see the original")), (tr("Wheel"), tr("zoom")), ("← →", tr("frames")))
        elif self.view.paints:
            text = self._keys((tr("Drag"), tr("paints") if self.view.tool == "brush" else tr("erases")),
                              *([("Alt", tr("erases"))] if self.view.tool == "brush" else []), ("[ ]", tr("size")),
                              (undo, tr("undo")), (tr("Wheel"), tr("zoom")), ("← →", tr("frames")), (tr("Blue band"), tr("painted frames")))
        else:
            super()._help()
            return
        self.help_lbl.setText(text)
        self.help_lbl.setToolTip("")

    def _sources(self) -> list[Src]:
        src, linear = self._source(self.job), self._take()["linear"]
        return [Src("Original", src, linear), *(Src(name, src, linear, fine={"view": name}, tag=name) for name in ("Clean", "Mask"))]

    def _show_overlay(self):
        """The mask, what was painted, and where the clean plate has nothing to show."""
        if not self.nframes or self.pages.currentIndex():
            return
        shown = self._edited == "Mask"
        self.legend.setVisible(shown and bool(self.strokes))
        if not shown:
            self.view.mask_item.setPixmap(QPixmap())
            return
        out, f, job = self._raw("mask"), self.frame, self.job
        mask = self._mask_file()

        def drawn(m):
            if m["ok"] and f == self.frame and job is self.job and self._edited == "Mask":
                self.view.mask_item.setPixmap(QPixmap.fromImage(picture(out, m)))
        self.masker.ask(self._python_cpu(), 0, dict(cmd="frame", view="mask", take=self._take(), frame=f,
                                                    base=str(mask) if mask else "", out=str(out)), drawn)

    def _draw(self, slot: int, src: Src, frame: int, _before: bool, _quick: bool, answer):
        """A frame of the result, for the viewer: the same function writes the file."""
        if self._left(slot, src):
            return
        if not self._ready():
            answer(None, tr("Select what to remove and track the clip, or paint it with the brush."))
            return
        e = self._fill["frames"].get(str(frame))
        take = self._take(frame)
        if not self._ai():
            src.tag = N_("Clean · live") if take["first"] <= frame <= take["last"] else N_("Outside the range")
        elif take["fill"].endswith("test"):
            src.tag = N_("Clean · test")
        elif e is None:
            src.tag = N_("Not removed yet")
        else:
            now = [self.method.currentData(), take["grow"], self.lines.currentData(),
                   clean.mask_key(take["track"], take["strokes"], frame)]
            src.tag = N_("Clean") if [e["m"], e["g"], e["l"], e["k"]] == now else N_("Clean · earlier result")
        src.done = self._saved[1] if self._saved and self._saved[0] == self._settings() and self._saved[1].exists() else None
        out = self._raw(str(slot))

        def drawn(m):
            if not self.working():
                self.prog.hide()
            if not m["ok"]:
                answer(None, tr("This frame could not be put together. Details are in the log."))
                return
            if "plate" in m and m["plate"] != self.plate:
                self.plate = m["plate"]
                self._tick.start()
            answer(picture(out, m), "")
        self.painter.ask(self._python_cpu(), slot, dict(cmd="frame", view="clean", take=take, frame=frame, out=str(out)), drawn)

    def _settings(self) -> str:
        return json.dumps(self._take(), sort_keys=True) + json.dumps(self._fill, sort_keys=True)

    # ---- moving and playing

    def keyPressEvent(self, e):
        key = e.key()
        size = lambda k: lambda: self.size.setValue(max(1, round(self.size.value() * k + (k > 1))))  # noqa: E731
        fn = {Qt.Key.Key_N: lambda: self._set_tool("brush"), Qt.Key.Key_E: lambda: self._set_tool("eraser"),
              Qt.Key.Key_BracketLeft: size(.9), Qt.Key.Key_BracketRight: size(1.1),
              Qt.Key.Key_I: lambda: self._range_end(False), Qt.Key.Key_O: lambda: self._range_end(True),
              Qt.Key.Key_T: self.test}.get(key)
        if fn and self.nframes and not e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            fn()
        else:
            super().keyPressEvent(e)

    # ================================================================ what the clip needs next

    @staticmethod
    def _time(seconds: float) -> str:
        return tr("about {n} min", n=math.ceil(seconds / 60)) if seconds > 90 else tr("about {n} s", n=math.ceil(seconds / 5) * 5)

    def _pace(self) -> str:
        return f"remove/pace_{self.method.currentData()}_{self.lines.currentData()}"

    def _refresh(self):
        """The summaries, the notes and the one button, from what there is."""
        has, ai = self.nframes > 0, self._ai()
        s, (objs, fixed) = self.steps, self._summaries()
        painted = self._painted_frames()
        s[3].set_summary(tr("Painted frames: {n}", n=len(painted)) if painted else "")
        a, b = self.range.value()
        s[4].set_summary(tr(METHODS[self.method.currentData()]) + (" · " + tr("frames {a}–{b}", a=a + 1, b=b + 1) if has else ""))
        same = all(w.value() == w.default for w in (self.feather, self.grain, self.ramp))
        s[5].set_summary(tr("Default") if same else tr("Adjusted"))
        out = self._next_out() if has else None
        s[6].set_summary(self.format.currentText() if has else "")
        self.out_note.setText(tr("The next file is {name}. A file that exists is never replaced.", name=out.name) if out else "")
        self.copy_btn.setEnabled(has and self.frame > 0)
        self.wipe_btn.setEnabled(bool(has and clean.strokes_at(self.strokes, self.frame)))

        ready = self._ready()
        todo = self._todo() if has and ai and ready else []
        made = [i for i in todo if str(i) in self._fill["frames"]]
        others = [self._fill["frames"][str(i)] for i in made]
        grown = any(e["g"] != self.grow.value() / 2 for e in others)
        self.again.setVisible(ai and grown)
        result = bool(self.pages.currentIndex())
        self.scrub.show_on(clean.spans(todo if ai else [] if (a, b) == (0, self.nframes - 1) else list(range(a, b + 1)))
                           if result else clean.spans(painted), fixed if has else [])
        self._say_note(ready, todo)
        self.test_btn.setEnabled(ready and ai and self.kit.installed() and not self.working() and not self.available())

        text, icon, action, kind, say = tr("Save clean clip"), "check", self.save, "", ""
        if not has:
            action, text, icon = None, tr("Track clip"), "play"
        elif not ready:
            action, text, icon = self.track if objs else None, tr("Track clip"), "play"
            kind, say = ("", "") if objs else ("eye", tr("Select what to remove, or paint it with the brush."))
        elif ai and todo:
            action, icon = self.run, "remove"
            la, lb = todo[0] + 1, todo[-1] + 1
            if made:
                text, kind = tr("Redo frames {a}–{b}", a=la, b=lb), "warn"
                why = tr("Grow changed.") if grown else tr("The method or the resolution changed.") if any(
                    (e["m"], e["l"]) != (self.method.currentData(), self.lines.currentData()) for e in others) else \
                    tr("The mask changed.")
                say = tr("<b>Has to be removed again only on frames {a}–{b}:</b> {why} The rest of the clip stays as it is.",
                         a=la, b=lb, why=why)
            else:
                text = tr("Remove on frames {a}–{b}", a=la, b=lb)
                if self._fill.get("open"):
                    kind, say = "warn", tr("Stopped earlier: goes on from frame {n}.", n=la)
            if not self.kit.installed():
                action = None
        else:
            left = sum(str(i) not in self._fill["frames"] for i in range(self.nframes)) if ai else self.nframes - (b - a + 1)
            if self._saved and self._saved[0] == self._settings():
                kind, say = "ok", tr("Saved as {name}.", name=self._saved[1].name)
            else:
                kind, pace = "eye", self.s.get("remove/pace_write", 0.0)
                say = tr("Preview: the {n} frames are not saved yet.", n=self.nframes) + (
                    " " + self._time(self.nframes * pace).capitalize() + "." if pace else "")
                if left:
                    say += " " + tr("Frames that stay as in the original: {n}.", n=left)
        if self.writer.busy() or action != self.save and self.available():
            action = None
        self._say(text, icon, action, kind, say)

    def _say_note(self, ready: bool, todo: list[int]):
        """Step 5: what the method will need, or what is wrong with the plate."""
        p = self.plate
        if self._ai():
            if not todo:
                self.note.set("", tr("Removed on every frame of the range.") if ready else "")
            else:
                around = {i for a, b in clean.spans(todo) for i in (*range(a - CONTEXT, a), *range(b + 1, b + 1 + CONTEXT))}
                extra = len({i for i in around if 0 <= i < self.nframes} - set(todo))
                n, lines = len(todo), self.lines.currentData()
                parts = [tr("frames: {n} + {m} around them", n=n, m=extra)]
                pace = self.s.get(self._pace(), 0.0)
                if pace:
                    parts.append(self._time((n + extra) * pace + 15))
                if self.method.currentData() == "propainter":
                    k = min(1.0, lines / max(1, min(self.full)))
                    parts += [tr("GPU: {n} GB", n=GPU[lines]), tr("memory: {n} GB", n=f"{max(.1, 22e-9 * self.full[0] * self.full[1] * k * k * min(160, n + extra)):.1f}")]
                self.note.set("", tr("<b>Estimate:</b> {parts}.", parts=" · ".join(parts)) + " " + (
                    tr("Measured on this computer: {n} s for each frame.", n=f"{pace:.1f}") if pace else
                    tr("Test a stretch to know how long it takes.")))
        elif not ready or not p:
            self.note.set("", tr("No AI and no GPU. The camera has to stand still."))
        elif p["drift"] > clean.SHAKE and not self.align.isChecked():
            self.note.set("warn", tr("<b>The camera moves</b> (about {n} px), so the plate doesn't fit every frame. If it only "
                                     "shakes, turn on the alignment below. If it pans or zooms, use ProPainter.",
                                     n=f"{p['drift']:.0f}" if p["drift"] >= 2 else f"{p['drift']:.1f}"))
        elif p["drift"] > clean.SHAKE and p.get("lost"):
            self.note.set("warn", tr("<b>The camera moves too much to be aligned.</b> Use ProPainter."))
        elif p["unseen"] > 0:
            self.note.set("warn", tr("<b>In {n} % of the area the background never appears</b> (red in the mask view). It is "
                                     "filled with the colours around it. Use a picture of the empty set, or ProPainter.",
                                     n=f"{p['unseen']:g}"))
        else:
            self.note.set("ok", tr("Background seen in 100 % of the area. No AI and no GPU."))
        self.note.setVisible(bool(self.note.text.text()))

    # ================================================================ remove (AI), test, save

    def run(self):
        todo = self._todo()
        if todo:
            self.testing = None
            self._paint_with_ai(todo[0], todo[-1], self._take())

    def test(self):
        if not self.test_btn.isEnabled() or not self._ai():
            return
        a = max(0, min(self.frame - STRETCH // 2, self.nframes - STRETCH))
        b = min(self.nframes, a + STRETCH) - 1
        shutil.rmtree(self.dir / "test", ignore_errors=True)
        self.testing = None
        self._paint_with_ai(a, b, {**self._take(), "fill": str(self.dir / "test")}, test=True)

    def _paint_with_ai(self, first: int, last: int, take: dict, test=False):
        self._save_state()
        self.worker.stop_worker()  # a fresh worker: SAM's GPU memory goes to the model
        if not self._ensure_worker():
            return
        self._stopped_by_user = False
        job, pace = self.job, self._pace()

        def done(r):
            if r.get("frames"):
                self.s.set(pace, r["each"])
            self._fill = clean.load_fill(self.dir / "fill")
            if r.get("ok"):
                self.apply_status.setText("")
                self.log.line(tr("Removed on frames {a}–{b} in {s} s.", a=first + 1, b=last + 1, s=r["seconds"]))
                if test:
                    self.testing = first, last
            else:
                self.apply_status.setText(
                    tr("Stopped. The frames that were finished are kept.") if self._stopped_by_user else
                    tr("The object was not removed. Details are in the log."))
            self._reopen_timer.start()  # the model's memory is free again
            if job is self.job:
                self._go(True)
                self.pane.request()
        self.apply_status.setText(tr("Testing frames {a}–{b}…", a=first + 1, b=last + 1) if test else
                                  tr("Removing… Long clips take a while."))
        self.prog.setRange(0, 0)
        self.worker.send(done, cmd="fill", take=take, first=first, last=last, method=self.method.currentData(),
                         lines=self.lines.currentData(), code_dir=str(removal.removal_dir(self.s.engine_dir)))
        self._update_enabled()

    def _next_out(self) -> Path:
        """The first name nobody has: what exists is never replaced."""
        d = Path(self.folder.text().strip()) if self.folder.text().strip() else self._save_dir()
        for n in itertools.count(1):
            name = f"{self.job.work_name}_clean" + (f"_v{n}" if n > 1 else "")
            if not (d / name).exists() and not (d / f"{name}.mov").exists():
                return d / (name + (".mov" if self.format.currentData() == "mov" else ""))

    def save(self):
        kind = self.format.currentData()
        first = self._next_out()
        part = first.with_name(f"{first.stem}.part{first.suffix}")
        try:
            first.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, tr("Remove"), str(e))
            return
        self._save_state()
        self._stopped_by_user = False
        settings, job = self._settings(), self.job

        def done(r):
            self.writer.stop_worker()
            if not r.get("ok"):
                self.apply_status.setText(tr("Stopped. No clip was saved.") if self._stopped_by_user else
                                          tr("The clip was not saved. Details are in the log."))
                QTimer.singleShot(2000, lambda: _discard(part))  # after a Stop, ffmpeg closes it first
            else:
                out = first if not first.exists() else self._next_out() if job is self.job else first
                try:
                    if out.exists():
                        raise FileExistsError(out.name)
                    part.rename(out)
                except OSError as e:
                    self.apply_status.setText(tr("Finished, but {name} could not be made ({error}). The clip is {path}",
                                                 name=out.name, error=e, path=part))
                else:
                    self.s.set("remove/pace_write", round(r["ms"] / 1000 / max(1, r["frames"]), 4))
                    self._saved = settings, out
                    self.apply_status.setText("")
                    self.log.line(tr("Cleaned clip: {path}", path=out))
                    if self.to_queue.isChecked():
                        self.key.add_paths([out])
                        self._handed = True
            self._update_enabled()
        self.apply_status.setText(tr("Saving the clip…"))
        self.prog.setRange(0, 0)
        self.writer.start_worker(self._python_cpu(), self.dir, args=[str(SCRIPT), "worker"])
        self.writer.send(done, cmd="write", take=self._take(), format="png" if kind == "png" else kind,
                         fps=f"{self.fps:g}", out=str(part))
        self._update_enabled()

    def _stop_work(self):
        self._stopped_by_user = True
        if self.writer.running():
            self.writer.kill()
        else:
            super()._stop_work()

    def _on_progress(self, i, n):
        super()._on_progress(i, n)
        self.prog.setVisible(True)

    def shutdown(self):
        super().shutdown()
        self.writer.stop_worker()
