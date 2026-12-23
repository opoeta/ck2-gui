"""Fine adjust of the Key screen: the controls, their presets and history, and the process that draws the frame.
The maths is refine.py, run by the engine's Python: the window has neither numpy nor OpenCV.
On top of them the list of frames to check (check.py)."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QProcess, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QSizePolicy, QSpinBox, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from . import tools, ui
from .check import SENSITIVITY
from .i18n import N_, tr
from .procs import ask
from .raw_dialog import number
from .refine import DEFAULT
from .roto_tab import RotoWorker
from .ui import C

SCRIPT = tools.resource_root() / "ck2" / "refine.py"  # a plain file in the packaged app too
FIRST = ("despill", "grow", "soften", "black", "white")  # always in view; the rest is in closed sections
MASK = ("gamma", "specks", "holes", "temporal")
COLOR = ("restore", "inset", "feather")
EDGE = ("extend", "edge")
# name, what it does, the bar's ends and steps per unit, then what ui.Slider takes
CONTROLS = {
    "despill": (N_("Despill"), N_("How much of the screen's spill is taken out. 0.50 is what the engine does."),
                0, 100, dict(scale=100)),
    "grow": (N_("Shrink / grow"), N_("Moves the edge in (−) or out (+), in fractions of a pixel too."),
             -100, 100, dict(scale=10, suffix=" px", most=(-500, 500))),
    "soften": (N_("Soften edge"), N_("Blurs the matte only."), 0, 100, dict(scale=10, suffix=" px", most=(0, 500))),
    "black": (N_("Black point"), N_("Matte below this becomes 0: clears a veil over the background."),
              0, 100, dict(scale=200, sub=5, digits=3, most=(0, 198))),
    "white": (N_("White point"), N_("Matte above this becomes 1: closes the inside."),
              100, 200, dict(scale=200, sub=5, digits=3, most=(2, 200))),
    "gamma": (N_("Gamma"), N_("Density of what is half transparent: above 1 more solid, below 1 thinner."),
              50, 200, dict(scale=100, most=(20, 500))),
    "specks": (N_("Remove specks"), N_("Erases islands smaller than this area. 0 is off."),
               0, 200, dict(scale=0.1, suffix=" px²", sub=10, digits=0, most=(0, 2000))),
    "holes": (N_("Fill holes"), N_("Fills holes inside the subject smaller than this area. 0 is off."),
              0, 200, dict(scale=0.1, suffix=" px²", sub=10, digits=0, most=(0, 2000))),
    "temporal": (N_("Temporal smoothing"), N_("Takes flicker out with the frame before and the one after. "
                                              "It leaves what moves alone."), 0, 100, dict(scale=100)),
    "restore": (N_("Restore source color"), N_("Mixes the original picture into the solid inside."),
                0, 100, dict(scale=100)),
    "inset": (N_("Distance from the edge"), N_("How far from the edge the original picture starts."),
              0, 200, dict(scale=10, suffix=" px")),
    "feather": (N_("Transition"), N_("How wide the passage to the original picture is."),
                0, 300, dict(scale=10, suffix=" px")),
    "extend": (N_("Extend edge color"), N_("Carries the inside's color into the half-transparent edge: takes a halo out."),
               0, 100, dict(scale=10, suffix=" px")),
    "edge": (N_("Edge brightness"), N_("Lightens or darkens the half-transparent edge only."),
             -200, 200, dict(scale=100, suffix=" EV")),
}
LISTS = {
    "screen": (N_("Screen color"), N_("Which color the despill removes"), {"green": N_("Green"), "blue": N_("Blue")}),
    "method": (N_("Despill method"), N_("How much of the screen's color may stay: the average of the other two colors (what the "
                                        "engine does), the larger one (gentle) or the smaller one (strong)."),
               {"average": N_("Average"), "soft": N_("Gentle"), "strong": N_("Strong")}),
}


LEVELS = {"low": N_("Low"), "medium": N_("Medium"), "high": N_("High")}


def check_text(reason: str, value: float, scale: float = 1.0) -> tuple[str, str]:
    """What stands out in the frame, and by how much. scale: the size it was measured at."""
    if reason == "area":
        v = number(abs(value), 1)
        return tr("Area"), tr("shrank {v} %", v=v) if value < 0 else tr("grew {v} %", v=v)
    if reason == "edge":
        return tr("Edge"), tr("changed {v} %", v=number(value))
    return tr("Holes") if reason == "holes" else tr("Loose specks"), number(value / scale ** 2) + " px²"


def control(k: str) -> ui.Slider:
    """The slider of one of refine.py's settings."""
    name, tip, lo, hi, kw = CONTROLS[k]
    w = ui.Slider(lo, hi, round(DEFAULT[k] * kw["scale"]), title=tr(name), **kw)
    w.title.setToolTip(tr(tip))
    w.bar.setToolTip(tr(tip) + "\n" + tr("Ctrl: ten times finer. Shift: big steps. Double click: the default."))
    return w


def presets_file() -> Path:
    return tools.data_dir() / "fine_presets.json"


def load_presets() -> dict[str, dict]:
    try:
        saved = json.loads(presets_file().read_text(encoding="utf-8"))
        return {str(n): {k: v for k, v in p.items() if k in DEFAULT} for n, p in saved.items()}
    except (OSError, ValueError, AttributeError):
        return {}


class Refiner(RotoWorker):
    """refine.py (or clean.py) as a process that stays open. One frame at a time; of those that wait, only the newest
    for each place in the viewer is drawn."""

    def __init__(self, parent=None, script: Path = SCRIPT):
        super().__init__(parent)
        self._script = script
        self._want: dict[int, tuple[dict, object]] = {}
        self._cb = None
        self.died.connect(lambda: self._answer({"ok": False, "error": "stopped"}))
        self.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._on_exit())

    def stop_worker(self, *wait):
        self._want.clear()
        self._cb = None  # the picture on screen stays; nobody waits for the next
        super().stop_worker(*wait)

    def ask(self, python: Path, slot: int, cmd: dict, cb):
        self._want[slot] = cmd, cb
        if not self.running():
            self.start_worker(python, Path(cmd["out"]).parent, args=[str(self._script), "worker"])
        self._feed()

    def _feed(self):
        if self._cb is None and self._want and self.running():
            cmd, self._cb = self._want.pop(next(iter(self._want)))
            self.send(self._answer, **cmd)

    def _answer(self, msg: dict):
        cb, self._cb = self._cb, None
        if cb:
            cb(msg)
        self._feed()


def picture(raw: Path, m: dict) -> QImage:
    """What the process drew: m is its answer, `raw` the file it wrote the pixels to."""
    w, h = m["w"], m["h"]
    im = QImage(raw.read_bytes(), w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    im.setDevicePixelRatio(m["scale"])
    return im


class CheckList(QListWidget):
    """Frames to check: number, reason, how much. The ones seen are grey, and say so."""
    ROW, MOST = 25, 5

    class Row(QStyledItemDelegate):
        def sizeHint(self, option, index):
            return QSize(0, CheckList.ROW)

        def paint(self, p: QPainter, option, index):
            i, name, value, seen = index.data(Qt.ItemDataRole.UserRole)
            r = QRectF(option.rect)
            p.save()
            if option.state & QStyle.StateFlag.State_Selected:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setPen(QPen(QColor("#27436A"), 1))
                p.setBrush(QColor(C["accsoft"]))
                p.drawRoundedRect(r.adjusted(.5, .5, -.5, -.5), 3, 3)
            p.setPen(QColor(C["t2"] if seen else C["t1"]))
            fm, mid = option.fontMetrics, Qt.AlignmentFlag.AlignVCenter
            p.setFont(option.font)
            n = max(44, fm.horizontalAdvance(str(i + 1)) + 14)
            w = fm.horizontalAdvance(value)
            p.drawText(r.adjusted(7, 0, 0, 0), mid, str(i + 1))
            p.drawText(r.adjusted(0, 0, -7, 0), mid | Qt.AlignmentFlag.AlignRight, value)
            p.drawText(r.adjusted(n, 0, -w - 14, 0), mid, fm.elidedText(
                name + (" · " + tr("seen") if seen else ""), Qt.TextElideMode.ElideRight, int(r.width() - n - w - 14)))
            p.restore()

    def __init__(self):
        super().__init__()
        self.setItemDelegate(self.Row(self))
        self.setAccessibleName(tr("Frames to check"))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def fill(self, rows):
        """rows: (Check, name, value)"""
        self.clear()
        for c, name, value in rows:
            it = QListWidgetItem(", ".join([str(c.frame + 1), name, value, *([tr("seen")] if c.seen else [])]))
            it.setData(Qt.ItemDataRole.UserRole, (c.frame, name, value, c.seen))
            self.addItem(it)
        self.setFixedHeight(self.ROW * min(self.MOST, len(rows)) + 2)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            super().keyPressEvent(e)
        else:
            e.ignore()  # the viewer's keys


class FinePanel(QWidget):
    """The controls of one clip's fine adjust. settings() has only what differs from the default."""
    changed = Signal(bool)     # True: the hand is off the control, so the frame is worth its full size
    copied = Signal()
    marked = Signal(int, int)  # test frame 0–2 goes to this frame
    unmarked = Signal()
    check_go = Signal(int)     # to this frame to check
    check_next = Signal()
    check_seen = Signal()      # the frame shown
    check_level = Signal()     # another sensitivity
    check_run = Signal()       # check this clip, or stop checking

    def __init__(self, section, parent=None):
        """section(key, title, layout): makes one of the Key screen's collapsible sections."""
        super().__init__(parent)
        self.sliders: dict[str, ui.Slider] = {}
        self.lists: dict[str, ui.Combo] = {}
        self._loading = True  # until load(): the controls are still being made
        self.key = None  # whose settings these are
        self._last: dict = {}
        self._past: dict[object, tuple[list, list]] = {}  # clip -> what undo and redo go through
        self._base: dict[object, str] = {}  # clip -> the preset it started from
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._settle)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.check = section("check", tr("Frames to check"), lay, True)
        f = self.check.form()
        self.level = ui.Seg()
        for k in SENSITIVITY:
            self.level.add(k, tr(LEVELS[k])).setAccessibleName(tr("Sensitivity") + ": " + tr(LEVELS[k]))
        self.level.picked.connect(lambda _: self.check_level.emit())
        self.level_row = ui.Row(ui.muted(tr("Sensitivity"), wrap=False), self.level, equal=False)
        self.check_list = CheckList()
        self.check_list.currentRowChanged.connect(
            lambda r: r < 0 or self._loading or self.check_go.emit(self.check_list.item(r).data(Qt.ItemDataRole.UserRole)[0]))
        self.seen_btn, self.next_btn = QPushButton(tr("Seen")), QPushButton(tr("Next"))
        for b, icon, key, sig in ((self.seen_btn, "check", "X", self.check_seen), (self.next_btn, "last", "N", self.check_next)):
            b.setIcon(ui.icon(icon, C["t1"]))
            b.setToolTip(key)
            b.clicked.connect(lambda _=False, sig=sig: sig.emit())
        self.check_row = ui.Row(self.seen_btn, self.next_btn)
        self.check_note = ui.muted(note=True)
        self.check_btn = QPushButton()
        self.check_btn.clicked.connect(lambda: self.check_run.emit())
        for w in (self.level_row, self.check_list, self.check_row, self.check_note, self.check_btn):
            f.addRow(w)

        self.frames = section("frames3", tr("Test frames"), lay)
        f = self.frames.form()
        row = QHBoxLayout()
        row.setSpacing(4)
        self.marks = [QSpinBox() for _ in range(3)]
        for k, w in enumerate(self.marks):
            w.setKeyboardTracking(False)
            w.setAccessibleName(tr("Test frame {n}", n=k + 1))
            w.valueChanged.connect(lambda v, k=k: self._loading or self.marked.emit(k, v - 1))
            row.addWidget(w, 1)
        self.unmark = ui.IconButton("undo", tr("Back to the start, the middle and the end (10, 50 and 90 % of the clip)"))
        self.unmark.clicked.connect(self.unmarked)
        row.addWidget(self.unmark)
        f.addRow(row)
        f.addRow(ui.muted(tr("Drag 1, 2 and 3 on the timeline, or press Shift+1, 2 or 3 to put one at the current frame."),
                          note=True))

        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 8, 8, 8)
        h.setSpacing(2)
        self.preset = ui.Combo()
        self.preset.setAccessibleName(tr("Fine adjust preset"))
        self.preset.activated.connect(self._preset_picked)
        h.addWidget(self.preset, 1)
        h.addSpacing(4)
        copy = QKeySequence("Ctrl+Shift+C").toString(QKeySequence.SequenceFormat.NativeText)
        for name, tip, fn in (("save", tr("Save as a preset…"), self._save_as),
                              ("copy", tr("Copy these adjustments, to paste them on other clips in the queue") + f" ({copy})",
                               self.copied.emit),
                              ("undo", tr("Restore all adjustments to the default"), lambda: self.put({}))):
            b = ui.IconButton(name, tip)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            h.addWidget(b)
        self.restore_all = b
        lay.addWidget(bar)
        lay.addWidget(ui.line())

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(12, 8, 12, 10)
        v.setSpacing(5)
        self.note = ui.muted(tr("Key the clip, or test a frame, to see the adjustments."), note=True)
        self.blue = ui.muted(tr("This clip seems to have a blue screen: choose Blue under Despill and color."), note=True)
        v.addWidget(self.note)
        for k in FIRST:
            v.addWidget(self._slider(k))
        v.addWidget(self.blue)
        self.blue.hide()
        lay.addWidget(box)
        lay.addWidget(ui.line())

        self.mask = section("fine_mask", tr("Matte"), lay)
        self._rows(self.mask.form(), MASK)
        self.color = section("fine_color", tr("Despill and color"), lay)
        f = self.color.form()
        for k, (name, tip, items) in LISTS.items():
            w = self.lists[k] = ui.Combo()
            for value, text in items.items():
                w.addItem(tr(text), value)
            w.setToolTip(tr(tip))
            w.setAccessibleName(tr(name))
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)  # a long item must not widen the pane
            w.currentIndexChanged.connect(self._moved)
            f.addRow(ui.label(tr(name)), w)
        self.keep = QCheckBox(tr("Keep the brightness"))
        self.keep.setToolTip(tr("Gives what the despill takes out back to the other two colors, as the engine does."))
        ui.Wrap(self.keep)
        self.keep.toggled.connect(self._moved)
        f.addRow(self.keep)
        self._rows(f, COLOR)
        self.edge = section("fine_edge", tr("Edge color"), lay)
        self._rows(self.edge.form(), EDGE)
        lay.addStretch()
        ui.align_labels(self)
        self._fill_presets()
        self.load(None, {})

    def _slider(self, k: str) -> ui.Slider:
        w = self.sliders[k] = control(k)
        w.valueChanged.connect(self._moved)
        return w

    def _rows(self, f: QFormLayout, keys):
        for k in keys:
            f.addRow(self._slider(k))

    # ------------------------------------------------------------ values

    def settings(self) -> dict:
        now = {k: round(w.value() / w._scale, 4) for k, w in self.sliders.items()}
        now.update({k: w.currentData() for k, w in self.lists.items()}, keep=self.keep.isChecked())
        return {k: v for k, v in now.items() if v != DEFAULT[k]}

    def load(self, key, settings: dict):
        """Another clip's settings on the controls. key: whose they are; None: no clip."""
        if self._timer.isActive():
            self._note()  # its owner has the values already
        self.key, self._last = key, dict(settings)
        self._show(settings)
        self.setEnabled(key is not None)

    @property
    def moving(self) -> bool:
        """A control changed a moment ago, or is held."""
        return self._timer.isActive()

    def _show(self, settings: dict):
        self._loading, p = True, {**DEFAULT, **settings}
        for k, w in self.sliders.items():
            w.setValue(p[k] * w._scale)
        for k, w in self.lists.items():
            w.setCurrentIndex(max(0, w.findData(p[k])))
        self.keep.setChecked(bool(p["keep"]))
        self._loading = False
        self._say()

    def _moved(self, *_):
        if not self._loading:
            self._timer.start()
            self._say()
            self.changed.emit(False)

    def _settle(self, now: bool = False):
        """The value stands: a whole drag is one step of undo."""
        if not now and any(w.dragging for w in self.sliders.values()):
            self._timer.start()
            return
        self._note()
        self.changed.emit(True)

    def _note(self):
        self._timer.stop()
        new = self.settings()
        if new != self._last:
            past, future = self._past.setdefault(self.key, ([], []))
            past.append(self._last)
            del past[:-100], future[:]
            self._last = new

    def put(self, settings: dict):
        """New settings in one step that undo takes back."""
        if self.key is None:
            return
        if self._timer.isActive():
            self._settle(True)
        self._show(settings)
        self._settle(True)

    def note_step(self, key, before: dict):
        """Settings pasted on a clip that isn't on screen: undo is there when it is."""
        past, future = self._past.setdefault(key, ([], []))
        past.append(before)
        future.clear()

    def undo(self, redo: bool = False):
        if self._timer.isActive():
            self._settle(True)
        steps = self._past.get(self.key, ([], []))
        frm, to = steps[::-1] if redo else steps
        if not frm:
            return
        to.append(self._last)
        self._last = frm.pop()
        self._show(self._last)
        self.changed.emit(True)

    def _say(self):
        now = self.settings()
        on = now.get("restore", 0) > 0
        for k in ("inset", "feather"):
            self.sliders[k].setEnabled(on)
        text = lambda k: f"{tr(CONTROLS[k][0])} {self.sliders[k].text()}"  # noqa: E731
        for sec, keys in ((self.mask, MASK), (self.edge, EDGE)):
            sec.set_summary(" · ".join(text(k) for k in keys if k in now) or tr("Default"))
        self.color.set_summary(" · ".join([*(w.currentText() for w in self.lists.values()), *([text("restore")] if on else [])]))
        self.restore_all.setEnabled(bool(now))
        name = next((n for n, p in {tr("Default"): {}, **self.presets}.items() if p == now), None)
        if name is None:
            base = self._base.get(self.key, tr("Default"))
            self.preset.setCurrentIndex(-1)
            self.preset.setPlaceholderText(tr("{name} · changed", name=base))
        else:
            self._base[self.key] = name
            self.preset.setCurrentIndex(self.preset.findText(name))
        # only one of the user's own can go: the one in use, changed or not
        self.preset.model().item(self.preset.findData("-")).setEnabled(self._base.get(self.key) in self.presets)

    # ------------------------------------------------------------ presets

    def _fill_presets(self):
        self.presets = load_presets()
        self.preset.clear()
        for name in (tr("Default"), *self.presets):
            self.preset.addItem(name)
        self.preset.insertSeparator(self.preset.count())
        self.preset.addItem(tr("Save as…"), "…")
        self.preset.addItem(tr("Delete preset…"), "-")

    def _preset_picked(self, i: int):
        if self.preset.itemData(i) == "…":
            self._say()
            self._save_as()
        elif self.preset.itemData(i) == "-":
            self._say()
            name = self._base.get(self.key, "")
            if ask(self, tr("Delete the preset?"), tr("{name}: clips that were adjusted with it keep their values.", name=name),
                   tr("Delete"), tr("Cancel")):
                self.delete_preset(name)
        else:
            self._base[self.key] = self.preset.itemText(i)
            self.put(self.presets.get(self.preset.itemText(i), {}))

    def _save_as(self):
        base = self._base.get(self.key, "")
        name, ok = QInputDialog.getText(self, tr("Save as a preset…"), tr("Name of the preset:"),
                                        QLineEdit.EchoMode.Normal, base if base in self.presets else "")
        name = " ".join(name.split())
        if ok and name and name != tr("Default"):
            self.save_preset(name)

    def save_preset(self, name: str):
        """Under a name that is there already the new values take the place of the old ones."""
        self._base[self.key] = name
        self._store({**load_presets(), name: self.settings()})

    def delete_preset(self, name: str):
        self._base = {k: v for k, v in self._base.items() if v != name}
        self._store({n: p for n, p in load_presets().items() if n != name})

    def _store(self, saved: dict):
        f = presets_file()
        part = f.with_suffix(".part")
        part.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
        part.replace(f)
        self._fill_presets()
        self._say()

    # ------------------------------------------------------------ frames to check

    def show_check(self, rows, frame: int, note: str, button: str, summary: str):
        """rows: (Check, name, value) of the clip's frames, None: it wasn't checked. button: "" hides it."""
        self._loading = True
        self.level_row.setVisible(rows is not None)
        self.check_list.setVisible(bool(rows))
        self.check_row.setVisible(bool(rows))
        if rows:
            self.check_list.fill(rows)
        self.check_note.setText(note)
        self.check_btn.setVisible(bool(button))
        self.check_btn.setText(button)
        self.check.set_summary(summary)
        self._loading = False
        self.check_at(frame)

    def check_at(self, frame: int):
        """The playhead moved: its row, if it has one."""
        was, self._loading = self._loading, True
        rows = [self.check_list.item(r).data(Qt.ItemDataRole.UserRole)[0] for r in range(self.check_list.count())]
        self.check_list.setCurrentRow(rows.index(frame) if frame in rows else -1)
        self.seen_btn.setEnabled(frame in rows)
        self._loading = was

    # ------------------------------------------------------------ test frames

    def show_marks(self, marks: list[int], count: int, own: bool):
        self._loading = True
        for w, i in zip(self.marks, marks):
            w.setRange(1, max(1, count))
            w.setValue(i + 1)
        self._loading = False
        self.unmark.setEnabled(own)
        self.frames.set_summary(" · ".join(str(i + 1) for i in marks))
