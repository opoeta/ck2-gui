"""Mask tab: one selection, tracked once, for several destinations.

Hint for the Key screen and garbage matte (everything outside it is painted with the clip's own screen colour): made
from frames 1280 px wide, with the engine's Python only. Final matte (MatAnyone 2 or VideoMaMa edges from the optional
Roto environment, or SAM's own) and shapes for Fusion: from the clip's full resolution. Picking and tracking are
roto_tab.py; clean.py and refine.py draw what the viewer shows, with the functions that write the files.

It took the place of the Hint and the Roto tab. Their folders (<clip>_roto, <clip>_rotomatte) open where they are, and
nothing in them changes until the user changes something."""
from __future__ import annotations

import html
import json
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLineEdit, QMessageBox, QSizePolicy, QVBoxLayout, QWidget,
)

from . import licenses, removal, tools, ui
from .fine import SCRIPT as REFINE
from .fine import Refiner, control, picture
from .i18n import N_, tr
from .jobs import Job
from .kit_installer import KitInstaller
from .preview import Src
from .refine import DEFAULT
from .roto_tab import OBJ_COLORS, SAM3, RotoTab, roto_env_python

CLEAN = tools.resource_root() / "ck2" / "clean.py"  # a plain file in the packaged app too
SCREEN_TEXT = {"green": N_("green"), "blue": N_("blue")}
SOFT = {"matanyone": "MatAnyone 2", "videomama": "VideoMaMa"}  # edges made after tracking
FINE = ("grow", "soften", "black", "white", "gamma", "specks", "holes", "temporal")  # refine.py's, for the final matte
OVER, SELECTION, HINT, GARBAGE, FINAL = (
    N_("Hint over the original"), N_("Selection"), N_("Hint"), N_("Garbage matte"), N_("Final matte"))
DEST = {"hint": N_("hint"), "garbage": N_("garbage matte"), "matte": N_("final matte"), "shapes": N_("shapes")}
FOLDERS = {"_roto": N_("Hint"), "_rotomatte": N_("Roto")}  # what the two old screens left


def matanyone_installed(engine: Path) -> bool:
    return (Path(engine) / "roto-env" / "models" / "matanyone2.pth").is_file()


class Card(QFrame):
    """One destination: whether it is wanted, its settings in a few words, and the settings themselves."""

    def __init__(self, title: str, tip: str = ""):
        super().__init__()
        self.setObjectName("dest")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 4, 4)
        lay.setSpacing(2)
        self.box = QCheckBox(title)
        self.box.setToolTip(tip)
        self.sum = ui.Elided()
        self.sum.setObjectName("note")
        self.sum.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.more = ui.IconButton("chev", tr("Settings of {name}", name=title), checkable=True)
        head = QHBoxLayout()
        head.setSpacing(4)
        head.addWidget(self.box)
        head.addWidget(self.sum, 1)
        head.addWidget(self.more)
        lay.addLayout(head)
        self.body = QWidget()
        self.form = f = QFormLayout(self.body)
        f.setContentsMargins(2, 2, 6, 6)
        f.setVerticalSpacing(6)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.body)
        self.body.hide()
        self.more.toggled.connect(self._open)
        self.box.toggled.connect(self._mark)

    def _open(self, on: bool):
        self.body.setVisible(on)
        self.more.set_icon("down" if on else "chev")

    def _mark(self, on: bool):
        self.setProperty("on", on)
        self.style().polish(self)

    def advanced(self) -> QFormLayout:
        """A closed part at its end."""
        s = ui.Section(tr("Advanced"), False)
        f = s.form()
        f.setContentsMargins(0, 2, 0, 0)
        self.form.addRow(s)
        return f


class MaskTab(RotoTab):
    NAME, NS = N_("Mask"), "roto"
    SHOWS, RESULT = (SELECTION, OVER, HINT, GARBAGE, FINAL, N_("Original")), (FINAL,)
    OBJECTS = True

    def _build_ui(self):
        self._work: dict[Path, str] = {}  # which of a clip's two old projects the user chose
        self._lines = 0                  # the resolution of the edges that were made; 0: the clip's
        self._making = False             # a chain of steps runs
        self.masker, self.painter = Refiner(self, CLEAN), Refiner(self, REFINE)
        self.drawers = [self.masker, self.painter]
        for w in self.drawers:
            w.log.connect(lambda t: self.log.feed(t))
        self._live = QTimer(self, singleShot=True, interval=150)
        self._live.timeout.connect(self._draw_again)
        super()._build_ui()
        self.show_combo.setFixedWidth(150)
        lay = QHBoxLayout(self.view)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.addWidget(self.legend, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.legend.setStyleSheet(f"background:{ui.C['acc']}; color:{ui.C['onacc']}; font-size:10px; font-weight:bold; "
                                  "border-radius:3px; padding:3px 7px")
        self.pane.before_btn.setToolTip(tr("Hold to see the selection (\\)"))
        self._set_options(self._defaults())
        self._arrange()

    # ================================================================ the destinations

    def _build_steps(self, pl):
        # ---- the model: SAM 3 needs the Roto environment, and has a licence of its own
        self._add_model(SAM3[0], tr(SAM3[1]))
        licenses.seal_items(self.model_combo)
        lic = licenses.LicenseRow(self, self.model_combo.currentData())
        self.model_combo.currentIndexChanged.connect(lambda _: lic.set(self.model_combo.currentData()))
        f = self.steps[0].body.layout()
        f.insertRow(f.getWidgetPosition(self.load_btn)[0], lic)
        if self.s.get("roto/model") == SAM3[0] and self._kit():
            self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

        # ---- a clip with a project of each of the old screens
        self.work_box = QWidget()
        v = QVBoxLayout(self.work_box)
        v.setContentsMargins(12, 8, 12, 8)
        v.setSpacing(4)
        row = QHBoxLayout()
        self.work_combo = ui.Combo()
        self._narrow(self.work_combo)
        self.work_combo.setAccessibleName(tr("Work"))
        self.work_combo.activated.connect(lambda _: self._work_picked())
        row.addWidget(ui.label(tr("Work"), 84))
        row.addWidget(self.work_combo, 1)
        v.addLayout(row)
        v.addWidget(ui.muted(tr("Two earlier projects: <b>Hint</b> (_roto) and <b>Roto</b> (_rotomatte). Neither is deleted."),
                             note=True))
        pl.insertWidget(0, self.work_box)
        self.work_box.hide()

        # ---- step 2
        f = self._step(pl, tr("2 · Destination"))
        f.setContentsMargins(12, 2, 12, 12)
        px = dict(scale=2, sub=5, digits=1, suffix=" px")
        self.hint = c = Card(tr("Hint for the Key screen"))
        self.grow = ui.Slider(-60, 60, 0, 0, title=tr("Shrink / grow"), most=(-400, 400), **px)
        self.grow.title.setToolTip(tr("Shrink (−) or grow (+) the hint. CorridorKey works well with "
                                      "a slightly eroded, soft hint."))
        self.soften = ui.Slider(0, 80, 8, 8, title=tr("Soften"), most=(0, 400), **px)
        c.form.addRow(self.grow)
        c.form.addRow(self.soften)
        c.form.addRow(ui.muted(tr("Becomes the “Hint video” of this clip on the Key screen."), note=True))
        self.limit = ui.Slider(5, 95, 50, 50, scale=100, sub=10, digits=3, title=tr("Threshold"))
        self.limit.title.setToolTip(tr("How sure SAM has to be that a pixel belongs to the selection. Lower takes in more. "
                                       "The hint and the garbage matte are cut here, before they grow and get soft."))
        c.advanced().addRow(self.limit)

        self.garbage = c = Card(tr("Garbage matte"), tr("Crew, light stands and other people outside the margin are "
                                "replaced by the clip's own green/blue before keying, so they can't appear in any output."))
        px = dict(scale=1, sub=10, digits=1, suffix=" px")
        self.margin = ui.Slider(0, 300, 60, 60, title=tr("Margin"), most=(0, 400), **px)
        self.margin.title.setToolTip(tr("Safety distance around the subject that stays untouched "
                                        "(hair, motion blur, shadows you want to keep)."))
        self.feather = ui.Slider(0, 150, 30, 30, title=tr("Transition"), most=(0, 400), **px)
        self.screen = ui.Combo()
        self._narrow(self.screen)
        for text, val in ((tr("Auto-detect"), "auto"), (tr("Green screen"), "green"), (tr("Blue screen"), "blue")):
            self.screen.addItem(text, val)
        c.form.addRow(self.margin)
        c.form.addRow(self.feather)
        c.form.addRow(ui.label(tr("Screen:"), 60), self.screen)

        self.matte = c = Card(tr("Final matte"))
        self.edges = ui.Combo()
        self._narrow(self.edges)
        self.edges.addItem(tr("MatAnyone 2 – hair, motion blur"), "matanyone")
        self.edges.addItem(tr("VideoMaMa – finest hair, slower"), "videomama")
        self.edges.addItem(tr("SAM only – solid edges"), "sam")
        self.edges.setAccessibleName(tr("Edges"))
        licenses.seal_items(self.edges)
        c.form.addRow(ui.label(tr("Edges"), 60), self.edges)
        self.license = licenses.LicenseRow(self, "")
        c.form.addRow(self.license)
        self.edges_lbl = ui.muted(note=True)
        self.edges_lbl.linkActivated.connect(lambda _: self.request_setup.emit())
        c.form.addRow(self.edges_lbl)
        self.mama = KitInstaller("videomama", self, self._update_enabled)
        c.form.addRow(self.mama)
        self.sliders = {k: control(k) for k in FINE}
        for k in FINE[:2]:
            c.form.addRow(self.sliders[k])
        self.exp_alpha = QCheckBox(tr("Matte EXR"))
        self.exp_cutout = QCheckBox(tr("Cutout EXR"))
        self.exp_cutout.setToolTip(tr("RGBA with premultiplied alpha and the clip's own color values. The cutout of the Key screen has straight alpha."))
        c.form.addRow(ui.Row(self.exp_alpha, self.exp_cutout))
        adv = c.advanced()
        self.lines = ui.Combo()
        self._narrow(self.lines)
        for n in (0, 2160, 1440, 1080):
            self.lines.addItem(f"{n}p" if n else tr("Automatic"), n)
        self.lines.setToolTip(tr("Lines that MatAnyone 2 works at. Automatic: the clip's, or less when the GPU memory runs out."))
        self._lines_lbl = ui.label(tr("Resolution:"), 60)
        adv.addRow(self._lines_lbl, self.lines)
        for k in FINE[2:]:
            adv.addRow(self.sliders[k])

        self.shapes = Card(tr("Shapes for Fusion (.setting)"), tr(
            "One editable, keyframed Polygon mask per object: drag the file into Fusion's node editor to fix the roto by "
            "hand. Shapes have solid edges; the hair stays in the matte."))
        self.shapes.more.hide()
        self.cards = {"hint": self.hint, "garbage": self.garbage, "matte": self.matte, "shapes": self.shapes}
        for c in self.cards.values():
            f.addRow(c)

        self.out_edit = QLineEdit(self.s.get("rotomatte/out_dir", "") or "")
        self.out_edit.setPlaceholderText(tr("Default: with the clip's other outputs, in <clip>_roto_export"))
        self.out_edit.setAccessibleName(tr("Export folder"))
        self.out_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.out_edit.textChanged.connect(lambda t: self.s.set("rotomatte/out_dir", t.strip()))
        b = ui.IconButton("folder", tr("Choose export folder"))
        b.clicked.connect(self._browse_out)
        self.out_row = QWidget()
        row = QHBoxLayout(self.out_row)
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(4)
        row.addWidget(ui.label(tr("Folder:"), 60))
        row.addWidget(self.out_edit, 1)
        row.addWidget(b)
        f.addRow(self.out_row)

        for name, controls in ((OVER, (self.grow, self.soften, self.limit)), (GARBAGE, (self.margin, self.feather)),
                               (FINAL, self.sliders.values())):
            for w in controls:
                w.valueChanged.connect(partial(self._changed, name))
        self.screen.currentIndexChanged.connect(partial(self._changed, GARBAGE))
        for w in (self.edges, self.lines):
            w.currentIndexChanged.connect(partial(self._changed, ""))
        for w in (self.exp_alpha, self.exp_cutout, *(c.box for c in self.cards.values())):
            w.toggled.connect(partial(self._changed, ""))

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, tr("Export folder"), self.out_edit.text() or str(Path.home()))
        if d:
            self.out_edit.setText(d)

    # ================================================================ settings

    def _defaults(self) -> dict:
        """What a new clip starts with: the last values used, on this screen or on the two before it."""
        g = self.s.get
        yes = lambda k, d: g(k, d, typ=bool)  # noqa: E731
        return dict(hint=yes("roto/to_hint", True), garbage=yes("roto/garbage", False), matte=yes("roto/to_matte", False),
                    shapes=yes("roto/to_shapes", False), grow=float(g("roto/grow", 0)), soften=float(g("roto/soften", 4)),
                    limit=float(g("roto/limit", .5)), margin=float(g("roto/margin", 60)), feather=float(g("roto/feather", 30)),
                    screen="auto", edges=g("rotomatte/edges", "matanyone"), lines=0, fine={},
                    alpha=yes("rotomatte/exp_alpha", True), cutout=yes("rotomatte/exp_cutout", False))

    def _options(self) -> dict:
        return dict({k: c.box.isChecked() for k, c in self.cards.items()}, grow=self.grow.value() / 2,
                    soften=self.soften.value() / 2, limit=self.limit.value() / 100, margin=self.margin.value(),
                    feather=self.feather.value(), screen=self.screen.currentData(), edges=self.edges.currentData(),
                    lines=self.lines.currentData(), fine=self._fine(), alpha=self.exp_alpha.isChecked(),
                    cutout=self.exp_cutout.isChecked())

    def _fine(self) -> dict:
        """The final matte's adjustments, only those that differ from the default (as refine.py takes them)."""
        return {k: w.value() / w._scale for k, w in self.sliders.items() if w.value() != w.default}

    def _set_options(self, o: dict):
        self._quiet, was = True, self._quiet
        for k, c in self.cards.items():
            c.box.setChecked(bool(o[k]))
        for k, by in (("grow", 2), ("soften", 2), ("limit", 100), ("margin", 1), ("feather", 1)):
            getattr(self, k).setValue(o[k] * by)
        for w, k in ((self.screen, "screen"), (self.edges, "edges"), (self.lines, "lines")):
            w.setCurrentIndex(max(0, w.findData(o[k])))
        for k, w in self.sliders.items():
            w.setValue(o["fine"].get(k, DEFAULT[k]) * w._scale)
        self.exp_alpha.setChecked(o["alpha"])
        self.exp_cutout.setChecked(o["cutout"])
        self._quiet = was

    def _save_options(self):
        o = self._options()
        for k in ("grow", "soften", "limit", "margin", "feather", "garbage"):
            self.s.set(f"roto/{k}", o[k])
        for k in ("hint", "matte", "shapes"):
            self.s.set(f"roto/to_{k}", o[k])
        self.s.set("rotomatte/edges", o["edges"])
        self.s.set("rotomatte/exp_alpha", o["alpha"])
        self.s.set("rotomatte/exp_cutout", o["cutout"])

    def _state(self) -> dict:
        return {**super()._state(), "destinos": self._options(), "edges_lines": self._lines}

    def _load_state(self) -> dict:
        st = super()._load_state()
        o = self._defaults()
        if self.dir.name.endswith("_rotomatte"):
            o.update(hint=False, garbage=False, matte=True, shapes=False)
        elif st and "destinos" not in st:
            o.update(hint=True, matte=False, shapes=False)
        o["edges"] = self.edges_used or o["edges"]
        o.update({k: v for k, v in (st.get("destinos") or {}).items() if k in o})
        self._lines = st.get("edges_lines", o["lines"])
        self._set_options(o)
        self._base = self._state()
        self._show_works()
        return st

    def want_hint(self):
        """The Key screen asked for this clip's hint. Ticking it here is no change of the user's."""
        if not self.hint.box.isChecked() and self.dir:
            self._quiet, was = True, self._quiet
            self.hint.box.setChecked(True)
            self._quiet = was
            self._base = {**(self._base or {}), "destinos": self._options()}
            self._update_enabled()

    def _changed(self, name: str, *_):
        """A control moved. name: the picture that shows what it does."""
        if self._quiet:
            return
        self.apply_status.setText("")
        if self.nframes:
            self._save_timer.start()
        if name and self._ready() and self._shown() != name and not (name == OVER and self._shown() == HINT):
            self._show(name)
        self._live.start()
        self._update_enabled()

    # ================================================================ the clip's folder

    def _works(self, j: Job) -> dict[str, Path]:
        """The projects a clip has already."""
        return {n: d for n in FOLDERS if (d := RotoTab._roto_dir(self, j, n)).is_dir()}

    def _roto_dir(self, j: Job, folder: str = "") -> Path:
        """The project the user chose, else the newest one, else a new one."""
        there = self._works(j)

        def when(d: Path) -> float:
            f = d / "roto.json"
            return f.stat().st_mtime if f.is_file() else 0.0
        return there.get(self._work.get(j.source, "")) or max(there.values(), key=when, default=None) or super()._roto_dir(j)

    def _show_works(self):
        there = self._works(self.job)
        self.work_box.setVisible(len(there) > 1)
        self.work_combo.clear()
        for n, d in there.items():
            f, picks, date = d / "roto.json", 0, "—"
            try:
                picks = sum(len(p.get("points") or []) + bool(p.get("box")) + len(p.get("regions") or [])
                            for o in json.loads(f.read_text())["prompts"].values() for p in o.values())
                date = datetime.fromtimestamp(f.stat().st_mtime).strftime("%d/%m")
            except (OSError, ValueError, KeyError, AttributeError):
                pass
            self.work_combo.addItem(tr("{name}, {date} · folder {folder} · picks: {n}", name=tr(FOLDERS[n]), date=date, folder=n,
                                       n=picks), n)
        self.work_combo.setCurrentIndex(max(0, self.work_combo.findData(next((n for n, d in there.items() if d == self.dir), ""))))

    def _work_picked(self):
        if self.job is None or self.working():
            return
        self._save_state()
        self._work[self.job.source] = self.work_combo.currentData()
        self.worker.session_dir = None
        self.nframes = 0
        self.load_clip()

    def _mark(self, j: Job) -> str:
        roto = any((d / "matte").is_dir() or n == "_rotomatte" and (d / "masks").is_dir() for n, d in self._works(j).items())
        return ("  ✓ " + tr("hint") if getattr(j, "roto_dir", None) else "") + ("  ✓ " + tr("roto") if roto else "")

    # ================================================================ what the final matte needs

    def _kit(self) -> bool:
        return roto_env_python(self.s.engine_dir).exists()

    def _soft(self) -> str:
        """The model that will make the edges, "" for SAM's own. Edges that are there need no model."""
        pick = self.edges.currentData()
        there = pick == self.edges_used and (self.lines.currentData() == self._lines or pick != "matanyone")
        can = self._kit() and (matanyone_installed(self.s.engine_dir) if pick == "matanyone" else
                               pick == "videomama" and removal.installed(self.s.engine_dir, pick))
        return pick if pick in SOFT and (can or there) else ""

    def _python(self) -> Path:
        kit = self._kit() and (self.model_combo.currentData() == SAM3[0] or self.matte.box.isChecked() and bool(self._soft()))
        return roto_env_python(self.s.engine_dir) if kit else super()._python()

    def _wants_full(self) -> bool:
        return self.matte.box.isChecked()

    def _width(self) -> int:
        """Of the frames this work was made with."""
        return QImage(str(self.dir / "frames" / "000000.jpg")).width() if self.nframes else 0

    def _needs_full(self) -> bool:
        return self._wants_full() and self.nframes > 0 and self._width() < self.full[0]

    def _needs_edges(self) -> bool:
        soft = self._soft()
        return bool(self.matte.box.isChecked() and soft and (
            soft != self.edges_used or soft == "matanyone" and self.lines.currentData() != self._lines))

    def _alpha_dir(self) -> Path:
        return self.dir / ("matte" if self._soft() and self.edges_used in SOFT else "masks")

    def working(self) -> bool:
        return self._making or super().working()

    def _update_enabled(self):
        super()._update_enabled()
        kit, pick, soft = self._kit(), self.edges.currentData(), self._soft()
        item = self.model_combo.model().item(self.model_combo.findData(SAM3[0]))
        item.setEnabled(kit)
        item.setToolTip("" if kit else tr("needs the Roto kit"))
        self.license.set(pick)
        self.mama.refresh(pick == "videomama" and kit and not self.available())
        link = "  <a href='#' style='color:#8CC4FF'>" + tr("Open Settings") + "</a>"
        self.edges_lbl.setText(
            tr("Solid edges from SAM, no extra licence.") if pick == "sam" else "" if soft else
            html.escape(tr("{name} isn't installed (Settings → Roto models), so the edges come from SAM.", name=SOFT[pick])) + link)
        self.edges_lbl.setVisible(bool(self.edges_lbl.text()))
        for w in (self._lines_lbl, self.lines):
            w.setVisible(pick == "matanyone")
        licenses.warn(self.uses, soft if self.matte.box.isChecked() else None)
        self.out_row.setVisible(self.matte.box.isChecked() or self.shapes.box.isChecked())

    # ================================================================ the picture

    def _arrange(self):
        super()._arrange()
        self._edited = OVER if self._ready() else SELECTION
        self.show_combo.setCurrentIndex(self.show_combo.findData(self._edited))
        self._show_overlay()

    def _prompts_changed(self):
        self._edited = SELECTION  # what a click adds or takes away
        self.show_combo.setCurrentIndex(0)
        super()._prompts_changed()

    def _draw_again(self):
        if self.pages.currentIndex():
            self.pane.adjusted()
        else:
            self._show_overlay()

    def _show_overlay(self):
        """The selection, or what the hint or the garbage matte will be: clean.py draws them as roto_worker.py
        writes them."""
        if not self.nframes or self.pages.currentIndex():
            return
        name = self._edited if self._edited in (SELECTION, "Original") or self._ready() else SELECTION
        self.legend.setText({OVER: tr("Hint · live"), HINT: tr("Hint · live"), GARBAGE: tr("Garbage matte · live")}.get(
            name, tr("Selection")).upper())
        self.legend.setVisible(name != "Original")
        color, item = OBJ_COLORS[(int(self.obj) - 1) % len(OBJ_COLORS)], self.view.mask_item
        if name in (SELECTION, "Original"):
            path = self._mask_file() if name == SELECTION else None
            item.setOpacity(.55)
            self.view.set_mask(QImage(str(path)) if path else None, color)
            return
        f, job, out, o = self.frame, self.job, self._raw("shape"), self._options()
        waste = name == GARBAGE

        def drawn(m):
            if not m["ok"] or f != self.frame or job is not self.job or name != self._edited or not self._ready():
                return
            im = picture(out, m)
            item.setOpacity(.62 if name == OVER else 1)
            if name == OVER:
                self.view.set_mask(im, color)
            else:
                item.setPixmap(QPixmap.fromImage(im))
        self.masker.ask(self._python_cpu(), 0, dict(
            cmd="shape", view="garbage" if waste else "hint", mask=str(self.dir / "masks" / f"{f:06d}.png"),
            picture=str(self.dir / "frames" / f"{f:06d}.jpg"), width=self.full[0], limit=o["limit"], screen=o["screen"],
            grow=o["margin" if waste else "grow"], soften=o["feather" if waste else "soften"], out=str(out)), drawn)

    def _sources(self) -> list[Src]:
        src = self._source(self.job)
        return [Src(name, src, fine={"view": name}, tag=name) for name in self.SHOWS]

    def _draw(self, slot: int, src: Src, frame: int, _before: bool, _quick: bool, answer):
        if self._left(slot, src):
            return
        if not self._ready():
            answer(None, tr("Track the clip first. If you changed the selection, press Track again."))
            return
        final = src.label == FINAL
        if final:
            src.tag = N_("Final matte · earlier") if self._needs_full() or self._needs_edges() else N_("Final matte")
        where, out = str(self._alpha_dir() if final else self.dir / "masks"), self._raw(f"matte{slot}")
        self.painter.ask(self._python_cpu(), slot, dict(
            cmd="frame", view="alpha", alpha=where, fg=where, frame=frame, settings=self._fine() if final else {}, out=str(out)),
            lambda m: answer(picture(out, m), "") if m["ok"] else
            answer(None, tr("This frame could not be put together. Details are in the log.")))

    # ================================================================ the one button

    def _wanted(self) -> list[str]:
        return [k for k, c in self.cards.items() if c.box.isChecked()]

    def _refresh(self):
        has, want, (objs, fixed) = self.nframes > 0, self._wanted(), self._summaries()
        self.scrub.show_on([], fixed if has else [])
        px = lambda w: w._name + " " + re.sub(r"[.,]0(?= )", "", w.text())  # noqa: E731
        moved = [px(w) for w in (self.grow, self.soften, self.limit) if w.value() != w.default]
        self.hint.sum.setText(" · ".join(moved) or tr("Default"))
        self.garbage.sum.setText(px(self.margin))
        self.matte.sum.setText(tr("needs the Roto kit") if self.edges.currentData() != "sam" and not self._soft() else
                               tr("Adjusted") if self._fine() else "")
        self.steps[3].set_summary(", ".join(tr(DEST[k]) for k in want))
        what = tr("{a} and {b}", a=tr(DEST[want[0]]), b=tr(DEST[want[1]])) if len(want) == 2 else tr(DEST[want[0]]) if want else ""
        text, action, kind, say = tr("Track clip"), self.track if objs else None, "", ""
        if not has:
            action = None
        elif not objs and not self.tracked:
            kind, say = "eye", tr(self.EMPTY_TEXT)
        elif not self.tracked:
            pass
        elif not want or want == ["matte"] and not (self.exp_alpha.isChecked() or self.exp_cutout.isChecked()):
            action, text = None, tr("Apply")
            say = tr("Choose at least one destination.") if not want else tr("Select at least one item to export.")
        elif self.stale or self._needs_full() or "shapes" in want and not next((self.dir / "objects").glob("*/*.png"), None):
            action, kind = self.deliver if objs else None, "warn"
            text = tr("Track again and make the {n} destinations", n=len(want)) if len(want) > 2 else \
                tr("Track again and make: {what}", what=what)
            say = tr("<b>Has to be tracked again:</b> the final matte uses the frames in full resolution, and this work was "
                     "done at {n} px. The selection is kept.", n=self._width()) if self._needs_full() else \
                tr("<b>Has to be tracked again:</b> the selection changed after tracking.") if self.stale else \
                tr("<b>Has to be tracked again:</b> the shapes need the mask of each object.")
        else:
            action, kind = self.deliver, "ok"
            text = tr("Apply to the {n} destinations", n=len(want)) if len(want) > 2 else tr("Apply: {what}", what=what)
            say = tr("Tracked once. Every destination comes from the same selection, and the viewer follows the adjustments.")
        if self.available():
            action = None
        self._say(text, "check" if kind == "ok" else "play", action, kind, say)

    # ================================================================ making it

    def track(self, then=None):
        if not self._needs_full() or not self._clean_prompts():
            super().track(then)
            return
        self._making = True
        self._full_frames(lambda: super(MaskTab, self).track(then or self._chain_ended))

    def _full_frames(self, then):
        """This work was done on smaller frames: they are made again as large as the clip, and the picks move along."""
        was = self._width()
        self.log.line(tr("Making the frames again at full resolution. The selection is kept."))

        def ready():
            self._scale_prompts(self.full[0] / was)
            for f in (self.dir / "live").glob("*.png"):
                f.unlink()
            self.stale = True
            self._save_state()
            self.goto(self.frame, force=True)
            self.view.fit()
            then()
        self._read_frames(True, ready)
        self.apply_status.setText(tr("Reading the frames of the clip…"))
        self._update_enabled()

    def _not_extracted(self):
        self._chain_ended()

    def _chain_ended(self):
        self._making = False
        self._update_enabled()

    def _stop_work(self):
        if self._extract is not None:
            self._stopped_by_user = True
            self._extract.kill()
        else:
            super()._stop_work()

    def deliver(self):
        """Everything that is ticked, one after the other; what is there already isn't made again."""
        if not self.full[0]:
            QMessageBox.warning(self, tr(self.name), tr("This file could not be read: {path}. Check that it still exists.",
                                                        path=self._source(self.job)))
            return
        want, again = self._wanted(), self._needs_full() or not self._ready()
        if "shapes" in want and not next((self.dir / "objects").glob("*/*.png"), None):
            again = True
        images = "matte" in want and (self.exp_alpha.isChecked() or self.exp_cutout.isChecked())
        self._save_state()
        self._making, self._stopped_by_user, self._made = True, False, {}
        steps = [*([self.track] if again else []), *([self._make_edges] if self._needs_edges() or again and images and self._soft() else []),
                 *([self._make_hint] if "hint" in want else []), *([self._make_garbage] if "garbage" in want else []),
                 *([self._make_images] if images else []), *([self._make_shapes] if "shapes" in want else []), self._delivered]

        def go():
            step = steps.pop(0)
            step(*([go] if steps else []))
        go()
        self._update_enabled()

    def _run(self, doing: str, failed: str, then, **cmd):
        """One command of the worker, as a step of the chain."""
        if not self._ensure_worker():
            self._chain_ended()
            return
        self.apply_status.setText(doing)
        self.prog.setRange(0, self.nframes)
        self.prog.setValue(0)

        def done(r):
            if r.get("ok"):
                then(r)
                return
            self.apply_status.setText(tr("Stopped.") if self._stopped_by_user else failed)  # why is in the log
            self._chain_ended()
        self.worker.send(done, **cmd)
        self._update_enabled()

    def _make_edges(self, then):
        soft, lines = self._soft(), self.lines.currentData()
        self.edges_used = ""  # the folder is emptied first
        how = {"cmd": "matte", "lines": lines or None, "anchor": min(int(f) for o in self._clean_prompts().values() for f in o)} \
            if soft == "matanyone" else {"cmd": "videomama", "code_dir": str(removal.removal_dir(self.s.engine_dir))}

        def done(_r):
            self.edges_used, self._lines = soft, lines
            self._save_state()
            self.refresh_clips()
            then()
        self._run(tr("Soft edges with {model} (hair, motion blur)…", model=SOFT[soft]),
                  tr("The soft edges were not made. Details are in the log."), done, frames_dir=str(self.dir / "frames"),
                  masks_dir=str(self.dir / "masks"), out_dir=str(self.dir / "matte"), **how)

    def _make_hint(self, then):
        def done(r):
            self._made["hint"] = Path(r["out"])
            then()
        o = self._options()
        self._run(tr("Writing hint…"), tr("The hint was not saved. Check the free disk space next to the clip, then try again. "
                                          "Details are in the log."), done, cmd="export_hint", masks_dir=str(self.dir / "masks"),
                  size=list(self.full), out_dir=str(self.dir / "hint"), grow=o["grow"], soften=o["soften"], limit=o["limit"])

    def _make_garbage(self, then):
        j, o = self.job, self._options()

        def done(r):
            self._made.update(garbage=Path(r["out"]), screen=r.get("screen"))
            then()
        self._run(tr("Writing garbage-matted clip (full resolution)…"),
                  tr("The garbage-matted clip was not saved. Check the free disk space, then try again. Details are in the log."),
                  done, cmd="garbage", masks_dir=str(self.dir / "masks"), src=str(self._source(j)), kind=j.kind,
                  out=str(self.dir / (f"{j.work_name}.mov" if j.kind == "video" else j.work_name)), margin=o["margin"],
                  feather=o["feather"], limit=o["limit"], screen=o["screen"], fps=24, linear=False)

    def _out(self) -> Path:
        text = self.out_edit.text().strip()
        return Path(text) if text else self._save_dir() / f"{self.job.work_name}_roto_export"

    def _make_images(self, then):
        def done(r):
            self._made["frames"] = r.get("frames")
            then()
        self._run(tr("Writing EXRs at full resolution…"), tr("The export did not finish. Details are in the log."), done,
                  cmd="export_matte", alpha_dir=str(self._alpha_dir()), src=str(self._source(self.job)), kind=self.job.kind,
                  out_dir=str(self._out()), name=self.job.work_name, alpha=self.exp_alpha.isChecked(),
                  cutout=self.exp_cutout.isChecked(), settings=self._fine())

    def _make_shapes(self, then):
        def done(r):
            self._made["keyframes"] = r.get("keyframes")
            then()
        self._run(tr("Writing shapes for Fusion…"), tr("The shapes were not saved. Details are in the log."), done, cmd="shapes",
                  objects_dir=str(self.dir / "objects"), size=list(self.full), out=str(self._out() / f"{self.job.work_name}_shapes.setting"))

    def _delivered(self):
        """Tells the queue about the hint and the garbage-matted clip, and the user about all of it."""
        j, m, said = self.job, self._made, []
        if "hint" in m:
            j.hint_mode, j.hint_path = "video", m["hint"]
        if "garbage" in m:
            j.original_input = getattr(j, "original_input", None) or self._source(j)
            j.input = m["garbage"]
        elif "hint" in m and getattr(j, "original_input", None):
            j.input, j.original_input = j.original_input, None
        if "hint" in m or "garbage" in m:
            screen = m.get("screen")
            values = dict(name=j.name, screen=tr(SCREEN_TEXT[screen]) if screen in SCREEN_TEXT else screen)
            said.append(tr("✓ {name}: hint saved. Open the Key screen and press Key all clips.", name=j.name) if "garbage" not in m else
                        tr("✓ {name}: garbage-matted clip saved ({screen} screen). Open the Key screen and press Key all clips.",
                           **values) if "hint" not in m else
                        tr("✓ {name}: hint and garbage-matted clip saved ({screen} screen). Open the Key screen and "
                           "press Key all clips.", **values))
        if "frames" in m or "keyframes" in m:
            values = dict(name=j.name, folder=self._out(), frames=m.get("frames"), keyframes=m.get("keyframes"))
            said.append(tr("✓ {name}: export finished in {folder}. Frames: {frames}.", **values) if "keyframes" not in m else
                        tr("✓ {name}: export finished in {folder}. Shape keyframes: {keyframes}.", **values) if "frames" not in m else
                        tr("✓ {name}: export finished in {folder}. Frames: {frames}. Shape keyframes: {keyframes}.", **values))
        self.apply_status.setText("\n".join(said))
        for text in said:
            self.log.line(text)
        self._chain_ended()
        if "hint" in m or "garbage" in m:
            j.roto_dir = self.dir
            j.note = N_("from the Mask screen")
            j.status = "queued" if j.status == "done" else j.status
            self._handed = True
            self.applied.emit(j)
        if "frames" in m or "keyframes" in m:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._out())))
        self.refresh_clips()
