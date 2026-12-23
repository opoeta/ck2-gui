"""The window that asks which part of a camera RAW to convert, and in which size and colour, before the hour it
can take. Its pictures come from `ck2-raw frame` on the CPU: a key that is running keeps the graphics card."""
from __future__ import annotations

import html
import json
from pathlib import Path

from PySide6.QtCore import QLocale, QObject, QProcess, QRectF, QTemporaryDir, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
    QWidget,
)

from . import i18n, raw, ui
from .i18n import N_, tr
from .ui import C

CELLS = 12
SIZE_TEXT = {1: N_("Full"), 2: N_("Half"), 4: N_("Quarter"), 8: N_("Eighth")}


def number(v: float, decimals: int = 0) -> str:
    loc = QLocale(i18n.current)
    loc.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
    return loc.toString(float(v), "f", decimals)


class Reader(QObject):
    """ck2-raw in the background: what a clip is, and pictures of its frames. The window never waits for it."""
    AT_ONCE = 2
    pictured = Signal(int)  # a frame was read (or can't be)

    def __init__(self, clip: Path, parent=None):
        super().__init__(parent)
        self.clip, self.scale = clip, 8
        self.images: dict[int, QImage] = {}  # null: this frame can't be read
        self._todo: list[int] = []
        self._procs: dict[QProcess, int] = {}
        self._tmp = QTemporaryDir()

    def _start(self, args: list[str], n: int, done):
        p = QProcess(self)
        self._procs[p] = n
        p.finished.connect(lambda code, _s: done(p, code))
        p.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and done(p, -1))
        p.start(raw.reader(self.clip), args)

    def info(self, cb):
        """cb(what `ck2-raw info` says, "") or cb(None, the error)."""
        def done(p, code):
            if self._procs.pop(p, None) is None:
                return
            out = bytes(p.readAllStandardOutput() + p.readAllStandardError()).decode("utf-8", "replace")
            p.deleteLater()
            try:
                cb(json.loads(out) if code == 0 else None, "" if code == 0 else out.strip().removeprefix("[error] "))
            except ValueError:
                cb(None, out.strip())
        self._start(["info", str(self.clip)], -1, done)

    def want(self, frames: list[int]):
        """These pictures, in this order. What was asked for before and hasn't started is forgotten."""
        self._todo = [n for n in dict.fromkeys(frames) if n not in self.images and n not in self._procs.values()]
        self._next()

    def _next(self):
        while self._todo and len(self._procs) < self.AT_ONCE:
            n = self._todo.pop(0)
            out = self._tmp.filePath(f"{n}.png")
            self._start(["frame", str(self.clip), str(n), out, "--scale", str(self.scale), "--cpu", "--overwrite"],
                        n, self._framed)

    def _framed(self, p: QProcess, code: int):
        n = self._procs.pop(p, None)
        if n is None:
            return
        p.deleteLater()
        out = Path(self._tmp.filePath(f"{n}.png"))
        self.images[n] = QImage(str(out)) if code == 0 else QImage()
        out.unlink(missing_ok=True)
        self._next()
        self.pictured.emit(n)

    def stop(self):
        self._todo = []
        procs, self._procs = self._procs, {}
        for p in procs:
            p.kill()
        for p in procs:
            p.waitForFinished(1500)


class Strip(QWidget):
    """Thumbnails over the clip (or over the stretch it is zoomed to) with a handle at each end of the part.
    The mouse's way to choose; the number fields do the same from the keyboard."""
    changed = Signal(int, int)  # first, last, while a handle is dragged
    released = Signal()
    zoomed = Signal()
    PAD, H, GRIP = 10, 42, 8

    def __init__(self, total: int, images: dict[int, QImage], parent=None):
        super().__init__(parent)
        self.total, self.images = total, images
        self.view = (0, total)  # first frame, one after the last
        self.span = (0, total - 1)
        self._grab, self._off = None, 0.0
        self.setFixedHeight(self.H + 24)
        self.setMouseTracking(True)

    def cells(self) -> list[int]:
        a, b = self.view
        k = min(CELLS, b - a)
        return [a + round(i * (b - a - 1) / max(1, k - 1)) for i in range(k)]

    def zoom(self, at: int | None):
        """Closer in around a frame; None: the whole clip."""
        a, b = self.view
        n = self.total if at is None else max(min(CELLS, self.total), (b - a) // 4)
        a = 0 if at is None else min(max(0, at - n // 2), self.total - n)
        self.view = (a, a + n)
        self.update()
        self.zoomed.emit()

    def _x(self, frame: float) -> float:
        a, b = self.view
        return self.PAD + (frame - a) / (b - a) * (self.width() - 2 * self.PAD)

    def _at(self, x: float) -> float:
        a, b = self.view
        return a + (x - self.PAD) / (self.width() - 2 * self.PAD) * (b - a)

    def _handle(self, x: float) -> int | None:
        """0: the start's, 1: the end's. Each one lies outside the part, so even around one frame both can be taken."""
        d = [abs(x - self._x(self.span[0]) + self.GRIP / 2), abs(x - self._x(self.span[1] + 1) - self.GRIP / 2)]
        i = d.index(min(d))
        return i if d[i] <= 12 else None

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            x = e.position().x()
            self._grab = self._handle(x)
            if self._grab is not None:  # the edge keeps its distance to the mouse: taking a handle moves nothing
                self._off = x - self._x(self.span[0] if self._grab == 0 else self.span[1] + 1)

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._grab is None:
            self.setCursor(Qt.CursorShape.ArrowCursor if self._handle(x) is None else Qt.CursorShape.SizeHorCursor)
            return
        first, last = self.span
        n = round(self._at(x - self._off))
        if self._grab == 0:
            first = min(max(0, n), last)
        else:
            last = max(min(self.total - 1, n - 1), first)
        if (first, last) != self.span:
            self.changed.emit(first, last)

    def mouseReleaseEvent(self, e):
        if self._grab is not None:
            self._grab = None
            self.released.emit()

    def mouseDoubleClickEvent(self, e):
        self._grab = None
        if self.view[1] - self.view[0] > CELLS:
            self.zoom(int(self._at(e.position().x())))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        first, last = self.span
        x0, x1 = self._x(first), self._x(last + 1)
        cells, top = self.cells(), 3
        w = (self.width() - 2 * self.PAD) / len(cells)
        for i, n in enumerate(cells):
            r = QRectF(self.PAD + i * w, top, w - 1, self.H)
            p.fillRect(r, QColor("#000000"))
            im = self.images.get(n)
            if im is not None and not im.isNull():
                s = max(r.width() / im.width(), r.height() / im.height())
                iw, ih = r.width() / s, r.height() / s
                p.drawImage(r, im, QRectF((im.width() - iw) / 2, (im.height() - ih) / 2, iw, ih))
        left, right = self.PAD, self.width() - self.PAD
        dim = QColor(22, 23, 26, 173)
        if x0 > left:
            p.fillRect(QRectF(left, top, min(x0, right) - left, self.H), dim)
        if x1 < right:
            p.fillRect(QRectF(max(x1, left), top, right - max(x1, left), self.H), dim)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if x1 > left and x0 < right:
            a, b = max(x0, left), min(x1, right)
            p.setPen(QPen(QColor(C["acc"]), 2))
            p.drawLine(a, top - 1, b, top - 1)
            p.drawLine(a, top + self.H + 1, b, top + self.H + 1)
            for x, side in ((x0, x0 - self.GRIP), (x1, x1)):
                if left - 1 <= x <= right + 1:
                    p.drawLine(x, top - 1, x, top + self.H + 1)
                    p.setBrush(QColor(C["acc"]))
                    p.drawRoundedRect(QRectF(side, top + self.H / 2 - 13, self.GRIP, 26), 2, 2)
        p.setFont(ui.mono(11))
        fm, taken = p.fontMetrics(), []
        a, b = self.view
        for n, x, col in ((first, x0, "t1"), (last, x1, "t1"), (a, left, "t2"), (b - 1, right, "t2")):
            tw = fm.horizontalAdvance(str(n))
            tx = min(max(x - tw / 2, left), right - tw)
            if a <= n < b and all(tx + tw + 6 < t or tx > u + 6 for t, u in taken):
                taken.append((tx, tx + tw))
                p.setPen(QColor(C[col]))
                p.drawText(QRectF(tx, top + self.H + 5, tw + 2, 15), Qt.AlignmentFlag.AlignVCenter, str(n))


class RawDialog(QDialog):
    """choice: (scale, linear, (first, last) or None for the whole clip), as raw.job takes them."""

    def __init__(self, reader: Reader, info: dict, scale: int = 0, linear: bool = False,
                 span: tuple[int, int] | None = None, others: int = 0, parent=None):
        super().__init__(parent)
        self.reader, self.info, self.total = reader, info, info["frames"]
        reader.setParent(self)
        # wide enough for the two pictures on a 200 % screen; the smallest that is, because it reads fastest
        reader.scale = next((s["scale"] for s in reversed(info["sizes"]) if s["width"] >= 464), info["sizes"][0]["scale"])
        self._auto = raw.auto_scale(info)
        self._part = None  # the last part that wasn't the whole clip, for the check box
        clip = reader.clip
        self.setWindowTitle(tr("Convert camera RAW · choose the part"))
        self.setModal(True)
        self.setFixedWidth(900)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        facts = [info.get("camera", ""), f"{info['width']} × {info['height']}",
                 tr("{n} fps", n=number(raw.rate(info), 3).rstrip("0").rstrip(".,")),
                 tr("1 frame") if self.total == 1 else tr("{n} frames", n=self.total),
                 tr("starts at {timecode}", timecode=raw.timecode(info, 0))]
        top = QHBoxLayout()
        name = QLabel(f"<b>{html.escape(clip.name)}</b> · " + html.escape(" · ".join(x for x in facts if x)))
        name.setTextFormat(Qt.TextFormat.RichText)
        name.setWordWrap(True)
        top.addWidget(name, 1)
        self.whole_view = QPushButton(tr("Show the whole clip"))
        self.whole_view.setObjectName("quiet")
        self.whole_view.setAutoDefault(False)
        keep = self.whole_view.sizePolicy()
        keep.setRetainSizeWhenHidden(True)  # else the window has no room for the rows below when it appears
        self.whole_view.setSizePolicy(keep)
        self.whole_view.hide()
        top.addWidget(self.whole_view)
        lay.addLayout(top)
        missing = raw.missing_part(clip)
        if missing:
            box = QFrame()
            box.setObjectName("banner")
            bl = QHBoxLayout(box)
            bl.setContentsMargins(10, 7, 10, 7)
            pic = QLabel()
            pic.setPixmap(ui.pixmap("warn", "#F2D58A", 48))
            pic.setScaledContents(True)
            pic.setFixedSize(16, 16)
            bl.addWidget(pic, 0, Qt.AlignmentFlag.AlignTop)
            text = QLabel(raw.missing_text(clip, missing))
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setWordWrap(True)
            bl.addWidget(text, 1)
            lay.addWidget(box)

        self.strip = Strip(self.total, reader.images)
        lay.addWidget(self.strip)

        mid = QHBoxLayout()
        mid.setSpacing(16)
        self.pics, self.captions = [], []
        for _ in range(2):
            col = QVBoxLayout()
            col.setSpacing(6)
            pic, cap = QLabel(), QLabel()
            pic.setFixedSize(232, 131)
            pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pic.setWordWrap(True)
            pic.setStyleSheet(f"background:#000000; color:{C['t2']};")
            cap.setTextFormat(Qt.TextFormat.RichText)
            col.addWidget(pic)
            col.addWidget(cap)
            col.addStretch()
            self.pics.append(pic)
            self.captions.append(cap)
            mid.addLayout(col)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.nums, self.tcs = [], []
        for i, text in enumerate((tr("Start:"), tr("End:"))):
            n, tc = QSpinBox(), QLineEdit()
            n.setRange(0, self.total - 1)
            n.setKeyboardTracking(False)
            tc.setFont(ui.mono())
            n.setFixedHeight(24)  # as the fields next to it and below
            grid.addWidget(ui.label(text), i, 0)
            grid.addWidget(n, i, 1)
            grid.addWidget(tc, i, 2)
            plain = ui.label(text).text()
            n.setAccessibleName(plain + " " + tr("(frame)"))
            tc.setAccessibleName(plain + " " + tr("(timecode)"))
            n.valueChanged.connect(lambda v, i=i: self._typed(i, v))
            tc.editingFinished.connect(lambda i=i: self._typed(i, raw.frame_at(self.info, self.tcs[i].text())))
            self.nums.append(n)
            self.tcs.append(tc)
        self.size_combo = ui.Combo()
        for s in info["sizes"]:
            self.size_combo.addItem(f"{tr(SIZE_TEXT[s['scale']])} · {s['width']} × {s['height']}", s["scale"])
        self.size_combo.setCurrentIndex(max(0, self.size_combo.findData(scale or self._auto)))
        self.color_combo = ui.Combo()
        self.color_combo.addItem(tr("Rec.709 movie"), False)
        self.color_combo.addItem(tr("Scene-linear EXR frames"), True)
        self.color_combo.setCurrentIndex(int(linear))
        for r, (text, w) in enumerate(((tr("Resolution:"), self.size_combo), (tr("Color:"), self.color_combo)), 2):
            grid.addWidget(ui.label(text), r, 0)
            grid.addWidget(w, r, 1, 1, 2)
            w.setAccessibleName(ui.label(text).text())
            w.currentIndexChanged.connect(self._say)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.addWidget(ui.muted(tr("Drag the blue handles or type. The pictures come from the clip itself and appear "
                                   "one by one. Double-click one to zoom the strip in there."), note=True), 4, 0, 1, 3)
        grid.setRowStretch(5, 1)
        mid.insertLayout(1, grid, 1)
        lay.addLayout(mid)

        lay.addWidget(ui.line())
        self.rest = QCheckBox(tr("Convert the other RAW clips whole, with this size and color ({n})", n=others))
        self.rest.setVisible(others > 0)
        lay.addWidget(self.rest)
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.whole = QCheckBox(tr("Whole clip"))
        self.whole.setEnabled(self.total > 1)
        self.sum = QLabel()
        self.sum.setObjectName("muted")
        cancel = QPushButton(tr("Cancel"))
        cancel.setAutoDefault(False)
        self.go = QPushButton()
        self.go.setObjectName("primary")
        self.go.setIcon(ui.icon("check", C["onacc"], on=C["onacc"]))
        self.go.setDefault(True)
        foot.addWidget(self.whole)
        foot.addWidget(self.sum, 1)
        foot.addWidget(cancel)
        foot.addWidget(self.go)
        lay.addLayout(foot)

        cancel.clicked.connect(self.reject)
        self.go.clicked.connect(self.accept)
        self.whole.clicked.connect(self._whole)
        self.whole_view.clicked.connect(lambda: self.strip.zoom(None))
        self.strip.changed.connect(self._set)
        self.strip.released.connect(self._read)
        self.strip.zoomed.connect(self._zoomed)
        reader.pictured.connect(self._pictured)
        self.finished.connect(lambda _: reader.stop())
        first, last = span or (0, self.total - 1)
        self._set(min(first, self.total - 1), min(max(first, last), self.total - 1))
        self._read()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(self.focusWidget(), (QSpinBox, QLineEdit)):
            return  # Enter ends the typing, it doesn't start the conversion
        super().keyPressEvent(e)

    @property
    def span(self) -> tuple[int, int] | None:
        return None if self.strip.span == (0, self.total - 1) else self.strip.span

    @property
    def choice(self) -> tuple[int, bool, tuple[int, int] | None]:
        scale, linear = self.size_combo.currentData(), self.color_combo.currentData()
        if scale == self._auto and not raw.job(self.reader.clip, scale, linear, self.span).input.exists():
            scale = 0  # the same size has one name, so that it isn't made twice
        return scale, linear, self.span

    def _set(self, first: int, last: int):
        """The part, everywhere it shows. The large pictures follow when it stands still (_read)."""
        self.strip.span = (first, last)
        self._part = self.span or self._part
        self.strip.update()
        for i, (n, text) in enumerate(((first, tr("Start:")), (last, tr("End:")))):
            self.nums[i].blockSignals(True)
            self.nums[i].setValue(n)
            self.nums[i].blockSignals(False)
            tc = raw.timecode(self.info, n)
            self.tcs[i].setText(tc)
            self.captions[i].setText(f"<b>{ui.label(text).text()}</b> · " + tr("frame {n}", n=n) + f" · {tc}")
        self.whole.setChecked(self.span is None)
        self._say()

    def _say(self, *_):
        first, last = self.strip.span
        n = last - first + 1
        self.sum.setText(tr("Converts <b>{n} of {total} frames</b> ({percent} %) · {s} s", n=n, total=self.total,
                            percent=round(100 * n / self.total) or 1, s=number(n / raw.rate(self.info), 1)))
        scale, linear, span = self.choice
        self.go.setText(tr("Add to the queue") if raw.job(self.reader.clip, scale, linear, span).input.exists() else
                        tr("Convert the whole clip") if span is None else tr("Convert this part"))

    def _typed(self, i: int, n: int | None):
        first, last = self.strip.span
        if n is None or n == (first, last)[i]:
            self._set(first, last)  # what was typed isn't a timecode, or changes nothing: the old one again
            return
        self._set(*((n, max(n, last)) if i == 0 else (min(first, n), n)))
        self._read()

    def _whole(self, on: bool):
        n = self.total
        self._set(*((0, n - 1) if on else self._part or (n // 3, max(n // 3, 2 * n // 3 - 1))))
        self._read()

    def _read(self):
        for i in (0, 1):
            self._show_picture(i)
        self.reader.want([*self.strip.span, *self.strip.cells()])

    def _zoomed(self):
        self.whole_view.setVisible(self.strip.view != (0, self.total))
        self._read()

    def _pictured(self, n: int):
        self.strip.update()
        for i in (0, 1):
            if self.strip.span[i] == n:
                self._show_picture(i)

    def _show_picture(self, i: int):
        im, pic = self.reader.images.get(self.strip.span[i]), self.pics[i]
        if im is None:
            pic.setText(tr("Reading…"))
        elif im.isNull():
            pic.setText(tr("This frame could not be read."))
        else:
            dpr = self.devicePixelRatioF()
            pm = QPixmap.fromImage(im).scaled(pic.size() * dpr, Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            pic.setPixmap(pm)
