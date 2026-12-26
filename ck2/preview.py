"""The viewer of the Key screen: one frame or a comparison (curtain, side by side) over a chosen background,
transport and a strip of frames. ffmpeg and ffprobe run as QProcess, so the window never waits for them."""
from __future__ import annotations

import json
import os
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPointF, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QColorDialog, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget,
    QVBoxLayout, QWidget,
)

from . import raw, ui
from .i18n import N_, tr
from .jobs import FRAME_EXT, LINEAR_TO_SRGB
from .ui import C

STRIP = 24  # frames in the strip
MODES = ("single", "wipe", "side", "three")
ZOOMS = (0, 0.25, 0.5, 1, 2, 4)  # 0 = fit


@dataclass
class Check:
    """A frame worth a look: why, and where in the picture (x, y, width, height as parts of it)."""
    frame: int
    text: str
    box: list[float] | None = None
    seen: bool = False


VIEWS = {"input": N_("Original"), "hint": N_("Hint"), "alpha": N_("Alpha"), "fg": N_("Foreground"), "cutout": N_("Cutout")}
PLAIN = {"Adjusted: Cutout": N_("Cutout"), "Adjusted: Alpha": N_("Alpha")}  # while the fine adjust changes nothing


@dataclass
class Src:
    label: str             # N_ text of the "Show" list
    path: Path
    linear: bool = False   # scene-linear EXR: shown through the sRGB curve
    cutout: bool = False   # RGBA with straight alpha, from every engine; a comparison shows it first
    at: tuple[int, ...] | None = None  # a test result: these frames of the clip, one after the other
    fine: dict | None = None  # drawn by refine.py with the clip's fine adjust: what it needs to know of the files
    done: Path | None = None  # the adjusted file, if it has the settings of now
    kind: str = ""         # the button that shows it, on a screen with buttons for that (VIEWS)
    first: int = 0         # its frame 0 is this frame of the clip
    parts: list = field(default_factory=list)  # several ranges were keyed: its frames that aren't the black between them
    tag: str = ""          # text on the picture, for a screen that isn't about an engine: it is compared with the clip


@dataclass
class Info:
    n: int = 1
    fps: float = 0.0
    w: int = 0
    h: int = 0
    frames: list[Path] | None = None  # image sequence


def _frames(d: Path) -> list[Path]:
    try:
        return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in FRAME_EXT)
    except OSError:
        return []


def is_still(p: Path) -> bool:
    return p.suffix.lower() in FRAME_EXT and p.is_file()


def curve(linear: bool, info: Info) -> list[str]:
    """The ffmpeg filter, if any, that makes the frames fit for the screen."""
    return [LINEAR_TO_SRGB] if linear and info.frames and info.frames[0].suffix.lower() == ".exr" else []


def frame_args(path: Path, info: Info, i: int) -> list[str] | None:
    """ffmpeg input arguments that read frame i. None: the source has no such frame."""
    if info.frames is not None:
        if not 0 <= i < len(info.frames):
            return None
        return ["-i", str(info.frames[i])]
    if is_still(path):
        return ["-i", str(path)]
    if i < 0 or (info.n and i >= info.n):
        return None
    # -ss gives the first frame at or after that time: aim a little before frame i
    return ["-ss", f"{max(0.0, (i - 0.4) / info.fps):.4f}" if info.fps else "0", "-i", str(path)]


def _rate(r) -> float:
    try:
        n, d = str(r).split("/")
        return float(n) / float(d) if float(d) else 0.0
    except ValueError:
        return 0.0


def parse_probe(out: bytes) -> Info | None:
    """ffprobe's JSON -> Info. Without a frame count in the file, duration x frame rate."""
    try:
        d = json.loads(out or b"{}")
        s = d["streams"][0]
        fps = _rate(s.get("avg_frame_rate")) or _rate(s.get("r_frame_rate"))
        n = s.get("nb_frames")
        if not str(n).isdigit():
            dur = float(s.get("duration") or d.get("format", {}).get("duration") or 0)
            n = round(dur * fps)
        return Info(max(1, int(n)), fps, int(s["width"]), int(s["height"]))
    except (ValueError, KeyError, IndexError, TypeError):
        return None


class Media(QObject):
    """What a clip is (frames, rate, size) and small pictures of it. A few processes at a time, the newest
    request first; answers are kept, the pictures up to a limit."""
    KEEP = 512
    AT_ONCE = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._infos: dict[tuple, Info | None] = {}
        self._thumbs: OrderedDict[tuple, QImage] = OrderedDict()
        self._todo: list[tuple] = []
        self._wait: dict[tuple, list] = {}
        self._procs: set[QProcess] = set()

    @staticmethod
    def _stamp(path: Path) -> tuple:
        try:
            return str(path), path.stat().st_mtime_ns
        except OSError:
            return str(path), 0

    def info(self, path: Path, cb):
        """cb(Info or None): at once for folders, still images and what is known; else after ffprobe."""
        key = ("i", *self._stamp(path))
        if key in self._infos:
            cb(self._infos[key])
        elif path.is_dir():
            fr = _frames(path)
            self._infos[key] = Info(n=len(fr), frames=fr)
            cb(self._infos[key])
        elif is_still(path):
            self._infos[key] = Info()
            cb(self._infos[key])
        else:
            self._ask(key, cb, "ffprobe", [
                "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration:format=duration",
                "-of", "json", str(path)], self._got_info)

    def thumb(self, path: Path, linear: bool, i: int, h: int, cb):
        """cb(QImage) with frame i, h pixels high. Nothing is called if the frame can't be read."""
        key = ("t", *self._stamp(path), i, h, linear)
        if key in self._thumbs:
            self._thumbs.move_to_end(key)
            cb(self._thumbs[key])
            return

        def known(inf):
            args = frame_args(path, inf, i) if inf else None
            if args:
                self._ask(key, cb, "ffmpeg", ["-v", "error", *args, "-frames:v", "1", "-vf",
                                              ",".join([*curve(linear, inf), f"scale=-2:{h}"]),
                                              "-f", "image2pipe", "-c:v", "png", "-"], self._got_thumb)
        self.info(path, known)

    def _ask(self, key, cb, program, args, parse):
        if key in self._wait:
            self._wait[key].append(cb)
            return
        self._wait[key] = [cb]
        self._todo.append((key, program, args, parse))
        if len(self._todo) > 300:  # scrolled past long ago
            self._wait.pop(self._todo.pop(0)[0], None)
        self._next()

    def _next(self):
        while self._todo and len(self._procs) < self.AT_ONCE:
            key, program, args, parse = self._todo.pop()
            p = QProcess(self)
            self._procs.add(p)
            p.finished.connect(lambda code, _s, p=p, a=(key, parse): self._done(p, *a, code))
            p.errorOccurred.connect(lambda e, p=p, a=(key, parse): e == QProcess.ProcessError.FailedToStart
                                    and self._done(p, *a, -1))
            QTimer.singleShot(20000, p, p.kill)  # a file that hangs ffprobe
            p.start(program, args)

    def _done(self, p, key, parse, code):
        if p not in self._procs:
            return
        self._procs.discard(p)
        value = parse(key, bytes(p.readAllStandardOutput()) if code == 0 else b"")
        p.deleteLater()
        for cb in self._wait.pop(key, []):
            if value is not None or key[0] == "i":
                cb(value)
        self._next()

    def _got_info(self, key, out):
        self._infos[key] = parse_probe(out)
        if len(self._infos) > self.KEEP:
            self._infos.pop(next(iter(self._infos)))
        return self._infos[key]

    def _got_thumb(self, key, out):
        img = QImage.fromData(out)
        if img.isNull():
            return None
        self._thumbs[key] = img
        if len(self._thumbs) > self.KEEP:
            self._thumbs.popitem(last=False)
        return img

    def stop(self):
        self._todo.clear()
        self._wait.clear()
        procs, self._procs = self._procs, set()
        for p in procs:
            p.kill()
        for p in procs:
            p.waitForFinished(1500)


def _checker() -> QBrush:
    pm = QPixmap(20, 20)
    pm.fill(QColor("#5A5D61"))
    p = QPainter(pm)
    p.fillRect(0, 0, 10, 10, QColor("#3F4246"))
    p.fillRect(10, 10, 10, 10, QColor("#3F4246"))
    p.end()
    return QBrush(pm)


def _size(img: QImage) -> tuple[int, int]:
    """Of the frame itself: the picture drawn while a control moves is smaller, and says so."""
    s = img.deviceIndependentSize()
    return round(s.width()), round(s.height())


def _for_screen(img: QImage) -> QImage:
    """Ready to paint fast."""
    return img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied if img.hasAlphaChannel()
                               else QImage.Format.Format_RGB32)


class _WipeHandle(QWidget):
    """The divider's grip: dragged with the mouse, or moved with the arrow keys when it has the focus."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self.c = canvas
        self.setFixedSize(32, 32)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setAccessibleName(tr("Curtain divider"))
        self.setToolTip(tr("Drag, or use ← → while the divider has the focus"))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(C["acc"] if self.hasFocus() else "#000000"), 2 if self.hasFocus() else 1))
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(2, 2, 28, 28))
        p.drawPixmap(8, 8, 16, 16, ui.pixmap("swap", "#111111", 48))

    def event(self, e):
        if e.type() == QEvent.Type.ShortcutOverride and e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            e.accept()  # the divider's, not the screen's shortcut
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        step = {Qt.Key.Key_Left: -0.02, Qt.Key.Key_Right: 0.02}.get(e.key())
        if step:
            self.c.pane.set_wipe(self.c.pane.wipe + step)
        else:
            e.ignore()

    def mouseMoveEvent(self, e):
        self.c.drag_wipe(self.mapToParent(e.position().toPoint()).x())


class Canvas(QWidget):
    def __init__(self, pane):
        super().__init__(pane)
        self.pane = pane
        self.setMinimumSize(240, 135)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(tr("Clip viewer"))
        self.handle = _WipeHandle(self)
        self.handle.hide()
        self._chk = _checker()
        self._drag = None  # "wipe", or the last mouse position while panning
        self._over: QPointF | None = None  # where the mouse is
        self.setMouseTracking(True)

    # ---- geometry

    def _image(self) -> QImage | None:
        return next((im for im in self.pane.img if im is not None), None)

    def areas(self) -> list[QRectF]:
        """One for each picture; of the test frames the first is the big one."""
        r = QRectF(self.rect()).adjusted(14, 14, -14, -14)
        if self.pane.mode == "three":
            img = self._image()
            iw, ih = _size(img) if img is not None else (16, 9)
            w, n = (r.width() - 6) * 2 / 3, len(self.pane.order()) - 1
            h = min((r.height() - 6 * (n - 1)) / max(1, n), (r.width() - w - 6) * ih / iw)
            top = r.center().y() - (h * n + 6 * (n - 1)) / 2
            return [QRectF(r.left(), r.top(), w, r.height()),
                    *(QRectF(r.left() + w + 6, top + i * (h + 6), r.width() - w - 6, h) for i in range(n))]
        if self.pane.mode != "side":
            return [r]
        w = (r.width() - 8) / 2
        return [QRectF(r.left(), r.top(), w, r.height()), QRectF(r.right() - w, r.top(), w, r.height())]

    def frame_rect(self, area: QRectF) -> QRectF:
        img, p = self._image(), self.pane
        iw, ih = _size(img) if img is not None and img.height() else (1920, 1080)
        a = iw / ih
        if p.zoom:
            k = area.width() / self.areas()[0].width() if p.mode == "three" else 1  # the small ones show the same part
            h = ih * p.zoom * k / self.devicePixelRatioF()
        else:
            k, h = 0, min(area.height(), area.width() / a)
        w = h * a
        c = area.center() + p.pan * k
        return QRectF(c.x() - w / 2, c.y() - h / 2, w, h)

    def place_handle(self):
        on = self.pane.mode == "wipe" and self.pane.img[1] is not None
        self.handle.setVisible(on)
        if on:
            fr = self.frame_rect(self.areas()[0])
            x = fr.left() + fr.width() * self.pane.wipe
            y = max(0.0, min(self.height() - 32.0, fr.center().y() - 16))
            self.handle.move(int(x) - 16, int(y))

    def drag_wipe(self, x: float):
        fr = self.frame_rect(self.areas()[0])
        if fr.width() > 0:
            self.pane.set_wipe((x - fr.left()) / fr.width())

    def resizeEvent(self, e):
        self.place_handle()

    # ---- painting

    def _tag(self, p: QPainter, text: str, fr: QRectF, right=False, bottom=False, accent=False,
             row: int = 0, color: str = ""):
        if not text or fr.width() < 60:
            return
        f = QFont(self.font())
        f.setPixelSize(10)
        f.setBold(True)
        f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 105)
        p.setFont(f)
        text = p.fontMetrics().elidedText(text.upper(), Qt.TextElideMode.ElideRight, int(fr.width()) - 30)
        w = p.fontMetrics().horizontalAdvance(text) + 14
        x = fr.right() - 8 - w if right else fr.left() + 8
        y = (fr.bottom() - 26 if bottom else fr.top() + 8) + 22 * row
        r = QRectF(x, y, w, 18)
        p.setPen(QPen(QColor(color) if color else QColor(C["acc"]) if accent else QColor(255, 255, 255, 72), 1))
        p.setBrush(QColor(C["acc"]) if accent else QColor(0, 0, 0, 184))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(QColor(color or (C["onacc"] if accent else "#FFFFFF")))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def pixel(self, at: QPointF) -> tuple[str, QRectF]:
        """The values of the pixel there, 0 to 1 as on the screen (EXR: with the sRGB curve), and its picture's place."""
        pane, areas = self.pane, self.areas()
        slots = pane.order() if pane.mode == "three" else (0, 1) if pane.mode == "side" else (1,)
        for slot, area in zip(slots, areas):
            fr = self.frame_rect(area)
            if not (fr & area if len(areas) > 1 else fr).contains(at):
                continue
            if pane.mode == "wipe" and at.x() < fr.left() + fr.width() * pane.wipe:
                slot = 0
            img = pane.img[slot]
            if img is None:
                break
            x, y = ((at.x() - fr.left()) / fr.width() * img.width(), (at.y() - fr.top()) / fr.height() * img.height())
            c = img.pixelColor(min(int(x), img.width() - 1), min(int(y), img.height() - 1))
            text = f"R {c.redF():.2f}  G {c.greenF():.2f}  B {c.blueF():.2f}"
            return (f"A {c.alphaF():.2f}  ·  " if img.hasAlphaChannel() else "") + text, fr & area
        return "", QRectF()

    def color_at(self, at: QPointF) -> list[float] | None:
        """The mean of 9 x 9 pixels of the clip there: one alone is mostly noise."""
        slot = 1 if self.pane.mode == "single" else 0
        fr, img = self.frame_rect(self.areas()[0]), self.pane.img[slot]
        if img is None or not fr.contains(at):
            return None
        x, y = (int((at.x() - fr.left()) / fr.width() * img.width()), int((at.y() - fr.top()) / fr.height() * img.height()))
        px = [img.pixelColor(i, j) for i in range(x - 4, x + 5) for j in range(y - 4, y + 5) if img.valid(i, j)]
        return [sum(f(c) for c in px) / len(px) for f in (QColor.redF, QColor.greenF, QColor.blueF)] if px else None

    def _check(self, p: QPainter, fr: QRectF, row: int = 0):
        """Why the frame is worth a look, and about where."""
        c = self.pane.check_here()
        if c is None:
            return
        if c.box:
            x, y, w, h = c.box
            r = QRectF(fr.left() + x * fr.width(), fr.top() + y * fr.height(), w * fr.width(), h * fr.height())
            dx, dy = (max(12.0, (36 - side) / 2) for side in (r.width(), r.height()))  # a speck gets a ring one can see
            r.adjust(-dx, -dy, dx, dy)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for color, width in (("#000000", 4), (C["warn"], 2)):  # seen on white too
                pen = QPen(QColor(color), width)
                pen.setDashPattern([12 / width, 8 / width])
                p.setPen(pen)
                p.drawEllipse(r)
        self._tag(p, tr("Check · {what}", what=c.text), fr & QRectF(self.rect()), right=True, row=row, color=C["warn"])

    def _back(self, p: QPainter, fr: QRectF):
        pane = self.pane
        if pane.bg == "black":
            p.fillRect(fr, QColor("#000000"))
        elif pane.bg == "white":
            p.fillRect(fr, QColor("#FFFFFF"))
        elif pane.bg == "color":
            p.fillRect(fr, pane.bg_color)
        elif pane.bg == "image" and pane.bg_image is not None:
            im = pane.bg_image
            s = max(fr.width() / im.width(), fr.height() / im.height())
            w, h = fr.width() / s, fr.height() / s
            p.drawImage(fr, im, QRectF((im.width() - w) / 2, (im.height() - h) / 2, w, h))
        else:
            p.setBrushOrigin(fr.topLeft())
            p.fillRect(fr, self._chk)

    def _picture(self, p: QPainter, slot: int, fr: QRectF):
        img = self.pane.img[slot]
        if img is None:
            p.fillRect(fr, QColor("#000000"))
            p.setPen(QColor(C["t2"]))
            p.setFont(self.font())
            p.drawText(fr.adjusted(12, 30, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.pane.msg[slot])
            return
        if img.hasAlphaChannel():
            self._back(p, fr)
        p.drawImage(fr, img)

    @staticmethod
    def _outline(p: QPainter, fr: QRectF):
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 26), 1))
        p.drawRect(fr.adjusted(0.5, 0.5, -0.5, -0.5))

    def paintEvent(self, _):
        pane = self.pane
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["bg0"]))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        areas = self.areas()
        cur = pane.current()
        name = pane.tag_of(cur) if cur else ""
        test = cur is not None and (cur.at is not None or cur.fine is not None and not pane.before)
        first = tr("Not adjusted") if pane.pair() else pane.first()
        if pane.mode == "three":
            for area, k in zip(areas, pane.order()):
                p.save()
                p.setClipRect(area)
                fr = self.frame_rect(area)
                self._picture(p, k, fr)
                self._outline(p, fr)
                p.restore()
                big = area == areas[0]
                self._tag(p, f"{k + 1} · " + tr("frame {n}", n=cur.at[k] + 1), fr & area, accent=big)
                if big:
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(C["acc"]), 2))
                    p.drawRect((fr & area).adjusted(1, 1, -1, -1))
                    if pane.before:
                        self._tag(p, tr("Not adjusted"), fr & area, right=True)
        elif pane.mode == "side":
            for slot, area in enumerate(areas):
                p.save()
                p.setClipRect(area)
                fr = self.frame_rect(area)
                self._picture(p, slot, fr)
                self._outline(p, fr)
                p.restore()
                self._tag(p, first if slot == 0 else name, fr & area, accent=slot == 1 and test)
                if slot == 1:
                    p.save()
                    p.setClipRect(area)
                    self._check(p, fr)
                    p.restore()
        else:
            fr = self.frame_rect(areas[0])
            if pane.mode == "wipe":
                x = fr.left() + fr.width() * pane.wipe
                self._picture(p, 0, fr)
                p.save()
                p.setClipRect(QRectF(x, fr.top(), fr.right() - x, fr.height()))
                self._picture(p, 1, fr)
                p.restore()
                p.fillRect(QRectF(x - 2, fr.top(), 4, fr.height()), QColor(0, 0, 0, 180))
                p.fillRect(QRectF(x - 1, fr.top(), 2, fr.height()), QColor("#FFFFFF"))
            else:
                self._picture(p, 1, fr)
            self._outline(p, fr)
            vis = fr & QRectF(self.rect())
            if pane.mode == "wipe":
                self._tag(p, first, vis)
                self._tag(p, name, vis, right=True, accent=test)
            else:
                self._tag(p, name, vis, accent=test)
            self._check(p, fr, row=int(pane.mode == "wipe"))
            if cur is not None and cur.at is not None:
                self._tag(p, tr("Test: the clip's outputs are not changed"), vis, bottom=True)
        if self._over is not None:
            text, there = self.pixel(self._over)
            self._tag(p, text, there & QRectF(self.rect()), right=True, bottom=True)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(C["acc"]), 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        self.place_handle()

    # ---- mouse

    def mousePressEvent(self, e):
        self.setFocus()
        if self.pane.picking and e.button() == Qt.MouseButton.LeftButton:
            if color := self.color_at(e.position()):
                self.pane.color_picked.emit(color)
            return
        areas = self.areas()
        fr = self.frame_rect(areas[0])
        x = fr.left() + fr.width() * self.pane.wipe
        small = next((i for i, a in enumerate(areas) if i and a.contains(e.position())), 0)
        if self.pane.mode == "three" and small:
            self.pane.pick(self.pane.order()[small])
        elif self.pane.mode == "wipe" and abs(e.position().x() - x) < 10:
            self._drag = "wipe"
        elif self.pane.zoom:
            self._drag = e.position()

    def leaveEvent(self, e):
        self._over = None
        self.update()

    def mouseMoveEvent(self, e):
        self._over = e.position()
        self.update()
        if isinstance(self._drag, str):
            self.drag_wipe(e.position().x())
        elif self._drag is not None:
            self.pane.pan += e.position() - self._drag
            self._drag = e.position()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self.pane.set_zoom(0)

    def wheelEvent(self, e):
        z, up = self.pane.zoom, e.angleDelta().y() > 0
        if not z:  # from "fit": the next fixed zoom that is bigger than what is shown
            img = self._image()
            if up and img is not None:
                now = self.frame_rect(self.areas()[0]).height() * self.devicePixelRatioF() / _size(img)[1]
                self.pane.set_zoom(next((x for x in ZOOMS[1:] if x > now * 1.05), ZOOMS[-1]))
            return
        i = ZOOMS.index(z) + (1 if up else -1)
        self.pane.set_zoom(ZOOMS[min(len(ZOOMS) - 1, i)] if i >= 1 else 0)


class Strip(QWidget):
    """Frames across the clip and where the playhead is. Click or drag to move it, or a test frame's number."""
    sought = Signal(int)
    marked = Signal(int, int)  # test frame 0–2 goes to this frame
    ranged = Signal(int, bool, int)  # the start, or (True) the end, of range k goes to this frame

    def __init__(self, pane):
        super().__init__(pane)
        self.pane = pane
        self.setFixedHeight(54)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(tr("Position in the clip"))
        self.setToolTip(tr("Position in the clip"))
        self.thumbs: list[QImage | None] = [None] * STRIP
        self.marks: list[int] = []  # the test frames, while they are being chosen
        self._mark = None  # the one the mouse holds
        self._edge = None  # or (range, is it its end)
        self.setMouseTracking(True)

    def _x(self, frame: int) -> float:
        return 10 + (self.width() - 20) * (frame + 0.5) / max(1, self.pane.count)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["bg1"]))
        r = QRectF(self.rect()).adjusted(10, 5, -10, -7)
        on = self.pane.count > 0 and self.isEnabled()
        p.setOpacity(1 if on else 0.45)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w = (r.width() - (STRIP - 1)) / STRIP
        for i in range(STRIP):
            cell = QRectF(r.left() + i * (w + 1), r.top(), w, r.height())
            p.fillRect(cell, QColor("#000000"))
            im = self.thumbs[i]
            if im is not None:
                s = max(cell.width() / im.width(), cell.height() / im.height())
                sw, sh = cell.width() / s, cell.height() / s
                p.drawImage(cell, im, QRectF((im.width() - sw) / 2, (im.height() - sh) / 2, sw, sh))
        p.setOpacity(1)
        if on:
            for i in self.pane.cuts:
                p.fillRect(QRectF(self._x(i) - 0.5, 1, 1, self.height() - 3), QColor(C["t2"]))
            for c in self.pane.checks:
                x = self._x(c.frame)
                p.fillRect(QRectF(x - 2.5, 1, 5, self.height() - 3), QColor("#000000"))
                p.fillRect(QRectF(x - 1.5, 1, 3, self.height() - 3), QColor("#8A7038" if c.seen else C["warn"]))
            left = r.left()
            for k in range(len(self.pane.spans)):
                a, b = self._edges(k)
                p.fillRect(QRectF(left, r.top(), max(0, a - left), r.height()), QColor(0, 0, 0, 175))
                left = b
            if self.pane.spans:
                p.fillRect(QRectF(left, r.top(), max(0, r.right() - left), r.height()), QColor(0, 0, 0, 175))
            for k in range(len(self.pane.spans)):
                for x, d in zip(self._edges(k), (1, -1)):  # a bracket at each end
                    p.fillRect(QRectF(x - (0 if d > 0 else 3), 1, 3, self.height() - 3), QColor(C["ok"]))
                    for y in (1, self.height() - 5):
                        p.fillRect(QRectF(min(x, x + 7 * d), y, 7, 3), QColor(C["ok"]))
            x = r.left() + r.width() * ((self.pane.frame + 0.5) / self.pane.count)
            p.fillRect(QRectF(x - 2, 1, 4, self.height() - 3), QColor("#000000"))
            p.fillRect(QRectF(x - 1, 1, 2, self.height() - 3), QColor("#FFFFFF"))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor("#000000"), 1))
            p.setBrush(QColor("#FFFFFF"))
            p.drawPolygon(QPolygonF([QPointF(x - 5, 1), QPointF(x + 5, 1), QPointF(x, 7)]))
            f = QFont(self.font())
            f.setPixelSize(11)
            f.setBold(True)
            p.setFont(f)
            for k, i in enumerate(self.marks):
                x = self._x(i)
                p.fillRect(QRectF(x - 1, 1, 2, self.height() - 3), QColor(C["acc"]))
                p.setPen(QPen(QColor("#000000"), 1))
                p.setBrush(QColor(C["acc"]))
                p.drawRoundedRect(QRectF(x - 8, 1, 16, 15), 3, 3)
                p.setPen(QColor(C["onacc"]))
                p.drawText(QRectF(x - 8, 1, 16, 15), Qt.AlignmentFlag.AlignCenter, str(k + 1))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(C["acc"]), 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _edges(self, k: int) -> tuple[float, float]:
        a, b = self.pane.spans[k]
        return tuple(10 + (self.width() - 20) * i / max(1, self.pane.count) for i in (a, b + 1))

    def _edge_at(self, x: float):
        """The bracket under the mouse. Each is held from its own range's side, so that two that touch come apart."""
        for k in range(len(self.pane.spans) if self.pane.spans_free else 0):
            a, b = self._edges(k)
            half = max(3, (b - a) / 2)
            if a - 3 <= x <= a + min(8, half):
                return k, False
            if b - min(8, half) <= x <= b + 3:
                return k, True
        return None

    def _seek(self, x: float):
        if self.pane.count:
            f = (x - 10) / max(1, self.width() - 20)
            i = max(0, min(self.pane.count - 1, int(f * self.pane.count)))
            if self._edge:
                self.ranged.emit(*self._edge, i)
            elif self._mark is None:
                self.sought.emit(i)
            else:
                self.marked.emit(self._mark, i)

    def mousePressEvent(self, e):
        self.setFocus()
        x, y = e.position().x(), e.position().y()
        near = [k for k, i in enumerate(self.marks) if y < 18 and abs(x - self._x(i)) < 10]
        self._mark = min(near, key=lambda k: abs(x - self._x(self.marks[k]))) if near else None
        self._edge = self._edge_at(x) if self._mark is None and self.pane.count else None
        if self._mark is None and self._edge is None:
            self._seek(x)

    def mouseMoveEvent(self, e):
        if e.buttons():
            self._seek(e.position().x())
        else:
            self.setCursor(Qt.CursorShape.SizeHorCursor if self._edge_at(e.position().x()) else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, e):
        self._mark = self._edge = None


class PreviewPane(QWidget):
    add_files = Signal()
    add_folder = Signal()
    test_frame = Signal()
    test_marks = Signal()  # the three chosen frames
    moved = Signal(int)  # the playhead is on this frame
    played = Signal()  # playing went on, started or stopped
    span_end = Signal(bool)  # I or O: the range to key starts, or (True) ends, at this frame
    span_drop = Signal()  # D: the range on this frame isn't one any more
    color_picked = Signal(list)  # red, green and blue of the clip where it was clicked, 0 to 1
    seen = Signal(int)  # this frame to check was looked at (or not, after all)

    def __init__(self, media: Media | None = None, parent=None):
        super().__init__(parent)
        self.media = media or Media(self)
        self._sources: list[Src] = []
        self._infos: dict[Path, Info] = {}
        # the clip itself (or the engine's result) and what "Show" picks; or the test frames
        self.img: list[QImage | None] = [None] * 3
        self.msg = [""] * 3
        self._procs: list[QProcess | None] = [None] * 3
        self._again = [False] * 3
        self._small = self._bare = False
        self.refine = None  # set by the screen: (slot, Src, its frame, before, small, answer(QImage | None, text))
        self._asked: list[object | None] = [None] * 3  # the newest request to it, for each slot
        self._due = 0.0  # when the next of them is to be seen
        self._walk: set[int] | None = None  # playing frames that refine.py draws: the slots still to come
        self.spans: list[list[int]] = []  # the ranges to key, on the timeline
        self.spans_free = False  # they can be changed now
        self.picking = False  # the next click takes a colour
        self.adjusts = False  # the fine adjust changes something
        self.before = False  # held: the engine's result without the adjustments
        self.checks: list[Check] = []  # frames worth a look
        self.cuts: list[int] = []  # scene cuts
        self._check_nav = False  # their buttons are wanted
        self._near = QTimer(self)  # held: the frames beside this one, in turns
        self._near.setInterval(350)
        self._near.timeout.connect(self._show_near)
        self._near_at = 0, 0  # the frame it started from, and the turn
        self._play: dict[int, QProcess] = {}
        self._lead, self._first = 1, False
        self._lists: list[Path] = []
        self._gen = 0
        self._fresh, self._start = False, None
        self.frame, self.count, self.fps = 0, 0, 0.0
        self.mode, self.wipe, self.zoom, self.pan = "single", 0.5, 0, QPointF()
        self.bg, self.bg_color, self.bg_image = "checker", QColor("#1E7A46"), None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 0, 10, 0)
        h.setSpacing(8)
        self.modes = ui.Seg()
        for n, (key, text) in enumerate((("single", tr("Single")), ("wipe", tr("Curtain")),
                                         ("side", tr("Side by side"))), 1):
            self.modes.add(key, text, key, tr("Key {n}", n=n)).setAccessibleName(text)
        self.three_btn = self.modes.add("three", tr("Three"), tip=tr(
            "The test frames together: one big, two small. 1, 2 and 3 choose the big one."))
        self.three_btn.hide()
        self.modes.set("single")
        self.modes.picked.connect(self.set_mode)
        h.addWidget(self.modes)
        self.before_btn = QPushButton()
        self.before_btn.setIcon(ui.icon("eye", C["t1"]))
        self.before_btn.setAccessibleName(tr("Before"))
        self.before_btn.setToolTip(tr("Hold to see the engine's result without the adjustments (\\)"))
        self.before_btn.pressed.connect(lambda: self.hold_before(True))
        self.before_btn.released.connect(lambda: self.hold_before(False))
        self.before_btn.hide()
        h.addWidget(self.before_btn)
        self.near_btn = ui.IconButton("near", tr("Hold to compare with the frame before and the one after (V)"))
        self.near_btn.pressed.connect(lambda: self.hold_near(True))
        self.near_btn.released.connect(lambda: self.hold_near(False))
        self.near_btn.hide()
        h.addWidget(self.near_btn)
        h.addStretch()
        self._labels = [ui.muted(tr("Show"), wrap=False), ui.muted(tr("Background"), wrap=False)]
        self.combo = ui.Combo()
        self.combo.setAccessibleName(tr("Show"))
        self.combo.setFixedWidth(132)
        self.combo.currentIndexChanged.connect(self._picked)
        self.views = ui.Seg()  # instead of the list, on a screen that says what kind its sources are
        for kind, text in VIEWS.items():
            self.views.add(kind, tr(text))
        self.views.setAccessibleName(tr("Show"))
        self.views.picked.connect(self.show_kind)
        self.views.hide()
        self.bg_combo = ui.Combo()
        self.bg_combo.setAccessibleName(tr("Viewer background"))
        self.bg_combo.setFixedWidth(118)
        for key, text in (("checker", tr("Checkerboard")), ("black", tr("Black")), ("white", tr("White")),
                          ("color", tr("Colour…")), ("image", tr("Image…"))):
            self.bg_combo.addItem(text, key)
        self.bg_combo.activated.connect(self._bg_picked)
        self.zoom_combo = ui.Combo()
        self.zoom_combo.setAccessibleName(tr("Zoom"))
        self.zoom_combo.setFixedWidth(86)
        for z in ZOOMS:
            self.zoom_combo.addItem(f"{int(z * 100)}%" if z else tr("Fit"), z)
        self.zoom_combo.activated.connect(lambda _: self.set_zoom(self.zoom_combo.currentData()))
        self.combo.setToolTip(tr("Show"))  # a narrow window hides the labels
        self.bg_combo.setToolTip(tr("Background"))
        for w in (self.views, self._labels[0], self.combo, self._labels[1], self.bg_combo, self.zoom_combo):
            h.addWidget(w)
        lay.addWidget(bar)
        lay.addWidget(ui.line())

        self.canvas = Canvas(self)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._empty_page())
        self.stack.addWidget(self.canvas)
        lay.addWidget(self.stack, 1)
        self._foot = [ui.line()]
        lay.addWidget(self._foot[0])

        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 0, 10, 0)
        h.setSpacing(2)
        self.counter = QLabel("— / —")
        self.counter.setFont(ui.mono())
        self.counter.setMinimumWidth(96)
        self.counter.setAccessibleName(tr("Frame"))
        h.addWidget(self.counter)
        h.addStretch()
        self._nav = []
        for name, tip, fn in (("first", tr("First frame (Home)"), lambda: self.goto(0)),
                              ("prev", tr("Previous frame (←)"), lambda: self.step(-1)),
                              ("play", tr("Play (Space)"), self.play),
                              ("next", tr("Next frame (→)"), lambda: self.step(1)),
                              ("last", tr("Last frame (End)"), lambda: self.goto(self.count - 1))):
            b = ui.IconButton(name, tip, px=20)
            b.clicked.connect(fn)
            h.addWidget(b)
            self._nav.append(b)
        self.play_btn = self._nav[2]
        self.range_btns = QWidget()  # of a screen that keys: offer_ranges()
        n = QHBoxLayout(self.range_btns)
        n.setContentsMargins(10, 0, 0, 0)
        n.setSpacing(2)
        for name, tip, fn in (("mark_in", tr("A range to key starts at this frame (I)"), lambda: self.span_end.emit(False)),
                              ("mark_out", tr("The range ends at this frame (O)"), lambda: self.span_end.emit(True)),
                              ("mark_off", tr("Remove the range on this frame (D)"), self.span_drop.emit)):
            b = ui.IconButton(name, tip, px=20)
            b.clicked.connect(fn)
            n.addWidget(b)
        self.drop_btn = b
        self.range_btns.hide()
        h.addWidget(self.range_btns)
        h.addStretch()
        self.meta = ui.Elided()
        self.meta.setObjectName("muted")
        self.meta.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.meta.setMaximumWidth(170)
        h.addWidget(self.meta, 1)
        h.addSpacing(8)
        self.test_btn = QPushButton(tr("Test this frame"))
        self.test_btn.setIcon(ui.icon("test", C["t1"]))
        self.test_btn.clicked.connect(lambda: self.test_marks.emit() if self.strip.marks else self.test_frame.emit())
        self.test_btn.setEnabled(False)
        h.addWidget(self.test_btn)
        self.check_nav = QWidget()
        n = QHBoxLayout(self.check_nav)
        n.setContentsMargins(0, 0, 0, 0)
        n.setSpacing(4)
        self.check_txt = QLabel()
        for name, tip, d in (("first", tr("Previous frame to check (Shift+N)"), -1), ("last", tr("Next frame to check (N)"), 1)):
            b = ui.IconButton(name, tip, px=20)
            b.clicked.connect(lambda _=False, d=d: self.step_check(d))
            n.addWidget(b)
            if d < 0:
                n.addWidget(self.check_txt)
        self.check_nav.hide()
        h.addWidget(self.check_nav)
        lay.addWidget(bar)
        self._foot.append(bar)

        self.strip = Strip(self)
        self.strip.sought.connect(self.goto)
        lay.addWidget(self.strip)
        self._enable(False)

    def _empty_page(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.addStretch()
        box = QVBoxLayout()
        box.setSpacing(10)
        art = QFrame()
        art.setObjectName("drop")
        art.setFixedSize(132, 84)
        al = QVBoxLayout(art)
        pic = QLabel()
        pic.setPixmap(ui.pixmap("folderplus", "#7C828A", 60))
        pic.setScaledContents(True)
        pic.setFixedSize(20, 20)
        al.addWidget(pic, 0, Qt.AlignmentFlag.AlignCenter)
        box.addWidget(art, 0, Qt.AlignmentFlag.AlignHCenter)
        big = QLabel(tr("Drop a clip here"))
        f = big.font()
        f.setPixelSize(15)
        f.setWeight(QFont.Weight.DemiBold)
        big.setFont(f)
        box.addWidget(big, 0, Qt.AlignmentFlag.AlignHCenter)
        desc = ui.muted(tr("Videos (mp4, mov, mkv), camera RAW (R3D, BRAW), EXR, PNG or JPG sequences, or a batch folder.")
                        if raw.reader(Path("x.r3d")) else
                        tr("Videos (mp4, mov, mkv), camera RAW through DaVinci Resolve, EXR, PNG or JPG "
                           "sequences, or a batch folder."))
        desc.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        desc.setFixedWidth(400)
        desc.setMinimumHeight(desc.heightForWidth(400))  # a centred item gets no height-for-width
        box.addWidget(desc, 0, Qt.AlignmentFlag.AlignHCenter)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch()
        b = QPushButton(tr("Add files…"))
        b.setObjectName("primary")
        b.setIcon(ui.icon("plus", C["onacc"], on=C["onacc"]))
        b.clicked.connect(self.add_files)
        row.addWidget(b)
        b = QPushButton(tr("Add folder…"))
        b.setIcon(ui.icon("folder", C["t1"]))
        b.clicked.connect(self.add_folder)
        row.addWidget(b)
        row.addStretch()
        box.addLayout(row)
        nat = QKeySequence.SequenceFormat.NativeText
        note = ui.muted(tr("{files} opens files · {folder} opens a folder",
                           files=QKeySequence("Ctrl+O").toString(nat),
                           folder=QKeySequence("Ctrl+Shift+O").toString(nat)), note=True, wrap=False)
        note.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(note, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addLayout(box)
        outer.addStretch()
        return w

    # ------------------------------------------------------------ what is shown

    def _enable(self, on: bool):
        for w in (self.modes, self.views, self.combo, self.bg_combo, self.zoom_combo, self.strip, *self._nav):
            w.setEnabled(on)
        self.stack.setCurrentIndex(1 if on else 0)

    def only_picture(self):
        """For a screen with a transport of its own, whose pictures have no transparency."""
        self._bare = True
        for w in (*self._foot, self.strip, self._labels.pop(), self.bg_combo):
            w.hide()

    def set_small(self, small: bool):
        """A narrow window has no room for the two labels of the toolbar."""
        for lbl in self._labels:
            lbl.setVisible(not small)
        self.before_btn.setText("\\" if small else tr("Before") + "  \\")
        self._small = small  # before the bar is fitted
        self._fit_bar()

    def _list_views(self, on: bool):
        """What to show: chosen in a list, or with a button for each kind."""
        self.views.setVisible(not on)
        self.combo.setVisible(on)
        if not self._bare:
            self._labels[0].setVisible(on and not self._small)

    def _fit_bar(self):
        """The modes show only their icons where their names don't fit (1280 px wide with "Before" and "Three")."""
        modes = list(self.modes.buttons.values())
        combos = (self.combo, self.bg_combo, self.zoom_combo)
        for b in modes[:3]:
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for c, w in zip(combos, (110, 90, 96) if self._small else (132, 118, 86)):
            c.setFixedWidth(w)
        # added up here: the layout's own size is only right after its next event
        rest = [self.before_btn, self.near_btn, self.views, *self._labels, *combos]
        wide = lambda some: sum(b.sizeHint().width() for b in some if not b.isHidden())  # noqa: E731
        needs = lambda: 28 + wide(modes) + sum(  # noqa: E731
            8 + (wide(w.buttons.values()) if w is self.views else w.minimumWidth() or w.sizeHint().width())
            for w in rest if not w.isHidden())
        kinds = any(s.kind for s in self._sources)
        self._list_views(not kinds)
        tight = needs() > self.width()
        for n, b in enumerate(modes[:3], 1):
            if tight:
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.setToolTip((b.text() + ": " if tight else "") + tr("Key {n}", n=n))
        if kinds and needs() > self.width():  # a narrow window: the list, instead of buttons with their names cut
            self._list_views(True)
        room = self.width() - needs()  # the names left room for the lists' own
        for c in combos:  # as wide as the longest item, where there is room
            if c.isHidden():
                continue
            text = max((c.fontMetrics().horizontalAdvance(c.itemText(i)) for i in range(c.count())), default=0) + 34
            more = max(0, min(text, 200) - c.minimumWidth())
            more = max(0, min(more, room))
            c.setFixedWidth(c.minimumWidth() + more)
            room -= more

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_bar()

    def current(self) -> Src | None:
        i = self.combo.currentIndex()
        return self._sources[i] if 0 <= i < len(self._sources) else None

    def first(self) -> str:
        """The name of what a comparison is with."""
        tag = self._sources and self._sources[0].tag or "Original"
        return tr(tag)

    def set_adjusts(self, on: bool):
        """The fine adjust changes something. Without that its pictures are just the result, and are called so."""
        if on != self.adjusts:
            self.adjusts = on
            self._name_items()
            self._tools()
            self.request()

    def _name_items(self):
        for i, s in enumerate(self._sources):
            text = s.label if self.adjusts else PLAIN.get(s.label, s.label)
            self.combo.setItemText(i, tr(text))

    def tag_of(self, s: Src) -> str:
        if s.tag:
            return self.first() if self.before else tr(s.tag)
        if s.fine and s.at is None:
            plain = PLAIN.get(s.label, s.label)
            return tr(plain) if not self.adjusts else tr("Not adjusted") if self.before else tr("Adjusted")
        if self.before and s.fine:
            return tr("Not adjusted")
        if s.at is not None:
            return tr("Test · frame {n}", n=self.frame + 1)
        return ui.after_colon(tr(s.label))

    def set_sources(self, sources, prefer: str | None = None, at: int | None = None):
        """sources: Src, or (label, path, linear) as before. The first one is the clip itself.
        at: the frame a new clip starts on; the middle one if not given."""
        new = [s if isinstance(s, Src) else Src(*s) for s in sources]
        new = [s for s in new if s.path.exists()]
        other = not new or not self._sources or new[0].path != self._sources[0].path
        cur = prefer or self.combo.currentData()
        self.pause()
        self._gen += 1
        self._sources = new
        self.combo.blockSignals(True)
        self.combo.clear()
        for s in new:
            self.combo.addItem(tr(s.label), s.label)
        self.combo.setCurrentIndex(max(0, self.combo.findData(cur)))
        self.combo.blockSignals(False)
        self._name_items()
        self._enable(bool(new))
        self._tools()
        if not new:
            self.combo.addItem(tr("Input"))  # greyed: what the list will hold
            self.img, self.count, self.frame = [None] * 3, 0, 0
            self.counter.setText("— / —")
            self.meta.setText("")
            self.strip.thumbs = [None] * STRIP
            self.strip.update()
            return
        if other:
            self.img, self.count, self._fresh, self._start = [None] * 3, 0, True, at
            self.strip.thumbs = [None] * STRIP
            self.zoom, self.pan = 0, QPointF()
            self.zoom_combo.setCurrentIndex(0)
        gen = self._gen
        for s in new:
            self.media.info(s.path, lambda inf, s=s: self._known(gen, s, inf))

    def _known(self, gen: int, s: Src, inf: Info | None):
        if gen != self._gen:
            return
        self._infos[s.path] = inf or Info()
        if s is self._sources[0]:
            inf = self._infos[s.path]
            self.count, self.fps = inf.n, inf.fps
            if self._fresh:
                self._fresh = False
                self.frame = inf.n // 2 if self._start is None else self._start
                for i in range(0 if self._bare else STRIP):
                    f = min(inf.n - 1, int((i + 0.5) * inf.n / STRIP))
                    self.media.thumb(s.path, s.linear, f, 84, lambda im, i=i: self._strip_thumb(gen, i, im))
            self.frame = max(0, min(self.frame, self.count - 1))
        self._to_test()
        self._say()
        self.request()

    def sources(self) -> list[Src]:
        return self._sources

    def set_spans(self, spans, free: bool = True):
        """The ranges to key, or None for the whole clip."""
        self.spans, self.spans_free = spans or [], free
        self.range_btns.setEnabled(free and self.count > 0)
        self.drop_btn.setEnabled(any(a <= self.frame <= b for a, b in self.spans))
        self.strip.update()

    def pick_color(self, on: bool):
        """The next clicks on the clip itself take its colour there."""
        self.picking = on
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def set_marks(self, marks: list[int]):
        """The test frames on the timeline; with them there, the button tests them instead of the frame shown."""
        self.strip.marks = marks
        self.strip.update()
        self.test_btn.setText(tr("Test {n} frames", n=len(set(marks))) if marks else tr("Test this frame"))
        self.test_btn.setToolTip(
            tr("Keys only the marked frames, in a temporary folder (Shift+T). T still tests the frame shown.") if marks else
            tr("Keys only the frame shown, in a temporary folder. The clip's outputs are not touched (T)"))

    def set_checks(self, checks: list[Check], cuts: list[int], nav: bool):
        """nav: their buttons take the place of the test's; the test keeps its keys."""
        self.checks, self.cuts, self._check_nav = checks, cuts, nav
        self.near_btn.setVisible(bool(checks))
        self._fit_bar()
        self._say()
        self.canvas.update()

    def check_here(self) -> Check | None:
        """The one the playhead is on. A test shows other pictures than the ones that were measured."""
        cur = self.current()
        return next((c for c in self.checks if c.frame == self.frame), None) if cur and cur.at is None else None

    def step_check(self, d: int):
        """The next one that wasn't seen yet, around the end too; with all of them seen, the next one."""
        left = [c.frame for c in self.checks if not c.seen] or [c.frame for c in self.checks]
        if left:
            self.goto(next((i for i in left[::d] if (i - self.frame) * d > 0), left[::d][0]))

    def _to_test(self):
        """A test result is of its own frames only: the playhead goes to one of them."""
        cur = self.current()
        if cur is not None and cur.at is not None and self.count and self.frame not in cur.at:
            self.frame = min(cur.at[len(cur.at) // 2], self.count - 1)

    def _tools(self):
        """The buttons that only some results have."""
        three = any(s.at and len(s.at) > 1 for s in self._sources)
        kinds = {s.kind for s in self._sources} - {""}
        if kinds:
            there = [b for k, b in self.views.buttons.items() if k in kinds]
            for b in self.views.buttons.values():
                b.setVisible(b in there)
                b.setProperty("last", b is there[-1])
                b.style().polish(b)
            if self.current():
                self.views.set(self.current().kind)
        self.three_btn.setVisible(three)
        self.modes.buttons["side"].setProperty("last", not three)
        self.modes.buttons["side"].style().polish(self.modes.buttons["side"])
        cur = self.current()
        if self.mode == "three" and not (cur and cur.at and len(cur.at) > 1):
            self.mode = "single"
            self.modes.set("single")
        self.before_btn.setVisible(any(s.fine for s in self._sources))
        self.before_btn.setEnabled(bool(cur and cur.fine and self.adjusts))
        self._fit_bar()

    def _strip_thumb(self, gen: int, i: int, im: QImage):
        if gen == self._gen:
            self.strip.thumbs[i] = im
            self.strip.update()

    def _say(self):
        self.counter.setText(f"{self.frame + 1} / {self.count}" if self.count else "— / —")
        inf = self._infos.get(self._sources[0].path) if self._sources else None
        img = self.img[0]
        size = f"{inf.w}×{inf.h}" if inf and inf.w else "{}×{}".format(*_size(img)) if img is not None else ""
        rate = f"{self.fps:.3f}".rstrip("0").rstrip(".") + " fps" if self.fps else ""
        three = self.mode == "three"
        nav = self._check_nav and bool(self.checks) and not three
        self.check_nav.setVisible(nav)
        self.test_btn.setVisible(not nav)
        self.meta.setVisible(not nav)
        self.meta.setMaximumWidth(400 if three else 170)
        self.meta.setText(tr("Zoom, background and adjustments apply to all three") if three else
                          " · ".join(x for x in (rate, size) if x))
        k = next((k for k, c in enumerate(self.checks, 1) if c.frame == self.frame), 0)
        self.check_txt.setText(tr("Check {i} of {n}", i=k, n=len(self.checks)) if k else tr("To check: {n}", n=len(self.checks)))
        self.strip.update()
        self.moved.emit(self.frame)

    def _picked(self, _=0):
        self.pause()
        self._to_test()
        self._tools()
        self._say()
        self.request()

    def show_source(self, pick) -> bool:
        """Shows the first source that pick(Src) says yes to."""
        i = next((i for i, s in enumerate(self._sources) if pick(s)), -1)
        if i >= 0:
            self.combo.setCurrentIndex(i)
        return i >= 0

    def show_kind(self, kind: str) -> bool:
        """The best there is of a kind: the test of this frame, then the adjusted picture, then the engine's own."""
        i = self._best(kind)
        if i >= 0:
            self.combo.setCurrentIndex(i)
        return i >= 0

    def _best(self, kind: str) -> int:
        rank = lambda s: (0 if s.at and self.frame in s.at else 1 if s.at is None else 2, not s.fine, not s.cutout)  # noqa: E731
        some = [(rank(s), i) for i, s in enumerate(self._sources) if s.kind == kind]
        return min(some)[1] if some else -1

    def order(self) -> list[int]:
        """The test frames, the big one first."""
        cur = self.current()
        at = cur.at if cur and cur.at else (self.frame,)
        big = at.index(self.frame) if self.frame in at else 0
        return [big, *(k for k in range(len(at)) if k != big)]

    def pick(self, k: int):
        """Test frame k is the big one now."""
        cur = self.current()
        if cur and cur.at and k < len(cur.at):
            self.goto(cur.at[k])

    def pair(self) -> bool:
        """A comparison is with the engine's result, not with the clip."""
        cur = self.current()
        return bool(cur and cur.fine and cur.at is None and not cur.tag and self.adjusts)

    def hold_before(self, on: bool):
        cur = self.current()
        if on != self.before and (not on or cur and cur.fine):
            self.before = on
            self.request()

    def set_mode(self, mode: str):
        if mode not in MODES or not self._sources:
            return
        self.pause()
        cur = self.current()
        if mode == "three" and not (cur and cur.at and len(cur.at) > 1):
            many = lambda s: bool(s.at) and len(s.at) > 1  # noqa: E731
            if not self.show_source(lambda s: many(s) and s.cutout) and not self.show_source(many):
                return
        self.mode = mode
        self.modes.set(mode)
        if mode != "single" and self.combo.currentIndex() == 0 and len(self._sources) > 1:
            self.combo.blockSignals(True)  # comparing the clip with itself shows nothing
            self.combo.setCurrentIndex(next((i for i, s in enumerate(self._sources) if s.cutout),
                                            len(self._sources) - 1))
            self.combo.blockSignals(False)
            self._picked()
        else:
            self._say()
            self.request()

    def hold_near(self, on: bool):
        """While held, the frames before and after take turns with this one."""
        cur = self.current()
        if on and not self._near.isActive() and self.count and cur and cur.at is None:
            self.pause()
            self._near_at = self.frame, 0
            self._near.start()
            self._show_near()
        elif not on and self._near.isActive():
            self._near.stop()
            self.goto(self._near_at[0])

    def _show_near(self):
        at, turn = self._near_at
        self._near_at = at, turn + 1
        self.goto(at + (-1, 0, 1, 0)[turn % 4])

    def set_wipe(self, x: float):
        self.wipe = max(0.0, min(1.0, x))
        self.canvas.update()

    def set_zoom(self, z: float):
        self.zoom = z
        if not z:
            self.pan = QPointF()
        self.zoom_combo.setCurrentIndex(max(0, self.zoom_combo.findData(z)))
        self.canvas.update()

    def fit(self):
        self.set_zoom(0)

    def _bg_picked(self, _):
        key = self.bg_combo.currentData()
        if key == "color":
            col = QColorDialog.getColor(self.bg_color, self, tr("Viewer background"))
            if col.isValid():
                self.bg_color = col
        elif key == "image":
            f, _ = QFileDialog.getOpenFileName(self, tr("Viewer background"), "",
                                               tr("Images") + " (*.png *.jpg *.jpeg *.bmp *.webp);;"
                                               + tr("All files") + " (*)")
            im = QImage(f) if f else QImage()
            if not im.isNull():
                self.bg_image = im
            elif self.bg_image is None:
                key = "checker"
                self.bg_combo.setCurrentIndex(0)
        self.bg = key
        self.canvas.update()

    # ------------------------------------------------------------ moving in the clip

    def goto(self, i: int):
        if not self.count:
            return
        self.pause()
        i = max(0, min(self.count - 1, i))
        cur = self.current()
        if cur is not None and cur.at is not None and i not in cur.at:
            self.combo.blockSignals(True)  # the test result is of its own frames only
            here = [s if s.at is None else None for s in self._sources]
            self.combo.setCurrentIndex(next((k for k, s in enumerate(here) if s and s.kind and s.kind == cur.kind and (
                s.fine or not any(x and x.fine and x.kind == s.kind for x in here))), 0))
            self.combo.blockSignals(False)
            self._tools()
        self.frame = i
        self._say()
        self.request()

    def step(self, d: int):
        self.goto(self.frame + d)

    def key(self, e) -> bool:
        """The viewer's keys, for a focused widget that doesn't use them itself. True if it was one."""
        if e.key() == Qt.Key.Key_Backslash and self.before_btn.isEnabled():
            self.hold_before(True)  # keyReleaseEvent of the screen lets it go
            return True
        if e.key() == Qt.Key.Key_N and self.checks and not e.modifiers() & ~Qt.KeyboardModifier.ShiftModifier:
            self.step_check(-1 if e.modifiers() else 1)
            return True
        if e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier or not self._sources:
            return False
        if e.key() == Qt.Key.Key_X and self.check_here():
            self.seen.emit(self.frame)
            return True
        if e.key() == Qt.Key.Key_V:
            self.hold_near(True)  # let go as "\\" is
            return True
        n = (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3).index(e.key()) if Qt.Key.Key_1 <= e.key() <= Qt.Key.Key_3 else -1
        if self.mode == "three" and n >= 0:
            self.pick(n)
            return True
        fn = {Qt.Key.Key_Space: self.play, Qt.Key.Key_Left: lambda: self.step(-1),
              Qt.Key.Key_Right: lambda: self.step(1), Qt.Key.Key_Home: lambda: self.goto(0),
              Qt.Key.Key_End: lambda: self.goto(self.count - 1), Qt.Key.Key_1: lambda: self.set_mode("single"),
              Qt.Key.Key_2: lambda: self.set_mode("wipe"), Qt.Key.Key_3: lambda: self.set_mode("side"),
              Qt.Key.Key_F: self.fit, Qt.Key.Key_I: lambda: self.span_end.emit(False),
              Qt.Key.Key_O: lambda: self.span_end.emit(True), Qt.Key.Key_D: self.span_drop.emit,
              Qt.Key.Key_T: lambda: self.test_btn.isEnabled() and self.test_frame.emit()}.get(e.key())
        if fn:
            fn()
        return bool(fn)

    # ------------------------------------------------------------ one frame

    def _slots(self) -> dict[int, tuple[Src, int, bool]]:
        """What each picture shows: the source, its frame, and whether without the adjustments."""
        cur = self.current()
        if cur is None:
            return {}
        if self.mode == "three":
            return {k: (cur, k, self.before) for k in range(len(cur.at))}
        i = cur.at.index(self.frame) if cur.at and self.frame in cur.at else self.frame - cur.first
        now = (cur, i, self.before)
        if self.before and cur.tag:
            now = (self._sources[0], self.frame, False)
        if self.mode == "single":
            return {1: now}
        return {0: (cur, i, True) if self.pair() else (self._sources[0], self.frame, False), 1: now}

    def request(self):
        """Read the frame(s) the playhead is on."""
        if self._play:
            return
        slots = self._slots()
        for slot in range(3):
            if slot in slots:
                self._grab(slot, *slots[slot])
            else:
                self.img[slot] = self._asked[slot] = None
        self.canvas.update()

    def adjusted(self):
        """The settings of the fine adjust changed: only the pictures that have it are drawn again."""
        self._stop_walk()
        for slot, (s, i, before) in self._slots().items():
            if s.fine and not before:
                self._grab(slot, s, i, before)
        self.canvas.update()

    def _grab(self, slot: int, s: Src, i: int, before: bool):
        self._asked[slot] = None
        if s.parts and not any(a <= i <= b for a, b in s.parts):  # an empty checkerboard would look like a failed key
            self._again[slot], self._procs[slot] = False, None
            self._drawn(slot, None, tr("This frame is between two ranges, so it wasn't keyed."))
            return
        if s.fine:
            mine = self._asked[slot] = object()
            if self.refine:
                self.refine(slot, s, i, before, self._walk is not None,
                            lambda img, text: self._asked[slot] is mine and self._drawn(slot, img, text))
            return
        if self._procs[slot] is not None:
            self._again[slot] = True
            return
        inf = self._infos.get(s.path)
        if inf is None:
            return  # asked again when ffprobe answers
        args = frame_args(s.path, inf, i)
        if args is None:
            self.img[slot], self.msg[slot] = None, tr("This output has no frame here.")
            return
        p = QProcess(self)
        self._procs[slot] = p
        p.finished.connect(lambda code, _s: self._grabbed(slot, s, p, code))
        p.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._grabbed(slot, s, p, -1))
        p.start("ffmpeg", ["-v", "error", *args, *(["-vf", *c] if (c := curve(s.linear, inf)) else []),
                           "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-compression_level", "1", "-"])

    def _grabbed(self, slot: int, s: Src, p: QProcess, code: int):
        if self._procs[slot] is not p:
            return
        self._procs[slot] = None
        if self._asked[slot] is not None:  # the slot shows an adjusted frame by now
            self._again[slot] = False
            p.deleteLater()
            return
        img = QImage.fromData(bytes(p.readAllStandardOutput())) if code == 0 else QImage()
        err = bytes(p.readAllStandardError()).decode(errors="replace").strip() if code != -1 else ""
        p.deleteLater()
        if img.isNull():
            self.img[slot] = None
            self.msg[slot] = (tr("ffmpeg is missing. Open Settings and run step 1, Helper tools.") if code == -1
                              else tr("This frame could not be read.") + ("\n" + err[-200:] if err else ""))
        else:
            self.img[slot] = _for_screen(img)
        self._say()
        self.canvas.update()
        if self._again[slot]:
            self._again[slot] = False
            self.request()

    def _drawn(self, slot: int, img: QImage | None, text: str):
        """A frame from refine.py."""
        self._asked[slot] = None
        self.img[slot], self.msg[slot] = None if img is None else _for_screen(img), text
        self._say()
        self.canvas.update()
        if self._walk is not None:
            self._walk.discard(slot)
            if not self._walk:
                now = time.monotonic()
                self._due = max(now, self._due + 1 / (self.fps or 24))  # never faster than the clip
                QTimer.singleShot(round(1000 * (self._due - now)), self._next_step)

    # ------------------------------------------------------------ playback

    def _next_step(self):
        """shortcut: adjusted frames play as fast as refine.py draws them, which for big pictures is slower than the
        clip; once applied, the file itself plays at the clip's speed."""
        if self._walk is None:
            return
        if self.frame >= self._ends()[1]:
            self.pause()
            self.request()
            return
        self.frame += 1
        self._walk = set(self._slots())
        self.request()

    def _stop_walk(self):
        if self._walk is not None:
            self._walk = None
            self._play_icon(False)

    def _play_icon(self, on: bool):
        self.play_btn.set_icon("pause" if on else "play", 20)
        self.play_btn.setToolTip(tr("Pause (Space)") if on else tr("Play (Space)"))
        self.played.emit()

    def _ends(self) -> tuple[int, int]:
        """The first and the last frame of the clip that what is shown has."""
        cur = self.current()
        inf = self._infos.get(cur.path) if cur and cur.at is None else None
        return (cur.first, min(self.count, cur.first + inf.n) - 1) if inf and inf.n > 1 else (0, self.count - 1)

    def play(self):
        """Start or pause. Each picture comes from one ffmpeg that reads at the clip's own speed (-re).
        shortcut: in a comparison each side shows its newest frame, so a slow decoder can lag a frame behind;
        pausing reads both again at the same frame. Sync by frame number if that ever shows."""
        if self.playing:
            self.pause()
            self.request()
            return
        if not self.count:
            return
        a, b = self._ends()
        if not a <= self.frame < b and self.mode != "three":
            self.frame = a
        slots = self._slots()
        if any(s.fine and s.at is None and (before or not s.done) for s, _, before in slots.values()):
            self._walk, self._due = {-1}, time.monotonic()
            self._play_icon(True)
            self.frame -= 1  # the first step comes back to it
            self._next_step()
            return
        for slot, (s, i, _) in slots.items():
            inf, img, path = self._infos.get(s.path), self.img[slot], s.path
            if inf is None or s.at is not None or is_still(s.path) or img is None:
                continue
            if s.done:
                path = s.done
                inf = Info(inf.n, inf.fps, inf.w, inf.h, _frames(path) if path.is_dir() else None)
            iw, ih = _size(img)
            dpr = self.canvas.devicePixelRatioF()
            h = int(min(ih, max(180, self.canvas.frame_rect(self.canvas.areas()[0]).height() * dpr))) // 2 * 2
            w = round(h * iw / ih) // 2 * 2
            if inf.frames is not None:
                if not 0 <= i < len(inf.frames):
                    continue
                src = ["-f", "concat", "-safe", "0", "-i", str(self._list(slot, inf.frames[i:]))]
            else:
                src = frame_args(path, inf, i)
                if src is None:
                    continue
            p = QProcess(self)
            p.readyReadStandardOutput.connect(lambda slot=slot, p=p, w=w, h=h: self._played(slot, p, w, h))
            p.finished.connect(lambda *_a, slot=slot, p=p: self._play_ended(slot, p))
            self._play[slot] = p
            p.start("ffmpeg", ["-v", "error", "-re", *src, "-an", "-vf",
                               ",".join([*curve(s.linear, inf), f"scale={w}:{h}"]), "-pix_fmt", "rgba",
                               "-f", "rawvideo", "-"])
        if self._play:
            self._lead, self._first = min(self._play), True
            self._play_icon(True)

    def _list(self, slot: int, frames: list[Path]) -> Path:
        f = Path(tempfile.gettempdir()) / f"ck2-gui-play-{os.getpid()}-{slot}.txt"
        d = 1 / (self.fps or 24)
        f.write_text("ffconcat version 1.0\n" + "".join(
            "file '%s'\nduration %.6f\n" % (p.as_posix().replace("'", "'\\''"), d) for p in frames),
            encoding="utf-8")
        if f not in self._lists:
            self._lists.append(f)
        return f

    def _played(self, slot: int, p: QProcess, w: int, h: int):
        if self._play.get(slot) is not p:
            return
        n = w * h * 4
        while p.bytesAvailable() >= n:
            self.img[slot] = QImage(p.read(n).data(), w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            if slot == self._lead:
                if self._first:
                    self._first = False  # the frame the playhead is already on
                elif self.frame < self.count - 1:
                    self.frame += 1
        self.counter.setText(f"{self.frame + 1} / {self.count}")
        self.strip.update()
        self.canvas.update()
        self.played.emit()

    def _play_ended(self, slot: int, p: QProcess):
        if self._play.get(slot) is p and slot == self._lead:
            self.pause()
            self.request()

    def pause(self):
        self._stop_walk()
        if not self._play:
            return
        procs, self._play = self._play, {}
        for p in procs.values():
            p.kill()
            p.waitForFinished(1000)
            p.deleteLater()
        self._play_icon(False)

    @property
    def playing(self) -> bool:
        return bool(self._play) or self._walk is not None

    def cleanup(self):
        """Closing the window: no ffmpeg of the viewer stays behind."""
        self.pause()
        self._gen += 1
        for i, p in enumerate(self._procs):
            if p is not None:
                self._procs[i] = None
                p.kill()
                p.waitForFinished(1000)
        self.media.stop()
        for f in self._lists:
            try:
                f.unlink()
            except OSError:
                pass
