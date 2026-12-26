"""What the Mask and the Remove screens share: picking an object with points, boxes and lassos, SAM tracking it
through the clip in roto_worker.py, the viewer with its two pages (the frame being picked on, and the result) and
the transport under them. mask_tab.py and remove_tab.py have what each of them does with the tracked mask."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
from pathlib import Path

from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush, QColor, QCursor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
    QRegion, QShortcut, QTextOption,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGraphicsEllipseItem,
    QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsTextItem, QGraphicsView, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QStackedWidget, QStyle, QStyleOptionSlider,
    QToolButton, QVBoxLayout, QWidget,
)

from . import jobs, ui
from .i18n import N_, tr
from .jobs import Job
from .plat import BACKEND, IS_MAC
from .preview import ZOOMS, PreviewPane
from .procs import LogView, ask
from .settings import AppSettings

from .tools import resource_root  # noqa: E402
WORKER = resource_root() / "ck2" / "roto_worker.py"  # a plain file in the packaged app too
MODELS = [("facebook/sam2.1-hiera-large", N_("SAM 2.1 Large – best edges (~0.9 GB)")),
          ("facebook/sam2.1-hiera-base-plus", N_("SAM 2.1 Base+ – balanced (~0.3 GB)")),
          ("facebook/sam2.1-hiera-small", N_("SAM 2.1 Small – faster")),
          ("facebook/sam2.1-hiera-tiny", N_("SAM 2.1 Tiny – fastest")),
          ("Zarxrax/SAM2Anime", N_("SAM 2.1 Anime – drawn animation"))]
SAM3 = ("facebook/sam3", N_("SAM 3 – newest (needs a token)"))
UNDO_KEY = QKeySequence.StandardKey.Undo
OBJ_COLORS = ["#3ddc84", "#4fa3ff", "#ffb347", "#ff6bd6", "#b388ff", "#ffd54f"]
DISPLAY_MAX = 1280  # SAM works at 1024 internally; frames and masks are this wide
# The final matte needs the clip's full resolution (SAM gets its own 1024 copy inside the worker).


def roto_env_python(engine: Path) -> Path:
    """The Roto environment's Python (<engine>/roto-env), made by Setup → Roto models."""
    from .tools import IS_WIN
    env = Path(engine) / "roto-env"
    return env / ("Scripts/python.exe" if IS_WIN else "bin/python")


LONG = {"track", "matte", "videomama", "export_hint", "garbage", "export_matte", "shapes", "remove", "fill", "write"}
# ==================================================================== worker client

class RotoWorker(QProcess):
    """JSON-lines client for roto_worker.py. One command in flight at a time."""

    log = Signal(str)
    progress = Signal(int, int)
    died = Signal()
    settled = Signal()  # a command ended and nothing waits

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.readyReadStandardOutput.connect(self._out)
        self.readyReadStandardError.connect(
            lambda: self.log.emit(bytes(self.readAllStandardError()).decode(errors="replace")))
        self.finished.connect(lambda *_: self._on_exit())
        self.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._on_exit())
        self._buf = ""
        self._queue: list[tuple[dict, object]] = []
        self._pending = None
        self.ready = False
        self.ending = False  # stopped by this app, it didn't break
        self.model = None
        self.device = "?"
        self.session_dir = None

    def start_worker(self, python: Path, cwd: Path, extra_env: dict | None = None, args=(str(WORKER),)):
        env = QProcessEnvironment.systemEnvironment()
        for k, v in (extra_env or {}).items():
            if v:
                env.insert(k, v)
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        for k in ("CK2_ROTO_RANDOM_WEIGHTS", "CK2_ROTO_DEVICE"):
            if os.environ.get(k):
                env.insert(k, os.environ[k])
        self.setProcessEnvironment(env)
        self.setWorkingDirectory(str(cwd))
        self.ready = self.ending = False
        self.model = None
        self.start(str(python), list(args))

    def running(self) -> bool:
        return self.state() != QProcess.ProcessState.NotRunning

    def busy(self) -> bool:
        return self._pending is not None or bool(self._queue)

    def working(self) -> bool:
        """A long job whose result would be lost (not loading a model or a quick preview)."""
        return self.doing(LONG)

    def doing(self, cmds) -> bool:
        return any(c.get("cmd") in cmds for c, _ in ([self._pending] if self._pending else []) + self._queue)

    def send(self, cb=None, **cmd):
        if not self.running():  # it could not start, or it just ended
            QTimer.singleShot(0, self, lambda: cb and cb({"ok": False, "error": "stopped"}))
            return
        self._queue.append((cmd, cb))
        self._pump()

    def _pump(self):
        if self._pending is not None or not self._queue or not self.ready:
            return
        cmd, cb = self._queue.pop(0)
        self._pending = (cmd, cb)
        self.write((json.dumps(cmd) + "\n").encode())

    def _out(self):
        self._buf += bytes(self.readAllStandardOutput()).decode(errors="replace")
        *lines, self._buf = self._buf.split("\n")
        for line in lines:
            if not line.startswith("@@"):
                if line.strip():
                    self.log.emit(line + "\n")
                continue
            msg = json.loads(line[2:])
            if msg.get("ready"):
                self.ready = True
                self.device = msg.get("device", "?")
                self.log.emit(f"[worker] ready on {self.device} (torch {msg.get('torch')})\n")
                self._pump()
            elif "progress" in msg:
                self.progress.emit(int(msg["progress"]), int(msg["total"]))
            else:
                cmd, cb = self._pending or ({}, None)
                self._pending = None
                if not msg.get("ok") and msg.get("error") != "no frame":  # outside what was keyed: the viewer says so
                    self.log.emit(f"[error] {msg.get('error')}\n")
                if cb:
                    cb(msg)
                self._pump()
                if not self.busy():
                    self.settled.emit()

    def _on_exit(self):
        # one that ends before it is ready answers what waits for it too
        pending = ([self._pending] if self._pending else []) + ([] if self.ready else self._queue)
        self._pending, self._queue, self.ready, self.model = None, [], False, None
        self.session_dir = None
        for _cmd, cb in pending:
            if cb:
                cb({"ok": False, "error": "stopped"})
        self.died.emit()
        self.settled.emit()

    def stop_worker(self, wait_ms=3000):
        if not self.running():
            return
        self.ending = True
        if self.ready and self._pending is None:
            self.write(b'{"cmd": "quit"}\n')
            if self.waitForFinished(wait_ms):
                return
        self.kill()
        self.waitForFinished(2000)


# ==================================================================== viewer

class RotoView(QGraphicsView):
    clicked = Signal(float, float, int)        # x, y, label (1 include / 0 exclude)
    boxed = Signal(float, float, float, float)
    lassoed = Signal(list, int)                # polygon [[x, y], ...], op (1 add / 0 cut away)
    drawing = Signal(list)                     # the magnetic lasso so far
    painted = Signal(list, int)                # a stroke of the brush [[x, y], ...], op (1 paint / 0 erase)
    sized = Signal(float)                      # the brush, in pixels of the picture
    zoomed = Signal(float)                     # screen pixels for one of the picture; 0: fitted
    wanted = Signal()                          # a click while no clip is loaded

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#151515"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.frame_item = QGraphicsPixmapItem()
        self.mask_item = QGraphicsPixmapItem()
        self.mask_item.setOpacity(0.55)
        self.scene().addItem(self.frame_item)
        self.scene().addItem(self.mask_item)
        self.msg_item = QGraphicsTextItem()
        self.msg_item.setDefaultTextColor(QColor("#9a9a9a"))
        self.msg_item.setTextWidth(460)
        self.msg_item.document().setDefaultTextOption(QTextOption(Qt.AlignmentFlag.AlignHCenter))
        self.start_btn = QPushButton(self.viewport())  # over the message, while a clip waits to be opened
        self.start_btn.setObjectName("primary")
        self.start_btn.setProperty("big", True)
        self.start_btn.clicked.connect(self.wanted)
        self.start_btn.hide()
        self.scene().addItem(self.msg_item)
        self._marks: list = []
        self._drag = None
        self._band = None
        self._lasso: list[QPointF] | None = None
        self._lasso_item = None
        self._lasso_op = 1
        self._fit = True
        self.tool = "point"  # point / box / lasso / magnet / wand / brush / eraser
        self._things: list = []  # (path, regions, item) of what the wand found on this frame, the smallest first
        self.brush, self.soft = 40.0, 0.5  # its width in pixels of the picture, and the soft part of it
        self._stroke = None  # (points, op, item) while painting
        self._sizing = None  # Shift+drag: where it started and the width then
        self._rings = [QGraphicsEllipseItem(), QGraphicsEllipseItem()]  # the brush, and where it starts to fade
        for it, style in zip(self._rings, (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine)):
            it.setPen(QPen(QColor("#FFFFFF"), 0, style))
            it.setZValue(9)
            it.hide()
            self.scene().addItem(it)
        self.viewport().setMouseTracking(True)

    @property
    def paints(self) -> bool:
        return self.tool in ("brush", "eraser")

    def set_brush(self, width: float, soft: float):
        self.brush, self.soft = width, soft
        self._ring(self._rings[0].rect().center())

    def _ring(self, at: QPointF | None):
        for it, k in zip(self._rings, (1.0, 1 - self.soft)):
            r = self.brush / 2 * k
            if at is not None:
                it.setRect(QRectF(at.x() - r, at.y() - r, 2 * r, 2 * r))
            it.setVisible(at is not None and self.paints and self.underMouse() and not self.frame_item.pixmap().isNull())

    def leaveEvent(self, e):
        self._ring(None)
        super().leaveEvent(e)

    def set_tool(self, tool: str):
        self.tool = tool
        self._ring(None)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if tool != "point"
                                  else Qt.CursorShape.ArrowCursor)

    def set_things(self, things: list[dict]):
        for *_, it in self._things:
            self.scene().removeItem(it)
        self._things = []
        kinds = {"person": tr("Person"), "animal": tr("Animal")}
        for t in things:
            path = QPainterPath()
            for g in t["regions"]:
                path.addPolygon(QPolygonF([QPointF(x, y) for x, y in g["poly"]]))
                path.closeSubpath()
            it = QGraphicsPathItem(path)
            it.setToolTip(kinds.get(t["kind"], tr("Object")))
            it.setZValue(5)
            self.scene().addItem(it)
            self._things.append((path, t["regions"], it))
        self._things.sort(key=lambda t: t[0].boundingRect().width() * t[0].boundingRect().height())
        self._point_out(self.mapToScene(self.viewport().mapFromGlobal(QCursor.pos())))

    def thing(self, at: QPointF):
        return next((t for t in self._things if t[0].contains(at)), None)

    def _point_out(self, at: QPointF):
        over = self.thing(at)
        for t in self._things:
            pen = QPen(QColor("#FFD54F") if t is over else QColor(255, 255, 255, 150), 2 if t is over else 1.25)
            pen.setCosmetic(True)
            t[2].setPen(pen)
            t[2].setBrush(QColor(255, 213, 79, 70) if t is over else QBrush())

    def _place_start(self):
        b, r = self.start_btn, self.viewport().rect()
        b.adjustSize()
        b.move(r.center().x() - b.width() // 2, r.center().y() - round(self.msg_item.boundingRect().height() / 2) - b.height() - 6)

    def set_message(self, text: str, button: str = ""):
        """Shown while no frame is loaded (the viewer would otherwise be black)."""
        self.start_btn.setText(button)
        self.start_btn.setVisible(bool(button))
        self.msg_item.setPlainText(text)
        self.msg_item.setVisible(True)
        if self.frame_item.pixmap().isNull():
            r = self.msg_item.boundingRect().adjusted(-40, -40, 40, 40)
            self.scene().setSceneRect(r)
            self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
            self.resetTransform()
            self.centerOn(self.msg_item)
            self._place_start()

    def clear_frame(self, text: str):
        self.frame_item.setPixmap(QPixmap())
        self.mask_item.setPixmap(QPixmap())
        self.set_marks([], None, "#000")
        self.set_message(text)

    def set_frame(self, pix: QPixmap):
        self.msg_item.setVisible(False)
        self.start_btn.hide()
        first = self.frame_item.pixmap().isNull()
        self.frame_item.setPixmap(pix)
        self.scene().setSceneRect(QRectF(pix.rect()))
        if first or self._fit:
            self.fitInView(self.frame_item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_mask(self, mask: QImage | None, color: str):
        if mask is None or mask.isNull():
            self.mask_item.setPixmap(QPixmap())
            return
        over = QImage(mask.size(), QImage.Format.Format_ARGB32_Premultiplied)
        over.fill(QColor(color))
        over.setAlphaChannel(mask.convertToFormat(QImage.Format.Format_Grayscale8))
        over.setDevicePixelRatio(mask.devicePixelRatio())  # a mask smaller than the frame covers all of it
        self.mask_item.setPixmap(QPixmap.fromImage(over))

    def set_marks(self, points, box, color, dim_points=(), regions=(), dim_regions=()):
        for it in self._marks:
            self.scene().removeItem(it)
        self._marks = []
        r = max(4.0, self.frame_item.pixmap().width() / 220)
        for reg, dim in [(g, False) for g in regions] + [(g, True) for g in dim_regions]:
            poly = QPolygonF([QPointF(x, y) for x, y in reg.get("poly", [])])
            if poly.size() < 3:
                continue
            col = QColor("#3ddc84" if reg.get("op", 1) else "#ff5252")
            path = QPainterPath()
            path.addPolygon(poly)
            path.closeSubpath()
            it = QGraphicsPathItem(path)
            pen = QPen(col, max(1.5, r / 3),
                       Qt.PenStyle.SolidLine if reg.get("exact", True) else Qt.PenStyle.DashLine)
            fill = QColor(col)
            fill.setAlpha(25 if dim else 45)
            if dim:
                pen.setColor(QColor(col.red(), col.green(), col.blue(), 110))
            it.setPen(pen)
            it.setBrush(QBrush(fill, Qt.BrushStyle.SolidPattern if reg.get("op", 1)
                               else Qt.BrushStyle.BDiagPattern))
            if not reg.get("op", 1):
                fill.setAlpha(90 if dim else 170)  # hatch lines need more than a wash
                it.setBrush(QBrush(fill, Qt.BrushStyle.BDiagPattern))
            self.scene().addItem(it)
            self._marks.append(it)
        for (x, y), lab, dim in [(p, lab, False) for p, lab in points] + \
                                [(p, lab, True) for p, lab in dim_points]:
            fill = QColor("#3ddc84" if lab else "#ff5252")
            if dim:
                fill.setAlpha(90)
            shape = QGraphicsEllipseItem if lab else QGraphicsRectItem  # round adds, square subtracts
            it = shape(x - r, y - r, 2 * r, 2 * r)
            it.setBrush(QBrush(fill))
            it.setPen(QPen(QColor("white" if not dim else "#777"), r / 3))
            self.scene().addItem(it)
            self._marks.append(it)
        if box:
            x0, y0, x1, y1 = box
            it = QGraphicsRectItem(x0, y0, x1 - x0, y1 - y0)
            pen = QPen(QColor(color), max(2.0, r / 2), Qt.PenStyle.DashLine)
            it.setPen(pen)
            self.scene().addItem(it)
            self._marks.append(it)

    # ---- interaction
    def mousePressEvent(self, e):
        if self.frame_item.pixmap().isNull():
            if e.button() == Qt.MouseButton.LeftButton:
                self.wanted.emit()
            return
        p = self.mapToScene(e.position().toPoint())
        mods = e.modifiers()
        left = e.button() == Qt.MouseButton.LeftButton
        if self.paints and e.button() != Qt.MouseButton.MiddleButton:
            if left and mods & Qt.KeyboardModifier.ShiftModifier:
                self._sizing = p, self.brush
                return
            op = int(left and not mods & Qt.KeyboardModifier.AltModifier and self.tool == "brush")
            it = QGraphicsPathItem()
            it.setPen(QPen(QColor(79, 163, 255, 120) if op else QColor(255, 82, 82, 120), self.brush,
                           Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            self.scene().addItem(it)
            self._stroke = [], op, it
            self._paint_to(p)
            return
        if left and (mods & Qt.KeyboardModifier.ShiftModifier or self.tool == "box"):
            self._drag = p
            self._band = QGraphicsRectItem(QRectF(p, p))
            self._band.setPen(QPen(QColor("#ffd54f"), 2, Qt.PenStyle.DashLine))
            self.scene().addItem(self._band)
            return
        if e.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            return super().mousePressEvent(e)
        if self.tool in ("lasso", "magnet") and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            cut = e.button() == Qt.MouseButton.RightButton or bool(mods & Qt.KeyboardModifier.AltModifier)
            self._lasso_op = 0 if cut else 1
            self._lasso, self._snapped = [p], ([], 0)
            self._lasso_item = QGraphicsPathItem()
            col = QColor("#ff5252" if cut else "#3ddc84")
            self._lasso_item.setPen(QPen(col, 2))
            col.setAlpha(40)
            self._lasso_item.setBrush(QBrush(col))
            self.scene().addItem(self._lasso_item)
            return
        if not self.frame_item.contains(p):
            return
        if left:
            alt = mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ControlModifier)
            self.clicked.emit(p.x(), p.y(), 0 if alt else 1)
        elif e.button() == Qt.MouseButton.RightButton:
            self.clicked.emit(p.x(), p.y(), 0)

    def _paint_to(self, p: QPointF):
        pts, _, it = self._stroke
        if pts and (p - pts[-1]).manhattanLength() * self.transform().m11() < 2:
            return
        pts.append(p)
        path = QPainterPath(pts[0])
        for q in pts[1:] or [pts[0] + QPointF(.01, 0)]:  # one click is a dot
            path.lineTo(q)
        it.setPath(path)

    def mouseMoveEvent(self, e):
        p = self.mapToScene(e.position().toPoint())
        if self._sizing is not None:
            at, was = self._sizing
            self.sized.emit(max(1.0, was + 2 * (p.x() - at.x())))
            return
        if self.paints:
            self._ring(p)
        if self._stroke is not None:
            self._paint_to(p)
            return
        if self._drag is not None and self._band is not None:
            self._band.setRect(QRectF(self._drag, p).normalized())
            return
        if self._lasso is not None:
            last = self._lasso[-1]
            if (p - last).manhattanLength() * self.transform().m11() >= 3:  # ~3 screen pixels apart
                self._lasso.append(p)
                self.show_lasso([], 0)
                if self.tool == "magnet":
                    self.drawing.emit([[q.x(), q.y()] for q in self._lasso])
            return
        self._point_out(p)
        super().mouseMoveEvent(e)

    def show_lasso(self, snapped: list, n: int):
        """The line being drawn: its first n points are where the magnet put them."""
        if self._lasso is None:
            return
        if n:
            self._snapped = [QPointF(x, y) for x, y in snapped], n
        line, n = self._snapped
        path = QPainterPath()
        path.addPolygon(QPolygonF(line + self._lasso[n:]))
        self._lasso_item.setPath(path)

    def mouseReleaseEvent(self, e):
        self._sizing = None
        if self._stroke is not None:
            pts, op, it = self._stroke
            self._stroke = None
            self.scene().removeItem(it)
            self.painted.emit([[q.x(), q.y()] for q in pts], op)
            return
        if self._drag is not None:
            start = self._drag
            rect = self._band.rect().intersected(self.frame_item.boundingRect())
            self.scene().removeItem(self._band)
            self._drag, self._band = None, None
            if rect.width() > 4 and rect.height() > 4:
                self.boxed.emit(rect.left(), rect.top(), rect.right(), rect.bottom())
            elif self.tool == "box" and self.frame_item.contains(start):
                self.clicked.emit(start.x(), start.y(), 1)  # a click with the box tool: a point
            return
        if self._lasso is not None:
            pts, op = self._lasso, self._lasso_op
            self.scene().removeItem(self._lasso_item)
            self._lasso, self._lasso_item = None, None
            r = self.frame_item.boundingRect()
            poly = [[round(min(max(q.x(), 0), r.width()), 1), round(min(max(q.y(), 0), r.height()), 1)]
                    for q in pts]
            area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                           in zip(poly, poly[1:] + poly[:1], strict=False))) / 2
            if len(poly) >= 3 and area > 16:
                self.lassoed.emit(poly, op)
            return
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        e.accept()  # right-click = exclude point / cut lasso, never a menu

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self._fit = False
        self.scale(f, f)
        self.zoomed.emit(self.transform().m11() * self.devicePixelRatioF())

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.MiddleButton:
            self.fit()

    def set_zoom(self, z: float):
        """z screen pixels for one of the picture."""
        self._fit = False
        self.resetTransform()
        self.scale(z / self.devicePixelRatioF(), z / self.devicePixelRatioF())
        self.zoomed.emit(z)

    def fit(self):
        self._fit = True
        self.zoomed.emit(0)
        self.fitInView(self.frame_item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.frame_item.pixmap().isNull() and self.msg_item.isVisible():
            self.centerOn(self.msg_item)
            self._place_start()
        if self._fit and not self.frame_item.pixmap().isNull():
            self.fitInView(self.frame_item, Qt.AspectRatioMode.KeepAspectRatio)


# ==================================================================== tab

class Timeline(QSlider):
    """The frame slider, with bands (frames painted, or to be made again) and marks (frames with a selection)."""

    def __init__(self, orientation):
        super().__init__(orientation)
        self.bands: list[tuple[int, int]] = []
        self.marks: list[int] = []

    def show_on(self, bands, marks):
        if (bands, marks) != (self.bands, self.marks):
            self.bands, self.marks = bands, marks
            self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        opt, st = QStyleOptionSlider(), self.style()
        self.initStyleOption(opt)
        groove, handle = (st.subControlRect(QStyle.ComplexControl.CC_Slider, opt, sc, self) for sc in
                          (QStyle.SubControl.SC_SliderGroove, QStyle.SubControl.SC_SliderHandle))
        n, y = max(1, self.maximum()), handle.center().y() + 1
        x = lambda i: groove.x() + handle.width() / 2 + i / n * (groove.width() - handle.width())  # noqa: E731
        p = QPainter(self)
        p.setClipRegion(QRegion(self.rect()) - QRegion(handle, QRegion.RegionType.Ellipse))
        p.setPen(QPen(QColor(ui.C["acc"]), 1))
        p.setBrush(QColor(79, 163, 255, 90))
        for a, b in self.bands:
            p.drawRect(QRectF(x(a) - 1, y - 6, max(3.0, x(b) - x(a) + 2), 11))
        for i in self.marks:
            p.fillRect(QRectF(x(i) - 1, y - 8, 2, 15), QColor(ui.C["warn"]))


class RotoTab(QWidget):
    applied = Signal(object)  # Job
    request_key = Signal(object)  # key this clip
    request_setup = Signal()
    _tabs: list = []  # the Mask and the Remove tab: only one keeps a model in GPU memory
    NAME = NS = ""    # set by each: its name, and its settings keys
    # Whole sentences per tab: word order changes between languages.
    GROUP_TEXT = N_("1 · Select what to keep")
    POINT_TIP = N_("Click what you want to keep. Right-click to take an area out of the selection.")
    ADD_TIP = N_("Add another person or prop. All objects are combined into one matte.")
    EMPTY_TEXT = N_("Select what to keep with a point, a box, a lasso or the wand.")
    FIRST_TEXT = N_("Select what to keep first.")
    RESET_TEXT = N_("This deletes the selection and the tracked masks for {name}. You cannot undo this.")
    WORK = ("live", "masks", "objects", "matte")  # what goes with it, in the working folder
    SHOWS: tuple = ()   # what the viewer can show (N_ texts); the first one is where the selection is made
    RESULT: tuple = ()  # those of them that the second page draws, not the page where the mask is edited
    AFTER = (3,)        # the steps to open once there is a mask
    _stopped_by_user = False

    def __init__(self, settings: AppSettings, key_tab, parent=None):
        super().__init__(parent)
        self.s = settings
        self.key = key_tab
        self.name, self.ns = self.NAME, self.NS
        RotoTab._tabs.append(self)
        self.worker = RotoWorker(self)
        self.worker.log.connect(lambda t: self.log.feed(t))
        self.worker.progress.connect(self._on_progress)
        self.worker.died.connect(self._on_worker_died)
        self.drawers: list[RotoWorker] = []  # the processes that draw what the viewer shows
        self.job: Job | None = None
        self.asked: Job | None = None  # the clip the user asked for: only this one opens by itself
        self.dir: Path | None = None
        self.nframes = 0
        self.frame = 0
        self.full = (0, 0)
        self.fps = 24.0
        self.prompts: dict[str, dict[str, dict]] = {}
        self.undo: list[tuple[str, str, dict | None]] = []
        self.obj = "1"
        self.tracked = False
        self.stale = False
        self.edges_used = ""  # "matanyone", "videomama" or "sam": what the matte was made with
        self._base: dict | None = None  # the state as it was read: nothing is written until it differs
        self._track_id = ""
        self._edited = self.SHOWS[0]  # what the first page shows
        self._after = self._action = None
        self._quiet = True  # controls are being set, not used
        self._prompt_dirty = False
        self._prompt_busy = False
        self._handed = False  # the Key screen has what was made of this clip
        self._extract: QProcess | None = None
        self._tick = QTimer(self, singleShot=True, interval=80)
        self._tick.timeout.connect(self._refresh)
        self._found: dict[int, list] = {}  # what the wand found on each frame
        self._looking = self._snapping = False
        self._drawn: list | None = None  # the magnetic lasso, as it is now, while an older one is being moved
        self._look = QTimer(self, singleShot=True, interval=150)
        self._look.timeout.connect(self._find_things)
        self._clock = QTimer(self)  # playing where the mask is edited
        self._clock.timeout.connect(self._next_frame)
        self._save_timer = QTimer(self, singleShot=True, interval=600)
        self._save_timer.timeout.connect(self._save_state)
        self._build_ui()
        self._quiet = False
        self._reopen_timer = QTimer(self, singleShot=True, interval=0)
        self._reopen_timer.timeout.connect(self._reopen)
        self.worker.settled.connect(self._others_settled)
        self.refresh_clips()
        self._update_enabled()

    # ================================================================ UI

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.banner = ui.Banner()
        self.banner.linkActivated.connect(lambda _: self.request_setup.emit())
        root.addWidget(self.banner)
        body = QHBoxLayout()
        body.setSpacing(0)
        root.addLayout(body, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        tools = self.tools = QHBoxLayout(bar)
        tools.setContentsMargins(10, 0, 10, 0)
        tools.setSpacing(8)
        seg = self.tool_seg = ui.Seg()
        self.tool_btns: dict[str, QToolButton] = {}
        alt = "⌥" if IS_MAC else "Alt"
        for key, text, tip in (
                ("point", tr("Point") + "  P", tr(self.POINT_TIP)),
                ("box", tr("Box") + "  B", tr("Drag a rectangle around an object or area.")),
                ("lasso", tr("Lasso") + "  L", tr("Draw around an area to add it; right-drag or {alt}+drag "
                                                  "subtracts an area.", alt=alt)),
                ("magnet", tr("Magnetic") + "  M", tr("Draw close to an edge: the line sticks to it. Right-drag or "
                                                      "{alt}+drag subtracts.", alt=alt)),
                ("wand", tr("Wand") + "  W", tr("Finds people, animals and objects. Click one to add all of it; "
                                                "right-click subtracts it."))):
            self.tool_btns[key] = seg.add(key, text, key, tip)
        seg.picked.connect(self._set_tool)
        tools.addWidget(seg)
        self.exact_cb = QCheckBox(tr("Lasso: exact edge"))
        self.exact_cb.setToolTip(tr("On: the lasso's outline is the edge, exactly as drawn.\n"
                                    "Off: SAM finds the real edge of what's inside the lasso."))
        self.exact_cb.setChecked(bool(self.s.get(f"{self.ns}/lasso_exact", True, typ=bool)))
        self.exact_cb.toggled.connect(lambda v: self.s.set(f"{self.ns}/lasso_exact", v))
        tools.addStretch()
        self.show_combo = ui.Combo()
        self.show_combo.setAccessibleName(tr("Show"))
        self.show_combo.setFixedWidth(118)
        for text in self.SHOWS:
            self.show_combo.addItem(tr(text), text)
        self.show_combo.activated.connect(lambda _: self._show_picked())
        self.zoom_combo = ui.Combo()
        self.zoom_combo.setAccessibleName(tr("Zoom"))
        self.zoom_combo.setFixedWidth(86)
        for z in ZOOMS:
            self.zoom_combo.addItem(f"{int(z * 100)}%" if z else tr("Fit"), z)
        self.zoom_combo.activated.connect(lambda _: self._zoom(self.zoom_combo.currentData()))
        self._show_lbl = ui.muted(tr("Show"), wrap=False)
        for w in (self._show_lbl, self.show_combo, self.zoom_combo):
            tools.addWidget(w)
        edit = QWidget()  # the page where the mask is edited; the other one shows the result
        el = QVBoxLayout(edit)
        el.setContentsMargins(0, 0, 0, 0)
        el.setSpacing(0)
        el.addWidget(bar)
        el.addWidget(ui.line())
        self.view = RotoView()
        self.view.setAccessibleName(tr("Clip viewer"))
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.clicked.connect(self._on_click)
        self.view.boxed.connect(self._on_box)
        self.view.lassoed.connect(self._on_lasso)
        self.view.drawing.connect(self._on_drawing)
        self.view.wanted.connect(self._wanted_clip)
        self.view.setAcceptDrops(False)  # the screen takes them
        self.setAcceptDrops(True)
        self.view.zoomed.connect(self._zoomed)
        self.legend = QLabel(self.view)  # what is on the picture
        self.legend.setStyleSheet("background:rgba(0,0,0,184); color:#FFFFFF; font-size:10px; font-weight:bold; "
                                  "border:1px solid rgba(255,255,255,72); border-radius:3px; padding:2px 6px")
        self.legend.move(12, 12)
        self.legend.hide()
        el.addWidget(self.view, 1)
        self.pane = PreviewPane(self.key.preview.media)
        self.pane.only_picture()
        self.pane.refine = self._draw
        self.pane.moved.connect(self._pane_moved)
        self.pane.played.connect(self._pane_played)
        self.pages = QStackedWidget()
        self.pages.addWidget(edit)
        self.pages.addWidget(self.pane)
        ll.addWidget(self.pages, 1)
        ll.addWidget(ui.line())
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        nav = self.nav = QHBoxLayout(bar)
        nav.setContentsMargins(10, 0, 10, 0)
        nav.setSpacing(6)
        self.frame_lbl = QLabel(tr("No clip loaded"))
        self.frame_lbl.setFont(ui.mono())
        self.frame_lbl.setMinimumWidth(96)
        self.prev_btn = ui.IconButton("prev", tr("Previous frame") + " (←)", px=20)
        self.prev_btn.clicked.connect(lambda: self.goto(self.frame - 1))
        self.play_btn = ui.IconButton("play", tr("Play (Space)"), px=20)
        self.play_btn.clicked.connect(self.play)
        self.next_btn = ui.IconButton("next", tr("Next frame") + " (→)", px=20)
        self.next_btn.clicked.connect(lambda: self.goto(self.frame + 1))
        self.scrub = Timeline(Qt.Orientation.Horizontal)
        self.scrub.valueChanged.connect(self.goto)
        self.scrub.setAccessibleName(tr("Frame"))
        self.fit_btn = QPushButton(tr("Fit view"))
        self.fit_btn.setIcon(ui.icon("fit", ui.C["t1"]))
        self.fit_btn.clicked.connect(self.view.fit)
        for w in (self.frame_lbl, self.prev_btn, self.play_btn, self.next_btn, self.scrub, self.fit_btn):
            nav.addWidget(w, 1 if w is self.scrub else 0)
        ll.addWidget(bar)
        ll.addWidget(ui.line())
        self.help_lbl = QLabel()  # two lines, whatever the width; the whole text is its tooltip
        self.help_lbl.setObjectName("note")
        self.help_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.help_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.help_lbl.setWordWrap(True)
        self.help_lbl.setFixedHeight(40)
        self.help_lbl.setContentsMargins(10, 0, 10, 0)
        ll.addWidget(self.help_lbl)
        self.log = LogView()
        self.log.persist(self.ns)
        self.log_panel = ui.LogPanel(self.log)
        ll.addWidget(self.log_panel)
        body.addWidget(left, 1)
        body.addWidget(ui.line(vertical=True))

        # ---------------- right pane: numbered steps, and the one action that ends them
        right = QWidget()
        right.setFixedWidth(320)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        head = ui.PaneHeader(tr(self.name))
        self.clip_name = ui.Elided(mode=Qt.TextElideMode.ElideMiddle)
        self.clip_name.setObjectName("muted")
        self.clip_name.setAlignment(Qt.AlignmentFlag.AlignRight)
        head.lay.addWidget(self.clip_name, 1)
        head.lay.setContentsMargins(12, 0, 12, 0)
        rl.addWidget(head)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Never scroll sideways: everything below wraps or elides to the panel width.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        self.steps: list[ui.Section] = []
        self.clip_combo = ui.Combo(self)  # not on screen: which clip of the main window's list is worked on
        self.clip_combo.hide()
        more = ui.Section(tr("Advanced"), False)
        self.steps.append(more)
        f = self._inner(more)
        self.load_btn = QPushButton(tr("Load clip"))
        self.load_btn.clicked.connect(lambda: self.open_clip(force=self.nframes > 0))
        self.model_combo = ui.Combo()
        self._narrow(self.model_combo)
        self.model_combo.setAccessibleName(tr("Model:").rstrip(":："))
        for mid, text in MODELS:
            self._add_model(mid, tr(text))
        default = "facebook/sam2.1-hiera-large" if BACKEND == "cuda" else "facebook/sam2.1-hiera-base-plus"
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(
            self.s.get(f"{self.ns}/model", default))))
        f.addRow(ui.label(tr("Model:"), 84), self.model_combo)
        f.addRow(self.load_btn)
        self.clip_info = ui.muted("", note=True)
        self.clip_info.hide()
        f.addRow(self.clip_info)
        self.hold = QCheckBox(tr("Animation: hold repeated drawings"))
        self.hold.setToolTip(tr("Animation often shows one drawing for 2 or 3 frames. This gives those "
                                "frames the same mask, so the edges don't shimmer."))
        self.hold.setChecked(bool(self.s.get(f"{self.ns}/hold", False, typ=bool)))
        self.hold.toggled.connect(lambda on: self.s.set(f"{self.ns}/hold", on))
        for cb in (self.exact_cb, self.hold):
            ui.Wrap(cb)
            f.addRow(cb)

        f = self._step(pl, tr(self.GROUP_TEXT))
        self.obj_combo = ui.Combo()
        self._narrow(self.obj_combo)
        self.obj_combo.setAccessibleName(tr("Object:").rstrip(":："))
        self.obj_combo.currentIndexChanged.connect(self._obj_changed)
        self.objects = ui.Section(tr("More than one object"), False)
        several = self._inner(self.objects)
        several.addRow(ui.label(tr("Object:"), 84), self.obj_combo)
        b_add = self.b_add = QPushButton(tr("Add object"))
        b_add.setToolTip(tr(self.ADD_TIP))
        b_add.clicked.connect(self._add_obj)
        b_del = self.b_del = QPushButton(tr("Delete object"))
        b_del.clicked.connect(self._del_obj)
        undo = QKeySequence(UNDO_KEY).toString(QKeySequence.SequenceFormat.NativeText)
        self.undo_btn = QPushButton(tr("Undo"))
        self.undo_btn.setIcon(ui.icon("undo", ui.C["t1"]))
        self.undo_btn.setToolTip(undo)
        self.undo_btn.clicked.connect(self._undo)
        self.clear_btn = QPushButton(tr("Clear frame"))
        self.clear_btn.clicked.connect(self._clear_frame)
        self.reset_btn = QPushButton(tr("Reset all"))
        self.reset_btn.clicked.connect(self._reset_all)
        several.addRow(ui.Row(b_add, b_del))
        several.addRow(self.reset_btn)
        f.addRow(ui.Row(self.undo_btn, self.clear_btn))

        self.steps.append(self.steps[1])  # tracking goes on in the same step
        self.track_btn = QPushButton(tr("Track again"))  # the first time it is the button at the bottom
        self.track_btn.setIcon(ui.icon("play", ui.C["t1"]))
        self._track_tip = tr("Follow the selection through every frame of the clip.")
        self.track_btn.clicked.connect(lambda: self.track())
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", ui.C["t1"]))
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self._stop_work)
        f.addRow(self.track_btn)
        self.prog = ui.Bar()
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        self.prog.setAccessibleName(tr("Progress"))
        self.track_status = ui.muted(tr("Not tracked yet."), note=True)
        f.addRow(self.track_status)
        f.addRow(self.objects)
        f.addRow(more)

        self.uses = ui.StatusLine(parent=self)  # what a non-commercial model makes, said before it is made
        self.uses.hide()
        self.apply_status = QLabel()
        self.apply_btn = QPushButton()
        self.apply_btn.clicked.connect(lambda: self._action() if self._action else None)
        self._build_steps(pl)
        pl.addStretch()
        scroll.setWidget(panel)
        rl.addWidget(scroll, 1)
        foot = QFrame()  # the main button stays in view below the scrolling steps
        foot.setObjectName("deliver")
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(12, 10, 12, 12)
        fl.setSpacing(8)
        self.apply_status.setObjectName("note")
        self.apply_status.setWordWrap(True)
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setProperty("big", True)
        self.state = ui.StatusLine()  # what the clip needs next
        self.go_btn = QPushButton(tr("Key this clip"))  # with what was made here
        self.go_btn.setIcon(ui.icon("key", ui.C["t1"]))
        self.go_btn.clicked.connect(lambda: self.request_key.emit(self.job))
        for w in (self.state, self.uses, self.apply_status, self.go_btn, self.prog, self.apply_btn, self.stop_btn):
            fl.addWidget(w)
        rl.addWidget(ui.line())
        rl.addWidget(foot)
        body.addWidget(right)
        ui.align_labels(panel)

        QShortcut(QKeySequence(UNDO_KEY), self).activated.connect(self._undo)
        # On the viewer side only: a focused slider or combo on the right keeps its own keys.
        for seq, fn in ((QKeySequence(Qt.Key.Key_Left), lambda: self.goto(self.frame - 1)),
                        (QKeySequence(Qt.Key.Key_Right), lambda: self.goto(self.frame + 1)),
                        (QKeySequence(Qt.Key.Key_P), lambda: self._set_tool("point")),
                        (QKeySequence(Qt.Key.Key_B), lambda: self._set_tool("box")),
                        (QKeySequence(Qt.Key.Key_L), lambda: self._set_tool("lasso")),
                        (QKeySequence(Qt.Key.Key_M), lambda: self._set_tool("magnet")),
                        (QKeySequence(Qt.Key.Key_W), lambda: self._set_tool("wand"))):
            sc = QShortcut(seq, left)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        for i, sec in enumerate(self.steps):
            sec.toggled.connect(lambda on, i=i: on and not self._quiet and self._step_opened(i))
        self.obj_combo.currentIndexChanged.connect(lambda _: self._tick.start())
        QApplication.instance().focusChanged.connect(self._let_go)
        self._set_tool(self.s.get(f"{self.ns}/tool", "point") or "point")

    def _add_model(self, mid: str, text: str):
        """The list has the name, its tooltip what it is good for."""
        self.model_combo.addItem(text.split(" – ")[0], mid)
        self.model_combo.setItemData(self.model_combo.count() - 1, text, Qt.ItemDataRole.ToolTipRole)

    def _wanted_clip(self):
        """A click in the empty viewer."""
        if not (self._extract or self.nframes or self.available()):
            self.open_clip() if self.key.jobs else self._add_clip()

    def _add_clip(self, paths: list[Path] | None = None):
        """Into the one queue of all the screens, and open here."""
        if self.key.host or self.working():
            return
        n = len(self.key.jobs)
        self.key.add_paths(paths) if paths else self.key._add_files()
        if len(self.key.jobs) > n:
            self.refresh_clips()
            self.clip_combo.setCurrentIndex(self.clip_combo.findData(n))
            self.open_clip()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.key.host:
            e.acceptProposedAction()

    def dropEvent(self, e):
        self._add_clip([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])
        e.acceptProposedAction()

    @staticmethod
    def _inner(sec: ui.Section):
        """The form of a section that is part of a step."""
        f = sec.form()
        f.setContentsMargins(0, 2, 0, 0)
        return f

    def _save_dir(self) -> Path:
        """New files go with the clip's other outputs; what earlier versions saved next to the clip stays there."""
        return self.job.source.parent if self.key.host else jobs.job_out_dir(self.job, self.key.run_settings())

    def _step(self, pl, title: str):
        f = ui.step(pl, title)
        self.steps.append(f.section)
        return f

    def _build_steps(self, pl):
        """The steps after tracking."""

    def _step_opened(self, i: int):
        """The user opened step i."""

    def _arrange(self):
        """Opens the steps that come next."""
        self._quiet, was = True, self._quiet
        ready = self._ready()
        for i, sec in enumerate(self.steps):
            sec.set_open(i in (self.AFTER if ready else (1, 2)))
        self._quiet = was

    def _set_tool(self, tool: str):
        if tool not in self.tool_btns:
            tool = "point"
        self.tool_btns[tool].setChecked(True)
        self.view.set_tool(tool)
        self.s.set(f"{self.ns}/tool", tool)
        self._go(False)
        self._help()
        if tool == "wand" and self.nframes and not self._sam_open() and not self.working():
            self._open_sam()  # it finds them, then
        self._show_things()

    @staticmethod
    def _keys(*pairs) -> str:
        return " · ".join(f"<b style='color:{ui.C['t1']}'>{k}</b> {t}" for k, t in pairs)

    def _help(self):
        """The line under the viewer: what the mouse and the keys do on this page."""
        undo = QKeySequence(UNDO_KEY).toString(QKeySequence.SequenceFormat.NativeText)
        if self.pages.currentIndex():
            text = self._keys((tr("Space"), tr("play")), ("\\", tr("hold to see the original")), (tr("Wheel"), tr("zoom")),
                              ("← →", tr("frames")))
        else:
            text = {
                "box": tr("<b>Drag</b>: box around an object (one box per object) · <b>Click</b>: add · "
                          "<b>Right-click</b>: subtract"),
                "lasso": tr("<b>Draw</b>: add an area · <b>Right-drag</b> or <b>{alt}+drag</b>: subtract an area",
                            alt="⌥" if IS_MAC else "Alt"),
                "magnet": tr("<b>Draw</b> close to an edge: the line sticks to it · <b>Right-drag</b> or "
                             "<b>{alt}+drag</b>: subtract", alt="⌥" if IS_MAC else "Alt"),
                "wand": tr("<b>Click</b> a person, an animal or an object: add all of it · <b>Right-click</b>: subtract"),
            }.get(self.view.tool, tr("<b>Click</b>: add to the selection · <b>Right-click</b>: subtract · "
                                     "<b>Shift+drag</b>: box"))
            common = tr("<b>{undo}</b>: undo · <b>Wheel</b>: zoom · <b>Middle-drag</b>: pan · "
                        "<b>←/→</b>: previous / next frame", undo=undo)
            every = " · ".join((text, common, self._keys((tr("Amber marks"), tr("frames with a selection")))))
            text = " · ".join((text, self._keys((undo, tr("Undo").lower()), (tr("Wheel"), tr("zoom")))))
            self.help_lbl.setText(text.replace("<b>", f"<b style='color:{ui.C['t1']}'>"))
            self.help_lbl.setToolTip(re.sub("<[^>]+>", "", every).replace(" · ", "\n"))
            return
        self.help_lbl.setText(text)
        self.help_lbl.setToolTip(re.sub("<[^>]+>", "", text))

    @staticmethod
    def _narrow(combo: QComboBox):
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(8)
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    # ================================================================ auto-load

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self._auto_load)

    def _has_work(self, j: Job) -> bool:
        d = self._roto_dir(j)
        try:
            return bool(json.loads((d / "roto.json").read_text()).get("prompts")) and any((d / "frames").glob("*.jpg"))
        except (OSError, ValueError):
            return False

    def open_clip(self, force: bool = False):
        """The user asked for the clip in the list: with a click in the viewer, the button or the list."""
        idx = self.clip_combo.currentData()
        if idx is not None and idx < len(self.key.jobs):
            self.asked = self.key.jobs[idx]
            self.load_clip(force)

    def _invite(self) -> str:
        """What the viewer says while the clip in the list isn't loaded."""
        idx = self.clip_combo.currentData()
        if idx is None or idx >= len(self.key.jobs):
            return tr("Click here to add a clip, or drop a file.")
        return self.key.jobs[idx].name + "\n" + tr("Loads the selection model, which uses GPU memory.")

    def _show_invite(self):
        self.view.set_message(self._invite(), tr("Start marking") if self.clip_combo.currentData() is not None else "")

    def _auto_load(self):
        """Opens the clip again after a stop, or when the tab comes back, and one that has a selection from before:
        its frames are on disk, and SAM waits until it is used. Never a new clip: SAM takes GPU memory and a folder on
        disk, so a look at the tab doesn't start it."""
        if not self.isVisible() or self.available() or self.clip_combo.count() == 0:
            return
        if self._extract is not None:
            return
        idx = self.clip_combo.currentData()
        if idx is None or idx >= len(self.key.jobs):
            return
        if self.job is self.key.jobs[idx] and self.nframes:
            return
        if self.asked is self.key.jobs[idx] or self._has_work(self.key.jobs[idx]):
            self.load_clip()
            return
        if self.nframes:
            self._save_state()
            self.nframes = 0
        self.view.clear_frame("")
        self._show_invite()
        self._update_enabled()

    # ================================================================ availability

    def _setup_missing(self) -> str | None:
        """What has to be done in Setup before this tab can work."""
        if BACKEND == "mlx":
            return tr("This screen needs the official engine. In Settings, set Mac engine to "
                      "'Official engine on Apple GPU'.")
        if not jobs.venv_python(self.s.engine_dir).exists():
            return tr("Install the engine in Settings first.")
        return None

    def available(self) -> str | None:
        why = self._setup_missing()
        if why:
            return why
        for other in RotoTab._tabs:  # they share the GPU memory
            if other is not self and other.worker.working():
                return tr("{name} is still working on {clip}. This screen opens when it's done.",
                          name=tr(other.name), clip=other.job.name)
        return None

    def working(self) -> bool:
        """A long job that quitting would cut short."""
        return self.worker.working()

    def _ready(self) -> bool:
        """There is a mask of what is selected now."""
        return self.nframes > 0 and self.tracked and not self.stale

    def _others_settled(self):
        """Another tab's long job ended: this one may have been waiting for the GPU."""
        for t in RotoTab._tabs:
            if t is not self and t.isVisible():
                t._update_enabled()
                t._auto_load()

    def _python(self) -> Path:
        return jobs.venv_python(self.s.engine_dir)

    def _python_cpu(self) -> Path:
        """For the scripts that need no model."""
        return jobs.venv_python(self.s.engine_dir)

    def _update_enabled(self):
        why = self.available()
        self.banner.setVisible(bool(why))
        link = ""
        if why and self._setup_missing():
            link = "  <a href='#' style='color:#FFE7AE'>" + tr("Open Settings") + "</a>"
        self.banner.setText(f"{html.escape(why)}{link}" if why else "")
        self.clip_name.setText(self.job.name if self.job else "")
        has = self.nframes > 0
        working = self.working()
        for w in (self.track_btn, self.clear_btn, self.reset_btn):  # a clip being saved reads the masks
            w.setEnabled(has and not why and not working and not self.worker.busy())
        self.track_btn.setToolTip(tr("SAM is getting ready: this button lights up when it is.")
                                  if has and not why and not working and self.worker.busy() else self._track_tip)
        self.undo_btn.setEnabled(has and bool(self.undo) and not working)
        for sec in self.steps[3:]:
            sec.body.setEnabled(has)
        for w in (self.play_btn, self.prev_btn, self.next_btn, self.scrub, self.show_combo, self.zoom_combo):
            w.setEnabled(has)
        for w in (self.b_add, self.b_del):
            w.setEnabled(has and not working)
        for w in (self.clip_combo, self.model_combo):  # the running job belongs to this clip
            w.setEnabled(not working)
        self.stop_btn.setVisible(working)
        self.load_btn.setText(tr("Reload clip") if has else tr("Load clip"))
        self.load_btn.setToolTip(tr("Reads the frames again, for when the file was replaced") if has else "")
        self.load_btn.setEnabled(not why and not working and self.clip_combo.count() > 0)
        self.prog.setVisible(working)
        self.apply_btn.setVisible(not working)
        self._tick.start()

    def refresh_clips(self):
        cur = self.clip_combo.currentData()
        self.clip_combo.blockSignals(True)
        self.clip_combo.clear()
        for i, j in enumerate(self.key.jobs):
            self.clip_combo.addItem(f"{j.name}{self._mark(j)}", i)
        if cur is not None and cur < self.clip_combo.count():
            self.clip_combo.setCurrentIndex(cur)
        self.clip_combo.blockSignals(False)
        if self.job is None:
            self.clip_info.hide()  # the viewer says how to load one
        if not self.nframes:
            why = self.available()
            self.view.set_message(why) if why else self._show_invite()
        self._update_enabled()

    def _mark(self, j: Job) -> str:
        """What the clip already has, after its name in the list."""
        return ""

    # ================================================================ worker

    def _ensure_worker(self) -> bool:
        why = self.available()
        if why:
            QMessageBox.information(self, tr(self.name), why)
            return False
        if self.worker.running() and self.worker.program() != str(self._python()) and not self.worker.busy():
            self.worker.stop_worker()  # what comes next needs the other environment
        if not self.worker.running():
            for other in RotoTab._tabs:  # one SAM in GPU memory at a time
                if other is not self:
                    other.release()
            eng = self.s.engine_dir
            self.log.line(tr("Starting the tracking process…") + f" ({self._python()})")
            self.worker.start_worker(self._python(), eng,
                                     {"HF_TOKEN": self.s.get("roto/hf_token", "") or ""})
        return True

    def _ensure_model(self, then):
        mid = self.model_combo.currentData()
        if self.worker.model == mid:
            then()
            return
        self.s.set(f"{self.ns}/model", mid)
        self.log.feed(f"{mid}\n")
        self.log.line(tr("Getting the selection ready… (the first time downloads its model)"))
        self.track_status.setText(tr("Loading SAM…"))

        def done(r):
            if r.get("ok"):
                self.worker.model = mid
                self.log.line(tr("SAM ready on {device}.", device=f"{r.get('device')} ({r.get('dtype')})"))
                self.worker.session_dir = None
                then()
            else:
                err = str(r.get("error", ""))
                self.track_status.setText(
                    tr("Stopped.") if err == "stopped" and self.worker.ending else
                    tr("This model needs a Hugging Face token. Add it in Settings → Engine, then "
                       "restart the app.") if "gated" in err or "token" in err else
                    tr("The model did not load. Check your internet connection, then press Reload clip. "
                       "Details are in the log."))
                self.steps[0].set_open(True)  # the button to try again
                self._not_open()
            self._update_enabled()
        self.worker.send(done, cmd="load_model", model=mid)

    def _on_worker_died(self):
        self._prompt_busy = False
        self.log.line(tr("The tracking process ended."))
        self._update_enabled()

    def _stop_work(self):
        self._stopped_by_user = True
        self.worker.kill()  # the running job's callback cleans up
        self._reopen_timer.start()

    def _reopen(self):
        self.worker.stop_worker()  # SAM comes back when it is needed
        self._update_enabled()

    def release(self):
        """Free GPU memory (called before CorridorKey keying starts)."""
        self.asked = None
        if self.worker.running():
            self.log.line(tr("SAM closed, to free the GPU memory."))
            self.worker.stop_worker()
        for w in self.drawers:
            w.stop_worker()  # their frames take memory the engine can use

    # ================================================================ clip loading

    FOLDER = "_roto"

    def _roto_dir(self, j: Job, folder: str = "") -> Path:
        """Where the frames, the selection and the masks are: in the clip's output folder. Earlier versions put
        it next to the clip, and those projects stay where they are.
        shortcut: with another output folder chosen in between, the work of a clip isn't found again; keep the
        folder in the queue if that ever bites."""
        name = folder or self.FOLDER
        new = jobs.job_out_dir(j, self.key.run_settings()) / (j.work_name + name)
        old = [j.source.parent / (j.name + name)] if j.work_name == j.name and not j.twin else []
        return next((d for d in (*old, new, jobs.default_out_dir(j, None) / new.name) if d.is_dir()), new)

    def _source(self, j: Job) -> Path:
        return getattr(j, "original_input", None) or j.input

    def load_clip(self, force: bool = False):
        idx = self.clip_combo.currentData()
        if idx is None or idx >= len(self.key.jobs):
            return
        j = self.key.jobs[idx]
        if not force and self.job is j and self.nframes:
            return
        why = self.available()
        if why:
            QMessageBox.information(self, tr(self.name), why)
            return
        if self.job is not None and (force or self.job is not j):
            self._save_state()  # it is read from the file again
        self._stop_play()
        self.pages.setCurrentIndex(0)
        self._help()
        self.pane.set_sources([])
        self.job, self.dir = j, self._roto_dir(j)
        self.nframes = 0
        self.view.clear_frame(tr("Loading {name}…", name=j.name))
        self._handed = False
        paths = f"{self._source(j)}\n" + tr("Working folder: {folder}", folder=self.dir)
        self.clip_info.show()
        self.clip_info.setText(f"<b>{html.escape(j.name)}</b>")
        self.clip_info.setToolTip(paths)
        self.log.feed(paths + "\n")
        self._load_state()
        self.apply_status.setText("")
        self.prog.setValue(0)
        if not force and next((self.dir / "frames").glob("*.jpg"), None):
            self._frames_ready()
        else:
            self._read_frames(self._wants_full(), self._frames_ready)

    def _wants_full(self) -> bool:
        """The frames in the clip's own resolution, not as wide as the viewer needs them."""
        return False

    def _read_frames(self, full: bool, then):
        """The clip's frames as pictures. They get their folder's name once they are complete."""
        j, part = self.job, self.dir / "frames.part"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        self._stopped_by_user = False
        src, linear = self._source(j), False
        if j.kind == "frames":  # a list: ffmpeg for Windows can't read "*.png"
            info = jobs.probe(src)
            ext = info.ext if info else ".png"
            linear = ext == ".exr" and self.key.frame_linear.isChecked()
            names = sorted(p for p in src.iterdir() if p.suffix.lower() == ext.lower()
                           and not jobs.is_hint_name(p.name))
            listing = self.dir / "frames.txt"
            listing.write_text("".join("file '{}'\n".format(p.as_posix().replace("'", "'\\''"))
                                       for p in names), encoding="utf-8")
            args = ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-fps_mode", "passthrough"]
        else:
            args = ["-v", "error", "-y", "-i", str(src), "-fps_mode", "passthrough"]
        curve = [jobs.LINEAR_TO_SRGB, "format=gbrp"] if linear else []
        if not full:
            curve.append(f"scale='min({DISPLAY_MAX},iw)':-2")
        args += [*(["-vf", ",".join(curve)] if curve else []),
                 *(["-q:v", "1", "-qmin", "1"] if full else ["-q:v", "3"]), "-start_number", "0", str(part / "%06d.jpg")]
        self.track_status.setText(tr("Reading the frames of the clip…"))
        self.view.set_message(tr("Reading the frames of the clip…"))
        self.log.line(tr("Reading the frames of the clip…"))
        p = QProcess(self)
        p.finished.connect(lambda code, _s: self._extracted(code, p, then))
        p.errorOccurred.connect(lambda e: e == QProcess.ProcessError.FailedToStart and self._extracted(None, p, then))
        self._extract = p
        p.start("ffmpeg", args)

    def _extracted(self, code, p, then):
        err = bytes(p.readAllStandardError()).decode(errors="replace").strip()
        self._extract = None
        frames, part = self.dir / "frames", self.dir / "frames.part"
        if code != 0:
            shutil.rmtree(part, ignore_errors=True)
            self.log.line(f"[error] ffmpeg: {err[-400:] or p.errorString()}")
            text = tr("ffmpeg is missing. Open Settings and run step 1, Helper tools.") if code is None else \
                tr("Stopped.") if self._stopped_by_user else tr("This clip could not be read. Check that the file still exists and is a video or "
                      "an image sequence. Details are in the log.")
            self.track_status.setText(text)
            self.apply_status.setText(text)
            if not self.nframes:
                self.view.set_message(text)
            self._not_extracted()
            return
        shutil.rmtree(frames, ignore_errors=True)
        part.rename(frames)
        self.worker.session_dir = None
        then()

    def _not_extracted(self):
        self._update_enabled()

    def _frames_ready(self):
        size = jobs.probe(self._source(self.job))
        self.full = (size.width, size.height) if size else (0, 0)
        self.fps = size.fps if size and size.fps else self.key.run_settings().frame_fps
        self.nframes = len(list((self.dir / "frames").glob("*.jpg")))
        if not self.nframes:
            self.view.set_message(tr("No frames could be read from this clip."))
            return
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, max(0, self.nframes - 1))
        self.scrub.blockSignals(False)
        n_masks = len(list((self.dir / "masks").glob("*.png"))) if (self.dir / "masks").is_dir() else 0
        self.tracked = n_masks == self.nframes
        self._track_id = self._track_stamp()
        self.goto(min(self.frame, self.nframes - 1), force=True)
        self.view.fit()
        self._refresh_objects()
        self._update_track_status()
        self._arrange()
        if not self.tracked and self.asked is self.job:
            self._open_sam()
        self._update_enabled()

    def _sam_open(self) -> bool:
        return self.worker.running() and self.worker.session_dir == str(self.dir / "frames")

    def _open_sam(self, then=None):
        """SAM on the frames of this clip. It takes GPU memory, so it opens when the selection is used: not to look
        at a clip that is tracked."""
        self._after = then or self._after
        if self.worker.doing(("load_model", "open")):
            return
        if not self._ensure_worker():
            self._not_open()
            return
        self.track_status.setText(self.track_status.text() + "  " + tr("Loading SAM…"))

        def opened(r):
            if r.get("ok"):
                self.worker.session_dir = str(self.dir / "frames")
                self.log.line(tr("Clip ready. Frames: {n}. Working size: {w}×{h}.", n=r["frames"], w=r["w"],
                                 h=r["h"]))
                self._update_track_status()
                self._found, self._looking, self._snapping = {}, False, False
                self._show_things()
                if self._has_prompts(self.frame) and (self._base is None or self._changed_state()):
                    self._request_prompt_mask()
                then, self._after = self._after, None
                if then:
                    then()
            else:
                self._not_open()
            self._update_enabled()
        self._ensure_model(lambda: self.worker.send(opened, cmd="open", frames_dir=str(self.dir / "frames")))

    def _not_open(self):
        self._after = None
        self._chain_ended()

    # ================================================================ frames / overlay

    def goto(self, i: int, force=False):
        if self.nframes == 0:
            return
        i = max(0, min(self.nframes - 1, int(i)))
        if i == self.frame and not force and not self.view.frame_item.pixmap().isNull():
            return
        self.frame = i
        self.scrub.blockSignals(True)
        self.scrub.setValue(i)
        self.scrub.blockSignals(False)
        pix = QPixmap(str(self.dir / "frames" / f"{i:06d}.jpg"))
        self.view.set_frame(pix)
        self._show_overlay()
        self._show_marks()
        self._show_things()
        self._show_frame_number()
        if self.pages.currentIndex() and self.pane.frame != i:
            self.pane.goto(i)

    def _show_frame_number(self):
        self.frame_lbl.setText(f"{self.frame + 1} / {self.nframes}")

    def _mask_file(self) -> Path | None:
        """The mask of this frame: the selection's own while that is newer than the tracked one."""
        live = self.dir / "live" / f"{self.frame:06d}.png"
        tracked = self.dir / "masks" / f"{self.frame:06d}.png"
        if self._has_prompts(self.frame) and live.exists() and (self.stale or not self.tracked):
            return live
        if self.tracked and tracked.exists():
            return tracked
        return live if live.exists() and self._has_prompts(self.frame) else None

    def _show_overlay(self):
        path = self._mask_file()
        self.view.set_mask(QImage(str(path)) if path else None, OBJ_COLORS[(int(self.obj) - 1) % len(OBJ_COLORS)])

    def _show_marks(self):
        cur = self.prompts.get(self.obj, {}).get(str(self.frame), {})
        pts = list(zip(cur.get("points", []), cur.get("labels", []), strict=False))
        dim, dim_regs = [], []
        for oid, frames in self.prompts.items():
            if oid != self.obj:
                p = frames.get(str(self.frame), {})
                dim += list(zip(p.get("points", []), p.get("labels", []), strict=False))
                dim_regs += p.get("regions") or []
        self.view.set_marks(pts, cur.get("box"), OBJ_COLORS[(int(self.obj) - 1) % len(OBJ_COLORS)], dim,
                            cur.get("regions") or [], dim_regs)

    # ================================================================ prompts

    def _has_prompts(self, frame: int) -> bool:
        f = str(frame)
        return any(f in frames and self._used(frames[f]) for frames in self.prompts.values())

    @staticmethod
    def _used(p: dict) -> bool:
        return bool(p.get("points") or p.get("box") or p.get("regions"))

    def _clean_prompts(self) -> dict:
        out = {}
        for oid, frames in self.prompts.items():
            keep = {f: p for f, p in frames.items() if self._used(p)}
            if keep:
                out[oid] = keep
        return out

    def _entry(self, frame=None) -> dict:
        f = str(self.frame if frame is None else frame)
        e = self.prompts.setdefault(self.obj, {}).setdefault(
            f, {"points": [], "labels": [], "box": None, "regions": []})
        e.setdefault("regions", [])  # prompts saved before lassos existed
        return e

    def _snapshot(self):
        e = self._entry()
        self.undo.append((self.obj, str(self.frame), json.loads(json.dumps(e))))

    def _on_click(self, x, y, label):
        if not self._ready_for_prompts():
            return
        if self.view.tool == "wand":
            self._on_wand(x, y, int(label))
            return
        self._snapshot()
        e = self._entry()
        e["points"].append([round(x, 1), round(y, 1)])
        e["labels"].append(int(label))
        self._prompts_changed()

    def _on_box(self, x0, y0, x1, y1):
        if not self._ready_for_prompts():
            return
        self._snapshot()
        self._entry()["box"] = [round(v, 1) for v in (x0, y0, x1, y1)]
        self._prompts_changed()

    def _on_lasso(self, poly, op):
        if not self._ready_for_prompts():
            return
        if self.view.tool != "magnet":
            self._add_regions([{"poly": poly, "op": int(op), "exact": self.exact_cb.isChecked()}])
            return
        self._drawn = None

        def moved(r, was=(self.frame, self.obj)):
            if was == (self.frame, self.obj):
                line = r.get("line") or []
                self._add_regions([{"poly": line if len(line) > 2 else poly, "op": int(op), "exact": True}])
        self.worker.send(moved, cmd="snap", frame=self.frame, line=poly, reach=self._reach(), closed=True)

    def _add_regions(self, regions: list[dict]):
        self._snapshot()
        self._entry()["regions"] += regions
        self._prompts_changed()

    def _reach(self) -> float:
        """How far from the line the magnet looks for an edge: 14 pixels of the screen, in those of the picture."""
        return min(60.0, 14 / max(self.view.transform().m11(), 1e-3))

    def _on_drawing(self, line: list):
        """The line so far sticks to the edge. One at a time; of those that wait only the newest counts."""
        if not self._sam_open() or self.working():
            return
        self._drawn = line
        if self._snapping:
            return
        self._snapping, self._drawn = True, None

        def moved(r):
            self._snapping = False
            if r.get("ok"):
                self.view.show_lasso(r["line"], len(line))
            if self._drawn:
                self._on_drawing(self._drawn)
        self.worker.send(moved, cmd="snap", frame=self.frame, line=line, reach=self._reach(), closed=False)

    def _show_things(self):
        """The outlines the wand can pick on this frame; it looks for them when the frame stays on screen."""
        on = self.view.tool == "wand" and self.nframes > 0
        self.view.set_things(self._found.get(self.frame, []) if on else [])
        if on and self.frame not in self._found:
            self._look.start()

    def _find_things(self):
        if self.view.tool != "wand" or self._looking or not self._sam_open() or self.working() or self.frame in self._found:
            return
        self._looking, frame, found = True, self.frame, self._found

        def done(r):
            self._looking = False
            found[frame] = r.get("things") or []  # after an error a click still asks SAM
            if not r.get("ok"):
                self.log.line(tr("The wand could not look for people, animals and objects: {err}. A click still "
                                 "selects what is under it.", err=r.get("error", "")))
            self._show_things()
        self.worker.send(done, cmd="things", frame=frame)

    def _on_wand(self, x: float, y: float, op: int):
        def add(regions):
            self._add_regions([dict(g, op=op) for g in regions])
        hit = self.view.thing(QPointF(x, y))
        if hit:
            add(hit[1])
            return

        def done(r, was=(self.frame, self.obj)):
            if r.get("regions") and was == (self.frame, self.obj):
                add(r["regions"])
        self.worker.send(done, cmd="thing_at", frame=self.frame, x=x, y=y)

    def _ready_for_prompts(self) -> bool:
        if not self.nframes or self.working():
            return False
        if not self._sam_open():
            self._open_sam()
        return self.worker.running()

    def _undo(self):
        if not self.nframes or not self.undo or self.working():
            return
        self._go(False)
        oid, f, prev = self.undo.pop()
        self.prompts.setdefault(oid, {})[f] = prev
        if int(f) != self.frame:
            self.goto(int(f))
        self._prompts_changed()

    def _clear_frame(self):
        for oid in list(self.prompts):
            if str(self.frame) in self.prompts[oid]:
                self.undo.append((oid, str(self.frame), self.prompts[oid][str(self.frame)]))
                del self.prompts[oid][str(self.frame)]
        self._prompts_changed()

    def _reset_all(self):
        if not ask(self, tr("Reset this clip?"),
                   tr(self.RESET_TEXT, name=self.job.name), tr("Reset clip"), tr("Cancel")):
            return
        self.prompts, self.undo = {}, []
        self.obj = "1"
        for sub in self.WORK:
            shutil.rmtree(self.dir / sub, ignore_errors=True)
        self.tracked = self.stale = False
        self._refresh_objects()
        self._prompts_changed()
        return True

    def _prompts_changed(self):
        if self.tracked:
            self.stale = True
        self._show_marks()
        self._show_frame_number()
        self._request_prompt_mask()
        self._update_track_status()
        self._save_timer.start()
        self._update_enabled()

    def _request_prompt_mask(self):
        if not self._sam_open():
            self._show_overlay()
            return
        if self._prompt_busy:
            self._prompt_dirty = True
            return
        if not self._has_prompts(self.frame):
            self._show_overlay()
            return
        self._prompt_busy = True
        self._prompt_dirty = False
        frame = self.frame
        out = self.dir / "live" / f"{frame:06d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)

        def done(r):
            self._prompt_busy = False
            if r.get("ok") and frame == self.frame:
                self._show_overlay()
            if self._prompt_dirty:
                self._request_prompt_mask()
            self._update_enabled()
        self.worker.send(done, cmd="prompts", objects=self._clean_prompts(), frame=frame,
                         out=str(out))

    # ================================================================ objects

    def _refresh_objects(self):
        ids = sorted(set(self.prompts) | {self.obj}, key=int)
        self.obj_combo.blockSignals(True)
        self.obj_combo.clear()
        for oid in ids:
            self.obj_combo.addItem(tr("Object {n}", n=oid), oid)
        self.obj_combo.setCurrentIndex(max(0, self.obj_combo.findData(self.obj)))
        self.obj_combo.blockSignals(False)
        self.objects.set_summary(self.obj_combo.currentText() if len(ids) > 1 else "")

    def _obj_changed(self):
        self.obj = self.obj_combo.currentData() or "1"
        self.objects.set_summary(self.obj_combo.currentText() if self.obj_combo.count() > 1 else "")
        self._show_marks()
        self._show_overlay()

    def _add_obj(self):
        ids = [int(i) for i in set(self.prompts) | {self.obj}]
        self.obj = str(max(ids) + 1)
        self.prompts.setdefault(self.obj, {})
        self._refresh_objects()
        self._show_marks()

    def _del_obj(self):
        n = sum(1 for p in self.prompts.get(self.obj, {}).values() if self._used(p))
        if n and not ask(
                self, tr("Delete Object {n}?", n=self.obj),
                tr("Its selection on every frame is deleted. Frames with a selection: {n}. "
                   "You cannot undo this.", n=n), tr("Delete object"), tr("Cancel")):
            return
        if self.obj in self.prompts:
            del self.prompts[self.obj]
        remaining = sorted(self.prompts, key=int)
        self.obj = remaining[0] if remaining else "1"
        self._refresh_objects()
        self._prompts_changed()

    # ================================================================ tracking

    def _update_track_status(self):
        n_prompt = sum(1 for f in range(self.nframes) if self._has_prompts(f)) if self.nframes else 0
        if self.tracked and not self.stale:
            txt = "✓ " + tr("Tracking finished. Frames: {n}. Check the clip. If the mask drifts on a frame, "
                            "fix it and press Track again.", n=self.nframes)
        elif self.tracked and self.stale:
            txt = tr("The selection changed after tracking. Press Track again.")
        elif n_prompt:
            txt = tr("Frames with a selection: {n}. When the mask looks right, press Track clip.", n=n_prompt)
        else:
            txt = tr(self.EMPTY_TEXT)
        self.track_status.setText(txt)
        stamp = self._track_stamp() if self.nframes else ""
        if stamp != self._track_id:
            self._track_id = stamp
            if stamp:
                self._arrange()
        self._tick.start()

    def _track_stamp(self) -> str:
        f = self.dir / "masks" / "000000.png"
        return str(f.stat().st_mtime_ns) if self.tracked and f.is_file() else ""

    OBJECTS = False  # each object's own mask too, for the shapes

    def track(self, then=None):
        """then: what comes after it, if it goes well."""
        objs = self._clean_prompts()
        if not objs:
            QMessageBox.information(self, tr("Track"), tr(self.FIRST_TEXT))
            return
        if not self._sam_open():
            self._open_sam(lambda: self.track(then))
            return
        self._go(False)
        masks = self.dir / "masks"
        for sub in ("masks", "objects", "matte"):
            shutil.rmtree(self.dir / sub, ignore_errors=True)
        self.tracked = self.stale = self._stopped_by_user = self._handed = False
        self.edges_used = ""
        self.prog.setRange(0, self.nframes)
        self.prog.setValue(0)
        self.track_status.setText(tr("Tracking…"))
        self.apply_status.setText(tr("Tracking…"))

        def tracked(r):
            ok = bool(r.get("ok"))
            self.prog.setValue(self.nframes if ok else 0)
            self.apply_status.setText("" if ok else tr("Stopped.") if self._stopped_by_user else
                                      tr("The clip was not tracked. Details are in the log."))
            if ok:
                self.log.line(tr("Tracking finished. Frames: {n}.", n=r.get("frames")))
                if r.get("held"):
                    self.log.line(tr("Repeated drawings held: {held}.", held=r["held"]))
                self.tracked = True
                self._save_state()
                self.refresh_clips()
            self._update_track_status()
            self._show_overlay()
            self._update_enabled()
            if ok and then:
                then()
            elif not ok:
                self._chain_ended()
        hold = self.hold.isChecked()
        extra = {"objects_dir": str(self.dir / "objects")} if self.OBJECTS or hold else {}
        self.worker.send(tracked, cmd="track", objects=objs, out_dir=str(masks), hold=hold, **extra)
        self._update_enabled()

    def _chain_ended(self):
        """A step of a longer job failed or was stopped."""

    def _on_progress(self, i, n):
        if self.worker.doing(("open",)):
            self.track_status.setText(tr("Preparing the frames for SAM: {i} of {n}…", i=i, n=n))
        self.prog.setRange(0, n)
        self.prog.setValue(i)

    def _scale_prompts(self, k: float):
        """Picks were saved on smaller frames: move them to the new frame size."""
        def sc(v):
            return [round(x * k, 1) for x in v]
        for frames in self.prompts.values():
            for p in frames.values():
                p["points"] = [sc(pt) for pt in p.get("points") or []]
                if p.get("box"):
                    p["box"] = sc(p["box"])
                for r in p.get("regions") or []:
                    r["poly"] = [sc(pt) for pt in r.get("poly") or []]
        self.undo = []

    # ================================================================ what the viewer shows

    def _sources(self) -> list:
        """preview.Src of the second page; the first one is what a comparison is with."""
        return []

    def _draw(self, slot: int, src, frame: int, before: bool, quick: bool, answer):
        """A frame of the second page: answer(QImage or None, text)."""

    def _show(self, name: str):
        self.show_combo.setCurrentIndex(self.show_combo.findData(name))
        self._show_picked()

    def _show_picked(self):
        name = self.show_combo.currentData()
        if name in self.RESULT:
            self.show_combo.setCurrentIndex(self.show_combo.findData(self._edited))  # for the way back
            self._go(True)
        else:
            self._edited = name
            self._go(False)
            self._show_overlay()

    def _shown(self) -> str:
        return self.RESULT[0] if self.pages.currentIndex() else self._edited

    def _left(self, slot: int, src) -> bool:
        """The list of the second page has the pictures of the first one too: picking one goes there."""
        if slot != 1 or src is not self.pane.current() or src.label in self.RESULT:
            return False

        def go():
            self.pane.combo.blockSignals(True)
            self.pane.combo.setCurrentIndex(self.pane.combo.findData(self.RESULT[0]))
            self.pane.combo.blockSignals(False)
            self._show(src.label)
        QTimer.singleShot(0, go)
        return True

    def _go(self, result: bool):
        """To the result, or to where the mask is edited."""
        if result == bool(self.pages.currentIndex()) or not self.nframes:
            return
        self._stop_play()
        self.pages.setCurrentIndex(int(result))
        if result:
            self.pane.frame = self.frame
            self.pane.set_sources(self._sources(), self.RESULT[0], self.frame)
        else:
            self.goto(self.frame, force=True)
        self._help()
        self._tick.start()

    def _per_px(self) -> float:
        """Pixels of the clip for one of the picture on screen."""
        w = self.view.frame_item.pixmap().width()
        return self.full[0] / w if w and self.full[0] else 1.0

    def _zoom(self, z: float):
        if z:
            self.view.set_zoom(z * self._per_px())  # 100 %: one pixel of the clip on one of the screen
        else:
            self.view.fit()

    def _zoomed(self, z: float):
        z = round(z / self._per_px(), 3) if z else 0
        i = self.zoom_combo.findData(z)
        self.zoom_combo.setPlaceholderText(f"{z * 100:.0f}%")
        self.zoom_combo.setCurrentIndex(i)

    def _raw(self, name: str) -> Path:
        """Where a script puts the pixels of a picture for the viewer."""
        self.s.temp_dir.mkdir(parents=True, exist_ok=True)
        f = self.s.temp_dir / f"ck2_{self.ns}_{os.getpid()}_{name}.raw"
        self.key.preview_files.add(f)  # deleted when the app closes
        return f

    # ---- moving and playing

    def _pane_moved(self, i: int):
        if self.pages.currentIndex() and self.nframes and self.pane.count and i != self.frame:
            self.goto(i)

    def _pane_played(self):
        on = self.pane.playing
        self._play_icon(on)
        if on and self.pages.currentIndex() and self.pane.frame != self.frame:
            self.frame = self.pane.frame  # the picture under it is read when it is shown again
            self.scrub.blockSignals(True)
            self.scrub.setValue(self.frame)
            self.scrub.blockSignals(False)
            self._show_frame_number()

    def _play_icon(self, on: bool):
        self.play_btn.set_icon("pause" if on else "play", 20)
        self.play_btn.setToolTip(tr("Pause (Space)") if on else tr("Play (Space)"))

    def play(self):
        if not self.nframes:
            return
        if self.pages.currentIndex():
            self.pane.play()
        elif self._clock.isActive():
            self._stop_play()
        else:
            if self.frame >= self.nframes - 1:
                self.goto(0)
            self._clock.start(round(1000 / self.fps))
            self._play_icon(True)

    def _next_frame(self):
        if self.frame >= self.nframes - 1:
            self._stop_play()
        else:
            self.goto(self.frame + 1)

    def _stop_play(self):
        self.pane.pause()
        self._clock.stop()
        self._play_icon(False)

    def hideEvent(self, e):
        self._stop_play()
        super().hideEvent(e)

    def keyPressEvent(self, e):
        if not self.nframes or e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier and not self.pages.currentIndex():
            super().keyPressEvent(e)
        elif e.key() == Qt.Key.Key_Space and not e.modifiers():
            self.play()
        elif not (self.pages.currentIndex() and self.pane.key(e)):
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self._let_go()
        super().keyReleaseEvent(e)

    def _let_go(self, *_):
        self.pane.hold_before(False)
        self.pane.hold_near(False)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        small = self.window().width() < 1400
        self.pane.set_small(small)
        self._show_lbl.setVisible(not small)
        QTimer.singleShot(0, self, self._fit_tools)  # the bar gets its new width after this
        for b in self.tool_btns.values():
            if not b.toolTip().startswith(b.text()):
                b.setToolTip(f"{b.text()}\n{b.toolTip()}")  # the name and the key, where only the icon shows

    def _fit_tools(self):
        """The tools' names, where all of them fit in this language; else only the icons."""
        S, tools = Qt.ToolButtonStyle, self.tool_btns.values()
        for b in tools:
            b.setToolButtonStyle(S.ToolButtonTextBesideIcon)
        if self.window().width() < 1400 or self.tools.sizeHint().width() > self.tools.parentWidget().width():
            for b in tools:
                b.setToolButtonStyle(S.ToolButtonIconOnly)

    # ================================================================ what the clip needs next

    def _refresh(self):
        """The summaries, the notes and the one button, from what there is."""

    def _summaries(self) -> tuple[dict, list[int]]:
        """Of the first three steps. Returns the selection and the frames that have one."""
        has, s = self.nframes > 0, self.steps
        s[0].set_summary(f"{self.job.name} ✓" if has else "")
        objs = self._clean_prompts()
        points = sum(len(p.get("points") or []) + bool(p.get("box")) + len(p.get("regions") or [])
                     for o in objs.values() for p in o.values())
        s[1].set_summary(tr("Objects: {n} · picks: {m}", n=len(objs), m=points) if objs else "")
        fixed = sorted({int(f) for o in objs.values() for f in o})
        s[2].set_summary("" if not has or not self.tracked else tr("Track again") if self.stale else
                         tr("Frames: {n} ✓", n=self.nframes) + (" · " + tr("corrected: {n}", n=len(fixed) - 1) if len(fixed) > 1 else ""))
        return objs, fixed

    def _say(self, text: str, icon: str, action, kind: str = "", note: str = ""):
        """The button at the bottom and the line above it."""
        if not self.nframes and self._extract is None and self.clip_combo.currentData() is not None and not self.available():
            text, icon, action, kind, note = tr("Start marking"), "play", self.open_clip, "", ""  # nothing else can be done yet
        self._action = action
        self.apply_btn.setText(text)
        self.apply_btn.setIcon(ui.icon(icon, ui.C["onacc"], on=ui.C["onacc"]))
        self.apply_btn.setEnabled(action is not None and not self.worker.busy())
        self.state.set(kind, note)
        self.state.setVisible(bool(note) and not self.working())
        self.track_btn.setVisible(self.tracked and action != self.track)
        waits = action is not None and not self.apply_btn.isEnabled() and not self.working()
        self.apply_btn.setToolTip(tr("SAM is getting ready: this button lights up when it is.") if waits else
                                  "" if action else note)
        self.go_btn.setVisible(self._handed and not self.working())
        self.apply_status.setVisible(bool(self.apply_status.text()))

    # ================================================================ state

    def _state_file(self) -> Path | None:
        return self.dir / "roto.json" if self.dir else None

    def _save_options(self):
        """The settings a new clip starts with."""

    def _changed_state(self) -> bool:
        """The model is the last one used for any clip, and the masks tell whether it is tracked: neither counts."""
        same = {"model": 0, "tracked": 0}
        return {**self._state(), **same} != {**(self._base or {}), **same}

    def _save_state(self):
        f = self._state_file()
        if not f or self._base is not None and not self._changed_state():
            return  # a project that was only looked at stays as it is
        self._save_options()
        st = self._state()
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")  # a crash while writing must not cost the work of a clip
        part.write_text(json.dumps(st, indent=1))
        part.replace(f)
        if self._base is not None:
            self._base = st

    def _state(self) -> dict:
        return {"prompts": self._clean_prompts(), "obj": self.obj, "tracked": self.tracked, "stale": self.stale,
                "edges": self.edges_used, "model": self.model_combo.currentData()}

    def _load_state(self) -> dict:
        self.prompts, self.undo, self.obj, self.frame = {}, [], "1", 0
        self.tracked = self.stale = False
        self.edges_used = ""
        f, st = self._state_file(), {}
        if f and f.exists():
            try:
                st = json.loads(f.read_text())
                self.prompts = st.get("prompts", {})
                self.obj = st.get("obj", "1")
                self.stale = bool(st.get("stale"))
                self.edges_used = st.get("edges", "")
                first = sorted(int(fr) for o in self.prompts.values() for fr in o)
                self.frame = first[0] if first else 0
                self.log.line(tr("Selection restored from {file}.", file=f.name))
            except (OSError, ValueError):
                pass
        return st

    def shutdown(self):
        self._save_state()
        self._clock.stop()
        if self._extract is not None:
            self._extract.blockSignals(True)
            self._extract.kill()
            self._extract.waitForFinished(2000)
        for w in (self.worker, *self.drawers):
            w.stop_worker()
        self.pane.cleanup()
