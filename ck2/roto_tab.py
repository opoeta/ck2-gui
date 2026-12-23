"""Hint and Roto tabs (one class, `matte` picks the mode).

Hint: pick what to keep (points, boxes, lassos), SAM 2.1 tracks it, and the result becomes
CorridorKey's hint video plus a garbage matte that paints everything outside it (crew,
stands, other actors) with the clip's own screen colour.

Roto: the same picking, run in the optional Roto environment (<engine>/roto-env: SAM 2.1 /
SAM 3, MatAnyone 2 for soft edges), exported as alpha / cutout EXRs and Fusion shapes."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
from pathlib import Path

from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QBrush, QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap,
    QPolygonF, QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGraphicsEllipseItem,
    QGraphicsPathItem, QGraphicsPixmapItem, QGridLayout, QLineEdit,
    QSizePolicy, QGraphicsRectItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QGraphicsTextItem, QMessageBox, QPushButton, QScrollArea, QSlider, QToolButton,
    QVBoxLayout, QWidget,
)

from . import jobs, licenses, removal, ui
from .i18n import N_, tr
from .jobs import Job
from .kit_installer import KitInstaller
from .plat import BACKEND, IS_MAC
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
SCREEN_TEXT = {"green": N_("green"), "blue": N_("blue")}
UNDO_KEY = QKeySequence.StandardKey.Undo
OBJ_COLORS = ["#3ddc84", "#4fa3ff", "#ffb347", "#ff6bd6", "#b388ff", "#ffd54f"]
DISPLAY_MAX = 1280  # Hint: SAM works at 1024 internally; display/mask frames this wide
# Roto keeps the clip's full resolution (SAM gets its own 1024 copy inside the worker).


def roto_env_python(engine: Path) -> Path:
    """The Roto environment's Python (<engine>/roto-env), made by Setup → Roto models."""
    from .tools import IS_WIN
    env = Path(engine) / "roto-env"
    return env / ("Scripts/python.exe" if IS_WIN else "bin/python")


LONG = {"track", "matte", "videomama", "export_hint", "garbage", "export_matte", "shapes", "remove", "fill", "write"}
SOFT = {"matanyone": "MatAnyone 2", "videomama": "VideoMaMa"}  # edges made after tracking


def matanyone_installed(engine: Path) -> bool:
    return (Path(engine) / "roto-env" / "models" / "matanyone2.pth").is_file()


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
        self._buf = ""
        self._queue: list[tuple[dict, object]] = []
        self._pending = None
        self.ready = False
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
        self.ready = False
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
                if not msg.get("ok"):
                    self.log.emit(f"[error] {msg.get('error')}\n")
                if cb:
                    cb(msg)
                self._pump()
                if not self.busy():
                    self.settled.emit()

    def _on_exit(self):
        pending = [self._pending] if self._pending else []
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
        self.scene().addItem(self.msg_item)
        self._marks: list = []
        self._drag = None
        self._band = None
        self._lasso: list[QPointF] | None = None
        self._lasso_item = None
        self._lasso_op = 1
        self._fit = True
        self.tool = "point"  # point / box / lasso / brush / eraser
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

    def set_message(self, text: str):
        """Shown while no frame is loaded (the viewer would otherwise be black)."""
        self.msg_item.setPlainText(text)
        self.msg_item.setVisible(True)
        if self.frame_item.pixmap().isNull():
            r = self.msg_item.boundingRect().adjusted(-40, -40, 40, 40)
            self.scene().setSceneRect(r)
            self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
            self.resetTransform()
            self.centerOn(self.msg_item)

    def clear_frame(self, text: str):
        self.frame_item.setPixmap(QPixmap())
        self.mask_item.setPixmap(QPixmap())
        self.set_marks([], None, "#000")
        self.set_message(text)

    def set_frame(self, pix: QPixmap):
        self.msg_item.setVisible(False)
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
        if self.tool == "lasso" and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            cut = e.button() == Qt.MouseButton.RightButton or bool(mods & Qt.KeyboardModifier.AltModifier)
            self._lasso_op = 0 if cut else 1
            self._lasso = [p]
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
                path = QPainterPath()
                path.addPolygon(QPolygonF(self._lasso))
                self._lasso_item.setPath(path)
            return
        super().mouseMoveEvent(e)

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
        if self._fit and not self.frame_item.pixmap().isNull():
            self.fitInView(self.frame_item, Qt.AspectRatioMode.KeepAspectRatio)


# ==================================================================== tab

class RotoTab(QWidget):
    applied = Signal(object)  # Job
    request_setup = Signal()
    _tabs: list = []  # every Hint / Roto / Remove tab: only one keeps a model in GPU memory
    NAME = NS = ""    # set by RemoveTab
    # Whole sentences per tab (RemoveTab has its own): word order changes between languages.
    GROUP_TEXT = N_("2 · Select what to keep")
    POINT_TIP = N_("Click what you want to keep. Right-click to take an area out of the selection.")
    ADD_TIP = N_("Add another person or prop. All objects are combined into one matte.")
    EMPTY_TEXT = N_("Select what to keep with a point, a box or a lasso.")
    FIRST_TEXT = N_("Select what to keep first.")
    RESET_TEXT = N_("This deletes the selection and the tracked masks for {name}. You cannot undo this.")
    WORK = ("live", "masks", "objects", "matte")  # what goes with it, in the working folder
    SCRUB = QSlider
    STAYS = False     # True: the clip stays open while SAM isn't running

    def __init__(self, settings: AppSettings, key_tab, matte: bool = False, parent=None):
        super().__init__(parent)
        self.s = settings
        self.key = key_tab
        self.matte = matte
        self.name = self.NAME or (N_("Roto") if matte else N_("Hint"))
        self.ns = self.NS or ("rotomatte" if matte else "roto")  # settings keys (Hint keeps the old ones)
        RotoTab._tabs.append(self)
        self.worker = RotoWorker(self)
        self.worker.log.connect(lambda t: self.log.feed(t))
        self.worker.progress.connect(self._on_progress)
        self.worker.died.connect(self._on_worker_died)
        self.job: Job | None = None
        self.asked: Job | None = None  # the clip the user asked for: only this one opens by itself
        self.dir: Path | None = None
        self.nframes = 0
        self.frame = 0
        self.prompts: dict[str, dict[str, dict]] = {}
        self.undo: list[tuple[str, str, dict | None]] = []
        self.obj = "1"
        self.tracked = False
        self.stale = False
        self._prompt_dirty = False
        self._prompt_busy = False
        self._preview_img: QPixmap | None = None
        self._extract: QProcess | None = None
        self.edges_used = ""  # Roto: "matanyone" or "sam", for the last track
        self._build_ui()
        self._save_timer = QTimer(self, singleShot=True, interval=600)
        self._save_timer.timeout.connect(self._save_state)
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
        tools.setSpacing(12)
        seg = self.tool_seg = ui.Seg()
        self.tool_btns: dict[str, QToolButton] = {}
        alt = "⌥" if IS_MAC else "Alt"
        for key, text, tip in (
                ("point", tr("Point") + "  P", tr(self.POINT_TIP)),
                ("box", tr("Box") + "  B", tr("Drag a rectangle around an object or area.")),
                ("lasso", tr("Lasso") + "  L", tr("Draw around an area to add it; right-drag or {alt}+drag "
                                                  "subtracts an area.", alt=alt))):
            self.tool_btns[key] = seg.add(key, text, key, tip)
        seg.picked.connect(self._set_tool)
        tools.addWidget(seg)
        self.exact_cb = QCheckBox(tr("Lasso: exact edge"))
        self.exact_cb.setToolTip(tr("On: the lasso's outline is the edge, exactly as drawn.\n"
                                    "Off: SAM finds the real edge of what's inside the lasso."))
        self.exact_cb.setChecked(bool(self.s.get(f"{self.ns}/lasso_exact", True, typ=bool)))
        self.exact_cb.toggled.connect(lambda v: self.s.set(f"{self.ns}/lasso_exact", v))
        tools.addWidget(self.exact_cb)
        tools.addStretch()
        ll.addWidget(bar)
        ll.addWidget(ui.line())
        self.view = RotoView()
        self.view.setAccessibleName(tr("Clip viewer"))
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.clicked.connect(self._on_click)
        self.view.boxed.connect(self._on_box)
        self.view.lassoed.connect(self._on_lasso)
        self.view.wanted.connect(lambda: self._extract or self.nframes or self.available() or self.open_clip())
        ll.addWidget(self.view, 1)
        ll.addWidget(ui.line())
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(36)
        nav = self.nav = QHBoxLayout(bar)
        nav.setContentsMargins(10, 0, 10, 0)
        nav.setSpacing(6)
        self.frame_lbl = QLabel(tr("No clip loaded"))
        self.frame_lbl.setMinimumWidth(130)
        self.prev_btn = ui.IconButton("prev", tr("Previous frame") + " (←)", px=20)
        self.prev_btn.clicked.connect(lambda: self.goto(self.frame - 1))
        self.next_btn = ui.IconButton("next", tr("Next frame") + " (→)", px=20)
        self.next_btn.clicked.connect(lambda: self.goto(self.frame + 1))
        self.scrub = self.SCRUB(Qt.Orientation.Horizontal)
        self.scrub.valueChanged.connect(self.goto)
        self.scrub.setAccessibleName(tr("Frame"))
        self.fit_btn = QPushButton(tr("Fit view"))
        self.fit_btn.setIcon(ui.icon("fit", ui.C["t1"]))
        self.fit_btn.clicked.connect(self.view.fit)
        for w in (self.frame_lbl, self.prev_btn, self.scrub, self.next_btn, self.fit_btn):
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

        f = ui.step(pl, tr("1 · Clip"))
        self.steps = [f.section]
        self.clip_combo = ui.Combo()
        self._narrow(self.clip_combo)
        self.clip_combo.setAccessibleName(tr("Clip"))
        self.clip_combo.activated.connect(lambda _: self.open_clip())
        f.addRow(self.clip_combo)
        self.load_btn = QPushButton(tr("Load clip"))
        self.load_btn.clicked.connect(lambda: self.open_clip(force=self.nframes > 0))
        self.model_combo = ui.Combo()
        self._narrow(self.model_combo)
        for mid, text in MODELS + ([SAM3] if self.matte else []):
            self.model_combo.addItem(tr(text), mid)
        default = "facebook/sam2.1-hiera-large" if BACKEND == "cuda" else "facebook/sam2.1-hiera-base-plus"
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(
            self.s.get(f"{self.ns}/model", default))))
        f.addRow(ui.label(tr("Model:"), 84), self.model_combo)
        if self.matte:  # SAM 3 has a licence of its own; SAM 2.1 is free
            licenses.seal_items(self.model_combo)
            row = licenses.LicenseRow(self, self.model_combo.currentData())
            self.model_combo.currentIndexChanged.connect(lambda _: row.set(self.model_combo.currentData()))
            f.addRow(row)
        f.addRow(self.load_btn)
        self.clip_info = ui.muted(tr("Add clips in the Key screen, then load one here."), note=True)
        f.addRow(self.clip_info)

        f = ui.step(pl, tr(self.GROUP_TEXT))
        self.steps.append(f.section)
        self.obj_combo = ui.Combo()
        self._narrow(self.obj_combo)
        self.obj_combo.currentIndexChanged.connect(self._obj_changed)
        f.addRow(ui.label(tr("Object:"), 84), self.obj_combo)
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
        f.addRow(ui.Row(b_add, b_del))
        f.addRow(ui.Row(self.undo_btn, self.clear_btn))
        f.addRow(self.reset_btn)

        f = ui.step(pl, tr("3 · Track"))
        self.steps.append(f.section)
        self.hold = QCheckBox(tr("Animation: hold repeated drawings"))
        self.hold.setToolTip(tr("Animation often shows one drawing for 2 or 3 frames. This gives those "
                                "frames the same mask, so the edges don't shimmer."))
        self.hold.setChecked(bool(self.s.get(f"{self.ns}/hold", False, typ=bool)))
        self.hold.toggled.connect(lambda on: self.s.set(f"{self.ns}/hold", on))
        ui.Wrap(self.hold)
        f.addRow(self.hold)
        self.track_btn = QPushButton(tr("Track clip"))
        self.track_btn.setIcon(ui.icon("play", ui.C["t1"]))
        self.track_btn.setToolTip(tr("Follow the selection through every frame of the clip."))
        self.track_btn.clicked.connect(self.track)
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", ui.C["t1"]))
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self._stop_work)
        f.addRow(ui.Row(self.track_btn, self.stop_btn))
        self.prog = ui.Bar()
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        self.prog.setAccessibleName(tr("Progress"))
        f.addRow(self.prog)
        self.track_status = ui.muted(tr("Not tracked yet."), note=True)
        f.addRow(self.track_status)

        self.uses = ui.StatusLine(parent=self)  # what a non-commercial model makes, said before it is made
        self.uses.hide()
        if self.matte:
            self._build_matte_ui(pl)
        else:
            self._build_hint_ui(pl)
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
        self.apply_status.setMinimumHeight(18)
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setProperty("big", True)
        fl.addWidget(self.uses)
        fl.addWidget(self.apply_status)
        fl.addWidget(self.apply_btn)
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
                        (QKeySequence(Qt.Key.Key_L), lambda: self._set_tool("lasso"))):
            sc = QShortcut(seq, left)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self._set_tool(self.s.get(f"{self.ns}/tool", "point") or "point")

    def _build_hint_ui(self, pl):
        f = ui.step(pl, tr("4 · Hint for CorridorKey"))
        self.grow = w = ui.Slider(-30, 30, int(self.s.get("roto/grow", 0)), 0, suffix=" px")
        self.grow.setToolTip(tr("Shrink (−) or grow (+) the hint. CorridorKey works well with "
                                "a slightly eroded, soft hint."))
        self.grow.setAccessibleName(tr("Shrink or grow"))
        f.addRow(ui.label(tr("Shrink/Grow:"), 84), w)
        self.soften = w = ui.Slider(0, 40, int(self.s.get("roto/soften", 4)), 4, suffix=" px")
        self.soften.setAccessibleName(tr("Hint feather"))
        f.addRow(ui.label(tr("Feather:"), 84), w)
        b = QPushButton(tr("Preview hint on this frame"))
        b.setIcon(ui.icon("eye", ui.C["t1"]))
        b.clicked.connect(lambda: self._preview("hint"))
        f.addRow(b)

        self.garbage_on = QCheckBox(tr("Remove everything outside the subject"))
        self.garbage_on.setChecked(self.s.get("roto/garbage", True))
        f = ui.step(pl, tr("5 · Garbage matte"), self.garbage_on.isChecked())
        sec = f.section  # closed, its header still tells whether it is on
        self.garbage_on.toggled.connect(lambda on: sec.set_summary(tr("On") if on else tr("Off")))
        sec.set_summary(tr("On") if self.garbage_on.isChecked() else tr("Off"))
        self.garbage_on.setToolTip(tr("Crew, light stands and other people outside the margin are "
                                      "replaced by the clip's own green/blue before keying, so they "
                                      "can't appear in any output."))
        ui.Wrap(self.garbage_on)
        f.addRow(self.garbage_on)
        self.margin = w = ui.Slider(0, 300, int(self.s.get("roto/margin", 60)), 60, suffix=" px")
        self.margin.setToolTip(tr("Safety distance around the subject that stays untouched "
                                  "(hair, motion blur, shadows you want to keep)."))
        self.margin.setAccessibleName(tr("Margin"))
        f.addRow(ui.label(tr("Margin:"), 84), w)
        self.feather = w = ui.Slider(0, 150, int(self.s.get("roto/feather", 30)), 30, suffix=" px")
        self.feather.setAccessibleName(tr("Garbage matte feather"))
        f.addRow(ui.label(tr("Feather:"), 84), w)
        self.screen = ui.Combo()
        self._narrow(self.screen)
        for text, val in ((tr("Auto-detect"), "auto"), (tr("Green screen"), "green"),
                          (tr("Blue screen"), "blue")):
            self.screen.addItem(text, val)
        f.addRow(ui.label(tr("Screen:"), 84), self.screen)
        b = QPushButton(tr("Preview garbage matte on this frame"))
        b.setIcon(ui.icon("eye", ui.C["t1"]))
        b.clicked.connect(lambda: self._preview("garbage"))
        f.addRow(b)

        self.apply_btn = QPushButton(tr("Apply hint to this clip"))
        self.apply_btn.setIcon(ui.icon("check", ui.C["onacc"], on=ui.C["onacc"]))
        self.apply_btn.clicked.connect(self.apply)
        self.apply_status = QLabel("")
        for sl in (self.grow, self.soften, self.margin, self.feather):
            sl.valueChanged.connect(lambda _: self._save_timer.start())
        self.garbage_on.toggled.connect(lambda _: self._save_timer.start())

    def _build_matte_ui(self, pl):
        f = ui.step(pl, tr("4 · Edges"))
        self.edges = ui.Combo()
        self._narrow(self.edges)
        self.edges.addItem(tr("MatAnyone 2 – hair, motion blur"), "matanyone")
        self.edges.addItem(tr("VideoMaMa – finest hair, slower"), "videomama")
        self.edges.addItem(tr("SAM only – solid edges"), "sam")
        self.edges.setAccessibleName(tr("Edges"))
        self.edges.setCurrentIndex(max(0, self.edges.findData(self.s.get(f"{self.ns}/edges", "matanyone"))))
        self.edges.currentIndexChanged.connect(lambda _: (self._save_timer.start(), self._edges_note()))
        f.addRow(self.edges)
        licenses.seal_items(self.edges)
        self.license = licenses.LicenseRow(self, self.edges.currentData())
        f.addRow(self.license)
        self.edges_lbl = ui.muted(note=True)
        f.addRow(self.edges_lbl)
        self.mama = KitInstaller("videomama", self, self._update_enabled)
        f.addRow(self.mama)

        f = ui.step(pl, tr("5 · Export"))
        self.out_edit = QLineEdit(self.s.get(f"{self.ns}/out_dir", "") or "")
        self.out_edit.setPlaceholderText(tr("Default: next to the clip, in <clip>_roto_export"))
        self.out_edit.setAccessibleName(tr("Export folder"))
        self.out_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        b = ui.IconButton("folder", tr("Choose export folder"))
        b.clicked.connect(self._browse_out)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(self.out_edit, 1)
        row.addWidget(b)
        f.addRow(ui.label(tr("Folder:"), 84), row)
        self.exp_alpha = QCheckBox(tr("Matte – EXR sequence"))
        self.exp_cutout = QCheckBox(tr("Cutout – premultiplied RGBA EXR"))
        self.exp_shapes = QCheckBox(tr("Shapes for Fusion (.setting)"))
        self.exp_shapes.setToolTip(tr("One editable, keyframed Polygon mask per object: drag the file "
                                      "into Fusion's node editor to fix the roto by hand. Shapes have "
                                      "solid edges; the hair stays in the matte."))
        for cb, k in ((self.exp_alpha, "alpha"), (self.exp_cutout, "cutout"), (self.exp_shapes, "shapes")):
            cb.setChecked(bool(self.s.get(f"{self.ns}/exp_{k}", True, typ=bool)))
            cb.toggled.connect(lambda _: self._save_timer.start())
            ui.Wrap(cb)
            f.addRow(cb)
        self.apply_btn = QPushButton(tr("Export"))
        self.apply_btn.setIcon(ui.icon("export", ui.C["onacc"], on=ui.C["onacc"]))
        self.apply_btn.clicked.connect(self.export_matte)
        self.apply_status = QLabel("")
        self._edges_note()

    def _edges_note(self):
        """What the edges will be made with; the result's line tells of the ones that were."""
        if not self.matte:
            return
        self.license.set(self.edges.currentData())
        self.edges_lbl.hide()
        self.mama.refresh(self.edges.currentData() == "videomama" and not self.available())
        if self.edges.currentData() == "matanyone" and not matanyone_installed(self.s.engine_dir):
            self.edges_lbl.setText(tr("MatAnyone 2 isn't installed (Settings → Roto models), so the edges "
                                      "come from SAM."))
            self.edges_lbl.show()
        elif self.edges.currentData() == "sam":
            self.edges_lbl.setText(tr("Solid edges from SAM, no extra licence."))
            self.edges_lbl.show()
        pick = self.edges.currentData()
        ready = (matanyone_installed(self.s.engine_dir) if pick == "matanyone" else
                 pick == "videomama" and removal.installed(self.s.engine_dir, pick))
        licenses.warn(self.uses, self.edges_used if self.tracked and not self.stale else pick if ready else None)

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, tr("Export folder"), self.out_edit.text() or str(Path.home()))
        if d:
            self.out_edit.setText(d)
            self._save_timer.start()

    def _set_tool(self, tool: str):
        if tool not in self.tool_btns:
            tool = "point"
        self.tool_btns[tool].setChecked(True)
        self.view.set_tool(tool)
        self.s.set(f"{self.ns}/tool", tool)
        undo = QKeySequence(UNDO_KEY).toString(QKeySequence.SequenceFormat.NativeText)
        text = {
            "point": tr("<b>Click</b>: add to the selection · <b>Right-click</b>: subtract · "
                        "<b>Shift+drag</b>: box"),
            "box": tr("<b>Drag</b>: box around an object (one box per object) · <b>Click</b>: add · "
                      "<b>Right-click</b>: subtract"),
            "lasso": tr("<b>Draw</b>: add an area · <b>Right-drag</b> or <b>{alt}+drag</b>: subtract an area",
                        alt="⌥" if IS_MAC else "Alt"),
        }[tool]
        common = tr("<b>{undo}</b>: undo · <b>Wheel</b>: zoom · <b>Middle-drag</b>: pan · "
                    "<b>←/→</b>: previous / next frame", undo=undo)
        text = " · ".join((text, common, "● " + tr("add") + "  ■ " + tr("subtract")))
        self.help_lbl.setText(text.replace("<b>", f"<b style='color:{ui.C['t1']}'>"))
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
            return tr("Add clips in the Key screen first.")
        return tr("Click here to load {name}. SAM then uses GPU memory.", name=self.key.jobs[idx].name)

    def _auto_load(self):
        """Opens the clip again after a stop, or when the tab comes back. Never the first time: SAM takes GPU
        memory and a folder on disk, so a look at the tab doesn't start it."""
        if not self.isVisible() or self.available() or self.clip_combo.count() == 0:
            return
        if self._extract is not None:
            return
        idx = self.clip_combo.currentData()
        if idx is None or idx >= len(self.key.jobs):
            return
        if self.job is self.key.jobs[idx] and self.nframes and (self.STAYS or self.worker.running()):
            return
        if self.asked is self.key.jobs[idx]:
            self.load_clip()
            return
        if self.nframes:
            self._save_state()
            self.nframes = 0
        self.view.clear_frame(self._invite())
        self._update_enabled()

    # ================================================================ availability

    def _setup_missing(self) -> str | None:
        """What has to be done in Setup before this tab can work."""
        if BACKEND == "mlx":
            return tr("This screen needs the official engine. In Settings, set Mac engine to "
                      "'Official engine on Apple GPU'.")
        if not jobs.venv_python(self.s.engine_dir).exists():
            return tr("Install the engine in Settings first.")
        if self.matte and not self._python().exists():
            return tr("Roto runs in its own environment with the newest models: install it in "
                      "Settings → Roto models (a few GB, once).")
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

    def _others_settled(self):
        """Another tab's long job ended: this one may have been waiting for the GPU."""
        for t in RotoTab._tabs:
            if t is not self and t.isVisible():
                t._update_enabled()
                t._auto_load()

    def _python(self) -> Path:
        eng = self.s.engine_dir
        return roto_env_python(eng) if self.matte else jobs.venv_python(eng)

    def _update_enabled(self):
        self._edges_note()
        why = self.available()
        self.banner.setVisible(bool(why))
        link = ""
        if why and self._setup_missing():
            link = "  <a href='#' style='color:#FFE7AE'>" + tr("Open Settings") + "</a>"
        self.banner.setText(f"{html.escape(why)}{link}" if why else "")
        self.clip_name.setText(self.job.name if self.job else "")
        has = self.nframes > 0
        for w in (self.track_btn, self.apply_btn, self.undo_btn, self.clear_btn, self.reset_btn):
            w.setEnabled(has and not why and not self.worker.busy())
        working = self.working()
        for w in (self.b_add, self.b_del):
            w.setEnabled(has and not working)
        for w in (self.clip_combo, self.model_combo):  # the running job belongs to this clip
            w.setEnabled(not working)
        self.stop_btn.setVisible(working)
        self.load_btn.setText(tr("Reload clip") if has else tr("Load clip"))
        self.load_btn.setToolTip(tr("Reads the frames again, for when the file was replaced") if has else "")
        self.load_btn.setEnabled(not why and not working and self.clip_combo.count() > 0)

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
            self.clip_info.setVisible(not self.key.jobs)  # "Add clips…": the viewer says how to load the one chosen
        if not self.nframes:
            why = self.available()
            self.view.set_message(why or self._invite())
        self._update_enabled()

    def _mark(self, j: Job) -> str:
        if self.matte:
            return "  ✓ " + tr("roto") if (self._roto_dir(j) / "matte").is_dir() or \
                (self._roto_dir(j) / "masks").is_dir() else ""
        return "  ✓ " + tr("hint") if getattr(j, "roto_dir", None) else ""

    # ================================================================ worker

    def _ensure_worker(self) -> bool:
        why = self.available()
        if why:
            QMessageBox.information(self, tr(self.name), why)
            return False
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
        self.log.line(tr("Loading {model} (the first time downloads it from Hugging Face)…", model=mid))
        self.track_status.setText(tr("Loading SAM…"))

        def done(r):
            if r.get("ok"):
                self.worker.model = mid
                self.log.line(f"SAM ready on {r.get('device')} ({r.get('dtype')}).")
                self.worker.session_dir = None
                then()
            else:
                err = str(r.get("error", ""))
                self.track_status.setText(
                    tr("This model needs a Hugging Face token. Add it in Settings → Engine, then "
                       "restart the app.") if "gated" in err or "token" in err else
                    tr("The model did not load. Check your internet connection, then press Reload clip. "
                       "Details are in the log."))
            self._update_enabled()
        self.worker.send(done, cmd="load_model", model=mid)

    def _on_worker_died(self):
        self._prompt_busy = False
        self.log.line("[worker] stopped.")
        if self.nframes and not self.STAYS:
            self._save_state()
            self.nframes = 0  # nothing works without it: the clip opens again when the tab is shown
            self.track_status.setText(tr("SAM was closed. Press Load clip to go on."))
        self._update_enabled()

    def _stop_work(self):
        self._stopped_by_user = True
        self.worker.kill()  # the running job's callback cleans up
        self._reopen_timer.start()

    def _reopen(self):
        """A fresh SAM on the same clip: after a stop, or to free another model's memory."""
        self.worker.stop_worker()
        self.nframes = 0  # when another tab is in front, the clip opens on the way back
        self._auto_load()

    def release(self):
        """Free GPU memory (called before CorridorKey keying starts)."""
        self.asked = None
        if self.worker.running():
            self.log.line("Releasing SAM to free the GPU memory.")
            self.worker.stop_worker()

    # ================================================================ clip loading

    def _roto_dir(self, j: Job) -> Path:
        """Where the frames, the selection and the masks are: in the clip's output folder. Earlier versions put
        it next to the clip, and those projects stay where they are.
        shortcut: with another output folder chosen in between, the work of a clip isn't found again; keep the
        folder in the queue if that ever bites."""
        name = "_remove" if self.NS == "remove" else "_rotomatte" if self.matte else "_roto"
        new = jobs.job_out_dir(j, self.key.run_settings()) / (j.work_name + name)
        old = [j.source.parent / (j.name + name)] if j.work_name == j.name else []
        return next((d for d in (*old, new, jobs.default_out_dir(j, None) / new.name) if d.is_dir()), new)

    def _source(self, j: Job) -> Path:
        return getattr(j, "original_input", None) or j.input

    def load_clip(self, force: bool = False):
        if not self._ensure_worker():
            return
        idx = self.clip_combo.currentData()
        if idx is None or idx >= len(self.key.jobs):
            return
        j = self.key.jobs[idx]
        if (not force and self.job is j and self.nframes
                and (self.STAYS or self.worker.session_dir == str(self._roto_dir(j) / "frames"))):
            return  # already loaded and open in SAM
        if self.job is not None and self.job is not j:
            self._save_state()
        self.job, self.dir = j, self._roto_dir(j)
        self.nframes = 0
        self.view.clear_frame(tr("Loading {name}…", name=j.name))
        self.dir.mkdir(parents=True, exist_ok=True)
        frames = self.dir / "frames"
        folder = tr("Working folder: {folder}", folder=html.escape(str(self.dir)))
        self.clip_info.show()
        self.clip_info.setText(f"<b>{html.escape(j.name)}</b><br>{html.escape(str(self._source(j)))}<br>"
                               f"<span style='color:#9a9a9a'>{folder}</span>")
        self.clip_info.setMinimumHeight(self.clip_info.heightForWidth(270))  # a pane that scrolls gives it too little
        self._load_state()
        if force and frames.is_dir():
            shutil.rmtree(frames, ignore_errors=True)
        first = next(iter(sorted(frames.glob("*.jpg"))), None) if frames.is_dir() else None
        old_w = QImage(str(first)).width() if first is not None and self.matte else 0
        if old_w and old_w < self._full_size()[0]:
            self.log.line(tr("These frames were made smaller than the clip: making them again at full "
                             "resolution. Your selection is kept. Track the clip again afterwards."))
            shutil.rmtree(frames, ignore_errors=True)
            self._scale_prompts(self._full_size()[0] / old_w)
            self._save_state()
            self.stale = self.stale or self.tracked
            first = None
        if first is not None:
            self._frames_ready()
            return
        frames.mkdir(parents=True, exist_ok=True)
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
        curve = [jobs.LINEAR_TO_SRGB] if linear else []
        if self.matte:  # Roto: full resolution, best JPEG quality
            args += [*(["-vf", *curve] if curve else []), "-q:v", "1", "-qmin", "1", "-start_number", "0", str(frames / "%06d.jpg")]
        else:
            args += ["-vf", ",".join([*curve, f"scale='min({DISPLAY_MAX},iw)':-2"]), "-q:v", "3", "-start_number", "0",
                     str(frames / "%06d.jpg")]
        self.track_status.setText(tr("Reading the frames of the clip…"))
        self.view.set_message(tr("Reading the frames of the clip…"))
        self.log.line(tr("Reading the frames of the clip…"))
        p = QProcess(self)
        p.finished.connect(lambda code, _s: self._extracted(code, p))
        self._extract = p
        p.start("ffmpeg", args)

    def _extracted(self, code, p):
        err = bytes(p.readAllStandardError()).decode(errors="replace").strip()
        self._extract = None
        if code != 0:
            self.log.line(f"[error] ffmpeg: {err[-400:]}")
            text = tr("This clip could not be read. Check that the file still exists and is a video or "
                      "an image sequence. Details are in the log.")
            self.track_status.setText(text)
            self.view.set_message(text)
            return
        self._frames_ready()

    def _frames_ready(self):
        files = sorted((self.dir / "frames").glob("*.jpg"))
        self.nframes = len(files)
        if not self.nframes:
            self.view.set_message(tr("No frames could be read from this clip."))
            return
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, max(0, self.nframes - 1))
        self.scrub.blockSignals(False)
        self.goto(min(self.frame, self.nframes - 1), force=True)
        self.view.fit()
        n_masks = len(list((self.dir / "masks").glob("*.png"))) if (self.dir / "masks").is_dir() else 0
        self.tracked = n_masks == self.nframes and self.nframes > 0
        self._update_track_status()
        self._refresh_objects()
        if not (self.STAYS and self.tracked):
            self._open_sam()
        self._update_enabled()

    def _open_sam(self, then=None):
        """SAM on the frames of this clip."""
        self.track_status.setText(self.track_status.text() + "  " + tr("Loading SAM…"))

        def opened(r):
            if r.get("ok"):
                self.worker.session_dir = str(self.dir / "frames")
                self.log.line(tr("Clip ready. Frames: {n}. Working size: {w}×{h}.", n=r["frames"], w=r["w"],
                                 h=r["h"]))
                self._update_track_status()
                if self._has_prompts(self.frame):
                    self._request_prompt_mask()
                if then:
                    then()
            self._update_enabled()
        self._ensure_model(lambda: self.worker.send(opened, cmd="open",
                                                    frames_dir=str(self.dir / "frames")))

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
        self._preview_img = None
        pix = QPixmap(str(self.dir / "frames" / f"{i:06d}.jpg"))
        self.view.set_frame(pix)
        self._show_overlay()
        self._show_marks()
        self._show_frame_number()

    def _show_frame_number(self):
        i, n = self.frame + 1, self.nframes
        self.frame_lbl.setText(tr("Frame {i} of {n} · has selection", i=i, n=n) if self._has_prompts(self.frame)
                               else tr("Frame {i} of {n}", i=i, n=n))

    def _mask_file(self) -> Path | None:
        """The mask of this frame: the selection's own while that is newer than the tracked one."""
        live = self.dir / "live" / f"{self.frame:06d}.png"
        tracked = self.dir / "masks" / f"{self.frame:06d}.png"
        soft = self.dir / "matte" / f"{self.frame:06d}.png"
        if self.edges_used in SOFT and soft.exists():
            tracked = soft  # show the soft matte (hair) once it's made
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
        self._snapshot()
        self._entry()["regions"].append({"poly": poly, "op": int(op), "exact": self.exact_cb.isChecked()})
        self._prompts_changed()

    def _ready_for_prompts(self) -> bool:
        if self.nframes == 0 or not self.worker.running():
            return False
        if getattr(self.worker, "session_dir", None) != str(self.dir / "frames"):
            self.track_status.setText(tr("Still loading SAM, try again in a moment."))
            return False
        return True

    def _undo(self):
        if not self.undo:
            return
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

    def _request_prompt_mask(self):
        if self._prompt_busy:
            self._prompt_dirty = True
            return
        if not self._has_prompts(self.frame):
            self.view.set_mask(None, "#000")
            if self.tracked and not self.stale:
                self._show_overlay()
            return
        self._prompt_busy = True
        self._prompt_dirty = False
        frame = self.frame
        out = self.dir / "live" / f"{frame:06d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)

        def done(r):
            self._prompt_busy = False
            if r.get("ok") and frame == self.frame and self._preview_img is None:
                self._show_overlay()
            if self._prompt_dirty:
                self._request_prompt_mask()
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

    def _obj_changed(self):
        self.obj = self.obj_combo.currentData() or "1"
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
            txt = "✓ " + (tr("Tracking finished with {model} edges. Frames: {n}. Check the clip. If the mask "
                             "drifts on a frame, fix it and press Track clip again.",
                             model=SOFT[self.edges_used], n=self.nframes) if self.edges_used in SOFT else
                          tr("Tracking finished. Frames: {n}. Check the clip. If the mask drifts on a frame, "
                             "fix it and press Track clip again.", n=self.nframes))
        elif self.tracked and self.stale:
            txt = tr("The selection changed after tracking. Press Track clip again.")
        elif n_prompt:
            txt = tr("Frames with a selection: {n}. When the mask looks right, press Track clip.", n=n_prompt)
        else:
            txt = tr(self.EMPTY_TEXT)
        self.track_status.setText(txt)

    def track(self):
        objs = self._clean_prompts()
        if not objs:
            QMessageBox.information(self, tr("Track"), tr(self.FIRST_TEXT))
            return
        masks = self.dir / "masks"
        for sub in ("masks", "objects", "matte"):
            shutil.rmtree(self.dir / sub, ignore_errors=True)
        self.tracked = self.stale = False
        self.prog.setRange(0, self.nframes)
        self.prog.setValue(0)
        self.track_status.setText(tr("Tracking…"))
        soft = self.edges.currentData() if self.matte else ""
        if soft == "matanyone" and not matanyone_installed(self.s.engine_dir):
            self.log.line(tr("MatAnyone 2 isn't installed (Settings → Roto models), so the edges come from SAM."))
            soft = ""
        elif soft == "videomama" and not removal.installed(self.s.engine_dir, "videomama"):
            self.log.line(tr("VideoMaMa isn't installed, so the edges come from SAM."))
            soft = ""
        anchor = min(int(f) for o in objs.values() for f in o)

        def finished(ok, edges):
            self.prog.setValue(self.nframes if ok else 0)
            if ok:
                self.tracked, self.stale = True, False
                self.edges_used = edges
                self._save_state()
                self.refresh_clips()
            self._update_track_status()
            self._show_overlay()
            self._update_enabled()

        def tracked(r):
            if not r.get("ok"):
                finished(False, "")
                return
            self.log.line(tr("Tracking finished. Frames: {n}.", n=r.get("frames")))
            if r.get("held"):
                self.log.line(tr("Repeated drawings held: {held}.", held=r["held"]))
            if soft not in SOFT:
                finished(True, "sam" if self.matte else "")
                return
            self.prog.setValue(0)
            self.track_status.setText(tr("Soft edges with {model} (hair, motion blur)…", model=SOFT[soft]))
            self.log.line(f"{SOFT[soft]}…")
            how = {"cmd": "matte", "anchor": anchor} if soft == "matanyone" else \
                {"cmd": "videomama", "code_dir": str(removal.removal_dir(self.s.engine_dir))}
            self.worker.send(lambda r2: finished(bool(r2.get("ok")), soft if r2.get("ok") else ""),
                             frames_dir=str(self.dir / "frames"), masks_dir=str(masks),
                             out_dir=str(self.dir / "matte"), **how)
        hold = self.hold.isChecked()
        extra = {"objects_dir": str(self.dir / "objects")} if self.matte or hold else {}
        self.worker.send(tracked, cmd="track", objects=objs, out_dir=str(masks), hold=hold, **extra)
        self._update_enabled()

    def _on_progress(self, i, n):
        self.prog.setRange(0, n)
        self.prog.setValue(i)

    # ================================================================ preview / apply

    def _preview(self, kind):
        if not self.tracked:
            QMessageBox.information(self, tr("Preview"), tr("Track the clip first. If you changed the "
                                                            "selection, press Track clip again."))
            return
        out = self.dir / f"preview_{kind}.jpg"

        def done(r):
            if r.get("ok"):
                self._preview_img = QPixmap(str(out))
                self.view.set_frame(self._preview_img)
                self.view.set_mask(None, "#000")
                n = self.frame + 1
                self.log.line(tr("Showing the hint on frame {n}. Go to another frame to return.", n=n)
                              if kind == "hint" else
                              tr("Showing the garbage matte on frame {n}. Go to another frame to return.", n=n))
        self.worker.send(done, cmd="preview", masks_dir=str(self.dir / "masks"), frame=self.frame,
                         frames_dir=str(self.dir / "frames"), kind=kind, out=str(out),
                         grow=self._scaled(self.grow.value()), soften=self._scaled(self.soften.value()),
                         margin=self._scaled(self.margin.value()),
                         feather=self._scaled(self.feather.value()),
                         screen=self.screen.currentData())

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

    def _full_size(self) -> tuple[int, int]:
        info = jobs.probe(self._source(self.job))
        return (info.width, info.height) if info else (0, 0)

    def _scaled(self, px: int) -> int:
        """Slider values are in full-resolution pixels; previews run at display size."""
        w, _ = self._full_size()
        disp = QPixmap(str(self.dir / "frames" / "000000.jpg")).width() or w
        return int(round(px * disp / w)) if w else px

    def apply(self):
        if not self.tracked or self.stale:
            QMessageBox.information(self, tr("Apply hint"), tr("Track the clip first. If you changed the "
                                                               "selection, press Track clip again."))
            return
        j, src = self.job, self._source(self.job)
        size = self._full_size()
        if not size[0]:
            QMessageBox.warning(self, tr("Apply hint"),
                                tr("This file could not be read: {path}. Check that it still exists.", path=src))
            return
        self.apply_status.setText(tr("Writing hint…"))
        self._save_state()

        def hint_done(r):
            if not r.get("ok"):
                self.apply_status.setText(tr("The hint was not saved. Check the free disk space next to the "
                                             "clip, then try again. Details are in the log."))
                self._update_enabled()
                return
            j.hint_mode, j.hint_path = "video", Path(r["out"])
            if not self.garbage_on.isChecked():
                if getattr(j, "original_input", None):
                    j.input, j.original_input = j.original_input, None
                finish(tr("✓ {name}: hint saved. Open the Key screen and press Key all clips.", name=j.name))
                return
            self.apply_status.setText(tr("Writing garbage-matted clip (full resolution)…"))
            out = (self.dir / f"{j.work_name}.mov") if j.kind == "video" else (self.dir / j.work_name)
            self.worker.send(garbage_done, cmd="garbage", masks_dir=str(self.dir / "masks"),
                             src=str(src), kind=j.kind, out=str(out),
                             margin=self.margin.value(), feather=self.feather.value(),
                             screen=self.screen.currentData(), fps=24, linear=False)

        def garbage_done(r):
            if not r.get("ok"):
                self.apply_status.setText(tr("The garbage-matted clip was not saved. Check the free disk "
                                             "space, then try again. Details are in the log."))
                self._update_enabled()
                return
            if not getattr(j, "original_input", None):
                j.original_input = src
            j.input = Path(r["out"])
            screen = r.get("screen")
            finish(tr("✓ {name}: hint and garbage-matted clip saved ({screen} screen). Open the Key screen and "
                      "press Key all clips.", name=j.name,
                      screen=tr(SCREEN_TEXT[screen]) if screen in SCREEN_TEXT else screen))

        def finish(message):
            j.roto_dir = self.dir
            j.note = N_("from the Hint screen")
            j.status = "queued" if j.status == "done" else j.status
            self.apply_status.setText(message)
            self.log.line(message)
            self.applied.emit(j)
            self.refresh_clips()
            self._update_enabled()

        self.worker.send(hint_done, cmd="export_hint", masks_dir=str(self.dir / "masks"),
                         size=list(size), out_dir=str(self.dir / "hint"),
                         grow=self.grow.value(), soften=self.soften.value())
        self._update_enabled()

    def export_matte(self):
        """Roto: full-resolution EXRs (matte / cutout) and Fusion shapes."""
        if not self.tracked or self.stale:
            QMessageBox.information(self, tr("Export"), tr("Track the clip first. If you changed the "
                                                           "selection, press Track clip again."))
            return
        j, src = self.job, self._source(self.job)
        size = self._full_size()
        if not size[0]:
            QMessageBox.warning(self, tr("Export"),
                                tr("This file could not be read: {path}. Check that it still exists.", path=src))
            return
        want_img = self.exp_alpha.isChecked() or self.exp_cutout.isChecked()
        if not (want_img or self.exp_shapes.isChecked()):
            QMessageBox.information(self, tr("Export"), tr("Select at least one item to export."))
            return
        out = Path(self.out_edit.text().strip()) if self.out_edit.text().strip() \
            else j.source.parent / f"{j.work_name}_roto_export"
        alpha_dir = self.dir / ("matte" if self.edges_used in SOFT else "masks")
        self._save_state()
        self.prog.setRange(0, self.nframes)
        self.prog.setValue(0)
        made: dict[str, int] = {}

        def fail(text):  # the worker's own error is already in the log
            self.apply_status.setText(text)
            self._update_enabled()

        def shapes():
            if not self.exp_shapes.isChecked():
                return finish()
            self.apply_status.setText(tr("Writing shapes for Fusion…"))
            dest = out / f"{j.work_name}_shapes.setting"

            def done(r):
                if not r.get("ok"):
                    return fail(tr("The shapes were not saved. Details are in the log."))
                made["keyframes"] = r.get("keyframes")
                finish()
            self.worker.send(done, cmd="shapes", objects_dir=str(self.dir / "objects"),
                             size=list(size), out=str(dest))

        def images_done(r):
            if not r.get("ok"):
                return fail(tr("The export did not finish. Details are in the log."))
            made["frames"] = r.get("frames")
            shapes()

        def finish():
            self.prog.setValue(self.nframes)
            values = dict(name=j.name, folder=out, **made)
            if "keyframes" not in made:
                text = tr("✓ {name}: export finished in {folder}. Frames: {frames}.", **values)
            elif "frames" not in made:
                text = tr("✓ {name}: export finished in {folder}. Shape keyframes: {keyframes}.", **values)
            else:
                text = tr("✓ {name}: export finished in {folder}. Frames: {frames}. Shape keyframes: "
                          "{keyframes}.", **values)
            self.apply_status.setText(text)
            self.log.line(text)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
            self._update_enabled()

        out.mkdir(parents=True, exist_ok=True)
        if want_img:
            self.apply_status.setText(tr("Writing EXRs at full resolution…"))
            self.worker.send(images_done, cmd="export_matte", alpha_dir=str(alpha_dir), src=str(src),
                             kind=j.kind, out_dir=str(out), name=j.work_name,
                             alpha=self.exp_alpha.isChecked(), cutout=self.exp_cutout.isChecked())
        else:
            shapes()
        self._update_enabled()

    # ================================================================ state

    def _state_file(self) -> Path | None:
        return self.dir / "roto.json" if self.dir else None

    def _save_options(self):
        if self.matte:
            self.s.set(f"{self.ns}/edges", self.edges.currentData())
            self.s.set(f"{self.ns}/out_dir", self.out_edit.text().strip())
            for cb, k in ((self.exp_alpha, "alpha"), (self.exp_cutout, "cutout"), (self.exp_shapes, "shapes")):
                self.s.set(f"{self.ns}/exp_{k}", cb.isChecked())
        else:
            for k, sl in (("grow", self.grow), ("soften", self.soften), ("margin", self.margin),
                          ("feather", self.feather)):
                self.s.set(f"roto/{k}", sl.value())
            self.s.set("roto/garbage", self.garbage_on.isChecked())

    def _save_state(self):
        self._save_options()
        f = self._state_file()
        if not f:
            return
        part = f.with_suffix(".part")  # a crash while writing must not cost the work of a clip
        part.write_text(json.dumps(self._state(), indent=1))
        part.replace(f)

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
                self.log.line(f"Restored the selection from {f.name}.")
            except (OSError, ValueError):
                pass
        return st

    def shutdown(self):
        self._save_state()
        self.worker.stop_worker()
