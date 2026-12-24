"""The guided tour: dims the window, leaves one control lit and says what it is for."""
from __future__ import annotations

from typing import Callable, NamedTuple

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import ui
from .i18n import tr

GAP, WIDTH = 12, 340


class Stop(NamedTuple):
    title: str
    text: str
    target: Callable[[], QWidget | None]  # asked when the stop is shown; None: the card stands in the middle
    enter: Callable[[], None] = lambda: None  # opens the screen the control is on


class Tour(QWidget):
    done = Signal()

    def __init__(self, window: QWidget, stops: list[Stop]):
        super().__init__(window)
        self.stops, self.at = stops, -1
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.card = QFrame(self)
        self.card.setObjectName("tour")
        self.card.setStyleSheet(f"QFrame#tour {{ background:{ui.C['bg2']}; border:1px solid {ui.C['acc']}; border-radius:6px; }}")
        self.card.setFixedWidth(WIDTH)
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        self.count = ui.muted(note=True)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-size:15px; font-weight:600;")
        self.text = QLabel()
        self.text.setWordWrap(True)
        row = QHBoxLayout()
        self.skip = QPushButton(tr("Skip the tour"))
        self.skip.setObjectName("quiet")
        self.back = QPushButton(tr("Back"))
        self.next = QPushButton()
        self.next.setObjectName("primary")
        self.skip.clicked.connect(self.finish)
        self.back.clicked.connect(lambda: self.go(self.at - 1))
        self.next.clicked.connect(lambda: self.go(self.at + 1))
        for b in (self.skip, self.back, self.next):
            b.installEventFilter(self)  # a button keeps the arrow keys to itself
        row.addWidget(self.skip)
        row.addStretch()
        row.addWidget(self.back)
        row.addWidget(self.next)
        for w in (self.count, self.title, self.text):
            lay.addWidget(w)
        lay.addSpacing(4)
        lay.addLayout(row)
        window.installEventFilter(self)
        self.show()
        self.go(0)

    def go(self, i: int):
        if i >= len(self.stops):
            return self.finish()
        self.at = max(0, i)
        stop = self.stops[self.at]
        stop.enter()
        self.count.setText(tr("{n} of {total}", n=self.at + 1, total=len(self.stops)))
        self.title.setText(stop.title)
        self.text.setText(stop.text)
        self.setAccessibleName(f"{stop.title}. {stop.text}")
        last = self.at == len(self.stops) - 1
        self.next.setText(tr("Start") if last else tr("Next"))
        self.skip.setVisible(not last)
        self.back.setEnabled(self.at > 0)
        self._place()
        self.raise_()
        self.next.setFocus()

    def finish(self):
        self.parentWidget().removeEventFilter(self)
        self.hide()
        self.done.emit()
        self.deleteLater()

    def _hole(self) -> QRect:
        w = self.stops[self.at].target()
        if w is None or not w.isVisible():
            return QRect()
        return QRect(w.mapTo(self.parentWidget(), QPoint(0, 0)), w.size()).adjusted(-4, -4, 4, 4) & self.rect()

    def _place(self):
        self.setGeometry(self.parentWidget().rect())
        # A wrapping label only knows its height once it knows its width.
        self.card.resize(WIDTH, self.card.layout().totalHeightForWidth(WIDTH))
        size, area, hole = self.card.size(), self.rect().adjusted(GAP, GAP, -GAP, -GAP), self._hole()
        best = QRect(QPoint(0, 0), size)
        best.moveCenter(area.center())
        if not hole.isEmpty():
            for x, y in ((hole.right() + GAP, hole.top()), (hole.left() - GAP - size.width(), hole.top()),
                         (hole.left(), hole.bottom() + GAP), (hole.left(), hole.top() - GAP - size.height())):
                r = QRect(QPoint(x, y), size)  # beside it, then under or over it, slid back into the window
                r.moveLeft(max(area.left(), min(r.left(), area.right() - size.width())))
                r.moveTop(max(area.top(), min(r.top(), area.bottom() - size.height())))
                if not r.intersects(hole):
                    best = r
                    break
        self.card.move(best.topLeft())
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        shade, hole = QPainterPath(), QRectF(self._hole())
        shade.addRect(QRectF(self.rect()))
        if not hole.isEmpty():
            shade.addRoundedRect(hole, 6, 6)  # odd-even fill: the second shape is a hole in the first
        p.fillPath(shade, QColor(0, 0, 0, 165))
        if not hole.isEmpty():
            p.setPen(QPen(QColor(ui.C["acc"]), 2))
            p.drawRoundedRect(hole.adjusted(1, 1, -1, -1), 6, 6)

    def eventFilter(self, obj, e):
        if obj is not self.parentWidget():
            if e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                self.keyPressEvent(e)
                return True
        elif e.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._place()
        return False

    def event(self, e):
        if e.type() == QEvent.Type.ShortcutOverride:
            e.accept()  # the window's shortcuts wait: Ctrl+Enter must not start a key behind the tour
        return super().event(e)

    def focusNextPrevChild(self, forward: bool) -> bool:
        order = [b for b in (self.skip, self.back, self.next) if b.isVisible() and b.isEnabled()]
        if not order:  # closing: Qt looks for another place for the focus
            return super().focusNextPrevChild(forward)
        now = order.index(self.focusWidget()) if self.focusWidget() in order else 0
        order[(now + (1 if forward else -1)) % len(order)].setFocus(Qt.FocusReason.TabFocusReason)
        return True

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.finish()
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            b = self.focusWidget()
            (b if isinstance(b, QPushButton) else self.next).click()
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            if k == Qt.Key.Key_Right or self.at:
                self.go(self.at + (1 if k == Qt.Key.Key_Right else -1))

    def mousePressEvent(self, e):
        e.accept()  # nothing behind the tour is clicked
