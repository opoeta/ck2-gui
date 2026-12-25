"""Key screen → Hint: a hint from the colour of the screen, for clips whose screen is green or blue all around the
subject. The colour is taken with a click in the viewer, which then shows the hint as it will be (screen_hint.py)."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QPushButton, QWidget

from . import ui
from .i18n import tr

LEAST = 0.015  # as in screen_hint.py


class ScreenPanel(QWidget):
    changed = Signal()  # another picture
    asked = Signal()  # write the hint
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.color: list[float] | None = None
        f = QFormLayout(self)
        f.setContentsMargins(0, 4, 0, 4)
        row = QHBoxLayout()
        self.swatch = QLabel()
        self.swatch.setFixedSize(22, 22)
        self.say = ui.muted("")
        row.addWidget(self.swatch)
        row.addWidget(self.say, 1)
        f.addRow(row)
        self.strength = ui.Slider(50, 300, 130, scale=100)
        self.strength.setToolTip(tr("Higher takes out darker and uneven parts of the screen; too high eats into the subject."))
        self.strength.setAccessibleName(tr("Strength"))
        f.addRow(ui.muted(tr("Strength"), wrap=False), self.strength)
        self.clean = ui.Slider(0, 20, 4)
        self.clean.setToolTip(tr("Takes out specks and holes up to this many pixels."))
        self.clean.setAccessibleName(tr("Clean up"))
        f.addRow(ui.muted(tr("Clean up"), wrap=False), self.clean)
        for w in (self.strength, self.clean):
            w.valueChanged.connect(lambda _: self.changed.emit())
        row = QHBoxLayout()
        self.make, self.cancel = QPushButton(tr("Make the hint")), QPushButton(tr("Close"))
        self.make.clicked.connect(self.asked)
        self.cancel.clicked.connect(self.closed)
        row.addWidget(self.make, 1)
        row.addWidget(self.cancel)
        f.addRow(row)
        self.start()

    def start(self):
        self.color = None
        self.swatch.setStyleSheet("border:1px dashed #808080;border-radius:3px")
        self.say.setText(tr("Click on the green or blue screen in the viewer."))
        self.make.setEnabled(False)

    def pick(self, color: list[float]):
        """The point must be of a screen: more green, or more blue, than anything else."""
        r, g, b = color
        if max(g - max(r, b), b - max(r, g)) < LEAST:
            self.say.setText(tr("That point isn't green or blue enough. Click on the screen behind the subject."))
            return
        self.color = color
        self.swatch.setStyleSheet("border:1px solid #808080;border-radius:3px;background:rgb(%d,%d,%d)" % tuple(
            round(255 * c) for c in color))
        self.say.setText(tr("White stays, black goes. Click again to take another point."))
        self.make.setEnabled(True)
        self.changed.emit()

    def options(self) -> dict:
        return dict(color=self.color, strength=self.strength.value() / 100, clean=self.clean.value())
