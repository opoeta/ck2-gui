"""The guided tour: order, keys, and that nothing behind it answers."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from ck2.tour import Stop, Tour


def main():
    a = QApplication.instance() or QApplication([])
    w = QWidget()
    w.resize(900, 600)
    b = QPushButton("x", w)
    b.setGeometry(850, 560, 40, 30)  # a corner: the card must still fit
    fired, entered, over = [], [], []
    QShortcut(QKeySequence("Ctrl+Return"), w).activated.connect(lambda: fired.append(1))
    b.clicked.connect(lambda: fired.append(2))
    w.show()
    t = Tour(w, [Stop("A", "a " * 60, lambda: b), Stop("B", "b", lambda: None, lambda: entered.append(1)), Stop("C", "c", lambda: b)])
    t.done.connect(lambda: over.append(1))
    a.processEvents()
    assert t.rect().contains(t.card.geometry()) and not t.card.geometry().intersects(t._hole())
    w.resize(700, 500)
    b.move(10, 10)
    a.processEvents()
    assert t.rect() == w.rect() and not t.card.geometry().intersects(t._hole())
    QTest.keyClick(t.next, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert not fired and t.at == 1 and entered == [1]  # moved on; the window's shortcut stayed quiet
    QTest.keyClick(t.next, Qt.Key.Key_Left)
    assert t.at == 0
    QTest.keyClick(t.next, Qt.Key.Key_Left)
    assert t.at == 0
    for _ in range(4):
        t.focusNextPrevChild(True)
        assert t.focusWidget() in (t.skip, t.back, t.next)
    QTest.mouseClick(t, Qt.MouseButton.LeftButton, pos=b.geometry().center())
    assert not fired
    t.go(2)
    assert t.skip.isHidden() and not over
    t.next.click()
    assert over == [1]
    a.processEvents()
    t = Tour(w, [Stop("A", "a", lambda: b)])
    QTest.keyClick(t.next, Qt.Key.Key_Escape)
    assert t.isHidden()
    print("ok")


main()
