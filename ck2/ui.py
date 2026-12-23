"""The look every screen shares: colours, style sheet, icons, and the small widgets built from them."""
from __future__ import annotations

import html
import re
import tempfile
from pathlib import Path

from PySide6.QtCore import QByteArray, QEvent, QLocale, QObject, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPen, QPixmap,
    QRegion, QSyntaxHighlighter, QTextCharFormat,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QBoxLayout, QButtonGroup, QComboBox, QDoubleSpinBox, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar, QSizePolicy, QSlider, QStyle, QStyleOptionComboBox, QStyleOptionSlider,
    QStylePainter, QToolButton, QVBoxLayout, QWidget,
)

from .i18n import tr
from .icons import ICONS

# One accent. Contrast on the window colour: text 14.9:1, grey text 7.8:1, accent 6.6:1, control outlines 3.9:1.
C = dict(bg0="#0C0D0E", bg1="#16171A", bg2="#1F2124", bg3="#2A2D32", field="#0F1012", line="#2B2E33",
         line2="#6B717A", edge="#3A3E44", t1="#E9EAEC", t2="#A7ACB3", t3="#70757D", acc="#4D9FFF",
         acch="#72B4FF", accp="#3585E6", onacc="#07182B", accsoft="#1B2A3F", ok="#4CC38A", warn="#E5B454",
         err="#FF6B6B", rail="#111214", deep="#131416")
STATE_COLOR = {"ok": C["ok"], "warn": C["warn"], "err": C["err"], "run": C["acc"], "queue": C["t2"],
               "halt": C["warn"], "eye": C["acc"]}

QSS = """
QWidget { color:@t1; }
QMainWindow, QDialog, QWidget#page { background:@bg1; }
QToolTip { background:#000000; color:@t1; border:1px solid @edge; padding:3px 6px; }
QLabel#muted, QLabel#note { color:@t2; }
QLabel#note { font-size:11px; }
QLabel#head { color:@t2; font-size:11px; font-weight:600; }
QFrame#ph { background:@bg1; border:0; border-bottom:1px solid @line; }
QFrame#bar { background:@bg1; border:0; }
QFrame#sbar, QFrame#railbox { background:@rail; border:0; }
QFrame#hline { background:@line; border:0; max-height:1px; min-height:1px; }
QFrame#vline { background:@line; border:0; max-width:1px; min-width:1px; }
QFrame#deliver { background:@deep; border:0; border-top:1px solid @line; }
QFrame#alert { background:#2A1719; border:1px solid #6A2C30; border-radius:4px; }
QFrame#alert QLabel { color:#FFD9D9; }
QFrame#banner { background:#2B2412; border:0; border-bottom:1px solid #4A3D17; }
QFrame#banner QLabel { color:#F2D58A; }
QFrame#hostbanner { background:@accsoft; border:0; border-bottom:1px solid #27436A; }
QFrame#hostbanner QLabel { color:#D6E7FF; }
QFrame#drop { border:1px dashed #555A62; border-radius:6px; }
QFrame#drop QLabel { color:@t2; }

QPushButton { min-height:26px; padding:0 12px; border:1px solid @edge; background:@bg2; color:@t1;
              border-radius:4px; }
QPushButton:hover { background:@bg3; border-color:#4A4F57; }
QPushButton:pressed { background:#141518; }
QPushButton:focus { border:2px solid @acc; padding:0 11px; }
QPushButton:disabled { background:#1A1B1E; border-color:@line; color:@t3; }
QPushButton#primary { background:@acc; border-color:@acc; color:@onacc; font-weight:600; }
QPushButton#primary:hover { background:@acch; border-color:@acch; }
QPushButton#primary:pressed { background:@accp; border-color:@accp; }
QPushButton#primary:focus { border:2px solid #FFFFFF; }
QPushButton#primary:disabled { background:#22303F; border-color:#22303F; color:#7F8A96; font-weight:400; }
QPushButton#primary[big="true"] { min-height:30px; padding:0 16px; }
QPushButton#quiet { border-color:transparent; background:transparent; color:@acc; padding:0 4px;
                    min-height:22px; text-align:left; }
QPushButton#quiet:hover { background:@bg2; }
QPushButton#quiet:focus { border:2px solid @acc; padding:0 3px; }
QPushButton#quiet:disabled { color:@t3; background:transparent; }
QPushButton#logt { border:0; background:transparent; min-height:24px; padding:0 8px 0 4px; }
QPushButton#logt:hover { background:@bg2; }
QPushButton#logt:focus { border:2px solid @acc; padding:0 6px 0 2px; }

QToolButton { border:1px solid @edge; background:@bg2; color:@t1; border-radius:4px; padding:3px 8px; }
QToolButton:hover { background:@bg3; }
QToolButton:checked { background:@bg3; color:#FFFFFF; border-bottom:2px solid @acc; }
QToolButton:focus { border:2px solid @acc; }
QToolButton:disabled { color:@t3; }
QToolButton#ibtn { border:0; background:transparent; border-radius:4px; padding:0; min-width:26px;
                   max-width:26px; min-height:26px; max-height:26px; }
QToolButton#ibtn:hover, QToolButton#ibtn:checked { background:@bg3; }
QToolButton#ibtn:focus { border:2px solid @acc; }
QTabBar::tab { height:30px; border:0; border-right:1px solid @line; border-bottom:2px solid transparent; background:@bg1;
               color:@t2; padding:0 6px; }
QTabBar::tab:last { border-right:0; }
QTabBar::tab:hover { background:@bg2; color:@t1; }
QTabBar::tab:selected { background:@bg2; color:#FFFFFF; font-weight:600; border-bottom:2px solid @acc; }
QTabBar:focus { border:1px solid @acc; }
QLabel#stitle:disabled { color:@t3; }
QFrame#seg { border:1px solid @edge; border-radius:4px; background:@bg2; }
QToolButton#segb { border:0; border-right:1px solid @edge; border-radius:0; background:transparent; color:@t2;
                   min-height:24px; max-height:24px; padding:0 10px; }
QToolButton#segb[last="true"] { border-right:0; }
QToolButton#segb:hover { background:@bg3; color:@t1; }
QToolButton#segb:checked { background:@bg3; color:#FFFFFF; border-bottom:2px solid @acc; }
QToolButton#segb:focus { border:2px solid @acc; }
QToolButton#segb:disabled { color:@t3; background:transparent; }

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox { min-height:22px; border:1px solid @line2; background:@field;
    border-radius:4px; padding:0 4px 0 8px; color:@t1; selection-background-color:@accp;
    selection-color:#FFFFFF; }
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus { border:2px solid @acc;
    padding:0 3px 0 7px; }
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { border-color:@line;
    color:@t3; background:@deep; }
QComboBox::drop-down { border:0; width:18px; }
QComboBox::down-arrow { image:url(@dir/down.svg); width:12px; height:12px; }
QComboBox::down-arrow:disabled { image:url(@dir/down_off.svg); }
QComboBox QAbstractItemView { background:@bg2; border:1px solid @edge; color:@t1; outline:0;
    selection-background-color:@bg3; selection-color:#FFFFFF; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    border:0; width:16px; background:transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url(@dir/up.svg); width:10px; height:10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url(@dir/down.svg); width:10px; height:10px; }
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled { image:url(@dir/up_off.svg); }
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled { image:url(@dir/down_off.svg); }

QCheckBox, QRadioButton { spacing:8px; min-height:20px; border:1px solid transparent; border-radius:3px;
                          padding:1px 2px; }
QCheckBox:focus, QRadioButton:focus { border:1px solid @acc; }
QCheckBox:disabled, QRadioButton:disabled { color:@t3; }
QCheckBox::indicator, QRadioButton::indicator { width:12px; height:12px; border:1px solid @line2;
                                                background:@field; border-radius:3px; }
QRadioButton::indicator { border-radius:7px; }
QCheckBox::indicator:checked { background:@acc; border-color:@acc; image:url(@dir/check.svg); }
QRadioButton::indicator:checked { border-color:@acc; image:url(@dir/dot.svg); }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { border-color:@edge; background:@deep; }
QCheckBox::indicator:checked:disabled { background:#3A4654; border-color:#3A4654; image:url(@dir/check_off.svg); }
QRadioButton::indicator:checked:disabled { image:url(@dir/dot_off.svg); }

QSlider { min-height:22px; border:1px solid transparent; border-radius:3px; }
QSlider:focus { border:1px solid @acc; }
QSlider::groove:horizontal { height:4px; background:@field; border:1px solid @line2; border-radius:3px; }
QSlider::sub-page:horizontal { background:@acc; border:1px solid @acc; border-radius:3px; }
QSlider[fine="true"]::sub-page:horizontal { background:@field; border-color:@line2; }
QSlider::handle:horizontal { width:12px; height:12px; margin:-5px 0; border-radius:7px; background:#F2F3F5;
                             border:1px solid #000000; }
QSlider::groove:horizontal:disabled { border-color:@line; }
QSlider::sub-page:horizontal:disabled { background:#4A4F57; border-color:#4A4F57; }
QSlider[fine="true"]::sub-page:horizontal:disabled { background:@field; border-color:@line; }
QSlider::handle:horizontal:disabled { background:#6A6F77; }

QFrame#dest { border:1px solid @line2; border-radius:4px; background:@bg2; }
QFrame#dest[on="true"] { border-color:@acc; }

QProgressBar { min-height:4px; max-height:4px; border:1px solid @line2; border-radius:3px; background:@field; }
QProgressBar::chunk { background:@acc; border-radius:2px; }
QProgressBar[state="ok"]::chunk { background:@ok; }

QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:transparent; width:9px; margin:0; }
QScrollBar::handle:vertical { background:#555A62; border-radius:2px; min-height:28px; margin:2px; }
QScrollBar:horizontal { background:transparent; height:9px; margin:0; }
QScrollBar::handle:horizontal { background:#555A62; border-radius:2px; min-width:28px; margin:2px; }
QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; }
QScrollBar::add-page, QScrollBar::sub-page { background:transparent; }

QGroupBox { border:0; margin-top:26px; padding:4px 0 4px 0; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; subcontrol-position:top left; left:0; top:8px; color:@t2;
                   font-size:11px; }
QGroupBox[flat="true"] { margin-top:0; }
QLabel#viewer { background:@bg0; color:@t2; }
QGroupBox QWidget { font-weight:400; }
QPlainTextEdit { background:#0B0C0D; border:0; color:#C4C8CE; selection-background-color:@accp; }
QListWidget { background:@bg1; border:1px solid transparent; outline:0; }
QListWidget:focus, QGraphicsView:focus { border:1px solid @acc; }
QGraphicsView { background:@bg0; border:1px solid transparent; }
QSplitter::handle { background:@line; }
QSplitter::handle:horizontal { width:1px; }
QSplitter::handle:vertical { height:1px; }
QTabWidget::pane { border:0; }
QMenu { background:@bg2; border:1px solid @edge; }
QMenu::item:selected { background:@bg3; }
"""


def _svg(name: str, color: str) -> bytes:
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="none" stroke="%s" stroke-width="1.5"'
            ' stroke-linecap="round" stroke-linejoin="round">%s</svg>'
            % (color, ICONS[name].replace("currentColor", color))).encode()


_pix: dict[tuple, QPixmap] = {}


def pixmap(name: str, color: str = C["t2"], px: int = 16) -> QPixmap:
    key = (name, color, px)
    if key not in _pix:
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        QSvgRenderer(QByteArray(_svg(name, color))).render(p, QRectF(0, 0, px, px))
        p.end()
        _pix[key] = pm
    return _pix[key]


def icon(name: str, color: str = C["t2"], px: int = 16, on: str = "#FFFFFF") -> QIcon:
    """Sharp at 100 % to 300 % scale; grey when disabled, `on` when checked."""
    ic = QIcon()
    for size in (px, px * 2, px * 3):
        ic.addPixmap(pixmap(name, color, size), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(pixmap(name, on, size), QIcon.Mode.Normal, QIcon.State.On)
        ic.addPixmap(pixmap(name, "#4E5258", size), QIcon.Mode.Disabled, QIcon.State.Off)
        ic.addPixmap(pixmap(name, "#4E5258", size), QIcon.Mode.Disabled, QIcon.State.On)
    return ic


def mono(px: float = 0) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    f.setStyleHint(QFont.StyleHint.Monospace)
    if px:
        f.setPixelSize(int(px))
    return f


class WheelGuard(QObject):
    """The wheel scrolls the pane. It changes a slider, a list or a number only after a click or Tab went there."""

    def eventFilter(self, obj, e) -> bool:
        kind = e.type()
        if kind == QEvent.Type.Wheel:
            w = obj.parent() if isinstance(obj, QLineEdit) else obj
            if isinstance(w, (QSlider, QComboBox, QAbstractSpinBox)) and not w.hasFocus():
                e.ignore()  # Qt then offers it to the parent: the scroll area
                return True
        elif kind == QEvent.Type.Polish and isinstance(obj, (QSlider, QComboBox, QAbstractSpinBox)) \
                and obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
            obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # else the wheel itself gives the focus
        return False


def apply_theme(app: QApplication):
    app.installEventFilter(WheelGuard(app))
    app.setStyle("Fusion")
    p = QPalette()
    for role, col in (
            (QPalette.ColorRole.Window, C["bg1"]), (QPalette.ColorRole.WindowText, C["t1"]),
            (QPalette.ColorRole.Base, C["field"]), (QPalette.ColorRole.AlternateBase, C["bg2"]),
            (QPalette.ColorRole.Text, C["t1"]), (QPalette.ColorRole.Button, C["bg2"]),
            (QPalette.ColorRole.ButtonText, C["t1"]), (QPalette.ColorRole.ToolTipBase, "#000000"),
            (QPalette.ColorRole.ToolTipText, C["t1"]), (QPalette.ColorRole.Highlight, C["accp"]),
            (QPalette.ColorRole.HighlightedText, "#FFFFFF"), (QPalette.ColorRole.Link, C["acch"]),
            (QPalette.ColorRole.PlaceholderText, C["t2"])):
        p.setColor(role, QColor(col))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(C["t3"]))
    app.setPalette(p)
    d = Path(tempfile.gettempdir()) / "ck2-gui-ui"  # the style sheet takes its small pictures from files
    try:
        d.mkdir(exist_ok=True)
        for name, src, col in (("check", "check", C["onacc"]), ("check_off", "check", "#9AA3AD"),
                               ("dot", "dot", C["acc"]), ("dot_off", "dot", C["t3"]),
                               ("down", "down", C["t2"]), ("down_off", "down", C["t3"]),
                               ("up", "up", C["t2"]), ("up_off", "up", C["t3"])):
            (d / f"{name}.svg").write_bytes(_svg(src, col))
    except OSError:
        pass  # without them a checked box is still filled, only the tick is missing
    qss = QSS.replace("@dir", d.as_posix())
    for k in sorted(C, key=len, reverse=True):
        qss = qss.replace("@" + k, C[k])
    app.setStyleSheet(qss)


# ---------------------------------------------------------------- small widgets

def head(text: str) -> QLabel:
    """A pane title: small capitals."""
    lbl = QLabel(text.upper())
    lbl.setObjectName("head")
    f = lbl.font()
    f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 106)
    lbl.setFont(f)
    return lbl


def foldable(path) -> str:
    """A path as rich text that can break after each folder."""
    return re.sub(r"([\\/])", "\\1\u200b", html.escape(str(path)))


def muted(text: str = "", note: bool = False, wrap: bool = True) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("note" if note else "muted")
    lbl.setWordWrap(wrap)
    return lbl


def line(vertical: bool = False) -> QFrame:
    f = QFrame()
    f.setObjectName("vline" if vertical else "hline")
    return f


class Combo(QComboBox):
    """A list that ends its text in … when the pane is narrower than the text (Qt would just cut it).
    The whole text is then the tooltip, unless the list has one of its own."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tip = ""

    def setToolTip(self, tip: str):
        self.tip = tip
        super().setToolTip(tip)

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()  # it ends in …: a long item must not widen the pane
        return QSize(min(s.width(), 96), s.height())

    def paintEvent(self, _):
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        w = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt,
                                        QStyle.SubControl.SC_ComboBoxEditField, self).width() - 4
        full = opt.currentText or self.placeholderText()
        opt.currentText = self.fontMetrics().elidedText(full, Qt.TextElideMode.ElideRight, w)
        if not self.tip:
            super().setToolTip(full if opt.currentText != full else "")
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)


class Banner(QFrame):
    """A warning across the top of a screen: icon and text, with an optional link."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("banner")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 12, 7)
        lay.setSpacing(10)
        ic = QLabel()
        ic.setPixmap(pixmap("warn", "#F2D58A", 48))
        ic.setScaledContents(True)
        ic.setFixedSize(16, 16)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)  # the text is escaped even without a link
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                           | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.linkActivated = self.label.linkActivated
        self.setText, self.text = self.label.setText, self.label.text
        lay.addWidget(ic)
        lay.addWidget(self.label, 1)


def step(pl, title: str, open: bool = True):
    """A numbered step of a side pane: a Section added to the layout `pl`; returns its form."""
    g = Section(title, open)
    pl.addWidget(g)
    f = g.form()
    f.section = g
    return f


class Elided(QLabel):
    """One line that ends in … instead of widening its pane. The whole text is the tooltip."""

    def __init__(self, text: str = "", mode=Qt.TextElideMode.ElideRight, parent=None):
        super().__init__(parent)
        self._mode, self._full = mode, ""
        self.natural = False  # True: as wide as its text when there is room (set the size policy too)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str):
        self._full = text
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.updateGeometry()
        self.update()

    def text(self) -> str:
        return self._full

    def sizeHint(self):
        w = self.fontMetrics().horizontalAdvance(self._full) + 2 if self.natural else 40
        return QSize(w, self.fontMetrics().height() + 2)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        r = self.contentsRect()
        p.drawText(r, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter),
                   self.fontMetrics().elidedText(self._full, self._mode, r.width()))


def wrapped(text: str, fm, width: int) -> str:
    """`text` with line breaks so that no line is wider than `width`: at spaces, and anywhere in Chinese,
    Japanese and Korean."""
    lines, cur = [], ""
    for tok in re.findall(r"[\u2e80-\uffff]\s*|[^\s\u2e80-\uffff]+\s*", text):
        if cur and fm.horizontalAdvance((cur + tok).rstrip()) > width:
            lines.append(cur.rstrip())
            cur = tok
        else:
            cur += tok
    return "\n".join([*lines, cur.rstrip()])


class Wrap(QObject):
    """A check box or a link button alone in its row can't break its text: a long translation would push the
    pane's right side out of view. With this the text breaks into lines at the width the row has."""

    def __init__(self, button: QAbstractButton):
        super().__init__(button)
        self._b, self._full = button, button.text()
        sp = button.sizePolicy()
        sp.setHorizontalPolicy(QSizePolicy.Policy.Ignored)  # the row's width, whatever the text asks for
        button.setSizePolicy(sp)
        button.installEventFilter(self)

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.Type.Resize:
            b, fm = self._b, self._b.fontMetrics()
            around = b.sizeHint().width() - max(fm.horizontalAdvance(x) for x in b.text().split("\n"))
            text = wrapped(self._full, fm, b.width() - around)
            if text != b.text():
                b.setText(text)
        return False


class IconButton(QToolButton):
    """26 px button with only an icon. `tip` is also what a screen reader says."""

    def __init__(self, name: str, tip: str, checkable: bool = False, px: int = 16, parent=None):
        super().__init__(parent)
        self.setObjectName("ibtn")
        self.set_icon(name, px)
        self.setToolTip(tip)
        self.setAccessibleName(tip.split("\n")[0])
        self.setCheckable(checkable)

    def set_icon(self, name: str, px: int = 16):
        self.setIcon(icon(name, C["t2"], px))
        self.setIconSize(QSize(px, px))


class Number(QDoubleSpinBox):
    """Takes a comma or a point, whatever the language. Extra decimals show only when the value has them."""

    def __init__(self, decimals: int = 2, more: int = 0, parent=None):
        super().__init__(parent)
        self._least = decimals
        self.setDecimals(decimals + more)
        self.nudge = None  # (direction, modifiers) of one arrow click, in place of Qt's own step
        self.setKeyboardTracking(False)  # "0.5" typed over "0.95" must not pass through 0

    def _point(self, text: str) -> str:
        return text.replace("," if self.locale().decimalPoint() == "." else ".", self.locale().decimalPoint())

    def validate(self, text: str, pos: int):
        state, _, pos = super().validate(self._point(text), pos)
        return state, text, pos

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(self._point(text))

    def fixup(self, text: str) -> str:
        return super().fixup(self._point(text))

    def textFromValue(self, v: float) -> str:
        for n in range(self._least, self.decimals()):
            if abs(v - round(v, n)) < 10 ** -self.decimals() / 2:
                break
        else:
            n = self.decimals()
        loc = QLocale(self.locale())
        loc.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
        return loc.toString(float(v), "f", n)

    def stepBy(self, steps: int):
        if self.nudge:
            self.nudge(1 if steps > 0 else -1, QApplication.keyboardModifiers())
        else:
            super().stepBy(steps)


class _Track(QSlider):
    """The bar of a slider that has a title: filled from zero (from the default where zero isn't on it), with a
    mark at the default."""
    default = 0

    def paintEvent(self, e):
        super().paintEvent(e)
        opt, st = QStyleOptionSlider(), self.style()
        self.initStyleOption(opt)
        groove, handle = (st.subControlRect(QStyle.ComplexControl.CC_Slider, opt, sc, self) for sc in
                          (QStyle.SubControl.SC_SliderGroove, QStyle.SubControl.SC_SliderHandle))
        lo, hi, y = self.minimum(), self.maximum(), handle.center().y() + 1
        x = lambda v: groove.x() + handle.width() / 2 + (v - lo) / (hi - lo) * (groove.width() - handle.width())  # noqa: E731
        a, b = sorted((x(0 if lo <= 0 <= hi else self.default), x(self.value())))
        p = QPainter(self)
        p.setClipRegion(QRegion(self.rect()) - QRegion(handle, QRegion.RegionType.Ellipse))
        p.fillRect(QRectF(a, y - 2, b - a, 4), QColor(C["acc"] if self.isEnabled() else C["edge"]))
        p.fillRect(QRectF(x(self.default) - 1, y - 6, 2, 12), QColor(C["t2"] if self.isEnabled() else C["edge"]))


class Slider(QWidget):
    """The app's one slider: the bar, a field to type the value in (with arrows), and a button that puts
    the default back. value() counts in steps of 1/scale (scale 100: 95 is shown as 0.95). Arrows and wheel move
    one step, with Shift ten; with Ctrl a tenth of one, where the value has decimals. Double click: the default.
    With a title: the title, the field and the button in one line, the bar under them in the pane's whole width.
    most: what the field takes beyond the bar's ends; sub: parts of a step; digits: decimals always shown; field: one that shows the value in another unit."""
    valueChanged = Signal(float)

    def __init__(self, lo: int, hi: int, value: int, default: int | None = None, scale: float = 1,
                 suffix: str = "", parent=None, title: str = "", most: tuple[int, int] | None = None,
                 sub: int | None = None, digits: int | None = None, field: Number | None = None):
        super().__init__(parent)
        self.default, self._scale = value if default is None else default, scale
        self._sub = sub or (10 if scale > 1 else 1)  # the bar counts in these parts of a step
        self._grab = None  # while dragging: the mouse's last x and the exact place on the bar
        self._wheel = 0
        low, high = most or (lo, hi)
        self._range = low * self._sub, high * self._sub
        self._at = min(max(round(value * self._sub), self._range[0]), self._range[1])
        self.bar = _Track(Qt.Orientation.Horizontal) if title else QSlider(Qt.Orientation.Horizontal)
        self.bar.setProperty("fine", bool(title))
        self.bar.setRange(lo * self._sub, hi * self._sub)
        self.field = field or Number(len(str(scale)) - 1, len(str(self._sub)) - 1) if digits is None else Number(digits)
        self.field.setRange(low / scale, high / scale)
        self.field.setSuffix(suffix)
        self.field.nudge = self._nudge
        # as narrow as its longest value, the arrows and the frame: in a 320 px pane the bar needs the rest
        longest = max(self._show(low), self._show(high), self._show(high - (self._sub > 1) / self._sub), key=len)
        self.field.setFixedWidth(max(80 if title else 0, self.field.fontMetrics().horizontalAdvance(longest) + 36))
        for w in (self.bar, self.field):
            w.installEventFilter(self)
        self.reset = IconButton("undo", "")
        self.reset.clicked.connect(lambda: self.setValue(self.default))
        self.title = QLabel() if title else None
        if title:
            self.title.setObjectName("stitle")
        self._name = title
        self.set_default(self.default)
        self.bar.valueChanged.connect(self._set)
        self.field.valueChanged.connect(lambda v: self.setValue(v * scale))
        if title:
            lay = QGridLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setHorizontalSpacing(4)
            lay.setVerticalSpacing(0)
            lay.addWidget(self.title, 0, 0)
            lay.addWidget(self.field, 0, 1)
            lay.addWidget(self.reset, 0, 2)
            lay.addWidget(self.bar, 1, 0, 1, 3)
            lay.setColumnStretch(0, 1)
            keep = self.reset.sizePolicy()
            keep.setRetainSizeWhenHidden(True)
            self.reset.setSizePolicy(keep)
            self.setAccessibleName(title)
        else:
            lay = QHBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            lay.addWidget(self.bar, 1)
            lay.addWidget(self.field)
            lay.addWidget(self.reset)
        self.setFocusProxy(self.bar)
        self.setValue(value)

    def _show(self, v: float) -> str:
        return self.field.textFromValue(v / self._scale) + self.field.suffix()

    def text(self) -> str:
        return self._show(self.value())

    def _show_value(self):
        self.field.blockSignals(True)
        self.field.setValue(self.value() / self._scale)
        self.field.blockSignals(False)
        other = self.value() != self.default
        self.reset.setEnabled(other)
        if self.title:
            self.reset.setVisible(other)
            self.title.setText((f"<span style='color:{C['acc']}; font-size:12px'>● </span>" if other else "")
                               + html.escape(self._name))

    @property
    def dragging(self) -> bool:
        return self._grab is not None

    def _set(self, at: int):
        """at: in parts of a step; the bar stops at its end, the value goes on to the field's."""
        at = min(max(at, self._range[0]), self._range[1])
        moved, self._at = at != self._at, at
        self.bar.blockSignals(True)
        self.bar.setValue(at)
        self.bar.blockSignals(False)
        self.bar.update()
        self._show_value()  # also when the value was there already
        if moved:
            self.valueChanged.emit(self.value())

    def _nudge(self, direction: int, mods, coarse: bool = False):
        self.field.interpretText()  # what is typed but not entered yet counts
        step = 10 * self._sub if coarse or mods & Qt.KeyboardModifier.ShiftModifier else \
            1 if mods & Qt.KeyboardModifier.ControlModifier else self._sub
        self._set(self._at + direction * step)

    def _drag(self, e, start: bool = False):
        """The handle follows the mouse: at a tenth of its speed with Ctrl, from ten to ten steps with Shift."""
        opt, bar, st = QStyleOptionSlider(), self.bar, self.bar.style()
        bar.initStyleOption(opt)
        part = lambda sc: st.subControlRect(QStyle.ComplexControl.CC_Slider, opt, sc, bar)  # noqa: E731
        groove, handle = part(QStyle.SubControl.SC_SliderGroove), part(QStyle.SubControl.SC_SliderHandle)
        per_px = (bar.maximum() - bar.minimum()) / max(1, groove.width() - handle.width())
        x = e.position().x()
        if start:
            on = handle.contains(e.position().toPoint())
            at = bar.value() if on else bar.minimum() + (x - groove.x() - handle.width() / 2) * per_px
        else:
            slow = 0.1 if e.modifiers() & Qt.KeyboardModifier.ControlModifier else 1
            at = self._grab[1] + (x - self._grab[0]) * per_px * slow
        at = min(max(at, bar.minimum()), bar.maximum())
        self._grab = x, at
        step = 10 * self._sub if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else \
            1 if e.modifiers() & Qt.KeyboardModifier.ControlModifier else self._sub
        if not (start and on):
            self._set(round(at / step) * step)

    def eventFilter(self, obj, e) -> bool:
        kind, bar = e.type(), obj is self.bar
        if kind == QEvent.Type.Wheel and obj.hasFocus():
            self._wheel += e.angleDelta().y() or e.angleDelta().x()  # some systems turn it sideways with Shift
            n = int(self._wheel / 120)
            self._wheel -= n * 120
            for _ in range(abs(n)):
                self._nudge(1 if n > 0 else -1, e.modifiers())
            return True
        if kind in (QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride):
            key, typed = e.key(), not bar and self.field.lineEdit().isModified()
            up = {Qt.Key.Key_Up: 1, Qt.Key.Key_Down: -1, Qt.Key.Key_PageUp: 1, Qt.Key.Key_PageDown: -1,
                  **({Qt.Key.Key_Right: 1, Qt.Key.Key_Left: -1} if bar else {})}.get(key)
            if key == Qt.Key.Key_Z and kind == QEvent.Type.ShortcutOverride and not bar and not typed:
                e.ignore()  # the screen's undo, not the field's own
                return True
            if not up and not (bar and key == Qt.Key.Key_Delete) and not (typed and key == Qt.Key.Key_Escape):
                return False
            if kind == QEvent.Type.ShortcutOverride:
                e.accept()  # ours, not the window's shortcut
            elif up:
                self._nudge(up, e.modifiers(), key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown))
            elif bar:
                self.setValue(self.default)
            else:
                self.field.lineEdit().setText(self.text())  # Esc: not what was typed
            return True
        if bar and self.bar.isEnabled():
            if kind == QEvent.Type.MouseButtonDblClick:
                self._grab = None
                self.setValue(self.default)
                return True
            if kind == QEvent.Type.MouseButtonPress and e.button() == Qt.MouseButton.LeftButton:
                self._drag(e, start=True)
                return True
            if kind == QEvent.Type.MouseMove and self._grab:
                self._drag(e)
                return True
            if kind == QEvent.Type.MouseButtonRelease:
                self._grab = None
                return True
        return False

    def set_default(self, v: float):
        self.default = v
        if self.title:
            self.bar.default = round(v * self._sub)
        tip = tr("Restore the default ({value})", value=self._show(v))
        self.reset.setToolTip(tip)
        self.reset.setAccessibleName(tip)
        self.reset.setEnabled(self.value() != v)

    def value(self) -> float:
        """In steps: a whole number, unless Ctrl or typing went between two."""
        n, part = divmod(self._at, self._sub)
        return n + part / self._sub if part else n

    def setValue(self, v: float):
        self._set(round(v * self._sub))

    def setAccessibleName(self, name: str):
        self.bar.setAccessibleName(name)
        self.field.setAccessibleName(name)


class Seg(QFrame):
    """Segmented choice: one of a few, always visible."""
    picked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("seg")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.buttons: dict[object, QToolButton] = {}

    def add(self, key, text: str, icon_name: str = "", tip: str = "") -> QToolButton:
        b = QToolButton()
        b.setObjectName("segb")
        b.setText(text)
        b.setToolTip(tip)
        b.setCheckable(True)
        if icon_name:
            b.setIcon(icon(icon_name))
            b.setIconSize(QSize(16, 16))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for old in self.buttons.values():
            old.setProperty("last", False)
        b.setProperty("last", True)
        b.clicked.connect(lambda _=False, k=key: self.picked.emit(k))
        self.group.addButton(b)
        self.buttons[key] = b
        self._lay.addWidget(b)
        return b

    def set(self, key):
        self.buttons[key].setChecked(True)

    def current(self):
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)


class PaneHeader(QFrame):
    """32 px strip on top of a pane: title, then whatever is added."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("ph")
        self.setFixedHeight(32)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(12, 0, 6, 0)
        self.lay.setSpacing(6)
        self.title = head(title)
        self.lay.addWidget(self.title)


class _SectionHead(QAbstractButton):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setText(title)
        self.summary = ""
        self.setCheckable(True)
        self.setFixedHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self):
        return QSize(120, 30)

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect()
        if self.underMouse():
            p.fillRect(r, QColor(C["bg2"]))
        p.drawPixmap(6, 7, 16, 16, pixmap("down" if self.isChecked() else "chev", C["t2"], 48))
        f = self.font()
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(C["t1"] if self.isEnabled() else C["t3"]))
        fm = p.fontMetrics()
        p.drawText(r.adjusted(26, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.text())
        if self.summary and not self.isChecked():
            x = 26 + fm.horizontalAdvance(self.text()) + 12
            p.setFont(self.font())
            p.setPen(QColor(C["t2"]))
            p.drawText(r.adjusted(x, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       p.fontMetrics().elidedText(self.summary, Qt.TextElideMode.ElideRight, r.width() - x - 12))
        if self.hasFocus():
            p.setPen(QPen(QColor(C["acc"]), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))


class Section(QWidget):
    """Collapsible block of a side pane. Put the controls into `body` (form() gives the usual layout);
    closed, the header shows `summary` on the right."""
    toggled = Signal(bool)

    def __init__(self, title: str, open: bool = True, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.head = _SectionHead(title)
        self.head.setAccessibleName(title)
        self.body = QWidget()
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        lay.addWidget(line())
        self.head.toggled.connect(self._toggle)
        self.head.setChecked(open)
        self.body.setVisible(open)

    def _toggle(self, on: bool):
        self.body.setVisible(on)
        self.toggled.emit(on)

    def form(self) -> QFormLayout:
        f = QFormLayout(self.body)
        f.setContentsMargins(26, 2, 12, 12)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(6)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        return f

    def setTitle(self, title: str):
        self.head.setText(title)
        self.head.setAccessibleName(title)
        self.head.update()

    def title(self) -> str:
        return self.head.text()

    def set_summary(self, text: str):
        self.head.summary = text
        self.head.update()

    def is_open(self) -> bool:
        return self.head.isChecked()

    def set_open(self, on: bool):
        self.head.setChecked(on)


def after_colon(text: str) -> str:
    """"Output: Alpha" -> "Alpha", in any language's punctuation."""
    return re.split(r"\s*[:：]\s*", text)[-1]


def label(text: str, width: int = 0) -> QLabel:
    """Row label of a form: grey, without the colon of the older layout. align_labels() gives the labels
    of a pane one column; `width` is its least width."""
    lbl = QLabel(re.sub(r"\s*[:：]\s*$", "", text))
    lbl.setObjectName("muted")
    lbl.setProperty("rowlabel", True)
    lbl.setMinimumWidth(width)
    return lbl


def align_labels(pane: QWidget, most: int = 150):
    """One label column for every section of a pane, as wide as its longest label in this language.
    A label longer than `most` wraps instead of squeezing the fields."""
    labels = [w for w in pane.findChildren(QLabel) if w.property("rowlabel")]
    width = min(most, max((w.sizeHint().width() for w in labels), default=0))
    for w in labels:
        w.setWordWrap(w.sizeHint().width() > width)
        w.setFixedWidth(width)


class Row(QWidget):
    """Buttons side by side, equally wide; one under the other when their texts don't fit the pane
    (a longer language, a narrow window). equal=False: each as wide as it needs, the first takes the rest."""

    def __init__(self, *buttons: QWidget, spacing: int = 6, equal: bool = True):
        super().__init__()
        self._equal = equal
        self._lay = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(spacing)
        for i, b in enumerate(buttons):
            self._lay.addWidget(b, int(equal or i == 0), Qt.AlignmentFlag(0) if equal else Qt.AlignmentFlag.AlignLeft)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def _need(self) -> int:
        n = self._lay.count()
        widths = [self._lay.itemAt(i).widget().sizeHint().width() for i in range(n)]
        return (max(widths, default=0) * n if self._equal else sum(widths)) + self._lay.spacing() * (n - 1)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        want = (QBoxLayout.Direction.LeftToRight if self._need() <= self.width()
                else QBoxLayout.Direction.TopToBottom)
        if want != self._lay.direction():
            self._lay.setDirection(want)
            self.updateGeometry()

    def sizeHint(self) -> QSize:
        return self._lay.sizeHint()

    minimumSizeHint = sizeHint


class Bar(QProgressBar):
    """Thin bar; its text goes to `changed` so a label beside it can show it."""
    changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTextVisible(False)
        self.valueChanged.connect(lambda _: self._say())

    def _say(self):
        self.changed.emit("" if self.maximum() <= self.minimum() or self.value() <= self.minimum() else self.text())

    def setFormat(self, fmt: str):
        super().setFormat(fmt)
        self._say()

    def setRange(self, lo: int, hi: int):
        super().setRange(lo, hi)
        self._say()

    def set_state(self, state: str):
        if self.property("state") != state:
            self.setProperty("state", state)
            self.style().unpolish(self)
            self.style().polish(self)


class StatusLine(QWidget):
    """Icon and text: the state is never told by colour alone."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.icon = QLabel()
        self.icon.setFixedSize(16, 16)
        self.text = QLabel(text)
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)  # the first line beside the icon
        lay.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.text, 1)
        self.set("")

    def set(self, kind: str, text: str | None = None):
        """kind: ok, warn, err, run, eye, queue, halt or "" (no icon)."""
        self.icon.setVisible(bool(kind))
        if kind:
            self.icon.setPixmap(pixmap(kind, STATE_COLOR[kind], 48))
            self.icon.setScaledContents(True)
        if text is not None:
            self.text.setText(text)


class _LogColors(QSyntaxHighlighter):
    def __init__(self, log):
        super().__init__(log.document())
        self._log = log

    def highlightBlock(self, text: str):
        col = (C["err"] if text.startswith(("[error]", "[exit code", "Traceback")) or "Error:" in text
               else C["warn"] if text.startswith("[warn]") or text in self._log.marked
               else C["t2"] if text.startswith(("$ ", "═")) else "")
        if col:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(col))
            self.setFormat(0, len(text), fmt)


class LogPanel(QFrame):
    """The log of one screen with its header. Hidden until asked for; the bar at the bottom shows its last line."""
    closed = Signal()

    def __init__(self, log, parent=None):
        super().__init__(parent)
        self.log = log
        log.setFont(mono(11))
        self._colors = _LogColors(log)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(line())
        bar = QFrame()
        bar.setObjectName("ph")
        bar.setFixedHeight(26)
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 0, 8, 0)
        h.setSpacing(8)
        ic = QLabel()
        ic.setPixmap(pixmap("log", C["t2"], 48))
        ic.setScaledContents(True)
        ic.setFixedSize(16, 16)
        title = QLabel(tr("Log"))
        f = title.font()
        f.setWeight(QFont.Weight.DemiBold)
        title.setFont(f)
        h.addWidget(ic)
        h.addWidget(title)
        h.addStretch()
        b = IconButton("folder", tr("Open the log folder"))
        b.clicked.connect(self._open_folder)
        h.addWidget(b)
        b = IconButton("close", tr("Close the log"))
        b.clicked.connect(self.closed)
        h.addWidget(b)
        lay.addWidget(bar)
        lay.addWidget(log, 1)
        self.setFixedHeight(182)
        self.hide()

    def _open_folder(self):
        from . import tools
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(tools.log_dir())))
