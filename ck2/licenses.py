"""Licences of the models the app can use: one table, and the seal that shows them beside a method.

It says what each licence is called and what it asks for in short, not whether a use is allowed. Nothing is blocked."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSizePolicy, QStyledItemDelegate,
    QVBoxLayout, QWidget,
)

from . import removal, ui
from .i18n import N_, tr
from .tools import resource_root

NC, COND = "nc", "cond"
SEALS = {NC: (N_("Non-commercial use"), "#A78BFA", "#251D3D"), COND: (N_("Licence with conditions"), ui.C["t2"], ui.C["bg2"])}


@dataclass(frozen=True)
class License:
    name: str        # of the model
    seal: str        # a SEALS key; what is free has no entry in LICENSES
    title: str       # of the licence
    about: tuple[str, ...]  # N_ texts (HTML): what it says, in short
    url: str
    file: str = ""   # its text, in licenses/; "": the app has no copy of it
    note: str = ""   # N_ text: what to know of that copy


KITS = removal.KITS
# SAM 2.1 and TuNet are Apache 2.0: no seal.
LICENSES = {
    "propainter": License("ProPainter", NC, "S-Lab License 1.0", (KITS["propainter"]["license"],),
                          KITS["propainter"]["url"], "s-lab.txt"),
    "minimax": License("MiniMax-Remover", NC, "CC BY-NC 4.0", (KITS["minimax"]["license"],), KITS["minimax"]["url"],
                       "cc-by-nc-4.0.txt"),
    "matanyone": License(
        "MatAnyone 2", NC, "S-Lab License 1.0",
        (N_("<b>MatAnyone 2</b> is made by S-Lab, Nanyang Technological University. Its licence is the "
            "<b>NTU S-Lab License 1.0</b>."),
         N_("You can use it for free for <b>non-commercial work only</b> (personal projects, learning, "
            "research). For commercial work, such as paid client jobs, ads or a film you sell, you need "
            "permission from S-Lab.")),
        "https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE", "s-lab.txt",
        N_("Below is the copy that comes with ProPainter, which has the same licence.")),
    "videomama": License("VideoMaMa", NC, "CC BY-NC 4.0 · Stability AI Community", (KITS["videomama"]["license"],),
                         KITS["videomama"]["url"], "cc-by-nc-4.0.txt",
                         N_("Below is the text of CC BY-NC 4.0. The app has no copy of the Stability AI Community License; "
                            "the page of the model leads to it: {url}")),
    "facebook/sam3": License(
        "SAM 3", COND, "SAM License",
        (N_("<b>SAM 3</b> is made by Meta. Its licence is the <b>SAM License</b> of 19 November 2025. It has no "
            "non-commercial clause, but it forbids some uses, military ones among them."),),
        "https://huggingface.co/facebook/sam3", note=N_("The app has no copy of this licence's text. It is at {url}")),
    "engine": License(
        "CorridorKey 2", COND, "Corridor Key Licence 2.0",
        (N_("<b>CorridorKey</b> is made by Corridor Digital. Its licence is <b>CC BY-NC-SA 4.0 with additional terms</b>: "
            "you can use it in commercial projects, and what you make with it is yours. An organisation with a revenue of "
            "over US$20 million a year needs a paid seat for each person who uses it."),),
        "https://corridorkey.com", "corridorkey.txt"),
}


def _font(base: QFont) -> QFont:
    f = QFont(base)
    f.setPixelSize(11)
    f.setWeight(QFont.Weight.DemiBold)
    return f


def _size(seal: str, font: QFont) -> QSize:
    return QSize(QFontMetrics(_font(font)).horizontalAdvance(tr(SEALS[seal][0])) + 14, 18)


def _paint(p: QPainter, r: QRectF, seal: str, font: QFont):
    text, color, back = SEALS[seal]
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(color), 1))
    p.setBrush(QColor(back))
    p.drawRoundedRect(r.adjusted(.5, .5, -.5, -.5), 3, 3)
    p.setFont(_font(font))
    p.setPen(QColor("#D6CBFF" if seal == NC else ui.C["t1"]))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, tr(text))
    p.restore()


class Badge(QWidget):
    def __init__(self):
        super().__init__()
        self.seal = NC
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set(self, seal: str):
        self.seal = seal
        self.setAccessibleName(tr(SEALS[seal][0]))
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        return _size(self.seal, self.font())

    minimumSizeHint = sizeHint

    def paintEvent(self, _):
        _paint(QPainter(self), QRectF(self.rect()), self.seal, self.font())


class _Sealed(QStyledItemDelegate):
    """An item of a list of methods, with its seal at the right."""

    def paint(self, p, option, index):
        super().paint(p, option, index)
        lic = LICENSES.get(index.data(Qt.ItemDataRole.UserRole))
        if lic:
            s = _size(lic.seal, option.font)
            _paint(p, QRectF(option.rect.right() - s.width() - 5, option.rect.center().y() - s.height() / 2 + .5,
                             s.width(), s.height()), lic.seal, option.font)

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        lic = LICENSES.get(index.data(Qt.ItemDataRole.UserRole))
        return QSize(s.width() + (_size(lic.seal, option.font).width() + 18 if lic else 0), max(s.height(), 26))


def seal_items(combo):
    """The seals in the open list of a combo whose data are LICENSES keys (others have none)."""
    view = combo.view()
    view.setItemDelegate(_Sealed(view))
    for i in range(combo.count()):
        lic = LICENSES.get(combo.itemData(i))
        if lic:
            combo.setItemData(i, f"{combo.itemText(i)}, {tr(SEALS[lic.seal][0])}", Qt.ItemDataRole.AccessibleTextRole)
    view.setMinimumWidth(view.sizeHintForColumn(0) + 12)  # the pane may be narrower than name and seal


class LicenseRow(QWidget):
    """Under the chosen method: seal, name of the licence, and its text."""

    def __init__(self, parent: QWidget, key: str = ""):  # shown without a parent it would be a window for a moment
        super().__init__(parent)
        self.key = ""
        self.badge, self.title = Badge(), ui.muted(wrap=True)
        self.title.setMinimumWidth(60)
        self.link = QPushButton(tr("View licence"))
        self.link.setObjectName("quiet")
        self.link.clicked.connect(lambda: LicenseDialog(LICENSES[self.key], self).exec())
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.badge)
        top.addStretch()
        top.addWidget(self.link)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(top)
        lay.addWidget(self.title)
        self.set(key)

    def set(self, key: str | None):
        """A key that isn't in the table is free of conditions: nothing is shown."""
        self.key = key if key in LICENSES else ""
        self.setVisible(bool(self.key))
        if self.key:
            lic = LICENSES[self.key]
            self.badge.set(lic.seal)
            self.title.setText(lic.title)
            self.link.setAccessibleName(tr("{name} licence", name=lic.name))


def warn(line: ui.StatusLine, key: str | None):
    """The line beside the main button: what the result will be made with. Only for non-commercial models."""
    lic = LICENSES.get(key)
    on = lic is not None and lic.seal == NC
    line.setVisible(on)
    if on:
        line.set("warn", tr("This result uses {name}: <b>non-commercial use</b>.", name=lic.name))


class LicenseDialog(QDialog):
    """What the licence says in short, and its text from the app's own files: no internet is needed."""

    def __init__(self, lic: License, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("{name} licence", name=lic.name))
        self.resize(720, 560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(10)
        badge = Badge()
        badge.set(lic.seal)
        lay.addWidget(badge)
        for text in (*lic.about, N_("This is a summary, not legal advice. The licence's own text is what counts."), lic.note):
            if text:
                t = QLabel(tr(text, url=lic.url))
                t.setWordWrap(True)
                t.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lay.addWidget(t)
        if lic.file:
            box = QPlainTextEdit((resource_root() / "ck2" / "licenses" / lic.file).read_text(encoding="utf-8"))
            box.setReadOnly(True)
            box.setAccessibleName(lic.title)
            box.setFont(ui.mono())
            lay.addWidget(box, 1)
        else:
            lay.addStretch()
            self.resize(560, 240)
        buttons = QDialogButtonBox()
        close = buttons.addButton(tr("Close"), QDialogButtonBox.ButtonRole.RejectRole)
        close.setDefault(True)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
