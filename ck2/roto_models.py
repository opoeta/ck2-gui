"""Setup tab: "Roto models" – the optional environment for real roto.

The Roto tab (and the DaVinci Resolve "CorridorKey Roto" node) run in <engine>/roto-env:
SAM 3 needs transformers 5, which the engine itself can't use. MatAnyone 2 (soft edges for
hair) is optional and non-commercial, so it's only downloaded after its licence is accepted.
The Hint tab doesn't need any of this."""
from __future__ import annotations

import html
import re

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QGridLayout, QGroupBox, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QVBoxLayout)

from . import jobs, tools, ui
from .i18n import tr
from .bugreport import plugin_conf
from .plat import BACKEND
from .procs import Cmd, CommandRunner, LogView, ask
from .roto_tab import matanyone_installed, roto_env_python

SCRIPT = tools.resource_root() / "ck2" / "setup_roto_env.py"  # a plain file in the packaged app too
SAM3_URL = "https://huggingface.co/facebook/sam3"
TOKENS_URL = "https://huggingface.co/settings/tokens"
MATANYONE_LICENSE_URL = "https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE"
from .ui import C  # noqa: E402

DIM, OK, WARN = C["t2"], C["ok"], C["warn"]

def license_text() -> str:
    paragraphs = (
        tr("<b>MatAnyone 2</b> is made by S-Lab, Nanyang Technological University. Its licence is the "
           "<b>NTU S-Lab License 1.0</b>."),
        tr("You can use it for free for <b>non-commercial work only</b> (personal projects, learning, "
           "research). For commercial work, such as paid client jobs, ads or a film you sell, you need "
           "permission from S-Lab."),
        tr("This app does not include it: <b>Accept and install</b> downloads it from its authors "
           "(github.com/pq-yang/MatAnyone2, about 150 MB)."),
        f"<a href='{MATANYONE_LICENSE_URL}'>{tr('Read the full licence')}</a>")
    return "".join(f"<p>{p}</p>" for p in paragraphs)


def write_plugin_token(token: str) -> bool:
    """Put hf_token=... into the Resolve plugin's ofx.conf, if the plugin is installed."""
    conf = plugin_conf()
    if not conf.is_file():
        return False
    text = conf.read_text(errors="replace")
    line = f"hf_token={token}" if token else ""
    if re.search(r"(?m)^\s*hf_token\s*=.*$", text):
        text = re.sub(r"(?m)^\s*hf_token\s*=.*\n?", (line + "\n") if line else "", text)
    elif line:
        text = text.rstrip("\n") + "\n" + line + "\n"
    conf.write_text(text)
    return True


class RotoModelsPanel(QGroupBox):
    changed = Signal()

    def __init__(self, settings, log: LogView, parent=None):
        super().__init__(tr("Roto models (optional)"), parent)
        self.s = settings
        self.log = log
        self.runner = CommandRunner(self)
        self.runner.output.connect(self.log.feed)
        self.runner.finished.connect(self._done)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)

        desc = QLabel(tr("The <b>Roto</b> screen and the DaVinci Resolve <b>CorridorKey Roto</b> node run "
                         "in their own environment next to the engine (<code>roto-env</code>, a few GB, "
                         "made once). The Hint screen doesn't need it."))
        desc.setWordWrap(True)
        desc.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(desc)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.status)

        self.ma_cb = QCheckBox(tr("MatAnyone 2: soft edges (non-commercial)"))
        self.ma_cb.setToolTip(tr("Soft edges for hair and motion blur. Its licence allows non-commercial "
                                 "use only."))
        self.ma_cb.setChecked(bool(self.s.get("roto/want_matanyone", True, typ=bool)))
        self.ma_cb.toggled.connect(lambda v: self.s.set("roto/want_matanyone", v))
        ui.Wrap(self.ma_cb)
        lay.addWidget(self.ma_cb)

        b = QPushButton(tr("Get access to SAM 3…"))
        b.setToolTip(tr("SAM 3 is gated by Meta: request access with a free Hugging Face account, "
                        "then create a 'Read' token and paste it into Hugging Face token under Engine."))
        b.clicked.connect(lambda: (QDesktopServices.openUrl(QUrl(SAM3_URL)),
                                   QDesktopServices.openUrl(QUrl(TOKENS_URL))))
        btns = QGridLayout()  # one below the other: two don't fit side by side in the 316 px column
        btns.setSpacing(6)
        self.install_btn = QPushButton(tr("Install"))
        self.install_btn.setObjectName("primary")
        self.install_btn.clicked.connect(self.install)
        self.rm_ma_btn = QPushButton(tr("Remove MatAnyone 2"))
        self.rm_ma_btn.clicked.connect(
            lambda: self._run(["--remove-matanyone"], tr("Removing MatAnyone 2")))
        self.rm_btn = QPushButton(tr("Remove all"))
        self.rm_btn.clicked.connect(self._remove_all)
        for i, w in enumerate((self.install_btn, b, self.rm_ma_btn, self.rm_btn)):
            btns.addWidget(w, i, 0)
        lay.addLayout(btns)
        self.refresh()

    # ------------------------------------------------------------------ state

    def why_not(self) -> str | None:
        if BACKEND == "mlx":
            return tr("This needs the official engine. In Settings, set Mac engine to 'Official engine on "
                      "Apple GPU'.")
        if not jobs.venv_python(self.s.engine_dir).exists():
            return tr("Install the engine first: press Install / repair everything.")
        return None

    def refresh(self):
        eng = self.s.engine_dir
        why = self.why_not()
        have = roto_env_python(eng).exists()
        ma = matanyone_installed(eng)
        if why:
            txt = f"<span style='color:{WARN}'>{html.escape(why)}</span>"
        elif have:
            what = (tr("Installed: SAM 2.1, SAM 3 and MatAnyone 2 (non-commercial).") if ma else
                    tr("Installed: SAM 2.1 and SAM 3. MatAnyone 2 is not installed, so edges come from SAM."))
            txt = f"<span style='color:{OK}'>✓ {what}</span>"
            if not self.s.get("roto/hf_token", ""):
                txt += f"<br><span style='color:{DIM}'>{tr('SAM 3 also needs a Hugging Face token.')}</span>"
        else:
            txt = f"<span style='color:{DIM}'>{tr('Not installed.')}</span>"
        self.status.setText(txt)
        busy = self.runner.running
        self.install_btn.setEnabled(not why and not busy)
        self.install_btn.setText(tr("Update") if have else tr("Install"))
        self.rm_ma_btn.setEnabled(have and ma and not busy)
        self.rm_btn.setEnabled(have and not busy)

    def save_token(self, tok: str):
        if tok == (self.s.get("roto/hf_token", "") or ""):
            return
        self.s.set("roto/hf_token", tok)
        if write_plugin_token(tok):
            self.log.line(tr("Hugging Face token saved (also for the DaVinci Resolve plugin)."))
        else:
            self.log.line(tr("Hugging Face token saved."))
        self.refresh()

    # ------------------------------------------------------------------ actions

    def install(self):
        args = []
        if self.ma_cb.isChecked():
            if not matanyone_installed(self.s.engine_dir):
                box = QMessageBox(QMessageBox.Icon.Information, tr("{name} licence", name="MatAnyone 2"),
                                  license_text(), parent=self)
                box.setTextFormat(Qt.TextFormat.RichText)
                box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
                accept = box.addButton(tr("Accept and install"), QMessageBox.ButtonRole.AcceptRole)
                without = box.addButton(tr("Install without MatAnyone 2"), QMessageBox.ButtonRole.ActionRole)
                box.setEscapeButton(box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole))
                box.exec()
                if box.clickedButton() is without:
                    self.ma_cb.setChecked(False)
                elif box.clickedButton() is not accept:
                    return
            if self.ma_cb.isChecked():
                args = ["--matanyone", "--accept-matanyone-license"]
        self._run(args, tr("Installing the Roto models"))

    def _remove_all(self):
        if not ask(self, tr("Remove the Roto models?"),
                   tr("This deletes the Roto models and their environment (a few GB). The Hint screen keeps "
                      "working."), tr("Remove models"), tr("Cancel")):
            return
        self._run(["--uninstall"], tr("Removing the Roto models"))

    def _run(self, args: list[str], what: str):
        eng = self.s.engine_dir
        self.log.line(f"{what}…")
        env = {}
        tok = self.s.get("roto/hf_token", "") or ""
        if tok:
            env["HF_TOKEN"] = tok
        self.runner.run([Cmd([str(jobs.venv_python(eng)), str(SCRIPT), "--engine", str(eng),
                              "--uv", tools.uv(), *args], env=env)])
        self.refresh()

    def _done(self, ok: bool):
        self.log.line(tr("Roto models: done.") if ok else tr("Roto models: failed (see the log above)."))
        self.refresh()
        self.changed.emit()
