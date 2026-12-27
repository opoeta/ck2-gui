"""Setup tab: installs and verifies the CorridorKey 2.0 engine step by step."""
from __future__ import annotations

import html
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QLocale, QProcess, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from . import gpu
from . import ui
from . import jobs
from . import removal
from . import tunet_jobs
from . import tools
from . import i18n
from .i18n import LANGUAGES, N_, tr
from .plat import (APPLE_GPU_WRAPPER, BACKEND, GPU, WRAPPED, IS_MAC, IS_WIN, MAC_ENGINES, MAC_UI, apple_silicon,
                   install_launcher, notify)
from .host_panel import HostPanel
from .plugins_panel import PluginsPanel
from .update_panel import UpdatePanel
from .roto_models import RotoModelsPanel, roto_env_python
from .procs import Cmd, CommandRunner, LogView, ask
from .settings import DEFAULT_TEMP, AppSettings

NEED_GB = {"mlx": 8, "mps": 12}  # the others: 12. With the optional parts, which MLX does not have
FILLS = ("propainter", "minimax")  # what Remove can install

STATUS_STYLE = {  # icon, text
    "unknown":  ("queue", N_("Not checked")),
    "missing":  ("warn", N_("Not done")),
    "checking": ("run", N_("Checking")),
    "running":  ("run", N_("Running")),
    "done":     ("ok", N_("Done")),
    "failed":   ("err", N_("Failed")),
}


@dataclass
class Step:
    key: str
    title: str
    desc: str
    install: Callable[[], list[Cmd]]
    check_fn: Callable[[], bool] | None = None
    check_cmd: Callable[[], Cmd | None] | None = None
    recheck: bool = True
    part: str = ""  # an optional part: its line in "What is installed". It may fail without stopping the rest


class SetupTab(QWidget):
    open_screen = Signal(str)
    engine_changed = Signal()
    roto_models_changed = Signal()
    checked = Signal()

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.s = settings
        self.hosted = False  # set by the window: a plugin opened it and waits for its answer
        self.can_restart = lambda: True  # the window says when another screen is working
        self.runner = CommandRunner(self)
        self.checker = CommandRunner(self)
        self._pending: list[Step] = []
        self._force = False
        self._cur: Step | None = None
        self._check_cb = None
        self._install_cb = None
        self._extra_cb = None

        self.steps = self._make_steps()
        self._build_ui()

        self.runner.output.connect(self.log.feed)
        self.runner.finished.connect(self._on_runner_finished)
        self.checker.finished.connect(self._on_check_finished)
        self.refresh_fast()

    # ------------------------------------------------------------ paths

    @property
    def engine(self) -> Path:
        return self.s.engine_dir

    @property
    def py(self) -> Path:
        return jobs.venv_python(self.engine)

    # ------------------------------------------------------------ steps

    def _make_steps(self) -> list[Step]:
        if BACKEND == "mlx":
            return self._mac_steps()
        if BACKEND == "mps":
            return self._apple_gpu_steps()
        return self._cuda_steps()

    def _apple_gpu_steps(self) -> list[Step]:
        """Official engine on the Apple GPU: the official repo,
        macOS PyTorch, and apple_gpu.py to redirect CUDA calls to MPS."""
        mac = {s.key: s for s in self._mac_steps()}
        lin = {s.key: s for s in self._cuda_steps()}
        wrap = str(APPLE_GPU_WRAPPER)

        def verify_install():
            d = self.s.temp_dir / "verify"
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
            clip = d / "greenscreen_1080p.mp4"
            env = {"PYTORCH_ENABLE_MPS_FALLBACK": "1", "TMPDIR": str(self.s.temp_dir)}
            return [
                Cmd([str(self.py), wrap, str(self.engine), "probe"], cwd=self.engine, env=env),
                Cmd([str(self.py), wrap, str(self.engine), "smoke", "--load_model"],
                    cwd=self.engine, env=env),
                Cmd(["ffmpeg", "-v", "error", "-y",
                     "-f", "lavfi", "-i", "color=c=0x00b140:s=1920x1080:d=1",
                     "-f", "lavfi", "-i", "testsrc2=s=540x810:d=1",
                     "-filter_complex", "[0][1]overlay=690:135", "-r", "24",
                     "-pix_fmt", "yuv420p", str(clip)]),
                Cmd([str(self.py), wrap, str(self.engine), "infer", "--input", str(clip),
                     "--output_dir", str(d / "out"), "--num_frames", "8",
                     "--outputs", "alpha", "checker", "--temp_dir", str(self.s.temp_dir)],
                    cwd=self.engine, env=env),
            ]

        return [
            mac["system"],
            lin["engine"],
            mac["venv"],
            lin["torch"],
            lin["reqs"],
            lin["weights"],
            Step("verify", tr("Verify: key 8 frames of 1080p"),
                 tr("Checks the Apple GPU, loads the model, then keys a generated 1920×1080 "
                    "test clip at full resolution."),
                 verify_install, recheck=False),
        ]

    def _cuda_steps(self) -> list[Step]:
        """NVIDIA, AMD and Intel on Linux (any distro) and Windows. Needs no package manager:
        uv and ffmpeg are downloaded into the app's own tools folder."""
        def tools_ok():
            return bool(tools.find_tool("uv") and tools.find_tool("ffmpeg"))

        def tools_install():
            if GPU.startswith("nvidia") and not shutil.which("nvidia-smi"):
                self.log.line("[warn] " + tr("nvidia-smi not found: the NVIDIA driver doesn't look installed."))
            return [Cmd(tools.self_cmd("fetch-tools"))]

        def clone():
            eng = self.engine
            is_git = (eng / ".git").exists()
            if eng.exists() and any(eng.iterdir()) and not is_git and not (eng / "infer.py").exists():
                self.log.line("[error] " + tr("{folder} exists and isn't a CorridorKey2.0 folder. "
                                              "Pick an empty or new folder.", folder=eng))
                return []
            eng.parent.mkdir(parents=True, exist_ok=True)
            if is_git and shutil.which("git"):
                return [Cmd(["git", "-C", str(eng), "pull", "--ff-only", jobs.REPO_URL, jobs.REPO_COMMIT])]
            return [Cmd(tools.self_cmd("fetch-repo", jobs.REPO_URL, jobs.REPO_COMMIT, str(eng)))]

        def venv_check():
            if not self.py.exists():
                return None
            return Cmd([str(self.py), "-c",
                        "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)"],
                       quiet=True)

        def torch_check():
            if not self.py.exists():
                return None
            return Cmd([str(self.py), "-c", gpu.torch_check(GPU)], quiet=True)

        def reqs_check():
            if not self.py.exists():
                return None
            return Cmd([str(self.py), "-c",
                        "import transformers, timm, safetensors, huggingface_hub, "
                        "einops, scipy, PIL, tqdm, cv2, utils3d"], quiet=True)

        def weights_install():
            env = {}
            tok = self.token_edit.text().strip()
            if tok:
                env["HF_TOKEN"] = tok
            return [Cmd([str(self.py), "scripts/download_weights.py"],
                        cwd=self.engine, env=env)]

        def verify_install():
            if WRAPPED:
                env = {"CK2_GPU_DEVICE": BACKEND}
                run = [str(self.py), str(APPLE_GPU_WRAPPER), str(self.engine)]
                return [Cmd([*run, "probe"], cwd=self.engine, env=env),
                        Cmd([*run, "smoke", "--load_model"], cwd=self.engine, env=env)]
            probe = (
                "import torch\n"
                "assert torch.cuda.is_available(), 'CUDA is not available to torch'\n"
                "p = torch.cuda.get_device_properties(0)\n"
                "print(f'torch {torch.__version__}  CUDA {torch.version.cuda}  ROCm {torch.version.hip}')\n"
                "print(f'GPU: {p.name}  VRAM: {p.total_memory/2**30:.1f} GB')\n"
                "x = torch.randn(1024, 1024, device='cuda'); print('matmul ok:', "
                "float((x @ x).abs().mean()) > 0)\n"
            )
            return [Cmd([str(self.py), "-c", probe]),
                    Cmd([str(self.py), "scripts/smoke_test_runtime.py", "--load_model"],
                        cwd=self.engine)]

        return [
            Step("system", tr("Helper tools"),
                 tr("uv (Python installer) and ffmpeg, downloaded into the app's own folder. "
                    "No admin rights or package manager needed."),
                 tools_install, check_fn=tools_ok),
            Step("engine", tr("Get CorridorKey 2.0"),
                 tr("Downloads github.com/nikopueringer/CorridorKey2.0 into the engine folder."),
                 clone, check_fn=lambda: (self.engine / "infer.py").is_file()),
            Step("venv", tr("Python 3.12 environment"),
                 tr("Creates a private Python 3.12 for the engine. It does not change the Python on your "
                    "computer."),
                 lambda: [Cmd([tools.uv(), "venv", "--clear", "--python", tools.python_for_venv(),
                               "venv"], cwd=self.engine)],
                 check_cmd=venv_check),
            Step("torch", f"PyTorch {gpu.GPUS[GPU][1]} – {tr(gpu.GPUS[GPU][0])}",
                 tr("The newest build for your GPU. Up to 3 GB download."),
                 lambda: [Cmd([tools.uv(), "pip", "install", "--python", str(self.py),
                               *gpu.torch_install(GPU)]),
                          Cmd(tools.self_cmd("install-compat", str(self.py)))],
                 check_cmd=torch_check),
            Step("reqs", tr("Python requirements"),
                 tr("transformers, timm, opencv, utils3d … from requirements.txt."),
                 lambda: [Cmd(tools.self_cmd("fix-reqs", str(self.engine)), quiet=True),
                          Cmd([tools.uv(), "pip", "install", "--python", str(self.py), *tools.pip_from(GPU),
                               "-r", str((tools.offline_pack(GPU) or self.engine)
                                         / ("requirements.txt" if tools.offline_pack(GPU)
                                            else "requirements-ck2.txt"))], cwd=self.engine)],
                 check_cmd=reqs_check),
            Step("weights", tr("Model files (about 5 GB)"),
                 tr("CorridorKey 2.0 + C-RADIO (NVIDIA), MoGe-2 (Microsoft), RVM (Google)."),
                 weights_install,
                 check_fn=lambda: not jobs.missing_weights(self.engine)),
            Step("verify", tr("Verify GPU + model"),
                 tr("Runs a GPU test and loads the full model once."),
                 verify_install, recheck=False),
        ]

    def _mac_steps(self) -> list[Step]:
        prec = lambda: self.s.precision  # noqa: E731

        def tools_ok():
            return apple_silicon() and all(tools.find_tool(t) for t in ("ffmpeg", "ffprobe", "uv"))

        def tools_install():
            if not apple_silicon():
                self.log.line("[error] " + tr("This Mac has an Intel CPU. The MLX engine only runs on Apple "
                                              "Silicon (M1 or newer), so CorridorKey 2.0 can't run here."))
                return []
            return [Cmd(tools.self_cmd("fetch-tools"))]

        def clone():
            eng = self.engine
            if eng.exists() and any(eng.iterdir()) and not (eng / "corridorkey_mlx").exists():
                self.log.line("[error] " + tr("{folder} exists and isn't a corridorkey-v2-mlx folder. "
                                              "Pick an empty or new folder.", folder=eng))
                return []
            eng.parent.mkdir(parents=True, exist_ok=True)
            if (eng / ".git").exists() and shutil.which("git"):
                return [Cmd(["git", "-C", str(eng), "pull", "--ff-only", jobs.MLX_REPO_URL, jobs.MLX_REPO_COMMIT])]
            return [Cmd(tools.self_cmd("fetch-repo", jobs.MLX_REPO_URL, jobs.MLX_REPO_COMMIT, str(eng)))]

        def venv_check():
            if not self.py.exists():
                return None
            return Cmd([str(self.py), "-c",
                        "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)"],
                       quiet=True)

        def pkgs_check():
            if not self.py.exists():
                return None
            return Cmd([str(self.py), "-c",
                        "import mlx.core, torch, cv2, safetensors, huggingface_hub, "
                        "corridorkey_mlx"], cwd=self.engine, quiet=True)

        def models_install():
            env = {}
            tok = self.token_edit.text().strip()
            if tok:
                env["HF_TOKEN"] = tok
            hf = self.py.parent / "hf"
            return [Cmd([str(hf), "download", jobs.MLX_HF_REPO[prec()], "--local-dir",
                         str(jobs.mlx_model_root(self.engine, prec()))], env=env)]

        def verify_install():
            d = self.s.temp_dir / "verify"
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
            still = d / "greenscreen.png"
            common = ["--input", str(still),
                      "--model-root", str(jobs.mlx_model_root(self.engine, prec())),
                      "--precision", prec(), "--height", "768", "--width", "1280",
                      "--hann-chunk", "1", "--hann-stride", "1", "--image-sequence"]
            return [
                Cmd(["ffmpeg", "-v", "error", "-y",
                     "-f", "lavfi", "-i", "color=c=0x00b140:s=1280x720",
                     "-f", "lavfi", "-i", "testsrc2=s=360x540",
                     "-filter_complex", "[0][1]overlay=460:90", "-frames:v", "1", str(still)]),
                Cmd([str(self.py), "-m", "corridorkey_mlx", "--check", *common],
                    cwd=self.engine),
                Cmd([str(self.py), "-m", "corridorkey_mlx", *common,
                     "--output-dir", str(d / "out"), "--outputs", "alpha", "checker",
                     "--compile"], cwd=self.engine),
            ]

        return [
            Step("system", tr("Helper tools"),
                 tr("Apple Silicon check, then uv and ffmpeg in the app's own folder."),
                 tools_install, check_fn=tools_ok),
            Step("engine", tr("Get the CorridorKey MLX engine"),
                 tr("Clones github.com/peterteravskis/corridorkey-v2-mlx (community "
                    "Apple Silicon port of CorridorKey 2.0)."),
                 clone, check_fn=lambda: (self.engine / "corridorkey_mlx" / "cli.py").is_file()),
            Step("venv", tr("Python 3.12 environment"),
                 tr("Creates engine/venv with uv (the engine requires exactly Python 3.12)."),
                 lambda: [Cmd([tools.uv(), "venv", "--clear", "--python", tools.python_for_venv(),
                               "venv"], cwd=self.engine)],
                 check_cmd=venv_check),
            Step("pkgs", tr("Python packages"),
                 tr("MLX, PyTorch (CPU side only), OpenCV, Hugging Face CLI."),
                 lambda: [Cmd([tools.uv(), "pip", "install", "--python", str(self.py),
                               "-e", ".[download]"], cwd=self.engine)],
                 check_cmd=pkgs_check),
            Step("weights", tr("Model files (selected precision)"),
                 tr("Downloads the converted CorridorKey 2.0 model for the precision chosen in Model "
                    "precision (several GB)."),
                 models_install,
                 check_fn=lambda: not jobs.mlx_missing(self.engine, prec())),
            Step("verify", tr("Verify: key a test frame"),
                 tr("Makes a 1280x720 green-screen test image and keys it with the real model."),
                 verify_install, recheck=False),
        ]

    # ------------------------------------------------------------ UI

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        cols = QHBoxLayout()
        cols.setSpacing(0)
        root.addLayout(cols, 1)
        self._cols: list[QWidget] = []
        self._sides: list[QWidget] = []  # what waits until the engine is there
        self._first = True  # the engine was never installed: nothing else matters yet

        def column(title: str) -> QVBoxLayout:
            col = QWidget()
            cl = QVBoxLayout(col)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(0)
            head = ui.PaneHeader(title)
            head.lay.setContentsMargins(16, 0, 16, 0)
            cl.addWidget(head)
            w = QWidget()
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # texts wrap at the column's width
            lay = QVBoxLayout(w)
            lay.setContentsMargins(16, 12, 16, 16)
            lay.setSpacing(8)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(w)
            cl.addWidget(scroll, 1)
            if self._cols:
                self._sides.append(ui.line(vertical=True))
                cols.addWidget(self._sides[-1])
                self._sides.append(col)
            cols.addWidget(col, 0 if self._cols else 1)
            self._cols.append(col)
            return lay

        def field(edit: QLineEdit, name: str, fn) -> QHBoxLayout:
            b = QPushButton(tr("Browse…"))
            b.setAccessibleName(name)
            b.clicked.connect(fn)
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(edit, 1)
            row.addWidget(b)
            return row

        # ---------------- column 1: the engine and its install steps
        c1 = column(tr("Settings"))
        c1.addWidget(ui.head(tr("Language")))
        self.lang_combo = ui.Combo()
        self.lang_combo.setAccessibleName(tr("Language"))
        system = i18n.match(QLocale.system().name())
        self.lang_combo.addItem(tr("Follow the system ({language})", language=LANGUAGES[system]), "auto")
        for code, name in LANGUAGES.items():
            self.lang_combo.addItem(name, code)
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(self.s.get("language", "auto"))))
        self.lang_combo.currentIndexChanged.connect(self._language_changed)
        c1.addWidget(self.lang_combo)
        self.lang_note = ui.StatusLine()
        self.lang_note.text.setObjectName("note")
        self.restart_btn = QPushButton(tr("Restart now"))
        self.restart_btn.clicked.connect(self._restart)
        self.lang_row = QWidget()
        lr = QHBoxLayout(self.lang_row)
        lr.setContentsMargins(0, 0, 0, 0)
        lr.setSpacing(8)
        lr.addWidget(self.lang_note, 1)
        lr.addWidget(self.restart_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.lang_row.hide()
        c1.addWidget(self.lang_row)
        self._lang_tick = QTimer(self, interval=1000)  # a job may start or end while the note shows
        self._lang_tick.timeout.connect(self._language_note)
        self.updates_box = QWidget()
        ub = QVBoxLayout(self.updates_box)
        ub.setContentsMargins(0, 12, 0, 0)
        ub.setSpacing(6)
        ub.addWidget(ui.head(tr("Updates")))
        self.updates = UpdatePanel(self.s, lambda: self.can_restart())
        ub.addWidget(self.updates)
        c1.addWidget(self.updates_box)
        c1.addSpacing(12)
        c1.addWidget(ui.head(tr("Engine")))
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.engine_edit = QLineEdit(str(self.engine))
        self.engine_edit.editingFinished.connect(self._engine_edited)
        self.engine_edit.setAccessibleName(tr("Engine folder"))
        form.addRow(ui.label(tr("Engine folder:")),
                    field(self.engine_edit, tr("Choose engine folder"), self._browse_engine))

        self.temp_edit = QLineEdit(str(self.s.temp_dir))
        self.temp_edit.editingFinished.connect(
            lambda: self._set_temp(self.temp_edit.text().strip()))
        self.temp_edit.setAccessibleName(tr("Temp cache"))
        form.addRow(ui.label(tr("Temp cache:")),
                    field(self.temp_edit, tr("Choose temp cache folder"), self._browse_temp))

        if MAC_UI:
            self.engine_combo = ui.Combo()
            for key, text in MAC_ENGINES.items():
                self.engine_combo.addItem(tr(text), key)
            self.engine_combo.setCurrentIndex(max(0, self.engine_combo.findData(BACKEND)))
            self.engine_combo.currentIndexChanged.connect(self._mac_engine_changed)
            form.addRow(ui.label(tr("Mac engine:")), self.engine_combo)

        if not IS_MAC:
            self.gpu_combo = ui.Combo()
            self.gpu_combo.setAccessibleName(tr("GPU:").rstrip(":："))
            self.gpu_combo.addItem(tr("Automatic ({gpu})", gpu=tr(gpu.GPUS[gpu.detect()][0])), "auto")
            for key in gpu.choices():
                self.gpu_combo.addItem(tr(gpu.GPUS[key][0]), key)
            self.gpu_combo.setCurrentIndex(max(0, self.gpu_combo.findData(self.s.get("gpu", "auto"))))
            self.gpu_combo.currentIndexChanged.connect(self._gpu_changed)
            form.addRow(ui.label(tr("GPU:")), self.gpu_combo)

        if BACKEND == "mlx":
            self.prec_combo = ui.Combo()
            for key, text in jobs.MLX_PRECISION_TEXT.items():
                self.prec_combo.addItem(tr(text), key)
            self.prec_combo.setCurrentIndex(self.prec_combo.findData(self.s.precision))
            self.prec_combo.currentIndexChanged.connect(self._precision_changed)
            form.addRow(ui.label(tr("Model precision:")), self.prec_combo)

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setText(self.s.get("roto/hf_token", "") or "")
        self.token_edit.setAccessibleName(tr("Hugging Face token"))
        self.token_edit.setToolTip(tr("Needed only for SAM 3, or if a model download is refused (error 401 or "
                                      "403). Saved on this computer."))
        form.addRow(ui.label(tr("Hugging Face token (optional):")), self.token_edit)
        c1.addLayout(form)
        self.space_label = ui.StatusLine()
        self.space_label.text.setObjectName("note")
        c1.addWidget(self.space_label)

        c1.addSpacing(12)
        self.have_head = ui.head(tr("What is installed"))
        c1.addWidget(self.have_head)
        self.first_note = QLabel(tr("The engine is missing. This is the only step: a download of about 12 GB."))
        self.first_note.setWordWrap(True)
        c1.addWidget(self.first_note)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.run_all_btn = QPushButton(tr("Install / repair everything"))
        self.run_all_btn.setIcon(ui.icon("play", ui.C["onacc"], on=ui.C["onacc"]))
        self.run_all_btn.setObjectName("primary")
        self.run_all_btn.clicked.connect(self.install_all)
        self.stop_btn = QPushButton(tr("Stop"))
        self.stop_btn.setIcon(ui.icon("stop", ui.C["t1"]))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.check_btn = QPushButton(tr("Check again"))
        self.check_btn.clicked.connect(self.check_all)
        btns.addWidget(self.run_all_btn)
        btns.addWidget(self.stop_btn)
        btns.addWidget(self.check_btn)
        btns.addStretch()
        c1.addLayout(btns)
        self.progress = ui.Bar()  # busy or not: the steps tell how far it is
        self.progress.setRange(0, 1)
        self.progress.setAccessibleName(tr("Progress"))
        c1.addWidget(self.progress)

        self.have = QWidget()
        have = QGridLayout(self.have)  # every part of the app in one list; the engine's steps are details of its first line
        have.setContentsMargins(0, 0, 0, 0)
        have.setColumnStretch(0, 1)
        have.setHorizontalSpacing(10)
        self.parts: dict[str, ui.StatusLine] = {}
        for i, (key, text) in enumerate((("engine", tr("Engine")), ("mask", tr("Mask: soft edges and SAM 3")),
                                         ("remove", tr("Remove: fills made by AI")), ("train", tr("Train")))):
            have.addWidget(QLabel(text), i, 0)
            self.parts[key] = ui.StatusLine()
            self.parts[key].setMinimumWidth(170)
            have.addWidget(self.parts[key], i, 1, Qt.AlignmentFlag.AlignVCenter)
            if key in ("remove", "train"):  # can be installed on their own screens too
                b = QPushButton(tr("Go to the screen"))
                b.setAccessibleName(f"{tr('Go to the screen')}: {text}")
                b.clicked.connect(lambda _=False, key=key: self.open_screen.emit(key))
                have.addWidget(b, i, 2)
        c1.addWidget(self.have)
        c1.addSpacing(8)
        self.details = ui.Section(tr("Details of the engine"), False)  # opens by itself when a step needs attention
        c1.addWidget(self.details)
        grid = QGridLayout(self.details.body)
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        self.rows: dict[str, tuple[ui.StatusLine, QPushButton]] = {}
        self._state: dict[str, str] = {}
        for i, st in enumerate(self.steps):
            num = ui.muted(str(i + 1), wrap=False)
            num.setFont(ui.mono())
            title = QLabel(f"<b>{html.escape(st.title)}</b><br>"
                           f"<span style='color:{ui.C['t2']}'>{html.escape(st.desc)}</span>")
            title.setTextFormat(Qt.TextFormat.RichText)
            title.setWordWrap(True)
            status = ui.StatusLine()
            status.setFixedWidth(118)
            btn = QPushButton(tr("Run"))
            btn.setAccessibleName(tr("Run step {i}: {title}", i=i + 1, title=st.title))
            btn.setToolTip(tr("Run this step now (even if it looks done)"))
            btn.clicked.connect(lambda _=False, s=st: self.start_steps([s], force=True))
            if i:
                grid.addWidget(ui.line(), i * 2 - 1, 0, 1, 4)
            grid.addWidget(num, i * 2, 0)
            grid.addWidget(title, i * 2, 1)
            grid.addWidget(status, i * 2, 2, Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(btn, i * 2, 3, Qt.AlignmentFlag.AlignVCenter)
            self.rows[st.key] = (status, btn)
            self._set_status(st, "unknown")
        c1.addStretch()

        # ---------------- column 2: plugins; column 3: optional models and tools
        self.log = LogView()
        self.log.persist("setup")
        self.plugins = PluginsPanel(self.s, self.log)
        self.engine_changed.connect(lambda: self.plugins._render())
        self.roto_models = RotoModelsPanel(self.s, self.log)
        self.roto_models.changed.connect(self.roto_models_changed)
        self.roto_models.changed.connect(self._show_parts)
        self.engine_changed.connect(self.roto_models.refresh)
        self.token_edit.editingFinished.connect(
            lambda: self.roto_models.save_token(self.token_edit.text().strip()))
        for r in (self.plugins.runner, self.roto_models.runner):
            r.busy_changed.connect(lambda on: self.stop_btn.setEnabled(on or self.busy))
        hosts = HostPanel(self.log)
        c2 = column(tr("Plugins"))
        c3 = column(self.roto_models.title())
        for panel in (hosts, self.plugins, self.roto_models):  # a header above already says it
            panel.setTitle("")
            panel.setFlat(True)
        c2.addWidget(ui.head(tr("Plugins that open CorridorKey")))
        c2.addWidget(ui.muted(tr("Small scripts in the other program: they send a clip to this window and bring "
                                 "the result back."), note=True))
        c2.addWidget(hosts)
        c2.addSpacing(12)
        c2.addWidget(ui.head(tr("Built-in plugin (effect)")))
        c2.addWidget(ui.muted(tr("An effect that keys inside the other program, without opening this window."),
                              note=True))
        c2.addWidget(self.plugins)
        c2.addStretch()
        c3.addWidget(self.roto_models)
        c3.addSpacing(12)
        c3.addWidget(ui.head(tr("Tools")))
        for text, fn in ((tr("Update engine"), self._update_engine),
                         (tr("Add to Applications") if IS_MAC else tr("Add to Start menu") if IS_WIN
                          else tr("Add to app menu"), self._make_desktop_entry),
                         (tr("Clear temp cache"), self._clear_temp),
                         (tr("Open engine folder"), lambda: self._open(self.engine))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            c3.addWidget(b)
            if fn == self._update_engine:
                self.update_btn = b
        c3.addStretch()
        self.log_panel = ui.LogPanel(self.log)
        root.addWidget(self.log_panel)
        self._widths()
        self._show_parts()

    def _show_parts(self):
        eng, states = self.engine, set(self._state.values())
        have = {"mask": roto_env_python(eng).exists(), "remove": any(removal.installed(eng, k) for k in FILLS),
                "train": tunet_jobs.installed(eng)}
        for key, on in have.items():
            if self._cur and self._cur.part == key:
                continue  # being installed: its line says so
            self.parts[key].set("ok" if on else "", tr("Installed") if on else tr("Not installed (optional)"))
        bad = next((x for x in ("failed", "missing", "running", "checking") if x in states), "")
        icon, text = STATUS_STYLE[bad] if bad else ("ok", N_("Installed")) if jobs.venv_python(eng).exists() else STATUS_STYLE["missing"]
        self.parts["engine"].set(icon, tr(text))
        self._first = not jobs.venv_python(eng).exists() or self._first and bool(bad)
        for w in (*self._sides, self.have, self.have_head, self.check_btn):
            w.setVisible(not self._first)
        self.details.setVisible(not self._first or "failed" in states)
        self.first_note.setVisible(self._first)
        self.run_all_btn.setText(tr("Install now") if self._first else tr("Install / repair everything"))

    def showEvent(self, e):
        super().showEvent(e)
        self._show_parts()

    def _widths(self):
        """Below 1400 px the two side columns are narrower, like the panes of the other screens."""
        for c in self._cols[1:]:
            c.setFixedWidth(316 if self.width() + 82 < 1400 else 380)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._widths()

    def _set_status(self, step: Step, state: str, tip: str = ""):
        icon, label = STATUS_STYLE[state]
        if step.part:
            self.parts[step.part].set(icon, tr("Installed") if state == "done" else tr(label))
            return
        self._state[step.key] = state
        lbl, _ = self.rows[step.key]
        lbl.set(icon, tr(label))
        lbl.setToolTip(tip)
        if state == "failed":
            self.details.set_open(True)
        if len(self._state) == len(self.steps):
            self._show_parts()

    @property
    def needed(self) -> str:
        """The first step whose check failed, for the status bar."""
        return next((f"{i}. {st.title}" for i, st in enumerate(self.steps, 1)
                     if self._state.get(st.key) in ("missing", "failed")), "")

    def _set_busy(self, busy: bool):
        self.run_all_btn.setEnabled(not busy)
        self.check_btn.setEnabled(not busy)
        self.update_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        self.engine_edit.setEnabled(not busy)
        for _, btn in self.rows.values():
            btn.setEnabled(not busy)

    def _update_space(self):
        p = self.engine
        while not p.exists() and p != p.parent:
            p = p.parent
        try:
            free = shutil.disk_usage(p).free / 2**30
        except OSError:
            self.space_label.set("", "")
            return
        need = NEED_GB.get(BACKEND, 12)
        warn = free < need + 3
        values = dict(free=f"{free:.0f}", need=need)
        self.space_label.set("warn" if warn else "", (
            tr("Low disk space: {free} GB free. A full install needs about {need} GB.", **values)
            if warn else tr("Free disk space: {free} GB. A full install needs about {need} GB.", **values)))

    # ------------------------------------------------------------ actions

    def _mac_engine_changed(self):
        new = self.engine_combo.currentData()
        if new == BACKEND:
            return
        self.s.set("mac_engine", new)
        self._offer_restart(
            tr("Switch engine"),
            tr("The app needs to restart to switch engines. Each engine installs into its "
               "own folder, so nothing already installed is removed."))

    def _language_changed(self):
        self.s.set("language", self.lang_combo.currentData())
        self._language_note()

    def _language_note(self):
        """The language changes when the app starts: say so, and offer the restart only when nothing is working."""
        chosen = i18n.pick(self.lang_combo.currentData(), QLocale.system().name())
        changed, free = chosen != i18n.current, self.can_restart()
        self.lang_row.setVisible(changed)
        self._lang_tick.start() if changed else self._lang_tick.stop()
        if changed:
            self.restart_btn.setVisible(not self.hosted)
            self.lang_note.set("warn", tr("This window was opened by another program. The change takes effect the next "
                                          "time CorridorKey opens.") if self.hosted else tr("The language changes when the app restarts.") if free else
                               tr("The language changes when the app restarts. Wait for the work in "
                                  "progress to end, or stop it, then restart."))
            self.restart_btn.setEnabled(free)

    def _restart(self):
        if self.can_restart():  # never in the middle of a key
            cmd = tools.gui_cmd(*sys.argv[1:])
            QProcess.startDetached(cmd[0], cmd[1:])
            QApplication.quit()

    def _offer_restart(self, title: str, text: str):
        if self.hosted:  # a new window would not be the one the plugin waits for
            QMessageBox.information(self, title, tr("This window was opened by another program. The change takes effect "
                                                    "the next time CorridorKey opens."))
        elif not self.can_restart():
            QMessageBox.information(self, title, text + "\n\n" + tr("Restart the app when the work in "
                                                                    "progress has ended."))
        elif ask(self, title, text, tr("Restart now"), tr("Later")):
            self._restart()

    def _gpu_changed(self):
        self.s.set("gpu", self.gpu_combo.currentData())
        self._offer_restart(tr("Switch GPU"),
                            tr("The app needs to restart to use the other GPU. Then run the "
                               "PyTorch step again: each GPU has its own build."))

    def _precision_changed(self):
        self.s.precision = self.prec_combo.currentData()
        self.refresh_fast()
        self.engine_changed.emit()

    def _engine_edited(self):
        txt = self.engine_edit.text().strip()
        if txt and Path(txt).expanduser() != self.engine:
            self.s.engine_dir = txt
            self.refresh_fast()
            self.engine_changed.emit()

    def _browse_engine(self):
        d = QFileDialog.getExistingDirectory(self, tr("Engine folder"), str(self.engine.parent))
        if d:
            self.engine_edit.setText(d)
            self._engine_edited()

    def _browse_temp(self):
        d = QFileDialog.getExistingDirectory(self, tr("Temp cache folder"), str(self.s.temp_dir))
        if d:
            self._set_temp(d)

    def _set_temp(self, d: str):
        self.s.temp_dir = d or str(DEFAULT_TEMP)
        self.temp_edit.setText(str(self.s.temp_dir))  # with the app's own folder at its end

    def _open(self, p: Path):
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _update_engine(self):
        eng = self.engine
        if not (eng / "infer.py").exists() and not (eng / ".git").exists():
            QMessageBox.information(self, tr("Update engine"), tr("The engine isn't installed yet."))
            return
        self._set_busy(True)
        self._extra_cb = lambda ok: (self._set_busy(False), self.refresh_fast())
        url, commit = ((jobs.MLX_REPO_URL, jobs.MLX_REPO_COMMIT) if BACKEND == "mlx"
                       else (jobs.REPO_URL, jobs.REPO_COMMIT))
        if (eng / ".git").exists() and shutil.which("git"):
            self.runner.run([Cmd(["git", "-C", str(eng), "pull", "--ff-only", url, commit])])
        else:  # downloaded as a zip: put the tested version over it (keeps venv + weights)
            self.runner.run([Cmd(tools.self_cmd("fetch-repo", url, commit, str(eng)))])

    def _clear_temp(self):
        t = self.s.temp_dir
        if not self.can_restart():
            QMessageBox.information(self, tr("Clear the temp cache?"), tr(
                "Something is still working, and it keeps its files there. Wait for it to end, or stop it first."))
            return
        if not t.exists():
            self.log.line(tr("The temp cache {folder} is already empty.", folder=t))
            return
        size = sum(f.stat().st_size for f in t.rglob("*") if f.is_file()) / 2**30
        if not ask(self, tr("Clear the temp cache?"),
                   tr("This deletes all files in {folder} ({size} GB).", folder=t, size=f"{size:.2f}") + "\n\n"
                   + tr("Don't do it while a plugin in another program is keying."),
                   tr("Clear cache"), tr("Cancel")):
            return
        shutil.rmtree(t, ignore_errors=True)
        t.mkdir(parents=True, exist_ok=True)
        self.log.line(tr("Temp cache cleared: {folder} ({size} GB).", folder=t, size=f"{size:.2f}"))

    def _make_desktop_entry(self):
        try:
            self.log.line(install_launcher())
        except OSError as e:
            self.log.line(f"[error] {e}")

    # ------------------------------------------------------------ checks

    def refresh_fast(self):
        """Instant checks only (no subprocesses)."""
        self.roto_models.refresh()
        self._update_space()
        for st in self.steps:
            if st.check_fn:
                self._set_status(st, "done" if st.check_fn() else "missing")
            elif st.check_cmd and st.check_cmd() is None:
                self._set_status(st, "missing")
            elif st.key == "verify" and self.s.get("verified", "") == self._verify_id():
                self._set_status(st, "done")

    def _verify_id(self) -> str:
        return f"{self.engine}|{GPU}|{gpu.GPUS[GPU][1]}"

    def check_all(self):
        """Run every check (including the slower Python imports)."""
        if self.busy:
            return
        self._pending = [st for st in self.steps if st.check_fn or st.check_cmd]
        self._set_busy(True)

        def nxt():
            if not self._pending:
                self._set_busy(False)
                self.checked.emit()
                return
            st = self._pending.pop(0)
            self._set_status(st, "checking")
            self._check(st, lambda ok, st=st: (
                self._set_status(st, "done" if ok else "missing"), nxt()))
        nxt()

    def _check(self, step: Step, cb):
        if step.check_fn:
            cb(step.check_fn())
            return
        cmd = step.check_cmd() if step.check_cmd else None
        if cmd is None:
            cb(False)
            return
        self._check_cb = cb
        self.checker.run([cmd])

    def _on_check_finished(self, ok):
        cb, self._check_cb = self._check_cb, None
        if cb:
            cb(ok)

    # ------------------------------------------------------------ run steps

    def _optional_steps(self) -> list[Step] | None:
        """Train and Remove's fills, for "Install / repair everything". The fills only when their licences are accepted
        here. None: the user gave up."""
        if BACKEND == "mlx":  # they need the official engine
            return []

        def step(kit: str, title: str, part: str, there) -> Step:
            return Step(kit, title, "", lambda: [Cmd(tools.self_cmd("fetch-extra", kit, str(self.engine)))],
                        check_fn=there, part=part)
        train = step("tunet", tr("Train"), "train", lambda: tunet_jobs.installed(self.engine))
        new = [k for k in FILLS if not removal.installed(self.engine, k)]
        if new:
            kits = [removal.KITS[k] for k in new]
            box = QMessageBox(QMessageBox.Icon.Information, tr("Remove: fills made by AI"), "".join(
                [f"<p>{tr('These optional parts come from their authors. <b>Accept</b> installs them too.')}</p>",
                 *(f"<p>{tr(k['license'])} ({k['size']})<br><a href='{k['url']}'>{tr('Read the full licence')}</a></p>"
                   for k in kits)]), parent=self)
            box.setTextFormat(Qt.TextFormat.RichText)
            box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            accept = box.addButton(tr("Accept"), QMessageBox.ButtonRole.AcceptRole)
            without = box.addButton(tr("Install without them"), QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is without:
                new = []
            elif box.clickedButton() is not accept:
                return None
        return [train, *(step(k, removal.KITS[k]["name"], "remove", lambda k=k: removal.installed(self.engine, k))
                         for k in new)]

    def install_all(self):
        if self.runner.running or self.checker.running:
            return
        extra = self._optional_steps()
        if extra is not None:
            self.start_steps([*self.steps, *extra])

    def start_steps(self, steps: list[Step], force=False):
        if self.runner.running or self.checker.running:
            return
        self._pending = list(steps)
        self._force = force
        self._left_out: list[str] = []
        self._set_busy(True)
        self.log.line("─" * 60)
        self._next_step()

    def _next_step(self):
        if not self._pending:
            self._finish(True)
            return
        st = self._pending.pop(0)
        self._cur = st
        if self._force or (not st.check_fn and not st.check_cmd):
            self._install(st)
            return
        self._set_status(st, "checking")
        self._check(st, lambda ok: self._after_check(st, ok))

    def _after_check(self, st: Step, ok: bool):
        if ok:
            self._set_status(st, "done")
            self.log.line("✓ " + tr("{step}: already done", step=st.title))
            self._next_step()
        else:
            self._install(st)

    def _install(self, st: Step):
        self._set_status(st, "running")
        self.log.line(f"▶ {st.title}")
        cmds = st.install()
        if not cmds:
            self._set_status(st, "failed")
            self._finish(False)
            return
        self._install_cb = lambda ok: self._after_install(st, ok)
        self.runner.run(cmds)

    def _on_runner_finished(self, ok):
        cb, self._install_cb = self._install_cb, None
        if cb:
            cb(ok)
            return
        extra, self._extra_cb = self._extra_cb, None
        if extra:
            extra(ok)

    def _after_install(self, st: Step, ok: bool):
        if not ok:
            self._set_status(st, "failed")
            self._hint_on_failure(st)
            self._failed(st)
            return
        if not st.recheck or (not st.check_fn and not st.check_cmd):
            self._set_status(st, "done")
            if st.key == "verify":
                self.s.set("verified", self._verify_id())
            self._next_step()
            return
        self._check(st, lambda ok2: self._after_recheck(st, ok2))

    def _after_recheck(self, st: Step, ok: bool):
        if ok:
            self._set_status(st, "done")
            self._next_step()
        else:
            self._set_status(st, "failed", tr("Installed, but the check still fails"))
            self.log.line("[error] " + tr("{step}: the install finished but the check still fails. See the "
                                          "log above.", step=st.title))
            self._failed(st)

    def _failed(self, st: Step):
        if not st.part:
            self._finish(False)
            return
        self._left_out.append(st.title)
        self._next_step()

    def _hint_on_failure(self, st: Step):
        hints = {
            "system": tr("Check your internet connection, then run again."),
            "weights": tr("If the error mentions 401/403, open the model page named in the error (for "
                          "example https://huggingface.co/nvidia/C-RADIOv4-SO400M), accept the licence, "
                          "paste a read token into 'Hugging Face token' and run this step again. Finished "
                          "files are kept, so it resumes."),
            "torch": tr("Check your internet connection and free disk space, then run again."),
            "pkgs": tr("Check your internet connection and free disk space, then run again."),
        }
        if st.key == "torch" and IS_WIN:
            hints["torch"] += " " + tr("On Windows, if it mentions a path that is too long, use a shorter "
                                       "engine folder such as C:\\ck2\\CorridorKey2.0.")
        if BACKEND == "mlx":
            hints["verify"] = tr("If it says 'missing profile files', run the model step again. If it runs "
                                 "out of memory, choose FP16 or 8-bit in Model precision.")
        elif BACKEND == "mps":
            hints["verify"] = tr("Press Report a bug (top right) and include the lines that start with "
                                 "[apple-gpu] and the last error.")
        else:
            hints["verify"] = tr("Check that the graphics driver is up to date and that the right GPU is "
                                 "selected in the GPU list.")
        if st.key in hints:
            self.log.line(tr("Tip: {tip}", tip=hints[st.key]))

    def _finish(self, ok: bool):
        self._pending = []
        self._cur = None
        self._set_busy(False)
        self._update_space()
        msg = ("✗ " + tr("The engine is ready, but this wasn't installed: {names}. Press Install / repair everything to try "
                         "again.", names=", ".join(self._left_out)) if ok and self._left_out else
               "✓ " + tr("All done. Switch to the Key screen.") if ok else
               "✗ " + tr("Stopped. Fix the problem shown above, then press Install / repair everything again."))
        self.log.line(msg)
        notify(tr("CorridorKey 2.0 install"), msg)
        QApplication.alert(self.window())
        self.engine_changed.emit()

    def stop(self):
        self._pending = []
        self.runner.stop()
        self.checker.stop()
        self.plugins.stop()
        self.roto_models.runner.stop()

    @property
    def busy(self) -> bool:
        return (self.runner.running or self.checker.running or self.plugins.busy
                or self.roto_models.runner.running)
