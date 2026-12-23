"""Setup tab: installs and verifies the CorridorKey 2.0 engine step by step."""
from __future__ import annotations

import html
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QProcess, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from . import gpu
from . import jobs
from . import tools
from .plat import (APPLE_GPU_WRAPPER, BACKEND, GPU, WRAPPED, IS_MAC, IS_WIN, MAC_ENGINES, MAC_UI, apple_silicon,
                   install_launcher, notify)
from .plugins_panel import PluginsPanel
from .roto_models import RotoModelsPanel
from .procs import Cmd, CommandRunner, LogView
from .settings import AppSettings

NEED_GB = {"mlx": 8, "mps": 10}  # the others: 12

STATUS_STYLE = {
    "unknown":  ("•  not checked", "#9a9a9a"),
    "missing":  ("✗  needed", "#e0a040"),
    "checking": ("…  checking", "#7fb0ff"),
    "running":  ("⟳  running", "#7fb0ff"),
    "done":     ("✓  done", "#6fcf6f"),
    "failed":   ("✗  failed", "#ff6b6b"),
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


class SetupTab(QWidget):
    engine_changed = Signal()
    roto_models_changed = Signal()
    checked = Signal()

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.s = settings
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
            Step("verify", "Verify: key 8 frames of 1080p",
                 "Checks the Apple GPU, loads the model, then keys a generated 1920×1080 "
                 "test clip at full resolution.",
                 verify_install, recheck=False),
        ]

    def _cuda_steps(self) -> list[Step]:
        """NVIDIA, AMD and Intel on Linux (any distro) and Windows. Needs no package manager:
        uv and ffmpeg are downloaded into the app's own tools folder."""
        def tools_ok():
            return bool(tools.find_tool("uv") and tools.find_tool("ffmpeg"))

        def tools_install():
            if GPU.startswith("nvidia") and not shutil.which("nvidia-smi"):
                self.log.line("[warn] nvidia-smi not found: the NVIDIA driver "
                              "doesn't look installed.")
            return [Cmd(tools.self_cmd("fetch-tools"))]

        def clone():
            eng = self.engine
            is_git = (eng / ".git").exists()
            if eng.exists() and any(eng.iterdir()) and not is_git and not (eng / "infer.py").exists():
                self.log.line(f"[error] {eng} exists and isn't a CorridorKey2.0 folder. "
                              "Pick an empty or new folder.")
                return []
            eng.parent.mkdir(parents=True, exist_ok=True)
            if is_git and shutil.which("git"):
                return [Cmd(["git", "-C", str(eng), "pull", "--ff-only"])]
            return [Cmd(tools.self_cmd("fetch-repo", jobs.REPO_URL, str(eng)))]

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
            Step("system", "Helper tools",
                 "uv (Python installer) and ffmpeg, downloaded into the app's own folder. "
                 "No admin rights or package manager needed.",
                 tools_install, check_fn=tools_ok),
            Step("engine", "Get CorridorKey 2.0",
                 "Downloads github.com/nikopueringer/CorridorKey2.0 into the engine folder.",
                 clone, check_fn=lambda: (self.engine / "infer.py").is_file()),
            Step("venv", "Python 3.12 environment",
                 "Creates engine/venv with uv (your system Python is too new for numpy<2).",
                 lambda: [Cmd([tools.uv(), "venv", "--clear", "--python", tools.python_for_venv(),
                               "venv"], cwd=self.engine)],
                 check_cmd=venv_check),
            Step("torch", f"PyTorch {gpu.GPUS[GPU][1]} – {gpu.GPUS[GPU][0]}",
                 "The newest build for your graphics card. Up to 3 GB download.",
                 lambda: [Cmd([tools.uv(), "pip", "install", "--python", str(self.py),
                               *gpu.torch_install(GPU)]),
                          Cmd(tools.self_cmd("install-compat", str(self.py)))],
                 check_cmd=torch_check),
            Step("reqs", "Python requirements",
                 "transformers, timm, opencv, utils3d … from requirements.txt.",
                 lambda: [Cmd(tools.self_cmd("fix-reqs", str(self.engine)), quiet=True),
                          Cmd([tools.uv(), "pip", "install", "--python", str(self.py), *tools.pip_from(GPU),
                               "-r", str((tools.offline_pack(GPU) or self.engine)
                                         / ("requirements.txt" if tools.offline_pack(GPU)
                                            else "requirements-ck2.txt"))], cwd=self.engine)],
                 check_cmd=reqs_check),
            Step("weights", "Model weights (~5 GB)",
                 "CorridorKey 2.0 + C-RADIO (NVIDIA), MoGe-2 (Microsoft), RVM (Google).",
                 weights_install,
                 check_fn=lambda: not jobs.missing_weights(self.engine)),
            Step("verify", "Verify GPU + model",
                 "Runs a GPU test and loads the full model once.",
                 verify_install, recheck=False),
        ]

    def _mac_steps(self) -> list[Step]:
        prec = lambda: self.s.precision  # noqa: E731

        def tools_ok():
            return apple_silicon() and all(tools.find_tool(t) for t in ("ffmpeg", "ffprobe", "uv"))

        def tools_install():
            if not apple_silicon():
                self.log.line("[error] This Mac has an Intel CPU. The MLX engine only runs "
                              "on Apple Silicon (M1 or newer), so CorridorKey 2.0 can't run here.")
                return []
            return [Cmd(tools.self_cmd("fetch-tools"))]

        def clone():
            eng = self.engine
            if eng.exists() and any(eng.iterdir()) and not (eng / "corridorkey_mlx").exists():
                self.log.line(f"[error] {eng} exists and isn't a corridorkey-v2-mlx "
                              "folder. Pick an empty or new folder.")
                return []
            eng.parent.mkdir(parents=True, exist_ok=True)
            if (eng / ".git").exists() and shutil.which("git"):
                return [Cmd(["git", "-C", str(eng), "pull", "--ff-only"])]
            return [Cmd(tools.self_cmd("fetch-repo", jobs.MLX_REPO_URL, str(eng)))]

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
            Step("system", "Helper tools",
                 "Apple Silicon check, then uv and ffmpeg in the app's own folder.",
                 tools_install, check_fn=tools_ok),
            Step("engine", "Get the CorridorKey MLX engine",
                 "Clones github.com/peterteravskis/corridorkey-v2-mlx (community "
                 "Apple Silicon port of CorridorKey 2.0).",
                 clone, check_fn=lambda: (self.engine / "corridorkey_mlx" / "cli.py").is_file()),
            Step("venv", "Python 3.12 environment",
                 "Creates engine/venv with uv (the engine requires exactly Python 3.12).",
                 lambda: [Cmd([tools.uv(), "venv", "--clear", "--python", tools.python_for_venv(),
                               "venv"], cwd=self.engine)],
                 check_cmd=venv_check),
            Step("pkgs", "Python packages",
                 "MLX, PyTorch (CPU side only), OpenCV, Hugging Face CLI.",
                 lambda: [Cmd([tools.uv(), "pip", "install", "--python", str(self.py),
                               "-e", ".[download]"], cwd=self.engine)],
                 check_cmd=pkgs_check),
            Step("weights", "Model files (selected precision)",
                 "Downloads the converted CorridorKey 2.0 model for the precision chosen "
                 "above (several GB).",
                 models_install,
                 check_fn=lambda: not jobs.mlx_missing(self.engine, prec())),
            Step("verify", "Verify: key a test frame",
                 "Makes a 1280x720 green-screen test image and keys it with the real model.",
                 verify_install, recheck=False),
        ]

    # ------------------------------------------------------------ UI

    def _build_ui(self):
        root = QVBoxLayout(self)

        paths = QGroupBox("Locations")
        form = QFormLayout(paths)
        self.engine_edit = QLineEdit(str(self.engine))
        self.engine_edit.editingFinished.connect(self._engine_edited)
        b = QPushButton("Browse…")
        b.clicked.connect(self._browse_engine)
        row = QHBoxLayout()
        row.addWidget(self.engine_edit)
        row.addWidget(b)
        form.addRow("Engine folder:", row)

        self.temp_edit = QLineEdit(str(self.s.temp_dir))
        self.temp_edit.editingFinished.connect(
            lambda: setattr(self.s, "temp_dir", self.temp_edit.text().strip()))
        b2 = QPushButton("Browse…")
        b2.clicked.connect(self._browse_temp)
        row2 = QHBoxLayout()
        row2.addWidget(self.temp_edit)
        row2.addWidget(b2)
        form.addRow("Temp cache:", row2)

        if MAC_UI:
            self.engine_combo = QComboBox()
            for key, text in MAC_ENGINES.items():
                self.engine_combo.addItem(text, key)
            self.engine_combo.setCurrentIndex(max(0, self.engine_combo.findData(BACKEND)))
            self.engine_combo.currentIndexChanged.connect(self._mac_engine_changed)
            form.addRow("Mac engine:", self.engine_combo)

        if not IS_MAC:
            self.gpu_combo = QComboBox()
            self.gpu_combo.addItem(f"Automatic ({gpu.GPUS[gpu.detect()][0]})", "auto")
            for key in gpu.choices():
                self.gpu_combo.addItem(gpu.GPUS[key][0], key)
            self.gpu_combo.setCurrentIndex(max(0, self.gpu_combo.findData(self.s.get("gpu", "auto"))))
            self.gpu_combo.currentIndexChanged.connect(self._gpu_changed)
            form.addRow("Graphics card:", self.gpu_combo)

        if BACKEND == "mlx":
            self.prec_combo = QComboBox()
            for key, text in jobs.MLX_PRECISION_TEXT.items():
                self.prec_combo.addItem(text, key)
            self.prec_combo.setCurrentIndex(self.prec_combo.findData(self.s.precision))
            self.prec_combo.currentIndexChanged.connect(self._precision_changed)
            form.addRow("Model precision:", self.prec_combo)

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setPlaceholderText(
            "Only for SAM 3, or if a model download says 401 / 403 (saved on this computer)")
        self.token_edit.setText(self.s.get("roto/hf_token", "") or "")
        form.addRow("Hugging Face token:", self.token_edit)
        self.space_label = QLabel()
        form.addRow("", self.space_label)
        root.addWidget(paths)

        box = QGroupBox("Install steps")
        grid = QGridLayout(box)
        grid.setColumnStretch(1, 1)
        box.setMaximumWidth(1100)  # the state stays near its step on wide screens
        self.rows: dict[str, tuple[QLabel, QPushButton]] = {}
        self._state: dict[str, str] = {}
        for i, st in enumerate(self.steps, 1):  # row 0: the buttons
            title = QLabel(f"<b>{i}. {html.escape(st.title)}</b><br>"
                           f"<span style='color:#9a9a9a'>{html.escape(st.desc)}</span>")
            title.setTextFormat(Qt.TextFormat.RichText)
            status = QLabel()
            status.setMinimumWidth(110)
            btn = QPushButton("Run")
            btn.setToolTip("Run this step now (even if it looks done)")
            btn.clicked.connect(lambda _=False, s=st: self.start_steps([s], force=True))
            grid.addWidget(title, i, 0, 1, 2)
            grid.addWidget(status, i, 2)
            grid.addWidget(btn, i, 3)
            self.rows[st.key] = (status, btn)
            self._set_status(st, "unknown")

        btns = QHBoxLayout()
        self.run_all_btn = QPushButton("▶  Install / repair everything")
        self.run_all_btn.setObjectName("primary")
        self.run_all_btn.clicked.connect(lambda: self.start_steps(self.steps))
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.check_btn = QPushButton("Re-check")
        self.check_btn.clicked.connect(self.check_all)
        btns.addWidget(self.run_all_btn)
        btns.addWidget(self.stop_btn)
        btns.addWidget(self.check_btn)
        btns.addStretch()
        grid.addLayout(btns, 0, 0, 1, 4)

        tools = QHBoxLayout()
        for text, fn in (("Update engine", self._update_engine),
                         ("Add to Applications" if IS_MAC else "Add to Start menu" if IS_WIN
                          else "Add to app menu",
                          self._make_desktop_entry),
                         ("Clear temp cache", self._clear_temp),
                         ("Open engine folder", lambda: self._open(self.engine))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            tools.addWidget(b)
            if text.startswith("Update engine"):
                self.update_btn = b
        tools.addStretch()
        grid.addLayout(tools, len(self.steps) + 1, 0, 1, 4)

        self.log = LogView()
        self.log.persist("setup")
        self.plugins = PluginsPanel(self.s, self.log)
        self.engine_changed.connect(lambda: self.plugins._render())
        self.roto_models = RotoModelsPanel(self.s, self.log)
        self.roto_models.changed.connect(self.roto_models_changed)
        self.engine_changed.connect(self.roto_models.refresh)
        self.token_edit.editingFinished.connect(
            lambda: self.roto_models.save_token(self.token_edit.text().strip()))
        for r in (self.plugins.runner, self.roto_models.runner):
            r.busy_changed.connect(lambda on: self.stop_btn.setEnabled(on or self.busy))
        top = QWidget()
        top_lay = QVBoxLayout(top)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.addWidget(box)
        top_lay.addWidget(self.roto_models)
        top_lay.addWidget(self.plugins)
        top_lay.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(top)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(scroll)
        split.addWidget(self.log)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([620, 300])
        root.addWidget(split, 1)

    def _set_status(self, step: Step, state: str, tip: str = ""):
        text, color = STATUS_STYLE[state]
        self._state[step.key] = state
        lbl, _ = self.rows[step.key]
        lbl.setText(text)
        lbl.setStyleSheet(f"color:{color}; font-weight:600")
        lbl.setToolTip(tip)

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
            self.space_label.setText("")
            return
        warn = free < 15
        color = "#ff6b6b" if warn else "#9a9a9a"
        self.space_label.setText(
            f"<span style='color:{color}'>Free space there: {free:.0f} GB "
            f"(full install needs about {NEED_GB.get(BACKEND, 12)} GB)</span>")

    # ------------------------------------------------------------ actions

    def _mac_engine_changed(self):
        new = self.engine_combo.currentData()
        if new == BACKEND:
            return
        self.s.set("mac_engine", new)
        self._offer_restart(
            "Switch engine",
            "The app needs to restart to switch engines. Each engine installs into its "
            "own folder, so nothing already installed is removed.\n\nRestart now?")

    def _offer_restart(self, title: str, text: str):
        if QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes:
            QProcess.startDetached(sys.executable, sys.argv)
            QApplication.quit()

    def _gpu_changed(self):
        self.s.set("gpu", self.gpu_combo.currentData())
        self._offer_restart("Switch graphics card",
                            "The app needs to restart to use the other graphics card. Then run the "
                            "PyTorch step again: each card has its own build.\n\nRestart now?")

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
        d = QFileDialog.getExistingDirectory(self, "Engine folder", str(self.engine.parent))
        if d:
            self.engine_edit.setText(d)
            self._engine_edited()

    def _browse_temp(self):
        d = QFileDialog.getExistingDirectory(self, "Temp cache folder", str(self.s.temp_dir))
        if d:
            self.temp_edit.setText(d)
            self.s.temp_dir = d

    def _open(self, p: Path):
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _update_engine(self):
        eng = self.engine
        if not (eng / "infer.py").exists() and not (eng / ".git").exists():
            QMessageBox.information(self, "Update", "The engine isn't installed yet.")
            return
        self._set_busy(True)
        self._extra_cb = lambda ok: (self._set_busy(False), self.refresh_fast())
        if (eng / ".git").exists() and shutil.which("git"):
            self.runner.run([Cmd(["git", "-C", str(eng), "pull", "--ff-only"])])
        else:  # downloaded as a zip: download the latest zip over it (keeps venv + weights)
            url = jobs.MLX_REPO_URL if BACKEND == "mlx" else jobs.REPO_URL
            self.runner.run([Cmd(tools.self_cmd("fetch-repo", url, str(eng)))])

    def _clear_temp(self):
        t = self.s.temp_dir
        if not t.exists():
            self.log.line(f"Temp cache {t} is already empty.")
            return
        size = sum(f.stat().st_size for f in t.rglob("*") if f.is_file()) / 2**30
        if QMessageBox.question(self, "Clear temp cache",
                                f"Delete everything in\n{t}\n({size:.2f} GB)?") \
                != QMessageBox.StandardButton.Yes:
            return
        shutil.rmtree(t, ignore_errors=True)
        t.mkdir(parents=True, exist_ok=True)
        self.log.line(f"Cleared {t} ({size:.2f} GB).")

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

    def start_steps(self, steps: list[Step], force=False):
        if self.runner.running or self.checker.running:
            return
        self._pending = list(steps)
        self._force = force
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
            self.log.line(f"✓ {st.title}: already done")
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
            self._finish(False)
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
            self._set_status(st, "failed", "Installed, but the check still fails")
            self.log.line(f"[error] {st.title}: the install finished but the check "
                          "still fails. See the log above.")
            self._finish(False)

    def _hint_on_failure(self, st: Step):
        hints = {
            "system": "Check your internet connection, then run again.",
            "weights": "If the error mentions 401/403, open the model page named in the "
                       "error (for example "
                       "https://huggingface.co/nvidia/C-RADIOv4-SO400M), accept the "
                       "license, paste a read token into 'Hugging Face token' and run "
                       "this step again. Finished files are kept, so it resumes.",
            "torch": "Check your internet connection and free disk space, then run again."
                     + (" On Windows, if it mentions a path that is too long, use a shorter "
                        "engine folder such as C:\\ck2\\CorridorKey2.0." if IS_WIN else ""),
            "verify": ("If it says 'missing profile files', run the model step again. "
                       "If it runs out of memory, pick FP16 or 8-bit above." if BACKEND == "mlx"
                       else "Paste the [apple-gpu] lines and the last error into the chat. "
                       "If an op is 'not implemented for MPS', PyTorch should fall back to the "
                       "CPU automatically; a crash there is what we need to see." if BACKEND == "mps"
                       else "Check that the graphics driver is up to date and that the right card is chosen "
                       "above."),
            "pkgs": "Check your internet connection and free disk space, then run again.",
        }
        if st.key in hints:
            self.log.line("hint: " + hints[st.key])

    def _finish(self, ok: bool):
        self._pending = []
        self._cur = None
        self._set_busy(False)
        self._update_space()
        msg = ("✓ All done. Switch to the Key tab." if ok
               else "✗ Stopped. Fix the problem above and press the button again.")
        self.log.line(msg)
        notify("CorridorKey 2.0 Setup", msg)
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
