"""TuNet (train a small image-to-image network from before / after frames): command lines and logs.

No Qt here: the Train tab and the command line share it. The scripts in ck2/tunet run with the
engine's venv; what they need on top of it goes to <engine>/removal/tunet_libs, so the engine's
environment (and its PyTorch) isn't changed. A run is: write_config, prepare_cmd, train_cmd."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from . import tools

# Installed with --no-deps: torch, numpy (<2), OpenCV, SciPy, Pillow and PyYAML are the engine's own.
LIBS = ("albumentations==2.0.8", "albucore==0.0.24", "stringzilla==5.3.2", "simsimd==6.5.16",
        "pydantic==2.14.4", "pydantic-core==2.50.5", "annotated-types==0.8.0", "typing-inspection==0.4.5",
        "lpips==0.1.4", "onnx==1.24.0", "ml-dtypes==0.5.4", "protobuf==7.37.1",
        "onnxruntime==1.32.0", "flatbuffers==26.12.11")
SIZE = "80 MB"
CHECKPOINT = "tunet_latest.pth"
CONFIG = "tunet.yaml"
STOP = "tunet.stop"
PREVIEW = "training_preview.jpg"  # train.py writes it: original | finished | model

STEP_RE = re.compile(r"Epoch\[(\d+)\] Step\[(\d+)\] \((\d+)/(\d+)\), L1:([\d.]+)\(Avg:([\d.]+)\)")
FRAME_RE = re.compile(r"^frame (\d+)/(\d+)")


def code_dir() -> Path:
    return tools.resource_root() / "ck2" / "tunet"


def libs_dir(engine: Path) -> Path:
    return Path(engine) / "removal" / "tunet_libs"


def _marker(engine: Path) -> Path:
    return Path(engine) / "removal" / "tunet.json"


def installed(engine: Path) -> bool:
    try:  # other versions in LIBS (an app update) mean: install again
        return json.loads(_marker(engine).read_text())["libs"] == list(LIBS)
    except (OSError, ValueError, KeyError):
        return False


def install_cmd(engine: Path) -> list[str]:
    """Starts the installation over; call mark_installed when it ended well."""
    _marker(engine).unlink(missing_ok=True)
    shutil.rmtree(libs_dir(engine), ignore_errors=True)
    from .plat import GPU
    return [tools.uv(), "pip", "install", "--python", str(tools.venv_python(Path(engine))), "--no-deps",
            "--target", str(libs_dir(engine)), *tools.pip_from(GPU), *LIBS]


def mark_installed(engine: Path):
    _marker(engine).write_text(json.dumps({"libs": list(LIBS)}))


def install(engine: Path):
    subprocess.run(install_cmd(engine), check=True)
    mark_installed(engine)


def _python(engine: Path, script: str, *args) -> tuple[list[str], dict[str, str]]:
    argv = [str(tools.venv_python(Path(engine))), str(code_dir() / script), *map(str, args)]
    return argv, {"PYTHONPATH": str(libs_dir(engine)), "PYTHONUTF8": "1", "NO_ALBUMENTATIONS_UPDATE": "1"}


def checkpoint(model_dir: Path) -> Path:
    return Path(model_dir) / CHECKPOINT


def frames_dir(path: Path, model_dir: Path, side: str) -> Path:
    """Where training reads one side from: the folder itself, or a video's extracted frames.
    side: "original" or "finished"."""
    return Path(model_dir) / f"frames_{side}" if Path(path).is_file() else Path(path)


def write_config(model_dir: Path, original: Path, finished: Path, *, resolution: int = 512,
                 size: int = 64, batch_size: int = 2, amp: bool = True, flip: bool = False,
                 affine: bool = False, gamma: bool = False, lr: float = 1e-4, loss: str = "l1",
                 lpips_weight: float = 1.0, epoch: int = 500, overlap: float = 0.25, keep: int = 4,
                 preview: int = 35) -> Path:
    """<model_dir>/tunet.yaml, on top of ck2/tunet/base/base.yaml. JSON is valid YAML."""
    model_dir = Path(model_dir).resolve()
    augs = []
    if flip:
        augs.append({"_target_": "albumentations.HorizontalFlip", "p": 0.5})
    if affine:
        augs.append({"_target_": "albumentations.Affine", "scale": [0.9, 1.1],
                     "translate_percent": [-0.1, 0.1], "rotate": [-3, 3], "shear": [-1, 1],
                     "interpolation": 2, "mask_interpolation": 2, "keep_ratio": True, "p": 0.4})
    if gamma:  # image-only in albumentations: the original changes, the finished frame doesn't
        augs.append({"_target_": "albumentations.RandomGamma", "gamma_limit": [40, 160], "p": 0.5})
    config = {
        "data": {"src_dir": str(frames_dir(Path(original).resolve(), model_dir, "original")),
                 "dst_dir": str(frames_dir(Path(finished).resolve(), model_dir, "finished")),
                 "output_dir": str(model_dir), "resolution": resolution, "overlap_factor": overlap},
        "model": {"model_size_dims": size},
        "training": {"batch_size": batch_size, "use_amp": amp, "lr": lr, "loss": loss, "lambda_lpips": lpips_weight,
                     "iterations_per_epoch": epoch},
        "saving": {"keep_last_checkpoints": keep},
        "logging": {"log_interval": 5, "preview_batch_interval": preview},
        "dataloader": {"num_workers": 2, "datasets": {"shared_augs": augs}},
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / STOP).unlink(missing_ok=True)  # left over from the last Stop
    out = model_dir / CONFIG
    out.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def read_config(model_dir: Path) -> dict:
    """The settings of the last run in this folder ({} = none)."""
    try:
        return json.loads((Path(model_dir) / CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def prepare_cmd(engine: Path, original: Path, finished: Path, model_dir: Path, resolution: int,
                batch_size: int) -> tuple[list[str], dict[str, str]]:
    """Extracts videos and checks the pairs; exit code 1 with an "[error] why" line."""
    return _python(engine, "prepare.py", "--original", Path(original).resolve(), "--finished",
                   Path(finished).resolve(), "--model", Path(model_dir).resolve(),
                   "--resolution", resolution, "--batch_size", batch_size)


def train_cmd(engine: Path, model_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Trains until stop_training; resumes when the folder has a checkpoint."""
    return _python(engine, "train.py", "--config", Path(model_dir).resolve() / CONFIG)


def stop_training(model_dir: Path):
    """train.py saves a last checkpoint and ends with code 0."""
    (Path(model_dir) / STOP).touch()


def default_output(source: Path) -> Path:
    """With the clip's other outputs. What earlier versions saved next to the clip stays there."""
    source = Path(source)
    name = source.name if source.is_dir() else source.stem
    return source.parent / f"out_{name}" / (f"{name}_tunet" + ("" if source.is_dir() else ".mov"))


def apply_cmd(engine: Path, model_dir: Path, source: Path, output: Path) -> tuple[list[str], dict[str, str]]:
    return _python(engine, "apply.py", "--checkpoint", checkpoint(Path(model_dir).resolve()),
                   "--input", Path(source).resolve(), "--output", Path(output).resolve())


def export_cmd(engine: Path, model_dir: Path, target: str) -> tuple[list[str], dict[str, str]]:
    """target "nuke": <model>/nuke/<name>.pt + .nk; "flame": <model>/flame/<name>.onnx + .json."""
    model_dir = Path(model_dir).resolve()
    ck, out, name = checkpoint(model_dir), model_dir / target, model_dir.name
    if target == "nuke":
        return _python(engine, "utils/convert_nuke.py", "--checkpoint_pth", ck,
                       "--output_pt", out / f"{name}.pt", "--generate_nk")
    if target == "flame":
        return _python(engine, "utils/convert_flame.py", "--checkpoint", ck,
                       "--output_onnx", out / f"{name}.onnx", "--output_json", out / f"{name}.json")
    raise ValueError(f"unknown export target {target}")


def parse_log(line: str) -> dict | None:
    """Progress in a line of train.py or apply.py, else None."""
    m = STEP_RE.search(line)
    if m:
        return {"epoch": int(m[1]), "step": int(m[2]), "done": int(m[3]), "total": int(m[4]),
                "loss": float(m[5]), "average": float(m[6])}
    m = FRAME_RE.match(line)
    return {"done": int(m[1]), "total": int(m[2])} if m else None
