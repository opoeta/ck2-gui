"""Which GPU this computer has and which PyTorch build it needs. No Qt here.

Every card gets the newest PyTorch its maker supports. The engine pins 2.9.1; ck2_compat.py
makes it run on newer versions too."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from .i18n import N_
except ImportError:  # `python ck2/gpu.py` runs the self-test below
    from i18n import N_

WHL = "https://download.pytorch.org/whl"
AMD_WIN = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"

# key -> (name shown in Setup, torch version, packages, index URL, how the engine runs)
_AMD = ((N_("AMD Radeon (ROCm)"), "2.9.1",
         [f"{AMD_WIN}/{n}" for n in ("rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
                                     "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
                                     "torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
                                     "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl")],
         None, "cuda") if WIN else
        (N_("AMD Radeon (ROCm)"), "2.14.1", ["torch==2.14.1", "torchvision==0.29.1"], f"{WHL}/rocm7.14", "cuda"))
_NEW = ["torch==2.16.0", "torchvision==0.29.2"]
GPUS = {
    "nvidia": (N_("NVIDIA RTX and GTX 16 series"), "2.16.0", _NEW, f"{WHL}/cu132", "cuda"),
    # CUDA 13 dropped the GTX 900 / 1000 generations.
    "nvidia-old": (N_("NVIDIA GTX 900 and 10 series"), "2.14.1", ["torch==2.14.1", "torchvision==0.29.1"],
                   f"{WHL}/cu126", "cuda"),
    "amd": _AMD,
    "intel": (N_("Intel Arc / Core Ultra"), "2.16.0", _NEW, f"{WHL}/xpu", "xpu"),
    "apple": (N_("Apple Silicon"), "2.16.0", _NEW, None, "mps"),
    "cpu": (N_("No GPU (CPU only, very slow)"), "2.16.0", _NEW, f"{WHL}/cpu", "cpu"),
}


def choices() -> list[str]:
    return ["apple"] if MAC else [k for k in GPUS if k != "apple"]


def gpu_names() -> list[str]:
    names: list[str] = []
    if WIN:
        # Not the registry: it keeps cards that were taken out of the computer.
        import ctypes
        from ctypes import wintypes as w

        class Display(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("DeviceName", w.WCHAR * 32), ("DeviceString", w.WCHAR * 128),
                        ("StateFlags", w.DWORD), ("DeviceID", w.WCHAR * 128), ("DeviceKey", w.WCHAR * 128)]
        d, i = Display(cb=ctypes.sizeof(Display)), 0
        while ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
            names.append(d.DeviceString)
            i += 1
        names = list(dict.fromkeys(names))
    else:
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                names += subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=5).stdout.splitlines()
            except (OSError, subprocess.TimeoutExpired):
                pass
        maker = {"0x10de": "NVIDIA", "0x1002": "AMD Radeon", "0x8086": "Intel"}
        for v in Path("/sys/class/drm").glob("card[0-9]*/device/vendor"):
            names.append(maker.get(v.read_text().strip(), ""))
    return [n for n in names if n]


def pick(names: list[str]) -> str:
    """The best card in the list: NVIDIA, then AMD, then Intel's Arc. Integrated graphics
    older than Arc can't run the models."""
    text = [n.lower() for n in names]
    nv = [n for n in text if "nvidia" in n or "geforce" in n]
    if nv:
        old = re.compile(r"gtx (9|10)\d\d|quadro [pm]\d|titan (x|v)|gt 10\d\d|tesla [pmv]\d")
        return "nvidia-old" if all(old.search(n) for n in nv) else "nvidia"
    if any(re.search(r"radeon|\bamd\b", n) for n in text):
        return "amd"
    # Linux only tells the maker, so any Intel card counts there.
    if any("intel" in n and ("arc" in n or not WIN) for n in text):
        return "intel"
    return "cpu"


def detect(choice: str = "auto") -> str:
    if choice in choices():
        return choice
    if MAC:
        return "apple"
    return pick(gpu_names())


def torch_install(gpu: str) -> list[str]:
    """Arguments after `uv pip install --python <py>`."""
    from .tools import pip_from
    _, version, pkgs, index, _ = GPUS[gpu]
    if pip_from(gpu):  # by name: AMD's Windows build is a list of addresses
        return [f"torch=={version}", "torchvision", *pip_from(gpu)]
    return [*pkgs, *(["--index-url", index] if index else [])]


def torch_check(gpu: str) -> str:
    """Python code: exit 0 when this GPU's PyTorch and the compatibility fix are installed."""
    version, runs = GPUS[gpu][1], GPUS[gpu][4]
    build = {"amd": "torch.version.hip", "xpu": "torch.xpu.is_available()", "cuda": "torch.version.cuda",
             "mps": "torch.backends.mps.is_available()", "cpu": "True"}["amd" if gpu == "amd" else runs]
    return (f"import sys, torch, ck2_compat; sys.exit(0 if torch.__version__.split('+')[0] == {version!r} "
            f"and {build} else 1)")


def install_compat(python: Path):
    """Puts ck2_compat.py into the environment, so everything that runs the engine with it
    (this app, the plugins, a terminal) gets the fix. The engine's own files aren't touched."""
    site = subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    from .tools import resource_root
    shutil.copy2(resource_root() / "ck2" / "ck2_compat.py", Path(site) / "ck2_compat.py")
    (Path(site) / "ck2_compat.pth").write_text("import ck2_compat\n")
    print(f"Compatibility fix installed in {site}")


if __name__ == "__main__":
    assert pick(["Intel(R) UHD Graphics 770", "NVIDIA GeForce RTX 5070 Ti"]) == "nvidia"
    assert pick(["NVIDIA GeForce GTX 1080 Ti"]) == "nvidia-old"
    assert pick(["NVIDIA GeForce GTX 1660"]) == "nvidia"
    assert pick(["AMD Radeon RX 9070 XT", "Intel(R) UHD Graphics"]) == "amd"
    assert pick(["Intel(R) Arc(TM) B580 Graphics"]) == "intel"
    assert pick(["Microsoft Basic Display Adapter"]) == "cpu"
    print("ok", gpu_names(), detect())
