"""Added by ck2-gui: one device choice for training and inference."""
import torch


def pick_device() -> str:
    if torch.cuda.is_available():  # also AMD: ROCm answers as CUDA
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"
