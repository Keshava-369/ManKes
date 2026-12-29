"""Which processor training runs on: an NVIDIA, AMD, Intel or Apple GPU when a library here can
use it, otherwise the CPU.

Nothing heavy is imported at module level and every probe is guarded, so a missing library, a broken
driver or a computer without a GPU only ever means "use the CPU".
"""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys

MODES = ("auto", "gpu", "cpu")
GPU_ROWS = 20_000            # below this, boosted trees are as fast on the CPU, so Auto stays there


def load(name: str):
    """The module, or None. A broken install raises OSError or RuntimeError, not only ImportError."""
    if name in sys.modules:
        return sys.modules[name]
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _lines(command: list) -> list[str]:
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=8,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [x.strip() for x in out.stdout.splitlines() if x.strip()] if out.returncode == 0 else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


_hardware: list | None = None


def hardware() -> list[str]:
    """Names of the graphics cards the operating system reports, usable or not."""
    global _hardware
    if _hardware is None:
        names = _lines(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) if shutil.which("nvidia-smi") else []
        names = [n if n.upper().startswith("NVIDIA") else "NVIDIA " + n for n in names]
        if sys.platform.startswith("win"):
            others = _lines(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                             "(Get-CimInstance Win32_VideoController).Name"])
        elif sys.platform == "darwin":
            others = [x.split(":", 1)[1].strip() for x in _lines(["system_profiler", "SPDisplaysDataType"])
                      if x.startswith("Chipset Model:")]
        else:
            others = [x.split(": ", 1)[1] for x in _lines(["lspci"])
                      if ("VGA compatible" in x or "3D controller" in x) and ": " in x]
        for n in others:
            virtual = any(w in n for w in ("Basic", "Virtual", "Remote", "Mirror"))
            if not virtual and not (names and "nvidia" in n.lower()):
                names.append(n)
        _hardware = names
    return _hardware


def nvidia() -> str | None:
    return next((n for n in hardware() if "nvidia" in n.lower()), None)


def torch_gpu(torch) -> dict | None:
    """The GPU PyTorch can use: {"backend", "name", "device"}. NVIDIA, AMD ROCm, Apple, then DirectML."""
    try:
        if torch.cuda.is_available():
            rocm = bool(getattr(torch.version, "hip", None))
            name = torch.cuda.get_device_name(0)
            if not rocm and not name.upper().startswith("NVIDIA"):
                name = "NVIDIA " + name
            return {"backend": "ROCm" if rocm else "CUDA", "name": name, "device": "cuda"}
    except Exception:  # noqa: BLE001
        pass
    try:
        if torch.backends.mps.is_available():
            return {"backend": "MPS", "name": "Apple GPU", "device": "mps"}
    except Exception:  # noqa: BLE001
        pass
    dml = load("torch_directml")                      # AMD, Intel and other cards on Windows
    try:
        if dml is not None and dml.is_available():
            return {"backend": "DirectML", "name": dml.device_name(0), "device": dml.device()}
    except Exception:  # noqa: BLE001
        pass
    return None


def label(gpu: dict) -> str:
    return f"{gpu['name']} ({gpu['backend']})"


def boost_options(library: str, mode: str, rows: int) -> tuple[dict, str | None]:
    """Extra options that put XGBoost, LightGBM or CatBoost on a GPU, and the GPU's name."""
    if mode == "cpu" or (mode == "auto" and rows < GPU_ROWS):
        return {}, None
    if library == "xgboost" and nvidia():
        return {"device": "cuda"}, f"{nvidia()} (CUDA)"
    if library == "catboost" and nvidia():
        return {"task_type": "GPU", "devices": "0"}, f"{nvidia()} (CUDA)"
    if library == "lightgbm" and sys.platform != "darwin":      # its standard package uses OpenCL
        cards = hardware()
        strong = [c for c in cards if any(w in c.lower() for w in ("nvidia", "amd", "radeon"))]
        use = strong or (cards if mode == "gpu" else [])
        if use:
            return {"device_type": "gpu"}, f"{use[0]} (OpenCL)"
    return {}, None


def detect() -> dict:
    """What the app shows: the usable GPU, the cards present, and what is missing."""
    cards = hardware()
    torch = load("torch")
    gpu = torch_gpu(torch) if torch is not None else None
    boosted = bool(nvidia()) and any(load(m) is not None for m in ("xgboost", "catboost"))
    if gpu:
        name, note = label(gpu), ""
    elif boosted:
        name, note = f"{nvidia()} (CUDA)", "Used by XGBoost and CatBoost. Deep learning needs PyTorch with CUDA."
    else:
        name = None
        if not cards:
            note = "No graphics card was found, so training uses the CPU."
        elif torch is None:
            note = f"Found {cards[0]}, but PyTorch is not installed, so deep learning cannot use it."
        else:
            note = f"Found {cards[0]}, but the installed libraries cannot use it, so training uses the CPU."
    return {"gpu": name, "cards": cards, "note": note}


def main(argv: list):
    text = json.dumps(detect())
    if argv:
        with open(argv[0], "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
