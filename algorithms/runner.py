"""Run one algorithm and write everything needed to use and repeat the result."""
from __future__ import annotations

import os
import shutil
import sys
import time
import warnings

from . import REGISTRY, device as devices
from .base import Context, DataError, write_json

RUN_PY = '''"""Repeats this ManKas run:  python run.py   (needs the libraries in requirements-algorithms.txt)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from algorithms.runner import run

with open(os.path.join(HERE, "run.json"), encoding="utf-8") as f:
    cfg = json.load(f)
files = {k: os.path.join(HERE, v) for k, v in cfg["files"].items()}
result = run(cfg["algorithm"], files, cfg["options"], os.path.join(HERE, "rerun"),
             device=cfg.get("device", "auto"))
for m in result["metrics"]:
    print(f"{m['label']}: {m['value']}")
print("Files are in", os.path.join(HERE, "rerun"))
'''


def source_folder() -> str:
    """Where the .py files of this package are, also inside the built .exe."""
    bundled = os.path.join(getattr(sys, "_MEIPASS", ""), "algorithms_src", "algorithms")
    return bundled if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))


GPU_LIBRARIES = {"torch", "xgboost", "lightgbm", "catboost"}


def uses_gpu(algo) -> bool:
    return bool(GPU_LIBRARIES & set(algo.libs)) and algo.id != "deep_svdd"    # PyOD runs that one on the CPU


def _train(algo, ctx):
    try:
        algo.fn(ctx)
    except DataError:
        raise
    except MemoryError:
        raise DataError("Not enough memory. Use fewer rows or columns.") from None
    except Exception as e:  # noqa: BLE001  - a clear message instead of a crash
        raise DataError(f"{algo.name} could not run on this data: {type(e).__name__}: {e}") from e


def _clear_outputs(out: str):
    for name in os.listdir(out):
        if name != "input":
            path = os.path.join(out, name)
            shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.remove(path)


def run(algorithm: str, files: dict, options: dict | None = None, out: str | None = None, progress=None,
        device: str = "auto") -> dict:
    algo = REGISTRY.get(algorithm)
    if algo is None:
        raise DataError("Unknown algorithm.")
    missing = algo.missing()
    if missing:
        raise DataError(f"{algo.name} needs {', '.join(missing)}, which is not installed. "
                        "Install requirements-algorithms.txt and build the app again.")
    for slot in algo.files:
        if not slot.endswith("?") and not files.get(slot):
            raise DataError(f"{algo.name} needs a file for: {slot}.")
    options = dict(options or {})
    os.makedirs(os.path.join(out, "input"), exist_ok=True)
    stored = {}
    for slot, path in files.items():
        if path:
            name = f"input/{slot}{os.path.splitext(path)[1].lower()}"
            shutil.copyfile(path, os.path.join(out, name))
            stored[slot] = name
    mode = device if device in devices.MODES else "auto"

    def context(mode):
        return Context({k: os.path.join(out, v) for k, v in stored.items()}, options, out, progress,
                       algorithm=algo, device_mode=mode)

    ctx = context(mode)
    started = time.time()
    ctx.progress(0.05, f"Running {algo.name}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _train(algo, ctx)
        except DataError as e:
            if not ctx.gpu:
                raise
            # anything that fails on the GPU is tried once more on the CPU; a real data problem shows again
            name, reason = ctx.gpu, str(e.__cause__ or e).strip().splitlines()[0][:160]
            _clear_outputs(out)
            ctx = context("cpu")
            ctx.progress(0.05, "The GPU could not do this. Running it on the CPU")
            _train(algo, ctx)
            ctx.note(f"{name} could not run this, so it was run again on the CPU. The GPU said: {reason}")
    if mode == "gpu" and ctx.device_mode == "gpu" and not ctx.gpu:
        ctx.note("Ran on the CPU: no GPU that this algorithm can use was found on this computer."
                 if uses_gpu(algo) else "Ran on the CPU: this algorithm has no GPU version.")
    ctx.progress(0.95, "Saving the results")
    result = ctx.result
    result.update(algorithm=algo.name, id=algo.id, category=algo.category, input=algo.input,
                  seconds=round(time.time() - started, 2), device=ctx.gpu or "CPU")
    write_json(os.path.join(out, "report.json"), result)
    write_json(os.path.join(out, "run.json"), {"algorithm": algo.id, "options": options, "files": stored,
                                                "device": mode})
    with open(os.path.join(out, "run.py"), "w", encoding="utf-8") as f:
        f.write(RUN_PY)
    code = os.path.join(out, "algorithms")
    os.makedirs(code, exist_ok=True)
    for name in os.listdir(source_folder()):
        if name.endswith(".py"):
            shutil.copyfile(os.path.join(source_folder(), name), os.path.join(code, name))
    result["files"] = sorted(n for n in os.listdir(out) if n != "rerun" and not n.startswith("."))
    result["folder"] = out
    ctx.progress(1.0, "Done")
    return result
