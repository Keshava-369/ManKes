"""The Algorithms screen's two heavy jobs: look at a file that was picked, and run one algorithm.

Both run in the worker process, so Cancel stops them.
"""
from __future__ import annotations

import os
import shutil
import uuid
import zipfile

import pandas as pd

from .io import load_dataset

IMAGE_ENDINGS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff")


def _columns(df: pd.DataFrame) -> list[dict]:
    return [{"name": str(c), "number": bool(pd.api.types.is_numeric_dtype(df[c])
                                            and not pd.api.types.is_bool_dtype(df[c]))} for c in df.columns]


def _as_csv(df: pd.DataFrame, folder: str) -> str:
    path = os.path.join(folder, uuid.uuid4().hex + ".csv")
    df.to_csv(path, index=False)
    return path


def inspect(path: str, name: str, kind: str, slot: str, folder: str, progress=None) -> dict:
    """Returns the file the algorithm should read, its columns and a short description."""
    ext = os.path.splitext(name)[1].lower()
    plain = {"path": path, "name": name, "columns": [], "rows": None}
    if kind == "images":
        try:
            with zipfile.ZipFile(path) as z:
                parts = [n.replace("\\", "/").split("/") for n in z.namelist() if n.lower().endswith(IMAGE_ENDINGS)]
        except zipfile.BadZipFile:
            raise ValueError("The images must come as a .zip file with one folder for each class.") from None
        classes = {p[-2] for p in parts if len(p) > 1 and "__MACOSX" not in p}
        return {**plain, "note": f"{len(parts):,} images in {len(classes)} class folder(s)"}
    if slot == "map":
        return {**plain, "note": "grid map"}
    if kind == "transactions":
        return {**plain, "note": "basket file"}
    if ext == ".txt" and kind == "text":
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            lines = sum(1 for line in f if line.strip())
        return {**plain, "columns": [{"name": "text", "number": False}], "rows": lines, "note": f"{lines:,} lines"}
    df, info = load_dataset(path, progress)
    if not len(df) or not df.shape[1]:
        raise ValueError("The file has no data rows.")
    if progress:
        progress(0.92, "Preparing the columns")
    return {"path": _as_csv(df, folder), "name": name, "columns": _columns(df), "rows": len(df),
            "note": info.get("note") or f"{len(df):,} rows, {df.shape[1]} columns"}


def current_dataset(flow, folder: str) -> dict:
    """The dataset from the 8 steps: cleaned as far as it got, but not yet turned into numbers."""
    for stage, label in (("repair", "after AI repair"), ("filter", "after Filter")):
        if stage in flow.data:
            df = flow.data[stage]
            break
    else:
        df, label = flow.raw, "as loaded"
    if df is None:
        raise ValueError("Load a dataset on the Data screen first.")
    return {"path": _as_csv(df, folder), "name": f"{flow.info.get('name', 'dataset')} ({label})",
            "columns": _columns(df), "rows": len(df), "note": f"{len(df):,} rows, {df.shape[1]} columns"}


def run_algorithm(algorithm: str, files: dict, options: dict, out: str, progress=None,
                  device: str = "auto") -> dict:
    from algorithms.runner import run
    try:
        return run(algorithm, files, options, out, progress, device=device)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
