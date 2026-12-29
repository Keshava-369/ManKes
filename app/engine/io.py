"""Reading table datasets (text, Excel, ODS, JSON, XML, Parquet, Feather, SQLite, gzip/zip) up to 1 GB."""
from __future__ import annotations

import csv
import gzip
import os
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..common import MAX_BYTES

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "#na", "missing"}
Progress = Optional[Callable[[float, str], None]]


class DatasetTooLarge(Exception):
    pass


def normalize_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace in text cells and turn placeholder tokens ('N/A', '?', ...) into NaN."""
    for c in df.columns:
        s = df[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            s = s.astype(object)
            stripped = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            low = stripped.map(lambda v: v.lower() if isinstance(v, str) else v)
            df[c] = stripped.mask(low.isin(MISSING_TOKENS))
    return df


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=["int64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    return df


def _sniff_sep(path: str, enc: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tsv":
        return "\t"
    with open(path, "r", encoding=enc, errors="replace") as f:
        head = f.read(65536)
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _estimate_rows(path: str, size: int) -> int:
    with open(path, "rb") as f:
        chunk = f.read(2_000_000)
    lines = max(1, chunk.count(b"\n"))
    return max(1, int(size / (len(chunk) / lines)))


TEXT_EXT = (".csv", ".tsv", ".txt")
TABLE_EXT = TEXT_EXT + (".xlsx", ".xlsm", ".xls", ".ods", ".json", ".jsonl", ".xml", ".parquet", ".feather",
                        ".db", ".sqlite", ".sqlite3", ".gz", ".zip")


def sniff_text(path: str) -> tuple[str, str]:
    """(encoding, separator) of a text file."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            f.read(1_000_000)
        enc = "utf-8-sig"
    except UnicodeDecodeError:
        enc = "latin-1"
    return enc, _sniff_sep(path, enc)


def read_tables(path: str, raw: bool = False) -> dict[str, pd.DataFrame]:
    """Every table in a non-text file: one per Excel/ODS sheet or SQLite table.
    raw=True keeps spreadsheet cells exactly as stored (no guessing that '00123' is a number)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls", ".ods"):
        engine = {".xls": "xlrd", ".ods": "odf"}.get(ext, "openpyxl")
        keep = {"dtype": object, "keep_default_na": False, "na_values": []} if raw else {}
        sheets = pd.read_excel(path, sheet_name=None, engine=engine, **keep)
        return {k: v for k, v in sheets.items() if v.shape[1]} or sheets
    if ext in (".json", ".jsonl"):
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            first = f.read(4096).lstrip()[:1]
        if first != "[":
            try:
                return {"data": pd.read_json(path, lines=True)}
            except ValueError:
                pass
        return {"data": pd.read_json(path)}
    if ext == ".xml":
        return {"data": pd.read_xml(path)}
    if ext == ".parquet":
        return {"data": pd.read_parquet(path)}
    if ext == ".feather":
        return {"data": pd.read_feather(path)}
    if ext in (".db", ".sqlite", ".sqlite3"):
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as con:
            names = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            out = {n: pd.read_sql_query('SELECT * FROM "%s"' % n.replace('"', '""'), con) for n in names}
        if not out:
            raise ValueError("The database has no tables.")
        return out
    raise ValueError(f"Unsupported file type '{ext}'. Use " + ", ".join(e[1:] for e in TABLE_EXT) + ".")


def _unpack(path: str) -> str:
    """Open a .gz or single-table .zip next to itself and return the file inside."""
    ext = os.path.splitext(path)[1].lower()
    folder = tempfile.mkdtemp(prefix="dps-unpack-")
    if ext == ".gz":
        inner = os.path.splitext(os.path.basename(path))[0]
        if os.path.splitext(inner)[1].lower() not in TABLE_EXT[:-2]:
            inner += ".csv"
        with gzip.open(path, "rb") as src:
            return _copy_limited(src, os.path.join(folder, inner))
    with zipfile.ZipFile(path) as z:
        inside = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX")
                  and os.path.splitext(i.filename)[1].lower() in TABLE_EXT[:-2]]
        if not inside:
            raise ValueError("The zip holds no table file. For images, audio or video use the media screen.")
        pick = max(inside, key=lambda i: i.file_size)
        with z.open(pick) as src:
            return _copy_limited(src, os.path.join(folder, os.path.basename(pick.filename)))


def _copy_limited(src, target: str) -> str:
    total = 0
    with open(target, "wb") as out:
        while chunk := src.read(1 << 20):
            total += len(chunk)
            if total > MAX_BYTES:
                raise DatasetTooLarge("The unpacked file is over the 1 GB limit.")
            out.write(chunk)
    return target


def load_dataset(path: str, progress: Progress = None) -> tuple[pd.DataFrame, dict]:
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise DatasetTooLarge(f"File is {size / 1e9:.2f} GB; the limit is 1 GB.")
    ext = os.path.splitext(path)[1].lower()
    info = {"path": path, "size_mb": round(size / 1e6, 2), "format": ext.lstrip(".")}
    unpacked = None
    if ext in (".gz", ".zip"):
        path = unpacked = _unpack(path)
        ext = os.path.splitext(path)[1].lower()
        size = os.path.getsize(path)
    big = size > 200_000_000
    if progress:
        progress(0.02, "Reading file")

    if ext in TEXT_EXT:
        enc, sep = sniff_text(path)
        est = _estimate_rows(path, size)
        parts, n = [], 0
        for chunk in pd.read_csv(path, sep=sep, encoding=enc, chunksize=200_000, low_memory=False):
            chunk = normalize_missing(chunk)
            if big:
                chunk = _downcast(chunk)
            parts.append(chunk)
            n += len(chunk)
            if progress:
                progress(min(0.9, 0.05 + 0.85 * n / est), f"Read {n:,} rows")
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        info.update(encoding=enc, separator=sep)
    else:
        tables = read_tables(path)
        sheet, df = next(iter(tables.items()))
        if len(tables) > 1:
            info["note"] = (f"This file has {len(tables)} tables; the first one ('{sheet}') is used. "
                            "The file converter can write each of them out.")
        df = normalize_missing(df)
    if unpacked:
        shutil.rmtree(os.path.dirname(unpacked), ignore_errors=True)

    # Unique, string column names
    cols, seen = [], {}
    for c in df.columns:
        c = str(c).strip() or "column"
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    df.columns = cols
    df = df.reset_index(drop=True)
    info.update(rows=len(df), cols=df.shape[1])
    if progress:
        progress(1.0, "Loaded")
    return df, info
