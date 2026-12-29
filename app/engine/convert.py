"""File formats: write results as CSV, TSV, Excel, JSON or Parquet, and convert any table file."""
from __future__ import annotations

import json
import os
import re
import sys

import pandas as pd

from ..common import available_formats
from .io import TEXT_EXT, read_tables, sniff_text

EXCEL_ROWS = 1_048_575      # data rows per sheet (one row is the header)
EXCEL_COLS = 16_384
DEFAULT_FORMATS = ("csv", "tsv", "xlsx")
_NUMBER = re.compile(r"^-?(0|[1-9]\d*)(\.\d+)?$")


def clean_formats(formats) -> list[str]:
    chosen = [f for f in available_formats() if f in (formats or DEFAULT_FORMATS)]
    return chosen or ["csv"]


def _sheet_name(name: str, used: set) -> str:
    base = re.sub(r"[\[\]:*?/\\]", "_", name)[:28] or "data"
    out, i = base, 2
    while out.lower() in used:
        out, i = f"{base}_{i}", i + 1
    used.add(out.lower())
    return out


def write_excel(frames: dict[str, pd.DataFrame], path: str) -> list[str]:
    """One sheet per table; very long tables continue on further sheets. Text is never run as a formula."""
    import xlsxwriter

    notes, used = [], set()
    book = xlsxwriter.Workbook(path, {"constant_memory": True, "strings_to_formulas": False,
                                      "strings_to_urls": False, "nan_inf_to_errors": True,
                                      "default_date_format": "yyyy-mm-dd hh:mm:ss",
                                      "remove_timezone": True})
    bold = book.add_format({"bold": True})
    try:
        for name, df in frames.items():
            if df.shape[1] > EXCEL_COLS:
                notes.append(f"'{name}' has {df.shape[1]:,} columns; Excel stops at {EXCEL_COLS:,}, so it was not "
                             "written to Excel. Use the CSV file.")
                continue
            parts = max(1, -(-len(df) // EXCEL_ROWS))
            if parts > 1:
                notes.append(f"'{name}' is too long for one Excel sheet, so it continues over {parts} sheets.")
            for p in range(parts):
                sheet = book.add_worksheet(_sheet_name(name if parts == 1 else f"{name}_{p + 1}", used))
                sheet.write_row(0, 0, [str(c) for c in df.columns], bold)
                block = df.iloc[p * EXCEL_ROWS:(p + 1) * EXCEL_ROWS]
                for r, row in enumerate(block.itertuples(index=False, name=None), start=1):
                    for c, v in enumerate(row):
                        if v is None or (not isinstance(v, (list, dict, tuple)) and pd.isna(v)):
                            continue
                        if isinstance(v, str):
                            sheet.write_string(r, c, v[:32767])
                        elif hasattr(v, "item"):
                            sheet.write(r, c, v.item())
                        elif isinstance(v, (list, dict, tuple)):
                            sheet.write_string(r, c, str(v)[:32767])
                        else:
                            sheet.write(r, c, v)
        if not book.worksheets():
            book.add_worksheet("data")
    finally:
        book.close()
    return notes


def write_table(df: pd.DataFrame, folder: str, stem: str, formats) -> tuple[list[str], list[str]]:
    """Write one table in every chosen format. Returns (file names, notes)."""
    os.makedirs(folder, exist_ok=True)
    files, notes = [], []
    for f in formats:
        name = f"{stem}.{f}"
        path = os.path.join(folder, name)
        if f == "csv":
            df.to_csv(path, index=False)
        elif f == "tsv":
            df.to_csv(path, index=False, sep="\t")
        elif f == "xlsx":
            notes += write_excel({stem: df}, path)
        elif f == "json":
            df.to_json(path, orient="records", date_format="iso", force_ascii=False)
        elif f == "parquet":
            sys.audit("mankas.write", path)      # tells the worker's undo journal (see app/worker.py)
            df.to_parquet(path, index=False)
        files.append(name)
    return files, notes


def _typed_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Text files hold only text. Turn a column into numbers when that cannot change any value:
    no leading zeros (postcodes, phone numbers) and at most 15 digits (Excel's precision)."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        filled = s[s != ""]
        if len(filled) and filled.map(lambda v: bool(_NUMBER.match(v)) and len(v.lstrip("-").replace(".", "")) <= 15).all():
            out[c] = pd.to_numeric(s.where(s != ""))
    return out


def convert_file(path: str, name: str, out_folder: str, formats, progress=None) -> dict:
    """Change the file type only: no cleaning, no dropped rows, values kept as they are."""
    formats = clean_formats(formats)
    ext = os.path.splitext(path)[1].lower()
    stem = re.sub(r"[^\w\- ]", "_", os.path.splitext(name)[0]).strip()[:60] or "data"
    if progress:
        progress(0.1, "Reading file")
    if ext in TEXT_EXT:
        enc, sep = sniff_text(path)
        tables = {stem: pd.read_csv(path, sep=sep, encoding=enc, dtype=str, keep_default_na=False, na_filter=False)}
        text_source = True
    else:
        tables, text_source = read_tables(path, raw=True), False
    os.makedirs(out_folder, exist_ok=True)
    taken = {os.path.splitext(f)[0].lower() for f in os.listdir(out_folder)}
    base, n = stem, 1
    while any(t == stem.lower() or t.startswith(stem.lower() + "-") for t in taken):
        n += 1
        stem = f"{base} ({n})"
    files, notes = [], []
    many = len(tables) > 1
    for i, f in enumerate(formats):
        if progress:
            progress(0.25 + 0.7 * i / len(formats), f"Writing {f.upper()}")
        if f == "xlsx":
            frames = {k: (_typed_for_excel(v) if text_source else v) for k, v in tables.items()}
            notes += write_excel(frames, os.path.join(out_folder, f"{stem}.xlsx"))
            files.append(f"{stem}.xlsx")
            continue
        for sheet, df in tables.items():
            suffix = re.sub(r"[^\w\- ]", "_", str(sheet))[:30]
            s = f"{stem}-{suffix}" if many else stem
            got, n = write_table(df, out_folder, s, [f])
            files += got
            notes += n
    first = next(iter(tables.values()))
    return {"files": files, "notes": notes, "folder": out_folder, "tables": len(tables),
            "rows": sum(len(t) for t in tables.values()), "cols": first.shape[1]}
