"""Shared parts of every algorithm: the registry, the run context, data loading and preprocessing.

This package does not depend on the app. A copy of it is put next to every exported result, so
`python run.py` there repeats the run.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import device

SEED = 42
REGISTRY: dict[str, "Algorithm"] = {}

INPUTS = {
    "table": "A table (CSV, Excel and the other table files)",
    "text": "A table with a text column (a .txt file also works for most)",
    "images": "A .zip of images, one folder for each class",
    "sequence": "A table with a column of numbers in time order (a date column helps)",
    "graph": "Two tables: nodes (id, features, label) and edges (two node ids per row)",
    "transactions": "Baskets: one basket per row, or two columns (basket id, item)",
    "ratings": "A table of user, item and rating",
    "environment": "A built-in environment, or your own grid map (.txt)",
}


class DataError(ValueError):
    """The data does not suit the algorithm. The message is shown to the person as it is."""


@dataclass
class Param:
    key: str
    label: str
    default: object = None
    kind: str = "int"            # int, float, choice, column, columns, bool
    choices: tuple = ()
    low: float | None = None
    high: float | None = None


@dataclass
class Algorithm:
    id: str
    name: str
    category: str
    input: str
    fn: object
    params: tuple = ()
    libs: tuple = ()             # import names it needs beyond the basic app
    note: str = ""
    files: tuple = ("data",)     # file slots; a trailing ? marks an optional one

    def missing(self) -> list[str]:
        return [m for m in self.libs if importlib.util.find_spec(m) is None]


def register(id, name, category, input, **kw):
    def wrap(fn):
        REGISTRY[id] = Algorithm(id, name, category, input, fn, **kw)
        return fn
    return wrap


# ------------------------------------------------------------------ the run context
def clean_number(v):
    if isinstance(v, (np.generic,)):
        v = v.item()
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 6)
    return v


@dataclass
class Context:
    files: dict
    options: dict
    out: str
    progress_fn: object = None
    result: dict = field(default_factory=lambda: {"metrics": [], "tables": [], "charts": [], "notes": []})
    algorithm: Algorithm | None = None
    device_mode: str = "auto"          # auto, gpu or cpu
    gpu: str | None = None             # the name of the GPU once one is in use
    rows: int = 0                      # training rows, set before the model is made

    def torch_device(self, torch):
        """Where PyTorch puts the model and data for this run."""
        found = None if self.device_mode == "cpu" else device.torch_gpu(torch)
        if not found:
            return "cpu"
        self.gpu = device.label(found)
        return found["device"]

    def boost_options(self, library: str, rows: int) -> dict:
        options, name = device.boost_options(library, self.device_mode, rows)
        if name:
            self.gpu = name
        return options

    def progress(self, fraction: float, message: str | None = None):
        if self.progress_fn:
            self.progress_fn(max(0.0, min(1.0, fraction)), message)

    def opt(self, key: str):
        """The person's choice, converted and checked, or the default."""
        spec = next((p for p in self.algorithm.params if p.key == key), None)
        value = self.options.get(key)
        if spec is None:
            return value
        if value in (None, "", []):
            return spec.default
        try:
            if spec.kind == "int":
                value = int(float(value))
            elif spec.kind == "float":
                value = float(value)
            elif spec.kind == "bool":
                value = value in (True, 1, "1", "true", "yes", "on")
        except (TypeError, ValueError):
            raise DataError(f"'{spec.label}' needs a number.") from None
        if spec.kind == "choice" and value not in spec.choices:
            raise DataError(f"'{spec.label}' must be one of: {', '.join(spec.choices)}.")
        if spec.kind in ("int", "float"):
            if spec.low is not None and value < spec.low:
                raise DataError(f"'{spec.label}' must be at least {spec.low}.")
            if spec.high is not None and value > spec.high:
                raise DataError(f"'{spec.label}' must be at most {spec.high}.")
        return value

    # results ---------------------------------------------------------
    def metric(self, label: str, value, note: str = ""):
        self.result["metrics"].append({"label": label, "value": clean_number(value), "note": note})

    def note(self, text: str):
        if text not in self.result["notes"]:
            self.result["notes"].append(text)

    def table(self, title: str, frame: pd.DataFrame, rows: int = 20):
        head = frame.head(rows)
        self.result["tables"].append({
            "title": title, "columns": [str(c) for c in head.columns], "total": int(len(frame)),
            "rows": [[clean_number(v) if isinstance(v, (int, float, np.generic)) else
                      (None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)[:80])
                      for v in row] for row in head.itertuples(index=False, name=None)]})

    def scatter(self, title: str, x, y, groups=None, x_label="", y_label="", diagonal=False, limit=1500):
        x, y = np.asarray(x, float), np.asarray(y, float)
        idx = np.arange(len(x))
        if len(idx) > limit:
            idx = np.sort(np.random.RandomState(SEED).choice(idx, limit, replace=False))
        self.result["charts"].append({
            "type": "scatter", "title": title, "xLabel": x_label, "yLabel": y_label, "diagonal": diagonal,
            "x": [clean_number(float(v)) for v in x[idx]], "y": [clean_number(float(v)) for v in y[idx]],
            "group": None if groups is None else [str(g) for g in np.asarray(groups)[idx]]})

    def lines(self, title: str, series: dict, x_label="", y_label="", limit=600):
        """series: name -> list of (x, y)."""
        out = []
        for name, points in series.items():
            points = list(points)
            step = max(1, len(points) // limit)
            out.append({"name": name, "points": [[float(a), clean_number(float(b))] for a, b in points[::step]]})
        self.result["charts"].append({"type": "lines", "title": title, "series": out,
                                      "xLabel": x_label, "yLabel": y_label})

    def bars(self, title: str, labels, values):
        self.result["charts"].append({"type": "bars", "title": title, "labels": [str(v)[:40] for v in labels],
                                      "values": [clean_number(float(v)) for v in values]})

    # files -----------------------------------------------------------
    def path(self, name: str) -> str:
        return os.path.join(self.out, name)

    def save_csv(self, name: str, frame: pd.DataFrame):
        frame.to_csv(self.path(name), index=False)

    def save_model(self, model, name: str = "model.joblib"):
        import joblib
        joblib.dump(model, self.path(name), compress=3)


# ------------------------------------------------------------------ loading
def read_table(path: str, header: bool = True) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".xlsx", ".xls", ".ods"):
            df = pd.read_excel(path, header=0 if header else None)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        elif ext == ".json":
            df = pd.read_json(path)
        else:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
                start = f.read(20000)
            try:
                sep = csv.Sniffer().sniff(start, delimiters=",;\t|").delimiter
            except csv.Error:
                sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(path, sep=sep, header=0 if header else None, encoding="utf-8-sig",
                             encoding_errors="replace", low_memory=False)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty.") from None
    except (ValueError, pd.errors.ParserError) as e:
        raise DataError(f"The file could not be read as a table: {e}") from None
    if not len(df) or not df.shape[1]:
        raise DataError("The file has no data rows.")
    df.columns = [str(c) for c in df.columns]
    return df


def guess_column(df: pd.DataFrame, words: tuple, exclude=()) -> str | None:
    for w in words:
        for c in df.columns:
            if c not in exclude and w in c.lower():
                return c
    return None


def need_column(ctx: Context, df: pd.DataFrame, key: str, what: str) -> str:
    name = ctx.options.get(key)
    if not name:
        raise DataError(f"Choose {what}.")
    if name not in df.columns:
        raise DataError(f"There is no column called '{name}' in this file.")
    return name


DATE_LIKE = re.compile(r"^\s*(\d{4}[-/]\d{1,2}([-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})([ T]\d{1,2}:\d{2}.*)?\s*$")


def looks_like_dates(s: pd.Series) -> bool:
    sample = s.dropna().astype(str).head(50)
    return len(sample) > 0 and sample.map(lambda v: bool(DATE_LIKE.match(v))).mean() > 0.9


def parse_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", format="mixed")


def clean_features(ctx: Context, X: pd.DataFrame) -> tuple[pd.DataFrame, list, list, list]:
    """Make every column a number, a category or a text column. Returns (X, numbers, categories, texts)."""
    X = X.copy()
    num, cat, text, dropped = [], [], [], []
    n = len(X)
    for c in list(X.columns):
        s = X[c]
        if s.notna().sum() == 0:
            dropped.append(c)
        elif pd.api.types.is_bool_dtype(s):
            X[c] = s.astype(int)
            num.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            X[c] = s.astype(float).replace([np.inf, -np.inf], np.nan)
            num.append(c)
        elif pd.api.types.is_datetime64_any_dtype(s) or looks_like_dates(s):
            d = parse_dates(s)
            X[c] = (d - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0
            num.append(c)
        else:
            values = s.astype(str).where(s.notna(), None)
            unique = values.nunique()
            long = values.dropna().str.split().str.len().mean() >= 4
            if long and unique > 0.5 * values.notna().sum():
                X[c] = values.fillna("")
                text.append(c)
            elif unique > 0.9 * n and n > 50:
                dropped.append(c)
            else:
                X[c] = values.fillna("(empty)")
                cat.append(c)
    if dropped:
        ctx.note("Left out because they are empty or different on every row (IDs or names): " + ", ".join(dropped[:8]))
    if not (num or cat or text):
        raise DataError("No usable input column is left.")
    return X[num + cat + text], num, cat, text


def make_preprocessor(num, cat, text, scale: str | None = "standard", counts: bool = False, numeric_steps=()):
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
    parts = []
    if num:
        steps = [("fill", SimpleImputer(strategy="median", keep_empty_features=True)), *numeric_steps]
        if scale == "standard":
            steps.append(("scale", StandardScaler()))
        elif scale == "minmax":
            steps.append(("scale", MinMaxScaler(clip=True)))
        parts.append(("numbers", Pipeline(steps), num))
    if cat:
        parts.append(("categories", OneHotEncoder(handle_unknown="ignore", max_categories=40, sparse_output=False), cat))
    for i, c in enumerate(text):
        vec = CountVectorizer if counts else TfidfVectorizer
        parts.append((f"text{i}", vec(max_features=1500), c))
    return ColumnTransformer(parts, sparse_threshold=0.0)


def matrix(ctx: Context, df: pd.DataFrame, max_rows: int | None = None, scale="standard", exclude=()):
    """For the algorithms without a target: (the rows used, their numeric matrix, the fitted preprocessor)."""
    drop = [c for c in exclude if c in df.columns]
    features = ctx.options.get("features")
    X = df[[c for c in features if c in df.columns]] if features else df.drop(columns=drop)
    if max_rows and len(X) > max_rows:
        X = X.sample(max_rows, random_state=SEED).sort_index()
        ctx.note(f"Used a random sample of {max_rows:,} rows, because this algorithm is slow on more.")
    if len(X) < 5:
        raise DataError("This needs at least 5 rows.")
    clean, num, cat, text = clean_features(ctx, X)
    prep = make_preprocessor(num, cat, text, scale)
    M = np.asarray(prep.fit_transform(clean), dtype=float)
    return df.loc[X.index], M, prep


def library(name: str, algorithm: str):
    try:
        return __import__(name)
    except ImportError:
        raise DataError(f"{algorithm} needs the '{name}' library, which is not installed. "
                        "Install requirements-algorithms.txt and build again.") from None


def write_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
