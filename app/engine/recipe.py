"""The recipe: every change, with the values it learned, so it can be replayed on new rows.

It is what makes the leak-safe train/test export and "apply to a new file" possible:
medians, IQR limits, category maps and encoders are learned on the training rows only.
"""
from __future__ import annotations

import copy
import re

import pandas as pd

from .clean import apply_clean_action, iqr_limits
from .prepare import PreparePipeline
from .profiling import is_text, to_datetime_safe, to_numeric_clean, detect_dayfirst


def safe_names(columns) -> dict:
    """Names that every ML library accepts (XGBoost rejects [ ] <)."""
    out, seen = {}, set()
    for c in columns:
        base = re.sub(r"[\[\]<>\r\n\t]+", "_", str(c)).strip() or "column"
        name, i = base, 2
        while name in seen:
            name, i = f"{base}_{i}", i + 1
        seen.add(name)
        out[c] = name
    return out


class Recipe:
    def __init__(self, target: str | None):
        self.target = target
        self.steps: list[tuple[str, dict]] = []     # column-wise steps that can be replayed
        self.defaults: dict | None = None            # fill values for gaps in future rows
        self.pipeline = PreparePipeline(target)
        self.names: dict = {}

    def copy(self) -> "Recipe":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ learn + apply
    def clean(self, df: pd.DataFrame, a: dict) -> tuple[pd.DataFrame, dict]:
        op, p = a["op"], a["params"]
        data = None
        if op == "fix_dtype":
            dayfirst = {c: detect_dayfirst(df[c]) for c in p["columns"]
                        if p["to"] == "datetime" and c in df.columns and is_text(df[c])}
            data = {"columns": p["columns"], "to": p["to"], "dayfirst": dayfirst}
        elif op == "impute":
            before = df
        elif op == "cap_outliers":
            data = {"limits": iqr_limits(df, p["columns"], p.get("factor", 1.5))}
        elif op == "clip_outliers":
            data = {"limits": {c: (float(df[c].quantile(p["lower_q"])), float(df[c].quantile(p["upper_q"])))
                               for c in p["columns"] if pd.api.types.is_numeric_dtype(df[c])}}
            op = "cap_outliers"
        elif op == "drop_columns":
            data = {"columns": [c for c in p["columns"] if c != self.target]}
        out, log = apply_clean_action(df, a, {"target": self.target})
        if op == "impute":
            fills = {}
            for c in p["columns"]:
                gaps = before[c].isna()
                if gaps.any():
                    fills[c] = out.loc[gaps.to_numpy(), c].iloc[0]
            data = {"fills": fills}
        elif op == "normalize_categories":
            maps = {}
            for c in p["columns"]:
                maps[c] = {str(v).strip().lower(): v for v in out[c].dropna().unique()}
            data = {"maps": maps}
        if data is not None:
            self.steps.append((op, data))
        return out, log

    def remember_defaults(self, df: pd.DataFrame):
        d = {}
        for c in df.columns:
            if c == self.target:
                continue
            s = df[c].dropna()
            if s.empty:
                continue
            if pd.api.types.is_bool_dtype(s):
                d[c] = ("other", s.mode().iloc[0])
            elif pd.api.types.is_numeric_dtype(s):
                d[c] = ("number", float(s.median()))
            elif pd.api.types.is_datetime64_any_dtype(s):
                d[c] = ("date", s.median())
            else:
                d[c] = ("other", s.mode().iloc[0])
        self.defaults = d

    def prepare(self, df: pd.DataFrame, a: dict) -> tuple[pd.DataFrame, dict]:
        if self.defaults is None:
            self.remember_defaults(df)
        return self.pipeline.apply(df, a)

    def finish(self, df: pd.DataFrame) -> pd.DataFrame:
        self.names = safe_names(df.columns)
        return df.rename(columns=self.names)

    # ------------------------------------------------------------------ replay
    def transform(self, df: pd.DataFrame, start: int = 0) -> pd.DataFrame:
        """Apply the learned changes to other rows. Rows are never removed here."""
        df = df.copy()
        for op, data in self.steps[start:]:
            if op == "fix_dtype":
                for c in data["columns"]:
                    if c not in df.columns:
                        continue
                    if data["to"] == "numeric":
                        df[c] = to_numeric_clean(df[c])
                    elif data["to"] == "datetime":
                        df[c] = to_datetime_safe(df[c], data["dayfirst"].get(c))
                    else:
                        df, _ = apply_clean_action(df, {"op": "fix_dtype", "params": {"columns": [c], "to": data["to"]}}, {})
            elif op == "normalize_categories":
                for c, m in data["maps"].items():
                    if c in df.columns:
                        df[c] = df[c].map(lambda v, m=m: m.get(str(v).strip().lower(), v) if pd.notna(v) else v)
            elif op == "drop_columns":
                df = df.drop(columns=[c for c in data["columns"] if c in df.columns])
            elif op == "impute":
                for c, v in data["fills"].items():
                    if c in df.columns:
                        df[c] = df[c].fillna(v)
            elif op == "cap_outliers":
                for c, (lo, hi) in data["limits"].items():
                    if c in df.columns:
                        df[c] = to_numeric_clean(df[c]).astype("float64").clip(lo, hi)
        if self.defaults:
            missing = [c for c in self.defaults if c not in df.columns]
            if missing:
                raise ValueError("The new file is missing these columns: " + ", ".join(missing[:8]))
            for c, (kind, v) in self.defaults.items():
                if kind == "number":
                    df[c] = to_numeric_clean(df[c])
                elif kind == "date":
                    df[c] = to_datetime_safe(df[c])
                df[c] = df[c].fillna(v)
            keep = list(self.defaults) + ([self.target] if self.target in df.columns else [])
            df = df[keep]
        return self.pipeline.transform(df).rename(columns=self.names)
