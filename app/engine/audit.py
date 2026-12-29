"""A second opinion beyond the quality score: things a rule-based score cannot see.

Nothing here changes the data. It points at rows and facts a person should look at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NOT_COVERED = ("No program can tell whether a value is true in the real world, whether the data represents the "
               "people or cases you care about, or whether it was collected fairly. Check these yourself.")


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.select_dtypes(include=[np.number, "bool"]).astype("float64")
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _near_duplicates(X: pd.DataFrame) -> np.ndarray:
    """Rows equal to another row in every column but one."""
    flag = np.zeros(len(X), dtype=bool)
    if X.shape[1] < 5 or X.shape[1] > 60:
        return flag
    rng = np.random.RandomState(0)
    h = np.column_stack([pd.util.hash_pandas_object(X.iloc[:, j], index=False).to_numpy()
                         for j in range(X.shape[1])])
    h = h * (rng.randint(1, 2**62, size=X.shape[1]).astype("uint64") * np.uint64(2) + np.uint64(1))
    total = h.sum(axis=1)
    exact = pd.Series(total).duplicated(keep=False).to_numpy()
    for j in range(X.shape[1]):
        flag |= pd.Series(total - h[:, j]).duplicated(keep=False).to_numpy() & ~exact
    return flag


def audit(df: pd.DataFrame, target: str | None, kind: str, n_train: int | None = None) -> dict:
    """Returns {"findings": [...], "rows": {position: reason}, "not_covered": str}."""
    from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

    findings, flagged = [], {}

    def add(title, ok, detail, rows=()):
        rows = [int(r) for r in rows]
        findings.append({"title": title, "ok": bool(ok), "detail": detail, "rows": len(rows)})
        for r in rows[:500]:
            flagged.setdefault(r, []).append(title)

    supervised = kind in ("regression", "classification") and target in df.columns
    X = _numeric(df.drop(columns=[target]) if target in df.columns else df)
    n, p = X.shape
    if n < 5 or p == 0:
        return {"findings": [], "rows": {}, "not_covered": NOT_COVERED}

    need = max(100, 10 * p)
    add("Enough rows for the number of columns", n >= need,
        f"{n:,} rows for {p} columns" + ("" if n >= need else f"; at least {need:,} rows would give steadier results"))

    if supervised:
        y = df[target].reset_index(drop=True)
        g = df.drop(columns=[target]).reset_index(drop=True)
        key = pd.util.hash_pandas_object(g, index=False)
        spread = y.groupby(key.to_numpy()).transform("nunique" if kind == "classification" else "std").fillna(0)
        limit = 1 if kind == "classification" else 0.1 * float(y.std() or 0)
        clash = np.flatnonzero((spread > limit).to_numpy())
        add("No identical inputs with different answers", not len(clash),
            f"{len(clash):,} rows share all inputs with a row that has a different answer", clash)

    near = np.flatnonzero(_near_duplicates(X.head(20000)))
    add("No almost-identical rows", not len(near),
        f"{len(near):,} rows differ from another row in only one column", near)

    if n >= 100:
        sample = X.sample(min(n, 5000), random_state=0)
        score = -IsolationForest(n_estimators=100, random_state=0).fit(sample).score_samples(sample)
        odd = sample.index.to_numpy()[score > 0.7]
        pos = X.index.get_indexer(odd)
        add("No very unusual rows", not len(pos),
            f"{len(pos):,} rows look unlike the rest when all columns are read together", pos)

    if supervised and n >= 60:
        pos = np.sort(np.random.RandomState(0).choice(n, min(n, 4000), replace=False))
        Xs, ys = X.iloc[pos], df[target].iloc[pos]
        if kind == "classification" and ys.value_counts().min() >= 3:
            model = RandomForestClassifier(n_estimators=80, random_state=0, n_jobs=-1)
            proba = cross_val_predict(model, Xs, ys, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                      method="predict_proba")
            classes = np.sort(ys.unique())
            own = proba[np.arange(len(ys)), np.searchsorted(classes, ys.to_numpy())]
            bad = pos[(own < 0.15) & (proba.max(axis=1) > 0.7)]
            add("Labels agree with the pattern", not len(bad),
                f"{len(bad):,} rows carry a label that a model trained on the other rows strongly disagrees with", bad)
        elif kind == "regression":
            model = RandomForestRegressor(n_estimators=80, random_state=0, n_jobs=-1)
            pred = cross_val_predict(model, Xs, ys, cv=KFold(3, shuffle=True, random_state=0))
            err = np.abs(ys.to_numpy("float64") - pred)
            bad = pos[err > 6 * (np.median(err) or np.inf)]
            add("Target values agree with the pattern", not len(bad),
                f"{len(bad):,} rows have a target far from what a model trained on the other rows expects", bad)

    if supervised and kind == "classification":
        share = df[target].value_counts(normalize=True)
        add("Classes are reasonably balanced", share.min() >= 0.1,
            f"smallest class holds {100 * share.min():.1f}% of rows")

    if n_train and 30 <= n - n_train and n_train >= 60:
        from sklearn.metrics import roc_auc_score
        side = (np.arange(n) >= n_train).astype(int)
        take = np.sort(np.random.RandomState(0).choice(n, min(n, 4000), replace=False))
        clf = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=0, n_jobs=-1)
        pr = cross_val_predict(clf, X.iloc[take], side[take], cv=StratifiedKFold(3, shuffle=True, random_state=0),
                               method="predict_proba")[:, 1]
        auc = float(roc_auc_score(side[take], pr))
        add("Train and test rows look alike", auc <= 0.65,
            f"a model can tell them apart with {auc:.2f} (0.50 means not at all)")

    return {"findings": findings, "rows": {k: "; ".join(v) for k, v in sorted(flagged.items())},
            "not_covered": NOT_COVERED}
