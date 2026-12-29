"""Anomaly detection on table rows (scikit-learn, PyOD) and on series (STUMPY)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import (SEED, DataError, Param, clean_features, library, make_preprocessor, read_table, register)
from .series import SERIES, load_series

PARAMS = (Param("features", "Input columns (empty = all)", None, "columns"),
          Param("target", "Column that marks known anomalies (optional, only for checking)", None, "column"),
          Param("contamination", "Share of rows expected to be unusual", 0.05, "float", low=0.001, high=0.5))


def known_marks(ctx, column: pd.Series) -> np.ndarray | None:
    """1 = anomaly. Accepts 0/1, yes/no, true/false, or normal against anything else."""
    text = column.astype(str).str.strip().str.lower()
    normal = text.isin(["0", "0.0", "no", "false", "normal", "ok", "n", "nan", ""])
    if normal.all() or not normal.any():
        ctx.note("The marking column does not separate normal from unusual rows, so no check was made.")
        return None
    return (~normal).to_numpy().astype(int)


def check_against(ctx, truth, flags, score):
    from sklearn import metrics
    ctx.metric("Recall", metrics.recall_score(truth, flags, zero_division=0), "share of known anomalies found")
    ctx.metric("Precision", metrics.precision_score(truth, flags, zero_division=0), "share of flags that are right")
    ctx.metric("F1 score", metrics.f1_score(truth, flags, zero_division=0))
    ctx.metric("ROC AUC", metrics.roc_auc_score(truth, score), "0.5 is guessing")


def load_rows(ctx, numbers_only=False, max_rows=50000):
    df = read_table(ctx.files["data"])
    target = ctx.options.get("target")
    if target and target not in df.columns:
        raise DataError(f"There is no column called '{target}'.")
    features = ctx.options.get("features")
    X = df[[c for c in features if c in df.columns and c != target]] if features else df.drop(
        columns=[target] if target else [])
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=SEED).sort_index()
        ctx.note(f"Used a random sample of {max_rows:,} rows.")
    if len(X) < 20:
        raise DataError("Anomaly detection needs at least 20 rows.")
    clean, num, cat, text = clean_features(ctx, X)
    if numbers_only:
        if cat or text:
            ctx.note("This method uses number columns only.")
        if not num:
            raise DataError("This method needs number columns.")
        clean, cat, text = clean[num], [], []
    prep = make_preprocessor(num, cat, text, "standard")
    M = np.asarray(prep.fit_transform(clean), float)
    truth = known_marks(ctx, df.loc[X.index, target]) if target else None
    return df.loc[X.index], M, truth, prep


def report(ctx, rows, M, score, flags, truth, model=None):
    score, flags = np.asarray(score, float), np.asarray(flags).astype(int)
    if not np.isfinite(score).all():
        raise DataError("The method could not score these rows.")
    ctx.metric("Unusual rows", int(flags.sum()), f"{flags.mean():.1%} of {len(flags):,}")
    if truth is not None:
        check_against(ctx, truth, flags, score)
    out = rows.copy()
    out["anomaly_score"], out["is_anomaly"] = score, flags
    ctx.save_csv("anomaly_scores.csv", out)
    ctx.table("The most unusual rows", out.sort_values("anomaly_score", ascending=False).round(4), rows=15)
    from .unsupervised import two_dimensions
    xy = two_dimensions(M)
    order = np.argsort(flags)[::-1]
    keep = order[:1500]
    ctx.scatter("Unusual rows on the two main directions of the data", xy[keep, 0], xy[keep, 1],
                groups=np.where(flags[keep], "unusual", "normal"))
    if model is not None:
        ctx.save_model(model)


def detector(id, name, note, run, libs=(), params=()):
    @register(id, name, "Anomaly detection", "table", params=PARAMS + params, note=note, libs=libs)
    def fn(ctx):
        run(ctx, ctx.opt("contamination"))


def _iforest(ctx, c):
    from sklearn.ensemble import IsolationForest
    rows, M, truth, _ = load_rows(ctx)
    model = IsolationForest(n_estimators=200, contamination=c, random_state=SEED).fit(M)
    report(ctx, rows, M, -model.score_samples(M), model.predict(M) == -1, truth, model)


def _lof(ctx, c):
    from sklearn.neighbors import LocalOutlierFactor
    rows, M, truth, _ = load_rows(ctx)
    model = LocalOutlierFactor(n_neighbors=min(ctx.opt("neighbors"), len(M) - 1), contamination=c)
    flags = model.fit_predict(M) == -1
    report(ctx, rows, M, -model.negative_outlier_factor_, flags, truth, model)


def _ocsvm(ctx, c):
    from sklearn.svm import OneClassSVM
    rows, M, truth, _ = load_rows(ctx, max_rows=15000)
    # nu shapes the border; which share gets flagged is set by 'contamination' below
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=max(ctx.opt("nu"), c)).fit(M)
    score = -model.decision_function(M)
    report(ctx, rows, M, score, score >= np.quantile(score, 1 - c), truth, model)


def _elliptic(ctx, c):
    from sklearn.covariance import EllipticEnvelope
    rows, M, truth, _ = load_rows(ctx, numbers_only=True)
    if len(M) < 2 * M.shape[1] + 2:
        raise DataError("Elliptic Envelope needs many more rows than columns.")
    model = EllipticEnvelope(contamination=c, random_state=SEED).fit(M)
    report(ctx, rows, M, -model.score_samples(M), model.predict(M) == -1, truth, model)


def _pyod(ctx, rows, M, truth, model):
    model.fit(M)
    report(ctx, rows, M, model.decision_scores_, model.labels_, truth, model)


def _ecod(ctx, c):
    library("pyod", "ECOD")
    from pyod.models.ecod import ECOD
    rows, M, truth, _ = load_rows(ctx)
    _pyod(ctx, rows, M, truth, ECOD(contamination=c))


def _copod(ctx, c):
    library("pyod", "COPOD")
    from pyod.models.copod import COPOD
    rows, M, truth, _ = load_rows(ctx)
    _pyod(ctx, rows, M, truth, COPOD(contamination=c))


def _svdd(ctx, c):
    library("torch", "Deep SVDD")
    library("pyod", "Deep SVDD")
    from pyod.models.deep_svdd import DeepSVDD
    rows, M, truth, _ = load_rows(ctx)
    ctx.progress(0.3, "Training the network")
    _pyod(ctx, rows, M, truth, DeepSVDD(n_features=M.shape[1], contamination=c, epochs=ctx.opt("epochs"),
                                        hidden_neurons=[64, 32], random_state=SEED, verbose=0))


detector("isolation_forest", "Isolation Forest", "Rows that random splits isolate quickly are unusual.", _iforest)
detector("lof", "Local Outlier Factor (LOF)", "Rows in thinner surroundings than their neighbours.", _lof,
         params=(Param("neighbors", "Neighbours", 20, "int", low=2, high=500),))
detector("ocsvm", "One-Class SVM", "Draws a border around the normal rows.", _ocsvm,
         params=(Param("nu", "Border looseness (nu)", 0.2, "float", low=0.01, high=0.9),))
detector("elliptic", "Elliptic Envelope", "For number data shaped like one bell-shaped cloud.", _elliptic)
detector("ecod", "ECOD", "Unusual values in the tails of each column (PyOD).", _ecod, libs=("pyod",))
detector("copod", "COPOD", "Copula-based tail probabilities (PyOD).", _copod, libs=("pyod",))
detector("deep_svdd", "Deep SVDD", "A network pulls normal rows to one point (PyOD, PyTorch).", _svdd,
         libs=("pyod", "torch"), params=(Param("epochs", "Training epochs", 30, "int", low=1, high=500),))


# ------------------------------------------------------------------ series
def events(marks: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], marks, [0]])))
    return list(zip(edges[::2], edges[1::2]))


def report_series(ctx, s, score, flags, label_column):
    score, flags = np.asarray(score, float), np.asarray(flags).astype(int)
    ctx.metric("Unusual points", int(flags.sum()), f"{flags.mean():.1%} of {len(flags):,}")
    if label_column:
        df = read_table(ctx.files["data"])
        if label_column not in df.columns:
            raise DataError(f"There is no column called '{label_column}'.")
        if len(df) != len(s):
            ctx.note("The marking column could not be lined up with the series, so no check was made.")
        else:
            truth = known_marks(ctx, df[label_column])
            if truth is not None:
                found = [flags[a:b].any() for a, b in events(truth)]
                ctx.metric("Planted events found", float(np.mean(found)), f"{sum(found)} of {len(found)} events")
                check_against(ctx, truth, flags, score)
    out = pd.DataFrame({"time": s.index.astype(str), "value": s.to_numpy(), "anomaly_score": score,
                        "is_anomaly": flags})
    ctx.save_csv("anomaly_scores.csv", out)
    ctx.table("The most unusual points", out.sort_values("anomaly_score", ascending=False).round(4), rows=15)
    x = range(len(s))
    ctx.lines("The series", {"value": zip(x, s)}, "time step", s.name)
    ctx.lines("How unusual each point is", {"score": zip(x, score)}, "time step", "score")


@register("matrix_profile", "Matrix Profile", "Anomaly detection", "sequence",
          params=SERIES + (Param("label", "Column that marks known anomalies (optional)", None, "column"),
                           Param("window", "Pattern length (0 = choose for me)", 0, "int", low=0, high=10000),
                           Param("top", "Unusual stretches to report", 3, "int", low=1, high=50)),
          libs=("stumpy",), note="Finds the stretches that look like no other stretch (STUMPY).")
def matrix_profile(ctx):
    stumpy = library("stumpy", "Matrix Profile")
    s, _ = load_series(ctx, minimum=40)
    if len(s) > 100_000:
        raise DataError("Matrix Profile takes up to 100,000 points here.")
    m = ctx.opt("window") or int(min(max(len(s) // 20, 8), 200))
    if m < 4 or m > len(s) // 3:
        raise DataError(f"The pattern length must be between 4 and {len(s) // 3}.")
    ctx.progress(0.2, "Comparing every stretch with every other")
    profile = np.asarray(stumpy.stump(s.to_numpy(float), m)[:, 0], float)
    profile = np.where(np.isfinite(profile), profile, 0.0)
    score = np.zeros(len(s))
    for i, v in enumerate(profile):                      # a point is as unusual as the windows holding it
        score[i:i + m] = np.maximum(score[i:i + m], v)
    flags = np.zeros(len(s), int)
    left = profile.copy()
    for _ in range(ctx.opt("top")):
        i = int(np.argmax(left))
        if left[i] <= 0 or left[i] < profile.mean() + 2 * profile.std():
            break
        flags[i:i + m] = 1
        left[max(0, i - m):i + m] = 0
    ctx.metric("Pattern length", m)
    report_series(ctx, s, score, flags, ctx.options.get("label"))
