"""Semi-supervised and self-supervised learning on tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, make_preprocessor, register
from .supervised import COMMON, load_xy, score

HIDE = Param("hide_share", "If no label is missing: share of training labels to hide", 0.7, "float", low=0.1, high=0.95)


def prepare_partial(ctx):
    """Split into a fully labelled test set and a training set where some labels are blank (-1)."""
    from sklearn.model_selection import train_test_split
    X, y, num, cat, text, _ = load_xy(ctx, "classification", keep_unlabelled=True)
    labelled = y.notna().to_numpy()
    classes = np.unique(y[labelled].astype(str))
    index = np.arange(len(y))
    known = index[labelled]
    share = ctx.opt("test_share") or 0.2
    keep, test = train_test_split(known, test_size=share, random_state=SEED, stratify=y.iloc[known])
    train = np.concatenate([keep, index[~labelled]])
    codes = np.full(len(y), -1)
    codes[known] = np.searchsorted(classes, y.iloc[known].astype(str))
    target = codes[train].copy()
    if labelled.all():
        hide = ctx.opt("hide_share")
        r = np.random.RandomState(SEED)
        hidden = []
        for c in range(len(classes)):
            rows = np.flatnonzero(target == c)
            hidden.extend(r.choice(rows, min(int(len(rows) * hide), max(0, len(rows) - 2)), replace=False))
        target[hidden] = -1
        ctx.note(f"Every row had a label, so {len(hidden):,} training labels ({hide:.0%}) were hidden to show how "
                 "the method learns from unlabelled rows. With blank labels in your file, those are used instead.")
    counts = (int((target >= 0).sum()), int((target < 0).sum()), len(test))
    return X, num, cat, text, classes, train, test, codes, target, counts


def compare(ctx, classes, test_codes, pred, baseline_pred, labelled, unlabelled, tested):
    from sklearn.metrics import accuracy_score
    score(ctx, "classification", classes[test_codes], classes[pred])
    ctx.metric("Accuracy without the unlabelled rows", accuracy_score(test_codes, baseline_pred),
               "the same model trained on the labelled rows only")
    ctx.metric("Labelled / unlabelled / tested", f"{labelled:,} / {unlabelled:,} / {tested:,}")


@register("self_training", "Self-Training (Pseudo-Labeling)", "Semi/self-supervised", "table",
          params=COMMON + (HIDE, Param("threshold", "Confidence needed to add a pseudo-label", 0.75, "float", low=0.5,
                                       high=0.999)),
          note="A classifier labels the rows it is sure about, then learns from them too.")
def self_training(ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.semi_supervised import SelfTrainingClassifier
    X, num, cat, text, classes, train, test, codes, target, counts = prepare_partial(ctx)
    prep = make_preprocessor(num, cat, text)
    Xtr = prep.fit_transform(X.iloc[train])
    Xte = prep.transform(X.iloc[test])
    ctx.progress(0.4, "Training and adding pseudo-labels")
    model = SelfTrainingClassifier(LogisticRegression(max_iter=3000), threshold=ctx.opt("threshold"))
    model.fit(Xtr, target)
    base = LogisticRegression(max_iter=3000).fit(Xtr[target >= 0], target[target >= 0])
    compare(ctx, classes, codes[test], model.predict(Xte), base.predict(Xte), *counts)
    added = int((model.labeled_iter_ > 0).sum())
    ctx.metric("Pseudo-labels added", added)
    out = X.iloc[train].copy()
    final = model.transduction_
    out["label"] = np.where(final >= 0, classes[np.maximum(final, 0)], "")
    out["source"] = np.where(target >= 0, "given", np.where(final >= 0, "pseudo-label", "still unlabelled"))
    ctx.save_csv("labelled_by_self_training.csv", out)
    ctx.table("Pseudo-labelled rows", out[out.source == "pseudo-label"], rows=8)
    ctx.save_model({"prepare": prep, "model": model, "classes": classes})


@register("label_propagation", "Label Propagation", "Semi/self-supervised", "table",
          params=COMMON + (HIDE, Param("neighbors", "Neighbours each row listens to", 7, "int", low=2, high=100)),
          note="Labels spread from row to similar row through a neighbour graph.")
def label_propagation(ctx):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.semi_supervised import LabelPropagation
    X, num, cat, text, classes, train, test, codes, target, counts = prepare_partial(ctx)
    if len(train) > 15000:
        labelled = np.flatnonzero(target >= 0)
        other = np.flatnonzero(target < 0)
        r = np.random.RandomState(SEED)
        keep = np.concatenate([r.choice(labelled, min(len(labelled), 7500), replace=False),
                               r.choice(other, min(len(other), 7500), replace=False)])
        train, target = train[keep], target[keep]
        ctx.note("Used a sample of 15,000 training rows, because this method is slow on more.")
    prep = make_preprocessor(num, cat, text)
    Xtr = prep.fit_transform(X.iloc[train])
    Xte = prep.transform(X.iloc[test])
    k = min(ctx.opt("neighbors"), len(train) - 1)
    ctx.progress(0.4, "Spreading the labels")
    model = LabelPropagation(kernel="knn", n_neighbors=k, max_iter=1000).fit(Xtr, target)
    base = KNeighborsClassifier(min(k, int((target >= 0).sum()))).fit(Xtr[target >= 0], target[target >= 0])
    compare(ctx, classes, codes[test], model.predict(Xte), base.predict(Xte), *counts)
    out = X.iloc[train].copy()
    out["label"] = classes[model.transduction_]
    out["source"] = np.where(target >= 0, "given", "spread")
    ctx.save_csv("labelled_by_propagation.csv", out)
    ctx.table("Rows that received a label", out[out.source == "spread"], rows=8)
    ctx.save_model({"prepare": prep, "model": model, "classes": classes})


def hidden_layer(net, X, depth):
    """The activations of an MLPRegressor after `depth` hidden layers (ReLU)."""
    for w, b in zip(net.coefs_[:depth], net.intercepts_[:depth]):
        X = np.maximum(X @ w + b, 0)
    return X


@register("self_supervised", "Self-Supervised Learning (masked reconstruction)", "Semi/self-supervised", "table",
          params=COMMON + (Param("labelled_share", "Share of training labels the classifier may see", 0.1, "float",
                                 low=0.02, high=1),
                           Param("mask", "Share of values hidden during pre-training", 0.2, "float", low=0.05, high=0.6)),
          note="A network first learns to fill in hidden values without any labels; a small classifier then "
               "uses what it learned. Built on scikit-learn's neural network.")
def self_supervised(ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPRegressor
    X, num, cat, text, classes, train, test, codes = prepare_partial_all(ctx)
    prep = make_preprocessor(num, cat, text)
    Xtr = np.asarray(prep.fit_transform(X.iloc[train]), float)
    Xte = np.asarray(prep.transform(X.iloc[test]), float)
    Xall = Xtr if len(Xtr) <= 30000 else Xtr[np.random.RandomState(SEED).choice(len(Xtr), 30000, replace=False)]
    r = np.random.RandomState(SEED)
    copies = max(1, min(10, 20000 // len(Xall)))
    clean = np.tile(Xall, (copies, 1))
    masked = np.where(r.rand(*clean.shape) < ctx.opt("mask"), 0.0, clean)
    width = int(min(256, max(32, 2 * Xtr.shape[1])))
    ctx.progress(0.25, "Pre-training without labels")
    net = MLPRegressor(hidden_layer_sizes=(width, width // 2, width), max_iter=150, random_state=SEED, alpha=1e-3).fit(masked, clean)
    Ztr = np.hstack([Xtr, hidden_layer(net, Xtr, 2)])
    Zte = np.hstack([Xte, hidden_layer(net, Xte, 2)])
    known = np.flatnonzero(codes[train] >= 0)
    share = ctx.opt("labelled_share")
    chosen = []
    for c in range(len(classes)):
        rows = known[codes[train][known] == c]
        chosen.extend(r.choice(rows, min(len(rows), max(2, int(round(len(rows) * share)))), replace=False))
    chosen = np.array(chosen)
    ctx.progress(0.7, "Training the classifier on the few labels")
    head = LogisticRegression(max_iter=3000, C=0.3).fit(Ztr[chosen], codes[train][chosen])
    base = LogisticRegression(max_iter=3000, C=0.3).fit(Xtr[chosen], codes[train][chosen])
    score(ctx, "classification", classes[codes[test]], classes[head.predict(Zte)])
    from sklearn.metrics import accuracy_score
    ctx.metric("Accuracy without pre-training", accuracy_score(codes[test], base.predict(Xte)),
               "the same classifier on the plain inputs")
    ctx.metric("Pre-training rows / labels used / tested", f"{len(Xall):,} / {len(chosen):,} / {len(test):,}")
    ctx.lines("Pre-training loss (no labels)", {"loss": list(enumerate(net.loss_curve_, 1))}, "Epoch", "Loss")
    ctx.save_model({"prepare": prep, "pretrained": net, "classifier": head, "classes": classes})


def prepare_partial_all(ctx):
    """Like prepare_partial, but no label is hidden here: self-supervision picks its own few."""
    from sklearn.model_selection import train_test_split
    X, y, num, cat, text, _ = load_xy(ctx, "classification", keep_unlabelled=True)
    labelled = y.notna().to_numpy()
    classes = np.unique(y[labelled].astype(str))
    index = np.arange(len(y))
    known = index[labelled]
    if len(known) < 4 * len(classes):
        raise DataError("This needs at least 4 labelled rows for each class.")
    keep, test = train_test_split(known, test_size=ctx.opt("test_share") or 0.2, random_state=SEED,
                                  stratify=y.iloc[known])
    codes = np.full(len(y), -1)
    codes[known] = np.searchsorted(classes, y.iloc[known].astype(str))
    return X, num, cat, text, classes, np.concatenate([keep, index[~labelled]]), test, codes
