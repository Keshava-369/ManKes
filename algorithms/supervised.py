"""Regression, classification, ensemble and (deep-learning) Perceptron / MLP on tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from .base import (SEED, DataError, Param, clean_features, library, make_preprocessor, need_column,
                   read_table, register)

COMMON = (Param("target", "Column to predict", None, "column"),
          Param("features", "Input columns (empty = all)", None, "columns"),
          Param("test_share", "Share of rows kept for testing", 0.2, "float", low=0.05, high=0.5))
TASK = (Param("task", "Kind of problem", "auto", "choice", ("auto", "regression", "classification")),)


def load_xy(ctx, kind: str, keep_unlabelled: bool = False):
    """Returns X (cleaned), y, column lists and the kind of problem."""
    df = read_table(ctx.files["data"])
    target = need_column(ctx, df, "target", "the column to predict")
    features = [c for c in (ctx.options.get("features") or []) if c in df.columns and c != target]
    y = df[target]
    X = df[features] if features else df.drop(columns=[target])
    if not X.shape[1]:
        raise DataError("Choose at least one input column besides the one to predict.")
    if pd.api.types.is_float_dtype(y):
        y = y.replace([np.inf, -np.inf], np.nan)
    if not keep_unlabelled and y.isna().any():
        ctx.note(f"{int(y.isna().sum()):,} rows without a value in '{target}' were left out.")
        X, y = X[y.notna()], y[y.notna()]
    known = y.dropna()
    numeric = pd.to_numeric(known, errors="coerce")
    is_number = len(known) > 0 and numeric.notna().mean() > 0.95
    if kind == "auto":
        kind = "regression" if is_number and numeric.nunique() > 20 else "classification"
    if kind == "regression":
        if not is_number:
            raise DataError(f"'{target}' holds categories, not numbers. Choose a classification algorithm.")
        y = pd.to_numeric(y, errors="coerce")
        X, y = X[y.notna()], y[y.notna()].astype(float)
        if y.nunique() < 3:
            raise DataError(f"'{target}' has fewer than 3 different numbers. Choose a classification algorithm.")
    else:
        if is_number and numeric.nunique() > 50:
            raise DataError(f"'{target}' has {numeric.nunique():,} different numbers. That is a regression problem: "
                            "choose a regression algorithm.")
        if is_number and (numeric == numeric.round()).all():
            y = pd.to_numeric(y, errors="coerce").astype("Int64")
        y = y.astype(str).where(y.notna(), None)
        counts = y.value_counts()
        if len(counts) > 50:
            raise DataError(f"'{target}' has {len(counts):,} classes. At most 50 are supported.")
        rare = counts[counts < 2].index
        if len(rare):
            ctx.note(f"{len(rare)} class(es) with a single row were left out.")
            keep = ~y.isin(rare)
            X, y = X[keep], y[keep]
        if y.nunique() < 2:
            raise DataError(f"'{target}' needs at least two classes with 2 or more rows each.")
    if len(y) < 10:
        raise DataError("This needs at least 10 rows with a value to predict.")
    X, num, cat, text = clean_features(ctx, X)
    return X, y, num, cat, text, kind


def split(ctx, X, y, kind):
    from sklearn.model_selection import train_test_split
    share = ctx.opt("test_share") or 0.2
    stratify = None
    if kind == "classification" and y.value_counts().min() >= 2:
        n_test = max(1, int(round(len(y) * share)))
        if n_test >= y.nunique() and len(y) - n_test >= y.nunique():
            stratify = y
    return train_test_split(X, y, test_size=share, random_state=SEED, stratify=stratify)


def cap(ctx, X, y, limit):
    if limit and len(y) > limit:
        pick = np.random.RandomState(SEED).choice(len(y), limit, replace=False)
        ctx.note(f"Trained on a random sample of {limit:,} rows, because this algorithm is slow on more.")
        return X.iloc[pick], y.iloc[pick]
    return X, y


def score(ctx, kind, y_test, pred, proba=None, classes=None):
    """The metrics that suit the problem, the predictions table and a chart."""
    from sklearn import metrics as M
    if kind == "regression":
        ctx.metric("R²", M.r2_score(y_test, pred), "1 is perfect, 0 is no better than the average")
        ctx.metric("MAE", M.mean_absolute_error(y_test, pred), "typical miss")
        ctx.metric("RMSE", float(np.sqrt(M.mean_squared_error(y_test, pred))), "punishes big misses")
        ctx.scatter("Predicted against actual", y_test, pred, x_label="Actual", y_label="Predicted", diagonal=True)
        return
    ctx.metric("Accuracy", M.accuracy_score(y_test, pred), "share of rows predicted correctly")
    ctx.metric("F1 score", M.f1_score(y_test, pred, average="macro", zero_division=0), "average over classes")
    ctx.metric("Recall", M.recall_score(y_test, pred, average="macro", zero_division=0), "average over classes")
    ctx.metric("Precision", M.precision_score(y_test, pred, average="macro", zero_division=0), "average over classes")
    if proba is not None and classes is not None and len(classes) == 2 and len(np.unique(y_test)) == 2:
        ctx.metric("ROC AUC", M.roc_auc_score(np.asarray(y_test) == classes[1], proba[:, 1]), "0.5 is guessing")
    labels = sorted(set(map(str, y_test)) | set(map(str, pred)))
    cm = M.confusion_matrix(y_test, pred, labels=labels)
    frame = pd.DataFrame(cm, columns=[f"predicted {v}" for v in labels])
    frame.insert(0, "actual", labels)
    ctx.table("Confusion matrix", frame, rows=50)


def fit_and_report(ctx, model, kind, X_train, X_test, y_train, y_test):
    ctx.progress(0.35, f"Training on {len(y_train):,} rows")
    model.fit(X_train, y_train)
    ctx.progress(0.75, "Testing")
    pred = model.predict(X_test)
    proba = classes = None
    if kind == "classification":
        classes = list(getattr(model, "classes_", []))
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
            except (AttributeError, ValueError):
                proba = None
    score(ctx, kind, y_test, pred, proba, classes)
    ctx.metric("Rows: trained / tested", f"{len(y_train):,} / {len(y_test):,}")
    out = X_test.copy()
    out["actual"], out["predicted"] = y_test, pred
    ctx.save_csv("test_predictions.csv", out)
    ctx.table("First test predictions", out[["actual", "predicted"]], rows=10)
    ctx.save_model(model)
    return pred


def supervised(ctx, make, kind, scale="standard", counts=False, max_train=None, numeric_steps=(), prepare=True):
    """`make(kind, y_train)` returns the estimator. The preprocessing is learned on the training rows only."""
    from sklearn.pipeline import Pipeline
    X, y, num, cat, text, kind = load_xy(ctx, ctx.opt("task") or kind)
    X_train, X_test, y_train, y_test = split(ctx, X, y, kind)
    X_train, y_train = cap(ctx, X_train, y_train, max_train)
    ctx.rows = len(y_train)
    estimator = make(kind, y_train)
    model = (Pipeline([("prepare", make_preprocessor(num, cat, text, scale, counts, numeric_steps)),
                       ("model", estimator)]) if prepare else estimator)
    fit_and_report(ctx, model, kind, X_train, X_test, y_train, y_test)
    return model, X_train, kind


def coefficients(ctx, model, title="Weights the model learned"):
    try:
        names = model.named_steps["prepare"].get_feature_names_out()
        est = model.named_steps["model"]
        coef = np.ravel(est.coef_ if not hasattr(est, "regressor_") else est.regressor_.coef_)
    except (AttributeError, KeyError):
        return
    if len(coef) != len(names):
        return
    order = np.argsort(-np.abs(coef))[:12]
    ctx.bars(title, [str(names[i]).split("__", 1)[-1] for i in order], coef[order])


# ------------------------------------------------------------------ regression
@register("simple_linear", "Simple Linear Regression", "Regression", "table",
          params=(COMMON[0], Param("feature", "The one input column (empty = best related)", None, "column"), COMMON[2]),
          note="A straight line from one number column to the target.")
def simple_linear(ctx):
    from sklearn.linear_model import LinearRegression
    X, y, num, _, _, _ = load_xy(ctx, "regression")
    if not num:
        raise DataError("Simple linear regression needs at least one number column as input.")
    X_train, X_test, y_train, y_test = split(ctx, X[num], y, "regression")
    chosen = ctx.options.get("feature")
    if chosen:
        if chosen not in num:
            raise DataError(f"'{chosen}' is not a number input column.")
    else:
        corr = X_train.corrwith(y_train).abs()
        if corr.isna().all():
            raise DataError("No number column changes together with the target.")
        chosen = corr.idxmax()
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    model = Pipeline([("fill", SimpleImputer(strategy="median")), ("model", LinearRegression())])
    fit_and_report(ctx, model, "regression", X_train[[chosen]], X_test[[chosen]], y_train, y_test)
    line = model.named_steps["model"]
    ctx.metric("Line", f"y = {line.coef_[0]:.6g} × {chosen} + {line.intercept_:.6g}")


@register("multiple_linear", "Multiple Linear Regression", "Regression", "table", params=COMMON,
          note="Ordinary least squares on all input columns.")
def multiple_linear(ctx):
    from sklearn.linear_model import LinearRegression
    model, *_ = supervised(ctx, lambda k, y: LinearRegression(), "regression")
    coefficients(ctx, model)


@register("polynomial", "Polynomial Regression", "Regression", "table",
          params=COMMON + (Param("degree", "Degree", 2, "int", low=2, high=4),),
          note="Powers and products of the number columns, then a lightly regularised line.")
def polynomial(ctx):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    X, y, num, cat, text, _ = load_xy(ctx, "regression")
    if not num:
        raise DataError("Polynomial regression needs at least one number column as input.")
    X_train, X_test, y_train, y_test = split(ctx, X, y, "regression")
    degree = ctx.opt("degree")
    most = {2: 20, 3: 10, 4: 6}[degree]
    if len(num) > most:
        best = X_train[num].corrwith(y_train).abs().fillna(0).sort_values(ascending=False).index[:most]
        ctx.note(f"Degree {degree} uses the {most} number columns most related to the target.")
        num = list(best)
    X_train, X_test = X_train[num + cat + text], X_test[num + cat + text]
    steps = [("scale0", StandardScaler()), ("powers", PolynomialFeatures(degree, include_bias=False))]
    model = Pipeline([("prepare", make_preprocessor(num, cat, text, "standard", numeric_steps=steps)),
                      ("model", Ridge(alpha=1.0))])
    fit_and_report(ctx, model, "regression", X_train, X_test, y_train, y_test)


def linear_penalty(id, name, note, make, params=()):
    @register(id, name, "Regression", "table", params=COMMON + params, note=note)
    def fn(ctx):
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.preprocessing import StandardScaler
        # the target is scaled too, so the penalty strength means the same for prices and for percentages
        model, *_ = supervised(ctx, lambda k, y: TransformedTargetRegressor(make(ctx), transformer=StandardScaler()),
                               "regression")
        coefficients(ctx, model)
        est = model.named_steps["model"].regressor_
        if hasattr(est, "alpha_"):
            ctx.metric("Penalty strength chosen", float(est.alpha_), "picked by cross-validation on training rows")
        if hasattr(est, "l1_ratio_"):
            ctx.metric("L1 share chosen", float(est.l1_ratio_))
        if id in ("lasso", "elasticnet"):
            ctx.metric("Inputs switched off", int(np.sum(np.ravel(est.coef_) == 0)), f"of {np.size(est.coef_)}")


def _ridge(ctx):
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=np.logspace(-3, 3, 25))


def _lasso(ctx):
    from sklearn.linear_model import LassoCV
    return LassoCV(cv=5, random_state=SEED, max_iter=20000)


def _enet(ctx):
    from sklearn.linear_model import ElasticNetCV
    return ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0], cv=5, random_state=SEED, max_iter=20000)


linear_penalty("ridge", "Ridge Regression", "Linear model with an L2 penalty.", _ridge)
linear_penalty("lasso", "Lasso Regression", "Linear model with an L1 penalty; drops weak columns.", _lasso)
linear_penalty("elasticnet", "Elastic Net", "L1 and L2 penalties together.", _enet)

DEPTH = (Param("max_depth", "Deepest level (0 = no limit)", 0, "int", low=0, high=100),
         Param("min_leaf", "Smallest number of rows in a leaf", 3, "int", low=1))


@register("tree_regressor", "Decision Tree Regressor", "Regression", "table", params=COMMON + DEPTH,
          note="Splits the rows into groups and predicts each group's average.")
def tree_regressor(ctx):
    from sklearn.tree import DecisionTreeRegressor
    model, *_ = supervised(ctx, lambda k, y: DecisionTreeRegressor(
        max_depth=ctx.opt("max_depth") or None, min_samples_leaf=ctx.opt("min_leaf"), random_state=SEED),
        "regression", scale=None)
    ctx.metric("Leaves", int(model.named_steps["model"].get_n_leaves()))


KERNEL = (Param("kernel", "Kernel", "rbf", "choice", ("rbf", "linear", "poly")), Param("C", "C", 1.0, "float", low=1e-4))


@register("svr", "SVR (Support Vector Regression)", "Regression", "table", params=COMMON + KERNEL,
          note="Inputs and target are scaled first.")
def svr(ctx):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    supervised(ctx, lambda k, y: TransformedTargetRegressor(SVR(kernel=ctx.opt("kernel"), C=ctx.opt("C")),
                                                            transformer=StandardScaler()),
               "regression", max_train=15000)


# ------------------------------------------------------------------ classification
@register("logistic", "Logistic Regression", "Classification", "table",
          params=COMMON + (Param("C", "C (smaller = stronger penalty)", 1.0, "float", low=1e-4),))
def logistic(ctx):
    from sklearn.linear_model import LogisticRegression
    supervised(ctx, lambda k, y: LogisticRegression(C=ctx.opt("C"), max_iter=3000), "classification")


@register("knn", "k-Nearest Neighbours (k-NN)", "Classification", "table",
          params=COMMON + (Param("k", "Neighbours (k)", 5, "int", low=1, high=200),),
          note="Inputs are scaled, because it measures distances.")
def knn(ctx):
    from sklearn.neighbors import KNeighborsClassifier
    supervised(ctx, lambda k, y: KNeighborsClassifier(n_neighbors=min(ctx.opt("k"), len(y)), weights="distance"),
               "classification", max_train=50000)


@register("nb_gaussian", "Naive Bayes (Gaussian)", "Classification", "table", params=COMMON,
          note="Treats every number column as a bell curve.")
def nb_gaussian(ctx):
    from sklearn.naive_bayes import GaussianNB
    supervised(ctx, lambda k, y: GaussianNB(), "classification")


@register("nb_multinomial", "Naive Bayes (Multinomial)", "Classification", "table", params=COMMON,
          note="Needs counts or values of zero and above: numbers are scaled to 0–1, text is counted.")
def nb_multinomial(ctx):
    from sklearn.naive_bayes import MultinomialNB
    supervised(ctx, lambda k, y: MultinomialNB(), "classification", scale="minmax", counts=True)


@register("nb_bernoulli", "Naive Bayes (Bernoulli)", "Classification", "table", params=COMMON,
          note="Works on yes/no inputs: numbers become 'above average or not', words 'present or not'.")
def nb_bernoulli(ctx):
    from sklearn.naive_bayes import BernoulliNB
    supervised(ctx, lambda k, y: BernoulliNB(binarize=0.0), "classification", scale="standard", counts=True)


@register("svm", "SVM (Support Vector Machine)", "Classification", "table", params=COMMON + KERNEL,
          note="Inputs are scaled first.")
def svm(ctx):
    from sklearn.svm import SVC
    supervised(ctx, lambda k, y: SVC(kernel=ctx.opt("kernel"), C=ctx.opt("C"), random_state=SEED),
               "classification", max_train=15000)


@register("cart", "Decision Tree (CART)", "Classification", "table", params=COMMON + DEPTH,
          note="Two-way splits chosen by Gini impurity (scikit-learn).")
def cart(ctx):
    from sklearn.tree import DecisionTreeClassifier
    model, *_ = supervised(ctx, lambda k, y: DecisionTreeClassifier(
        criterion="gini", max_depth=ctx.opt("max_depth") or None, min_samples_leaf=ctx.opt("min_leaf"),
        random_state=SEED), "classification", scale=None)
    ctx.metric("Leaves", int(model.named_steps["model"].get_n_leaves()))


# ------------------------------------------------------------------ ensembles
class NumberedLabels(ClassifierMixin, BaseEstimator):
    """For libraries that want classes written as 0, 1, 2, ..."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_, codes = np.unique(np.asarray(y).astype(str), return_inverse=True)
        self.estimator.fit(X, codes)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.asarray(self.estimator.predict(X)).astype(int).ravel()]


TREES = (Param("trees", "Number of trees", 200, "int", low=10, high=3000),)


def ensemble(id, name, note, make, params=TREES, libs=(), scale=None, max_train=None):
    @register(id, name, "Ensemble", "table", params=COMMON + TASK + params, libs=libs, note=note)
    def fn(ctx):
        supervised(ctx, lambda kind, y: make(ctx, kind), "auto", scale=scale, max_train=max_train)


def _forest(ctx, kind):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    cls = RandomForestRegressor if kind == "regression" else RandomForestClassifier
    return cls(n_estimators=ctx.opt("trees"), random_state=SEED, n_jobs=-1)


def _ada(ctx, kind):
    from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
    from sklearn.tree import DecisionTreeRegressor
    if kind == "regression":
        return AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=ctx.opt("trees"), random_state=SEED)
    return AdaBoostClassifier(n_estimators=ctx.opt("trees"), random_state=SEED)


def _gbm(ctx, kind):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    cls = GradientBoostingRegressor if kind == "regression" else GradientBoostingClassifier
    return cls(n_estimators=ctx.opt("trees"), random_state=SEED)


def _xgb(ctx, kind):
    xgb = library("xgboost", "XGBoost")
    opts = dict(n_estimators=ctx.opt("trees"), learning_rate=0.1, random_state=SEED, n_jobs=-1)
    opts.update(ctx.boost_options("xgboost", ctx.rows))
    return xgb.XGBRegressor(**opts) if kind == "regression" else NumberedLabels(xgb.XGBClassifier(**opts))


def _lgbm(ctx, kind):
    lgb = library("lightgbm", "LightGBM")
    opts = dict(n_estimators=ctx.opt("trees"), learning_rate=0.1, random_state=SEED, n_jobs=-1, verbosity=-1)
    opts.update(ctx.boost_options("lightgbm", ctx.rows))
    return lgb.LGBMRegressor(**opts) if kind == "regression" else NumberedLabels(lgb.LGBMClassifier(**opts))


def _cat(ctx, kind):
    cb = library("catboost", "CatBoost")
    opts = dict(iterations=ctx.opt("trees"), random_seed=SEED, verbose=False, allow_writing_files=False)
    opts.update(ctx.boost_options("catboost", ctx.rows))
    return cb.CatBoostRegressor(**opts) if kind == "regression" else NumberedLabels(cb.CatBoostClassifier(**opts))


def _stack(ctx, kind):
    from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, StackingClassifier,
                                  StackingRegressor)
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    if kind == "regression":
        return StackingRegressor([("forest", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
                                  ("ridge", RidgeCV()), ("knn", KNeighborsRegressor(5))],
                                 final_estimator=RidgeCV(), cv=5)
    return StackingClassifier([("forest", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)),
                               ("logistic", LogisticRegression(max_iter=3000)), ("knn", KNeighborsClassifier(5))],
                              final_estimator=LogisticRegression(max_iter=3000), cv=3)


ensemble("random_forest", "Random Forest", "Many trees on random parts of the data, averaged.", _forest)
ensemble("adaboost", "AdaBoost", "Small trees, each correcting the rows the earlier ones got wrong.", _ada)
ensemble("gbm", "Gradient Boosting (GBM)", "scikit-learn's gradient boosting machine.", _gbm, max_train=50000)
ensemble("xgboost", "XGBoost", "The XGBoost library.", _xgb, libs=("xgboost",))
ensemble("lightgbm", "LightGBM", "The LightGBM library.", _lgbm, libs=("lightgbm",))
ensemble("catboost", "CatBoost", "The CatBoost library.", _cat, libs=("catboost",))
ensemble("stacking", "Stacking", "Random forest, a linear model and k-NN, combined by a second model.", _stack,
         params=(), scale="standard", max_train=30000)


# ------------------------------------------------------------------ deep learning on tables
@register("perceptron", "Perceptron", "Deep learning", "table", params=COMMON,
          note="A single artificial neuron (one per class). Classification only.")
def perceptron(ctx):
    from sklearn.linear_model import Perceptron
    supervised(ctx, lambda k, y: Perceptron(random_state=SEED, max_iter=1000), "classification")


@register("mlp", "MLP (Multi-layer Perceptron)", "Deep learning", "table",
          params=COMMON + TASK + (Param("layers", "Hidden layer sizes", "64,32", "text"),
                                  Param("epochs", "Most passes over the data", 300, "int", low=10, high=3000)),
          note="A small neural network (scikit-learn).")
def mlp(ctx):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler
    try:
        layers = tuple(int(v) for v in str(ctx.opt("layers")).replace(";", ",").split(",") if v.strip())
    except ValueError:
        raise DataError("Hidden layer sizes look like: 64,32") from None
    if not layers or min(layers) < 1:
        raise DataError("Hidden layer sizes look like: 64,32")

    def make(kind, y):
        opts = dict(hidden_layer_sizes=layers, max_iter=ctx.opt("epochs"), random_state=SEED,
                    early_stopping=len(y) > 500, n_iter_no_change=15)
        if kind == "regression":
            return TransformedTargetRegressor(MLPRegressor(**opts), transformer=StandardScaler())
        return MLPClassifier(**opts)
    model, _, kind = supervised(ctx, make, "auto")
    net = model.named_steps["model"]
    net = net.regressor_ if kind == "regression" else net
    ctx.lines("Training loss", {"loss": list(enumerate(net.loss_curve_, 1))}, x_label="Epoch", y_label="Loss")
