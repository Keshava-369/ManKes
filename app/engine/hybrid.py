"""Combine several algorithms into one model, test it, and write the code.

The model-building lines the app runs are the very lines it writes into hybrid_model.py, so the
script reproduces what was tested. Every line comes from the fixed table below; nothing the user
or an AI types is ever executed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SVM_ROWS = 20_000
CONSENSUS_ROWS = 10_000

# key: (shown name, needs scaled input, regression (import, code), classification (import, code))
MODELS = {
    "linear": ("Linear / Logistic", True,
               ("from sklearn.linear_model import Ridge", "Ridge()"),
               ("from sklearn.linear_model import LogisticRegression", "LogisticRegression(max_iter=3000)")),
    "rf": ("Random Forest", False,
           ("from sklearn.ensemble import RandomForestRegressor",
            "RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)"),
           ("from sklearn.ensemble import RandomForestClassifier",
            "RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)")),
    "hgb": ("Gradient Boosting", False,
            ("from sklearn.ensemble import HistGradientBoostingRegressor",
             "HistGradientBoostingRegressor(random_state=42)"),
            ("from sklearn.ensemble import HistGradientBoostingClassifier",
             "HistGradientBoostingClassifier(random_state=42)")),
    "et": ("Extra Trees", False,
           ("from sklearn.ensemble import ExtraTreesRegressor",
            "ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)"),
           ("from sklearn.ensemble import ExtraTreesClassifier",
            "ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1)")),
    "tree": ("Decision Tree", False,
             ("from sklearn.tree import DecisionTreeRegressor", "DecisionTreeRegressor(min_samples_leaf=5, random_state=42)"),
             ("from sklearn.tree import DecisionTreeClassifier", "DecisionTreeClassifier(min_samples_leaf=5, random_state=42)")),
    "knn": ("K-Nearest Neighbours", True,
            ("from sklearn.neighbors import KNeighborsRegressor", "KNeighborsRegressor()"),
            ("from sklearn.neighbors import KNeighborsClassifier", "KNeighborsClassifier()")),
    "svm": ("Support Vector Machine", True,
            ("from sklearn.svm import SVR", "SVR()"),
            ("from sklearn.svm import SVC\nfrom sklearn.calibration import CalibratedClassifierCV",
             "CalibratedClassifierCV(SVC(random_state=42), ensemble=False)")),
    "mlp": ("Neural Network (MLP)", True,
            ("from sklearn.neural_network import MLPRegressor",
             "MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)"),
            ("from sklearn.neural_network import MLPClassifier",
             "MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)")),
    "nb": ("Naive Bayes", False, None,
           ("from sklearn.naive_bayes import GaussianNB", "GaussianNB()")),
}
CLUSTERERS = {
    "kmeans": ("K-Means", "from sklearn.cluster import KMeans", "KMeans(n_clusters=K, n_init=10, random_state=42)"),
    "gmm": ("Gaussian Mixture", "from sklearn.mixture import GaussianMixture", "GaussianMixture(n_components=K, random_state=42)"),
    "agglo": ("Hierarchical", "from sklearn.cluster import AgglomerativeClustering", "AgglomerativeClustering(n_clusters=K)"),
    "birch": ("BIRCH", "from sklearn.cluster import Birch", "Birch(n_clusters=K, threshold=0.3)"),
}
METHODS = {"stack": "Stacking (a final model learns how to mix them)", "average": "Voting (all have an equal say)",
           "weighted": "Weighted voting (better ones have more say)"}


def options(task: str, kind: str, target: str | None) -> dict:
    """What can be combined for the current task, for the screen."""
    if task == "Clustering":
        return {"available": True, "mode": "clustering", "models": [{"key": k, "name": v[0]} for k, v in CLUSTERERS.items()],
                "methods": [], "default": ["kmeans", "gmm", "agglo"]}
    if kind not in ("regression", "classification") or not target:
        return {"available": False, "reason": "Combining works for regression, classification and clustering."}
    keys = [k for k, v in MODELS.items() if (v[2] if kind == "regression" else v[3])]
    return {"available": True, "mode": kind, "models": [{"key": k, "name": MODELS[k][0]} for k in keys],
            "methods": [{"key": k, "name": v} for k, v in METHODS.items()], "default": ["linear", "rf", "hgb"]}


def _estimator(key: str, kind: str) -> tuple[list[str], str]:
    name, scaled, reg, cls = MODELS[key]
    imp, code = reg if kind == "regression" else cls
    imports = imp.split("\n")
    if scaled:
        imports += ["from sklearn.pipeline import make_pipeline", "from sklearn.preprocessing import StandardScaler"]
        code = f"make_pipeline(StandardScaler(), {code})"
    if kind == "regression" and key in ("svm", "mlp"):       # these also need the target scaled
        imports += ["from sklearn.compose import TransformedTargetRegressor",
                    "from sklearn.preprocessing import StandardScaler"]
        code = f"TransformedTargetRegressor(regressor={code}, transformer=StandardScaler())"
    return imports, code


def model_code(keys: list[str], kind: str, method: str, pca: bool, clusters: bool, folds: int) -> tuple[list[str], str]:
    """(import lines, code that defines `base` and `model`)."""
    imports, lines = [], []
    for k in keys:
        imp, code = _estimator(k, kind)
        imports += imp
        lines.append(f"    ({k!r}, {code}),")
    block = "# The algorithms being combined\nbase = [\n" + "\n".join(lines) + "\n]\n\n"
    cap = "Regressor" if kind == "regression" else "Classifier"
    soft = "" if kind == "regression" else ", voting='soft'"
    if method == "stack":
        final = ("from sklearn.linear_model import RidgeCV", "RidgeCV()") if kind == "regression" else \
                ("from sklearn.linear_model import LogisticRegression", "LogisticRegression(max_iter=3000)")
        imports += [f"from sklearn.ensemble import Stacking{cap}", final[0]]
        block += ("# Stacking: a final model learns how much to trust each one\n"
                  f"model = Stacking{cap}(estimators=base, final_estimator={final[1]}, cv={folds})\n")
    elif method == "weighted":
        imports += [f"from sklearn.ensemble import Voting{cap}", "from sklearn.model_selection import cross_val_score"]
        scoring = "r2" if kind == "regression" else "balanced_accuracy"
        block += ("# Weights come from cross-validation on the training rows only\n"
                  f"scores = [cross_val_score(m, X_train, y_train, cv={folds}, scoring='{scoring}').mean() for _, m in base]\n"
                  "weights = [max(s, 0.01) ** 4 for s in scores]\n"
                  f"model = Voting{cap}(estimators=base, weights=weights{soft})\n")
    else:
        imports += [f"from sklearn.ensemble import Voting{cap}"]
        block += f"# Voting: the average of all of them\nmodel = Voting{cap}(estimators=base{soft})\n"
    if pca or clusters:
        imports += ["from sklearn.pipeline import make_pipeline", "from sklearn.preprocessing import StandardScaler"]
        parts = []
        if pca:
            imports += ["from sklearn.decomposition import PCA"]
            parts.append("('pca', make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=42)))")
        if clusters:
            imports += ["from sklearn.cluster import KMeans"]
            if not pca:
                parts.append("('original', 'passthrough')")
            parts.append("('cluster_distances', make_pipeline(StandardScaler(), "
                         "KMeans(n_clusters=5, n_init=10, random_state=42)))")
        imports += ["from sklearn.pipeline import FeatureUnion"]
        what = " and ".join([w for w, on in (("PCA (fewer, combined columns)", pca),
                                             ("K-Means distances (extra columns)", clusters)) if on])
        block += (f"\n# Before the models: {what}\n"
                  "features = FeatureUnion([\n    " + ",\n    ".join(parts) + ",\n])\n"
                  "model = make_pipeline(features, model)\n")
    return list(dict.fromkeys(imports)), block


def _scores(kind: str, y_true, pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, recall_score
    if kind == "regression":
        return {"score": float(r2_score(y_true, pred)), "mae": float(mean_absolute_error(y_true, pred))}
    return {"score": float(accuracy_score(y_true, pred)),
            "f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, pred, average="macro", zero_division=0))}


def _check_numeric(X: pd.DataFrame):
    text = [c for c in X.columns if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
    if text:
        raise ValueError(f"These columns are still text: {', '.join(map(str, text[:4]))}. "
                         "Tick the encoding steps in step 5 and apply again.")
    if X.isna().any().any():
        raise ValueError("The data still has gaps. Tick the fill steps in step 4 or 5 and apply again.")


def combine_supervised(train: pd.DataFrame, test: pd.DataFrame, target: str, kind: str, keys: list[str],
                       method: str, pca: bool, clusters: bool, progress=None) -> dict:
    from sklearn.base import clone
    keys = [k for k in dict.fromkeys(keys) if k in MODELS and (MODELS[k][2 if kind == "regression" else 3])]
    if not 2 <= len(keys) <= 5:
        raise ValueError("Choose between 2 and 5 algorithms.")
    method = method if method in METHODS else "stack"
    X_train, y_train = train.drop(columns=[target]), train[target]
    X_test, y_test = test.drop(columns=[target]), test[target]
    _check_numeric(pd.concat([X_train, X_test]))
    folds = 5
    if kind == "classification":
        smallest = int(y_train.value_counts().min())
        if y_train.nunique() < 2 or smallest < 2:
            raise ValueError("Every class needs at least 2 training rows to combine models.")
        folds = max(2, min(5, smallest))
    notes = []
    if "svm" in keys and len(X_train) > SVM_ROWS:
        idx = X_train.sample(SVM_ROWS, random_state=42).index
        X_train, y_train = X_train.loc[idx], y_train.loc[idx]
        notes.append(f"SVM is very slow on large data, so the test here used {SVM_ROWS:,} training rows. "
                     "The script uses all rows and can take hours; remove SVM if that is too slow.")
    imports, block = model_code(keys, kind, method, pca, clusters, folds)
    space = {"X_train": X_train, "y_train": y_train}
    if progress:
        progress(0.1, "Building the combined model")
    exec("\n".join(imports) + "\n" + block, space)  # noqa: S102 - fixed text from this module only
    model, base = space["model"], space["base"]

    alone = []
    for i, (key, est) in enumerate(base):
        if progress:
            progress(0.15 + 0.5 * i / len(base), f"Testing {MODELS[key][0]} alone")
        m = clone(est)
        if pca or clusters:
            from sklearn.pipeline import make_pipeline
            m = make_pipeline(clone(space["features"]), m)
        alone.append({"key": key, "name": MODELS[key][0], **_scores(kind, y_test, m.fit(X_train, y_train).predict(X_test))})
    if progress:
        progress(0.7, "Testing the combined model")
    combined = _scores(kind, y_test, model.fit(X_train, y_train).predict(X_test))

    best = max(alone, key=lambda r: r["score"])
    gain = combined["score"] - best["score"]
    label = "R²" if kind == "regression" else "accuracy"
    if gain > 0.005:
        verdict = f"Combining helped: {label} is {gain:.3f} higher than the best single model ({best['name']})."
    elif gain < -0.005:
        verdict = (f"Combining did not help: {best['name']} alone scores {-gain:.3f} higher. "
                   "Use that one model, or try another mix.")
    else:
        verdict = f"Combining gives about the same result as {best['name']} alone. The single model is simpler."
    if len(X_test) < 100:
        verdict += f" There are only {len(X_test)} test rows, so small differences are chance."

    names = " + ".join(MODELS[k][0] for k in keys)
    report = (['print("R2 :", r2_score(y_test, pred))', 'print("MAE:", mean_absolute_error(y_test, pred))']
              if kind == "regression" else
              ['print("Accuracy:", accuracy_score(y_test, pred))', 'print(classification_report(y_test, pred))'])
    metric_import = ("from sklearn.metrics import r2_score, mean_absolute_error" if kind == "regression"
                     else "from sklearn.metrics import accuracy_score, classification_report")
    script = ("# Generated by ManKas: " + names + " combined into one model.\n"
              "# Run it in this folder. The data is already preprocessed.\n"
              + "\n".join(["import pandas as pd", *imports, metric_import]) + "\n\n"
              "train, test = pd.read_csv('train.csv'), pd.read_csv('test.csv')\n"
              f"X_train, y_train = train.drop(columns=[{target!r}]), train[{target!r}]\n"
              f"X_test, y_test = test.drop(columns=[{target!r}]), test[{target!r}]\n\n"
              + block +
              "\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)\n" + "\n".join(report) + "\n")
    return {"mode": kind, "metric": "R²" if kind == "regression" else "Accuracy", "alone": alone,
            "combined": {"name": f"Combined ({METHODS[method].split(' (')[0].lower()})", **combined},
            "verdict": verdict, "script": script, "notes": notes, "test_rows": len(X_test)}


def _align(reference: np.ndarray, other: np.ndarray, k: int) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment
    table = np.zeros((k, k), dtype=int)
    np.add.at(table, (other, reference), 1)
    rows, cols = linear_sum_assignment(-table)
    return cols[np.argsort(rows)][other]


def combine_clusters(df: pd.DataFrame, keys: list[str], pca: bool, progress=None) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    keys = [k for k in dict.fromkeys(keys) if k in CLUSTERERS]
    if not 2 <= len(keys) <= 4:
        raise ValueError("Choose between 2 and 4 clustering algorithms.")
    _check_numeric(df)
    if len(df) < 20:
        raise ValueError("Clustering needs at least 20 rows.")
    notes = []
    part = df
    if len(df) > CONSENSUS_ROWS:
        part = df.sample(CONSENSUS_ROWS, random_state=42)
        notes.append(f"Tested on {CONSENSUS_ROWS:,} sampled rows. The script uses all rows"
                     + (", and hierarchical clustering then needs a lot of memory." if "agglo" in keys else "."))
    X = StandardScaler().fit_transform(part)
    if pca:
        X = PCA(n_components=0.95, random_state=42).fit_transform(X)
    if progress:
        progress(0.15, "Choosing the number of groups")
    tried = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X),
                                 sample_size=min(len(X), 3000), random_state=42) for k in range(2, 9)}
    k = max(tried, key=tried.get)

    imports = ["import numpy as np", "import pandas as pd", "from scipy.optimize import linear_sum_assignment",
               "from sklearn.preprocessing import StandardScaler", "from sklearn.metrics import silhouette_score"]
    imports += [CLUSTERERS[c][1] for c in keys]
    if pca:
        imports.append("from sklearn.decomposition import PCA")
    block = (f"K = {k}  # number of groups\n"
             + "models = {\n" + "".join(f"    {c!r}: {CLUSTERERS[c][2]},\n" for c in keys) + "}\n"
             "found = {name: m.fit_predict(X) for name, m in models.items()}\n\n\n"
             "def align(reference, other):\n"
             "    \"\"\"Give the same group the same number in both results.\"\"\"\n"
             "    table = np.zeros((K, K), dtype=int)\n"
             "    np.add.at(table, (other, reference), 1)\n"
             "    rows, cols = linear_sum_assignment(-table)\n"
             "    return cols[np.argsort(rows)][other]\n\n\n"
             "first = next(iter(found.values()))\n"
             "votes = np.array([align(first, labels) for labels in found.values()])\n"
             "labels = np.array([np.bincount(column, minlength=K).argmax() for column in votes.T])\n")
    space = {"X": X}
    exec("import numpy as np\nfrom scipy.optimize import linear_sum_assignment\n"  # noqa: S102 - fixed text only
         + "\n".join(CLUSTERERS[c][1] for c in keys) + "\n" + block, space)

    def sil(labels):
        return float(silhouette_score(X, labels, sample_size=min(len(X), 3000), random_state=42)) \
            if len(set(labels)) > 1 else 0.0
    alone = [{"key": c, "name": CLUSTERERS[c][0], "score": sil(space["found"][c])} for c in keys]
    combined = sil(space["labels"])
    agree = float(np.mean([np.mean(v == space["labels"]) for v in space["votes"]]))
    best = max(alone, key=lambda r: r["score"])
    verdict = (f"The algorithms agree on {agree:.0%} of rows. "
               + ("The combined grouping separates the groups at least as well as any single one."
                  if combined >= best["score"] - 0.005 else
                  f"{best['name']} alone separates the groups more clearly."))
    prep = "df = pd.read_csv('cleaned_data.csv')\nX = StandardScaler().fit_transform(df)\n"
    if pca:
        prep += "X = PCA(n_components=0.95, random_state=42).fit_transform(X)\n"
    script = ("# Generated by ManKas: " + " + ".join(CLUSTERERS[c][0] for c in keys)
              + " combined by majority vote.\n" + "\n".join(dict.fromkeys(imports)) + "\n\n" + prep + "\n" + block
              + "\ndf['cluster'] = labels\ndf.to_csv('clustered_data.csv', index=False)\n"
              "print(df['cluster'].value_counts())\n"
              "print('Silhouette:', silhouette_score(X, labels, sample_size=min(len(X), 3000), random_state=42))\n")
    return {"mode": "clustering", "metric": "Silhouette", "alone": alone,
            "combined": {"name": "Combined (majority vote)", "score": combined}, "groups": k,
            "verdict": verdict, "script": script, "notes": notes, "test_rows": len(X)}
