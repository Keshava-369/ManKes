"""Runs every algorithm on a small sample, then its exported run.py, and writes the Passed/Failed table.

    python tests/test_algorithms.py                 all of them
    python tests/test_algorithms.py Regression SVR  only these categories or ids

An algorithm is only "Passed" when it ran here, its result passed the check for its pattern, and the
exported run.py repeated it. Missing libraries are "Not tested" - never "Passed".
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import algo_samples
from algorithms import REGISTRY
from algorithms.runner import run


def m(result, label):
    for x in result["metrics"]:
        if x["label"] == label:
            return x["value"]
    raise AssertionError(f"no '{label}' metric in {[x['label'] for x in result['metrics']]}")


def atleast(label, value):
    def check(r, _):
        assert m(r, label) is not None and m(r, label) >= value, f"{label} = {m(r, label)}, expected >= {value}"
        return f"{label} {m(r, label):.3f}"
    return check


def atmost(label, value):
    def check(r, _):
        assert m(r, label) is not None and m(r, label) <= value, f"{label} = {m(r, label)}, expected <= {value}"
        return f"{label} {m(r, label):.3f}"
    return check


REG = dict(files={"data": "regression"}, options={"target": "price"})
CLS = dict(files={"data": "classification"}, options={"target": "grade"})
SEMI = dict(files={"data": "semi"}, options={"target": "grade"})
BLOBS = dict(files={"data": "blobs"}, options={"exclude": "segment", "target": "segment"})
ANOM = dict(files={"data": "anomaly"}, options={"target": "is_odd", "contamination": 0.05})
TS = dict(files={"data": "sequence"}, options={"value": "sales", "date": "date"})
NET = dict(files={"data": "sequence"}, options={"value": "sales", "date": "date", "epochs": 60})
GRID = dict(files={}, options={"environment": "frozen-lake", "episodes": 4000})
DEEP_RL = dict(files={}, options={"environment": "CartPole-v1", "steps": 20000})
RULES = dict(files={"data": "transactions"}, options={"min_support": 0.1, "min_confidence": 0.6})


def case(base, check, **options):
    return {"files": base["files"], "options": {**base["options"], **options}, "check": check}


def slope_of_x1(r, _):
    slope = float(m(r, "Line").split("=")[1].split("×")[0])
    assert 2.0 < slope < 4.0, f"slope {slope}, the data was made with 3"
    return f"slope {slope:.2f} (made with 3), R² {m(r, 'R²'):.3f}"


def play_tennis(method):
    """Quinlan's own textbook example: the tree must come out exactly as published."""
    import pandas as pd
    from algorithms.trees import InformationTree
    rows = ("sunny hot high weak no,sunny hot high strong no,overcast hot high weak yes,rain mild high weak yes,"
            "rain cool normal weak yes,rain cool normal strong no,overcast cool normal strong yes,"
            "sunny mild high weak no,sunny cool normal weak yes,rain mild normal weak yes,"
            "sunny mild normal strong yes,overcast mild high strong yes,overcast hot normal weak yes,"
            "rain mild high strong no").split(",")
    t = pd.DataFrame([r.split() for r in rows], columns="outlook temp humidity wind play".split())
    tree = InformationTree(method, min_leaf=1).fit(t.drop(columns="play"), t.play)
    assert tree.rules() == ["outlook = overcast  ->  yes", "outlook = rain", "|   wind = strong  ->  no",
                            "|   wind = weak  ->  yes", "outlook = sunny", "|   humidity = high  ->  no",
                            "|   humidity = normal  ->  yes"], tree.rules()


def tree_check(method, value):
    def check(r, _):
        play_tennis(method)
        return atleast("Accuracy", value)(r, _) + ", textbook tree reproduced"
    return check


def eclat_is_exact():
    """Every item set and its share, against a brute-force count."""
    import random
    from itertools import combinations
    from algorithms.association import eclat_sets
    random.seed(3)
    baskets = [frozenset(random.sample("abcdefgh", random.randint(1, 6))) for _ in range(150)]
    brute = {}
    for k in (1, 2, 3, 4):
        for items in combinations("abcdefgh", k):
            share = sum(set(items) <= b for b in baskets) / len(baskets)
            if share >= 0.1:
                brute[frozenset(items)] = share
    assert eclat_sets(baskets, 0.1, 4) == brute, "Eclat differs from the brute-force count"


def eclat_check(r, out):
    eclat_is_exact()
    return rules_found(r, out) + ", item sets equal a brute-force count"


def rules_found(r, out):
    rules = open(os.path.join(out, "rules.csv")).read()
    assert "bread" in rules and "butter" in rules, "the planted bread-butter rule was not found"
    return "found bread -> butter"


def files_exist(*names):
    def check(r, out):
        for n in names:
            assert os.path.exists(os.path.join(out, n)), f"{n} was not written"
        return ", ".join(f"{x['label']} {x['value']}" for x in r["metrics"][:2])
    return check


CASES = {
    "simple_linear": case(REG, slope_of_x1, feature="x1"), "multiple_linear": case(REG, atleast("R²", 0.9)),
    "polynomial": case(REG, atleast("R²", 0.9)), "ridge": case(REG, atleast("R²", 0.9)),
    "lasso": case(REG, atleast("R²", 0.9)), "elasticnet": case(REG, atleast("R²", 0.9)),
    "tree_regressor": case(REG, atleast("R²", 0.6)), "svr": case(REG, atleast("R²", 0.8), C=10),
    "logistic": case(CLS, atleast("Accuracy", 0.8)), "knn": case(CLS, atleast("Accuracy", 0.65)),
    "nb_gaussian": case(CLS, atleast("Accuracy", 0.65)), "nb_multinomial": case(CLS, atleast("Accuracy", 0.45)),
    "nb_bernoulli": case(CLS, atleast("Accuracy", 0.55)), "svm": case(CLS, atleast("Accuracy", 0.8)),
    "cart": case(CLS, atleast("Accuracy", 0.65)), "id3": case(CLS, tree_check("id3", 0.55)),
    "c45": case(CLS, tree_check("c45", 0.65)),
    "random_forest": case(CLS, atleast("Accuracy", 0.75)), "adaboost": case(CLS, atleast("Accuracy", 0.65), trees=100),
    "gbm": case(CLS, atleast("Accuracy", 0.7), trees=100), "xgboost": case(CLS, atleast("Accuracy", 0.7)),
    "lightgbm": case(CLS, atleast("Accuracy", 0.7)), "catboost": case(CLS, atleast("Accuracy", 0.7)),
    "stacking": case(CLS, atleast("Accuracy", 0.75)),
    "perceptron": case(CLS, atleast("Accuracy", 0.65)), "mlp": case(CLS, atleast("Accuracy", 0.75)),
    "kmeans": case(BLOBS, atleast("Silhouette", 0.6)), "agglomerative": case(BLOBS, atleast("Silhouette", 0.6)),
    "dbscan": case(BLOBS, atleast("Silhouette", 0.5)), "hdbscan": case(BLOBS, atleast("Silhouette", 0.5)),
    "gmm": case(BLOBS, atleast("Silhouette", 0.6)),
    "pca": case(BLOBS, atleast("Variance kept", 0.6)), "lda": case(BLOBS, atleast("Accuracy (cross-validated)", 0.9)),
    "tsne": case(BLOBS, atleast("Neighbourhoods kept", 0.8)), "umap": case(BLOBS, atleast("Neighbourhoods kept", 0.8)),
    "apriori": case(RULES, rules_found), "fpgrowth": case(RULES, rules_found), "eclat": case(RULES, eclat_check),
    "self_training": case(SEMI, atleast("Accuracy", 0.6)), "label_propagation": case(SEMI, atleast("Accuracy", 0.55)),
    "self_supervised": case(CLS, atleast("Accuracy", 0.45), labelled_share=0.2),
    "q_learning": case(GRID, atleast("Success rate", 0.9)), "sarsa": case(GRID, atleast("Success rate", 0.8)),
    "dqn": case(DEEP_RL, atleast("Average reward", 40)), "ppo": case(DEEP_RL, atleast("Average reward", 100)),
    "actor_critic": case(DEEP_RL, atleast("Average reward", 40)),
    "cnn": {"files": {"data": "images"}, "options": {"epochs": 12}, "check": atleast("Accuracy", 0.8)},
    "vit": {"files": {"data": "images"}, "options": {"epochs": 30}, "check": atleast("Accuracy", 0.7)},
    "rnn": case(NET, atmost("MAE", 12)), "lstm": case(NET, atmost("MAE", 12)), "gru": case(NET, atmost("MAE", 12)),
    "tcn": case(NET, atmost("MAE", 12)),
    "transformer": {"files": {"data": "text"}, "options": {"text": "review", "target": "feeling", "epochs": 8},
                    "check": atleast("Accuracy", 0.8)},
    "gnn": {"files": {"nodes": "nodes", "edges": "edges"}, "options": {"target": "label"},
            "check": atleast("Accuracy", 0.75)},
    "arima": case(TS, atmost("MAE", 12)), "sarima": case(TS, atmost("MAE", 4)), "holtwinters": case(TS, atmost("MAE", 4)),
    "prophet": case(TS, atmost("MAE", 6)),
    "isolation_forest": case(ANOM, atleast("Recall", 0.8)), "lof": case(ANOM, atleast("Recall", 0.6)),
    "ocsvm": case(ANOM, atleast("Recall", 0.6)), "elliptic": case(ANOM, atleast("Recall", 0.8)),
    "ecod": case(ANOM, atleast("Recall", 0.8)), "copod": case(ANOM, atleast("Recall", 0.8)),
    "deep_svdd": case(ANOM, atleast("Recall", 0.4)),
    "matrix_profile": {"files": {"data": "wave"}, "options": {"value": "reading", "label": "is_odd", "window": 30},
                       "check": atleast("Planted events found", 1.0)},
    "anomaly_transformer": {"files": {"data": "wave"}, "options": {"value": "reading", "label": "is_odd", "epochs": 5},
                            "check": atleast("Planted events found", 1.0)},
    "autoencoder": case(BLOBS, atleast("Variance rebuilt", 0.7)), "vae": case(BLOBS, atmost("Distribution gap (KS)", 0.3)),
    "gan": case(BLOBS, atmost("Distribution gap (KS)", 0.35)), "diffusion": case(BLOBS, atmost("Distribution gap (KS)", 0.3)),
    "bayesian_network": case(CLS, atleast("Accuracy", 0.6)),
    "hmm": {"files": {"data": "states"}, "options": {"columns": ["reading"], "states": 2},
            "check": atleast("Switches between states", 10)},
    "genetic": case(CLS, atleast("Accuracy", 0.7), generations=4, population=10),
    "collaborative": {"files": {"data": "ratings"}, "options": {}, "check": atmost("RMSE", 1.0)},
    "content_based": {"files": {"data": "items", "ratings?": "ratings"}, "options": {},
                      "check": files_exist("recommendations.csv")},
}


TXT = {"files": {"data": "text"}}
LABELLED = {"files": {"data": "text"}, "options": {"text": "review", "target": "feeling"}}
THEMED = {"files": {"data": "themes"}, "options": {"text": "text", "topics": 3, "groups": 3}}


def themes_found(r, out):
    """Each of the three planted themes must land in its own topic or group."""
    import pandas as pd
    name = next(n for n in ("document_topics.csv", "text_groups.csv") if os.path.exists(os.path.join(out, n)))
    got = pd.read_csv(os.path.join(out, name))
    column = "topic" if "topic" in got.columns else "group"
    truth = [i % 3 for i in range(len(got))]
    table = pd.crosstab(pd.Series(truth), got[column])
    purity = table.max(axis=1).sum() / len(got)
    assert purity >= 0.9 and table.idxmax(axis=1).nunique() == 3, f"themes mixed up (purity {purity:.2f})"
    return f"3 planted themes separated (purity {purity:.2f})"


def themes_in_dimensions(r, out):
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import normalize
    got = pd.read_csv(os.path.join(out, "text_vectors.csv"))
    Z = normalize(got.drop(columns="text").to_numpy())
    labels = KMeans(3, n_init=10, random_state=0).fit_predict(Z)
    value = adjusted_rand_score([i % 3 for i in range(len(got))], labels)
    assert value >= 0.8, f"the themes are not separated in the new numbers ({value:.2f})"
    return f"3 planted themes separable (agreement {value:.2f})"


def summary_check(r, out):
    text = open(os.path.join(out, "summaries.csv"), encoding="utf-8").read().lower()
    assert "solar" in text, "the main subject is missing from the summary"
    assert "lunch" not in text and "parrot" not in text, "an off-topic sentence was picked"
    return "kept the central sentences, dropped the off-topic ones"


def keywords_check(r, out):
    import pandas as pd
    got = pd.read_csv(os.path.join(out, "keywords.csv"))
    themes = (("rocket", "planet", "orbit", "galaxy"), ("goal", "match", "striker", "league"),
              ("recipe", "flour", "oven", "butter"))
    hit = sum(any(w in str(k) for w in themes[i % 3]) for i, k in enumerate(got["keywords"]))
    assert hit >= 0.95 * len(got), "keywords miss the theme words"
    return f"theme words among the keywords of {hit} of {len(got)} texts"


def pairs_check(r, out):
    import pandas as pd
    got = pd.read_csv(os.path.join(out, "similar_texts.csv"))
    pairs = {(a, b) for a, b in zip(got.row_a, got.row_b)}
    assert (1, 91) in pairs and (2, 92) in pairs, "a planted duplicate was not found"
    return "both planted duplicates found"


def word_neighbours(r, out):
    import pandas as pd
    assert m(r, "Words learned") >= 10
    return f"{m(r, 'Words learned')} words learned"


CASES.update({
    "tfidf_logistic": {**LABELLED, "check": atleast("Accuracy", 0.9)},
    "tfidf_svm": {**LABELLED, "check": atleast("Accuracy", 0.9)},
    "topic_lda": {**THEMED, "check": themes_found},
    "topic_nmf": {**THEMED, "check": themes_found},
    "text_clustering": {**THEMED, "check": themes_found},
    "lsa": {**THEMED, "check": themes_in_dimensions},
    "textrank": {"files": {"data": "article"}, "options": {"sentences": 3}, "check": summary_check},
    "keywords": {**THEMED, "check": keywords_check},
    "text_similarity": {**THEMED, "check": pairs_check},
    "word2vec": {**THEMED, "check": word_neighbours},
    "vader": {**LABELLED, "check": atleast("Positive", 100)},
})


def test(algo, samples, work):
    """Returns (status, detail). Status is Passed, Failed or Not tested."""
    spec = CASES[algo.id]
    missing = algo.missing()
    out = os.path.join(work, algo.id)
    files = {k.rstrip("?"): samples[v] for k, v in spec["files"].items()}
    options = dict(spec["options"])
    if missing:
        # the clear message, not a crash, is the only thing that can be checked without the library
        try:
            run(algo.id, files, options, out)
        except ValueError as e:
            if "not installed" in str(e):
                return "Not tested", f"needs {', '.join(missing)} (not installed here)"
            return "Failed", f"unclear message without {missing}: {e}"
        except Exception:  # noqa: BLE001
            return "Failed", "crashed without its library:\n" + traceback.format_exc()
        return "Failed", "ran although a library is missing"
    try:
        result = run(algo.id, files, options, out)
        detail = spec["check"](result, out)
        done = subprocess.run([sys.executable, os.path.join(out, "run.py")], capture_output=True, text=True,
                              timeout=900, cwd=tempfile.gettempdir(), env={**os.environ, "PYTHONPATH": ""})
        assert done.returncode == 0, "exported run.py failed:\n" + done.stderr[-1500:]
        with open(os.path.join(out, "rerun", "report.json"), encoding="utf-8") as f:
            again = json.load(f)
        first, second = result["metrics"][0]["value"], again["metrics"][0]["value"]
        if isinstance(first, (int, float)):
            assert abs(first - second) <= max(0.05, abs(first) * 0.25), f"run.py gave {second}, the app {first}"
        return "Passed", detail
    except Exception as e:  # noqa: BLE001
        return "Failed", f"{type(e).__name__}: {e}" if str(e) else traceback.format_exc()[-800:]


def main(only):
    work = tempfile.mkdtemp(prefix="mankas-algos-")
    samples = algo_samples.make_all(os.path.join(work, "samples"))
    missing_cases = [i for i in REGISTRY if i not in CASES]
    assert not missing_cases, f"no test for: {missing_cases}"
    rows = []
    for algo in REGISTRY.values():
        if only and algo.id not in only and algo.category not in only:
            continue
        status, detail = test(algo, samples, work)
        rows.append((algo.category, algo.name, status, detail))
        print(f"{status:10} {algo.category:26} {algo.name:36} {detail}", flush=True)
        shutil.rmtree(os.path.join(work, algo.id), ignore_errors=True)
    counts = {s: sum(r[2] == s for r in rows) for s in ("Passed", "Failed", "Not tested")}
    print("\n" + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    if not only:
        with open(os.path.join(ROOT, "ALGORITHM_TESTS.md"), "w", encoding="utf-8") as f:
            f.write("# Algorithm test results\n\nMade by `python tests/test_algorithms.py`.\n"
                    "Passed = ran on a sample, found the planted pattern, and the exported run.py repeated it.\n\n"
                    "| Category | Algorithm | Result | Detail |\n|---|---|---|---|\n")
            f.writelines(f"| {c} | {n} | {s} | {d.splitlines()[0][:160]} |\n" for c, n, s, d in rows)
    shutil.rmtree(work, ignore_errors=True)
    return 1 if counts["Failed"] else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
