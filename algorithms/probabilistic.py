"""Bayesian network (pgmpy), hidden Markov model (hmmlearn) and a genetic algorithm (DEAP)."""
from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, library, make_preprocessor, read_table, register
from .supervised import COMMON, load_xy, score, split


# ------------------------------------------------------------------ Bayesian network
@register("bayesian_network", "Bayesian Network", "Probabilistic/evolutionary", "table",
          params=COMMON + (Param("bins", "Ranges for each number column", 4, "int", low=2, high=10),
                           Param("parents", "Most parents per column", 3, "int", low=1, high=5)),
          libs=("pgmpy",), note="Learns which columns depend on which, then predicts the chosen one (pgmpy). "
                                "Numbers are cut into ranges.")
def bayesian_network(ctx):
    library("pgmpy", "Bayesian Network")
    logging.getLogger("pgmpy").setLevel(logging.ERROR)
    from pgmpy.causal_discovery import HillClimbSearch
    from pgmpy.models import DiscreteBayesianNetwork
    X, y, num, cat, text, kind = load_xy(ctx, "auto")
    if text:
        ctx.note("Free-text columns were left out.")
    if len(num) + len(cat) > 25:
        raise DataError("A Bayesian network takes up to 25 input columns here. Choose fewer.")
    target = ctx.options["target"]
    data = pd.DataFrame(index=X.index)
    bins = ctx.opt("bins")
    for c in num:
        v = X[c]
        cuts = np.unique(np.nanquantile(v, np.linspace(0, 1, bins + 1)[1:-1]))
        codes = np.searchsorted(cuts, v.to_numpy(float), side="right")
        data[c] = np.where(v.isna(), "missing", pd.Series(codes, index=v.index).map(lambda i: f"r{i + 1}"))
    for c in cat:
        data[c] = X[c].astype(str)
    if kind == "regression":
        cuts = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = [float(y.min()), *cuts, float(y.max())]
        labels = [f"{a:.4g} to {b:.4g}" for a, b in zip(edges[:-1], edges[1:])]
        y = pd.Series([labels[i] for i in np.searchsorted(cuts, y, side="right")], index=y.index)
        ctx.note(f"'{target}' is a number, so the network predicts which of {len(labels)} ranges it falls in.")
    data[target] = y.astype(str)
    data = data.astype(str)
    states = {c: sorted(data[c].unique()) for c in data}
    X_train, X_test, y_train, y_test = split(ctx, data.drop(columns=[target]), data[target], "classification")
    train = X_train.copy()
    train[target] = y_train
    ctx.progress(0.3, "Learning which columns depend on which")
    search = HillClimbSearch(scoring_method="bic-d", max_indegree=ctx.opt("parents"), return_type="dag",
                             show_progress=False)
    search.fit(train)
    model = DiscreteBayesianNetwork(list(search.causal_graph_.edges()))
    model.add_nodes_from(list(train.columns))
    ctx.progress(0.6, "Learning the probabilities")
    model.fit(train, state_names=states)
    ctx.progress(0.75, "Predicting")
    if model.degree(target) == 0:
        ctx.note(f"No column was found to be linked to '{target}', so the most common value is predicted.")
        pred = pd.Series(y_train.mode().iloc[0], index=X_test.index)
    else:
        connected = [c for c in X_test.columns if c in set(model.nodes())]
        pred = model.predict(X_test[connected], n_jobs=1)[target]
    score(ctx, "classification", y_test, np.asarray(pred, str))
    links = pd.DataFrame(list(model.edges()), columns=["from", "to"])
    ctx.metric("Links learned", int(len(links)))
    ctx.table("Links of the network", links, rows=60)
    ctx.save_csv("network_links.csv", links)
    out = X_test.copy()
    out["actual"], out["predicted"] = y_test, np.asarray(pred, str)
    ctx.save_csv("test_predictions.csv", out)
    ctx.save_model(model)


# ------------------------------------------------------------------ hidden Markov model
@register("hmm", "Hidden Markov Model (HMM)", "Probabilistic/evolutionary", "sequence",
          params=(Param("columns", "Number columns observed over time", None, "columns"),
                  Param("states", "Hidden states (0 = choose for me)", 0, "int", low=0, high=20)),
          libs=("hmmlearn",), note="Finds the hidden states behind a series (hmmlearn, Gaussian).")
def hmm(ctx):
    library("hmmlearn", "Hidden Markov Model")
    from hmmlearn.hmm import GaussianHMM
    df = read_table(ctx.files["data"])
    cols = [c for c in (ctx.options.get("columns") or []) if c in df.columns] or \
        [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise DataError("A Hidden Markov Model needs number columns, in time order.")
    values = df[cols].apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both")
    if values.isna().any().any() or len(values) < 30:
        raise DataError("This needs at least 30 time steps of numbers.")
    X = values.to_numpy(float)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    def fit(k):
        return GaussianHMM(n_components=k, covariance_type="diag", n_iter=200, random_state=SEED).fit(X)
    k = ctx.opt("states")
    if not k:
        bic = {}
        for n in range(2, min(6, len(X) // 15) + 1):
            m = fit(n)
            free = n * (n - 1) + (n - 1) + 2 * n * X.shape[1]
            bic[n] = free * np.log(len(X)) - 2 * m.score(X)
            ctx.progress(0.2 + 0.1 * n, f"Trying {n} states")
        if not bic:
            raise DataError("The series is too short to choose the number of states.")
        k = min(bic, key=bic.get)
        ctx.bars("BIC for each number of states (lower is better)", list(bic), list(bic.values()))
    if k < 2:
        raise DataError("Use at least 2 states.")
    model = fit(k)
    state = model.predict(X)
    ctx.metric("Hidden states", int(k))
    ctx.metric("Log-likelihood per step", float(model.score(X) / len(X)), "higher means a better fit")
    ctx.metric("Switches between states", int(np.sum(np.diff(state) != 0)))
    means = pd.DataFrame([values[state == s].mean() if (state == s).any() else [np.nan] * len(cols) for s in range(k)])
    means.insert(0, "state", range(k))
    means["share of time"] = [float(np.mean(state == s)) for s in range(k)]
    ctx.table("Average values in each state", means.round(4), rows=20)
    trans = pd.DataFrame(np.round(model.transmat_, 4), columns=[f"to {s}" for s in range(k)])
    trans.insert(0, "from", range(k))
    ctx.table("Chance of moving from one state to another", trans, rows=20)
    out = df.copy()
    out["hidden_state"] = state
    ctx.save_csv("states.csv", out)
    x = range(len(X))
    ctx.lines(f"{cols[0]} over time", {cols[0]: zip(x, values[cols[0]])}, "time step", cols[0])
    ctx.lines("Hidden state over time", {"state": zip(x, state)}, "time step", "state")
    ctx.save_model(model)


# ------------------------------------------------------------------ genetic algorithm
@register("genetic", "Genetic Algorithm (feature selection)", "Probabilistic/evolutionary", "table",
          params=COMMON + (Param("generations", "Generations", 15, "int", low=1, high=500),
                           Param("population", "Population", 24, "int", low=6, high=500)),
          libs=("deap",), note="Evolves the set of input columns that predicts the target best (DEAP).")
def genetic(ctx):
    library("deap", "Genetic Algorithm")
    from deap import base, creator, tools
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    X, y, num, cat, text, kind = load_xy(ctx, "auto")
    cols = list(X.columns)
    if len(cols) < 2:
        raise DataError("Choosing columns needs at least 2 input columns.")
    X_train, X_test, y_train, y_test = split(ctx, X, y, kind)
    if len(y_train) > 5000:
        pick = np.random.RandomState(SEED).choice(len(y_train), 5000, replace=False)
        X_search, y_search = X_train.iloc[pick], y_train.iloc[pick]
    else:
        X_search, y_search = X_train, y_train

    def pipeline(chosen):
        model = Ridge() if kind == "regression" else LogisticRegression(max_iter=2000)
        return Pipeline([("prepare", make_preprocessor([c for c in num if c in chosen], [c for c in cat if c in chosen],
                                                       [c for c in text if c in chosen])), ("model", model)])
    cache: dict = {}

    def fitness(individual):
        key = tuple(individual)
        if key not in cache:
            chosen = [c for c, bit in zip(cols, key) if bit]
            if not chosen:
                cache[key] = -1e9
            else:
                cv = cross_val_score(pipeline(chosen), X_search[chosen], y_search, cv=3).mean()
                cache[key] = float(cv) - 0.001 * len(chosen)          # a small price for every column
        return (cache[key],)

    random.seed(SEED)
    if not hasattr(creator, "ManKasBest"):
        creator.create("ManKasBest", base.Fitness, weights=(1.0,))
        creator.create("ManKasSet", list, fitness=creator.ManKasBest)
    box = base.Toolbox()
    box.register("bit", random.randint, 0, 1)
    box.register("individual", tools.initRepeat, creator.ManKasSet, box.bit, len(cols))
    box.register("population", tools.initRepeat, list, box.individual)
    box.register("mate", tools.cxTwoPoint if len(cols) > 2 else tools.cxUniform, **({} if len(cols) > 2 else {"indpb": 0.5}))
    box.register("mutate", tools.mutFlipBit, indpb=max(0.02, 1.0 / len(cols)))
    box.register("select", tools.selTournament, tournsize=3)
    people = box.population(n=ctx.opt("population"))
    people[0][:] = [1] * len(cols)                                    # start with "all columns" in the race
    for p in people:
        p.fitness.values = fitness(p)
    best = tools.HallOfFame(1)
    best.update(people)
    history = []
    generations = ctx.opt("generations")
    for g in range(generations):
        children = [box.clone(p) for p in box.select(people, len(people))]
        for a, b in zip(children[::2], children[1::2]):
            if random.random() < 0.7:
                box.mate(a, b)
                del a.fitness.values, b.fitness.values
        for child in children:
            if random.random() < 0.3:
                box.mutate(child)
                del child.fitness.values
        for child in children:
            if not child.fitness.valid:
                child.fitness.values = fitness(child)
        children[0] = box.clone(best[0])                              # the best so far always survives
        people = children
        best.update(people)
        history.append(best[0].fitness.values[0])
        ctx.progress(0.1 + 0.75 * (g + 1) / generations, f"Generation {g + 1} of {generations}")
    chosen = [c for c, bit in zip(cols, best[0]) if bit]
    model = pipeline(chosen).fit(X_train[chosen], y_train)
    everything = pipeline(cols).fit(X_train, y_train)
    pred = model.predict(X_test[chosen])
    score(ctx, kind, y_test, pred)
    name = "R²" if kind == "regression" else "Accuracy"
    from sklearn.metrics import accuracy_score, r2_score
    measure = r2_score if kind == "regression" else accuracy_score
    ctx.metric(f"{name} with all columns", float(measure(y_test, everything.predict(X_test))))
    ctx.metric("Columns kept", f"{len(chosen)} of {len(cols)}")
    ctx.table("Columns the search kept", pd.DataFrame({"column": chosen}), rows=60)
    ctx.lines("Best fitness in each generation", {"fitness": list(enumerate(history, 1))}, "generation", "fitness")
    out = X[chosen].copy()
    out[ctx.options["target"]] = y
    ctx.save_csv("selected_columns_data.csv", out)
    ctx.save_model(model)
