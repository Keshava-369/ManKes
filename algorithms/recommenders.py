"""Recommender systems: matrix factorisation (truncated SVD from SciPy/scikit-learn) and content-based (TF-IDF)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, guess_column, read_table, register

RATING_COLUMNS = (Param("user", "User column", None, "column"), Param("item", "Item column", None, "column"),
                  Param("rating", "Rating column", None, "column"))


def load_ratings(ctx, key="data", prefix="") -> pd.DataFrame:
    df = read_table(ctx.files[key])

    def pick(name, words, used):
        chosen = ctx.options.get(prefix + name) or guess_column(df, words, used)
        if not chosen or chosen not in df.columns:
            raise DataError(f"Choose the {name} column of the ratings file.")
        return chosen
    user = pick("user", ("user", "customer", "reader", "member"), ())
    item = pick("item", ("item", "movie", "film", "product", "book", "song"), (user,))
    rating = pick("rating", ("rating", "score", "stars", "value"), (user, item))
    out = pd.DataFrame({"user": df[user].astype(str), "item": df[item].astype(str),
                        "rating": pd.to_numeric(df[rating], errors="coerce")}).dropna()
    out = out.groupby(["user", "item"], as_index=False)["rating"].mean()
    if len(out) < 20 or out.user.nunique() < 3 or out.item.nunique() < 3:
        raise DataError("This needs at least 20 ratings from 3 users on 3 items.")
    return out


def factorise(users, items, values, n_users, n_items, k, shrink=8.0, rounds=25):
    """Baseline (mean + user + item effects) plus a low-rank part found by repeated truncated SVD."""
    from sklearn.utils.extmath import randomized_svd
    mean = values.mean()
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    for _ in range(10):
        bi = np.bincount(items, values - mean - bu[users], n_items) / (np.bincount(items, minlength=n_items) + shrink)
        bu = np.bincount(users, values - mean - bi[items], n_users) / (np.bincount(users, minlength=n_users) + shrink)
    residual = values - mean - bu[users] - bi[items]
    low = np.zeros((n_users, n_items))
    s_shrink = np.sqrt(len(values) / max(1, n_users))
    for _ in range(rounds):
        # "soft impute": keep the known entries, fill the unknown ones with the current guess, factorise again
        full = low.copy()
        full[users, items] = residual
        U, S, Vt = randomized_svd(full, k, random_state=SEED)
        low = (U * np.maximum(S - s_shrink, 0)) @ Vt
    return mean, bu, bi, low


@register("collaborative", "Collaborative Filtering (Matrix Factorisation / SVD)", "Recommenders", "ratings",
          params=RATING_COLUMNS + (Param("factors", "Hidden factors", 10, "int", low=1, high=200),
                                   Param("top", "Recommendations per user", 10, "int", low=1, high=100)),
          note="Learns tastes from who rated what.")
def collaborative(ctx):
    data = load_ratings(ctx)
    users, user_names = pd.factorize(data.user)
    items, item_names = pd.factorize(data.item)
    values = data.rating.to_numpy(float)
    nu, ni = len(user_names), len(item_names)
    if nu * ni > 25_000_000:
        raise DataError(f"{nu:,} users x {ni:,} items is too big. Use up to 25 million combinations.")
    k = min(ctx.opt("factors"), min(nu, ni) - 1)
    r = np.random.RandomState(SEED)
    test = r.rand(len(values)) < 0.2
    test &= pd.Series(users).groupby(users).cumcount().to_numpy() > 0        # every user keeps a training rating
    if test.sum() < 2:
        raise DataError("There are too few ratings to hold some out for testing.")
    ctx.progress(0.2, "Learning the factors")
    mean, bu, bi, low = factorise(users[~test], items[~test], values[~test], nu, ni, k)
    lo, hi = values.min(), values.max()
    guess = np.clip(mean + bu[users[test]] + bi[items[test]] + low[users[test], items[test]], lo, hi)
    plain = np.clip(mean + bu[users[test]] + bi[items[test]], lo, hi)
    ctx.metric("RMSE", float(np.sqrt(np.mean((guess - values[test]) ** 2))), "on ratings the model did not see")
    ctx.metric("MAE", float(np.mean(np.abs(guess - values[test]))))
    ctx.metric("RMSE of averages only", float(np.sqrt(np.mean((plain - values[test]) ** 2))),
               "user and item averages, no factors")
    ctx.metric("Users / items / ratings", f"{nu:,} / {ni:,} / {len(values):,}")
    ctx.progress(0.65, "Making recommendations")
    mean, bu, bi, low = factorise(users, items, values, nu, ni, k)
    predicted = np.clip(mean + bu[:, None] + bi[None, :] + low, lo, hi)
    seen = np.zeros_like(predicted, bool)
    seen[users, items] = True
    order = np.argsort(-np.where(seen, -np.inf, predicted), axis=1)[:, :ctx.opt("top")]
    rows = [(user_names[u], rank + 1, item_names[i], round(float(predicted[u, i]), 3))
            for u in range(nu) for rank, i in enumerate(order[u]) if not seen[u, i]]
    recs = pd.DataFrame(rows, columns=["user", "rank", "item", "predicted rating"])
    ctx.save_csv("recommendations.csv", recs)
    ctx.table("Recommendations", recs, rows=30)
    ctx.save_model({"mean": mean, "user_bias": bu, "item_bias": bi, "factors": low,
                    "users": list(user_names), "items": list(item_names)})


@register("content_based", "Content-Based Filtering", "Recommenders", "text", files=("data", "ratings?"),
          params=(Param("item", "Item id column (items file)", None, "column"),
                  Param("columns", "Columns that describe an item", None, "columns"),
                  Param("top", "Recommendations each", 5, "int", low=1, high=100),
                  Param("liked", "A rating from this value up counts as liked (0 = above the user's average)", 0.0,
                        "float", low=0)),
          note="Recommends items whose description is like what the person liked. The ratings file is optional.")
def content_based(ctx):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    df = read_table(ctx.files["data"])
    item = ctx.options.get("item") or guess_column(df, ("item", "movie", "film", "product", "book", "id")) or df.columns[0]
    if item not in df.columns:
        raise DataError(f"There is no column called '{item}'.")
    cols = [c for c in (ctx.options.get("columns") or []) if c in df.columns] or \
        [c for c in df.columns if c != item and not pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise DataError("The items file needs at least one text column that describes each item.")
    df = df.drop_duplicates(subset=[item]).reset_index(drop=True)
    if len(df) < 3:
        raise DataError("This needs at least 3 items.")
    if len(df) > 30000:
        raise DataError("This takes up to 30,000 items.")
    words = df[cols].fillna("").astype(str).agg(" ".join, axis=1)
    try:
        V = TfidfVectorizer(max_features=30000, sublinear_tf=True).fit_transform(words)
    except ValueError:
        raise DataError("The description columns hold no usable words.") from None
    names = df[item].astype(str).to_numpy()
    top = min(ctx.opt("top"), len(df) - 1)
    ctx.progress(0.3, "Comparing items")
    sim = (V @ V.T).toarray()
    np.fill_diagonal(sim, -1)
    order = np.argsort(-sim, axis=1, kind="stable")[:, :top]
    similar = pd.DataFrame([(names[i], rank + 1, names[j], round(float(sim[i, j]), 4))
                            for i in range(len(df)) for rank, j in enumerate(order[i])],
                           columns=["item", "rank", "similar item", "similarity"])
    ctx.save_csv("similar_items.csv", similar)
    ctx.metric("Items", len(df))
    ctx.metric("Average similarity of the closest item", float(sim.max(axis=1).mean()), "0 to 1")
    if not ctx.files.get("ratings"):
        ctx.table("Most similar items", similar, rows=30)
        ctx.save_csv("recommendations.csv", similar)
        ctx.note("Add a ratings file (user, item, rating) to get recommendations per user and a hit rate.")
        return
    ratings = load_ratings(ctx, "ratings", "rating_")
    where = {n: i for i, n in enumerate(names)}
    ratings = ratings[ratings.item.isin(where)]
    if ratings.empty:
        raise DataError("The item ids in the ratings file do not match the items file.")
    threshold = ctx.opt("liked")
    hits = tried = 0
    r = np.random.RandomState(SEED)
    recs = []
    for user, g in ratings.groupby("user"):
        idx = g.item.map(where).to_numpy()
        scores = g.rating.to_numpy(float)
        cut = threshold if threshold else scores.mean()
        liked = scores >= cut
        if not liked.any():
            continue
        weight = scores - cut + 0.5

        def recommend(liked_idx, weights, seen):
            profile = np.asarray(normalize(np.asarray(weights @ V[liked_idx].toarray()).reshape(1, -1)))
            closeness = np.asarray(V @ profile.T).ravel()
            closeness[list(seen)] = -np.inf
            return np.argsort(-closeness, kind="stable")[:top], closeness

        if liked.sum() >= 2:                       # hide one liked item and see if it comes back
            held = r.choice(np.flatnonzero(liked))
            keep = liked.copy()
            keep[held] = False
            best, _ = recommend(idx[keep], weight[keep], set(idx) - {idx[held]})
            hits += int(idx[held] in best)
            tried += 1
        best, closeness = recommend(idx[liked], weight[liked], set(idx))
        recs.extend((user, rank + 1, names[j], round(float(closeness[j]), 4)) for rank, j in enumerate(best)
                    if np.isfinite(closeness[j]))
    out = pd.DataFrame(recs, columns=["user", "rank", "item", "match"])
    if out.empty:
        raise DataError("No user liked any item, so there is nothing to base recommendations on.")
    if tried:
        ctx.metric(f"Hit rate in the top {top}", hits / tried, f"a hidden liked item came back ({tried} users)")
    ctx.save_csv("recommendations.csv", out)
    ctx.table("Recommendations", out, rows=30)
