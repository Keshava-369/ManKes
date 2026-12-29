"""Clustering and dimensionality reduction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, library, matrix, need_column, read_table, register

COLUMNS = (Param("features", "Input columns (empty = all)", None, "columns"),
           Param("exclude", "Column to leave out, e.g. a known label (optional)", None, "column"))


def load_matrix(ctx, max_rows=None, scale="standard", extra_exclude=()):
    df = read_table(ctx.files["data"])
    exclude = [ctx.options.get("exclude"), *extra_exclude]
    return matrix(ctx, df, max_rows, scale, [e for e in exclude if e])


def two_dimensions(M):
    from sklearn.decomposition import PCA
    if M.shape[1] < 2:
        return np.column_stack([M[:, 0], np.zeros(len(M))])
    return PCA(2, random_state=SEED).fit_transform(M)


# ------------------------------------------------------------------ clustering
def report_clusters(ctx, rows, M, labels, model=None):
    from sklearn import metrics
    labels = np.asarray(labels)
    real = labels >= 0
    groups = np.unique(labels[real])
    ctx.metric("Clusters found", int(len(groups)))
    if 2 <= len(groups) < real.sum():
        sample = min(10000, int(real.sum()))
        ctx.metric("Silhouette", metrics.silhouette_score(M[real], labels[real], sample_size=sample,
                                                          random_state=SEED), "up to 1; higher is better")
        ctx.metric("Davies-Bouldin", metrics.davies_bouldin_score(M[real], labels[real]), "lower is better")
        ctx.metric("Calinski-Harabasz", metrics.calinski_harabasz_score(M[real], labels[real]), "higher is better")
    else:
        ctx.note("Quality scores need at least two clusters. Try other settings.")
    if (~real).any():
        ctx.metric("Noise points", int((~real).sum()), "rows that belong to no cluster (marked -1)")
    sizes = pd.Series(labels).value_counts().sort_index()
    ctx.table("Rows in each cluster", pd.DataFrame({"cluster": sizes.index, "rows": sizes.values}), rows=50)
    out = rows.copy()
    out["cluster"] = labels
    ctx.save_csv("clusters.csv", out)
    xy = two_dimensions(M)
    ctx.scatter("Clusters (shown on the two main directions of the data)", xy[:, 0], xy[:, 1], groups=labels)
    if model is not None:
        ctx.save_model(model)


def best_k(ctx, M, fit, low=2, high=10):
    """The number of clusters with the best silhouette."""
    from sklearn.metrics import silhouette_score
    scores = {}
    for i, k in enumerate(range(low, min(high, len(M) - 1) + 1)):
        labels = fit(k)
        if len(np.unique(labels)) > 1:
            scores[k] = silhouette_score(M, labels, sample_size=min(3000, len(M)), random_state=SEED)
        ctx.progress(0.2 + 0.4 * (i + 1) / (high - low + 1), f"Trying {k} clusters")
    if not scores:
        raise DataError("The rows are all alike; there is nothing to cluster.")
    ctx.bars("Silhouette for each number of clusters", list(scores), list(scores.values()))
    return max(scores, key=scores.get)


K = Param("k", "Number of clusters (0 = choose for me)", 0, "int", low=0, high=100)


def _check_k(k, M):
    if k == 1 or k > len(np.unique(M, axis=0)):
        raise DataError("The number of clusters must be at least 2 and no more than the number of different rows.")


@register("kmeans", "K-Means", "Clustering", "table", params=COLUMNS + (K,))
def kmeans(ctx):
    from sklearn.cluster import KMeans
    rows, M, _ = load_matrix(ctx)
    make = lambda k: KMeans(n_clusters=k, n_init=10, random_state=SEED)  # noqa: E731
    k = ctx.opt("k")
    if k:
        _check_k(k, M)
    else:
        k = best_k(ctx, M, lambda k: make(k).fit_predict(M))
    model = make(k).fit(M)
    report_clusters(ctx, rows, M, model.labels_, model)


@register("agglomerative", "Agglomerative Clustering (Ward and others)", "Clustering", "table",
          params=COLUMNS + (K, Param("linkage", "Linkage", "ward", "choice", ("ward", "complete", "average", "single"))),
          note="Joins the closest groups step by step. 'ward' keeps groups compact.")
def agglomerative(ctx):
    from sklearn.cluster import AgglomerativeClustering
    rows, M, _ = load_matrix(ctx, max_rows=10000)
    linkage = ctx.opt("linkage")
    fit = lambda k: AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(M)  # noqa: E731
    k = ctx.opt("k")
    if k:
        _check_k(k, M)
    else:
        k = best_k(ctx, M, fit)
    ctx.metric("Linkage", linkage)
    report_clusters(ctx, rows, M, fit(k))


def suggest_eps(M, k):
    """The bend in the sorted distances to the k-th neighbour."""
    from sklearn.neighbors import NearestNeighbors
    d = np.sort(NearestNeighbors(n_neighbors=min(k, len(M))).fit(M).kneighbors(M)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / max(d[-1] - d[0], 1e-12)
    eps = float(d[int(np.argmax(x - y))])
    return eps if eps > 0 else float(d[d > 0].min()) if (d > 0).any() else 0.5


@register("dbscan", "DBSCAN", "Clustering", "table",
          params=COLUMNS + (Param("eps", "Neighbourhood radius (0 = choose for me)", 0.0, "float", low=0),
                            Param("min_samples", "Neighbours that make a core point", 5, "int", low=2)),
          note="Finds dense areas of any shape; marks lonely rows as noise.")
def dbscan(ctx):
    from sklearn.cluster import DBSCAN
    rows, M, _ = load_matrix(ctx, max_rows=30000)
    n = ctx.opt("min_samples")
    eps = ctx.opt("eps") or suggest_eps(M, n)
    ctx.metric("Radius used", eps)
    model = DBSCAN(eps=eps, min_samples=n).fit(M)
    report_clusters(ctx, rows, M, model.labels_, model)


@register("hdbscan", "HDBSCAN", "Clustering", "table",
          params=COLUMNS + (Param("min_cluster", "Smallest cluster (0 = choose for me)", 0, "int", low=0),),
          note="Like DBSCAN, for clusters of different density (scikit-learn).")
def hdbscan(ctx):
    from sklearn.cluster import HDBSCAN
    rows, M, _ = load_matrix(ctx, max_rows=50000)
    size = ctx.opt("min_cluster") or max(5, len(M) // 100)
    if size < 2 or size > len(M):
        raise DataError("The smallest cluster must be between 2 and the number of rows.")
    ctx.metric("Smallest cluster", size)
    model = HDBSCAN(min_cluster_size=size, copy=True).fit(M)
    report_clusters(ctx, rows, M, model.labels_, model)


@register("gmm", "Gaussian Mixture Model (GMM)", "Clustering", "table", params=COLUMNS + (K,),
          note="Soft clusters shaped like ellipses; the number is chosen by BIC.")
def gmm(ctx):
    from sklearn.mixture import GaussianMixture
    rows, M, _ = load_matrix(ctx, max_rows=50000)
    make = lambda k: GaussianMixture(k, covariance_type="full", reg_covar=1e-2, random_state=SEED)  # noqa: E731
    k = ctx.opt("k")
    if not k:
        bic = {}
        for i in range(1, min(10, len(M) - 1) + 1):
            bic[i] = make(i).fit(M).bic(M)
            ctx.progress(0.2 + 0.05 * i, f"Trying {i} groups")
        k = min(bic, key=bic.get)
        ctx.bars("BIC for each number of groups (lower is better)", list(bic), list(bic.values()))
    else:
        _check_k(k, M)
    model = make(k).fit(M)
    labels = model.predict(M)
    ctx.metric("Average certainty", float(model.predict_proba(M).max(axis=1).mean()), "how sure each row's group is")
    report_clusters(ctx, rows, M, labels, model)


# ------------------------------------------------------------------ dimensionality reduction
N = Param("components", "New columns to make", 2, "int", low=1, high=100)


def report_embedding(ctx, rows, E, labels=None, model=None, name="component"):
    cols = [f"{name}_{i + 1}" for i in range(E.shape[1])]
    out = pd.DataFrame(E, columns=cols, index=rows.index)
    if labels is not None:
        out["label"] = labels
    ctx.save_csv("reduced.csv", out)
    ctx.table("The new columns (first rows)", out.round(4), rows=10)
    if E.shape[1] >= 2:
        ctx.scatter("The data in the new space", E[:, 0], E[:, 1], groups=labels, x_label=cols[0], y_label=cols[1])
    else:
        ctx.scatter("The data in the new space", np.arange(len(E)), E[:, 0], groups=labels, x_label="row",
                    y_label=cols[0])
    if model is not None:
        ctx.save_model(model)


def colours(ctx, rows):
    name = ctx.options.get("exclude")
    return rows[name].astype(str).to_numpy() if name in rows.columns else None


def kept_neighbours(M, E, k=10):
    """How well each row keeps its neighbours (trustworthiness, 0 to 1)."""
    from sklearn.manifold import trustworthiness
    pick = np.random.RandomState(SEED).choice(len(M), min(len(M), 2000), replace=False)
    return trustworthiness(M[pick], E[pick], n_neighbors=min(k, max(1, len(pick) // 3)))


@register("pca", "PCA", "Dimensionality reduction", "table", params=COLUMNS + (N,),
          note="Straight-line directions that keep the most spread.")
def pca(ctx):
    from sklearn.decomposition import PCA
    rows, M, prep = load_matrix(ctx)
    n = ctx.opt("components")
    if n > min(M.shape):
        raise DataError(f"At most {min(M.shape)} components are possible for this data.")
    full = PCA(random_state=SEED).fit(M)
    model = PCA(n, random_state=SEED).fit(M)
    ctx.metric("Variance kept", float(model.explained_variance_ratio_.sum()), f"with {n} new columns out of {M.shape[1]}")
    ctx.metric("Columns needed for 95%", int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), 0.95) + 1))
    ratio = full.explained_variance_ratio_[:15]
    ctx.bars("Share of the spread in each component", [f"PC{i + 1}" for i in range(len(ratio))], ratio)
    report_embedding(ctx, rows, model.transform(M), colours(ctx, rows), model, "PC")


@register("lda", "LDA (Linear Discriminant Analysis)", "Dimensionality reduction", "table",
          params=(COLUMNS[0], Param("target", "Class column", None, "column"), N),
          note="Directions that best separate the classes, so it needs a class column.")
def lda(ctx):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    df = read_table(ctx.files["data"])
    target = need_column(ctx, df, "target", "the class column")
    df = df[df[target].notna()]
    rows, M, _ = matrix(ctx, df, None, "standard", [target])
    y = rows[target].astype(str).to_numpy()
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or len(classes) > 50:
        raise DataError("LDA needs a class column with 2 to 50 classes.")
    if counts.min() < 2:
        raise DataError("Every class needs at least 2 rows.")
    most = min(len(classes) - 1, M.shape[1])
    n = min(ctx.opt("components"), most)
    if n < ctx.opt("components"):
        ctx.note(f"With {len(classes)} classes LDA can make at most {most} new column(s).")
    model = LinearDiscriminantAnalysis(n_components=n, solver="svd").fit(M, y)
    cv = StratifiedKFold(min(5, int(counts.min())), shuffle=True, random_state=SEED)
    ctx.metric("Accuracy (cross-validated)", float(cross_val_score(
        LinearDiscriminantAnalysis(), M, y, cv=cv).mean()), "LDA used as a classifier")
    ctx.metric("Between-class spread kept", float(model.explained_variance_ratio_[:n].sum()))
    report_embedding(ctx, rows, model.transform(M), y, model, "LD")


@register("tsne", "t-SNE", "Dimensionality reduction", "table",
          params=COLUMNS + (Param("perplexity", "Perplexity", 30.0, "float", low=2, high=100),),
          note="A 2-D picture that keeps neighbours together. It cannot place new rows later.")
def tsne(ctx):
    from sklearn.manifold import TSNE
    rows, M, _ = load_matrix(ctx, max_rows=5000)
    perplexity = min(ctx.opt("perplexity"), max(2.0, (len(M) - 1) / 3))
    ctx.progress(0.25, "Placing the points")
    model = TSNE(2, perplexity=perplexity, random_state=SEED, init="pca" if M.shape[1] > 1 else "random")
    E = model.fit_transform(M)
    ctx.metric("Neighbourhoods kept", float(kept_neighbours(M, E)), "1 is perfect")
    ctx.metric("KL divergence", float(model.kl_divergence_), "lower is better")
    report_embedding(ctx, rows, E, colours(ctx, rows), None, "tSNE")


@register("umap", "UMAP", "Dimensionality reduction", "table",
          params=COLUMNS + (N, Param("neighbors", "Neighbours", 15, "int", low=2, high=200)), libs=("umap",),
          note="Keeps neighbours together and can place new rows (umap-learn).")
def umap_(ctx):
    umap = library("umap", "UMAP")
    rows, M, _ = load_matrix(ctx, max_rows=50000)
    model = umap.UMAP(n_components=ctx.opt("components"), n_neighbors=min(ctx.opt("neighbors"), len(M) - 1),
                      random_state=SEED)
    ctx.progress(0.25, "Placing the points")
    E = model.fit_transform(M)
    ctx.metric("Neighbourhoods kept", float(kept_neighbours(M, E)), "1 is perfect")
    report_embedding(ctx, rows, np.asarray(E), colours(ctx, rows), model, "UMAP")
