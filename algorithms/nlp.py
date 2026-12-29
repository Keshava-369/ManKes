"""Natural language processing on a text column: classification, topics, summaries, keywords,
word vectors, grouping, similar texts and sentiment.

The input is a table with a text column. A .txt file works too: each non-empty line is one text.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, library, need_column, read_table, register
from .supervised import score

CATEGORY = "NLP"
TEXT = Param("text", "Text column (empty = choose for me)", None, "column")
TOPICS = Param("topics", "Number of topics", 5, "int", low=2, high=50)
LANGUAGE = Param("stop_words", "Ignore common English words", "yes", "choice", ("yes", "no"))


def load_texts(ctx, minimum=5, limit=100_000, exclude=()):
    """Returns (table of the rows with text, the text column)."""
    path = ctx.files["data"]
    if os.path.splitext(path)[1].lower() == ".txt":
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            lines = [ln.strip() for ln in f.read(20_000_000).splitlines() if ln.strip()]
        df = pd.DataFrame({"text": lines})
        column = "text"
    else:
        df = read_table(path)
        column = ctx.options.get("text")
        if not column:
            lengths = {c: df[c].dropna().astype(str).str.len().mean() for c in df.columns
                       if c not in exclude and not pd.api.types.is_numeric_dtype(df[c])}
            lengths = {c: v for c, v in lengths.items() if v == v}
            column = max(lengths, key=lengths.get) if lengths else None
        if not column or column not in df.columns:
            raise DataError("Choose the column that holds the text.")
    df = df[df[column].notna() & df[column].astype(str).str.strip().ne("")]
    if len(df) < minimum:
        raise DataError(f"This needs at least {minimum} rows of text.")
    if len(df) > limit:
        df = df.sample(limit, random_state=SEED).sort_index()
        ctx.note(f"Used a random sample of {limit:,} texts.")
    return df, column


def vectorize(ctx, texts, tfidf=True, ngrams=(1, 1), features=20000, min_df=1):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    stop = "english" if ctx.opt("stop_words") != "no" else None
    options = dict(stop_words=stop, max_features=features, ngram_range=ngrams, min_df=min_df,
                   token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    vec = TfidfVectorizer(sublinear_tf=True, **options) if tfidf else CountVectorizer(**options)
    try:
        M = vec.fit_transform(texts)
    except ValueError:
        raise DataError("The text column holds no usable words.") from None
    if M.shape[1] < 3:
        raise DataError("The text column holds too few different words.")
    return M, vec


# ------------------------------------------------------------------ classification
def text_classifier(ctx, make):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    target = ctx.options.get("target")
    df, column = load_texts(ctx, minimum=20, exclude=(target,))
    if os.path.splitext(ctx.files["data"])[1].lower() == ".txt":
        raise DataError("Text classification needs a table with a text column and a column to predict.")
    target = need_column(ctx, df, "target", "the column to predict")
    if target == column:
        raise DataError("The column to predict cannot be the text itself.")
    df = df[df[target].notna()]
    labels = df[target].astype(str)
    df = df[labels.map(labels.value_counts()) >= 2]
    y = df[target].astype(str).to_numpy()
    n_classes = len(np.unique(y))
    if len(df) < 20 or not 2 <= n_classes <= 100:
        raise DataError("This needs at least 20 rows of text and 2 to 100 classes.")
    texts = df[column].astype(str).to_numpy()
    n_test = int(np.ceil(len(y) * 0.2))
    train_i, test_i = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED,
                                       stratify=y if n_test >= n_classes else None)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50000,
                                          strip_accents="unicode"), make())
    ctx.progress(0.35, f"Training on {len(train_i):,} texts")
    try:
        model.fit(texts[train_i], y[train_i])
    except ValueError as e:
        raise DataError(f"The text could not be used: {e}") from None
    ctx.progress(0.75, "Testing")
    pred = model.predict(texts[test_i])
    score(ctx, "classification", y[test_i], pred)
    ctx.metric("Rows: trained / tested", f"{len(train_i):,} / {len(test_i):,}")
    words = np.asarray(model[0].get_feature_names_out())
    weights = model[-1].coef_
    classes = model[-1].classes_
    rows = []
    for i, name in enumerate(classes):
        if weights.shape[0] == 1:                  # two classes: one row of weights
            w = weights[0] if i == 1 else -weights[0]
        else:
            w = weights[i]
        rows.append({"class": name, "words that point to it": ", ".join(words[np.argsort(-w)[:10]])})
    ctx.table("What the model learned", pd.DataFrame(rows), rows=100)
    out = df.iloc[test_i][[column, target]].copy()
    out["predicted"] = pred
    ctx.save_csv("test_predictions.csv", out)
    ctx.save_model(model)


TARGET = Param("target", "Column to predict", None, "column")


@register("tfidf_logistic", "TF-IDF + Logistic Regression", CATEGORY, "text", params=(TEXT, TARGET),
          note="Weighs words and word pairs, then a linear classifier. Fast and strong on most text.")
def tfidf_logistic(ctx):
    from sklearn.linear_model import LogisticRegression
    text_classifier(ctx, lambda: LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))


@register("tfidf_svm", "TF-IDF + Linear SVM", CATEGORY, "text", params=(TEXT, TARGET),
          note="Weighs words and word pairs, then a support vector classifier.")
def tfidf_svm(ctx):
    from sklearn.svm import LinearSVC
    text_classifier(ctx, lambda: LinearSVC(C=1.0, class_weight="balanced"))


# ------------------------------------------------------------------ topics
def show_topics(ctx, df, column, components, doc_topic, words, title):
    share = doc_topic / np.maximum(doc_topic.sum(axis=1, keepdims=True), 1e-12)
    main = share.argmax(axis=1)
    top = [", ".join(words[np.argsort(-row)[:10]]) for row in components]
    counts = np.bincount(main, minlength=len(top))
    ctx.table(title, pd.DataFrame({"topic": np.arange(1, len(top) + 1), "strongest words": top,
                                   "texts": counts}), rows=50)
    ctx.bars("Texts in each topic", [f"Topic {i + 1}" for i in range(len(top))], counts)
    out = pd.DataFrame({"text": df[column].astype(str).to_numpy(), "topic": main + 1,
                        "topic_share": share.max(axis=1).round(3)})
    ctx.save_csv("document_topics.csv", out)


@register("topic_lda", "Latent Dirichlet Allocation (topic model)", CATEGORY, "text",
          params=(TEXT, TOPICS, LANGUAGE),
          note="Finds the topics in a set of texts. Works on word counts.")
def topic_lda(ctx):
    from sklearn.decomposition import LatentDirichletAllocation
    df, column = load_texts(ctx, minimum=20)
    k = ctx.opt("topics")
    M, vec = vectorize(ctx, df[column].astype(str), tfidf=False, features=10000,
                       min_df=2 if len(df) > 100 else 1)
    ctx.progress(0.3, "Finding topics")
    model = LatentDirichletAllocation(n_components=k, random_state=SEED, max_iter=30, learning_method="batch")
    doc_topic = model.fit_transform(M)
    ctx.metric("Topics", k)
    ctx.metric("Perplexity", float(model.perplexity(M)), "lower is better, to compare topic counts")
    ctx.metric("Texts / words", f"{M.shape[0]:,} / {M.shape[1]:,}")
    show_topics(ctx, df, column, model.components_, doc_topic, vec.get_feature_names_out(), "Topics")
    ctx.save_model({"vectorizer": vec, "model": model})


@register("topic_nmf", "NMF (topic model)", CATEGORY, "text", params=(TEXT, TOPICS, LANGUAGE),
          note="Topics by non-negative matrix factorisation of TF-IDF. Good on short texts.")
def topic_nmf(ctx):
    from sklearn.decomposition import NMF
    df, column = load_texts(ctx, minimum=20)
    M, vec = vectorize(ctx, df[column].astype(str), features=10000, min_df=2 if len(df) > 100 else 1)
    k = min(ctx.opt("topics"), min(M.shape) - 1)
    ctx.progress(0.3, "Finding topics")
    model = NMF(n_components=k, random_state=SEED, init="nndsvda", max_iter=500)
    W = model.fit_transform(M)
    total = float(M.multiply(M).sum())
    ctx.metric("Topics", k)
    ctx.metric("Text rebuilt", max(0.0, 1.0 - model.reconstruction_err_ ** 2 / total),
               "share of the TF-IDF table the topics explain")
    ctx.metric("Texts / words", f"{M.shape[0]:,} / {M.shape[1]:,}")
    show_topics(ctx, df, column, model.components_, W, vec.get_feature_names_out(), "Topics")
    ctx.save_model({"vectorizer": vec, "model": model})


@register("lsa", "Latent Semantic Analysis (LSA)", CATEGORY, "text",
          params=(TEXT, Param("components", "Dimensions", 50, "int", low=2, high=1000), LANGUAGE),
          note="Turns each text into a short list of numbers that keeps its meaning (TF-IDF + SVD).")
def lsa(ctx):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    df, column = load_texts(ctx, minimum=10)
    M, vec = vectorize(ctx, df[column].astype(str))
    k = max(2, min(ctx.opt("components"), min(M.shape) - 1))
    ctx.progress(0.3, "Reducing")
    model = TruncatedSVD(n_components=k, random_state=SEED)
    Z = model.fit_transform(M)
    ctx.metric("Variance kept", float(model.explained_variance_ratio_.sum()))
    ctx.metric("Dimensions", k, f"from {M.shape[1]:,} words")
    words = vec.get_feature_names_out()
    rows = [{"dimension": i + 1, "strongest words": ", ".join(words[np.argsort(-np.abs(c))[:8]])}
            for i, c in enumerate(model.components_[:10])]
    ctx.table("The first dimensions", pd.DataFrame(rows))
    Zn = normalize(Z)
    ctx.scatter("Texts on the first two dimensions", Zn[:, 0], Zn[:, 1], x_label="1", y_label="2")
    out = pd.DataFrame(Z, columns=[f"lsa_{i + 1}" for i in range(k)]).round(6)
    out.insert(0, "text", df[column].astype(str).to_numpy())
    ctx.save_csv("text_vectors.csv", out)
    ctx.save_model({"vectorizer": vec, "model": model})


# ------------------------------------------------------------------ TextRank summaries (Mihalcea & Tarau, 2004)
SENTENCE_END = re.compile(r"(?<=[.!?।])\s+|\n+")


def rank_sentences(sentences: list[str], stop: bool) -> np.ndarray:
    """PageRank over the sentence graph; the edge weight is the shared-word similarity of the paper."""
    import networkx as nx
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    sets = [set(re.findall(r"\w{2,}", s.lower())) - (ENGLISH_STOP_WORDS if stop else set()) for s in sentences]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(sentences)))
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            shared = len(sets[i] & sets[j])
            if shared:
                size = np.log(len(sets[i]) + 1) + np.log(len(sets[j]) + 1)
                graph.add_edge(i, j, weight=shared / size)
    ranks = nx.pagerank(graph, weight="weight")
    return np.array([ranks[i] for i in range(len(sentences))])


@register("textrank", "TextRank (summarisation)", CATEGORY, "text",
          params=(TEXT, Param("sentences", "Sentences in each summary", 3, "int", low=1, high=50), LANGUAGE),
          note="Picks the most central sentences of each long text. Nothing is rewritten.")
def textrank(ctx):
    df, column = load_texts(ctx, minimum=1, limit=2000)
    texts = df[column].astype(str).tolist()
    if os.path.splitext(ctx.files["data"])[1].lower() == ".txt":
        texts = ["\n".join(texts)]                  # a .txt file is one document
    keep = ctx.opt("sentences")
    stop = ctx.opt("stop_words") != "no"
    rows, total_in, total_out = [], 0, 0
    for n, text in enumerate(texts):
        sentences = [s.strip() for s in SENTENCE_END.split(text) if s.strip()]
        if len(sentences) > 1500:
            sentences = sentences[:1500]
            ctx.note("Very long texts were cut to their first 1,500 sentences.")
        if len(sentences) > keep:
            ranks = rank_sentences(sentences, stop)
            best = sorted(np.argsort(-ranks, kind="stable")[:keep])
            summary = " ".join(sentences[i] for i in best)
        else:
            summary = " ".join(sentences)
        total_in += len(text.split())
        total_out += len(summary.split())
        rows.append({"summary": summary, "sentences": len(sentences)})
        if n % 50 == 0:
            ctx.progress(0.1 + 0.8 * n / len(texts), f"Summarising text {n + 1:,}")
    if all(r["sentences"] <= keep for r in rows):
        raise DataError(f"Every text already has {keep} sentences or fewer, so there is nothing to shorten.")
    out = pd.DataFrame(rows)
    ctx.metric("Texts summarised", len(out))
    ctx.metric("Length kept", total_out / max(total_in, 1), "share of the words")
    ctx.table("Summaries", out[["summary", "sentences"]], rows=10)
    ctx.save_csv("summaries.csv", out)


# ------------------------------------------------------------------ keywords
@register("keywords", "Keyword extraction (TF-IDF)", CATEGORY, "text",
          params=(TEXT, Param("top", "Keywords for each text", 8, "int", low=1, high=50), LANGUAGE),
          note="The words and word pairs that stand out in each text and in the whole set.")
def keywords(ctx):
    df, column = load_texts(ctx, minimum=2)
    M, vec = vectorize(ctx, df[column].astype(str), ngrams=(1, 2), features=50000)
    words = vec.get_feature_names_out()
    top = ctx.opt("top")
    M = M.tocsr()
    found = []
    for i in range(M.shape[0]):
        row = M.getrow(i)
        order = np.argsort(-row.data, kind="stable")[:top]
        found.append(", ".join(words[row.indices[order]]))
    weight = np.asarray(M.sum(axis=0)).ravel()
    best = np.argsort(-weight)[:20]
    ctx.metric("Texts", M.shape[0])
    ctx.metric("Words and pairs seen", len(words))
    ctx.bars("Strongest keywords of the whole set", words[best], weight[best])
    out = pd.DataFrame({"text": df[column].astype(str).to_numpy(), "keywords": found})
    ctx.table("Keywords of each text", out, rows=15)
    ctx.save_csv("keywords.csv", out)


# ------------------------------------------------------------------ grouping and similar texts
@register("text_clustering", "Text clustering (TF-IDF + K-Means)", CATEGORY, "text",
          params=(TEXT, Param("groups", "Number of groups (0 = choose for me)", 0, "int", low=0, high=100),
                  LANGUAGE),
          note="Groups texts that use similar words. No labels needed.")
def text_clustering(ctx):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import normalize
    df, column = load_texts(ctx, minimum=20, limit=30_000)
    M, vec = vectorize(ctx, df[column].astype(str), features=20000, min_df=2 if len(df) > 100 else 1)
    k_dim = max(2, min(100, min(M.shape) - 1))
    Z = normalize(TruncatedSVD(n_components=k_dim, random_state=SEED).fit_transform(M))
    asked = ctx.opt("groups")
    if asked == 1:
        raise DataError("Choose 0, or at least 2 groups.")
    choices = [asked] if asked else range(2, min(11, len(df) // 3 + 1))
    best = None
    for i, k in enumerate(choices):
        if k >= len(df):
            raise DataError("There are fewer texts than groups.")
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        if len(set(model.labels_)) < 2:
            continue
        value = silhouette_score(Z, model.labels_, sample_size=min(5000, len(df)), random_state=SEED)
        if best is None or value > best[0]:
            best = (value, k, model)
        ctx.progress(0.2 + 0.6 * (i + 1) / len(choices), f"Trying {k} groups")
    if best is None:
        raise DataError("The texts are all alike, so no groups can be made.")
    value, k, model = best
    words = vec.get_feature_names_out()
    rows = []
    for g in range(k):
        mine = model.labels_ == g
        mean = np.asarray(M[mine].mean(axis=0)).ravel()
        rows.append({"group": g + 1, "texts": int(mine.sum()),
                     "typical words": ", ".join(words[np.argsort(-mean)[:10]])})
    ctx.metric("Groups", k)
    ctx.metric("Silhouette", float(value), "1 is clearly separated, 0 is overlapping")
    ctx.table("The groups", pd.DataFrame(rows), rows=100)
    ctx.scatter("Texts, coloured by group", Z[:, 0], Z[:, 1], model.labels_ + 1)
    out = df.copy()
    out["group"] = model.labels_ + 1
    ctx.save_csv("text_groups.csv", out)
    ctx.save_model({"vectorizer": vec, "model": model})


@register("text_similarity", "Similar and duplicate texts (cosine similarity)", CATEGORY, "text",
          params=(TEXT, Param("threshold", "Report pairs at least this alike (0 to 1)", 0.8, "float",
                              low=0.1, high=1.0), LANGUAGE),
          note="Finds texts that say nearly the same thing (TF-IDF cosine similarity).")
def text_similarity(ctx):
    from sklearn.neighbors import NearestNeighbors
    df, column = load_texts(ctx, minimum=2, limit=20_000)
    M, _ = vectorize(ctx, df[column].astype(str), ngrams=(1, 2), features=100_000)
    ctx.progress(0.3, "Comparing texts")
    finder = NearestNeighbors(n_neighbors=min(11, M.shape[0]), metric="cosine", algorithm="brute").fit(M)
    distance, index = finder.kneighbors(M)
    texts = df[column].astype(str).to_numpy()
    wanted = ctx.opt("threshold")
    empty = np.asarray(M.sum(axis=1)).ravel() == 0
    pairs = {}
    for i in range(len(texts)):
        for d, j in zip(distance[i], index[i]):
            j = int(j)
            like = 1.0 - float(d)
            if i != j and like >= wanted - 1e-9 and not (empty[i] or empty[j]):
                pairs[(min(i, j), max(i, j))] = like
    rows = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
    out = pd.DataFrame([{"similarity": round(v, 4), "row_a": int(df.index[a]) + 1, "text_a": texts[a],
                         "row_b": int(df.index[b]) + 1, "text_b": texts[b]} for (a, b), v in rows],
                       columns=["similarity", "row_a", "text_a", "row_b", "text_b"])
    ctx.metric("Similar pairs", len(out))
    ctx.metric("Texts compared", len(texts))
    if len(out):
        ctx.table("Most alike", out, rows=15)
    else:
        ctx.note("No two texts are that alike. Lower the limit to see the closest ones.")
    ctx.save_csv("similar_texts.csv", out)


# ------------------------------------------------------------------ word vectors and sentiment
@register("word2vec", "Word2Vec (word embeddings)", CATEGORY, "text", libs=("gensim",),
          params=(TEXT, Param("size", "Vector size", 100, "int", low=10, high=1000),
                  Param("window", "Words looked at on each side", 5, "int", low=1, high=50),
                  Param("epochs", "Training passes", 20, "int", low=1, high=500)),
          note="Learns a vector for every word, so that words used alike sit close together (Gensim).")
def word2vec(ctx):
    library("gensim", "Word2Vec")
    from gensim.models import Word2Vec
    df, column = load_texts(ctx, minimum=20)
    sentences = [re.findall(r"[^\W\d_]{2,}", t.lower()) for t in df[column].astype(str)]
    ctx.progress(0.25, "Learning word vectors")
    model = Word2Vec(sentences, vector_size=ctx.opt("size"), window=ctx.opt("window"), min_count=2,
                     epochs=ctx.opt("epochs"), seed=SEED, workers=1, sg=1)
    words = model.wv.index_to_key
    if len(words) < 5:
        raise DataError("Too few words appear twice or more.")
    rows = [{"word": w, "closest words": ", ".join(x for x, _ in model.wv.most_similar(w, topn=6))}
            for w in words[:30]]
    ctx.metric("Words learned", len(words))
    ctx.metric("Vector size", ctx.opt("size"))
    ctx.table("Closest words to the most used words", pd.DataFrame(rows), rows=30)
    out = pd.DataFrame(model.wv.vectors, columns=[f"v{i + 1}" for i in range(model.wv.vector_size)]).round(6)
    out.insert(0, "word", words)
    ctx.save_csv("word_vectors.csv", out)
    model.save(ctx.path("word2vec.model"))


@register("vader", "VADER (sentiment analysis, English)", CATEGORY, "text", libs=("vaderSentiment",),
          params=(TEXT,), note="Scores how positive or negative English text is. Needs no training.")
def vader(ctx):
    library("vaderSentiment", "VADER")
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    df, column = load_texts(ctx, minimum=1)
    analyser = SentimentIntensityAnalyzer()
    values = np.array([analyser.polarity_scores(t)["compound"] for t in df[column].astype(str)])
    labels = np.where(values >= 0.05, "positive", np.where(values <= -0.05, "negative", "neutral"))
    for name in ("positive", "neutral", "negative"):
        ctx.metric(name.capitalize(), int((labels == name).sum()), f"{(labels == name).mean():.0%} of the texts")
    ctx.metric("Average score", float(values.mean()), "from -1 (negative) to +1 (positive)")
    ctx.bars("Texts by feeling", ["positive", "neutral", "negative"],
             [(labels == n).sum() for n in ("positive", "neutral", "negative")])
    out = pd.DataFrame({"text": df[column].astype(str).to_numpy(), "score": values, "feeling": labels})
    ctx.table("First results", out, rows=15)
    ctx.save_csv("sentiment.csv", out)
