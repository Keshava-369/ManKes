"""ID3 and C4.5 decision trees.

scikit-learn only offers CART, and there is no mainstream Python library for these two, so they are
written here from Quinlan's definitions:
  ID3   : multi-way splits on categories chosen by information gain; no pruning. Number columns are
          first cut into 4 equal-sized ranges, because ID3 knows only categories.
  C4.5  : gain ratio (among the splits with at least average gain), two-way threshold splits for
          numbers, missing values shared between branches, error-based pruning (confidence 0.25).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.base import BaseEstimator, ClassifierMixin

from .base import SEED, Param, register
from .supervised import COMMON, DEPTH, supervised


def entropy(weights: np.ndarray) -> float:
    total = weights.sum()
    if total <= 0:
        return 0.0
    p = weights[weights > 0] / total
    return float(-(p * np.log2(p)).sum())


class Node:
    def __init__(self, counts):
        self.counts = counts                 # weighted rows of each class that reached this node
        self.column = self.threshold = None
        self.children: dict = {}
        self.shares: dict = {}               # share of the training rows that went to each child

    @property
    def leaf(self):
        return not self.children


class InformationTree(ClassifierMixin, BaseEstimator):
    def __init__(self, method="id3", max_depth=0, min_leaf=2, confidence=0.25):
        self.method = method
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.confidence = confidence

    # ---------------------------------------------------------------- data
    def _encode(self, X: pd.DataFrame) -> list:
        out = []
        for c in self.columns_:
            s = X[c]
            if c in self.bins_:                      # ID3: number -> range label
                v = s.to_numpy(float)
                lab = np.searchsorted(self.bins_[c], v, side="right").astype(object)
                lab[np.isnan(v)] = None
                out.append(np.array([None if x is None else f"range {x + 1}" for x in lab], dtype=object))
            elif c in self.numeric_:
                out.append(s.to_numpy(float))
            else:
                v = s.to_numpy(object)
                out.append(np.array([None if x is None or x == "(empty)" and self.method == "c45" else str(x)
                                     for x in v], dtype=object))
        return out

    def fit(self, X: pd.DataFrame, y):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.bins_, self.numeric_ = {}, set()
        for c in self.columns_:
            if pd.api.types.is_numeric_dtype(X[c]):
                if self.method == "id3":
                    cuts = np.unique(np.nanquantile(X[c].to_numpy(float), [0.25, 0.5, 0.75]))
                    self.bins_[c] = cuts
                else:
                    self.numeric_.add(c)
        self.classes_, codes = np.unique(np.asarray(y).astype(str), return_inverse=True)
        data = self._encode(X)
        self.root_ = self._grow(data, codes, np.arange(len(codes)), np.ones(len(codes)), set(), 0)
        if self.method == "c45":
            self._prune(self.root_)
        return self

    # ---------------------------------------------------------------- growing
    def _counts(self, codes, weights):
        return np.bincount(codes, weights=weights, minlength=len(self.classes_))

    def _best_category(self, values, codes, weights, base):
        known = np.array([v is not None for v in values])
        if not known.any():
            return None
        labels, inverse = np.unique(values[known].astype(str), return_inverse=True)
        if len(labels) < 2:
            return None
        k = len(self.classes_)
        table = np.bincount(inverse * k + codes[known], weights=weights[known], minlength=len(labels) * k)
        table = table.reshape(len(labels), k)
        sizes = table.sum(axis=1)
        if (sizes >= self.min_leaf).sum() < 2:
            return None
        known_weight, total = sizes.sum(), weights.sum()
        inside = sum(s / known_weight * entropy(t) for s, t in zip(sizes, table))
        gain = known_weight / total * (entropy(table.sum(axis=0)) - inside)
        split_info = entropy(np.append(sizes, total - known_weight))
        return gain, gain / split_info if split_info > 0 else 0.0, None

    def _best_threshold(self, values, codes, weights):
        known = ~np.isnan(values)
        if known.sum() < 2:
            return None
        order = np.argsort(values[known], kind="mergesort")
        v, c, w = values[known][order], codes[known][order], weights[known][order]
        one = np.zeros((len(v), len(self.classes_)))
        one[np.arange(len(v)), c] = w
        left = np.cumsum(one, axis=0)[:-1]
        right = one.sum(axis=0) - left
        wl, wr = left.sum(axis=1), right.sum(axis=1)
        ok = (v[1:] > v[:-1]) & (wl >= self.min_leaf) & (wr >= self.min_leaf)
        if not ok.any():
            return None

        def ent(t, s):
            p = np.divide(t, s[:, None], out=np.zeros_like(t), where=s[:, None] > 0)
            return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
        known_weight, total = w.sum(), weights.sum()
        inside = (wl * ent(left, wl) + wr * ent(right, wr)) / known_weight
        gains = known_weight / total * (entropy(one.sum(axis=0)) - inside)
        gains[~ok] = -np.inf
        i = int(np.argmax(gains))
        # C4.5 release 8 charges a number split for the choice among all the thresholds
        gain = gains[i] - np.log2(max(1, ok.sum())) / total
        split_info = entropy(np.array([wl[i], wr[i], total - known_weight]))
        return gain, gain / split_info if split_info > 0 else 0.0, float((v[i] + v[i + 1]) / 2)

    def _grow(self, data, codes, rows, weights, used, depth):
        node = Node(self._counts(codes[rows], weights))
        if (node.counts > 1e-9).sum() <= 1 or weights.sum() < 2 * self.min_leaf or (
                self.max_depth and depth >= self.max_depth):
            return node
        base = entropy(node.counts)
        found = []
        for j, c in enumerate(self.columns_):
            if j in used:
                continue
            values = data[j][rows]
            best = (self._best_threshold(values, codes[rows], weights) if c in self.numeric_
                    else self._best_category(values, codes[rows], weights, base))
            if best and best[0] > 1e-10:
                found.append((j, *best))
        if not found:
            return node
        if self.method == "c45":
            average = np.mean([f[1] for f in found])
            j, _, _, threshold = max((f for f in found if f[1] >= average - 1e-12), key=lambda f: f[2])
        else:
            j, _, _, threshold = max(found, key=lambda f: f[1])
        values = data[j][rows]
        if self.columns_[j] in self.numeric_:
            known = ~np.isnan(values)
            masks = {"<=": known & (values <= threshold), ">": known & (values > threshold)}
        else:
            known = np.array([v is not None for v in values])
            text = np.where(known, values, "").astype(str)
            masks = {label: known & (text == label) for label in np.unique(text[known])}
        node.column, node.threshold = j, threshold
        total_known = weights[known].sum()
        for label, mask in masks.items():
            share = weights[mask].sum() / total_known
            node.shares[label] = share
            child_rows = np.concatenate([rows[mask], rows[~known]])
            child_weights = np.concatenate([weights[mask], weights[~known] * share])
            # a category column is used once on a path; a number column may be cut again
            next_used = used if self.columns_[j] in self.numeric_ else used | {j}
            node.children[str(label)] = self._grow(data, codes, child_rows, child_weights, next_used, depth + 1)
        return node

    # ---------------------------------------------------------------- pruning
    def _errors(self, counts) -> float:
        """Pessimistic number of errors of a leaf: rows x the upper confidence limit of its error rate."""
        n = counts.sum()
        if n <= 0:
            return 0.0
        wrong = n - counts.max()
        if wrong >= n:
            return n
        upper = beta.ppf(1 - self.confidence, wrong + 1, n - wrong)
        return float(n * upper)

    def _prune(self, node) -> float:
        if node.leaf:
            return self._errors(node.counts)
        below = sum(self._prune(child) for child in node.children.values())
        as_leaf = self._errors(node.counts)
        if as_leaf <= below + 0.1:
            node.children, node.shares, node.column = {}, {}, None
            return as_leaf
        return below

    # ---------------------------------------------------------------- prediction
    def _vote(self, node, data, i) -> np.ndarray:
        while not node.leaf:
            value = data[node.column][i]
            if self.columns_[node.column] in self.numeric_:
                label = None if np.isnan(value) else ("<=" if value <= node.threshold else ">")
            else:
                label = None if value is None else str(value)
            if label is None and self.method == "c45":         # missing: follow every branch, weighted
                return sum(node.shares[k] * self._vote(child, data, i) for k, child in node.children.items())
            if label not in node.children:
                break                                           # a value never seen here
            node = node.children[label]
        return node.counts / max(node.counts.sum(), 1e-12)

    def predict_proba(self, X):
        data = self._encode(pd.DataFrame(X)[self.columns_])
        return np.array([self._vote(self.root_, data, i) for i in range(len(X))])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ---------------------------------------------------------------- reading the tree
    def leaves(self, node=None) -> int:
        node = node or self.root_
        return 1 if node.leaf else sum(self.leaves(c) for c in node.children.values())

    def rules(self, limit=200) -> list[str]:
        lines: list[str] = []

        def walk(node, depth):
            if len(lines) >= limit:
                return
            name = self.columns_[node.column]
            for label, child in node.children.items():
                test = f"{name} {label} {node.threshold:.6g}" if name in self.numeric_ else f"{name} = {label}"
                end = f"  ->  {self.classes_[int(np.argmax(child.counts))]}" if child.leaf else ""
                lines.append("|   " * depth + test + end)
                if not child.leaf:
                    walk(child, depth + 1)
        if self.root_.leaf:
            return [f"Always {self.classes_[int(np.argmax(self.root_.counts))]}"]
        walk(self.root_, 0)
        return lines[:limit]


def _tree(ctx, method):
    model, *_ = supervised(ctx, lambda k, y: InformationTree(
        method, ctx.opt("max_depth"), ctx.opt("min_leaf")), "classification", max_train=20000, prepare=False)
    rules = model.rules()
    with open(ctx.path("tree.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(model.rules(limit=100000)))
    ctx.metric("Leaves", model.leaves())
    ctx.table("The tree (first lines; all in tree.txt)", pd.DataFrame({"rule": rules}), rows=30)


@register("id3", "Decision Tree (ID3)", "Classification", "table", params=COMMON + DEPTH,
          note="Information gain on categories. Numbers are cut into 4 ranges first. ManKas's own code.")
def id3(ctx):
    _tree(ctx, "id3")


@register("c45", "Decision Tree (C4.5)", "Classification", "table", params=COMMON + DEPTH,
          note="Gain ratio, number thresholds, missing values and pruning. ManKas's own code.")
def c45(ctx):
    _tree(ctx, "c45")
