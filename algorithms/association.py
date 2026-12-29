"""Association rules: Apriori and FP-Growth (mlxtend), Eclat (ManKas's own: no mainstream library has it)."""
from __future__ import annotations

import csv
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd

from .base import DataError, Param, library, register

PARAMS = (Param("layout", "File layout", "auto", "choice", ("auto", "one basket per row", "basket id and item")),
          Param("header", "First row is a header", False, "bool"),
          Param("min_support", "Smallest share of baskets", 0.05, "float", low=0.0005, high=1),
          Param("min_confidence", "Smallest confidence", 0.4, "float", low=0.01, high=1),
          Param("max_items", "Most items in one set", 4, "int", low=2, high=8))
NAMES = re.compile(r"\b(id|item|items|product|transaction|invoice|order|basket|receipt|customer)s?(_?id|_?no)?\b", re.I)


def read_rows(path: str) -> list[list[str]]:
    if os.path.splitext(path)[1].lower() in (".xlsx", ".xls", ".ods"):
        frame = pd.read_excel(path, header=None, dtype=object)
        rows = [[str(v).strip() for v in r if pd.notna(v) and str(v).strip()] for r in frame.itertuples(index=False)]
    else:
        with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            start = f.read(5000)
            f.seek(0)
            sep = "\t" if "\t" in start else ";" if start.count(";") > start.count(",") else ","
            rows = [[c.strip() for c in r if c.strip()] for r in csv.reader(f, delimiter=sep)]
    return [r for r in rows if r]


def load_baskets(ctx) -> list[frozenset]:
    rows = read_rows(ctx.files["data"])
    if not rows:
        raise DataError("The file is empty.")
    layout = ctx.opt("layout")
    header = ctx.opt("header") or (len(rows[0]) <= 2 and all(NAMES.fullmatch(c.replace(" ", "_")) for c in rows[0]))
    if header:
        rows = rows[1:]
    if not rows:
        raise DataError("The file has only a header.")
    if layout == "auto":
        pairs = all(len(r) == 2 for r in rows)
        ids = len({r[0] for r in rows})
        layout = "basket id and item" if pairs and ids < 0.7 * len(rows) and any(
            c.isdigit() for r in rows[:50] for c in r[0]) else "one basket per row"
        ctx.note(f"Read as: {layout}. Change 'File layout' if that is wrong.")
    if layout == "basket id and item":
        groups: dict = {}
        for r in rows:
            if len(r) >= 2:
                groups.setdefault(r[0], set()).update(r[1:])
        baskets = [frozenset(g) for g in groups.values()]
    else:
        baskets = [frozenset(p.strip() for cell in r for p in re.split(r"[;|,]", cell) if p.strip()) for r in rows]
    baskets = [b for b in baskets if b]
    if len(baskets) < 5 or not any(len(b) > 1 for b in baskets):
        raise DataError("Association rules need at least 5 baskets, some with more than one item.")
    return baskets


def one_hot(baskets, min_support):
    counts: dict = {}
    for b in baskets:
        for item in b:
            counts[item] = counts.get(item, 0) + 1
    need = min_support * len(baskets)
    items = sorted(i for i, c in counts.items() if c >= need - 1e-9)
    if not items:
        raise DataError("No item is common enough. Lower 'Smallest share of baskets'.")
    if len(items) > 3000:
        raise DataError(f"{len(items):,} different items pass the limit. Raise 'Smallest share of baskets'.")
    where = {item: j for j, item in enumerate(items)}
    table = np.zeros((len(baskets), len(items)), dtype=bool)
    for i, b in enumerate(baskets):
        for item in b:
            j = where.get(item)
            if j is not None:
                table[i, j] = True
    return pd.DataFrame(table, columns=items)


def eclat_sets(baskets, min_support, max_items, limit=200_000) -> dict:
    """Depth-first search over 'which baskets hold this set', kept as the bits of one integer."""
    n = len(baskets)
    need = min_support * n - 1e-9
    bits: dict = {}
    for i, b in enumerate(baskets):
        for item in b:
            bits[item] = bits.get(item, 0) | (1 << i)
    start = sorted(((item, t) for item, t in bits.items() if t.bit_count() >= need), key=lambda x: x[1].bit_count())
    found: dict = {}

    def grow(prefix, tail):
        for i, (item, tids) in enumerate(tail):
            now = prefix | {item}
            found[frozenset(now)] = tids.bit_count() / n
            if len(found) > limit:
                raise DataError("Too many item sets. Raise 'Smallest share of baskets'.")
            if len(now) < max_items:
                nxt = [(o, tids & t) for o, t in tail[i + 1:]]
                grow(now, [(o, t) for o, t in nxt if t.bit_count() >= need])
    grow(set(), start)
    return found


def rules_from(sets: dict, min_confidence: float) -> pd.DataFrame:
    rows = []
    for items, support in sets.items():
        for k in range(1, len(items)):
            for first in combinations(sorted(items), k):
                a = frozenset(first)
                b = items - a
                confidence = support / sets[a]
                if confidence >= min_confidence - 1e-9:
                    rows.append((", ".join(sorted(a)), ", ".join(sorted(b)), support, confidence, confidence / sets[b]))
    frame = pd.DataFrame(rows, columns=["if a basket has", "then it also has", "support", "confidence", "lift"])
    return frame.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)


def report(ctx, baskets, sets):
    if not sets:
        raise DataError("No item set is common enough. Lower 'Smallest share of baskets'.")
    rules = rules_from(sets, ctx.opt("min_confidence"))
    ctx.metric("Rules found", int(len(rules)))
    ctx.metric("Frequent item sets", int(len(sets)))
    ctx.metric("Baskets", len(baskets))
    if len(rules):
        ctx.metric("Best lift", float(rules.lift.max()), "above 1: the items really go together")
    else:
        ctx.note("No rule reaches the confidence asked for. Lower 'Smallest confidence'.")
    ctx.table("Strongest rules", rules.round(4), rows=30)
    ctx.save_csv("rules.csv", rules)
    ordered = sorted(sets.items(), key=lambda kv: -kv[1])
    ctx.save_csv("item_sets.csv", pd.DataFrame(
        {"items": [", ".join(sorted(k)) for k, _ in ordered], "support": [v for _, v in ordered]}))


def _mlxtend(ctx, which):
    library("mlxtend", which)
    from mlxtend.frequent_patterns import apriori, fpgrowth
    baskets = load_baskets(ctx)
    table = one_hot(baskets, ctx.opt("min_support"))
    ctx.progress(0.3, "Counting item sets")
    mine = apriori if which == "Apriori" else fpgrowth
    found = mine(table, min_support=ctx.opt("min_support"), use_colnames=True, max_len=ctx.opt("max_items"))
    report(ctx, baskets, {frozenset(map(str, s)): float(v) for v, s in zip(found.support, found.itemsets)})


@register("apriori", "Apriori", "Association rules", "transactions", params=PARAMS, libs=("mlxtend",),
          note="Level-by-level search (mlxtend).")
def apriori_(ctx):
    _mlxtend(ctx, "Apriori")


@register("fpgrowth", "FP-Growth", "Association rules", "transactions", params=PARAMS, libs=("mlxtend",),
          note="Tree-based search, faster on large files (mlxtend).")
def fpgrowth_(ctx):
    _mlxtend(ctx, "FP-Growth")


@register("eclat", "Eclat", "Association rules", "transactions", params=PARAMS,
          note="Searches by intersecting basket lists. ManKas's own code.")
def eclat(ctx):
    baskets = load_baskets(ctx)
    ctx.progress(0.3, "Counting item sets")
    report(ctx, baskets, eclat_sets(baskets, ctx.opt("min_support"), ctx.opt("max_items")))
