"""The guided flow:

Data -> Algorithm -> Filter -> AI repair -> Preprocess -> Recheck -> Visualise -> Suggest & export

Every stage saves its own CSV in the project folder, so each change is kept.
"""
from __future__ import annotations

import html
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..ai.planner_ai import findings_from_facts
from ..common import LIMITS
from .audit import audit
from . import hybrid
from .catalog import AUTO, NO_TARGET, get_algo, target_kind
from .codegen import build_notebook, build_script, pick
from .convert import clean_formats, write_table
from .io import load_dataset, normalize_missing
from .plan import describe, make, number, short_label, validate_plan
from .planner_local import gather_facts, plan_clean, plan_prepare
from .profiling import column_kind, is_text, profile_df, to_numeric_clean
from .quality import FORMULAS, score_dataset
from .recipe import Recipe
from .recommend import run_benchmark

STAGES = ("filter", "repair", "prepare")
FILES = {"filter": "step1_filtered.csv", "repair": "step2_repaired.csv", "prepare": "cleaned_data.csv"}
FILTER_OPS = ("fix_dtype", "normalize_categories", "drop_duplicates", "drop_columns")
RL_ROLES = r"reward|^rew$|action|^act$|done|terminal|truncated"


def _say(progress, f, msg):
    if progress:
        progress(f, msg)


class Flow:
    def __init__(self, workspace: str):
        self.workspace = workspace
        self.reset()

    def reset(self):
        self.raw = None
        self.info: dict = {}
        self.folder = self.workspace
        self.task, self.target, self.algo_name, self.configured = "Regression", None, AUTO, False
        self._clear_from("filter")
        self.before_score = None

    def _clear_from(self, stage: str):
        if not hasattr(self, "data"):
            self.data, self.recipes, self.logs, self.actions, self.scores = {}, {}, {}, {}, {}
        for s in STAGES[STAGES.index(stage):]:
            for d in (self.data, self.recipes, self.logs, self.actions, self.scores):
                d.pop(s, None)
        self.bench = self.checks = self.proof = self.split = None

    # ------------------------------------------------------------ 1 data, 2 algorithm
    def load(self, path: str, progress=None, name: str | None = None) -> dict:
        df, info = load_dataset(path, progress)
        if not len(df) or not df.shape[1]:
            raise ValueError("The file has no data rows.")
        self.reset()
        self.data.clear(), self.recipes.clear(), self.logs.clear(), self.actions.clear(), self.scores.clear()
        self.raw, self.info = df, info
        self.info["name"] = name or os.path.basename(path)
        stem = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in os.path.splitext(self.info["name"])[0])
        self.folder = os.path.join(self.workspace, f"{stem[:40].strip() or 'dataset'}-{time.strftime('%Y%m%d-%H%M%S')}")
        return self.overview()

    def overview(self) -> dict:
        d = self.raw
        kinds = {c: column_kind(d[c].head(5000)) for c in d.columns}
        head = d.head(12).astype(object).where(d.head(12).notna(), None)
        return {"name": self.info["name"], "rows": len(d), "cols": d.shape[1], "size_mb": self.info["size_mb"], "note": self.info.get("note"),
                "columns": [{"name": c, "kind": kinds[c], "missing": round(float(d[c].isna().mean() * 100), 1)}
                            for c in d.columns],
                "preview": [[None if v is None else str(v)[:40] for v in row] for row in head.values.tolist()]}

    def configure(self, task: str, target: str | None, algo: str | None):
        if self.raw is None:
            raise ValueError("Load a dataset first.")
        target = None if (task in NO_TARGET or task == "Reinforcement Learning") else (target or None)
        if task not in NO_TARGET and task != "Reinforcement Learning":
            if target not in self.raw.columns:
                raise ValueError("Choose the target column (the value you want to predict).")
            if task == "Regression" and column_kind(self.raw[target]) not in ("numeric", "numeric_text"):
                raise ValueError(f"'{target}' is not numeric, so it cannot be a regression target. Choose Classification.")
            if self.raw[target].nunique() < 2:
                raise ValueError(f"'{target}' has only one value, so there is nothing to learn.")
        self.task, self.target, self.algo_name, self.configured = task, target, algo or AUTO, True
        self.before_score = None
        self._clear_from("filter")

    @property
    def ctx(self) -> dict:
        y = self.raw[self.target] if self.target else None
        return {"task": self.task, "target": self.target, "kind": target_kind(self.task, y),
                "algo": get_algo(self.task, self.algo_name)}

    def _input(self, stage: str) -> pd.DataFrame:
        if not self.configured:
            raise ValueError("Choose the task and algorithm first.")
        if stage == "filter":
            return self.raw
        prev = STAGES[STAGES.index(stage) - 1]
        if prev not in self.data:
            raise ValueError(f"Finish the {prev} step first.")
        return self.data[prev]

    # ------------------------------------------------------------ plans
    def _local_plan(self, stage: str, df: pd.DataFrame, facts: dict | None) -> list[dict]:
        ctx = self.ctx
        if stage == "prepare":
            acts = self._split_safe(df, plan_prepare(df, ctx))
            for a in acts:
                if a["op"] == "scale" and self.task == "Reinforcement Learning":
                    import re
                    a["params"]["columns"] = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                                              and not re.search(RL_ROLES, c.lower())]
            return acts
        acts = plan_clean(df, ctx, facts)
        if stage == "filter":
            return number([a for a in acts if a["op"] in FILTER_OPS], "clean")
        rest = [a for a in acts if a["op"] not in ("fix_dtype", "normalize_categories") and
                not (a["op"] == "drop_columns" and a["risk"] == "review")]
        out = []
        for a in rest:
            if a["op"] != "remove_outliers":
                out.append(a)
                continue
            typed = facts["typed"]
            cols = [c for c in a["params"]["columns"] if c != self.target]
            if self.target in a["params"]["columns"]:
                out.append(make("remove_outliers", {"columns": [self.target], "method": "iqr", "factor": 3.0,
                                                    "max_fraction": 0.02},
                                "Rows with an impossible-looking target value (beyond 3 IQR, at most 2% of rows) are removed; "
                                "changing the value you predict would distort the model.", risk="medium"))
            if cols:
                out.append(make("cap_outliers", {"columns": cols, "factor": 3.0 if self._heavy(typed, cols) else 1.5},
                                "Extreme values are pulled back to the IQR limits, so no rows are lost.", risk="medium"))
        return number(out, "clean")

    @staticmethod
    def _split_safe(df, acts):
        """Averages of the target would leak into a later train/test split of the single file,
        so many-valued categories get one column per value instead (frequency only for huge sets)."""
        hard, rest, at = [], [], None
        for a in acts:
            if a["op"] == "encode_categorical" and a["params"]["method"] in ("target", "frequency"):
                hard += a["params"]["columns"]
                at = len(rest) if at is None else at
            else:
                rest.append(a)
        if hard:
            wide, huge = [], []
            for c in hard:
                top = df[c].value_counts(normalize=True).head(200)
                (wide if df[c].nunique() <= 200 or top.sum() >= 0.6 else huge).append(c)
            new = []
            if wide:
                new.append(make("encode_categorical", {"columns": wide, "method": "onehot"},
                                "Categories such as city names get one 0/1 column each (up to 200), "
                                "which keeps their information and is safe to split later."))
            if huge:
                new.append(make("encode_categorical", {"columns": huge, "method": "frequency"},
                                "Too many different values for separate columns: replaced by how often each appears."))
            rest[at:at] = new
        return number(rest, "prepare")

    @staticmethod
    def _heavy(df, cols) -> bool:
        """With skewed data the 1.5 IQR rule would flag too much; use the wider 3 IQR limit."""
        worst = 0.0
        for c in cols:
            q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
            w = 1.5 * (q3 - q1)
            worst = max(worst, float(((df[c] < q1 - w) | (df[c] > q3 + w)).mean()))
        return worst > 0.05

    def plan(self, stage: str, ai=None, progress=None) -> dict:
        df, ctx = self._input(stage), self.ctx
        _say(progress, 0.15, "Measuring the data")
        facts = None if stage == "prepare" else gather_facts(df, ctx)
        actions = self._local_plan(stage, df, facts)
        notes, warns, used_ai = "", [], False
        if ai is not None and stage != "filter":
            _say(progress, 0.5, "Asking the AI for a plan")
            try:
                st = "prepare" if stage == "prepare" else "clean"
                prof = facts["profile"] if facts else profile_df(df, self.target)
                acts, notes, warns = ai.propose(st, ctx, prof, findings_from_facts(facts) if facts else None,
                                                list(df.columns))
                if acts:
                    for a in acts:
                        if a["op"] == "encode_categorical" and a["params"]["method"] == "target":
                            a["params"]["method"] = "frequency"
                    if stage == "repair" and not any(a["op"] == "drop_rows_zero" for a in acts):
                        acts = [a for a in actions if a["op"] == "drop_rows_zero"] + acts
                    actions, used_ai = (self._split_safe(df, acts) if stage == "prepare" else number(acts, st)), True
                else:
                    warns.append("The AI returned no usable steps; showing the built-in plan.")
            except Exception as e:  # noqa: BLE001
                warns.append(f"AI unavailable ({e}). Showing the built-in plan.")
        for a in actions:
            a["title"] = describe(a)
        self.actions[stage] = actions
        return {"actions": actions, "notes": notes, "warnings": warns, "used_ai": used_ai}

    # ------------------------------------------------------------ apply
    def apply(self, stage: str, ids: list[str] | None = None, progress=None) -> dict:
        df = self._input(stage).copy()
        if stage not in self.actions:
            self.plan(stage)
        chosen = [a for a in self.actions[stage] if (a["selected"] if ids is None else a["id"] in ids)]
        actions = self.actions[stage]
        self._clear_from(stage)
        self.actions[stage] = actions
        if stage == "filter":
            recipe = Recipe(self.target)
        else:
            recipe = self.recipes[STAGES[STAGES.index(stage) - 1]].copy()
        logs, applied = [], []
        for i, a in enumerate(chosen):
            _say(progress, 0.05 + 0.75 * i / max(1, len(chosen)), a["title"][:60])
            df = self._run(recipe, stage, df, a, logs, applied)
        if stage == "prepare":
            df = self._safety_net(recipe, df, logs, applied)
            df = recipe.finish(df)
        if not len(df):
            raise ValueError("Those steps would remove every row. Untick a row-removing step and try again.")
        self.data[stage], self.recipes[stage], self.logs[stage] = df, recipe, logs
        self.applied = getattr(self, "applied", {})
        self.applied[stage] = applied
        os.makedirs(self.folder, exist_ok=True)
        if stage == "prepare" and self.holdout:
            _say(progress, 0.82, "Learning from training rows only")
            self.split = self.leak_safe_split()
            if self.split:
                df = pd.concat([self.split["train"], self.split["test"]], ignore_index=True)
                self.data[stage], self.recipes[stage] = df, self.split["recipe"]
        _say(progress, 0.85, "Saving the changed dataset")
        path = os.path.join(self.folder, FILES[stage])
        df.to_csv(path, index=False)
        _say(progress, 0.93, "Scoring quality")
        if self.before_score is None:
            self.before_score = score_dataset(self.raw, self.ctx)
        self.scores[stage] = score_dataset(df, self.ctx)
        return self.stage_result(stage)

    def _run(self, recipe, stage, df, a, logs, applied):
        va, _ = validate_plan([a], list(df.columns), "prepare" if stage == "prepare" else "clean",
                              self.target, source=a.get("source", "local"))
        if not va:
            return df
        va = va[0]
        va["title"], va["source"] = a.get("title") or describe(a), a.get("source", "local")
        before = list(df.columns)
        df, log = (recipe.prepare if stage == "prepare" else recipe.clean)(df, va)
        log["short"] = short_label(va)
        log["removed"] = [c for c in before if c not in df.columns]
        log["added"] = [c for c in df.columns if c not in before]
        log["touched"] = va["params"].get("columns") if isinstance(va["params"].get("columns"), list) else []
        logs.append(log)
        applied.append(va)
        return df

    def _safety_net(self, recipe, df, logs, applied):
        """Guarantee the promise: nothing is left that would stop model.fit()."""
        algo = self.ctx["algo"]
        if not algo.numeric_only:
            return df
        if recipe.defaults is None:
            recipe.remember_defaults(df)

        def step(op, params, why):
            nonlocal df
            a = make(op, params, why, source="safety")
            a["title"] = describe(a)
            df = self._run(recipe, "prepare", df, a, logs, applied)

        feats = lambda: [c for c in df.columns if c != self.target]  # noqa: E731
        t = self.target
        if t and self.ctx["kind"] == "classification" and not pd.api.types.is_numeric_dtype(df[t]):
            step("encode_target", {}, "Class labels become integers.")
        dates = [c for c in feats() if pd.api.types.is_datetime64_any_dtype(df[c])]
        if dates:
            step("datetime_expand", {"columns": dates, "parts": ["year", "month", "day", "dayofweek"]}, "Dates to numbers.")
        bools = [c for c in feats() if is_text(df[c]) and column_kind(df[c]) == "bool"]
        if bools:
            step("bool_to_int", {"columns": bools}, "Yes/No to 0/1.")
        other = [c for c in feats() if not pd.api.types.is_numeric_dtype(df[c])]
        if other:
            step("encode_categorical", {"columns": other, "method": "frequency"}, "Remaining text to numbers.")
        num = df[feats()].replace([np.inf, -np.inf], np.nan)
        gaps = [c for c in num.columns if num[c].isna().any()]
        if gaps:
            df[gaps] = num[gaps].fillna(num[gaps].median()).fillna(0)
        return df

    def stage_result(self, stage: str) -> dict:
        df = self.data[stage]
        head = df.head(6)
        return {"rows": len(df), "cols": df.shape[1], "file": FILES[stage], "folder": self.folder,
                "log": [{k: l[k] for k in ("title", "detail", "source")} for l in self.logs[stage]],
                "score": self.scores[stage]["overall"], "score_before": self.before_score["overall"],
                "columns": list(df.columns),
                "preview": [[_cell(v) for v in row] for row in head.values.tolist()]}

    # ------------------------------------------------------------ autopilot
    def autopilot(self, ai=None, progress=None, checkpoint=None) -> dict:
        """Run filter, repair, preprocess and the re-check with the recommended choices."""
        used, warns = [], []
        for i, stage in enumerate(STAGES):
            def sub(f, m, i=i):
                _say(progress, (i + f) / 3.6, m)
            plan = self.plan(stage, ai, sub)
            if plan["used_ai"]:
                used.append(stage)
            warns += [w for w in plan["warnings"] if w.startswith(("AI ", "The AI "))]
            self.apply(stage, None, sub)
            if checkpoint:                      # a finished stage survives a later Cancel
                checkpoint(stage, self.scores[stage]["overall"])
        _say(progress, 0.9, "Re-checking everything")
        out = self.recheck(progress)
        out["ai"] = {"connected": ai is not None, "used": used, "warnings": list(dict.fromkeys(warns))}
        return out

    # ------------------------------------------------------------ 6 recheck
    def recheck(self, progress=None) -> dict:
        if "prepare" not in self.data:
            raise ValueError("Finish the preprocess step first.")
        df, ctx = self.data["prepare"], self.ctx
        algo, t = ctx["algo"], self.recipes["prepare"].names.get(self.target, self.target)
        feats = [c for c in df.columns if c != t]
        items = []

        def add(name, ok, detail, level="error"):
            items.append({"name": name, "ok": bool(ok), "detail": detail, "level": level})

        gaps = int(df.isna().sum().sum())
        add("No missing values", gaps == 0 or algo.nan_ok, f"{gaps:,} empty cells")
        non = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
        add("Every input is numeric", not non or not algo.numeric_only,
            "text kept on purpose for the transformer" if non and not algo.numeric_only else f"{len(non)} non-numeric")
        num = df.select_dtypes(include=[np.number])
        add("No infinite values", not np.isinf(num.to_numpy(dtype="float64")).any(), "checked every cell")
        if t:
            add("Target is model-ready", pd.api.types.is_numeric_dtype(df[t]) and df[t].notna().all(), f"column '{t}'")
            suspects = [c for c in feats if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2
                        and abs(df[[c, t]].head(20000).rank().corr().iloc[0, 1]) >= 0.98]
            add("No leaked target columns", not suspects, ", ".join(suspects) or "none found")
        const = [c for c in feats if df[c].nunique() <= 1]
        add("No constant columns", not const, ", ".join(const[:5]) or "none", "warn")
        dups = int(df.duplicated().sum())
        add("No duplicate rows", dups == 0, f"{dups:,} identical rows (can happen after columns are removed)", "warn")
        add("Enough rows to split", len(df) >= 20, f"{len(df):,} rows", "warn")

        _say(progress, 0.93, "Plug-and-train test on the saved file")
        self.proof = self.plug_and_train()
        add("Trains with no extra preprocessing", self.proof["ok"], self.proof["detail"])
        if self.holdout:
            add("Fill values learned from training rows only", bool(self.split),
                f"{len(self.split['train']):,} training and {len(self.split['test']):,} test rows"
                + (f"; {len(self.split['left_out'])} test row(s) with an impossible {self.target} are set aside "
                   "in test_left_out.csv" if len(self.split["left_out"]) else "") if self.split
                else "too few rows to hold some back", "warn")
        _say(progress, 0.95, "Deeper audit of rows and labels")
        self.audit = audit(df, t if self.target else None, ctx["kind"],
                           len(self.split["train"]) if self.split else None)
        ready = all(i["ok"] for i in items if i["level"] == "error")
        self.checks = {"ready": ready, "items": items, "proof": self.proof,
                       "audit": {"findings": self.audit["findings"], "flagged": len(self.audit["rows"]),
                                 "not_covered": self.audit["not_covered"]},
                       "score": self.scores["prepare"]["overall"], "score_before": self.before_score["overall"]}
        return self.checks

    def plug_and_train(self) -> dict:
        """Read the saved CSV exactly as a user would, split it and fit a model."""
        algo, ctx = self.ctx["algo"], self.ctx
        if not algo.numeric_only:
            return {"ok": True, "detail": "skipped: this algorithm reads raw text"}
        if self.task == "Reinforcement Learning":
            return {"ok": True, "detail": "skipped: reinforcement learning needs an environment or RL library"}
        try:
            df = pd.read_csv(os.path.join(self.folder, FILES["prepare"]), nrows=20000)
            t = self.recipes["prepare"].names.get(self.target, self.target)
            if ctx["kind"] in ("regression", "classification") and t:
                imp, est = pick(ctx["kind"], self.algo_name if self.algo_name != AUTO else "gradient")
                scope: dict = {}
                exec(imp, scope)  # noqa: S102 - fixed strings from codegen, not user or AI input
                model = eval(est, scope)  # noqa: S307
                X, y = df.drop(columns=[t]), df[t]
                if self.split:
                    a, b = (pd.read_csv(os.path.join(self.folder, n)) for n in ("train.csv", "test.csv"))
                    Xa, ya, Xb, yb = a.drop(columns=[t]), a[t], b.drop(columns=[t]), b[t]
                else:
                    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42)
                score = model.fit(Xa, ya).score(Xb, yb)
                metric = "R²" if ctx["kind"] == "regression" else "accuracy"
                return {"ok": True, "detail": f"{type(model).__name__} fitted; test {metric} {score:.3f}",
                        "model": type(model).__name__, "metric": metric, "score": round(float(score), 4)}
            if self.task == "Clustering":
                from sklearn.cluster import KMeans
                KMeans(3, n_init=3, random_state=0).fit(df.head(5000))
                return {"ok": True, "detail": "K-Means fitted on the saved file"}
            from sklearn.decomposition import PCA
            PCA(2).fit(df.head(5000))
            return {"ok": True, "detail": "PCA fitted on the saved file"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:200]}

    # ------------------------------------------------------------ 7 visualise
    def visuals(self) -> dict:
        if "prepare" not in self.data:
            raise ValueError("Finish the preprocess step first.")
        raw, rep, ready = self.raw, self.data["repair"], self.data["prepare"]
        out: dict = {"score": {"before": self.before_score, "after": self.scores["prepare"]}, "formulas": FORMULAS,
                     "timeline": [{"name": "Original", "score": self.before_score["overall"]}] +
                                 [{"name": n, "score": self.scores[s]["overall"]}
                                  for s, n in zip(STAGES, ("Filtered", "Repaired", "Model-ready"))]}
        miss = (raw.isna().mean() * 100).sort_values(ascending=False).head(8)
        out["missing"] = [{"column": c, "before": round(float(v), 2),
                           "after": round(float(rep[c].isna().mean() * 100), 2) if c in rep.columns else None}
                          for c, v in miss.items() if v > 0]
        hists = []
        for c in [c for c in rep.columns if c in raw.columns]:
            if not pd.api.types.is_numeric_dtype(rep[c]) or rep[c].nunique() <= 10:
                continue
            a = to_numeric_clean(raw[c]).dropna().astype(float)
            b = rep[c].dropna().astype(float)
            lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
            if not hi > lo:
                continue
            bins = np.linspace(lo, hi, 25)
            ha = np.histogram(a.clip(lo, hi), bins)[0] / max(1, len(a))
            hb = np.histogram(b.clip(lo, hi), bins)[0] / max(1, len(b))
            hists.append({"column": c, "lo": float(lo), "hi": float(hi), "before": ha.tolist(), "after": hb.tolist(),
                          "target": c == self.target})
        hists.sort(key=lambda h: (not h["target"], -sum(abs(x - y) for x, y in zip(h["before"], h["after"]))))
        out["histograms"] = hists[:4]
        num = ready.head(20000).select_dtypes(include=[np.number])
        t = self.recipes["prepare"].names.get(self.target, self.target)
        if num.shape[1] >= 2:
            corr = num.corr().fillna(0)
            order = list(corr[t].abs().sort_values(ascending=False).index) if t in corr else \
                list(corr.abs().sum().sort_values(ascending=False).index)
            order = order[:9]
            out["correlation"] = {"columns": order, "values": corr.loc[order, order].round(2).values.tolist()}
        out["journey"] = self.journey()
        out["shape"] = {"rows": [len(raw), len(ready)], "cols": [raw.shape[1], ready.shape[1]],
                        "missing": [int(raw.isna().sum().sum()), int(ready.isna().sum().sum())]}
        if t in num and num.shape[1] >= 2 and self.target:
            rel = num.corr()[t].drop(t).dropna()
            rel = rel.reindex(rel.abs().sort_values(ascending=False).index)[:10]
            out["drivers"] = [{"column": c, "value": round(float(v), 3)} for c, v in rel.items()]
        return out

    def journey(self) -> list[dict]:
        """What happened to each original column."""
        out = []
        for col in self.raw.columns:
            alive, events = [col], []
            for stage in STAGES:
                for l in self.logs.get(stage, []):
                    hit = [c for c in alive if c in (l["touched"] or []) or c in l["removed"]]
                    if not hit:
                        continue
                    events.append(l["short"])
                    made = [a for a in l["added"] if any(a.startswith((h + "_", h + "=")) for h in hit)]
                    alive = [c for c in alive if c not in l["removed"]] + made
            names, final = self.recipes["prepare"].names, set(self.data["prepare"].columns)
            out.append({"column": col, "events": list(dict.fromkeys(events)), "result": [names.get(c, c) for c in alive if names.get(c, c) in final],
                        "target": col == self.target})
        return out

    # ------------------------------------------------------------ 8 suggest + export
    def suggest(self, progress=None) -> dict:
        if "prepare" not in self.data:
            raise ValueError("Finish the preprocess step first.")
        ready, clean = self.split["train"] if self.split else self.data["prepare"], self.data["repair"]
        ctx = dict(self.ctx, target=self.recipes["prepare"].names.get(self.target, self.target))
        b = run_benchmark(ready, clean.rename(columns={self.target: ctx["target"]}) if self.target else clean, ctx, progress)
        for r in b["results"]:
            if not np.isfinite(r["score"]):
                r["score"] = None
        b["selected"] = self.algo_name
        self.bench = b
        return b

    def evaluate(self, progress=None) -> dict:
        """Fit the chosen (or suggested) model on the training rows and score it on unseen test rows."""
        if "prepare" not in self.data:
            raise ValueError("Finish the preprocess step first.")
        ready, kind = self.data["prepare"], self.ctx["kind"]
        num = ready.select_dtypes(include=[np.number]).fillna(0)
        if self.task == "Clustering":
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
            x = num.sample(min(len(num), 5000), random_state=0)
            tries = []
            for k in range(2, min(7, len(x))):
                labels = KMeans(k, n_init=4, random_state=0).fit_predict(x)
                if len(set(labels)) > 1:
                    tries.append({"k": k, "score": round(float(silhouette_score(x, labels)), 3)})
            return {"kind": "clustering", "tries": tries}
        if self.task == "Dimensionality Reduction":
            from sklearn.decomposition import PCA
            ratio = PCA().fit(num.head(20000)).explained_variance_ratio_
            return {"kind": "reduction", "cumulative": [round(float(v), 4) for v in np.cumsum(ratio)[:15]]}
        if kind not in ("regression", "classification") or not self.target:
            return {"kind": "none", "reason": "Reinforcement learning is scored inside its environment, not on a table."}

        if not self.split:
            return {"kind": "none", "reason": "There are too few rows to hold some back for testing."}
        train, test, t = self.split["train"], self.split["test"], self.split["t"]
        if not len(test) or train[t].nunique() < 2 or any(not pd.api.types.is_numeric_dtype(train[c]) for c in train):
            return {"kind": "none", "reason": "This algorithm reads raw text, or the test rows are unusable."}
        algo = self.algo_name if self.algo_name != AUTO else ((self.bench or {}).get("best") or "gradient")
        imp, est = pick(kind, algo)
        scope: dict = {}
        exec(imp, scope)  # noqa: S102 - fixed strings from codegen
        model = eval(est, scope)  # noqa: S307
        if type(model).__name__.startswith(("SV", "KNeighbors")) and len(train) > 20000:
            train = train.sample(20000, random_state=0)
        X, y, Xt, yt = train.drop(columns=[t]), train[t], test.drop(columns=[t]), test[t]
        _say(progress, 0.35, "Training the model")
        model.fit(X, y)
        # rows set aside by the split for an impossible target value: say what they would do to the score
        excluded, score_all = 0, None
        aside = self.split["left_out"] if self.split else None
        if kind == "regression" and aside is not None and len(aside):
            excluded = len(aside)
            both = pd.concat([test, aside], ignore_index=True)
            score_all = float(model.score(both.drop(columns=[t]), both[t]))
        pred = model.predict(Xt)
        out = {"kind": kind, "model": type(model).__name__, "target": self.target,
               "train_rows": len(train), "test_rows": len(yt),
               "excluded": excluded, "score_all": score_all}
        if kind == "regression":
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            keep = np.random.RandomState(0).permutation(len(yt))[:350]
            out.update(score=float(r2_score(yt, pred)), train_score=float(model.score(X, y)),
                       mae=float(mean_absolute_error(yt, pred)), rmse=float(mean_squared_error(yt, pred) ** 0.5),
                       points=[[float(yt.iloc[i]), float(pred[i])] for i in keep])
        else:
            from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                                         precision_score, recall_score)
            labels = sorted(set(y.unique()) | set(yt.unique()))
            avg = {"average": "binary", "pos_label": labels[-1]} if len(labels) == 2 else {"average": "macro"}
            names = next((s.classes for s in self.recipes["prepare"].pipeline.steps if s.op == "encode_target"), None)
            name = lambda v: str(names[int(v)]) if names else str(v)  # noqa: E731
            p, r, f, n = precision_recall_fscore_support(yt, pred, labels=labels, zero_division=0)
            out.update(score=float(accuracy_score(yt, pred)), train_score=float(model.score(X, y)),
                       precision=float(precision_score(yt, pred, zero_division=0, **avg)),
                       recall=float(recall_score(yt, pred, zero_division=0, **avg)),
                       f1=float(f1_score(yt, pred, zero_division=0, **avg)),
                       average=f"for class '{name(labels[-1])}'" if len(labels) == 2 else "average over all classes",
                       classes=[{"name": name(c), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                 "rows": int(n[i])} for i, c in enumerate(labels)][:12])
            if len(labels) <= 12:
                out["confusion"] = confusion_matrix(yt, pred, labels=labels).tolist()
        _say(progress, 0.7, "Finding the columns that matter")
        try:
            from sklearn.inspection import permutation_importance
            sample = Xt.sample(min(len(Xt), 500), random_state=0)
            if sample.shape[1] <= 400:
                imp_ = permutation_importance(model, sample, yt.loc[sample.index], n_repeats=3, random_state=0)
                top = np.argsort(imp_.importances_mean)[::-1][:8]
                out["importance"] = [{"column": sample.columns[i], "value": float(imp_.importances_mean[i])}
                                     for i in top if imp_.importances_mean[i] > 0]
        except ValueError:
            pass
        return out

    def flagged_rows(self, limit: int = 100) -> dict:
        check = self._rows_to_check()
        if check is None:
            return {"columns": [], "rows": [], "total": 0}
        head = check.head(limit).astype(object).where(check.head(limit).notna(), None)
        return {"columns": [str(c) for c in check.columns], "total": len(check),
                "rows": [[None if v is None else str(v)[:40] for v in row] for row in head.values.tolist()]}

    def _rows_to_check(self) -> pd.DataFrame | None:
        """The audit's flagged rows, shown with their readable values from before encoding."""
        if not getattr(self, "audit", None) or not self.audit["rows"]:
            return None
        pos = list(self.audit["rows"])
        if self.split:
            readable = self.data["filter"].loc[[self.split["source"][i] for i in pos]]
        else:
            readable = self.data["prepare"].iloc[pos]
        out = readable.reset_index(drop=True)
        out.insert(0, "why_check", [self.audit["rows"][i] for i in pos])
        out.insert(0, "row_in_cleaned_data", [i + 2 for i in pos])   # as numbered in a spreadsheet
        return out

    def combine_options(self) -> dict:
        if "prepare" not in self.data:
            return {"available": False, "reason": "Finish the preprocessing step first."}
        return hybrid.options(self.task, self.ctx["kind"], self.target)

    def combine(self, models: list[str], method: str = "stack", pca: bool = False, clusters: bool = False,
                progress=None) -> dict:
        """Several algorithms as one model: scores, a verdict and the code to run it."""
        opts = self.combine_options()
        if not opts["available"]:
            raise ValueError(opts["reason"])
        models = [str(m) for m in (models or [])]
        if opts["mode"] == "clustering":
            out = hybrid.combine_clusters(self.data["prepare"], models, bool(pca), progress)
        else:
            if not self.split:
                raise ValueError("Apply the preprocessing step again so the training and test files are made.")
            out = hybrid.combine_supervised(self.split["train"], self.split["test"], self.target, opts["mode"],
                                            models, method, bool(pca), bool(clusters), progress)
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, "hybrid_model.py"), "w", encoding="utf-8") as f:
            f.write(out["script"])
        with open(os.path.join(self.folder, "hybrid_model.ipynb"), "w", encoding="utf-8") as f:
            f.write(build_notebook(out["script"]))
        out["folder"] = self.folder
        return out

    def export(self, progress=None, formats=None) -> dict:
        """Write the model-ready file, leak-safe train/test files, starter code, recipe and report."""
        if "prepare" not in self.data:
            raise ValueError("Finish the preprocess step first.")
        os.makedirs(self.folder, exist_ok=True)
        ready, ctx = self.data["prepare"], self.ctx
        t = self.recipes["prepare"].names.get(self.target, self.target)
        formats = clean_formats(formats)
        frames = {"cleaned_data": ready}
        # tasks without an answer column also get a train / test pair, though nothing forces them to use it
        parts = self.split or self.leak_safe_split()
        if parts:
            frames.update(train=parts["train"], test=parts["test"])
        check = self._rows_to_check()
        if check is not None:
            frames["rows_to_check"] = check
        notes = []
        # CSV is always written: the training script reads it
        for i, (stem, frame) in enumerate(frames.items()):
            _say(progress, 0.05 + 0.6 * i / len(frames), f"Writing {stem}")
            notes += write_table(frame, self.folder, stem, list(dict.fromkeys(["csv", *formats])))[1]
        algo = self.algo_name if self.algo_name != AUTO else ((self.bench or {}).get("best") or "gradient")
        script = build_script(self.task, ctx["kind"], t, algo, holdout=bool(self.split))
        for fname, text in (("train.py", script), ("train.ipynb", build_notebook(script))):
            with open(os.path.join(self.folder, fname), "w", encoding="utf-8") as f:
                f.write(text)
        split = {"train_rows": len(parts["train"]), "test_rows": len(parts["test"]),
                 "left_out": len(parts["left_out"])} if parts else None
        _say(progress, 0.8, "Saving the recipe and report")
        with open(os.path.join(self.folder, "recipe.pkl"), "wb") as f:
            pickle.dump(self.recipes["prepare"], f)
        with open(os.path.join(self.folder, "change_log.json"), "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "target": self.target, "algorithm": self.algo_name, "steps": self.logs,
                       "score_before": self.before_score, "score_after": self.scores["prepare"]}, f, indent=2, default=str)
        self._report()
        return {"folder": self.folder, "script": script, "split": split, "notes": notes, "formats": formats,
                "files": sorted(os.listdir(self.folder))}

    @property
    def holdout(self) -> bool:
        """True when there is an answer column, so a test set must be kept away from all learning."""
        return bool(self.target) and self.ctx["kind"] in ("regression", "classification") \
            and self.task != "Reinforcement Learning"

    def leak_safe_split(self) -> dict | None:
        """Split first, then learn medians, limits and encoders on the training rows only."""
        base = self.data["filter"]
        if self.target:
            base = base[base[self.target].notna()]
            if any(a["op"] == "drop_rows_zero" for a in self.applied.get("repair", [])):
                base = base[base[self.target] != 0]  # no real answer to test against
        if len(base) < 20 or self.task == "Reinforcement Learning":
            return None
        strat = None
        if self.target and self.ctx["kind"] == "classification" and base[self.target].value_counts().min() > 1:
            strat = base[self.target]
        try:
            train, test = train_test_split(base, test_size=0.2, random_state=42, stratify=strat)
        except ValueError:
            train, test = train_test_split(base, test_size=0.2, random_state=42)
        seen = set(train[self.target].dropna()) if self.target else set()
        recipe = self.recipes["filter"].copy()
        start, logs, applied = len(recipe.steps), [], []
        limits = None
        for a in self.applied.get("repair", []):
            if a["op"] == "remove_outliers" and self.target in a["params"]["columns"] \
                    and pd.api.types.is_numeric_dtype(train[self.target]):
                q1, q3 = train[self.target].quantile(0.25), train[self.target].quantile(0.75)
                wide = a["params"].get("factor", 3.0) * (q3 - q1)
                limits = (q1 - wide, q3 + wide)
            train = self._run(recipe, "repair", train, a, logs, applied)
        seen_range = (train[self.target].min(), train[self.target].max()) if limits else None
        for a in self.applied.get("prepare", []):
            train = self._run(recipe, "prepare", train, a, logs, applied)
        train = self._safety_net(recipe, train, logs, applied)
        train_rows = train.index
        train = recipe.finish(train)
        if self.target and self.ctx["kind"] == "classification":
            test = test[test[self.target].isin(seen)]  # a class absent from training cannot be scored
        test = recipe.transform(test, start).reindex(columns=train.columns)
        t = recipe.names.get(self.target, self.target)
        if t:
            test = test[test[t].notna()]
        test = test.fillna(train.median(numeric_only=True))
        # A target value removed from training as impossible (a typing error) must not decide the test score
        # either. "Impossible" = beyond the training limits AND outside everything left in training.
        left_out = test.iloc[0:0]
        if limits and t:
            y = base.loc[test.index, self.target]
            odd = ((y < limits[0]) | (y > limits[1])) & ((y < seen_range[0]) | (y > seen_range[1]))
            left_out, test = test[odd.to_numpy()], test[~odd.to_numpy()]
        source = list(train_rows) + list(test.index)   # which original rows these are
        train, test = train.reset_index(drop=True), test.reset_index(drop=True)
        train.to_csv(os.path.join(self.folder, "train.csv"), index=False)
        test.to_csv(os.path.join(self.folder, "test.csv"), index=False)
        aside = os.path.join(self.folder, "test_left_out.csv")
        if len(left_out):
            left_out.to_csv(aside, index=False)
        elif os.path.exists(aside):
            os.remove(aside)
        return {"train": train, "test": test, "recipe": recipe, "source": source, "t": t,
                "left_out": left_out.reset_index(drop=True)}

    def apply_to_new(self, path: str, progress=None) -> dict:
        """Prepare a new file (for prediction) with exactly the same recipe."""
        if "prepare" not in self.recipes:
            raise ValueError("Finish the preprocess step first.")
        df, _ = load_dataset(path, progress)
        out = self.recipes["prepare"].transform(normalize_missing(df))
        os.makedirs(self.folder, exist_ok=True)
        name = "new_data_ready.csv"
        out.to_csv(os.path.join(self.folder, name), index=False)
        return {"rows": len(out), "cols": out.shape[1], "file": name, "folder": self.folder}

    def _report(self):
        e = html.escape
        b, a = self.before_score, self.scores["prepare"]
        rows = "".join(f"<tr><td>{e(k)}</td><td>{b['components'][k]:.0f}</td><td>{a['components'][k]:.0f}</td>"
                       f"<td>{e(FORMULAS[k])}</td></tr>" for k in a["components"])
        steps = "".join(f"<tr><td>{e(l['title'])}</td><td>{e(l['detail'])}</td><td>{l['rows_after']:,}</td>"
                        f"<td>{l['cols_after']}</td></tr>" for s in STAGES for l in self.logs.get(s, []))
        bench = "".join(f"<tr><td>{e(r['name'])}</td><td>{e(r['metric'])}</td><td>"
                        f"{'' if r['score'] is None else format(r['score'], '.3f')}</td><td>{e(r['extra'])}</td></tr>"
                        for r in (self.bench or {}).get("results", []))
        limit_items = "".join(f"<li>{e(x)}</li>" for x in LIMITS.values())
        doc = f"""<!doctype html><meta charset="utf-8"><title>Data quality report</title>
<style>body{{font:14px/1.55 "Segoe UI",system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 20px;color:#14213d}}
table{{width:100%;border-collapse:collapse;margin:8px 0 28px}}td,th{{border-bottom:1px solid #e3e8f2;padding:6px 8px;text-align:left}}
b{{font-size:34px}}</style><h1>Data quality report</h1>
<p>{e(self.info['name'])} · {e(self.task)} · target {e(self.target or 'none')} · algorithm {e(self.algo_name)}</p>
<p>Quality <b>{b['overall']:.0f}</b> → <b>{a['overall']:.0f}</b> out of 100</p>
<table><tr><th>Component</th><th>Before</th><th>After</th><th>Measure</th></tr>{rows}</table>
<h2>Changes</h2><table><tr><th>Step</th><th>Result</th><th>Rows</th><th>Columns</th></tr>{steps}</table>
<h2>Algorithm suggestions</h2><table><tr><th>Algorithm</th><th>Metric</th><th>Score</th><th>Note</th></tr>{bench}</table>
<h2>Limits to know</h2><ul>{limit_items}</ul>"""
        with open(os.path.join(self.folder, "quality_report.html"), "w", encoding="utf-8") as f:
            f.write(doc)


def _cell(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)[:40]
