"""End-to-end checks: the exported file must train with only load, split, fit.  python tests/test_engine.py"""
import os, pickle, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from make_house_data import make_house_data
from app.engine.flow import Flow
from app.engine.profiling import to_datetime_safe

TMP = tempfile.mkdtemp(); PASSED = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  [{extra}]")); PASSED.append(bool(cond))

check("day-first dates read correctly",
      to_datetime_safe(pd.Series(["05-03-2024", "25-03-2024", "2024-03-07"])).dt.strftime("%m-%d").tolist() == ["03-05", "03-25", "03-07"])
check("month-first dates still work",
      to_datetime_safe(pd.Series(["03/05/2024", "03/25/2024"])).dt.strftime("%m-%d").tolist() == ["03-05", "03-25"])

r = np.random.RandomState(0); n = 500
CASES = {
    "house": (make_house_data(), "Regression", "price", "Linear / Ridge Regression"),
    "titanic": (pd.DataFrame({"PassengerId": range(n), "Survived": r.randint(0, 2, n), "Name": [f"P, Mr. {i}" for i in range(n)],
                 "Sex": r.choice(["male", "female"], n), "Age": np.where(r.rand(n) < .2, np.nan, r.randint(1, 80, n)),
                 "Fare": r.lognormal(3, 1, n), "Cabin": np.where(r.rand(n) < .77, None, "C85"),
                 "Embarked": r.choice(["S", "C", "Q", None], n)}), "Classification", "Survived", "Logistic Regression"),
    "words": (pd.DataFrame({"a [x]": r.rand(n), "b<y>": r.choice(["p[1]", "q<2", "r,3"], n), "when": pd.date_range("2024-01-01", periods=n, freq="7h").strftime("%d-%m-%Y"),
               "city": r.choice(["Pune", "Delhi", "मुंबई"], n), "ok": r.choice(["Yes", "No"], n)}), "Classification", "ok", None),
    "currency": (pd.DataFrame({"a": r.rand(n), "price": [f"₹{int(v):,}" for v in r.randint(1000, 900000, n)]}), "Regression", "price", "Random Forest Regressor"),
    "cluster": (pd.DataFrame({"a": r.rand(n), "b": r.rand(n), "c": r.choice(list("xyz"), n)}), "Clustering", None, "K-Means"),
    "rl": (pd.DataFrame({"s1": r.randn(n), "action": r.randint(0, 3, n), "reward": r.randn(n), "done": r.randint(0, 2, n)}), "Reinforcement Learning", None, "PPO"),
    "text": (pd.DataFrame({"review": [" ".join(r.choice(["good", "bad", "great", "poor", "item", "box"], 8)) + f" no{i}" for i in range(n)],
              "label": r.choice(["p", "n"], n)}), "NLP", "label", "TF-IDF + Linear model"),
}
for name, (df, task, target, algo) in CASES.items():
    path = os.path.join(TMP, name + ".csv"); df.to_csv(path, index=False)
    try:
        f = Flow(os.path.join(TMP, "work"))
        f.load(path); f.configure(task, target, algo)
        res = f.autopilot()
        bad = [i for i in res["items"] if not i["ok"] and i["level"] == "error"]
        check(f"{name}: ML-ready and trains", res["ready"] and not bad, str(bad))
        f.visuals(); f.suggest(); out = f.export()
        for file in ("step1_filtered.csv", "step2_repaired.csv", "cleaned_data.csv"):
            assert os.path.exists(os.path.join(out["folder"], file)), file
        run = subprocess.run([sys.executable, "train.py"], cwd=out["folder"], capture_output=True, text=True, timeout=300)
        check(f"{name}: generated train.py runs", run.returncode == 0, run.stderr[-400:])
        if out["split"]:
            tr, te = pd.read_csv(os.path.join(out["folder"], "train.csv")), pd.read_csv(os.path.join(out["folder"], "test.csv"))
            check(f"{name}: train/test match, no gaps", list(tr.columns) == list(te.columns) and len(te) > 0
                  and not tr.isna().any().any() and not te.isna().any().any(), f"{tr.shape} {te.shape}")
        if name == "house":
            check("house: quality improves", res["score"] > res["score_before"] + 15, f"{res['score_before']}->{res['score']}")
            check("house: leak and id columns removed", not {"price_in_thousands", "house_id", "sqft_copy"} & set(f.data["prepare"].columns))
            new = make_house_data(200, seed=11).drop(columns=["price", "price_in_thousands"])
            p2 = os.path.join(TMP, "new.csv"); new.to_csv(p2, index=False)
            a = f.apply_to_new(p2)
            got = pd.read_csv(os.path.join(a["folder"], a["file"]))
            check("apply to new file: same columns, all rows", list(got.columns) == [c for c in f.data["prepare"].columns if c != "price"]
                  and len(got) == len(new) and not got.isna().any().any(), str(got.shape))
            with open(os.path.join(out["folder"], "recipe.pkl"), "rb") as fh:
                check("recipe reloads", len(pickle.load(fh).transform(new)) == len(new))
    except Exception as e:
        import traceback; traceback.print_exc()
        check(f"{name}: no crash", False, str(e))

# ---- problems found in a real house-price file
hr = np.random.RandomState(3); m = 800
sq = hr.randint(500, 5000, m); price = (sq * hr.normal(280, 40, m)).round(); price[:12] = 0
kc = pd.DataFrame({"date": ["2014-05-%02d" % d for d in hr.randint(1, 29, m)], "price": price, "sqft_living": sq,
                   "street": [f"{hr.randint(100, 30000)}-{hr.randint(100, 30000)} {hr.randint(1, 300)}rd Ave SE" for _ in range(m)],
                   "city": hr.choice(["Kent", "Seattle", "Algona"], m), "price_per_sqft": (price / sq).round(2)})
kc.to_csv(os.path.join(TMP, "kc.csv"), index=False)
f = Flow(os.path.join(TMP, "work")); f.load(os.path.join(TMP, "kc.csv")); f.configure("Regression", "price", "Linear / Ridge Regression")
f.autopilot(); d = f.data["prepare"]
check("address ranges are not read as dates", "street" not in d.columns)
check("price_per_sqft removed as leakage", "price_per_sqft" not in d.columns)
check("zero prices removed", (d["price"] > 0).all() and len(d) <= m - 12)
check("get_dummies names, all numeric", "city_Kent" in d.columns and all(pd.api.types.is_numeric_dtype(d[c]) for c in d))
check("unchanging date part not created", "date_year" not in d.columns and "date_day" in d.columns, str(list(d.columns)))

# ---- unusable AI models are refused with a clear reason
from app.ai.client import AIClient, AIError
for bad in ("nvidia/nemotron-3.5-decision-8b:free", "nemotron-3-ultra:free"):
    try:
        AIClient("https://openrouter.ai/api/v1", "k", bad)
        check("unusable model refused: " + bad, False)
    except AIError as e:
        check("unusable model refused: " + bad, "openrouter" in str(e).lower() or "chat model" in str(e))

# ---- AI path against a fake OpenAI-compatible server
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from app.ai.client import AIClient
from app.ai.planner_ai import AIPlanner
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
PLAN = {"actions": [{"op": "impute", "params": {"columns": ["sqft", "price"], "strategy": "median"}, "reason": "fill"},
                    {"op": "run_shell", "params": {"cmd": "x"}, "reason": "bad"}], "notes": "from ai"}
class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        out = json.dumps({"choices": [{"message": {"content": json.dumps(PLAN)}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass
srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
ai = AIPlanner(AIClient(f"http://127.0.0.1:{srv.server_port}/v1", "k", "m"))
f = Flow(os.path.join(TMP, "work")); f.load(os.path.join(TMP, "house.csv")); f.configure("Regression", "price", "Random Forest Regressor")
res = f.autopilot(ai)
check("AI: unknown operation rejected, plan used", all(a["op"] != "run_shell" for a in f.actions["repair"]) and f.actions["repair"][0]["source"] == "ai")
check("AI: an incomplete AI plan still ends ML-ready (safety net)", res["ready"], str([i for i in res["items"] if not i["ok"]]))
bad = f.plan("repair", AIPlanner(AIClient("http://127.0.0.1:9/v1", "k", "m")))
check("AI down: built-in plan with a warning", not bad["used_ai"] and bad["warnings"] and bad["actions"])
srv.shutdown()

from app.engine.flow import LIMITS
import html as _html
f = Flow(os.path.join(TMP, "limits")); f.load(os.path.join(TMP, "house.csv"))
f.configure("Regression", "price", "Linear / Ridge Regression"); f.autopilot(); f.export()
rep = open(os.path.join(f.folder, "quality_report.html"), encoding="utf-8").read()
check("report lists the limits", all(_html.escape(t) in rep for t in LIMITS.values()) and "sample data" not in rep)

print(f"\n{sum(PASSED)}/{len(PASSED)} checks passed")
sys.exit(0 if all(PASSED) else 1)
