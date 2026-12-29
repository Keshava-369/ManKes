"""Checks for the 3.0 features.  python tests/test_v3.py"""
import io, json, os, shutil, sqlite3, sys, tempfile, threading, time, urllib.request, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
os.environ["APPDATA"] = tempfile.mkdtemp()
import numpy as np
import pandas as pd
import make_media
from app.engine import media
from app.engine.convert import convert_file
from app.engine.flow import Flow
from app.engine.io import load_dataset
from app.server import App, make_server

T = tempfile.mkdtemp()
failed, total = [], 0


def check(name, ok):
    global total
    total += 1
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failed.append(name)


def p(*a):
    return os.path.join(T, *a)


# ------------------------------------------------ file types in and out
base = pd.DataFrame({"code": ["00123", "00456", "07890"], "qty": [1, 2, 3], "note": ["a,b", "=1+1", "x"]})
base.to_csv(p("a.csv"), index=False)
r = convert_file(p("a.csv"), "a.csv", p("c1"), ["csv", "tsv", "xlsx", "json"])
back = pd.read_excel(p("c1", "a.xlsx"), dtype=str)
check("CSV to Excel keeps leading zeros and formulas stay text", list(back["code"]) == list(base["code"]) and back["note"][1] == "=1+1")
r = convert_file(p("c1", "a.xlsx"), "a.xlsx", p("c2"), ["csv"])
check("Excel back to CSV is unchanged", pd.read_csv(p("c2", "a.csv"), dtype=str).equals(base.astype(str)))
convert_file(p("a.csv"), "a.csv", p("c2"), ["csv"])
check("a second file with the same name does not overwrite", os.path.exists(p("c2", "a (2).csv")))

nums = pd.DataFrame({"x": [1, 2, 3], "y": ["u", "v", "w"]})
nums.to_json(p("b.json"), orient="records")
nums.to_csv(p("b.tsv"), sep="\t", index=False)
nums.to_excel(p("b.ods"), index=False, engine="odf")
nums.to_xml(p("b.xml"), index=False)
nums.to_csv(p("b.csv.gz"), index=False, compression="gzip")
with sqlite3.connect(p("b.db")) as con:
    nums.to_sql("t", con, index=False)
con.close()
with zipfile.ZipFile(p("b.zip"), "w") as z:
    z.writestr("inner/b.csv", nums.to_csv(index=False))
for ext in ("json", "tsv", "ods", "xml", "csv.gz", "db", "zip"):
    df, _ = load_dataset(p("b." + ext))
    check(f"loads .{ext}", df.shape == (3, 2) and list(df["y"].astype(str)) == ["u", "v", "w"])
with pd.ExcelWriter(p("two.xlsx")) as w:
    nums.to_excel(w, sheet_name="First one", index=False)
    nums.head(1).to_excel(w, sheet_name="Second", index=False)
r = convert_file(p("two.xlsx"), "two.xlsx", p("c3"), ["csv", "xlsx"])
check("every sheet is converted", r["tables"] == 2 and len([f for f in r["files"] if f.endswith(".csv")]) == 2)


# ------------------------------------------------ test rows never influence the training file
def make(shift_rows=()):
    g = np.random.RandomState(3)
    d = pd.DataFrame({"a": g.normal(50, 10, 300), "b": g.normal(0, 1, 300), "c": g.choice(list("xyz"), 300)})
    d["target"] = d["a"] * 2 + g.normal(0, 3, 300)
    d.loc[g.rand(300) < 0.08, "a"] = np.nan
    d.loc[list(shift_rows), "b"] = d.loc[list(shift_rows), "b"] + 0.4
    return d


def run(d, name):
    d.to_csv(p(name), index=False)
    f = Flow(p("ws"))
    f.load(p(name))
    f.configure("Regression", "target", "Linear / Ridge Regression")
    f.autopilot()
    return f


one = run(make(), "leak1.csv")
train_rows = set(one.split["train"]["target"].round(6))
test_index = make().index[~make()["target"].round(6).isin(train_rows)]
two = run(make(test_index), "leak2.csv")
check("changing only test rows leaves the training rows identical",
      len(test_index) > 30 and np.allclose(one.split["train"].to_numpy(float), two.split["train"].to_numpy(float)))

# ------------------------------------------------ a typing error in a test row must not decide the score
from make_house_data import make_house_data
make_house_data().to_csv(p("house.csv"), index=False)
f = Flow(p("ws"))
f.load(p("house.csv"))
f.configure("Regression", "price", "Linear / Ridge Regression")
res = f.autopilot()
check("house prices: exported training code reaches a sensible score", res["proof"]["score"] > 0.85)
check("house prices: impossible test rows are set aside in their own file",
      len(f.split["left_out"]) >= 1 and os.path.exists(os.path.join(f.folder, "test_left_out.csv"))
      and f.split["test"]["price"].max() < f.split["left_out"]["price"].abs().max())
m = f.evaluate()
check("model test says what the set-aside rows would do", m["excluded"] >= 1 and m["score_all"] < m["score"])

# ------------------------------------------------ audit
g = np.random.RandomState(0)
d = pd.DataFrame({"a": g.randn(400), "b": g.randn(400)})
d["target"] = np.where(d["a"] + d["b"] > 0, "yes", "no")
wrong = d.index[(d["a"] + d["b"]).abs() > 1.2][:8]
d.loc[wrong, "target"] = np.where(d.loc[wrong, "target"] == "yes", "no", "yes")
d.to_csv(p("audit.csv"), index=False)
f = Flow(p("ws"))
f.load(p("audit.csv"))
f.configure("Classification", "target", None)
res = f.autopilot()
flagged = f.flagged_rows()
check("audit flags wrongly labelled rows",
      any(not x["ok"] and x["title"].startswith("Labels agree") for x in res["audit"]["findings"]) and flagged["total"] >= 6)

# ------------------------------------------------ combined models
for models, message in ((["rf"], "between 2 and 5"), (["rf", "__import__('os')"], "between 2 and 5")):
    try:
        f.combine(models)
        check("bad model list is refused", False)
    except ValueError as e:
        check(f"model list {models[-1][:10]!r} is refused", message in str(e))
out = f.combine(["linear", "rf"], "nonsense")
check("unknown join method falls back to stacking", "StackingClassifier" in out["script"])
check("hybrid_model.py and notebook are saved",
      os.path.exists(os.path.join(f.folder, "hybrid_model.py")) and json.load(open(os.path.join(f.folder, "hybrid_model.ipynb")))["cells"])

# ------------------------------------------------ media
make_media.images(p("img"), per_class=12)
res = media.process(p("img"), p("img-out"), {"image_size": 64}, ["csv"])
g0 = res["groups"][0]
man = pd.read_csv(p("img-out", "images", "manifest.csv"))
status = dict(zip(man["file"], man["status"]))
check("copy, near copy, blank, broken and two-class copy are removed",
      all(status[x] == "removed" for x in ("stripes/blank.png", "stripes/broken.jpg", "dots/really_stripes.jpg", "stripes/2.jpg"))
      and sum(status[x] == "removed" for x in ("stripes/0.jpg", "stripes/copy_of_0.jpg")) == 1
      and sum(status[x] == "removed" for x in ("stripes/1.jpg", "stripes/near_1.png")) == 1)
x = np.load(p("img-out", "images", "arrays", "X_train.npy"))
y = np.load(p("img-out", "images", "arrays", "y_train.npy"))
check("image arrays have one shape and match the labels", x.shape[1:] == (64, 64, 3) and len(x) == len(y) == g0["train"])
check("removed files are not in the clean folder", sum(len(f) for _, _, f in os.walk(p("img-out", "images", "clean"))) == g0["kept"])

evil = p("evil")
os.makedirs(evil)
with zipfile.ZipFile(os.path.join(evil, "e.zip"), "w") as z:
    buf = io.BytesIO()
    from PIL import Image
    Image.fromarray(np.random.RandomState(1).randint(0, 255, (32, 32, 3)).astype("uint8")).save(buf, "PNG")
    z.writestr("../../escaped.png", buf.getvalue())
    z.writestr("/abs/also.png", buf.getvalue())
media.unpack_zips(evil)
check("zip entries cannot leave the folder", not os.path.exists(p("escaped.png")) and not os.path.exists("/abs/also.png")
      and os.path.exists(os.path.join(evil, "escaped.png")))

# ------------------------------------------------ server
app = App(p("server")); srv = make_server(app)
threading.Thread(target=srv.serve_forever, daemon=True).start()


def call(name, body=b"", token=None, raw=False):
    data = body if raw else json.dumps(body or {}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/{name}", data=data,
                                 headers={"X-Token": app.token if token is None else token})
    try:
        with urllib.request.urlopen(req) as res_:
            return res_.status, json.load(res_)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def wait(job):
    while True:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/job/{job}", headers={"X-Token": app.token})
        j = json.load(urllib.request.urlopen(req))
        if j["done"]:
            return j
        time.sleep(0.05)


check("new endpoints need the token", call("media-new", token="wrong")[0] == 403 and call("convert?name=a.csv", b"a", "wrong", True)[0] == 403)
call("media-new")
call("media-add?path=..%2F..%2F..%2Fout.png", b"x", raw=True)
call("media-add?path=C%3A%5Cwindows%5Cout2.png", b"x", raw=True)
inside = [os.path.relpath(os.path.join(r_, n), app.media_inbox) for r_, _, ns in os.walk(app.media_inbox) for n in ns]
check("media file names cannot leave the inbox", len(inside) == 2 and all(not x.startswith("..") for x in inside))
check("open-folder ignores paths from the page", call("open-folder", {"which": T})[0] == 400)
call("media-new")
j = wait(call("media-run")[1]["job"])
check("running with no files gives a clear message", "Add some" in j.get("error", ""))
call("media-new")
for root, _, names in os.walk(p("img")):
    for n in names:
        rel = os.path.relpath(os.path.join(root, n), p("img")).replace("\\", "/")
        call("media-add?path=" + urllib.parse.quote(rel), open(os.path.join(root, n), "rb").read(), raw=True)
j = wait(call("media-run", {"options": {"image_size": 64}, "formats": ["csv"]})[1]["job"])
check("media run through the server", j.get("result", {}).get("groups", [{}])[0].get("kept", 0) > 15)
check("uploaded copies are deleted after the run", not os.path.exists(app.media_inbox))
j = wait(call("media-to-table", {"kind": "images"})[1]["job"])
cols = [c["name"] for c in j.get("result", {}).get("columns", [])]
check("features go to the 8 steps without file name or split", "label" in cols and "file" not in cols and "split" not in cols)
j = wait(call("convert?name=a.csv&formats=xlsx&first=1", open(p("a.csv"), "rb").read(), raw=True)[1]["job"])
check("convert through the server", j.get("result", {}).get("files") == ["a.xlsx"])
srv.shutdown()

print(f"\n{total - len(failed)}/{total} checks passed")
sys.exit(1 if failed else 0)
