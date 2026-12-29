"""Cancel must really stop the work and leave no half-written file.  python tests/test_cancel.py"""
import hashlib, io, json, os, random, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
os.environ["APPDATA"] = tempfile.mkdtemp()
import numpy as np
import pandas as pd
import psutil
from app.server import App, make_server

failed, total = [], 0


def check(name, ok, detail=""):
    global total
    total += 1
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"), flush=True)
    if not ok:
        failed.append(name)


tmp = tempfile.mkdtemp()
app = App(os.path.join(tmp, "work")); srv = make_server(app)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"


def call(name, body=None, raw=None):
    data = raw if raw is not None else json.dumps(body or {}).encode()
    req = urllib.request.Request(f"{base}/api/{name}", data=data, headers={"X-Token": app.token})
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return json.load(e)


def status(job):
    req = urllib.request.Request(f"{base}/api/job/{job}", headers={"X-Token": app.token})
    return json.load(urllib.request.urlopen(req))


def wait(started):
    while True:
        j = status(started["job"])
        if j["done"]:
            return j
        time.sleep(0.02)


def tree():
    """Every file the app has written, with a fingerprint of its content."""
    out = {}
    for root, dirs, names in os.walk(app.workspace):
        for d in dirs:
            out[os.path.relpath(os.path.join(root, d), app.workspace) + "/"] = ""
        for n in names:
            path = os.path.join(root, n)
            with open(path, "rb") as f:
                out[os.path.relpath(path, app.workspace)] = hashlib.md5(f.read()).hexdigest()
    out.pop("uploads/", None)
    return out


def cancel_after(started, seconds):
    """Cancel a running task. Returns (answer, final status, seconds it took to stop)."""
    time.sleep(seconds)
    pid = app.runner.worker.proc.pid
    at = time.monotonic()
    answer = call("cancel", {"job": started["job"]})
    took = time.monotonic() - at
    j = wait(started)
    j["old_pid_alive"] = psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    return answer, j, took


# ---------------------------------------------------------------- data big enough to take a while
r = np.random.RandomState(0)
n = 120_000
df = pd.DataFrame({f"x{i}": r.randn(n).round(4) for i in range(8)})
df["city"] = r.choice(["Pune", "pune ", "Delhi", "Surat", None], n)
df["price"] = (df.x0 * 3 + df.x1 + r.randn(n)).round(3)
df.loc[r.choice(n, 3000, replace=False), "x2"] = np.nan
big = os.path.join(tmp, "big.csv"); df.to_csv(big, index=False)
original = open(big, "rb").read()
small = os.path.join(tmp, "small.csv"); df.head(400).to_csv(small, index=False)

# ---- cancel while loading: the earlier dataset must still be there
wait(call("upload?name=small.csv", raw=open(small, "rb").read()))
call("configure", {"task": "Regression", "target": "price", "algorithm": "Let the app decide"})
started = call("upload?name=big.csv&job=" + "a" * 32, raw=original)
answer, j, took = cancel_after(started, 0.02)
check("loading can be cancelled", answer.get("cancelled") and j.get("cancelled"), (answer, j.get("error")))
check("the worker process is really gone", not j["old_pid_alive"])
check("cancel answers quickly", took < 5, took)
r1 = wait(call("plan", {"stage": "filter"}))
check("the previous dataset and choices survive a cancelled load", "result" in r1 and not r1.get("error"), r1.get("error"))

# ---- now the big one
loaded = wait(call("upload?name=big.csv", raw=original))
check("restart after cancel: the big file loads", loaded["result"]["rows"] == n, loaded.get("error"))
call("configure", {"task": "Regression", "target": "price", "algorithm": "Let the app decide"})
wait(call("plan", {"stage": "filter"}))
before = tree()
answer, j, _ = cancel_after(call("apply", {"stage": "filter"}), 0.3)
check("a preprocessing stage can be cancelled", j.get("cancelled"), j)
check("no half-written file or folder after cancelling a stage", tree() == before, set(tree()) ^ set(before))
ok = wait(call("apply", {"stage": "filter"}))
check("restart after cancel: the stage runs", ok.get("result", {}).get("file") == "step1_filtered.csv", ok.get("error"))
folder = ok["result"]["folder"]

# ---- autopilot keeps the stages that had finished
done_stages = []
started = call("autopilot")
while True:
    j = status(started["job"])
    if j["done"]:
        break
    if os.path.exists(os.path.join(folder, "step2_repaired.csv")):
        answer, j, _ = cancel_after(started, 1.0)
        done_stages = list(j.get("partial", {}))
        break
    time.sleep(0.05)
check("Autopilot can be cancelled", j.get("cancelled"), j)
check("finished stages are reported", done_stages[:1] == ["filter"], done_stages)
have = set(os.listdir(folder))
check("finished stage files are kept, unfinished ones removed",
      "step1_filtered.csv" in have and ("cleaned_data.csv" in have) == ("prepare" in done_stages)
      and ("step2_repaired.csv" in have) == ("repair" in done_stages), (have, done_stages))
auto = wait(call("autopilot"))
check("restart after cancel: Autopilot finishes", auto.get("result", {}).get("ready") is not None, auto.get("error"))

# ---- model testing, visualising, training, export: cancel at many moments
random.seed(1)
for op, body in [("suggest", {}), ("evaluate", {}), ("recheck", {}), ("visuals", {}),
                 ("export", {"formats": ["csv", "xlsx"]}), ("combine", {"models": ["linear", "hgb"], "method": "stack"})]:
    before = tree()
    answer, j, _ = cancel_after(call(op, body), random.uniform(0.1, 0.7))
    stopped = bool(j.get("cancelled"))
    check(f"{op}: cancel stops it and leaves the files as they were", stopped and tree() == before,
          (stopped, j.get("error"), sorted(set(tree()) ^ set(before)), [k for k in before if tree().get(k) != before[k]]))

wait(call("suggest"))
m = wait(call("evaluate"))
check("after all those cancels, the model test still works", m.get("result", {}).get("kind") == "regression", m.get("error"))
e = wait(call("export", {"formats": ["csv", "xlsx"]}))
check("after all those cancels, export works", "train.py" in e.get("result", {}).get("files", []), e.get("error"))

# ---- exporting again and cancelling late must put the earlier export back exactly
before = tree()
for delay in (0.5, 2.0, 4.0):
    answer, j, _ = cancel_after(call("export", {"formats": ["csv", "xlsx"]}), delay)
    if j.get("cancelled"):
        check(f"cancelled re-export after {delay}s restores the earlier files", tree() == before,
              [k for k in set(before) | set(tree()) if tree().get(k) != before.get(k)])
    else:
        before = tree()

check("the original file on disk was never touched", open(big, "rb").read() == original)
check("no undo leftovers", not os.path.exists(os.path.join(app.workspace, ".undo")))

# ---- cancel while still uploading
started_before = len(app.jobs)
call("cancel", {"job": "b" * 32})
j = wait(call("upload?name=small.csv&job=" + "b" * 32, raw=open(small, "rb").read()))
check("a task cancelled during upload never starts", j.get("cancelled") is True)
check("its uploaded copy is deleted", not os.listdir(os.path.join(app.workspace, "uploads")))
import http.client
c = http.client.HTTPConnection("127.0.0.1", srv.server_port)
c.putrequest("POST", "/api/upload?name=half.csv"); c.putheader("X-Token", app.token); c.putheader("Content-Length", "1000000")
c.endheaders(); c.send(b"a,b\n1,2\n"); time.sleep(0.2); c.close(); time.sleep(0.3)
check("a half-sent upload is deleted and not loaded",
      not os.listdir(os.path.join(app.workspace, "uploads")) and len(app.jobs) == started_before + 1)

# ---- converter and media
conv = wait(call("convert?name=small.csv&formats=json&first=1", raw=open(small, "rb").read()))
before = tree()
answer, j, _ = cancel_after(call("convert?name=big.csv&formats=xlsx&first=0", raw=original), 1.0)
check("converting can be cancelled; earlier converted files stay", j.get("cancelled") and tree() == before,
      set(tree()) ^ set(before))

import make_media
src = os.path.join(tmp, "media")
make_media.images(src)
call("media-new")
for root, _, names in os.walk(src):
    for name in names:
        rel = os.path.relpath(os.path.join(root, name), src).replace("\\", "/")
        call("media-add?path=" + urllib.parse.quote(rel), raw=open(os.path.join(root, name), "rb").read())
before = {k: v for k, v in tree().items() if not k.startswith("uploads")}
answer, j, _ = cancel_after(call("media-run", {"options": {"image_size": 512}}), 0.8)
check("media processing can be cancelled and leaves nothing behind",
      j.get("cancelled") and tree() == before and not os.path.exists(app.media_inbox), set(tree()) ^ set(before))

# ---- a worker that dies by itself
started = call("suggest")
time.sleep(0.3)
app.runner.worker.proc.kill()
j = wait(started)
check("a crashed task gives a clear message", "stopped unexpectedly" in j.get("error", ""), j)
again = wait(call("suggest"))
check("and the app carries on", "result" in again, again.get("error"))

call("reset")
srv.shutdown()
app.runner.close()
time.sleep(0.5)
left = [p for p in psutil.Process().children(recursive=True) if p.status() != psutil.STATUS_ZOMBIE
        and "app.worker" in " ".join(p.cmdline())]
check("no worker processes are left running", not left, left)
print(f"\n{total - len(failed)}/{total} checks passed")
sys.exit(1 if failed else 0)
