"""The process that does the heavy work, so that Cancel can really stop it.

The window process never loads a dataset itself. It starts this worker, sends it one task at a time
over a local, key-protected connection, and can kill it at any moment. The worker holds the dataset
in memory, writes a snapshot of it after every finished task, and notes every file it is about to
change, so a cancelled task can be undone completely.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import socket
import sys
import threading
import time
import uuid
import weakref
from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

import numpy as np
import pandas as pd

from .common import KEY_ENV, jsonable, make_planner

READ_ONLY = {"combine_options", "flagged_rows", "convert", "media_run", "algo_inspect", "algo_current", "algo_run"}   # these never change the dataset state


# ------------------------------------------------------------------ the undo journal
class Journal:
    """Before a file under the workspace is changed, remember how to put it back.

    Works through Python's audit hook, so every writer (pandas, pickle, openpyxl, Pillow ...) is covered
    without each of them having to remember to call it.
    """

    def __init__(self):
        self.root = self.folder = None
        self.seen: set[str] = set()
        self.busy = threading.local()

    def open(self, workspace: str, folder: str):
        self.folder, self.seen = folder, set()
        os.makedirs(folder, exist_ok=True)
        self.root = self._norm(workspace)

    def close(self):
        self.root = None

    @staticmethod
    def _norm(path) -> str:
        return os.path.normcase(os.path.abspath(os.fsdecode(path)))

    def _watched(self, path) -> str | None:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return None
        p = self._norm(path)
        if not p.startswith(self.root + os.sep):
            return None
        top = p[len(self.root) + 1:].split(os.sep)[0]
        return None if top in (".undo", "uploads") else p   # uploads are temporary copies, removed anyway

    def _write(self, entry: dict):
        with open(os.path.join(self.folder, "journal.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def note(self, path, how: str):
        """how: 'new' (file will be replaced), 'edit' (changed in place), 'gone' (removed), 'dir' (folder made)."""
        p = self._watched(path)
        if p is None or p in self.seen:
            return
        real = os.path.abspath(os.fsdecode(path))
        if how == "dir":
            if not os.path.exists(real):
                self.seen.add(p)
                self._write({"dir": real})
            return
        if os.path.isdir(real) and how != "gone":
            return
        self.seen.add(p)
        if not os.path.exists(real):
            if how != "gone":
                self._write({"path": real, "backup": None})
            return
        backup = os.path.join(self.folder, uuid.uuid4().hex)
        self._write({"path": real, "backup": backup})
        try:
            if how == "new":
                return os.replace(real, backup)    # free; the writer then creates a new file
            if how == "gone" and not os.path.isdir(real):
                return os.link(real, backup)       # free; removing only drops the other name
        except OSError:
            pass
        # copy under another name first, so a kill cannot leave half a backup to be restored
        (shutil.copytree if os.path.isdir(real) else shutil.copy2)(real, backup + ".part")
        os.replace(backup + ".part", backup)

    def hook(self, event: str, args: tuple):
        if self.root is None or getattr(self.busy, "on", False):
            return
        if event not in ("open", "os.remove", "os.rename", "os.mkdir", "shutil.rmtree", "mankas.write"):
            return
        self.busy.on = True
        try:
            if event == "open":
                path, mode, _ = args
                if isinstance(mode, str) and any(c in mode for c in "wxa+"):
                    self.note(path, "new" if ("w" in mode and "+" not in mode) or "x" in mode else "edit")
            elif event == "mankas.write":          # for writers that open files outside Python (parquet)
                self.note(args[0], "new")
            elif event == "os.mkdir":
                self.note(args[0], "dir")
            elif event == "os.remove":
                if len(args) < 2 or args[1] in (None, -1):
                    self.note(args[0], "gone")
            elif event == "os.rename":
                if len(args) < 4 or args[2] in (None, -1):
                    self.note(args[0], "gone")
                    self.note(args[1], "edit")
            elif event == "shutil.rmtree":
                self.note(args[0], "gone")
        finally:
            self.busy.on = False


# ------------------------------------------------------------------ state snapshots
class Snapshots:
    """Pickles the dataset state. Big tables go to their own files and are only written when they change."""

    def __init__(self, folder: str):
        self.folder = folder
        self.seen: dict[int, tuple] = {}

    def save(self, flow) -> list[str]:
        used: list[str] = []
        outer = self

        class Pickler(pickle.Pickler):
            def persistent_id(self, obj):
                if type(obj) is not pd.DataFrame or obj.shape[0] * obj.shape[1] < 20_000:
                    return None
                got = outer.seen.get(id(obj))
                if not got or got[0]() is not obj or not os.path.exists(os.path.join(outer.folder, got[1])):
                    name = uuid.uuid4().hex + ".frame"
                    obj.to_pickle(os.path.join(outer.folder, name))
                    got = outer.seen[id(obj)] = (weakref.ref(obj), name)
                used.append(got[1])
                return got[1]

        with open(os.path.join(self.folder, "state.tmp"), "wb") as f:
            Pickler(f, protocol=pickle.HIGHEST_PROTOCOL).dump(flow)
        return used

    def load(self):
        path = os.path.join(self.folder, "state.pkl")
        if not os.path.exists(path):
            return None
        outer, frames = self, {}

        class Unpickler(pickle.Unpickler):
            def persistent_load(self, name):
                if name not in frames:
                    frames[name] = df = pd.read_pickle(os.path.join(outer.folder, name))
                    outer.seen[id(df)] = (weakref.ref(df), name)
                return frames[name]

        with open(path, "rb") as f:
            return Unpickler(f).load()


# ------------------------------------------------------------------ tasks
def new_folder(workspace: str, label: str) -> str:
    base = os.path.join(workspace, f"{label}-{time.strftime('%Y%m%d-%H%M%S')}")
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f"{base}-{n}"
    os.makedirs(path)
    return path


def run_op(flow, op: str, a: dict, progress, checkpoint):
    if op == "load":
        return flow.load(a["path"], progress, name=a.get("name"))
    if op == "apply_to_new":
        return flow.apply_to_new(a["path"], progress)
    if op == "configure":
        flow.configure(a.get("task"), a.get("target"), a.get("algorithm"))
        return {"ok": True}
    if op == "reset":
        flow.reset()
        return {"ok": True}
    if op == "plan":
        return flow.plan(a["stage"], make_planner(a["cfg"]), progress)
    if op == "apply":
        return flow.apply(a["stage"], a.get("ids"), progress)
    if op == "autopilot":
        return flow.autopilot(make_planner(a["cfg"]), progress, checkpoint)
    if op == "recheck":
        return flow.recheck(progress)
    if op == "visuals":
        return flow.visuals()
    if op == "suggest":
        return flow.suggest(progress)
    if op == "evaluate":
        return flow.evaluate(progress)
    if op == "export":
        return flow.export(progress, a.get("formats"))
    if op == "combine":
        return flow.combine(a.get("models"), a.get("method"), a.get("pca"), a.get("clusters"), progress)
    if op == "combine_options":
        return flow.combine_options()
    if op == "flagged_rows":
        return flow.flagged_rows()
    if op == "convert":
        from .engine.convert import convert_file
        folder = a.get("folder") or new_folder(flow.workspace, "converted")
        out = convert_file(a["path"], a["name"], folder, a["formats"], progress)
        return {**out, "folder": out.get("folder", folder), "batch_folder": folder}
    if op == "media_run":
        from .engine import media
        if not os.path.isdir(a["inbox"]) or not os.listdir(a["inbox"]):
            raise ValueError("Add some image, audio or video files first.")
        out = new_folder(flow.workspace, "media")
        try:
            return media.process(a["inbox"], out, a.get("options"), a.get("formats"), progress)
        except Exception:
            shutil.rmtree(out, ignore_errors=True)
            raise
    if op == "algo_inspect":
        from .engine.algo_tasks import inspect
        return inspect(a["path"], a["name"], a["kind"], a["slot"], a["folder"], progress)
    if op == "algo_current":
        from .engine.algo_tasks import current_dataset
        return current_dataset(flow, a["folder"])
    if op == "algo_run":
        from .engine.algo_tasks import run_algorithm
        out = new_folder(flow.workspace, "algorithm-" + a["id"])
        return run_algorithm(a["id"], a["files"], a["options"], out, progress, a.get("device", "auto"))
    if op == "media_to_table":
        table = pd.read_csv(a["path"])
        table = table.drop(columns=[c for c in ("file", "split") if c in table.columns])
        if table["label"].isna().all():
            table = table.drop(columns=["label"])
        ready = os.path.join(os.path.dirname(a["path"]), "features_for_8_steps.csv")
        table.to_csv(ready, index=False)
        return flow.load(ready, progress, name=f"{a['kind']}-features.csv")
    raise ValueError("Unknown request.")


# ------------------------------------------------------------------ main loop
def serve(conn, workspace: str, state_dir: str):
    from .engine.flow import Flow
    journal = Journal()
    sys.addaudithook(journal.hook)
    snapshots = Snapshots(state_dir)
    flow = None
    last = [0.0, None]

    def progress(f, m=None):
        now = time.monotonic()
        if m != last[1] or now - last[0] > 0.1:
            last[0], last[1] = now, m
            conn.send(("progress", float(f), m))

    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        op, args, undo = msg["op"], msg["args"], msg["undo"]
        try:
            if flow is None:
                flow = snapshots.load() or Flow(workspace)

            def checkpoint(key, value):
                """A finished part of a long task: keep it even if the rest is cancelled."""
                journal.close()
                frames = snapshots.save(flow)
                conn.send(("checkpoint", key, jsonable(value), frames))
                conn.recv()                       # wait until the window process has committed it
                journal.open(workspace, undo)

            journal.open(workspace, undo)
            result = jsonable(run_op(flow, op, args, progress, checkpoint))
            journal.close()
            frames = None if op in READ_ONLY else snapshots.save(flow)
            conn.send(("done", result, frames, flow.folder))
        except MemoryError:
            journal.close()
            conn.send(("error", "Not enough memory for this file. Close other programs or use a smaller sample."))
        except Exception as e:  # noqa: BLE001
            journal.close()
            conn.send(("error", str(e) or type(e).__name__))


def _watch(parent_pid: int):
    """If the app window process disappears, so does this worker."""
    import psutil
    try:
        psutil.Process(parent_pid).wait()
    except psutil.Error:
        pass
    os._exit(1)


def main(argv: list[str]):
    port, parent_pid, workspace, state_dir = int(argv[0]), int(argv[1]), argv[2], argv[3]
    for name in ("stdout", "stderr"):          # a windowed .exe has none, and some libraries print
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    key = bytes.fromhex(os.environ.pop(KEY_ENV))
    sock = socket.create_connection(("127.0.0.1", port), timeout=60)
    sock.setblocking(True)
    conn = Connection(sock.detach())
    answer_challenge(conn, key)
    deliver_challenge(conn, key)
    threading.Thread(target=_watch, args=(parent_pid,), daemon=True).start()
    serve(conn, workspace, state_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
