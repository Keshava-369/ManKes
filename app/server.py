"""Local-only web server behind the app window. Listens on 127.0.0.1 and requires a per-run token."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__, config
from .common import (LIMITS, MAX_BYTES, MAX_UNPACKED, PROVIDERS, available_formats, jsonable, make_planner,
                     safe_relpath)
from .engine.catalog import AUTO, NO_TARGET, TASKS, algos_for
from .runner import Cancelled, Runner, Task, TaskError

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEB = os.path.join(BASE, "app", "web")
TYPES = {".html": "text/html", ".css": "text/css", ".js": "application/javascript",
         ".svg": "image/svg+xml", ".ico": "image/x-icon"}


def default_workspace() -> str:
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"), "ManKas")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class App:
    def __init__(self, workspace: str | None = None):
        self.workspace = workspace or default_workspace()
        self.cfg = config.load()
        self.token = secrets.token_urlsafe(24)
        self.jobs: dict[str, dict] = {}
        self.tasks: dict[str, Task] = {}
        self.cancelled: set[str] = set()             # cancelled before the task had started
        self.register = threading.Lock()
        self.lock = threading.Lock()
        self.last_seen = time.time()
        # media and converter screens keep their own folders, apart from the 8-step dataset
        self.folders: dict[str, str] = {}
        self.media_result: dict | None = None
        self.media_size = 0
        self.algo_files: dict[str, str] = {}          # token -> prepared input file of the Algorithms screen
        self.probe: dict | None = None                # what device detection found
        self.probe_started = False
        shutil.rmtree(os.path.join(self.workspace, "uploads"), ignore_errors=True)
        self.runner = Runner(self.workspace)        # the separate process that does the work

    @property
    def media_inbox(self) -> str:
        return os.path.join(self.workspace, "uploads", "media")

    def media_new(self) -> dict:
        if self.lock.locked():
            raise ValueError("Please wait: a step is still running.")
        shutil.rmtree(self.media_inbox, ignore_errors=True)
        os.makedirs(self.media_inbox, exist_ok=True)
        self.media_size = 0
        return {"ok": True}

    def media_run(self, body: dict) -> dict:
        def done(result):
            self.media_result = result
            self.folders["media"] = result["folder"]
        inbox = self.media_inbox
        args = {"inbox": inbox, "options": body.get("options"), "formats": body.get("formats")}
        return self.start("media_run", args, body.get("job"), done,
                          lambda: shutil.rmtree(inbox, ignore_errors=True))   # these were only copies

    def media_to_table(self, kind: str, jid: str | None = None) -> dict:
        """Hand the measured features of a media dataset to the 8-step screen."""
        if not self.media_result or kind not in {g["kind"] for g in self.media_result["groups"]}:
            raise ValueError("Clean a media dataset first.")
        path = os.path.join(self.media_result["folder"], kind, "features.csv")
        if not os.path.exists(path):
            raise ValueError("No usable files were left, so there is nothing to continue with.")
        return self.start("media_to_table", {"path": path, "kind": kind}, jid)

    # --------------------------------------------------------------- Algorithms screen
    @property
    def algo_inbox(self) -> str:
        path = os.path.join(self.workspace, "uploads", "algorithms")
        os.makedirs(path, exist_ok=True)
        return path

    def algo_list(self) -> dict:
        from algorithms import INPUTS, REGISTRY      # loads scikit-learn, so only when the screen is opened
        from algorithms.runner import uses_gpu
        order = ["Regression", "Classification", "Ensemble", "Clustering", "Dimensionality reduction",
                 "Association rules", "Semi/self-supervised", "Reinforcement learning", "Deep learning",
                 "NLP", "Time series", "Anomaly detection", "Generative", "Probabilistic/evolutionary",
                 "Recommenders"]
        items = [{"id": a.id, "name": a.name, "category": a.category, "input": a.input, "note": a.note,
                  "needs": INPUTS[a.input], "missing": a.missing(), "gpu": uses_gpu(a), "files": list(a.files),
                  "params": [{"key": p.key, "label": p.label, "kind": p.kind, "default": p.default,
                              "choices": list(p.choices), "low": p.low, "high": p.high} for p in a.params]}
                 for a in REGISTRY.values()]
        found = [i["category"] for i in items]
        cats = [c for c in order if c in found] + sorted(set(found) - set(order))
        return {"categories": cats, "items": items}

    def _algo_job(self, op: str, args: dict, jid, upload: str | None = None) -> dict:
        kept = []

        def done(result):
            token = uuid.uuid4().hex
            self.algo_files[token] = result.pop("path")
            result["token"] = token
            kept.append(self.algo_files[token])

        def cleanup():                                   # drop the upload unless it is the file we keep
            if upload and upload not in kept and os.path.exists(upload):
                os.remove(upload)
        return self.start(op, args, jid, done, cleanup)

    def algo_run(self, body: dict) -> dict:
        files = {}
        for slot, token in (body.get("files") or {}).items():
            path = self.algo_files.get(token)            # never a path from the page
            if not path or not os.path.exists(path):
                raise ValueError("Pick the file again.")
            files[slot] = path

        def done(result):
            self.folders["algorithm"] = result["folder"]
        args = {"id": str(body.get("id")), "files": files, "options": body.get("options") or {},
                "device": self.cfg.get("device", "auto")}
        return self.start("algo_run", args, body.get("job"), done)

    # --------------------------------------------------------------- which processor
    def device_info(self) -> dict:
        """The chosen mode, and what was found. Looking runs once, in its own process, because
        loading PyTorch takes seconds and a broken driver must not be able to hurt the app."""
        with self.register:
            if not self.probe_started:
                self.probe_started = True
                threading.Thread(target=self._probe, daemon=True).start()
        return {"mode": self.cfg.get("device", "auto"), "info": self.probe}

    def _probe(self):
        folder = tempfile.mkdtemp(prefix="mankas-device-")
        out = os.path.join(folder, "device.json")
        frozen = getattr(sys, "frozen", False)
        cmd = [sys.executable, "--detect-device", out] if frozen else [sys.executable, "-m", "algorithms.device", out]
        env = dict(os.environ) if frozen else dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])))
        try:
            subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with open(out, encoding="utf-8") as f:
                self.probe = json.load(f)
        except (OSError, ValueError, subprocess.SubprocessError):
            self.probe = {"gpu": None, "cards": [], "note": "The graphics card could not be checked, so training uses the CPU "
                                                             "unless a library finds it."}
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def ai(self):
        return make_planner(self.cfg)

    def settings(self) -> dict:
        out = {k: v for k, v in self.cfg.items() if k != "api_key"}
        out["has_key"] = bool(self.cfg.get("api_key"))
        out["connected"] = self.ai() is not None
        out["providers"] = {k: v[1] for k, v in PROVIDERS.items()}
        return out

    def save_settings(self, body: dict):
        for k in ("provider", "base_url", "model", "remember_key", "share_samples", "use_ai", "theme", "device"):
            if k in body:
                self.cfg[k] = body[k]
        if body.get("api_key"):
            self.cfg["api_key"] = body["api_key"].strip()
        config.save(self.cfg)
        return self.settings()

    # --------------------------------------------------------------- background jobs
    def start(self, op: str, args: dict, jid: str | None = None, done=None, cleanup=None) -> dict:
        """Run one task in the worker process. `jid` comes from the page, so it can cancel at any time."""
        jid = jid if isinstance(jid, str) and re.fullmatch(r"[0-9a-fA-F-]{8,64}", jid) else uuid.uuid4().hex
        with self.register:
            if jid in self.cancelled:
                self.cancelled.discard(jid)
                if cleanup:
                    cleanup()
                self.jobs[jid] = {"done": True, "cancelled": True, "progress": 0.0, "message": "Cancelled"}
                return {"job": jid}
            if not self.lock.acquire(blocking=False):
                if cleanup:
                    cleanup()
                raise ValueError("Please wait: another step is still running.")
            job = self.jobs[jid] = {"done": False, "progress": 0.02, "message": "Working"}
            task = self.tasks[jid] = Task()

        def progress(f, m=None):
            job["progress"] = max(0.0, min(1.0, float(f)))
            if m:
                job["message"] = m

        def run():
            try:
                result = self.runner.run(op, args, task, progress)
                if done:
                    done(result)
                job["result"] = result
            except Cancelled:
                job["partial"] = jsonable(task.partial)
                job["cancelled"] = True
            except TaskError as e:
                job["error"] = str(e)
            except Exception as e:  # noqa: BLE001
                job["error"] = str(e) or type(e).__name__
            finally:
                try:
                    if cleanup:
                        cleanup()
                finally:
                    self.lock.release()
                    job["done"] = True
                    task.finished.set()
        threading.Thread(target=run, daemon=True).start()
        return {"job": jid}

    def cancel(self, jid) -> dict:
        with self.register:
            task = self.tasks.get(jid)
            if task is None:
                if isinstance(jid, str) and len(jid) <= 64:
                    self.cancelled.add(jid)      # still uploading: stop it before it starts
                return {"cancelled": True, "partial": {}}
        stopped = self.runner.cancel(task)
        return {"cancelled": stopped, "partial": jsonable(task.partial)}

    def run_now(self, op: str, args: dict | None = None):
        """A quick task whose answer is needed straight away (also used by the self-test)."""
        if not self.lock.acquire(timeout=10):
            raise ValueError("Please wait: a step is still running.")
        try:
            return self.runner.run(op, args or {})
        except TaskError as e:
            raise ValueError(str(e)) from None
        finally:
            self.lock.release()

    def open_folder(self, which: str = "flow"):
        path = self.runner.folder if which == "flow" else self.folders.get(which)   # never a path from the page
        if not path:
            raise ValueError("Nothing has been saved yet.")
        os.makedirs(path, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"folder": path}

    def api(self, name: str, body: dict):
        if name == "meta":
            return {"version": __version__, "tasks": TASKS, "no_target": sorted(NO_TARGET | {"Reinforcement Learning"}),
                    "algorithms": {t: [{"name": AUTO, "note": "The app tests several and recommends one."}] +
                                   [{"name": a.name, "note": a.note} for a in algos_for(t)] for t in TASKS},
                    "settings": self.settings(), 
                    "limits": LIMITS, "formats": available_formats()}
        if name == "device":
            return self.device_info()
        if name == "settings":
            return self.save_settings(body)
        if name == "test-ai":
            self.save_settings(body)
            planner = self.ai()
            if planner is None:
                raise ValueError("Enter the base URL, model name and API key first.")
            planner.client.test()
            return self.settings()
        if name == "cancel":
            return self.cancel(body.get("job"))
        if name == "configure":
            return self.run_now("configure", {k: body.get(k) for k in ("task", "target", "algorithm")})
        if name == "open-folder":
            return self.open_folder(body.get("which") or "flow")
        if name == "algo-list":
            return self.algo_list()
        if name == "algo-run":
            return self.algo_run(body)
        if name == "algo-current":
            return self._algo_job("algo_current", {"folder": self.algo_inbox}, body.get("job"))
        if name == "media-new":
            return self.media_new()
        if name == "media-run":
            return self.media_run(body)
        if name == "media-to-table":
            return self.media_to_table(body.get("kind"), body.get("job"))
        if name == "combine-options":
            return self.run_now("combine_options")
        if name == "flagged-rows":
            return self.run_now("flagged_rows")
        if name == "reset":
            if self.lock.locked():
                raise ValueError("Please wait: a step is still running.")
            return self.run_now("reset")
        jid = body.get("job")
        jobs = {
            "plan": ("stage", "cfg"), "apply": ("stage", "ids"), "autopilot": ("cfg",), "recheck": (),
            "visuals": (), "suggest": (), "evaluate": (), "export": ("formats",),
            "combine": ("models", "method", "pca", "clusters"),
        }
        if name not in jobs:
            raise ValueError("Unknown request.")
        args = {k: dict(self.cfg) if k == "cfg" else body.get(k) for k in jobs[name]}
        return self.start(name, args, jid)


def make_server(app: App, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code: int, data: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _trusted_host(self) -> bool:
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def _authorised(self) -> bool:
            return self._trusted_host() and secrets.compare_digest(self.headers.get("X-Token", ""), app.token)

        def do_GET(self):
            if not self._trusted_host():
                return self._json({"error": "forbidden"}, 403)
            path = urlparse(self.path).path
            app.last_seen = time.time()
            if path.startswith("/api/job/"):
                if not self._authorised():
                    return self._json({"error": "forbidden"}, 403)
                job = app.jobs.get(path.rsplit("/", 1)[1])
                return self._json(job or {"error": "unknown job", "done": True})
            name = "index.html" if path == "/" else path.lstrip("/")
            if name not in ("index.html", "style.css", "app.js", "tools.js", "algos.js", "boot.js", "icon.svg", "icon.ico"):
                return self._json({"error": "not found"}, 404)
            with open(os.path.join(WEB, name), "rb") as fh:
                data = fh.read()
            if name == "index.html":
                theme = b"dark" if app.cfg.get("theme") == "dark" else b"light"
                data = data.replace(b"__TOKEN__", app.token.encode()).replace(b"__THEME__", theme)
            self._send(200, data, TYPES[os.path.splitext(name)[1]])

        def do_POST(self):
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            if not self._authorised():
                self.close_connection = True
                return self._json({"error": "forbidden"}, 403)
            app.last_seen = time.time()
            name = url.path.replace("/api/", "", 1)
            try:
                if name in ("upload", "new-data", "convert"):
                    return self._upload(name, parse_qs(url.query), length)
                if name == "algo-add":
                    return self._algo_add(parse_qs(url.query), length)
                if name == "media-add":
                    return self._media_add(parse_qs(url.query), length)
                body = json.loads(self.rfile.read(length) or b"{}")
                if name == "ping":
                    return self._json({})
                return self._json(jsonable(app.api(name, body)))
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e) or type(e).__name__}, 400)

        def _receive(self, path, length) -> bool:
            """False when the sender stopped early (Cancel): the half file is deleted."""
            left = length
            try:
                with open(path, "wb") as out:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        out.write(chunk)
                        left -= len(chunk)
            except OSError:
                pass
            if left > 0:
                self.close_connection = True
                if os.path.exists(path):
                    os.remove(path)
            return left == 0

        def _media_add(self, query, length):
            """One media file; its relative path keeps the class folders."""
            if app.lock.locked() or app.media_size + length > MAX_UNPACKED:
                self.close_connection = True
                why = "Please wait: a step is still running." if app.lock.locked() else "The files are over 8 GB in total."
                return self._json({"error": why}, 400)
            rel = safe_relpath((query.get("path") or ["file"])[0])
            path = os.path.join(app.media_inbox, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            stem, ext = os.path.splitext(path)
            n = 1
            while os.path.exists(path):
                n += 1
                path = f"{stem}-{n}{ext}"
            if not self._receive(path, length):
                return
            app.media_size += length
            return self._json({})

        def _algo_add(self, query, length):
            """One input file for the Algorithms screen: saved, then looked at in the worker."""
            fname = os.path.basename((query.get("name") or ["data.csv"])[0].replace("\\", "/")) or "data.csv"
            if length > MAX_BYTES:
                self.close_connection = True
                return self._json({"error": "The file is larger than the 1 GB limit."}, 413)
            ext = re.sub(r"[^a-z0-9.]", "", os.path.splitext(fname)[1].lower())[:12]
            path = os.path.join(app.algo_inbox, uuid.uuid4().hex + ext)
            if not self._receive(path, length):
                return
            kind, slot = (query.get("kind") or ["table"])[0], (query.get("slot") or ["data"])[0]
            args = {"path": path, "name": fname, "kind": kind, "slot": slot, "folder": app.algo_inbox}
            return self._json(app._algo_job("algo_inspect", args, (query.get("job") or [None])[0], path))

        def _upload(self, name, query, length):
            fname = os.path.basename((query.get("name") or ["data.csv"])[0].replace("\\", "/")) or "data.csv"
            if length > MAX_BYTES:
                self.close_connection = True
                return self._json({"error": "The file is larger than the 1 GB limit."}, 413)
            folder = os.path.join(app.workspace, "uploads")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, uuid.uuid4().hex[:8] + os.path.splitext(fname)[1].lower())
            jid = (query.get("job") or [None])[0]
            if not self._receive(path, length):
                return
            formats = (query.get("formats") or [""])[0].split(",")
            first = (query.get("first") or ["0"])[0] == "1"

            def remove():
                if os.path.exists(path):
                    os.remove(path)
            done = None
            if name == "convert":
                # one folder per batch of files, so equal names from different batches never clash
                args = {"path": path, "name": fname, "formats": formats,
                        "folder": None if first else app.folders.get("convert")}
                op = "convert"

                def done(result):
                    app.folders["convert"] = result["batch_folder"]
            elif name == "upload":
                op, args = "load", {"path": path, "name": fname}
            else:
                op, args = "apply_to_new", {"path": path}
            return self._json(app.start(op, args, jid, done, remove))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server
