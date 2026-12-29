"""Window-process side of the worker: start it, talk to it, kill it, and undo what a killed task left behind."""
from __future__ import annotations

import atexit
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

import psutil

from .common import KEY_ENV

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRASHED = "The task stopped unexpectedly, perhaps because the computer ran out of memory. Nothing was changed."


class Cancelled(Exception):
    pass


class TaskError(Exception):
    pass


def kill_tree(proc: subprocess.Popen):
    """Stop the worker and anything it started (FFmpeg)."""
    try:
        parent = psutil.Process(proc.pid)
        family = parent.children(recursive=True) + [parent]
    except psutil.Error:
        family = []
    for p in family:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(family, timeout=10)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _retry(fn, *args):
    for i in range(20):                # Windows can hold a killed process's files for a moment
        try:
            return fn(*args)
        except FileNotFoundError:
            return None
        except OSError:
            if i == 19:
                return None
            time.sleep(0.1)


def rollback(undo: str):
    """Put every file changed by an unfinished task back the way it was."""
    log = os.path.join(undo, "journal.jsonl")
    if os.path.exists(log):
        entries = []
        with open(log, encoding="utf-8") as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    pass                   # the last line can be cut short by the kill
        for e in reversed(entries):
            if "dir" in e:
                shutil.rmtree(e["dir"], ignore_errors=True)
                continue
            path, backup = e["path"], e["backup"]
            if backup is None:
                _retry(os.remove, path)
            elif os.path.exists(backup):
                if os.path.isdir(backup):
                    shutil.rmtree(path, ignore_errors=True)
                _retry(os.replace, backup, path)
    shutil.rmtree(undo, ignore_errors=True)


def _dead(folder_name: str) -> bool:
    pid = folder_name.split("-")[0]
    return pid.isdigit() and not psutil.pid_exists(int(pid))


class Worker:
    """One worker process. Not thread safe: the App lock makes sure only one task uses it."""

    def __init__(self, workspace: str, state_dir: str):
        self.key = secrets.token_bytes(32)
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.server.settimeout(0.1)
        args = [str(self.server.getsockname()[1]), str(os.getpid()), workspace, state_dir]
        frozen = getattr(sys, "frozen", False)
        cmd = [sys.executable, "--worker", *args] if frozen else [sys.executable, "-m", "app.worker", *args]
        env = dict(os.environ, **{KEY_ENV: self.key.hex()})
        if not frozen:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [ROOT, env.get("PYTHONPATH")]))
        self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.conn: Connection | None = None
        self.connecting = threading.Lock()

    def prewarm(self):
        """Shake hands now, so the worker loads scikit-learn while the person is still choosing a file."""
        def go():
            try:
                self.connect()
            except Exception:  # noqa: BLE001 - the first task will report a worker that cannot start
                pass
        threading.Thread(target=go, daemon=True).start()

    def connect(self) -> Connection:
        with self.connecting:
            return self._connect()

    def _connect(self) -> Connection:
        if self.conn is None:
            deadline = time.monotonic() + 120
            while True:
                try:
                    sock, _ = self.server.accept()
                    break
                except TimeoutError:
                    if self.proc.poll() is not None or time.monotonic() > deadline:
                        raise EOFError("worker did not start") from None
            sock.setblocking(True)
            conn = Connection(sock.detach())
            deliver_challenge(conn, self.key)
            answer_challenge(conn, self.key)
            self.conn = conn
            self.server.close()
        return self.conn

    def kill(self):
        kill_tree(self.proc)

    def close(self):
        self.kill()
        self.server.close()
        if self.conn:
            self.conn.close()


class Task:
    def __init__(self):
        self.mutex = threading.Lock()
        self.cancel = False
        self.committed = False
        self.finished = threading.Event()
        self.worker: Worker | None = None
        self.partial: dict = {}


class Runner:
    def __init__(self, workspace: str):
        self.workspace = workspace
        self.folder = workspace                     # where the current dataset's files are
        temp = tempfile.gettempdir()
        for name in os.listdir(temp):               # left by an app that was closed badly
            if name.startswith("mankas-session-") and _dead(name[len("mankas-session-"):]):
                shutil.rmtree(os.path.join(temp, name), ignore_errors=True)
        self.state = tempfile.mkdtemp(prefix=f"mankas-session-{os.getpid()}-")
        self.undo = os.path.join(workspace, ".undo")
        if os.path.isdir(self.undo):
            for name in os.listdir(self.undo):      # the app was closed in the middle of a task
                if _dead(name):
                    rollback(os.path.join(self.undo, name))
        self.worker: Worker | None = Worker(workspace, self.state)
        self.worker.prewarm()
        atexit.register(self.close)

    def close(self):
        if self.worker:
            self.worker.close()
            self.worker = None
        shutil.rmtree(self.state, ignore_errors=True)

    def _commit(self, frames: list[str] | None):
        if frames is None:
            return
        os.replace(os.path.join(self.state, "state.tmp"), os.path.join(self.state, "state.pkl"))
        for name in os.listdir(self.state):
            if name.endswith(".frame") and name not in frames:
                _retry(os.remove, os.path.join(self.state, name))

    def cancel(self, task: Task) -> bool:
        """True when the task was stopped; False when it had already finished."""
        with task.mutex:
            if task.committed:
                return False
            task.cancel = True
            if task.worker:
                task.worker.kill()
        task.finished.wait(60)
        return True

    def run(self, op: str, args: dict, task: Task | None = None, progress=None):
        """Do one task in the worker. Raises Cancelled, or TaskError with a message for the person."""
        task = task or Task()
        undo = os.path.join(self.undo, f"{os.getpid()}-{uuid.uuid4().hex}")
        clean = False
        try:
            with task.mutex:
                if task.cancel:
                    raise Cancelled
                if self.worker is None or self.worker.proc.poll() is not None:
                    self.worker = Worker(self.workspace, self.state)
                task.worker = worker = self.worker
            conn = worker.connect()
            conn.send({"op": op, "args": args, "undo": undo})
            while True:
                msg = conn.recv()
                if msg[0] == "progress":
                    if progress:
                        progress(msg[1], msg[2])
                elif msg[0] == "checkpoint":
                    with task.mutex:
                        if task.cancel:
                            raise Cancelled
                        self._commit(msg[3])
                        shutil.rmtree(undo, ignore_errors=True)
                        task.partial[msg[1]] = msg[2]
                        conn.send("ok")
                elif msg[0] == "error":
                    clean = True
                    shutil.rmtree(undo, ignore_errors=True)
                    raise TaskError(msg[1])
                else:
                    with task.mutex:
                        if task.cancel:
                            raise Cancelled
                        self._commit(msg[2])
                        task.committed = clean = True
                    shutil.rmtree(undo, ignore_errors=True)
                    self.folder = msg[3]
                    return msg[1]
        except (EOFError, OSError, ConnectionError):
            if task.cancel:
                raise Cancelled from None
            raise TaskError(CRASHED) from None
        finally:
            if not clean:
                # cancelled or crashed: end the process first, so nothing is still writing, then undo
                if self.worker:
                    self.worker.close()
                rollback(undo)
                _retry(os.remove, os.path.join(self.state, "state.tmp"))
                self.worker = Worker(self.workspace, self.state)     # warm up for the restart
                self.worker.prewarm()
            try:
                os.rmdir(self.undo)
            except OSError:
                pass
