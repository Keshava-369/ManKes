"""Start ManKas: a private local server shown in its own app window."""
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser


def find_edge() -> str | None:
    for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES")):
        if base:
            p = os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
            if os.path.exists(p):
                return p
    return shutil.which("msedge")


def selftest() -> int:
    """Run the whole flow on a small generated table; used by the build to prove the .exe works."""
    import tempfile
    import traceback
    import urllib.request
    log = os.path.join(os.getcwd(), "selftest.log")
    try:
        from app.server import App, make_server
        app = App(tempfile.mkdtemp())
        # through the worker process, exactly as the window does it
        app.run_now("load", {"path": check_table(app.workspace)})
        app.run_now("configure", {"task": "Regression", "target": "price", "algorithm": "Linear / Ridge Regression"})
        result = app.run_now("autopilot", {"cfg": {}})
        for op in ("visuals", "suggest", "export"):
            app.run_now(op)
        app.run_now("combine", {"models": ["linear", "rf"], "method": "stack"})
        # one algorithm through the Algorithms screen's path, then every optional library that was bundled
        app.run_now("algo_run", {"id": "ridge", "files": {"data": check_table(app.workspace)},
                                 "options": {"target": "price"}})
        selftest_libraries()
        selftest_extras(app.workspace)
        server = make_server(app)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        page = opener.open(f"http://127.0.0.1:{server.server_port}/", timeout=20).read()
        ok = result["ready"] and b"ManKas" in page
        text = f"{'PASSED' if ok else 'FAILED'}: {result['proof']['detail']}"
    except Exception:  # noqa: BLE001
        ok, text = False, "FAILED\n" + traceback.format_exc()
    with open(log, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return 0 if ok else 1


def selftest_libraries():
    """A library that was bundled must also load; a missing data file or DLL shows up here."""
    import importlib
    import importlib.util
    from algorithms import REGISTRY
    for name in sorted({lib for algo in REGISTRY.values() for lib in algo.libs}):
        if importlib.util.find_spec(name) is not None:
            importlib.import_module(name)


def check_table(folder: str) -> str:
    """A throw-away table with a known pattern, made only for the build check."""
    import numpy as np
    import pandas as pd
    r = np.random.RandomState(0)
    a, b = r.normal(0, 1, 400), r.normal(0, 1, 400)
    city = r.choice(["x", "y", "z"], 400)
    price = 100 + 12 * a - 7 * b + 5 * (city == "y") + r.normal(0, 2, 400)
    path = os.path.join(folder, "build_check.csv")
    pd.DataFrame({"a": a.round(4), "b": b.round(4), "city": city, "price": price.round(3)}).to_csv(path, index=False)
    return path


def selftest_extras(folder: str):
    """The converter and one tiny image and audio set, so a build missing a library or FFmpeg fails here."""
    import numpy as np
    from PIL import Image
    from app.engine import media
    from app.engine.convert import convert_file

    convert_file(check_table(folder), "check.csv", os.path.join(folder, "convert"), ["xlsx", "json"])
    src = os.path.join(folder, "media-in")
    r = np.random.RandomState(0)
    for label, level in (("dark", 60), ("light", 190)):
        os.makedirs(os.path.join(src, label))
        for i in range(3):
            pixels = np.clip(r.normal(level, 30, (48, 48, 3)), 0, 255).astype("uint8")
            Image.fromarray(pixels).save(os.path.join(src, label, f"{i}.png"))
            tone = 0.5 * np.sin(np.arange(16000) * (0.1 + 0.03 * i + level / 1000))
            media.write_wav(os.path.join(src, label, f"{i}.wav"), tone.astype("float32"), 16000)
    groups = media.process(src, os.path.join(folder, "media-out"))["groups"]
    if sorted((g["kind"], g["kept"]) for g in groups) != [("audio", 6), ("images", 6)]:
        raise RuntimeError(f"media check failed: {[(g['kind'], g['kept'], g['reasons']) for g in groups]}")


def main():
    if sys.argv[1:2] == ["--worker"]:      # the built .exe starts itself again to do the heavy work
        from app.worker import main as work
        return work(sys.argv[2:])
    if sys.argv[1:2] == ["--detect-device"]:      # ... and to look for a graphics card
        from algorithms.device import main as detect
        return detect(sys.argv[2:])
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from app.server import App, make_server

    app = App()
    server = make_server(app)
    url = f"http://127.0.0.1:{server.server_port}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    if "--server-only" not in sys.argv:
        try:
            import webview  # native window (WebView2 on Windows)
            if os.name == "nt":  # own taskbar identity, so Windows shows our icon
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ManKas")
            webview.create_window("ManKas", url, width=1320, height=860, min_size=(1040, 700), background_color="#000000")
            webview.start()
            return
        except Exception:  # noqa: BLE001 - fall back to a browser window
            pass
        edge = find_edge()
        if edge:
            subprocess.Popen([edge, f"--app={url}", "--window-size=1320,860"])
        else:
            webbrowser.open(url)
    else:
        print(url, flush=True)

    # Browser fallback: stop once the window has been closed (no heartbeat) and nothing is running.
    while True:
        time.sleep(5)
        if "--server-only" not in sys.argv and time.time() - app.last_seen > 180 and not app.lock.locked():
            break


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
