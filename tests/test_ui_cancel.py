"""Presses the Cancel button in a real browser.  python tests/test_ui_cancel.py [screenshot_folder]"""
import os, sys, tempfile, threading
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
os.environ["APPDATA"] = tempfile.mkdtemp()
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from app.server import App, make_server
import make_media

shots = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(shots, exist_ok=True)
app = App(tempfile.mkdtemp()); srv = make_server(app)
threading.Thread(target=srv.serve_forever, daemon=True).start()

r = np.random.RandomState(0); n = 60_000
df = pd.DataFrame({f"x{i}": r.randn(n).round(4) for i in range(8)})
df["city"] = r.choice(["Pune", "pune ", "Delhi", None], n)
df["price"] = (df.x0 * 3 + r.randn(n)).round(3)
big = os.path.join(shots, "big.csv"); df.to_csv(big, index=False)
errors = []

with sync_playwright() as pw:
    b = pw.chromium.launch(); p = b.new_page(viewport={"width": 1360, "height": 860})
    p.on("console", lambda m: m.type == "error" and errors.append(m.text)); p.on("pageerror", lambda e: errors.append(str(e)))
    idle = lambda: (p.wait_for_timeout(200), p.wait_for_selector("#busy", state="hidden", timeout=300000), p.wait_for_timeout(500))
    crumb = lambda: p.inner_text("#crumb").lower()

    def cancel(label, after=200, shot=None):
        p.wait_for_selector("#busy:not([hidden]) #cancel", timeout=60000)
        p.wait_for_timeout(after)
        assert p.is_visible("#cancel"), f"{label}: finished before it could be cancelled"
        if shot:
            p.screenshot(path=os.path.join(shots, shot + ".png"))
        p.evaluate("() => { document.querySelector('#toast').textContent = ''; }")
        p.click("#cancel"); idle()
        assert "Cancelled" in p.inner_text("#toast"), f"{label}: {p.inner_text('#toast')}"
        print("PASS", label, "->", crumb(), flush=True)

    p.goto(f"http://127.0.0.1:{srv.server_port}/"); p.wait_for_selector("#drop"); p.wait_for_selector("#boot", state="detached")   # the opening animation
    p.set_input_files("#file", big); cancel("cancel while loading", 30)
    assert "Drop a dataset here" in p.inner_text("#view")
    p.set_input_files("#file", big); idle(); p.wait_for_selector("#next"); p.click("#next")
    p.select_option("#algo", "Random Forest Regressor")   # slow enough to cancel

    p.click("#next"); cancel("cancel the filter suggestions", 30)     # plan runs on entering the step
    assert "algorithm" in crumb()
    p.click("#next"); idle(); p.wait_for_selector("#apply")
    p.click("#apply"); cancel("cancel Apply on the filter step", 100, "cancel_busy")
    assert "algorithm" in crumb()
    p.click("#nav button[data-k=filter]"); p.wait_for_selector("#apply"); p.click("#apply"); idle(); p.wait_for_selector("#next")
    p.click("#next"); idle(); p.wait_for_selector("#apply"); p.click("#apply"); cancel("cancel Apply on AI repair", 100)
    assert "filter" in crumb() and p.is_visible("text=Saved as step1_filtered.csv")

    p.click("#nav button[data-k=algo]"); p.click("#auto")
    p.wait_for_selector("#busy:not([hidden])")
    folder = app.runner.folder
    for _ in range(2000):
        if os.path.exists(os.path.join(app.workspace, folder, "step1_filtered.csv")) and "Saving" not in p.inner_text("#busyMsg"):
            break
        p.wait_for_timeout(50)
    folder = app.runner.folder
    p.wait_for_timeout(2500)
    cancel("cancel Autopilot", 0)
    print("     Autopilot stopped on:", crumb())
    p.click("#nav button[data-k=algo]"); p.click("#auto"); idle(); p.wait_for_selector(".verdict", timeout=300000)
    print("PASS Autopilot restarts and finishes")
    p.click("#next"); idle(); p.wait_for_selector("text=Journey of every column")
    p.click("#nav button[data-k=suggest]"); cancel("cancel the algorithm comparison", 300)
    assert "visualise" in crumb()
    p.click("#nav button[data-k=suggest]")
    p.wait_for_selector("text=Algorithm comparison", timeout=300000)
    cancel("cancel the model test", 600)
    assert p.is_visible("#retest"), p.inner_text("#view")[:600]
    p.screenshot(path=os.path.join(shots, "cancel_model.png"))
    p.click("#retest"); idle(); p.wait_for_selector("text=Model results", timeout=300000); idle()
    p.click("#export"); cancel("cancel export", 500)
    assert "suggest" in crumb()
    p.click("#export"); idle(); p.wait_for_selector("#copy"); print("PASS export works after a cancel")

    p.click("#tools button[data-k=convert]"); p.wait_for_selector("#cdrop")
    p.check("input[data-format=c][value=xlsx]")
    p.set_input_files("#cfile", [big]); cancel("cancel the converter", 800)
    assert "convert" in p.inner_text("#crumb").lower()

    media_dir = os.path.join(shots, "media_src"); make_media.images(media_dir)
    p.click("#tools button[data-k=media]"); p.wait_for_selector("#mdrop")
    p.set_input_files("#mfolder", media_dir); p.wait_for_selector("#mrun")
    p.click("#mrun"); cancel("cancel while copying media files", 40)
    assert not os.path.exists(app.media_inbox) or not os.listdir(app.media_inbox)
    p.select_option("#image_size", "512"); p.click("#mrun")
    p.wait_for_function("() => { const m = document.querySelector('#busyMsg'); return !document.querySelector('#busy').hidden && !/^Copying|^Starting/.test(m.textContent); }", timeout=60000)
    cancel("cancel media processing", 100)
    p.click("#mrun"); idle(); p.wait_for_selector("text=First model test"); print("PASS media works after a cancel")
    b.close()
srv.shutdown()
print("console errors:", errors)
print("Cancel UI test", "PASSED" if not errors else "FAILED")
sys.exit(1 if errors else 0)
