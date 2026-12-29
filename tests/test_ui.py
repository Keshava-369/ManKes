"""Clicks through the real UI in a real browser.  python tests/test_ui.py [screenshot_folder]"""
import os, shutil, sys, tempfile, threading
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
os.environ["APPDATA"] = tempfile.mkdtemp()
from playwright.sync_api import sync_playwright
from app.server import App, make_server
from make_house_data import make_house_data
import make_media

shots = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(shots, exist_ok=True)
app = App(tempfile.mkdtemp()); srv = make_server(app)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/"
new = os.path.join(shots, "new.csv"); make_house_data(100, 5).drop(columns=["price", "price_in_thousands"]).to_csv(new, index=False)
house = os.path.join(shots, "house.csv"); make_house_data().to_csv(house, index=False)
errors = []
with sync_playwright() as pw:
    b = pw.chromium.launch(); p = b.new_page(viewport={"width": 1360, "height": 860})
    p.on("console", lambda m: m.type == "error" and errors.append(m.text)); p.on("pageerror", lambda e: errors.append(str(e)))
    idle = lambda: (p.wait_for_timeout(300), p.wait_for_selector("#busy", state="hidden", timeout=180000), p.wait_for_timeout(700))
    snap = lambda n: p.screenshot(path=os.path.join(shots, n + ".png"))
    def load_house():
        p.click("#nav button[data-k=data]"); p.set_input_files("#file", house); idle()
    p.goto(url); p.wait_for_selector("#drop"); assert p.locator("#sample").count() == 0
    load_house(); snap("1_data")
    p.click("#next"); p.wait_for_selector(".task"); p.select_option("#target", "price")
    p.select_option("#algo", "Linear / Ridge Regression"); p.wait_for_timeout(600); snap("2_algorithm")
    p.click("#next"); idle(); snap("3_filter")
    for stage, n in (("filter", "3"), ("repair", "4"), ("prepare", "5")):
        p.wait_for_selector("#apply", timeout=120000)
        if stage != "filter": snap(f"{n}_{stage}")
        p.click("#apply"); idle(); p.click("#next"); idle()
    p.wait_for_selector(".verdict"); snap("6_recheck"); assert "Ready for machine learning" in p.inner_text(".verdict")
    p.click("#next"); idle(); p.wait_for_selector("text=Journey of every column"); snap("7_visual")
    p.eval_on_selector("#view", "e => e.scrollTop = 620"); p.wait_for_timeout(300); snap("7b_visual")
    p.click("#next"); idle(); p.wait_for_selector("text=Model results", timeout=180000); idle(); snap("8_suggest")
    t = p.text_content("#view"); assert "Limits to know" in t
    p.eval_on_selector("#view", "e => e.scrollTop = 330"); p.wait_for_timeout(300); snap("8b_results")
    p.click("#export"); idle()
    p.click("#theme"); assert p.get_attribute("html", "data-theme") == "dark"; p.wait_for_timeout(400); snap("11_dark_results")
    p.click("#nav button[data-k=visual]"); p.wait_for_timeout(600); snap("12_dark_visual")
    p.reload(); p.wait_for_selector("#nav button"); assert p.get_attribute("html", "data-theme") == "dark"
    p.click("#theme"); p.wait_for_timeout(300)
    load_house(); p.click("#home"); p.wait_for_selector("#drop"); assert "Drop a dataset here" in p.inner_text("#view")
    load_house(); p.click("#next"); p.select_option("#target", "price"); p.click("#auto"); idle(); p.wait_for_selector(".verdict")
    p.click("#nav button[data-k=suggest]"); idle(); p.wait_for_selector("#clear", timeout=180000); idle()
    with p.expect_file_chooser(): p.click("#clear")
    assert "Drop a dataset here" in p.inner_text("#view")
    p.click("#aiBtn"); p.wait_for_timeout(400); snap("9_ai"); p.click("#aiOff")
    # autopilot path + upload through the drop zone, on a small window
    p.set_viewport_size({"width": 1040, "height": 700}); p.click("#nav button[data-k=data]")
    p.set_input_files("#file", new); idle(); p.click("#next")
    p.click(".task[data-t='Clustering']"); p.click("#auto"); idle(); p.wait_for_selector(".verdict")
    assert "Ready for machine learning" in p.inner_text(".verdict"); snap("10_autopilot_small")
    cls = os.path.join(shots, "cls.csv")
    import numpy as np, pandas as pd
    r = np.random.RandomState(0); a = r.randn(600)
    pd.DataFrame({"a": a, "b": r.randn(600), "city": r.choice(["x", "y"], 600), "bought": np.where(a + r.randn(600) * .5 > 0, "yes", "no")}).to_csv(cls, index=False)
    p.set_viewport_size({"width": 1360, "height": 860}); p.click("#home"); p.set_input_files("#file", cls); idle(); p.click("#next")
    p.click(".task[data-t='Classification']"); p.select_option("#target", "bought"); p.click("#auto"); idle()
    p.click("#nav button[data-k=suggest]"); idle(); p.wait_for_selector("text=Confusion matrix", timeout=180000); idle()
    text = p.inner_text("#view"); assert "F1 score" in text and "Recall" in text
    p.eval_on_selector("#view", "e => e.scrollTop = e.scrollHeight"); p.wait_for_timeout(300); snap("14_limits")
    p.eval_on_selector("#view", "e => e.scrollTop = 330"); p.wait_for_timeout(300); snap("13_classification")

    # ---- 3.0: audit, combined model, export formats (still on the classification dataset)
    p.click("#nav button[data-k=recheck]"); p.wait_for_selector("text=Deeper audit"); snap("15_audit")
    if p.query_selector("#flagged"):
        p.click("#flagged"); p.wait_for_selector("#flaggedBox table"); snap("15b_flagged")
    p.click("#nav button[data-k=suggest]"); p.wait_for_selector("#combine"); p.click("#combine"); idle(); p.wait_for_selector("#comboCode")
    assert "StackingClassifier" in p.text_content("#comboCode")
    p.eval_on_selector("#combo", "e => e.scrollIntoView()"); p.wait_for_timeout(300); snap("16_combine")
    p.check("input[data-format=x][value=json]"); p.click("#export"); idle()
    chips = p.inner_text("#view"); assert all(x in chips for x in ("cleaned_data.xlsx", "train.tsv", "test.json", "cleaned_data.csv"))
    p.eval_on_selector("#view", "e => e.scrollTop = e.scrollHeight"); p.wait_for_timeout(300); snap("16b_export")

    # ---- converter
    p.click("#tools button[data-k=convert]"); p.wait_for_selector("#cdrop")
    p.set_input_files("#cfile", [cls, new]); idle(); p.wait_for_selector("text=Converted")
    t = p.inner_text("#view"); assert "cls.xlsx" in t and "new.xlsx" in t; snap("17_convert")

    # ---- media: a folder of pictures, then audio files and a video zip
    media_dir = os.path.join(shots, "media_src")
    shutil.rmtree(media_dir, ignore_errors=True)
    make_media.images(os.path.join(media_dir, "pictures"))
    make_media.audio(os.path.join(media_dir, "sounds"))
    make_media.video(os.path.join(media_dir, "clips"))
    p.click("#tools button[data-k=media]"); p.wait_for_selector("#mdrop"); snap("18_media_empty")
    p.set_input_files("#mfolder", os.path.join(media_dir, "pictures")); p.wait_for_selector("#mrun"); snap("18b_media_settings")
    p.select_option("#image_size", "128"); p.click("#mrun"); idle(); p.wait_for_selector("text=First model test")
    t = p.inner_text("#view"); assert "near copy" in t and "blank" in t and "Accuracy" in t.title(), t[:600]
    p.eval_on_selector("#view", "e => e.scrollTop = 420"); p.wait_for_timeout(300); snap("19_media_images")
    p.click("#mclear"); p.wait_for_selector("#pickFolder")
    z = os.path.join(shots, "clips.zip"); shutil.make_archive(z[:-4], "zip", os.path.join(media_dir, "clips"))
    p.set_input_files("#mfiles", z); p.wait_for_selector("#mrun"); p.click("#mrun"); idle(); p.wait_for_selector("h2:text-is('Video')")
    assert "black picture" in p.inner_text("#view")
    p.click("#mclear"); p.set_input_files("#mfolder", os.path.join(media_dir, "sounds")); p.click("#mrun"); idle()
    p.wait_for_selector("h2:text-is('Audio')"); assert "silent" in p.inner_text("#view"); snap("20_media_audio")
    p.click("[data-table=audio]"); idle(); p.wait_for_selector("#next")
    assert "audio-features.csv" in p.inner_text("#view"); p.click("#next"); p.wait_for_selector(".task"); p.click("#auto"); idle()
    p.wait_for_selector(".verdict"); assert "Ready for machine learning" in p.inner_text(".verdict")
    p.click("#theme"); p.click("#tools button[data-k=media]"); p.wait_for_selector("text=First model test"); snap("21_media_dark")
    p.click("#theme")
    b.close()
srv.shutdown()
print("console errors:", errors)
print("UI test", "PASSED" if not errors else "FAILED", "-", shots)
sys.exit(1 if errors else 0)
