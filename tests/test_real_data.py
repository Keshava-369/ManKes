"""Runs the app on real public datasets (they ship with scikit-learn and scikit-image).

    python tests/test_real_data.py            writes REAL_DATA_RESULTS.md

Problems are planted on purpose (copies, gaps, wild values, an ID, a copy of the answer) so we can
see whether the app removes them. The score is what the exported training script prints on test rows.
"""
import os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from PIL import Image
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from app.engine import media
from app.engine.flow import Flow

WORK = tempfile.mkdtemp()
failed = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failed.append(name)


def dirty(df: pd.DataFrame, classify: bool, seed=0) -> pd.DataFrame:
    r = np.random.RandomState(seed)
    d = df.copy()
    feats = [c for c in d.columns if c != "target"]
    for c in feats[:6]:
        d.loc[r.rand(len(d)) < 0.05, c] = np.nan
    for c in feats[:2]:
        rows = r.choice(len(d), 3, replace=False)
        d.loc[d.index[rows], c] = d[c].abs().max() * 50
    d.insert(0, "record_id", [f"R{100000 + i}" for i in range(len(d))])
    d["site"] = "lab"
    d["answer_copy"] = d["target"].map({v: f"C-{i}" for i, v in enumerate(sorted(d["target"].unique()))}) \
        if classify else d["target"] * 3 + 7
    copies = d.sample(int(len(d) * 0.05), random_state=seed)
    return pd.concat([d, copies], ignore_index=True)


def tabular(name, loader, classify):
    raw = loader(as_frame=True).frame
    if classify:
        raw["target"] = raw["target"].map(lambda v: f"class_{v}")
    ref_model = RandomForestClassifier(200, random_state=42, n_jobs=-1) if classify else Ridge()
    cv = StratifiedKFold(5, shuffle=True, random_state=0) if classify else KFold(5, shuffle=True, random_state=0)
    reference = cross_val_score(ref_model, raw.drop(columns="target"), raw["target"], cv=cv).mean()

    bad = dirty(raw, classify)
    path = os.path.join(WORK, f"{name}.csv")
    bad.to_csv(path, index=False)
    t0 = time.time()
    f = Flow(os.path.join(WORK, "out"))
    f.load(path)
    f.configure("Classification" if classify else "Regression", "target",
                "Random Forest Classifier" if classify else "Linear / Ridge Regression")
    res = f.autopilot()
    out = f.export()
    seconds = time.time() - t0
    run = subprocess.run([sys.executable, "train.py"], cwd=out["folder"], capture_output=True, text=True)
    m = re.search(r"Model score.*?:\s*([-\d.]+)", run.stdout)
    score = float(m[1]) if m else float("nan")
    final = f.data["prepare"]
    train, test = f.split["train"], f.split["test"]
    check(f"{name}: ready for ML", res["ready"])
    check(f"{name}: training script runs", run.returncode == 0 and m is not None)
    check(f"{name}: ID, constant and answer-copy columns removed",
          not {"record_id", "site", "answer_copy"} & set(final.columns))
    check(f"{name}: planted copies removed", len(final) <= len(raw))
    check(f"{name}: no gaps in the result", not final.isna().any().any())
    features = [c for c in train.columns if c != "target"]
    check(f"{name}: no row is in both train and test",
          not len(train[features].merge(test[features], how="inner")))
    check(f"{name}: all three formats written",
          all(os.path.exists(os.path.join(out["folder"], f"cleaned_data.{e}")) for e in ("csv", "tsv", "xlsx")))
    combo = f.combine(["linear", "rf", "hgb"], "stack")
    again = subprocess.run([sys.executable, "hybrid_model.py"], cwd=out["folder"], capture_output=True, text=True)
    printed = re.search(r"(?:R2 :|Accuracy:)\s*([-\d.]+)", again.stdout)
    check(f"{name}: combined-model script gives the app's score",
          printed is not None and abs(float(printed[1]) - combo["combined"]["score"]) < 0.005)
    return {"Dataset": name, "Rows × columns (original)": f"{len(raw)} × {raw.shape[1]}",
            "Score type": "accuracy" if classify else "R²", "Original data (5-fold)": f"{reference:.3f}",
            "After planting problems and cleaning": f"{score:.3f}", "Combined 3 models": f"{combo['combined']['score']:.3f}",
            "Test rows": len(test), "Seconds": f"{seconds:.0f}"}


def photos(folder):
    """Real photographs: tiles of brick, grass and gravel textures, plus planted bad files."""
    from skimage import data
    for name in ("brick", "grass", "gravel"):
        img = getattr(data, name)()
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        for i in range(8):
            for j in range(8):
                Image.fromarray(img[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64]).save(
                    os.path.join(folder, name, f"{i}{j}.png"))
    shutil.copy(os.path.join(folder, "brick", "00.png"), os.path.join(folder, "brick", "00_copy.png"))
    Image.open(os.path.join(folder, "grass", "11.png")).save(os.path.join(folder, "grass", "11_again.jpg"), quality=97)
    Image.new("L", (64, 64), 200).save(os.path.join(folder, "gravel", "blank.png"))
    open(os.path.join(folder, "gravel", "broken.png"), "wb").write(b"\x89PNG broken")
    return 3 * 64, 4


def digits(folder):
    """1,797 real handwritten digits."""
    d = datasets.load_digits()
    for i, (img, y) in enumerate(zip(d.images, d.target)):
        os.makedirs(os.path.join(folder, str(y)), exist_ok=True)
        Image.fromarray((img * 255 / 16).astype("uint8")).save(os.path.join(folder, str(y), f"{i}.png"))
    return len(d.target), 0


def pictures(name, make, size):
    src = os.path.join(WORK, name)
    originals, planted = make(src)
    t0 = time.time()
    res = media.process(src, os.path.join(WORK, name + "-out"), {"image_size": size})
    g = res["groups"][0]
    m = g["model"]
    removed = g["removed"]
    check(f"{name}: planted bad files removed", removed >= planted)
    check(f"{name}: hardly any good file removed", originals - g["kept"] <= max(2, originals * 0.01))
    run = subprocess.run([sys.executable, "train_model.py"], cwd=os.path.join(res["folder"], "images"),
                         capture_output=True, text=True)
    check(f"{name}: training script runs", run.returncode == 0)
    return {"Dataset": name, "Files": g["total"], "Planted bad files": planted, "Removed": removed,
            "Classes": len(g["classes"]), "Accuracy on test files": f"{m['accuracy']:.3f}",
            "Guessing": f"{m['guessing']:.3f}", "Seconds": f"{time.time() - t0:.0f}"}


def md(rows):
    cols = list(rows[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


if __name__ == "__main__":
    tables = [tabular("diabetes", datasets.load_diabetes, False),
              tabular("breast_cancer", datasets.load_breast_cancer, True),
              tabular("wine", datasets.load_wine, True),
              tabular("iris", datasets.load_iris, True),
              tabular("digits_table", datasets.load_digits, True)]
    images = [pictures("texture_photos", photos, 64), pictures("handwritten_digits", digits, 32)]
    report = ("# Results on real public datasets\n\n"
              "Made by `python tests/test_real_data.py`. Scores are from test rows the cleaning did not learn from.\n\n"
              "## Tables\n\nEach dataset had 5% copied rows, 5% gaps, wild values, an ID, a constant column "
              "and a copy of the answer planted in it.\n\n" + md(tables) +
              "\n\n## Images\n\n" + md(images) +
              "\n\n## What these results do not show\n\n"
              "- These are small, well-known teaching datasets. Your own data can behave differently.\n"
              "- Each score comes from one split, so small differences (also a score above the original) are chance.\n"
              "- Audio and video were tested only on generated sounds and clips, not real recordings.\n")
    with open(os.path.join(ROOT, "REAL_DATA_RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    print("FAILED:", failed if failed else "none")
    sys.exit(1 if failed else 0)
