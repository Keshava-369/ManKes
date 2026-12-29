"""Small, made-up sample files for each kind of input, with a pattern a working algorithm should find."""
import os
import zipfile

import numpy as np
import pandas as pd


def make_all(folder: str) -> dict:
    os.makedirs(folder, exist_ok=True)
    r = np.random.RandomState(0)
    p = lambda name: os.path.join(folder, name)
    out = {}
    n = 240
    x1, x2, x3 = r.randn(n), r.randn(n), r.uniform(0, 10, n)
    city = r.choice(["Pune", "Delhi", "Surat"], n)
    # regression: a clear linear + squared pattern
    y = 3 * x1 - 2 * x2 + 0.8 * x3 + (city == "Pune") * 4 + r.randn(n) * 0.5
    reg = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "city": city, "price": y})
    reg.loc[::17, "x2"] = np.nan
    reg.to_csv(p("regression.csv"), index=False)
    out["regression"] = p("regression.csv")
    # classification: 3 classes
    score = x1 + 0.6 * x3 - 3 + (city == "Pune") * 1.5
    label = np.where(score < -0.8, "low", np.where(score < 1.2, "mid", "high"))
    cls = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "city": city, "grade": label})
    cls.loc[::19, "x3"] = np.nan
    cls.to_csv(p("classification.csv"), index=False)
    out["classification"] = p("classification.csv")
    semi = cls.copy()
    semi.loc[r.choice(n, 150, replace=False), "grade"] = np.nan
    semi.to_csv(p("semi.csv"), index=False)
    out["semi"] = p("semi.csv")
    # clusters: 3 blobs
    centers = np.array([[0, 0, 0], [6, 6, 0], [0, 6, 6]])
    who = r.randint(0, 3, n)
    blobs = pd.DataFrame(centers[who] + r.randn(n, 3) * 0.6, columns=["a", "b", "c"])
    blobs["segment"] = who
    blobs.to_csv(p("blobs.csv"), index=False)
    out["blobs"] = p("blobs.csv")
    # anomalies: 12 far-away rows, marked 1
    data = r.randn(n, 4)
    odd = r.choice(n, 12, replace=False)
    data[odd] += r.choice([-1, 1], (12, 4)) * r.uniform(4, 7, (12, 4))
    an = pd.DataFrame(data, columns=list("abcd"))
    an["is_odd"] = 0
    an.loc[odd, "is_odd"] = 1
    an.to_csv(p("anomaly.csv"), index=False)
    out["anomaly"] = p("anomaly.csv")
    # sequence: trend + season of 12 + noise, monthly; and one with a planted spike
    t = np.arange(144)
    value = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + r.randn(144)
    pd.DataFrame({"date": pd.date_range("2014-01-01", periods=144, freq="MS").strftime("%Y-%m-%d"),
                  "sales": value.round(2)}).to_csv(p("monthly.csv"), index=False)
    out["sequence"] = p("monthly.csv")
    t = np.arange(600)
    wave = np.sin(2 * np.pi * t / 30) + r.randn(600) * 0.05
    wave[300:308] += 3
    mark = np.zeros(600, int)
    mark[300:308] = 1
    pd.DataFrame({"reading": wave.round(4), "is_odd": mark}).to_csv(p("wave.csv"), index=False)
    out["wave"] = p("wave.csv")
    # hidden states for HMM
    state = np.repeat(np.tile([0, 1], 8), 25)
    pd.DataFrame({"reading": np.where(state, 5.0, 0.0) + r.randn(len(state))}).to_csv(p("states.csv"), index=False)
    out["states"] = p("states.csv")
    # text with a label
    good = ["great", "excellent", "love", "happy", "wonderful", "amazing"]
    bad = ["terrible", "awful", "hate", "broken", "poor", "disappointing"]
    plain = ["the", "product", "was", "delivery", "it", "box", "service", "today", "very"]
    rows = []
    for i in range(300):
        side = i % 2
        words = list(r.choice(good if side else bad, 2)) + list(r.choice(plain, 6))
        r.shuffle(words)
        rows.append((" ".join(words), "positive" if side else "negative"))
    pd.DataFrame(rows, columns=["review", "feeling"]).to_csv(p("reviews.csv"), index=False)
    out["text"] = p("reviews.csv")
    # three themes for topic models and grouping (row i has theme i % 3); rows 91 and 92 copy rows 1 and 2
    themes = (["rocket", "planet", "orbit", "galaxy", "astronaut", "telescope", "comet"],
              ["goal", "match", "striker", "league", "referee", "stadium", "coach"],
              ["recipe", "flour", "oven", "butter", "sugar", "dough", "whisk"])
    docs = [" ".join(["the"] + list(r.choice(themes[i % 3], 6, replace=False))) for i in range(90)]
    docs += [docs[0], docs[1]]
    pd.DataFrame({"text": docs}).to_csv(p("themes.csv"), index=False)
    out["themes"] = p("themes.csv")
    article = ("Solar power is now the cheapest new source of electricity in many countries. "
               "Cheap solar panels have changed how countries plan their electricity supply. "
               "My neighbour owns a green parrot. "
               "Falling panel prices made solar power grow faster than any other electricity source. "
               "We had lunch early yesterday. "
               "Grid operators add batteries so that solar electricity can be used after sunset.")
    with open(p("article.txt"), "w") as f:
        f.write(article.replace(". ", ".\n"))
    out["article"] = p("article.txt")
    # images: bright squares against bright circles
    from PIL import Image, ImageDraw
    with zipfile.ZipFile(p("shapes.zip"), "w") as z:
        for shape in ("square", "circle"):
            for i in range(30):
                im = Image.new("RGB", (48, 48), tuple(int(v) for v in r.randint(0, 60, 3)))
                d = ImageDraw.Draw(im)
                x, y, s = r.randint(4, 16), r.randint(4, 16), r.randint(18, 28)
                getattr(d, "rectangle" if shape == "square" else "ellipse")([x, y, x + s, y + s], fill=(230, 220, 90))
                im.save(p("tmp.png"))
                z.write(p("tmp.png"), f"{shape}/{i}.png")
    os.remove(p("tmp.png"))
    out["images"] = p("shapes.zip")
    # graph: two communities
    ids = [f"n{i}" for i in range(120)]
    group = np.array([i % 2 for i in range(120)])
    feats = r.randn(120, 3) + group[:, None] * 0.7
    nodes = pd.DataFrame(feats, columns=["f1", "f2", "f3"])
    nodes.insert(0, "id", ids)
    nodes["label"] = np.where(group, "red", "blue")
    nodes.to_csv(p("nodes.csv"), index=False)
    edges = []
    for _ in range(500):
        a = r.randint(120)
        same = r.rand() < 0.9
        b = r.choice(np.where((group == group[a]) == same)[0])
        edges.append((ids[a], ids[b]))
    pd.DataFrame(edges, columns=["source", "target"]).to_csv(p("edges.csv"), index=False)
    out["nodes"], out["edges"] = p("nodes.csv"), p("edges.csv")
    # baskets: bread and butter go together
    items = ["milk", "eggs", "tea", "rice", "soap", "apples", "salt"]
    lines = []
    for i in range(200):
        basket = list(r.choice(items, r.randint(1, 4), replace=False))
        if i % 3 == 0:
            basket += ["bread", "butter"]
        lines.append(",".join(basket))
    with open(p("baskets.csv"), "w") as f:
        f.write("\n".join(lines))
    out["transactions"] = p("baskets.csv")
    # ratings: two tastes
    records = []
    for u in range(60):
        for i in r.choice(30, 15, replace=False):
            likes = (u % 2) == (i % 2)
            records.append((f"user{u}", f"film{i}", int(np.clip(round((4.5 if likes else 2) + r.randn() * 0.5), 1, 5))))
    pd.DataFrame(records, columns=["user", "item", "rating"]).to_csv(p("ratings.csv"), index=False)
    out["ratings"] = p("ratings.csv")
    themes = [["space", "rocket", "planet", "alien"], ["love", "wedding", "romance", "heart"]]
    pd.DataFrame([(f"film{i}", f"Film {i}", " ".join(r.choice(themes[i % 2], 5))) for i in range(30)],
                 columns=["item", "title", "description"]).to_csv(p("items.csv"), index=False)
    out["items"] = p("items.csv")
    with open(p("grid.txt"), "w") as f:
        f.write("S..#.\n.H...\n...H.\n#....\n..H.G\n")
    out["grid"] = p("grid.txt")
    return out
