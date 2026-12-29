"""Image, audio and video datasets: check every file, remove the bad ones, make the rest uniform.

Folder names become class labels (cats/1.jpg -> "cats"). Original files are never changed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import wave
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dct
from scipy.ndimage import laplace

from ..common import MAX_UNPACKED, safe_relpath
from .convert import clean_formats, write_table

EXTENSIONS = {
    "images": (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"),
    "audio": (".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus", ".wma", ".aif", ".aiff"),
    "video": (".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".m4v", ".flv", ".mpg", ".mpeg", ".3gp"),
}
DEFAULTS = {"image_size": 224, "fit": "pad", "gray": False, "remove_blurry": False, "sample_rate": 16000,
            "seconds": 0.0, "frames": 16, "frame_size": 112}
MAX_FILES = 100_000
MAX_ARRAY = 2 * 1024**3      # larger array sets are skipped; the cleaned files are still written
MAX_AUDIO_SECONDS = 600


def kind_of(name: str) -> str | None:
    ext = os.path.splitext(name)[1].lower()
    return next((k for k, v in EXTENSIONS.items() if ext in v), None)


def unpack_zips(folder: str) -> None:
    for root, _, files in os.walk(folder):
        for f in files:
            if not f.lower().endswith(".zip"):
                continue
            path = os.path.join(root, f)
            total = count = 0
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    if info.is_dir() or "__MACOSX" in info.filename or not kind_of(info.filename):
                        continue
                    total += info.file_size
                    count += 1
                    if total > MAX_UNPACKED or count > MAX_FILES:
                        raise ValueError("The zip is too large (over 8 GB or 100,000 files).")
                    target = os.path.join(root, *safe_relpath(info.filename).split("/"))
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with z.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
            os.remove(path)


def collect(folder: str) -> dict[str, list[tuple[str, str]]]:
    """{kind: [(relative path, full path)]}; unreadable kinds go under 'other'."""
    found: dict[str, list] = {}
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.startswith(".") or f.lower() in ("thumbs.db", "desktop.ini"):
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, folder).replace("\\", "/")
            found.setdefault(kind_of(f) or "other", []).append((rel, full))
    return found


def _labels(files: list[tuple[str, str]]) -> list[str]:
    """Parent folder of each file, if there are at least two different ones; otherwise no labels."""
    parents = [os.path.basename(os.path.dirname(rel)) for rel, _ in files]
    return parents if len({p for p in parents if p}) >= 2 else [""] * len(files)


# ----------------------------------------------------------------- ffmpeg
def ffmpeg_path() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        found = shutil.which("ffmpeg")
        if not found:
            raise ValueError("FFmpeg is needed for audio and video. Run: pip install imageio-ffmpeg") from None
        return found


def _ffmpeg(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # no console flashes on Windows
    return subprocess.run([ffmpeg_path(), "-hide_banner", "-nostdin", *args], capture_output=True,
                          timeout=timeout, creationflags=flags)


def _input(path: str) -> list[str]:
    # only local files: a crafted playlist must not make ffmpeg fetch anything
    return ["-protocol_whitelist", "file,pipe", "-i", path]


# ----------------------------------------------------------------- images
def load_image(path: str) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith(("I", "F")):   # 16-bit and float images: stretch to 0-255
            a = np.asarray(im, dtype="float64")
            a = (a - a.min()) / max(1e-9, a.max() - a.min()) * 255
            return Image.fromarray(a.astype("uint8")).convert("RGB")
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            white = Image.new("RGBA", im.size, (255, 255, 255, 255))
            return Image.alpha_composite(white, im).convert("RGB")
        return im.convert("RGB")


def resize(im: Image.Image, size: int, fit: str) -> Image.Image:
    how = Image.Resampling.LANCZOS
    if fit == "crop":
        return ImageOps.fit(im, (size, size), how)
    if fit == "stretch":
        return im.resize((size, size), how)
    return ImageOps.pad(im, (size, size), how, color=0)


def _gray(a: np.ndarray) -> np.ndarray:
    return a if a.ndim == 2 else a @ np.array([0.299, 0.587, 0.114])


def image_features(arr: np.ndarray) -> dict[str, float]:
    """Fixed-length numbers describing a picture, so ordinary (non deep) models can learn from it."""
    small = np.asarray(Image.fromarray(arr).resize((64, 64), Image.Resampling.BILINEAR), dtype="float32")
    channels = [small] if small.ndim == 2 else [small[..., i] for i in range(3)]
    f: dict[str, float] = {}
    for i, c in enumerate(channels):
        f[f"mean_c{i}"], f[f"std_c{i}"] = float(c.mean()), float(c.std())
        hist = np.histogram(c, bins=8, range=(0, 256))[0] / c.size
        f.update({f"hist_c{i}_{b}": float(v) for b, v in enumerate(hist)})
    g = _gray(small).astype("float32")
    tiny = g.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    f.update({f"px_{i}": float(v) for i, v in enumerate(tiny.ravel())})
    gy, gx = np.gradient(g)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.minimum((ang / np.pi * 8).astype(int), 7)
    for r in range(4):
        for c in range(4):
            block = (slice(r * 16, (r + 1) * 16), slice(c * 16, (c + 1) * 16))
            h = np.bincount(bins[block].ravel(), weights=mag[block].ravel(), minlength=8)
            h = h / (np.linalg.norm(h) + 1e-6)
            f.update({f"edge_{r}{c}_{b}": float(v) for b, v in enumerate(h)})
    f["edge_density"] = float((mag > 20).mean())
    return f


def _dhash(gray: Image.Image) -> int:
    a = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype="int16")
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


class Twins:
    """Finds exact and near-identical items: a cheap hash shortlists, small thumbnails confirm."""

    def __init__(self, limit: float = 2.0):
        self.limit = limit
        self.exact: dict[str, int] = {}
        self.hashes = np.zeros(1024, dtype="uint64")
        self.thumbs: list[np.ndarray] = []
        self.ids: list[int] = []

    def find(self, digest: str, dh: int, thumb: np.ndarray) -> tuple[int | None, str]:
        if digest in self.exact:
            return self.exact[digest], "exact copy"
        n = len(self.ids)
        if n:
            close = np.flatnonzero(np.bitwise_count(self.hashes[:n] ^ np.uint64(dh)) <= 4)
            for j in close:
                if np.abs(self.thumbs[j] - thumb).mean() <= self.limit:
                    return self.ids[j], "near copy"
        return None, ""

    def add(self, item: int, digest: str, dh: int, thumb: np.ndarray):
        n = len(self.ids)
        if n == len(self.hashes):
            self.hashes = np.concatenate([self.hashes, np.zeros(n, dtype="uint64")])
        self.exact[digest] = item
        self.hashes[n] = dh
        self.thumbs.append(thumb)
        self.ids.append(item)


def _image_item(path: str, o: dict, target: str):
    im = load_image(path)
    w, h = im.size
    probe = im.copy()
    probe.thumbnail((256, 256))
    g = np.asarray(probe.convert("L"), dtype="float64")
    row = {"width": w, "height": h, "brightness": round(float(g.mean()), 1), "contrast": round(float(g.std()), 1),
           "sharpness": round(float(laplace(g).var()), 1)}
    if min(w, h) < 8:
        return row, "too small", None
    if g.std() < 3:
        return row, "blank (one flat colour)", None
    row["blurry"] = "yes" if row["sharpness"] < 30 else "no"
    if row["blurry"] == "yes" and o["remove_blurry"]:
        return row, "blurry", None
    out = resize(im, o["image_size"], o["fit"])
    if o["gray"]:
        out = out.convert("L")
    arr = np.asarray(out)
    thumb = np.asarray(im.resize((16, 16), Image.Resampling.BILINEAR), dtype="int16")
    fp = (hashlib.sha1(np.asarray(im).tobytes() + str(im.size).encode()).hexdigest(),
          _dhash(im.convert("L")), thumb)

    def save():
        out.save(target + ".png")
        return target + ".png"
    return row, "", {"fp": fp, "features": image_features(arr), "save": save}


# ------------------------------------------------------------------ audio
def decode_audio(path: str, rate: int) -> np.ndarray:
    r = _ffmpeg(["-v", "error", *_input(path), "-vn", "-ac", "1", "-ar", str(rate),
                 "-t", str(MAX_AUDIO_SECONDS), "-f", "f32le", "pipe:1"])
    x = np.frombuffer(r.stdout, dtype="<f4").astype("float32")
    if r.returncode != 0 or not len(x):
        raise ValueError("no readable sound")
    return np.nan_to_num(x)


def write_wav(path: str, x: np.ndarray, rate: int):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def trim_silence(x: np.ndarray, rate: int) -> np.ndarray:
    hop = max(1, rate // 50)
    frames = np.array([np.abs(x[i:i + hop]).max() for i in range(0, len(x), hop)])
    loud = np.flatnonzero(frames > frames.max() * 0.01)     # within 40 dB of the loudest moment
    return x[loud[0] * hop:(loud[-1] + 1) * hop] if len(loud) else x[:0]


def _mel_bank(rate: int, n_fft: int, n_mels: int = 64) -> np.ndarray:
    mel = lambda f: 2595 * np.log10(1 + f / 700)      # noqa: E731
    pts = 700 * (10 ** (np.linspace(0, mel(rate / 2), n_mels + 2) / 2595) - 1)
    freqs = np.linspace(0, rate / 2, n_fft // 2 + 1)
    bank = np.zeros((n_mels, len(freqs)), dtype="float32")
    for i in range(n_mels):
        lo, mid, hi = pts[i:i + 3]
        bank[i] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return bank


def spectrum(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """(power spectrum frames, log-mel spectrogram 64 x time)."""
    n_fft, hop = 1024, 512
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft).astype("float32")
    power = np.abs(np.fft.rfft(frames, axis=1)).astype("float32") ** 2
    mel = np.log(power @ _mel_bank(rate, n_fft).T + 1e-10)
    return power, mel.T.astype("float32")


def audio_features(x: np.ndarray, rate: int) -> dict[str, float]:
    power, mel = spectrum(x, rate)
    mfcc = dct(mel.T, axis=1, norm="ortho")[:, :13]
    delta = np.diff(mfcc, axis=0) if len(mfcc) > 1 else np.zeros_like(mfcc)
    f: dict[str, float] = {}
    for name, m in (("mfcc", mfcc), ("delta", delta)):
        for i in range(13):
            f[f"{name}{i}_mean"], f[f"{name}{i}_std"] = float(m[:, i].mean()), float(m[:, i].std())
    freqs = np.linspace(0, rate / 2, power.shape[1])
    total = power.sum(axis=1) + 1e-10
    centroid = (power * freqs).sum(axis=1) / total
    width = np.sqrt((power * (freqs - centroid[:, None]) ** 2).sum(axis=1) / total)
    roll = freqs[np.argmax(np.cumsum(power, axis=1) >= 0.85 * total[:, None], axis=1)]
    for name, v in (("centroid", centroid), ("bandwidth", width), ("rolloff", roll)):
        f[f"{name}_mean"], f[f"{name}_std"] = float(v.mean()), float(v.std())
    f["zero_crossings"] = float(np.mean(np.abs(np.diff(np.signbit(x).astype("int8"))))) if len(x) > 1 else 0.0
    f["seconds"] = len(x) / rate
    return f


def _db(v: float) -> float:
    return float(round(20 * np.log10(max(v, 1e-6)), 1))


def _audio_item(path: str, o: dict, target: str):
    rate = o["sample_rate"]
    x = decode_audio(path, rate)
    x = x - x.mean()
    peak = float(np.abs(x).max())
    row = {"seconds": round(len(x) / rate, 2), "peak_db": _db(peak),
           "loudness_db": _db(float(np.sqrt(np.mean(x ** 2)))),
           "clipped_percent": round(float(np.mean(np.abs(x) > 0.999) * 100), 2)}
    if peak < 10 ** (-50 / 20):
        return row, "silent", None
    y = trim_silence(x, rate)
    y = y / np.abs(y).max() * 10 ** (-1 / 20)
    row["seconds_after_trim"] = round(len(y) / rate, 2)
    if len(y) < 0.2 * rate:
        return row, "too short (under 0.2 s)", None
    # the same recording at another volume or in another lossless format gives the same fingerprint
    digest = hashlib.sha1(np.round(y * 2000).astype("int16").tobytes()).hexdigest()

    def save():
        write_wav(target + ".wav", y, rate)
        return target + ".wav"
    return row, "", {"fp": (digest, None, None), "features": audio_features(y, rate), "save": save,
                     "seconds": len(y) / rate}


# ------------------------------------------------------------------ video
def probe_video(path: str) -> dict:
    text = _ffmpeg([*_input(path)], timeout=60).stderr.decode("utf-8", "replace")
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    video = re.search(r"Stream #.*Video:.*?\b(\d{2,5})x(\d{2,5})\b", text)
    if not dur or not video:
        raise ValueError("no readable picture stream")
    h, m, s = dur.groups()
    fps = re.search(r"([\d.]+) fps", text)
    return {"seconds": round(int(h) * 3600 + int(m) * 60 + float(s), 2), "width": int(video[1]),
            "height": int(video[2]), "fps": float(fps[1]) if fps else None,
            "has_sound": bool(re.search(r"Stream #.*Audio:", text))}


def video_frames(path: str, seconds: float, n: int, size: int, fit: str) -> np.ndarray:
    """n frames spread evenly over the clip, as (n, size, size, 3)."""
    s = f"{size}:{size}"
    shape = {"crop": f"scale={s}:force_original_aspect_ratio=increase,crop={s}",
             "stretch": f"scale={s}"}.get(fit, f"scale={s}:force_original_aspect_ratio=decrease,"
                                               f"pad={s}:(ow-iw)/2:(oh-ih)/2")
    r = _ffmpeg(["-v", "error", *_input(path), "-an", "-vf", f"fps={n / max(seconds, 0.1):.6f},{shape}",
                 "-frames:v", str(n), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
    got = len(r.stdout) // (size * size * 3)
    if r.returncode != 0 or not got:
        raise ValueError("frames could not be read")
    a = np.frombuffer(r.stdout[:got * size * size * 3], dtype="uint8").reshape(got, size, size, 3)
    return a[np.minimum(np.arange(n), got - 1)]


def _video_item(path: str, o: dict, target: str):
    info = probe_video(path)
    row = {k: info[k] for k in ("seconds", "width", "height", "fps")}
    if info["seconds"] < 0.5:
        return row, "too short (under 0.5 s)", None
    frames = video_frames(path, info["seconds"], o["frames"], o["frame_size"], o["fit"])
    motion = np.abs(np.diff(frames.astype("int16"), axis=0)).mean(axis=(1, 2, 3))
    row.update(brightness=round(float(frames.mean()), 1), motion=round(float(motion.mean()), 2))
    if frames.mean() < 8:
        return row, "black picture", None
    row["still_picture"] = "yes" if motion.mean() < 0.3 else "no"
    thumbs = [np.asarray(Image.fromarray(f).resize((16, 16)), dtype="int16") for f in frames]
    thumb = np.concatenate([t.ravel() for t in thumbs])
    dh = _dhash(Image.fromarray(frames[len(frames) // 2]).convert("L"))
    digest = hashlib.sha1(frames.tobytes()).hexdigest()
    per = pd.DataFrame([image_features(f) for f in frames])
    feats = {f"avg_{k}": float(v) for k, v in per.mean().items()}
    feats.update({f"change_{k}": float(v) for k, v in per.std(ddof=0).items()})
    feats.update(motion_mean=float(motion.mean()), motion_max=float(motion.max()), seconds=info["seconds"])

    def save():
        os.makedirs(target, exist_ok=True)
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(target, f"frame_{i:02d}.jpg"), quality=92)
        if info["has_sound"]:
            _ffmpeg(["-v", "error", "-y", *_input(path), "-vn", "-ac", "1", "-ar", "16000",
                     os.path.join(target, "sound.wav")])
        return target
    return row, "", {"fp": (digest, dh, thumb), "features": feats, "save": save}


ITEMS = {"images": _image_item, "audio": _audio_item, "video": _video_item}


# ---------------------------------------------------------------- arrays
def _arrays(kind: str, kept: list[dict], folder: str, o: dict) -> tuple[list[str], list[str]]:
    """Model-ready arrays for deep learning, written without holding the whole set in memory."""
    if kind == "images":
        shape = (o["image_size"], o["image_size"]) + (() if o["gray"] else (3,))
        dtype = "uint8"
    elif kind == "video":
        shape, dtype = (o["frames"], o["frame_size"], o["frame_size"], 3), "uint8"
    else:
        secs = o["seconds"] or float(np.clip(np.median([k["seconds"] for k in kept]), 0.5, 10))
        length = int(secs * o["sample_rate"])
        shape, dtype = (length,), "float32"
    total = len(kept) * int(np.prod(shape)) * np.dtype(dtype).itemsize
    if total > MAX_ARRAY:
        return [], [f"The {kind} arrays would need {total / 1e9:.1f} GB, so they were not written. "
                    "Use the cleaned files, or choose a smaller size."]
    os.makedirs(folder, exist_ok=True)
    made = []

    def read(item):
        path = item["out"]
        if kind == "images":
            with Image.open(path) as im:
                return np.asarray(im)
        if kind == "video":
            return np.stack([np.asarray(Image.open(os.path.join(path, f"frame_{i:02d}.jpg")))
                             for i in range(o["frames"])])
        with wave.open(path) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32767
        return np.pad(x[:shape[0]], (0, max(0, shape[0] - len(x))))

    for part in ("train", "test"):
        group = [k for k in kept if k["split"] == part]
        if not group:
            continue
        X = np.lib.format.open_memmap(os.path.join(folder, f"X_{part}.npy"), mode="w+", dtype=dtype,
                                      shape=(len(group),) + shape)
        mels = []
        for i, item in enumerate(group):
            X[i] = read(item)
            if kind == "audio":
                mels.append(spectrum(np.asarray(X[i]), o["sample_rate"])[1])
        X.flush()
        del X
        made.append(f"arrays/X_{part}.npy")
        if mels:
            np.save(os.path.join(folder, f"mel_{part}.npy"), np.stack(mels))
            made.append(f"arrays/mel_{part}.npy")
        if group[0]["code"] >= 0:
            np.save(os.path.join(folder, f"y_{part}.npy"), np.array([k["code"] for k in group], dtype="int64"))
            made.append(f"arrays/y_{part}.npy")
    return made, []


# -------------------------------------------------------- baseline and code
def script_for(labelled: bool, model: str) -> str:
    head = ("# Generated by ManKas. Every file is already cleaned and described by numbers.\n"
            "import pandas as pd\n")
    load = ("\ndf = pd.read_csv('features.csv')\n"
            "columns = [c for c in df.columns if c not in ('file', 'label', 'split')]\n")
    if not labelled:
        return (head + "from sklearn.cluster import KMeans\nfrom sklearn.preprocessing import StandardScaler\n" + load
                + "X = StandardScaler().fit_transform(df[columns])\n"
                + "df['cluster'] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)\n"
                + "print(df[['file', 'cluster']].to_string(index=False))\n")
    imp, est = {
        "Random Forest": ("from sklearn.ensemble import RandomForestClassifier",
                          "RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)"),
        "Logistic Regression": ("from sklearn.linear_model import LogisticRegression\n"
                                "from sklearn.pipeline import make_pipeline\n"
                                "from sklearn.preprocessing import StandardScaler",
                                "make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))"),
    }[model]
    return (head + imp + "\nfrom sklearn.metrics import accuracy_score, classification_report\n" + load
            + "train, test = df[df['split'] == 'train'], df[df['split'] == 'test']\n\n"
            + f"model = {est}\nmodel.fit(train[columns], train['label'].astype(str))\n"
            + "pred = model.predict(test[columns])\n"
            + "print('Accuracy:', accuracy_score(test['label'].astype(str), pred))\n"
            + "print(classification_report(test['label'].astype(str), pred, zero_division=0))\n")


def baseline(table: pd.DataFrame) -> dict | None:
    """Try two quick models on the features: chosen on the training rows, scored on the test rows."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cols = [c for c in table.columns if c not in ("file", "label", "split")]
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    counts = train["label"].value_counts()
    if len(counts) < 2 or counts.min() < 3 or len(test) < 2:
        return None
    models = {"Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
              "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))}
    pick = train.sample(min(len(train), 4000), random_state=0)
    folds = StratifiedKFold(min(3, int(pick["label"].value_counts().min())), shuffle=True, random_state=0)
    scores = {n: float(cross_val_score(m, pick[cols], pick["label"], cv=folds).mean()) for n, m in models.items()}
    best = max(scores, key=scores.get)
    model = models[best].fit(train[cols], train["label"])
    pred = model.predict(test[cols])
    labels = sorted(table["label"].unique())
    out = {"model": best, "accuracy": float(accuracy_score(test["label"], pred)),
           "f1": float(f1_score(test["label"], pred, average="macro", zero_division=0)),
           "recall": float(recall_score(test["label"], pred, average="macro", zero_division=0)),
           "test_files": len(test), "guessing": float(test["label"].value_counts(normalize=True).max())}
    if len(labels) <= 12:
        out["labels"] = labels
        out["confusion"] = confusion_matrix(test["label"], pred, labels=labels).tolist()
    return out


# ----------------------------------------------------------------- the run
def process(source: str, out: str, options: dict | None = None, formats=None, progress=None) -> dict:
    """Clean and preprocess every media file under `source`, writing results under `out`."""
    from sklearn.model_selection import train_test_split

    o = {**DEFAULTS, **{k: v for k, v in (options or {}).items() if k in DEFAULTS}}
    o["image_size"] = int(np.clip(int(o["image_size"]), 16, 1024))
    o["frame_size"] = int(np.clip(int(o["frame_size"]), 32, 512))
    o["frames"] = int(np.clip(int(o["frames"]), 2, 64))
    o["sample_rate"] = int(np.clip(int(o["sample_rate"]), 8000, 48000))
    o["seconds"] = float(np.clip(float(o["seconds"] or 0), 0, 60))
    formats = list(dict.fromkeys(["csv", *clean_formats(formats)]))

    unpack_zips(source)
    found = collect(source)
    skipped = [rel for rel, _ in found.pop("other", [])]
    if not found:
        raise ValueError("No image, audio or video files were found. Tables go through the 8-step screen.")
    total = sum(len(v) for v in found.values())
    if total > MAX_FILES:
        raise ValueError("More than 100,000 files. Split the dataset into smaller parts.")
    done, groups = 0, []
    for kind, files in found.items():
        base = os.path.join(out, kind)
        labels = _labels(files)
        rows, extra = [], []
        twins = Twins(limit=2.0 if kind == "images" else 1.0)
        for (rel, full), label in zip(files, labels):
            done += 1
            if progress:
                progress(0.02 + 0.8 * done / total, f"Checking {kind} {done:,} of {total:,}")
            folder = os.path.join(base, "clean", safe_relpath(label) if label else "")
            os.makedirs(folder, exist_ok=True)
            stem = re.sub(r"[^\w\-]", "_", os.path.splitext(os.path.basename(rel))[0])[:50]
            row = {"file": rel, "label": label, "status": "kept", "reason": "", "split": ""}
            item = None
            try:
                measured, reason, item = ITEMS[kind](full, o, os.path.join(folder, f"{len(rows):05d}_{stem}"))
                row.update(measured)
                if reason:
                    row.update(status="removed", reason=reason)
                    item = None
                else:
                    twin, how = twins.find(*item["fp"]) if item["fp"][2] is not None else (
                        twins.exact.get(item["fp"][0]), "exact copy")
                    if twin is not None:
                        first = rows[twin]
                        if label and first["label"] and first["label"] != label:
                            row.update(status="removed", reason=f"{how} of a file in another class")
                            if first["status"] == "kept":
                                first.update(status="removed", reason=f"{how} of a file in another class")
                                _remove(extra[twin]["out"])
                                extra[twin] = None
                        else:
                            row.update(status="removed", reason=f"{how} of {first['file']}")
                        item = None
                    else:
                        if item["fp"][2] is not None:
                            twins.add(len(rows), *item["fp"])
                        else:
                            twins.exact[item["fp"][0]] = len(rows)
                        item["out"] = item.pop("save")()
            except Exception as e:  # noqa: BLE001 - one broken file must not stop the dataset
                row.update(status="removed", reason="unreadable or damaged file")
                item = None
            rows.append(row)
            extra.append(item)

        kept = [i for i, x in enumerate(extra) if x is not None]
        labelled = any(rows[i]["label"] for i in kept)
        usable = [i for i in kept if rows[i]["label"] or not labelled]
        classes = sorted({rows[i]["label"] for i in usable if rows[i]["label"]})
        if len(usable) >= 5:
            strata = [rows[i]["label"] for i in usable] if labelled else None
            try:
                _, test = train_test_split(usable, test_size=0.2, random_state=42, stratify=strata)
            except ValueError:
                _, test = train_test_split(usable, test_size=0.2, random_state=42)
        else:
            test = []
        for i in usable:
            rows[i]["split"] = "test" if i in set(test) else "train"
        files_made, notes = [], []
        manifest = pd.DataFrame(rows)
        got, n = write_table(manifest, base, "manifest", formats)
        files_made += got
        notes += n
        model = None
        if usable:
            table = pd.DataFrame([{"file": rows[i]["file"], "label": rows[i]["label"], "split": rows[i]["split"],
                                   **extra[i]["features"]} for i in usable])
            got, n = write_table(table, base, "features", formats)
            files_made += got
            notes += n
            if progress:
                progress(0.86, "Writing arrays")
            packs = [dict(extra[i], split=rows[i]["split"],
                          code=classes.index(rows[i]["label"]) if classes else -1) for i in usable]
            made, n = _arrays(kind, packs, os.path.join(base, "arrays"), o)
            files_made += made
            notes += n
            if progress:
                progress(0.92, "Testing a first model")
            model = baseline(table) if labelled else None
            script = script_for(labelled, model["model"] if model else "Random Forest")
            with open(os.path.join(base, "train_model.py"), "w", encoding="utf-8") as f:
                f.write(script)
            files_made.append("train_model.py")
            if classes:
                with open(os.path.join(base, "classes.json"), "w", encoding="utf-8") as f:
                    json.dump(classes, f)
                files_made.append("classes.json")
        else:
            script = ""
        reasons = manifest.loc[manifest["status"] == "removed", "reason"].map(
            lambda r: re.sub(r" of (?!a file).*", "", r)).value_counts()
        groups.append({
            "kind": kind, "total": len(rows), "kept": len(kept), "removed": len(rows) - len(kept),
            "reasons": [{"reason": k, "files": int(v)} for k, v in reasons.items()],
            "classes": [{"name": c, "files": sum(rows[i]["label"] == c for i in kept)} for c in classes],
            "train": sum(r["split"] == "train" for r in rows), "test": sum(r["split"] == "test" for r in rows),
            "model": model, "files": files_made, "notes": notes, "script": script,
            "columns": list(manifest.columns),
            "preview": manifest.head(50).astype(object).where(manifest.head(50).notna(), "").values.tolist(),
        })
    return {"folder": out, "groups": groups, "skipped": len(skipped), "skipped_examples": skipped[:5],
            "options": o}


def _remove(path: str):
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        os.remove(path)
