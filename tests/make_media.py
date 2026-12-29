"""Small media datasets with known problems, for tests. Uses real photos from scikit-image if present."""
import io
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def images(folder, per_class=40):
    """Two classes of textured pictures plus: a copy, a near copy, a blank, a broken and a mislabelled copy."""
    r = np.random.RandomState(0)
    for label in ("stripes", "dots"):
        os.makedirs(os.path.join(folder, label), exist_ok=True)
        for i in range(per_class):
            y, x = np.mgrid[0:96, 0:128]
            if label == "stripes":
                base = (np.sin((x + r.randint(40)) / r.uniform(3, 7)) > 0) * 180.0
            else:
                p = r.uniform(7, 13)
                base = ((np.sin((x + r.randint(40)) / p * 2) * np.sin((y + r.randint(40)) / p * 2)) > 0.4) * 200.0
            a = np.stack([base * r.uniform(.5, 1) for _ in range(3)], -1) + r.normal(20, 12, (96, 128, 3))
            Image.fromarray(np.clip(a, 0, 255).astype("uint8")).save(os.path.join(folder, label, f"{i}.jpg"), quality=95)
    s = os.path.join(folder, "stripes")
    shutil.copy(os.path.join(s, "0.jpg"), os.path.join(s, "copy_of_0.jpg"))
    ImageEnhance.Brightness(Image.open(os.path.join(s, "1.jpg"))).enhance(1.01).save(os.path.join(s, "near_1.png"))
    Image.new("RGB", (64, 64), (128, 128, 128)).save(os.path.join(s, "blank.png"))
    open(os.path.join(s, "broken.jpg"), "wb").write(b"not an image at all")
    shutil.copy(os.path.join(s, "2.jpg"), os.path.join(folder, "dots", "really_stripes.jpg"))
    open(os.path.join(folder, "notes.txt"), "w").write("hello")


def audio(folder, ffmpeg="ffmpeg", per_class=24):
    """Two classes of sounds (low and high tones) plus silent, short, duplicate, MP3 and broken files."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from app.engine.media import write_wav
    r = np.random.RandomState(1)
    rate = 22050
    for label, lo, hi in (("low", 180, 420), ("high", 900, 2000)):
        os.makedirs(os.path.join(folder, label), exist_ok=True)
        for i in range(per_class):
            t = np.arange(int(rate * r.uniform(0.8, 1.6))) / rate
            x = 0.4 * np.sin(2 * np.pi * r.uniform(lo, hi) * t) * np.hanning(len(t)) + r.normal(0, .01, len(t))
            x = np.concatenate([np.zeros(rate // 4), x, np.zeros(rate // 4)])
            write_wav(os.path.join(folder, label, f"{i}.wav"), x.astype("float32"), rate)
    low = os.path.join(folder, "low")
    write_wav(os.path.join(low, "silent.wav"), np.zeros(rate, dtype="float32"), rate)
    write_wav(os.path.join(low, "tiny.wav"), (0.5 * np.sin(np.arange(1000))).astype("float32"), rate)
    shutil.copy(os.path.join(low, "0.wav"), os.path.join(low, "0_again.wav"))
    open(os.path.join(low, "broken.mp3"), "wb").write(b"\0\1junk" * 10)
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", os.path.join(folder, "high", "1.wav"),
                    os.path.join(folder, "high", "as_mp3.mp3")], check=True)
    os.remove(os.path.join(folder, "high", "1.wav"))


def video(folder, ffmpeg="ffmpeg", per_class=8):
    """Two classes of clips (moving pattern, colour gradient) plus black, short and duplicate clips."""
    def make(path, source, extra=()):
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", source, *extra,
                        "-pix_fmt", "yuv420p", path], check=True)
    for label in ("bars", "fractal"):
        os.makedirs(os.path.join(folder, label), exist_ok=True)
        for i in range(per_class):
            src = (f"testsrc=size=160x120:rate=10:duration={1.5 + i * 0.1:.1f},hue=h={i * 40}" if label == "bars"
                   else f"mandelbrot=size=160x120:rate=10:start_scale={3 - i * 0.3:.2f}")
            make(os.path.join(folder, label, f"{i}.mp4"), src, ["-t", f"{1.5 + i * 0.1:.1f}"])
    bars = os.path.join(folder, "bars")
    make(os.path.join(bars, "black.mp4"), "color=c=black:size=160x120:rate=10:duration=1")
    make(os.path.join(bars, "short.mp4"), "testsrc=size=160x120:rate=10:duration=0.2")
    shutil.copy(os.path.join(bars, "0.mp4"), os.path.join(bars, "0_copy.mp4"))
