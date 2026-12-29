"""Build ManKas for the computer this runs on (Windows, macOS or Linux), then test the built app.

    python tools/build.py          bundle every optional library that is installed
    python tools/build.py --lite   leave the large ones out, for the smallest app
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# import name -> left out of the lite build
OPTIONAL = {"torch": True, "torch_directml": True, "stable_baselines3": True, "gymnasium": True, "prophet": True,
            "xgboost": True, "catboost": True, "lightgbm": False, "umap": True, "pynndescent": True,
            "mlxtend": False, "pgmpy": True, "hmmlearn": False, "stumpy": True, "pyod": True, "deap": False,
            "gensim": True, "vaderSentiment": False, "webview": False}
NEVER = ["tkinter", "IPython", "jupyter", "notebook", "pytest", "torch.utils.tensorboard", "tensorflow"]


def installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lite", action="store_true")
    lite = parser.parse_args().lite
    bundled = [n for n, large in OPTIONAL.items() if installed(n) and not (lite and large)]
    skipped = [n for n, large in OPTIONAL.items() if installed(n) and lite and large]
    exclude = NEVER + skipped
    if not {"prophet", "pyod"} & set(bundled):
        exclude.append("matplotlib")
    data = [(os.path.join(ROOT, "app", "web"), os.path.join("app", "web")),
            (os.path.join(ROOT, "algorithms"), os.path.join("algorithms_src", "algorithms"))]
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", "ManKas",
               "--icon", os.path.join(ROOT, "app", "web", "icon.ico")]
    for source, target in data:
        command += ["--add-data", f"{source}{os.pathsep}{target}"]
    for name in ("sklearn", "algorithms", "odf", "statsmodels"):
        command += ["--collect-submodules", name]
    for name in ["imageio_ffmpeg"] + bundled:
        command += ["--collect-all", name]
    for name in ("truststore", "xlsxwriter", "xlrd", "openpyxl", "lxml.etree"):
        command += ["--hidden-import", name]
    command += ["--collect-data", "certifi"]
    for name in exclude:
        command += ["--exclude-module", name]
    command.append(os.path.join(ROOT, "main.py"))

    print("Bundling:", ", ".join(bundled) or "no optional libraries")
    missing = [n for n in OPTIONAL if not installed(n) and n not in ("torch_directml", "pynndescent")]
    if missing:
        print("Not installed, so their features will say 'needs install':", ", ".join(missing))
    subprocess.run(command, cwd=ROOT, check=True)

    name = "ManKas.exe" if os.name == "nt" else "ManKas"
    inside = ["ManKas.app", "Contents", "MacOS"] if sys.platform == "darwin" else ["ManKas"]
    exe = os.path.join(ROOT, "dist", *inside, name)
    print("Testing the built app...")
    with tempfile.TemporaryDirectory() as folder:
        code = subprocess.run([exe, "--selftest"], cwd=folder, timeout=900).returncode
        log = os.path.join(folder, "selftest.log")
        if os.path.exists(log):
            with open(log, encoding="utf-8") as f:
                print(f.read())
    if code:
        sys.exit("BUILD FAILED: the built app did not pass its own test.")

    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    source = os.path.join(ROOT, "dist", inside[0])
    archive = os.path.join(ROOT, "dist", f"ManKas-{system}")
    if system == "macos":                                  # ditto keeps the app bundle's links intact
        subprocess.run(["ditto", "-c", "-k", "--keepParent", source, archive + ".zip"], check=True)
    elif system == "windows":
        shutil.make_archive(archive, "zip", source)
    else:
        shutil.make_archive(archive, "gztar", source)      # keeps the execute permission
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, files in os.walk(source) for f in files
               if not os.path.islink(os.path.join(r, f)))
    print(f"Done: {source}  ({size / 1e6:,.0f} MB unpacked)")


if __name__ == "__main__":
    main()
