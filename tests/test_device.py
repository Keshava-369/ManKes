"""GPU choice and CPU fallback, checked with stand-in libraries (no GPU is needed).

    python tests/test_device.py

It proves the selection and the fallback logic. It does NOT prove that any real GPU trains correctly.
"""
import importlib.machinery, json, os, sys, tempfile, types
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from algorithms import REGISTRY, device
from algorithms.runner import run

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def module(name, **content):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(content)
    return m


def fake_torch(cuda=False, hip=None, mps=False, broken=False):
    def available():
        if broken:
            raise RuntimeError("driver is broken")
        return cuda
    return module("torch", cuda=types.SimpleNamespace(is_available=available, get_device_name=lambda i: "GeForce RTX 3050"),
                  version=types.SimpleNamespace(hip=hip),
                  backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))


# ------------------------------------------------------------------ which GPU
sys.modules.pop("torch_directml", None)
check("CUDA", device.torch_gpu(fake_torch(cuda=True)) == {"backend": "CUDA", "name": "NVIDIA GeForce RTX 3050", "device": "cuda"})
check("AMD ROCm", device.torch_gpu(fake_torch(cuda=True, hip="6.0"))["backend"] == "ROCm")
check("Apple MPS", device.label(device.torch_gpu(fake_torch(mps=True))) == "Apple GPU (MPS)")
sys.modules["torch_directml"] = module("torch_directml", is_available=lambda: True, device=lambda: "dml-device",
                                       device_name=lambda i: "AMD Radeon RX 6600")
check("DirectML", device.label(device.torch_gpu(fake_torch())) == "AMD Radeon RX 6600 (DirectML)")
sys.modules["torch_directml"] = module("torch_directml", is_available=lambda: 1 / 0)
check("a broken DirectML means CPU", device.torch_gpu(fake_torch()) is None)
sys.modules.pop("torch_directml")
check("a broken CUDA driver means CPU", device.torch_gpu(fake_torch(broken=True)) is None)
check("no GPU means CPU", device.torch_gpu(fake_torch()) is None)


class Broken:                                       # an install whose DLLs will not load
    def find_spec(self, name, path=None, target=None):
        if name == "mankas_broken_library":
            raise OSError("DLL load failed")


sys.meta_path.insert(0, Broken())
check("a library that fails to load is skipped", device.load("mankas_broken_library") is None)
check("a missing library is skipped", device.load("mankas_no_such_library") is None)

# ------------------------------------------------------------------ boosted trees
real_platform = sys.platform
device._hardware, sys.platform = ["NVIDIA GeForce RTX 3050"], "win32"
check("CPU mode never uses the GPU", device.boost_options("xgboost", "cpu", 10**6) == ({}, None))
check("Auto keeps small data on the CPU", device.boost_options("xgboost", "auto", 500) == ({}, None))
check("Auto uses CUDA on large data", device.boost_options("xgboost", "auto", 50_000)[0] == {"device": "cuda"})
check("forced GPU: CatBoost", device.boost_options("catboost", "gpu", 500)[0]["task_type"] == "GPU")
check("forced GPU: LightGBM", device.boost_options("lightgbm", "gpu", 500)[0] == {"device_type": "gpu"})
device._hardware = ["Intel(R) UHD Graphics"]
check("XGBoost needs NVIDIA", device.boost_options("xgboost", "gpu", 500) == ({}, None))
check("Auto leaves built-in Intel graphics alone", device.boost_options("lightgbm", "auto", 50_000) == ({}, None))
check("forced GPU: LightGBM on Intel", "Intel" in device.boost_options("lightgbm", "gpu", 500)[1])
sys.platform = "darwin"
check("LightGBM stays on CPU on macOS", device.boost_options("lightgbm", "gpu", 500) == ({}, None))
sys.platform, device._hardware = real_platform, []
info = device.detect()
check("detection without a graphics card", info["gpu"] is None and "CPU" in info["note"], info)


# ------------------------------------------------------------------ fallback, end to end
class StandInXGB(HistGradientBoostingRegressor):
    """Stands in for XGBoost: fails when asked to use the GPU, as a bad driver would."""
    def __init__(self, fail_gpu=False):
        super().__init__(max_iter=20)
        self.fail_gpu = fail_gpu

    def fit(self, X, y):
        if self.fail_gpu:
            raise RuntimeError("CUDA error: out of memory")
        return super().fit(X, y)


used = []


def make_xgb(**opts):
    used.append(opts.get("device", "cpu"))
    return StandInXGB(fail_gpu=opts.get("device") == "cuda" and make_xgb.broken)


sys.modules["xgboost"] = module("xgboost", XGBRegressor=make_xgb)
device._hardware = ["NVIDIA GeForce RTX 3050"]
work = tempfile.mkdtemp()
r = np.random.RandomState(0)
table = os.path.join(work, "t.csv")
a = r.randn(200)
pd.DataFrame({"a": a, "b": r.randn(200), "y": 3 * a + r.randn(200) * .1}).to_csv(table, index=False)


def go(algorithm, mode):
    used.clear()
    out = tempfile.mkdtemp()
    return run(algorithm, {"data": table}, {"target": "y"}, out, device=mode), out


make_xgb.broken = False
result, out = go("xgboost", "gpu")
check("a working GPU is used and named", used == ["cuda"] and "RTX 3050" in result["device"], (used, result["device"]))
check("the run remembers the device", json.load(open(os.path.join(out, "run.json")))["device"] == "gpu")
make_xgb.broken = True
result, out = go("xgboost", "gpu")
check("a failing GPU falls back to the CPU", used == ["cuda", "cpu"] and result["device"] == "CPU", (used, result["device"]))
check("... and says so", any("run again on the CPU" in n and "out of memory" in n for n in result["notes"]), result["notes"])
check("... with results", result["metrics"] and os.path.exists(os.path.join(out, "model.joblib")))
result, _ = go("xgboost", "cpu")
check("CPU mode", used == ["cpu"] and result["device"] == "CPU")
result, _ = go("ridge", "gpu")
check("forced GPU on a CPU-only algorithm is explained", any("no GPU version" in n for n in result["notes"]), result["notes"])

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
