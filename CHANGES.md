# ManKas 1.0.0: changes

## Changes, in order
1. **Cancel**: long tasks run in a separate process that is stopped on Cancel; half-written files are undone.
2. **Pale white theme** and a remembered dark/light switch.
3. **Algorithms screen**: 87 algorithms, including 11 NLP ones.
4. **New logo**, taller top bar with step name, dataset and progress line.
5. **Opening animation** (about 1.8 s, grows to at most 1.15x, click or key skips, respects "reduce motion").
6. **Built-in sample dataset removed**: the file, its button, the server and engine paths, and the build entries.
7. **Charts redrawn** in plain SVG: larger, axis titles, non-repeating tick labels, new quality-score ring.
8. **Device switch** Auto / GPU / CPU with the real device name and a CPU fallback.
9. **Speed**: the window process no longer loads pandas or scikit-learn, the worker warms up at launch, quicker progress polling.
10. **Build** for Windows, macOS and Linux (`build.bat`, `build.sh`, `tools/build.py`, GitHub workflow), with a lite option.

## Key code

### Opening animation (`app/web/boot.js`)
```js
// the slash cuts down, then the K forms in its wake
play($("bootSlashWipe"), [{ transform: "translate(0px, -340px)" }, { transform: "translate(0px, 0px)" }], 850, 250, ...);
play($("bootKWipe"),     [{ transform: "translate(0px, 0px)" },   { transform: "translate(300px, 0px)" }], 1090, 340, ...);
// grow a little and open the application
play($("bootMark"), [{ transform: "scale(1)" }, { transform: "scale(1.15)" }], 1500, 350, ...);
setTimeout(() => leave(330), 1520);
```

### Sample dataset removal (`app/server.py`, `app/web/app.js`)
```diff
-SAMPLE = os.path.join(BASE, "sample_data", "sample_house_prices.csv")
-        if name == "sample":
-            return self.start("load", {"path": SAMPLE, "sample": True}, jid)
-    ${!d && meta.sample ? '...Try the messy house-price sample...' : ""}
```

### Charts (`app/web/app.js`): one shared plot area, labels that never repeat
```js
function plot(W, H, box, xs, ys, xTitle, yTitle) { /* gridlines, ticks, axis titles */ }
function tickFmt(values) {
  const step = Math.abs(values[1] - values[0]) || 1, big = Math.max(...values.map(Math.abs)) >= 1e4;
  if (big && new Set(values.map(compact)).size === values.length) return compact;
  const d = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step)) + 1);
  return v => big ? v.toLocaleString(undefined, { maximumFractionDigits: d }) : v.toFixed(d);
}
```

### Device choice (`algorithms/device.py`, `algorithms/runner.py`)
```python
def torch_gpu(torch):                 # NVIDIA, AMD ROCm, Apple, then DirectML
    if torch.cuda.is_available(): ...  # "ROCm" when torch.version.hip is set, else "CUDA"
    if torch.backends.mps.is_available(): ...
    dml = load("torch_directml")       # AMD, Intel and other cards on Windows
    ...                                # every probe is guarded; any failure means CPU

try:
    _train(algo, ctx)
except DataError as e:
    if not ctx.gpu:
        raise
    _clear_outputs(out)
    ctx = context("cpu")               # run it again on the CPU and say why
    _train(algo, ctx)
    ctx.note(f"{name} could not run this, so it was run again on the CPU. The GPU said: {reason}")
```

## Measured (on the Linux test machine, not on Windows)
- Window server load: 1.5 s before, 0.05 s after.
- First task: the worker's 1.1 s start-up now happens in the background at launch.
- Accuracy on the real-data test: the same scores as before the speed changes.

## Not verified
- **No .exe or app bundle was built.** PyInstaller is not installed here, and macOS and Windows were not available.
- **No GPU was used.** The choice and fallback logic were tested with stand-in libraries (26 checks). A driver crash
  that kills the process cannot be caught; choose CPU if that happens.
- **Package size was not measured.** The full build with PyTorch is much larger than the old one; CUDA builds are larger still.
- **31 of 87 algorithms were not tested** because their libraries are not installed here (see `ALGORITHM_TESTS.md`).
  Version clashes between those libraries could show up at the first build.

## Written in-house rather than from a library
ID3, C4.5, Eclat, Q-Learning, SARSA, self-supervised learning (on scikit-learn parts), TextRank,
Anomaly Transformer (from the paper), the graph network behind GNN, and the matrix factorisation in collaborative filtering.
