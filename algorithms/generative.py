"""Generative models on a table of numbers: Autoencoder, VAE, GAN and a diffusion model.

The autoencoder uses scikit-learn. The other three use PyTorch; they write new, made-up rows that
should look like yours (synthetic.csv).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .base import SEED, DataError, Param, library, matrix, read_table, register

CATEGORY = "Generative"
FEATURES = Param("features", "Columns to use (empty = all)", None, "columns")
EXCLUDE = Param("exclude", "Column to leave out (for example the ID)", None, "column")


@register("autoencoder", "Autoencoder", CATEGORY, "table",
          params=(FEATURES, EXCLUDE, Param("code", "Size of the middle layer (0 = choose for me)", 0, "int",
                                           low=0, high=1000),
                  Param("epochs", "Training passes", 600, "int", low=10, high=20000)),
          note="Squeezes each row through a narrow layer and rebuilds it (a neural network, scikit-learn).")
def autoencoder(ctx):
    from sklearn.neural_network import MLPRegressor
    df = read_table(ctx.files["data"])
    exclude = (ctx.options.get("exclude"),) if ctx.options.get("exclude") else ()
    rows, M, prep = matrix(ctx, df, max_rows=100_000, exclude=exclude)
    width = M.shape[1]
    if width < 2:
        raise DataError("An autoencoder needs at least 2 input columns.")
    code = ctx.opt("code") or max(1, min(32, width - 1, int(math.ceil(width * 0.75))))
    if code >= width:
        raise DataError(f"The middle layer must be narrower than the data ({width} columns after preparing).")
    wide = max(16, min(256, width * 4))
    model = MLPRegressor(hidden_layer_sizes=(wide, code, wide), activation="tanh", solver="adam",
                         learning_rate_init=0.01, batch_size=min(64, len(M)), max_iter=ctx.opt("epochs"),
                         random_state=SEED, tol=1e-6, n_iter_no_change=40)
    ctx.progress(0.3, "Training the autoencoder")
    model.fit(M, M)
    ctx.progress(0.75, "Rebuilding")
    back = model.predict(M)
    error = ((M - back) ** 2).mean(axis=1)
    total = ((M - M.mean(axis=0)) ** 2).sum()
    ctx.metric("Variance rebuilt", float(1 - ((M - back) ** 2).sum() / max(total, 1e-12)),
               "1 means the narrow layer lost nothing")
    ctx.metric("Average rebuild error", float(error.mean()))
    ctx.metric("Columns in / middle layer", f"{width} / {code}")
    # the middle-layer values, computed from the first two layers
    a = np.tanh(M @ model.coefs_[0] + model.intercepts_[0])
    Z = np.tanh(a @ model.coefs_[1] + model.intercepts_[1])
    out = rows.copy()
    out["rebuild_error"] = error.round(6)
    for i in range(min(code, 32)):
        out[f"code_{i + 1}"] = Z[:, i].round(6)
    ctx.save_csv("autoencoder_output.csv", out)
    ctx.table("Rows that were hardest to rebuild", out.sort_values("rebuild_error", ascending=False), rows=10)
    ctx.lines("Training loss", {"loss": enumerate(model.loss_curve_, 1)}, "Pass", "Loss")
    if code >= 2:
        ctx.scatter("Rows in the middle layer", Z[:, 0], Z[:, 1], x_label="code 1", y_label="code 2")
    ctx.save_model({"prepare": prep, "model": model})


# ------------------------------------------------------------------ VAE, GAN, diffusion (PyTorch)
class Table:
    """A table as numbers for a network, and back again into columns like the original ones."""

    def __init__(self, ctx, name):
        df = read_table(ctx.files["data"])
        exclude = ctx.options.get("exclude")
        picked = ctx.options.get("features")
        X = df[[c for c in picked if c in df.columns]] if picked else df.drop(columns=[exclude], errors="ignore")
        if len(X) > 50_000:
            X = X.sample(50_000, random_state=SEED)
            ctx.note("Trained on a random sample of 50,000 rows.")
        self.numbers, self.categories, parts = [], [], []
        for c in X.columns:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                v = s.astype(float).replace([np.inf, -np.inf], np.nan)
                if v.notna().sum() < 2:
                    continue
                v = v.fillna(v.median())
                mean, std = float(v.mean()), float(v.std()) or 1.0
                whole = bool((v == v.round()).all())
                self.numbers.append((c, mean, std, whole, float(v.min()), float(v.max())))
                parts.append(((v - mean) / std).to_numpy()[:, None])
            else:
                v = s.astype(str).where(s.notna(), "(empty)")
                values = v.value_counts().index.tolist()
                if len(values) > 30 or len(values) < 2:
                    ctx.note(f"'{c}' was left out: it has {len(values)} different values (2 to 30 are supported).")
                    continue
                self.categories.append((c, values))
                parts.append(np.stack([(v == k).to_numpy(float) for k in values], axis=1))
        if not parts or len(X) < 30:
            raise DataError(f"{name} needs at least 30 rows and one usable column.")
        # numbers first, then one block for each category column
        order = []
        i_num = i_cat = 0
        for c in X.columns:
            if i_num < len(self.numbers) and self.numbers[i_num][0] == c:
                order.append(("n", i_num))
                i_num += 1
            elif i_cat < len(self.categories) and self.categories[i_cat][0] == c:
                order.append(("c", i_cat))
                i_cat += 1
        blocks = dict(zip(order, parts))
        parts = [blocks[("n", i)] for i in range(len(self.numbers))] + \
                [blocks[("c", i)] for i in range(len(self.categories))]
        self.M = np.concatenate(parts, axis=1).astype(np.float32)
        self.real = X[[n[0] for n in self.numbers] + [c[0] for c in self.categories]]
        self.order = [c for c in X.columns if c in set(self.real.columns)]

    def decode(self, Z: np.ndarray) -> pd.DataFrame:
        out = {}
        for i, (c, mean, std, whole, low, high) in enumerate(self.numbers):
            v = np.clip(Z[:, i] * std + mean, low, high)
            out[c] = np.round(v).astype(np.int64) if whole else np.round(v, 4)
        at = len(self.numbers)
        for c, values in self.categories:
            out[c] = np.asarray(values)[Z[:, at:at + len(values)].argmax(axis=1)]
            at += len(values)
        return pd.DataFrame(out)[self.order]


def report_synthetic(ctx, table: Table, made: pd.DataFrame, history: list):
    """How close the made-up rows are to the real ones, column by column."""
    from scipy.stats import ks_2samp
    rows, gaps = [], []
    for c, *_ in table.numbers:
        real = table.real[c].dropna().to_numpy(float)
        gap = float(ks_2samp(real, made[c].to_numpy(float)).statistic)
        gaps.append(gap)
        rows.append({"column": c, "real average": round(float(real.mean()), 3),
                     "made-up average": round(float(made[c].mean()), 3), "gap": round(gap, 3)})
    for c, values in table.categories:
        real = table.real[c].astype(str).where(table.real[c].notna(), "(empty)")
        a = real.value_counts(normalize=True).reindex(values, fill_value=0)
        b = made[c].value_counts(normalize=True).reindex(values, fill_value=0)
        gap = float((a - b).abs().sum() / 2)
        gaps.append(gap)
        rows.append({"column": c, "real average": f"most: {a.idxmax()}", "made-up average": f"most: {b.idxmax()}",
                     "gap": round(gap, 3)})
    label = "Distribution gap (KS)" if table.numbers else "Distribution gap"
    ctx.metric(label, float(np.mean(gaps)), "0 means the made-up rows are spread like the real ones")
    ctx.metric("Rows made", len(made))
    ctx.table("Real against made-up, column by column", pd.DataFrame(rows), rows=40)
    ctx.save_csv("synthetic.csv", made)
    ctx.lines("Training loss", history if isinstance(history, dict) else {"loss": list(enumerate(history, 1))},
              "Epoch", "Loss")
    if len(table.numbers) >= 2:
        a, b = table.numbers[0][0], table.numbers[1][0]
        both = pd.concat([table.real[[a, b]].assign(kind="real"), made[[a, b]].assign(kind="made-up")])
        ctx.scatter(f"{a} against {b}", both[a], both[b], both["kind"], a, b)


PARAMS = (FEATURES, EXCLUDE, Param("rows", "Made-up rows to create (0 = same as yours)", 0, "int",
                                   low=0, high=1_000_000))


def _setup(ctx, name):
    torch = library("torch", name)
    torch.manual_seed(SEED)
    return torch, torch.nn, ctx.torch_device(torch)


def _cpu(module):
    """Saved weights load on any computer."""
    return {k: v.cpu() for k, v in module.state_dict().items()}


def _mlp(nn, sizes, act=None):
    act = act or nn.SiLU
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def _batches(n, size, rng):
    order = rng.permutation(n)
    for i in range(0, n, size):
        part = order[i:i + size]
        if len(part) > 1:
            yield part


@register("vae", "VAE (Variational Autoencoder)", CATEGORY, "table", libs=("torch",),
          params=PARAMS + (Param("epochs", "Training epochs", 300, "int", low=1, high=5000),),
          note="Learns a smooth code of your rows and makes new rows from it (PyTorch).")
def vae(ctx):
    torch, nn, device = _setup(ctx, "VAE")
    table = Table(ctx, "VAE")
    X = torch.from_numpy(table.M).to(device)
    width = X.shape[1]
    code = max(2, min(16, width))
    encoder = _mlp(nn, (width, 128, 128, code * 2)).to(device)
    decoder = _mlp(nn, (code, 128, 128, width)).to(device)
    optimiser = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=2e-3)
    rng = np.random.RandomState(SEED)
    history, epochs, noise_scale = [], ctx.opt("epochs"), 0.1
    for epoch in range(epochs):
        total = 0.0
        for part in _batches(len(X), 128, rng):
            x = X[part]
            mu, logvar = encoder(x).chunk(2, dim=1)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            rebuild = ((decoder(z) - x) ** 2).sum(1) / (2 * noise_scale)
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)
            loss = (rebuild + kl).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(part)
        history.append(total / len(X))
        ctx.progress(0.15 + 0.65 * (epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")
    count = ctx.opt("rows") or len(X)
    with torch.no_grad():
        made = decoder(torch.randn(count, code).to(device)).cpu().numpy()
    report_synthetic(ctx, table, table.decode(made), history)
    torch.save({"encoder": _cpu(encoder), "decoder": _cpu(decoder)}, ctx.path("model.pt"))


@register("gan", "GAN (Generative Adversarial Network)", CATEGORY, "table", libs=("torch",),
          params=PARAMS + (Param("epochs", "Training epochs", 400, "int", low=1, high=5000),),
          note="Two networks compete: one makes rows, one spots the fakes. Results vary more than with VAE "
               "or diffusion (PyTorch).")
def gan(ctx):
    torch, nn, device = _setup(ctx, "GAN")
    table = Table(ctx, "GAN")
    X = torch.from_numpy(table.M).to(device)
    width, noise = X.shape[1], max(8, min(64, X.shape[1] * 2))
    leaky = lambda: nn.LeakyReLU(0.2)  # noqa: E731
    maker = _mlp(nn, (noise, 128, 128, width), leaky).to(device)
    judge = _mlp(nn, (width, 128, 128, 1), leaky).to(device)
    opt_m = torch.optim.Adam(maker.parameters(), lr=1e-3, betas=(0.5, 0.9))
    opt_j = torch.optim.Adam(judge.parameters(), lr=1e-3, betas=(0.5, 0.9))
    bce = nn.functional.binary_cross_entropy_with_logits
    start = len(table.numbers)

    def make(n):
        """Numbers stay as they are; each category block becomes shares that add to 1."""
        out = maker(torch.randn(n, noise).to(device))
        parts, at = [out[:, :start]], start
        for _, values in table.categories:
            parts.append(nn.functional.gumbel_softmax(out[:, at:at + len(values)], tau=0.5))
            at += len(values)
        return torch.cat(parts, dim=1)

    rng = np.random.RandomState(SEED)
    d_history, g_history, epochs = [], [], ctx.opt("epochs")
    for epoch in range(epochs):
        d_total = g_total = 0.0
        for part in _batches(len(X), 128, rng):
            real = X[part]
            n = len(part)
            fake = make(n)
            d_loss = (bce(judge(real), torch.full((n, 1), 0.9).to(device))
                      + bce(judge(fake.detach()), torch.zeros(n, 1).to(device)))
            opt_j.zero_grad()
            d_loss.backward()
            opt_j.step()
            g_loss = bce(judge(make(n)), torch.ones(n, 1).to(device))
            opt_m.zero_grad()
            g_loss.backward()
            opt_m.step()
            d_total += float(d_loss.detach()) * n
            g_total += float(g_loss.detach()) * n
        d_history.append((epoch + 1, d_total / len(X)))
        g_history.append((epoch + 1, g_total / len(X)))
        ctx.progress(0.15 + 0.65 * (epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")
    count = ctx.opt("rows") or len(X)
    maker.eval()
    with torch.no_grad():
        made = make(count).cpu().numpy()
    report_synthetic(ctx, table, table.decode(made), {"judge": d_history, "maker": g_history})
    torch.save({"maker": _cpu(maker), "judge": _cpu(judge)}, ctx.path("model.pt"))


@register("diffusion", "Diffusion Model (DDPM)", CATEGORY, "table", libs=("torch",),
          params=PARAMS + (Param("epochs", "Training epochs", 500, "int", low=1, high=10000),),
          note="Learns to remove noise step by step, then makes new rows from pure noise (PyTorch).")
def diffusion(ctx):
    torch, nn, device = _setup(ctx, "Diffusion model")
    table = Table(ctx, "The diffusion model")
    X = torch.from_numpy(table.M).to(device)
    width, steps = X.shape[1], 100
    beta = torch.linspace(1e-4, 0.1, steps).to(device)
    alpha = 1 - beta
    keep = torch.cumprod(alpha, 0)
    half = 16
    freq = torch.exp(-math.log(1000.0) * torch.arange(half) / half).to(device)

    def when(t):
        angle = t[:, None].float() * freq[None, :]
        return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1)

    net = _mlp(nn, (width + 2 * half, 256, 256, 256, width)).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.RandomState(SEED)
    history, epochs = [], ctx.opt("epochs")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    for epoch in range(epochs):
        total = 0.0
        for part in _batches(len(X), 128, rng):
            x = X[part]
            t = torch.randint(0, steps, (len(x),)).to(device)
            eps = torch.randn_like(x)
            noisy = keep[t].sqrt()[:, None] * x + (1 - keep[t]).sqrt()[:, None] * eps
            loss = ((net(torch.cat([noisy, when(t)], 1)) - eps) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(x)
        schedule.step()
        history.append(total / len(X))
        ctx.progress(0.15 + 0.6 * (epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")
    count = ctx.opt("rows") or len(X)
    ctx.progress(0.8, "Making new rows")
    pieces = []
    with torch.no_grad():
        for start in range(0, count, 10_000):
            n = min(10_000, count - start)
            x = torch.randn(n, width).to(device)
            for t in range(steps - 1, -1, -1):
                eps = net(torch.cat([x, when(torch.full((n,), t).to(device))], 1))
                x = (x - beta[t] / (1 - keep[t]).sqrt() * eps) / alpha[t].sqrt()
                if t:
                    x = x + beta[t].sqrt() * torch.randn_like(x)
            pieces.append(x.cpu().numpy())
    report_synthetic(ctx, table, table.decode(np.concatenate(pieces)), history)
    torch.save({"state": _cpu(net), "steps": steps}, ctx.path("model.pt"))
