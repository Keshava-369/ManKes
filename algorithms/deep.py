"""Deep learning with PyTorch: RNN, LSTM, GRU, TCN, Transformer, CNN, Vision Transformer, GNN and Anomaly Transformer.

torch is imported inside the functions, so the rest of the app works without it.
"""
from __future__ import annotations

import io
import math
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd

from .anomaly import report_series
from .base import SEED, DataError, Param, library, need_column, read_table, register
from .series import FORECAST, SERIES, horizon_of, load_series, report_forecast, season_length
from .supervised import score

TORCH = ("torch",)


def setup(ctx, name):
    torch = library("torch", name)
    torch.manual_seed(SEED)
    return torch, ctx.torch_device(torch)


def on_cpu(state):
    """Saved weights load on any computer."""
    return {k: v.cpu() for k, v in state.items()}


def train(ctx, torch, model, n, batch_loss, epochs, batch=32, lr=1e-3, start=0.15, end=0.8):
    """batch_loss(indices) -> loss tensor. Returns the average loss of each epoch."""
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    order = np.random.RandomState(SEED)
    history = []
    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        indices = order.permutation(n)
        for i in range(0, n, batch):
            part = indices[i:i + batch]
            if len(part) < 2:                      # batch normalisation needs two
                continue
            optimiser.zero_grad()
            loss = batch_loss(part)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += float(loss.detach()) * len(part)
            count += len(part)
        history.append(total / max(count, 1))
        if not math.isfinite(history[-1]):
            raise DataError("Training broke down on this data (the loss is not a number).")
        ctx.progress(start + (end - start) * (epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")
    return history


def loss_chart(ctx, history):
    ctx.lines("Training loss", {"loss": list(enumerate(history, 1))}, "Epoch", "Loss")


EPOCHS = lambda n: Param("epochs", "Training epochs", n, "int", low=1, high=2000)  # noqa: E731


# ------------------------------------------------------------------ forecasting: RNN, LSTM, GRU, TCN
def recurrent_net(torch, kind, hidden):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            cell = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
            self.body = cell(1, hidden, num_layers=1, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):                      # x: (batch, time, 1)
            seq, _ = self.body(x)
            return self.out(seq[:, -1])
    return Net()


def tcn_net(torch, hidden, window):
    nn = torch.nn
    F = torch.nn.functional

    class Block(nn.Module):
        """Two causal, dilated convolutions with a shortcut."""

        def __init__(self, inp, out, dilation):
            super().__init__()
            self.pad = 2 * dilation
            self.a = nn.Conv1d(inp, out, 3, dilation=dilation)
            self.b = nn.Conv1d(out, out, 3, dilation=dilation)
            self.skip = nn.Conv1d(inp, out, 1) if inp != out else nn.Identity()

        def forward(self, x):
            y = F.relu(self.a(F.pad(x, (self.pad, 0))))
            y = F.relu(self.b(F.pad(y, (self.pad, 0))))
            return F.relu(y + self.skip(x))

    levels = 1
    while 1 + 4 * (2 ** levels - 1) < window and levels < 8:     # the last output must see the whole window
        levels += 1

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(*[Block(1 if i == 0 else hidden, hidden, 2 ** i) for i in range(levels)])
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):                      # x: (batch, time, 1)
            return self.out(self.blocks(x.transpose(1, 2))[:, :, -1])
    return TCN()


def forecaster(ctx, kind):
    torch, device = setup(ctx, kind)
    s, freq = load_series(ctx, minimum=40)
    h = horizon_of(ctx, len(s), season_length(ctx, freq, len(s)))
    window = ctx.opt("window") or int(min(36, max(8, (len(s) - h) // 5)))
    if len(s) - h - window < 16:
        raise DataError(f"{kind} needs more time points: at least {h + window + 16} with these settings.")
    if len(s) > 100_000:
        s = s.iloc[-100_000:]
        ctx.note("Used the latest 100,000 points.")
    histories = []

    def fit_forecast(train_series, steps):
        torch.manual_seed(SEED)
        values = train_series.to_numpy(float)
        changes = np.diff(values)                 # the network learns step-to-step changes, so a trend is no problem
        mean, std = changes.mean(), changes.std() + 1e-9
        z = ((changes - mean) / std).astype(np.float32)
        X = np.stack([z[i:i + window] for i in range(len(z) - window)])[..., None]
        y = z[window:][:, None]
        Xt, yt = torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)
        net = (tcn_net(torch, ctx.opt("hidden"), window) if kind == "TCN"
               else recurrent_net(torch, kind, ctx.opt("hidden"))).to(device)
        loss = torch.nn.functional.mse_loss
        histories.append(train(ctx, torch, net, len(X), lambda i: loss(net(Xt[i]), yt[i]), ctx.opt("epochs"),
                               lr=5e-3, start=0.25 if not histories else 0.55, end=0.55 if not histories else 0.85))
        net.eval()
        last = list(z[-window:])
        out = []
        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(np.array(last[-window:], np.float32)[None, :, None], device=device)
                nxt = float(net(x)[0, 0])
                last.append(nxt)
                out.append(nxt * std + mean)
        model = {"state": on_cpu(net.state_dict()), "window": window, "mean": mean, "std": std, "kind": kind,
                 "hidden": ctx.opt("hidden")}
        return values[-1] + np.cumsum(out), model

    original = ctx.save_model
    ctx.save_model = lambda model, name="model.pt": torch.save(model, ctx.path("model.pt"))
    try:
        report_forecast(ctx, s, freq, h, fit_forecast)
    finally:
        ctx.save_model = original
    ctx.metric("Window length", window, "past steps the network looks at")
    loss_chart(ctx, histories[-1])


def sequence_model(id, name, kind, note):
    @register(id, name, "Deep learning", "sequence", libs=TORCH, note=note,
              params=(SERIES[0], SERIES[1], FORECAST[2], FORECAST[3],
                      Param("window", "Past steps used (0 = choose for me)", 0, "int", low=0, high=2000),
                      Param("hidden", "Hidden units", 32, "int", low=4, high=512), EPOCHS(60)))
    def fn(ctx):
        forecaster(ctx, kind)


sequence_model("rnn", "RNN", "RNN", "A plain recurrent network that forecasts a series (PyTorch).")
sequence_model("lstm", "LSTM", "LSTM", "A recurrent network with a longer memory (PyTorch).")
sequence_model("gru", "GRU", "GRU", "A lighter version of LSTM (PyTorch).")
sequence_model("tcn", "TCN (Temporal Convolutional Network)", "TCN", "Dilated causal convolutions (PyTorch).")


# ------------------------------------------------------------------ Transformer for text
def words(text):
    return re.findall(r"\w+", str(text).lower())


@register("transformer", "Transformer (text classification)", "Deep learning", "text", libs=TORCH,
          params=(Param("text", "Text column", None, "column"), Param("target", "Column to predict", None, "column"),
                  EPOCHS(6)),
          note="A small Transformer encoder trained from scratch on your text (PyTorch).")
def transformer(ctx):
    from sklearn.model_selection import train_test_split
    torch, device = setup(ctx, "Transformer")
    nn = torch.nn
    df = read_table(ctx.files["data"])
    target = need_column(ctx, df, "target", "the column to predict")
    column = ctx.options.get("text")
    if not column:
        lengths = {c: df[c].astype(str).str.len().mean() for c in df.columns
                   if c != target and not pd.api.types.is_numeric_dtype(df[c])}
        column = max(lengths, key=lengths.get) if lengths else None
    if not column or column not in df.columns:
        raise DataError("Choose the column that holds the text.")
    df = df[df[column].notna() & df[target].notna()]
    labels = df[target].astype(str)
    df = df[labels.map(labels.value_counts()) >= 2]
    if len(df) < 40 or df[target].nunique() < 2 or df[target].nunique() > 50:
        raise DataError("This needs at least 40 rows of text and 2 to 50 classes.")
    if len(df) > 50_000:
        df = df.sample(50_000, random_state=SEED)
        ctx.note("Used a sample of 50,000 rows.")
    classes, y = np.unique(df[target].astype(str), return_inverse=True)
    tokens = [words(t) for t in df[column]]
    train_i, test_i = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED,
                                       stratify=y if len(df) * 0.2 >= len(classes) else None)
    counts = Counter(w for i in train_i for w in tokens[i])
    vocab = {w: n + 2 for n, (w, _) in enumerate(counts.most_common(20000))}      # 0 padding, 1 unknown
    if len(vocab) < 5:
        raise DataError("The text column holds too few different words.")
    length = int(min(128, max(4, np.percentile([len(t) for t in tokens], 95))))
    codes = np.zeros((len(df), length), np.int64)
    for row, t in enumerate(tokens):
        ids = [vocab.get(w, 1) for w in t[:length]] or [1]
        codes[row, :len(ids)] = ids
    X, Y = torch.from_numpy(codes).to(device), torch.from_numpy(y).long().to(device)

    class Net(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.embed = nn.Embedding(len(vocab) + 2, d, padding_idx=0)
            self.position = nn.Parameter(torch.randn(1, length, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.out = nn.Linear(d, len(classes))

        def forward(self, x):
            padding = x == 0
            h = self.encoder(self.embed(x) + self.position, src_key_padding_mask=padding)
            keep = (~padding).unsqueeze(-1).float()
            return self.out((h * keep).sum(1) / keep.sum(1).clamp(min=1))

    net = Net().to(device)
    loss = nn.functional.cross_entropy
    part = torch.from_numpy(train_i).to(device)
    history = train(ctx, torch, net, len(train_i), lambda i: loss(net(X[part[i]]), Y[part[i]]), ctx.opt("epochs"),
                    lr=1e-3)
    net.eval()
    with torch.no_grad():
        pred = np.concatenate([net(X[torch.from_numpy(test_i[i:i + 256])]).argmax(1).cpu().numpy()
                               for i in range(0, len(test_i), 256)])
    score(ctx, "classification", classes[y[test_i]], classes[pred])
    ctx.metric("Rows: trained / tested", f"{len(train_i):,} / {len(test_i):,}")
    ctx.metric("Vocabulary", len(vocab), "different words learned")
    out = df.iloc[test_i][[column, target]].copy()
    out["predicted"] = classes[pred]
    ctx.save_csv("test_predictions.csv", out)
    loss_chart(ctx, history)
    torch.save({"state": on_cpu(net.state_dict()), "vocab": vocab, "classes": list(classes), "length": length},
               ctx.path("model.pt"))


# ------------------------------------------------------------------ images: CNN, Vision Transformer
def load_images(ctx, size):
    """A .zip with one folder per class. Files are read in memory; nothing is unpacked to disk."""
    from PIL import Image
    try:
        archive = zipfile.ZipFile(ctx.files["data"])
    except zipfile.BadZipFile:
        raise DataError("The images must come as a .zip file with one folder for each class.") from None
    with archive:
        items = []
        for info in archive.infolist():
            parts = info.filename.replace("\\", "/").split("/")
            if (info.is_dir() or len(parts) < 2 or parts[-1].startswith(".") or "__MACOSX" in parts
                    or not parts[-1].lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff"))):
                continue
            items.append((info, parts[-2]))
        if sum(i.file_size for i, _ in items) > 4 * 1024 ** 3:
            raise DataError("The images unpack to more than 4 GB.")
        if len(items) > 20000:
            raise DataError("This takes up to 20,000 images.")
        images, labels, bad = [], [], 0
        for n, (info, label) in enumerate(items):
            try:
                with Image.open(io.BytesIO(archive.read(info))) as im:
                    images.append(np.asarray(im.convert("RGB").resize((size, size)), np.uint8))
                labels.append(label)
            except (OSError, ValueError, Image.DecompressionBombError):
                bad += 1
            if n % 200 == 0:
                ctx.progress(0.05 + 0.1 * n / len(items), f"Reading image {n + 1:,}")
    if bad:
        ctx.note(f"{bad} file(s) could not be read as images and were left out.")
    if not images:
        raise DataError("No images were found. Put each class in its own folder inside the .zip.")
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) < 2 or np.bincount(y).min() < 5:
        raise DataError("This needs at least 2 class folders with 5 or more images each.")
    return np.stack(images), y, classes, [i.filename for i, _ in items]


def image_classifier(ctx, name, build, lr):
    from sklearn.model_selection import train_test_split
    torch, device = setup(ctx, name)
    size = ctx.opt("size")
    images, y, classes, _ = load_images(ctx, size)
    train_i, test_i = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    X = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    mean = X[torch.from_numpy(train_i)].mean(dim=(0, 2, 3), keepdim=True)
    std = X[torch.from_numpy(train_i)].std(dim=(0, 2, 3), keepdim=True) + 1e-6
    X = (X - mean) / std
    Y = torch.from_numpy(y).long()
    net = build(torch, size, len(classes)).to(device)
    loss = torch.nn.functional.cross_entropy
    part = torch.from_numpy(train_i)
    history = train(ctx, torch, net, len(train_i),
                    lambda i: loss(net(X[part[i]].to(device)), Y[part[i]].to(device)), ctx.opt("epochs"), lr=lr)
    net.eval()
    with torch.no_grad():
        pred = np.concatenate([net(X[torch.from_numpy(test_i[i:i + 128])].to(device)).argmax(1).cpu().numpy()
                               for i in range(0, len(test_i), 128)])
    score(ctx, "classification", classes[y[test_i]], classes[pred])
    ctx.metric("Images: trained / tested", f"{len(train_i):,} / {len(test_i):,}")
    ctx.save_csv("test_predictions.csv", pd.DataFrame({"image_number": test_i, "actual": classes[y[test_i]],
                                                       "predicted": classes[pred]}))
    loss_chart(ctx, history)
    torch.save({"state": on_cpu(net.state_dict()), "classes": list(classes), "size": size,
                "mean": mean.flatten().tolist(), "std": std.flatten().tolist()}, ctx.path("model.pt"))


def cnn_net(torch, size, n_classes):
    nn = torch.nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128 * 16, 128), nn.ReLU(), nn.Linear(128, n_classes))


def vit_net(torch, size, n_classes, patch=8, d=96):
    nn = torch.nn

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patches = nn.Conv2d(3, d, patch, stride=patch)
            n = (size // patch) ** 2
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.position = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.out = nn.Linear(d, n_classes)

        def forward(self, x):
            t = self.patches(x).flatten(2).transpose(1, 2)
            t = torch.cat([self.cls.expand(len(x), -1, -1), t], dim=1) + self.position
            return self.out(self.norm(self.encoder(t)[:, 0]))
    return ViT()


SIZE = Param("size", "Images are resized to (pixels)", 64, "int", low=16, high=224)


@register("cnn", "CNN (Convolutional Neural Network)", "Deep learning", "images", libs=TORCH,
          params=(SIZE, EPOCHS(15)), note="Three convolution blocks, trained on your images (PyTorch).")
def cnn(ctx):
    image_classifier(ctx, "CNN", cnn_net, 1e-3)


@register("vit", "Vision Transformer (ViT)", "Deep learning", "images", libs=TORCH, params=(SIZE, EPOCHS(30)),
          note="Cuts images into patches and reads them with a Transformer. Trained from scratch, so it needs "
               "many images (PyTorch).")
def vit(ctx):
    if ctx.opt("size") % 8:
        raise DataError("For the Vision Transformer the image size must divide by 8.")
    image_classifier(ctx, "Vision Transformer", vit_net, 5e-4)


# ------------------------------------------------------------------ graph neural network
def load_graph(ctx):
    nodes = read_table(ctx.files["nodes"])
    edges = read_table(ctx.files["edges"])
    ident = ctx.options.get("node_id") or nodes.columns[0]
    target = need_column(ctx, nodes, "target", "the label column of the nodes file")
    if ident not in nodes.columns or ident == target:
        raise DataError("Choose the node id column of the nodes file.")
    if edges.shape[1] < 2:
        raise DataError("The edges file needs two columns: the two nodes of each link.")
    ids = nodes[ident].astype(str)
    if ids.duplicated().any():
        raise DataError("Every node id must be different.")
    where = {v: i for i, v in enumerate(ids)}
    a = edges.iloc[:, 0].astype(str).map(where)
    b = edges.iloc[:, 1].astype(str).map(where)
    good = a.notna() & b.notna()
    if not good.any():
        raise DataError("The node ids in the edges file do not match the nodes file.")
    if (~good).any():
        ctx.note(f"{int((~good).sum())} link(s) point to unknown nodes and were left out.")
    pairs = np.stack([a[good].to_numpy(int), b[good].to_numpy(int)])
    features = nodes.drop(columns=[ident, target]).select_dtypes(include=[np.number, bool]).astype(float)
    X = features.fillna(features.mean()).fillna(0).to_numpy(np.float32)
    if X.shape[1]:
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    else:
        if len(nodes) > 5000:
            raise DataError("Without number features the graph may have up to 5,000 nodes.")
        ctx.note("The nodes have no number features, so each node is told apart by its position.")
        X = np.eye(len(nodes), dtype=np.float32)
    if len(nodes) > 200_000:
        raise DataError("This takes up to 200,000 nodes.")
    return nodes, pairs, X.astype(np.float32), target


@register("gnn", "GNN (Graph Neural Network)", "Deep learning", "graph", files=("nodes", "edges"), libs=TORCH,
          params=(Param("node_id", "Node id column (nodes file)", None, "column"),
                  Param("target", "Label column (nodes file)", None, "column"), EPOCHS(200),
                  Param("hidden", "Hidden units", 32, "int", low=4, high=512)),
          note="A two-layer graph convolutional network that labels nodes (PyTorch). Blank labels are predicted.")
def gnn(ctx):
    from sklearn.model_selection import train_test_split
    torch, device = setup(ctx, "GNN")
    nn = torch.nn
    nodes, pairs, X, target = load_graph(ctx)
    labelled = np.flatnonzero(nodes[target].notna())
    values = nodes[target].iloc[labelled].astype(str)
    classes, codes = np.unique(values, return_inverse=True)
    if len(classes) < 2 or len(classes) > 50 or np.bincount(codes).min() < 5:
        raise DataError("The label column needs 2 to 50 classes with 5 or more nodes each.")
    y = np.full(len(nodes), -1)
    y[labelled] = codes
    train_i, rest = train_test_split(labelled, test_size=0.4, random_state=SEED, stratify=y[labelled])
    val_i, test_i = train_test_split(rest, test_size=0.5, random_state=SEED)
    n = len(nodes)
    loop = np.arange(n)
    row = np.concatenate([pairs[0], pairs[1], loop])
    col = np.concatenate([pairs[1], pairs[0], loop])
    unique = np.unique(np.stack([row, col]), axis=1)
    degree = np.bincount(unique[0], minlength=n).astype(np.float32)
    weight = 1.0 / np.sqrt(degree[unique[0]] * degree[unique[1]])
    A = torch.sparse_coo_tensor(torch.from_numpy(unique), torch.from_numpy(weight.astype(np.float32)), (n, n)) \
        .coalesce().to(device)
    features = torch.from_numpy(X).to(device)
    Y = torch.from_numpy(y).long().to(device)

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(X.shape[1], ctx.opt("hidden"))
            self.second = nn.Linear(ctx.opt("hidden"), len(classes))
            self.drop = nn.Dropout(0.5)

        def forward(self, h):
            h = torch.relu(torch.sparse.mm(A, self.first(h)))
            return torch.sparse.mm(A, self.second(self.drop(h)))

    net = GCN().to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
    best, best_state, history = -1.0, None, []
    epochs = ctx.opt("epochs")
    for epoch in range(epochs):
        net.train()
        optimiser.zero_grad()
        loss = nn.functional.cross_entropy(net(features)[train_i], Y[train_i])
        loss.backward()
        optimiser.step()
        history.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            val = float((net(features)[val_i].argmax(1) == Y[val_i]).float().mean())
        if val >= best:
            best, best_state = val, {k: v.clone() for k, v in net.state_dict().items()}
        if epoch % 10 == 0:
            ctx.progress(0.15 + 0.65 * epoch / epochs, f"Epoch {epoch + 1} of {epochs}")
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(features).argmax(1).cpu().numpy()
    score(ctx, "classification", classes[y[test_i]], classes[pred[test_i]])
    ctx.metric("Nodes / links", f"{n:,} / {pairs.shape[1]:,}")
    out = nodes.copy()
    out["predicted"] = classes[pred]
    ctx.save_csv("node_predictions.csv", out)
    loss_chart(ctx, history)
    torch.save({"state": on_cpu(best_state), "classes": list(classes)}, ctx.path("model.pt"))


# ------------------------------------------------------------------ Anomaly Transformer (Xu et al., ICLR 2022)
def anomaly_net(torch, length, d=64, heads=4, layers=3):
    nn = torch.nn

    class AnomalyAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.sigma = nn.Linear(d, heads)
            self.out = nn.Linear(d, d)
            position = torch.arange(length, dtype=torch.float32)
            self.register_buffer("distance", (position[:, None] - position[None, :]).abs())

        def forward(self, x):
            B, L, _ = x.shape

            def split(t):
                return t.view(B, L, heads, d // heads).transpose(1, 2)
            q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
            series = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // heads), dim=-1)
            # the prior: a Gaussian around each time step, with a width learned for every step
            sigma = torch.sigmoid(self.sigma(x).transpose(1, 2) * 5) + 1e-5
            sigma = torch.pow(3.0, sigma) - 1
            sigma = sigma.unsqueeze(-1)
            prior = torch.exp(-self.distance ** 2 / (2 * sigma ** 2)) / (math.sqrt(2 * math.pi) * sigma)
            prior = prior / (prior.sum(-1, keepdim=True) + 1e-8)
            y = (series @ v).transpose(1, 2).reshape(B, L, d)
            return self.out(y), series, prior

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = AnomalyAttention()
            self.a, self.b = nn.LayerNorm(d), nn.LayerNorm(d)
            self.feed = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x):
            y, series, prior = self.attention(x)
            x = self.a(x + y)
            return self.b(x + self.feed(x)), series, prior

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Conv1d(1, d, 3, padding=1, padding_mode="circular")
            position = torch.arange(length, dtype=torch.float32)[:, None]
            rate = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
            code = torch.zeros(length, d)
            code[:, 0::2], code[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
            self.register_buffer("position", code[None])
            self.layers = nn.ModuleList([Layer() for _ in range(layers)])
            self.out = nn.Linear(d, 1)

        def forward(self, x):                      # x: (batch, length, 1)
            h = self.embed(x.transpose(1, 2)).transpose(1, 2) + self.position
            pairs = []
            for layer in self.layers:
                h, series, prior = layer(h)
                pairs.append((series, prior))
            return self.out(h), pairs
    return Net()


def divergence(p, q):
    """KL divergence of each time step, averaged over the heads: shape (batch, time)."""
    return (p * ((p + 1e-4).log() - (q + 1e-4).log())).sum(-1).mean(1)


@register("anomaly_transformer", "Anomaly Transformer", "Anomaly detection", "sequence", libs=TORCH,
          params=SERIES + (Param("label", "Column that marks known anomalies (optional)", None, "column"),
                           Param("window", "Window length", 100, "int", low=10, high=500), EPOCHS(10),
                           Param("contamination", "Share of points expected to be unusual", 0.02, "float",
                                 low=0.001, high=0.5)),
          note="A Transformer that compares how each point relates to its neighbours and to the whole window "
               "(PyTorch, written from the paper).")
def anomaly_transformer(ctx):
    torch, device = setup(ctx, "Anomaly Transformer")
    s, _ = load_series(ctx, minimum=100)
    if len(s) > 200_000:
        raise DataError("This takes up to 200,000 points.")
    L = min(ctx.opt("window"), len(s) // 3)
    values = s.to_numpy(float)
    z = ((values - values.mean()) / (values.std() + 1e-9)).astype(np.float32)
    step = max(1, (len(z) - L) // 2000)
    windows = np.stack([z[i:i + L] for i in range(0, len(z) - L + 1, step)])[..., None]
    X = torch.from_numpy(windows).to(device)
    net = anomaly_net(torch, L).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-4)
    order = np.random.RandomState(SEED)
    epochs, k, history = ctx.opt("epochs"), 3.0, []
    for epoch in range(epochs):
        net.train()
        total = 0.0
        indices = order.permutation(len(X))
        for i in range(0, len(X), 32):
            x = X[indices[i:i + 32]]
            optimiser.zero_grad()
            out, pairs = net(x)
            rebuild = torch.nn.functional.mse_loss(out, x)
            # minimax: the prior moves towards the series association, the series association moves away
            away = sum((divergence(series, prior.detach()) + divergence(prior.detach(), series)).mean()
                       for series, prior in pairs) / len(pairs)
            towards = sum((divergence(prior, series.detach()) + divergence(series.detach(), prior)).mean()
                          for series, prior in pairs) / len(pairs)
            (rebuild - k * away).backward(retain_graph=True)
            (rebuild + k * towards).backward()
            optimiser.step()
            total += float(rebuild.detach()) * len(x)
        history.append(total / len(X))
        ctx.progress(0.15 + 0.65 * (epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}")
    starts = list(range(0, len(z) - L + 1, L))
    if starts[-1] + L < len(z):
        starts.append(len(z) - L)
    score_sum, seen = np.zeros(len(z)), np.zeros(len(z))
    net.eval()
    with torch.no_grad():
        for start in starts:
            x = torch.from_numpy(z[start:start + L][None, :, None]).to(device)
            out, pairs = net(x)
            gap = sum((divergence(series, prior) + divergence(prior, series)) * 50 for series, prior in pairs) / len(pairs)
            value = torch.softmax(-gap, dim=-1) * ((out - x) ** 2).mean(-1)
            score_sum[start:start + L] += value[0].cpu().numpy()
            seen[start:start + L] += 1
    result = score_sum / np.maximum(seen, 1)
    flags = result >= np.quantile(result, 1 - ctx.opt("contamination"))
    ctx.metric("Window length", L)
    report_series(ctx, s, result, flags, ctx.options.get("label"))
    loss_chart(ctx, history)
    torch.save({"state": on_cpu(net.state_dict()), "window": L, "mean": float(values.mean()), "std": float(values.std())},
               ctx.path("model.pt"))
