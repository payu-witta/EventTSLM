from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from surprise.harness import bounds, winsor

DEFAULTS = {
    "mlp": {"hidden": [64, 64], "dropout": 0.1, "lr": 1e-3, "wd": 1e-2, "batch": 128, "epochs": 60, "patience": 8, "clip": 1.0, "device": "cpu"},
    "tsmixer": {"blocks": 2, "hidden": 32, "dropout": 0.1, "lr": 1e-3, "wd": 1e-2, "batch": 128, "epochs": 60, "patience": 8, "clip": 1.0, "device": "cpu"}
}


class Mlp(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x.flatten(1)).squeeze(1)


class Block(nn.Module):
    def __init__(self, t, c, hidden, dropout):
        super().__init__()
        self.n1 = nn.BatchNorm1d(t * c)
        self.time = nn.Linear(t, t)
        self.n2 = nn.BatchNorm1d(t * c)
        self.f1 = nn.Linear(c, hidden)
        self.f2 = nn.Linear(hidden, c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        h = self.n1(x.reshape(b, -1)).reshape(b, t, c)
        x = x + self.drop(torch.relu(self.time(h.transpose(1, 2)))).transpose(1, 2)
        h = self.n2(x.reshape(b, -1)).reshape(b, t, c)
        return x + self.drop(self.f2(self.drop(torch.relu(self.f1(h)))))


class Mixer(nn.Module):
    def __init__(self, t, c, blocks, hidden, dropout):
        super().__init__()
        self.blocks = nn.ModuleList([Block(t, c, hidden, dropout) for _ in range(blocks)])
        self.head = nn.Linear(t * c, 1)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x.flatten(1)).squeeze(1)


def moments(x, axes):
    ok = np.isfinite(x)
    n = np.maximum(ok.sum(axes, keepdims=True), 1)
    mu = np.where(ok, x, 0).sum(axes, keepdims=True) / n
    sd = np.sqrt((np.where(ok, x - mu, 0) ** 2).sum(axes, keepdims=True) / n)
    return mu, np.where(sd > 1e-8, sd, 1.0)


def encode(ar, fin, st):
    ar = np.where(np.isfinite(ar), ar, np.nan)
    fin = np.where(np.isfinite(fin), fin, np.nan)
    a = np.nan_to_num(np.clip((ar - st["a"][0]) / st["a"][1], -5, 5))
    z = np.nan_to_num(np.clip((fin - st["f"][0]) / st["f"][1], -5, 5))
    miss = np.isnan(fin).astype(np.float64)
    return np.concatenate([a[:, :, None], z, miss], axis=2).astype(np.float32)


def train(net, x, y, order, cfg, seed):
    n = len(y)
    nv = min(max(1, round(0.15 * n)), n - 1)
    tr, va = order[:-nv], order[-nv:]
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, bad, state = float("inf"), 0, None
    for _ in range(cfg["epochs"]):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            F.mse_loss(net(x[idx]), y[idx]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
        net.eval()
        with torch.no_grad():
            v = F.mse_loss(net(x[va]), y[va]).item()
        if v < best:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(state)
    net.eval()


def fit(kind, ar, fin, meta, y, cfg, seed):
    cfg = {**DEFAULTS[kind], **cfg}
    dev = torch.device(cfg["device"])
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=dev.type != "cpu")
    ar = np.asarray(ar, dtype=np.float64)
    fin = np.asarray(fin, dtype=np.float64)
    ba, bf = bounds(ar, (0, 1)), bounds(fin, (0, 1))
    ar, fin = winsor(ar, ba), winsor(fin, bf)
    st = {"a": moments(ar, (0, 1)), "f": moments(fin, (0, 1))}
    x = torch.from_numpy(encode(ar, fin, st)).to(dev)
    t, c = x.shape[1:]
    net = Mlp(t * c, cfg["hidden"], cfg["dropout"]) if kind == "mlp" else Mixer(t, c, cfg["blocks"], cfg["hidden"], cfg["dropout"])
    net.to(dev)
    order = np.argsort(pd.to_datetime(meta["origin"]).to_numpy(), kind="stable")
    train(net, x, torch.as_tensor(np.asarray(y), dtype=torch.float32, device=dev), order, cfg, seed)

    def predict(ar, fin, meta):
        xs = torch.from_numpy(encode(winsor(np.asarray(ar, dtype=np.float64), ba), winsor(np.asarray(fin, dtype=np.float64), bf), st)).to(dev)
        with torch.no_grad():
            return net(xs).cpu().numpy().astype(np.float64)

    predict.net = net
    return predict


MODELS = {k: partial(fit, k) for k in DEFAULTS}
