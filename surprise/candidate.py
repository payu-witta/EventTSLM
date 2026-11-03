from functools import partial

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from surprise.harness import bounds, fit_ridge, flat, winsor
from surprise.text import pca_apply, pca_fit, train_docs

DEFAULTS = {
    "mlp": {"hidden": [64, 64], "dropout": 0.1, "lr": 1e-3, "wd": 1e-2, "batch": 128, "epochs": 60, "patience": 8, "clip": 1.0, "device": "cpu"},
    "tsmixer": {"blocks": 2, "hidden": 32, "dropout": 0.1, "lr": 1e-3, "wd": 1e-2, "batch": 128, "epochs": 60, "patience": 8, "clip": 1.0, "device": "cpu"}
}
DEFAULTS["ridge_text"] = {"text_dim": 32}
DEFAULTS["meta_only"] = {}
DEFAULTS["tsmixer_text"] = {**DEFAULTS["tsmixer"], "text_proj": 32, "fusion": "concat", "heads": 2}
TEXT_MODELS = ("ridge_text", "meta_only", "tsmixer_text")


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


def ridge_pipe():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))


def fit_ridge_text(kind, ar, fin, meta, y, cfg, seed, text=None):
    if text is None:
        p = fit_ridge(ar, fin, meta, y, seed)
        return lambda a, f, m, text=None: p(a, f, m)
    cfg = {**DEFAULTS[kind], **cfg}
    b = bounds(flat(ar, fin))
    proj = pca_fit(train_docs(text["x"], text["mask"]), cfg["text_dim"]) if kind == "ridge_text" else None

    def feats(a, f, t):
        if t is None:
            raise ValueError("this model was fit with text, pass text")
        extra = pca_apply(t["x"], t["mask"], proj) if kind == "ridge_text" else t["meta_block"]
        return np.hstack([winsor(flat(a, f), b), extra.reshape(len(a), -1), t["mask"]])

    m = ridge_pipe().fit(feats(ar, fin, text), y)
    return lambda a, f, mt, text=None: m.predict(feats(a, f, text))


class TextMixer(nn.Module):
    def __init__(self, t, cn, d, cfg):
        super().__init__()
        self.cn, self.d = cn, d
        ct = cfg["text_proj"] + 6
        self.num = nn.ModuleList([Block(t, cn, cfg["hidden"], cfg["dropout"]) for _ in range(cfg["blocks"])])
        self.proj = nn.Linear(d, cfg["text_proj"])
        self.txt = nn.ModuleList([Block(t, ct, cfg["hidden"], cfg["dropout"]) for _ in range(cfg["blocks"])])
        self.attn = nn.MultiheadAttention(t, cfg["heads"], dropout=cfg["dropout"], batch_first=True) if cfg["fusion"] == "attn" else None
        self.norm = nn.LayerNorm(t) if self.attn is not None else None
        self.head = nn.Sequential(nn.Linear(t * (cn + ct), cfg["hidden"]), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 1))

    def forward(self, x):
        a = x[:, :, :self.cn]
        h = torch.cat([self.proj(x[:, :, self.cn:self.cn + self.d]), x[:, :, self.cn + self.d:]], dim=2)
        for b in self.num:
            a = b(a)
        for b in self.txt:
            h = b(h)
        u = torch.cat([a, h], dim=2)
        if self.attn is not None:
            tok = u.transpose(1, 2)
            u = self.norm(tok + self.attn(tok, tok, tok, need_weights=False)[0]).transpose(1, 2)
        return self.head(u.flatten(1)).squeeze(1)


def encode_text(t, st):
    m = t["mask"][:, :, None]
    z = np.clip((np.asarray(t["x"], dtype=np.float64) - st["x"][0]) / st["x"][1], -5, 5)
    r = np.clip((np.asarray(t["meta_block"], dtype=np.float64) - st["m"][0]) / st["m"][1], -5, 5)
    return np.concatenate([np.where(m, z, 0), np.where(m, r, 0), m], axis=2).astype(np.float32)


def fit_tsmixer_text(ar, fin, meta, y, cfg, seed, text=None):
    if text is None:
        p = fit("tsmixer", ar, fin, meta, y, cfg, seed)
        out = lambda a, f, m, text=None: p(a, f, m)
        out.net = p.net
        return out
    cfg = {**DEFAULTS["tsmixer_text"], **cfg}
    dev = torch.device(cfg["device"])
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=dev.type != "cpu")
    ar = np.asarray(ar, dtype=np.float64)
    fin = np.asarray(fin, dtype=np.float64)
    ba, bf = bounds(ar, (0, 1)), bounds(fin, (0, 1))
    ar, fin = winsor(ar, ba), winsor(fin, bf)
    k = text["mask"]
    st = {"a": moments(ar, (0, 1)), "f": moments(fin, (0, 1)), "x": moments(np.asarray(text["x"], dtype=np.float64)[k], (0,)), "m": moments(np.asarray(text["meta_block"], dtype=np.float64)[k], (0,))}

    def build(a, f, t):
        return torch.from_numpy(np.concatenate([encode(a, f, st), encode_text(t, st)], axis=2)).to(dev)

    x = build(ar, fin, text)
    cn = 1 + 2 * fin.shape[2]
    net = TextMixer(x.shape[1], cn, text["x"].shape[2], cfg).to(dev)
    order = np.argsort(pd.to_datetime(meta["origin"]).to_numpy(), kind="stable")
    train(net, x, torch.as_tensor(np.asarray(y), dtype=torch.float32, device=dev), order, cfg, seed)

    def predict(a, f, m, text=None):
        if text is None:
            raise ValueError("this model was fit with text, pass text")
        xs = build(winsor(np.asarray(a, dtype=np.float64), ba), winsor(np.asarray(f, dtype=np.float64), bf), text)
        with torch.no_grad():
            return net(xs).cpu().numpy().astype(np.float64)

    predict.net = net
    return predict


MODELS = {k: partial(fit, k) for k in ("mlp", "tsmixer")}
MODELS["ridge_text"] = partial(fit_ridge_text, "ridge_text")
MODELS["meta_only"] = partial(fit_ridge_text, "meta_only")
MODELS["tsmixer_text"] = fit_tsmixer_text
