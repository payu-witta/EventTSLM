import copy
import os
import re
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from volrisk import harness

CONFIG = {
    "model": "lgb",
    "loss": "l2",
    "groups": {"rv": True, "range": True, "gap_signed": True, "volume": True, "market": True, "vix": True, "calendar": True, "since_er": True, "tsfm": False, "tsfm_mkt": False},
    "extras": {"ticker_id": False, "semivar": False, "quarticity": False, "to_er_est": False},
    "params": {"objective": "regression", "num_leaves": 31, "learning_rate": 0.03, "min_data_in_leaf": 500, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "num_threads": 8, "verbose": -1},
    "rounds": 3000,
    "early_stop": 200,
    "ridge_alphas": [0.1, 1.0, 10.0, 100.0],
    "mlp": {"hidden": 64, "epochs": 200, "lr": 1e-3, "batch": 4096, "patience": 20},
    "gru": {"hidden": 64, "window": 66, "epochs": 60, "lr": 1e-3, "batch": 1024, "patience": 8, "static": []},
    "tsfm": {"cache": "chronos2_lpk1_c512", "agg": "mean", "mkt_cache": "chronos2_mkt_c512", "vix_cache": "chronos2_vix_c512"},
    "emb": {"cache": "chronos2_emb_lpk1_c512", "hidden": 64, "epochs": 100, "lr": 1e-3, "batch": 2048, "patience": 10, "static": []},
    "avg_with": [],
    "base": None,
    "base_feature": False,
    "cal": None,
    "blend_with": None,
    "blend_grid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
}

GROUPS = {
    "rv": ["lrv1", "lrv5", "lrv22", "lrv66", "lrv252", "labs5", "labs22"],
    "range": ["lpk1", "lpk5", "lpk22", "lgk5", "lgk22", "lrs5", "lrs22"],
    "gap_signed": ["lgap5", "lgap22", "gap_share22", "r1", "r5", "r22"],
    "volume": ["lvol1_22", "lvol5_22"],
    "market": ["mkt_r1", "mkt_lrv5", "mkt_lrv22", "disp1", "disp5", "beta252", "lidio252"],
    "vix": ["lvix", "dlvix5", "vrp22", "spx_lrv5", "spx_lrv22", "spx_lpk5"],
    "calendar": ["dow", "month", "span_days"],
    "since_er": ["since_er"],
    "tsfm": ["ltsfm_med", "ltsfm_mean", "tsfm_spread"],
    "tsfm_mkt": ["ltsfm_mkt_med", "ltsfm_vix_med"]
}

EXTRAS = {
    "ticker_id": ["ticker_id"],
    "semivar": ["lsv_neg5", "lsv_neg22", "lsv_pos5", "lsv_pos22"],
    "quarticity": ["lrq22", "harq1"],
    "to_er_est": ["to_er_est", "er5_est"]
}

EXTERNAL = ["tsfm", "tsfm_mkt"]
ALL = [c for g in (GROUPS, EXTRAS) for k, v in g.items() if k not in EXTERNAL for c in v]
SEQ = ["lrv1", "lpk1", "lgap1", "r1", "mkt_lrv1", "lvix", "spx_lrv1"]
FINITE = ["dow", "month", "span_days", "ticker_id", "since_er", "to_er_est", "er5_est"]


def merge(cfg, overrides):
    out = copy.deepcopy(cfg)
    for key, val in overrides.items():
        *path, last = key.split(".")
        d = out
        for p in path:
            d = d[p]
        if last not in d and key.split(".")[0] != "params":
            raise KeyError(key)
        d[last] = val
    return out


def columns(cfg):
    return [c for k, v in GROUPS.items() if cfg["groups"][k] for c in v] + [c for k, v in EXTRAS.items() if cfg["extras"][k] for c in v]


def avg(x, w):
    return x.rolling(w).mean()


def l5(x):
    return np.log(harness.H * x + harness.EPS)


def pk(h, l):
    return np.log(h / l) ** 2 / (4 * np.log(2))


def gk(h, l, o, c):
    return 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2


def rs(h, l, o, c):
    return np.log(h / o) * np.log(h / c) + np.log(l / o) * np.log(l / c)


def er_filings(events_path):
    ev = pd.read_parquet(events_path, columns=["ticker", "accepted_et", "items"])
    is_er = ev["items"].fillna("").str.split(",").map(lambda s: "2.02" in [x.strip() for x in s])
    ev = ev[is_er & ev["accepted_et"].notna()]
    day = pd.DatetimeIndex(pd.to_datetime(ev["accepted_et"])).normalize().as_unit("ns")
    return ev["ticker"].to_numpy(), day


def since_er(idx, cols, tk, day):
    q = idx.searchsorted(day)
    c = cols.get_indexer(tk)
    ok = (c >= 0) & (q < len(idx))
    last = np.full((len(idx), len(cols)), np.nan)
    last[q[ok], c[ok]] = q[ok]
    last = pd.DataFrame(last, index=idx, columns=cols).ffill()
    return last.rsub(np.arange(len(idx)), axis=0).fillna(130).clip(upper=130)


def to_er_est(idx, cols, tk, day):
    step = pd.Timedelta(days=364)
    ext = idx.append(pd.bdate_range(idx[-1] + pd.Timedelta(days=1), idx[-1] + pd.Timedelta(days=400)))
    out = np.full((len(idx), len(cols)), 130.0)
    for j, t in enumerate(cols):
        d = day[tk == t].unique().sort_values()
        if len(d) == 0:
            continue
        i = np.minimum(d.searchsorted(idx - step, side="right"), len(d) - 1)
        ok = (d[i] > idx - step) & (d[i] <= idx)
        k = ext.searchsorted(d[i] + step)
        out[ok, j] = np.minimum(k - np.arange(len(idx)), 130)[ok]
    return pd.DataFrame(out, index=idx, columns=cols)


def features(wide, ext, panel, events_path="data/events/events.parquet", market_wide=None):
    idx = wide["aclose"].index
    cols = wide["aclose"].columns
    o, h, l, c = wide["aopen"], wide["ahigh"], wide["alow"], wide["aclose"]
    r = harness.log_returns(wide)
    r2 = r**2
    r4 = r**4
    g2 = np.log(o / c.shift(1)) ** 2
    vol = wide["volume"]
    rm = r if market_wide is None else harness.log_returns(market_wide).reindex(idx)
    m = rm.mean(axis=1)
    vm = m.rolling(252).var()
    beta = r.rolling(252).cov(m).div(vm, axis=0)
    idio = r.rolling(252).var() - beta.pow(2).mul(vm, axis=0)
    p = pk(h, l)
    g = gk(h, l, o, c)
    q = rs(h, l, o, c)
    lrv22 = l5(avg(r2, 22))
    lvix = np.log(ext["vix_close"])
    sr = np.log(ext["spx_close"]).diff()
    tk, day = er_filings(events_path)
    est = to_er_est(idx, cols, tk, day)
    d = {
        "lrv1": l5(r2),
        "lrv5": l5(avg(r2, 5)),
        "lrv22": lrv22,
        "lrv66": l5(avg(r2, 66)),
        "lrv252": l5(avg(r2, 252)),
        "labs5": np.log(avg(r.abs(), 5) + 1e-4),
        "labs22": np.log(avg(r.abs(), 22) + 1e-4),
        "lpk1": l5(p),
        "lpk5": l5(avg(p, 5)),
        "lpk22": l5(avg(p, 22)),
        "lgk5": l5(avg(g, 5)),
        "lgk22": l5(avg(g, 22)),
        "lrs5": l5(avg(q, 5)),
        "lrs22": l5(avg(q, 22)),
        "lgap5": l5(avg(g2, 5)),
        "lgap22": l5(avg(g2, 22)),
        "gap_share22": avg(g2, 22) / (avg(r2, 22) + harness.EPS / harness.H),
        "r1": r,
        "r5": r.rolling(5).sum(),
        "r22": r.rolling(22).sum(),
        "lvol1_22": np.log(vol / avg(vol, 22)),
        "lvol5_22": np.log(avg(vol, 5) / avg(vol, 22)),
        "mkt_r1": m,
        "mkt_lrv5": l5(avg(m**2, 5)),
        "mkt_lrv22": l5(avg(m**2, 22)),
        "disp1": rm.std(axis=1),
        "disp5": avg(rm.std(axis=1), 5),
        "beta252": beta,
        "lidio252": l5(idio),
        "lvix": lvix,
        "dlvix5": lvix - lvix.shift(5),
        "vrp22": lrv22.rsub(np.log((ext["vix_close"] / 100) ** 2 * harness.H / 252 + harness.EPS), axis=0),
        "spx_lrv5": l5(avg(sr**2, 5)),
        "spx_lrv22": l5(avg(sr**2, 22)),
        "spx_lpk5": l5(avg(pk(ext["spx_high"], ext["spx_low"]), 5)),
        "since_er": since_er(idx, cols, tk, day),
        "lsv_neg5": l5(avg(r2 * (r < 0), 5)),
        "lsv_neg22": l5(avg(r2 * (r < 0), 22)),
        "lsv_pos5": l5(avg(r2 * (r > 0), 5)),
        "lsv_pos22": l5(avg(r2 * (r > 0), 22)),
        "lrq22": np.log(5 * avg(r4, 22) + harness.EPS**2),
        "harq1": np.sqrt(avg(r4, 22)) * np.exp(l5(r2)),
        "to_er_est": est,
        "er5_est": (est <= 5).astype(float)
    }
    rp = panel["pos"].to_numpy()
    tick = panel.index.get_level_values("ticker")
    cp = cols.get_indexer(tick)
    out = {k: v.to_numpy()[rp, cp] if v.ndim == 2 else v.to_numpy()[rp] for k, v in d.items()}
    dates = panel.index.get_level_values("date")
    out["dow"] = dates.dayofweek.to_numpy()
    out["month"] = dates.month.to_numpy()
    out["span_days"] = (idx[rp + harness.H] - idx[rp + 1]).days.to_numpy() + 1
    out["ticker_id"] = pd.Index(sorted(cols)).get_indexer(tick)
    X = pd.DataFrame(out, index=panel.index)[ALL]
    fl = [c for c in ALL if c not in FINITE]
    X[fl] = X[fl].where(np.isfinite(X[fl]))
    return X


def sequences(wide, ext, panel, window, market_wide=None):
    if window > harness.WARMUP:
        raise ValueError(f"window {window} exceeds the warm-up {harness.WARMUP}")
    cols = wide["aclose"].columns
    o, h, l, c = wide["aopen"], wide["ahigh"], wide["alow"], wide["aclose"]
    r = harness.log_returns(wide)
    rm = r if market_wide is None else harness.log_returns(market_wide).reindex(c.index)
    m = rm.mean(axis=1)
    d = {
        "lrv1": l5(r**2),
        "lpk1": l5(pk(h, l)),
        "lgap1": l5(np.log(o / c.shift(1)) ** 2),
        "r1": r,
        "mkt_lrv1": l5(m**2),
        "lvix": np.log(ext["vix_close"]),
        "spx_lrv1": l5(np.log(ext["spx_close"]).diff() ** 2)
    }
    rows = panel["pos"].to_numpy()[:, None] + np.arange(1 - window, 1)
    cp = cols.get_indexer(panel.index.get_level_values("ticker"))[:, None]
    out = np.empty((len(panel), window, len(SEQ)), dtype=np.float32)
    for j, k in enumerate(SEQ):
        v = d[k].to_numpy(float)
        out[:, :, j] = v[rows, cp] if v.ndim == 2 else v[rows]
    out[~np.isfinite(out)] = np.nan
    return out


def static_cols(X, static):
    return list(X.columns) if static == "all" else static


def need(X, names, model):
    miss = [n for n in names if n not in X.columns]
    if miss:
        raise ValueError(f"{model} needs columns {miss}")


def dummies(ids, cats):
    return (np.asarray(ids)[:, None] == cats).astype(float)


def har_design(X, cats, cols):
    return np.column_stack([dummies(X["ticker_id"], cats), X[cols].to_numpy(float)])


def cat_index(X):
    return [list(X.columns).index("ticker_id")] if "ticker_id" in X.columns else None


def design(X_tr, X_va, fit):
    cols = [c for c in X_tr.columns if c != "ticker_id"]
    a = X_tr[cols].to_numpy(float)
    b = X_va[cols].to_numpy(float)
    mu = a[fit].mean(axis=0)
    sd = a[fit].std(axis=0)
    sd[sd == 0] = 1.0
    a = (a - mu) / sd
    b = (b - mu) / sd
    if "ticker_id" in X_tr.columns:
        cats = np.unique(X_tr["ticker_id"])
        a = np.column_stack([a, dummies(X_tr["ticker_id"], cats)])
        b = np.column_stack([b, dummies(X_va["ticker_id"], cats)])
    return a, b


def fit_lgb(X_tr, y, rv, fit, tail, X_va, cfg, seed, init):
    params = cfg["params"] | {"seed": seed}
    if cfg["loss"] == "gamma":
        params |= {"objective": "gamma", "metric": "gamma"}
    f, it, ft = harness.lgb_predict(X_tr.to_numpy(float), y, rv, fit, tail, X_va.to_numpy(float), params, cfg["rounds"], cfg["early_stop"], cat_index(X_tr), init=init)
    return f, ft, {"best_iter": int(it)}


def fit_ridge(X_tr, y, rv, fit, tail, X_va, cfg):
    a, b = design(X_tr, X_va, fit)
    models = [Ridge(alpha=al).fit(a[fit], y[fit]) for al in cfg["ridge_alphas"]]
    errs = [np.mean((m.predict(a[tail]) - y[tail]) ** 2) for m in models]
    k = int(np.argmin(errs))
    c = harness.calibrate(rv[fit], np.exp(models[k].predict(a[fit])))
    return c * np.exp(models[k].predict(b)), c * np.exp(models[k].predict(a[tail])), {"alpha": cfg["ridge_alphas"][k]}


def fit_har_vix(X_tr, y, rv, tail, X_va):
    cols = ["lrv1", "lrv5", "lrv22", "lvix"]
    need(X_tr, ["ticker_id"] + cols, "har_vix")
    cats = np.unique(X_tr["ticker_id"])
    a = har_design(X_tr, cats, cols)
    b = np.linalg.lstsq(a, y, rcond=None)[0]
    c = harness.calibrate(rv, np.exp(a @ b))
    return c * np.exp(har_design(X_va, cats, cols) @ b), c * np.exp(a[tail] @ b), {}


def fit_resid(X_tr, y, rv, fit, tail, X_va, cfg, seed):
    cols = ["lrv1", "lrv5", "lrv22"]
    need(X_tr, ["ticker_id"] + cols, "resid_lgb")
    cats = np.unique(X_tr["ticker_id"])
    a = har_design(X_tr, cats, cols)
    b = np.linalg.lstsq(a[fit], y[fit], rcond=None)[0]
    h = a @ b
    x = X_tr.to_numpy(float)
    cat = cat_index(X_tr) or "auto"
    dfit = lgb.Dataset(x[fit], (y - h)[fit], categorical_feature=cat)
    dtail = lgb.Dataset(x[tail], (y - h)[tail], reference=dfit, categorical_feature=cat)
    params = cfg["params"] | {"seed": seed, "objective": "regression"}
    bst = lgb.train(params, dfit, num_boost_round=cfg["rounds"], valid_sets=[dtail], callbacks=[lgb.early_stopping(cfg["early_stop"], verbose=False)])
    it = bst.best_iteration
    c = harness.calibrate(rv[fit], np.exp(h[fit] + bst.predict(x[fit], num_iteration=it)))
    pred = har_design(X_va, cats, cols) @ b + bst.predict(X_va.to_numpy(float), num_iteration=it)
    return c * np.exp(pred), c * np.exp(h[tail] + bst.predict(x[tail], num_iteration=it)), {"best_iter": int(it)}


def loss_fn(out, yc, rv, mu, loss):
    if loss == "gamma":
        lf = out + mu
        return ((rv + harness.EPS) * torch.exp(-lf) + lf).mean()
    return ((out - yc) ** 2).mean()


def train_net(a, y, rv, fit, tail, b, m, loss, seed):
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = y[fit].mean()
    xa = torch.tensor(a, dtype=torch.float32)
    ya = torch.tensor(y - mu, dtype=torch.float32)
    ra = torch.tensor(rv, dtype=torch.float32)
    xf, yf, rf, xt, yt, rt = xa[fit], ya[fit], ra[fit], xa[tail], ya[tail], ra[tail]
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], m["hidden"]), torch.nn.ReLU(), torch.nn.Linear(m["hidden"], m["hidden"]), torch.nn.ReLU(), torch.nn.Linear(m["hidden"], 1))
    opt = torch.optim.Adam(net.parameters(), lr=m["lr"])
    gen = torch.Generator().manual_seed(seed)
    best, wait, epoch, state = np.inf, 0, 0, None
    for e in range(m["epochs"]):
        perm = torch.randperm(len(xf), generator=gen)
        for i in range(0, len(xf), m["batch"]):
            j = perm[i:i + m["batch"]]
            opt.zero_grad()
            loss_fn(net(xf[j]).squeeze(1), yf[j], rf[j], mu, loss).backward()
            opt.step()
        with torch.no_grad():
            v = float(loss_fn(net(xt).squeeze(1), yt, rt, mu, loss))
        if v < best:
            best, wait, epoch, state = v, 0, e + 1, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= m["patience"]:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        pf = net(xf).squeeze(1).numpy().astype(float) + mu
        pt = net(xt).squeeze(1).numpy().astype(float) + mu
        pv = net(torch.tensor(b, dtype=torch.float32)).squeeze(1).numpy().astype(float) + mu
    return pf, pt, pv, epoch


def finish(pf, pt, pv, rv, fit, loss):
    if loss == "gamma":
        return np.exp(pv), np.exp(pt)
    c = harness.calibrate(rv[fit], np.exp(pf))
    return c * np.exp(pv), c * np.exp(pt)


def fit_mlp(X_tr, y, rv, fit, tail, X_va, cfg, seed):
    a, b = design(X_tr, X_va, fit)
    pf, pt, pv, epoch = train_net(a, y, rv, fit, tail, b, cfg["mlp"], cfg["loss"], seed)
    f, ft = finish(pf, pt, pv, rv, fit, cfg["loss"])
    return f, ft, {"epochs": epoch, "loss": cfg["loss"]}


def fit_emb(S_tr, X_tr, y, rv, fit, tail, S_va, X_va, cfg, seed):
    e = cfg["emb"]
    st = static_cols(X_tr, e["static"])
    need(X_tr, st, "emb")
    need(X_va, st, "emb")
    ea = S_tr.to_numpy(np.float32)
    eb = S_va.to_numpy(np.float32)
    mu = np.nanmean(ea[fit], axis=0, dtype=np.float64).astype(np.float32)
    sd = np.nanstd(ea[fit], axis=0, dtype=np.float64).astype(np.float32)
    sd[sd == 0] = 1.0
    sa, sb = design(X_tr[st], X_va[st], fit)
    a = np.column_stack([np.nan_to_num((ea - mu) / sd), sa])
    b = np.column_stack([np.nan_to_num((eb - mu) / sd), sb])
    pf, pt, pv, epoch = train_net(a, y, rv, fit, tail, b, e, cfg["loss"], seed)
    f, ft = finish(pf, pt, pv, rv, fit, cfg["loss"])
    return f, ft, {"epochs": epoch, "loss": cfg["loss"], "dim": ea.shape[1]}


class GRUNet(torch.nn.Module):
    def __init__(self, n_in, n_static, hidden):
        super().__init__()
        self.gru = torch.nn.GRU(n_in, hidden, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Linear(hidden + n_static, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))

    def forward(self, s, x):
        o, _ = self.gru(s)
        return self.head(torch.cat([o[:, -1], x], dim=1)).squeeze(1)


def batched(net, s, x):
    with torch.no_grad():
        return torch.cat([net(s[i:i + 8192], x[i:i + 8192]) for i in range(0, len(s), 8192)])


def fit_gru(S_tr, X_tr, y, rv, fit, tail, S_va, X_va, cfg, seed):
    dev = os.environ.get("VOLRISK_DEVICE", "cpu")
    if dev == "cpu":
        torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = cfg["gru"]
    st = static_cols(X_tr, g["static"])
    need(X_tr, st, "gru")
    need(X_va, st, "gru")
    a, b = design(X_tr[st], X_va[st], fit)
    mu_s = np.nanmean(S_tr[fit], axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd_s = np.nanstd(S_tr[fit], axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd_s[sd_s == 0] = 1.0
    sa = np.nan_to_num((S_tr - mu_s) / sd_s)
    sv = np.nan_to_num((S_va - mu_s) / sd_s)
    mu = float(y[fit].mean())

    def put(v):
        return torch.tensor(v, dtype=torch.float32, device=dev)

    sf, xf, yf, rf = put(sa[fit]), put(a[fit]), put(y[fit] - mu), put(rv[fit])
    st, xt, yt, rt = put(sa[tail]), put(a[tail]), put(y[tail] - mu), put(rv[tail])
    net = GRUNet(len(SEQ), a.shape[1], g["hidden"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=g["lr"])
    gen = torch.Generator().manual_seed(seed)
    best, wait, epoch, state = np.inf, 0, 0, None
    for e in range(g["epochs"]):
        perm = torch.randperm(len(sf), generator=gen).to(dev)
        for i in range(0, len(sf), g["batch"]):
            j = perm[i:i + g["batch"]]
            opt.zero_grad()
            loss_fn(net(sf[j], xf[j]), yf[j], rf[j], mu, cfg["loss"]).backward()
            opt.step()
        v = float(loss_fn(batched(net, st, xt), yt, rt, mu, cfg["loss"]))
        if v < best:
            best, wait, epoch, state = v, 0, e + 1, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= g["patience"]:
                break
    net.load_state_dict(state)
    pt = batched(net, st, xt).cpu().numpy().astype(float) + mu
    pv = batched(net, put(sv), put(b)).cpu().numpy().astype(float) + mu
    info = {"epochs": epoch, "device": dev, "loss": cfg["loss"]}
    if cfg["loss"] == "gamma":
        return np.exp(pv), np.exp(pt), info
    pf = batched(net, sf, xf).cpu().numpy().astype(float) + mu
    c = harness.calibrate(rv[fit], np.exp(pf))
    return c * np.exp(pv), c * np.exp(pt), info


def tsfm_cols(S):
    return [(float(m[1]), int(m[2]), c) for c in S.columns if (m := re.fullmatch(r"q([0-9.]+)_h([0-9]+)", c))]


def tsfm_raw(S, agg):
    cols = tsfm_cols(S)
    total = 0.0
    for h in range(1, 6):
        names = [c for q, k, c in cols if k == h and (agg == "mean" or q == 0.5)]
        if not names:
            raise ValueError(f"tsfm has no columns for step {h}")
        total = total + np.exp(S[names].to_numpy(float)).mean(axis=1)
    if not np.isfinite(total).all():
        raise ValueError(f"{int((~np.isfinite(total)).sum())} non-finite tsfm forecasts")
    return np.maximum(total / harness.H, harness.EPS)


def tsfm_features(S, prefix):
    cols = tsfm_cols(S)
    lo = {k: c for q, k, c in cols if q == 0.1}
    hi = {k: c for q, k, c in cols if q == 0.9}
    if any(h not in lo or h not in hi for h in range(1, 6)):
        raise ValueError("tsfm has no q0.1 or q0.9 column for some step")
    spread = np.mean([S[hi[h]].to_numpy(float) - S[lo[h]].to_numpy(float) for h in range(1, 6)], axis=0)
    out = {"med": np.log(tsfm_raw(S, "median")), "mean": np.log(tsfm_raw(S, "mean")), "spread": spread}
    return pd.DataFrame({prefix + k: v for k, v in out.items()}, index=S.index)


def fit_tsfm(S_tr, y, rv, fit, tail, S_va, cfg):
    agg = cfg["tsfm"]["agg"]
    if agg not in ("mean", "median"):
        raise ValueError(f"unknown tsfm agg {agg}")
    raw_tr = tsfm_raw(S_tr, agg)
    raw_va = tsfm_raw(S_va, agg)
    c = harness.calibrate(rv[fit], raw_tr[fit])
    return c * raw_va, c * raw_tr[tail], {"c": float(c), "agg": agg, "cache": cfg["tsfm"]["cache"]}


def fit_predict(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed, base_va=None, base_tr=None, S_tr=None, S_va=None, tk_tr=None, tk_va=None):
    fit, tail = harness.inner_split(dates_tr, pd.DatetimeIndex(dates_tr).unique().sort_values())
    y = np.asarray(y_tr, dtype=float)
    rv = np.asarray(rv_tr, dtype=float)
    model = cfg["model"]
    init = None
    if cfg["base"]:
        if model != "lgb" or cfg["loss"] != "gamma":
            raise ValueError("base needs model lgb and loss gamma")
        if base_tr is None or base_va is None:
            raise ValueError("base needs base_tr and base_va")
        if cfg["base"] not in base_tr.columns or cfg["base"] not in base_va.columns:
            raise KeyError(f"base {cfg['base']} is not in the bases cache, rerun the bases subcommand")
        btr = base_tr[cfg["base"]].to_numpy(float)
        bva = base_va[cfg["base"]].to_numpy(float)
        init = (btr[fit], btr[tail], bva)
        if cfg["base_feature"]:
            X_tr = X_tr.assign(lbase=np.log(btr))
            X_va = X_va.assign(lbase=np.log(bva))
    cal = cfg["cal"]
    if cal:
        if cal not in ("uniform", "ticker"):
            raise ValueError(f"unknown cal {cal}")
        if model != "lgb":
            raise ValueError("cal supports model lgb only")
        if cal == "ticker" and (tk_tr is None or tk_va is None):
            raise ValueError("cal ticker needs tk_tr and tk_va")
    if model == "lgb":
        X_v = X_va
        if cal:
            X_v = pd.concat([X_va, X_tr[fit]])
            if init:
                init = (init[0], init[1], np.concatenate([init[2], btr[fit]]))
        f, ft, info = fit_lgb(X_tr, y, rv, fit, tail, X_v, cfg, seed, init)
        if cal:
            f, f_fit = f[:len(X_va)], f[len(X_va):]
    elif model == "ridge":
        f, ft, info = fit_ridge(X_tr, y, rv, fit, tail, X_va, cfg)
    elif model == "har_vix":
        f, ft, info = fit_har_vix(X_tr, y, rv, tail, X_va)
    elif model == "resid_lgb":
        f, ft, info = fit_resid(X_tr, y, rv, fit, tail, X_va, cfg, seed)
    elif model == "mlp":
        f, ft, info = fit_mlp(X_tr, y, rv, fit, tail, X_va, cfg, seed)
    elif model == "gru":
        if S_tr is None or S_va is None:
            raise ValueError("gru needs S_tr and S_va")
        f, ft, info = fit_gru(S_tr, X_tr, y, rv, fit, tail, S_va, X_va, cfg, seed)
    elif model == "tsfm":
        if S_tr is None or S_va is None:
            raise ValueError("tsfm needs S_tr and S_va")
        f, ft, info = fit_tsfm(S_tr, y, rv, fit, tail, S_va, cfg)
    elif model == "emb":
        if S_tr is None or S_va is None:
            raise ValueError("emb needs S_tr and S_va")
        f, ft, info = fit_emb(S_tr, X_tr, y, rv, fit, tail, S_va, X_va, cfg, seed)
    else:
        raise ValueError(f"unknown model {model}")
    if cfg["base"]:
        info["base"] = cfg["base"]
    if cal:
        c = harness.calibrate(rv[fit], f_fit)
        cv, ct = c, c
        if cal == "ticker":
            t_fit = np.asarray(tk_tr)[fit]
            cs = {t: harness.calibrate(rv[fit][t_fit == t], f_fit[t_fit == t]) for t in np.unique(t_fit)}
            cv = np.array([cs.get(t, c) for t in np.asarray(tk_va)])
            ct = np.array([cs.get(t, c) for t in np.asarray(tk_tr)[tail]])
        f, ft = cv * f, ct * ft
        info |= {"cal": cal, "c": c}
    if cfg["avg_with"]:
        f = np.mean([f] + [base_va[n].to_numpy(float) for n in cfg["avg_with"]], axis=0)
        if cfg["blend_with"]:
            ft = np.mean([ft] + [base_tr[n].to_numpy(float)[tail] for n in cfg["avg_with"]], axis=0)
    if cfg["blend_with"]:
        if base_tr is None or base_va is None:
            raise ValueError("blend_with needs base_tr and base_va")
        bt = np.log(base_tr[cfg["blend_with"]].to_numpy(float)[tail])
        losses = [harness.qlike(rv[tail], np.exp(w * np.log(ft) + (1 - w) * bt)) for w in cfg["blend_grid"]]
        w = cfg["blend_grid"][int(np.argmin(losses))]
        f = np.exp(w * np.log(f) + (1 - w) * np.log(base_va[cfg["blend_with"]].to_numpy(float)))
        info["w"] = w
    return f, info
