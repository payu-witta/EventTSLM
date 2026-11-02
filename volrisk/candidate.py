import lightgbm as lgb
import numpy as np
import pandas as pd
from volrisk import harness

CONFIG = {
    "features": ["lrv1", "lrv5", "lrv22", "lrv66", "lrv252", "labs5", "labs22", "lpk1", "lpk5", "lpk22", "lgk5", "lgk22", "lrs5", "lrs22", "lgap5", "lgap22", "gap_share22", "r1", "r5", "r22", "lvol1_22", "lvol5_22", "mkt_r1", "mkt_lrv5", "mkt_lrv22", "disp1", "disp5", "beta252", "lidio252", "lvix", "dlvix5", "vrp22", "spx_lrv5", "spx_lrv22", "spx_lpk5", "dow", "month", "span_days", "since_er"],
    "params": {"objective": "regression", "num_leaves": 31, "learning_rate": 0.03, "min_data_in_leaf": 500, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "num_threads": 8, "verbose": -1},
    "rounds": 3000,
    "early_stop": 200
}

best_iters = []


def avg(x, w):
    return x.rolling(w).mean()


def l5(x):
    return np.log(5 * x + harness.EPS)


def pk(h, l):
    return np.log(h / l) ** 2 / (4 * np.log(2))


def gk(h, l, o, c):
    return 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2


def rs(h, l, o, c):
    return np.log(h / o) * np.log(h / c) + np.log(l / o) * np.log(l / c)


def since_er(idx, cols, events_path):
    ev = pd.read_parquet(events_path, columns=["ticker", "accepted_et", "items"])
    is_er = ev["items"].fillna("").str.split(",").map(lambda s: "2.02" in [x.strip() for x in s])
    ev = ev[is_er & ev["accepted_et"].notna()]
    day = pd.DatetimeIndex(pd.to_datetime(ev["accepted_et"])).normalize().as_unit("ns")
    q = idx.searchsorted(day)
    c = cols.get_indexer(ev["ticker"])
    ok = (c >= 0) & (q < len(idx))
    last = np.full((len(idx), len(cols)), np.nan)
    last[q[ok], c[ok]] = q[ok]
    last = pd.DataFrame(last, index=idx, columns=cols).ffill()
    return last.rsub(np.arange(len(idx)), axis=0).fillna(130).clip(upper=130)


def features(wide, ext, panel, events_path="data/events/events.parquet"):
    idx = wide["aclose"].index
    cols = wide["aclose"].columns
    o, h, l, c = wide["aopen"], wide["ahigh"], wide["alow"], wide["aclose"]
    r = harness.log_returns(wide)
    r2 = r**2
    g2 = np.log(o / c.shift(1)) ** 2
    vol = wide["volume"]
    m = r.mean(axis=1)
    vm = m.rolling(252).var()
    beta = r.rolling(252).cov(m).div(vm, axis=0)
    idio = r.rolling(252).var() - beta.pow(2).mul(vm, axis=0)
    p = pk(h, l)
    g = gk(h, l, o, c)
    q = rs(h, l, o, c)
    lrv22 = l5(avg(r2, 22))
    lvix = np.log(ext["vix_close"])
    sr = np.log(ext["spx_close"]).diff()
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
        "gap_share22": avg(g2, 22) / (avg(r2, 22) + harness.EPS / 5),
        "r1": r,
        "r5": r.rolling(5).sum(),
        "r22": r.rolling(22).sum(),
        "lvol1_22": np.log(vol / avg(vol, 22)),
        "lvol5_22": np.log(avg(vol, 5) / avg(vol, 22)),
        "mkt_r1": m,
        "mkt_lrv5": l5(avg(m**2, 5)),
        "mkt_lrv22": l5(avg(m**2, 22)),
        "disp1": r.std(axis=1),
        "disp5": avg(r.std(axis=1), 5),
        "beta252": beta,
        "lidio252": l5(idio),
        "lvix": lvix,
        "dlvix5": lvix - lvix.shift(5),
        "vrp22": lrv22.rsub(np.log((ext["vix_close"] / 100) ** 2 * 5 / 252 + harness.EPS), axis=0),
        "spx_lrv5": l5(avg(sr**2, 5)),
        "spx_lrv22": l5(avg(sr**2, 22)),
        "spx_lpk5": l5(avg(pk(ext["spx_high"], ext["spx_low"]), 5)),
        "since_er": since_er(idx, cols, events_path)
    }
    rp = panel["pos"].to_numpy()
    cp = cols.get_indexer(panel.index.get_level_values("ticker"))
    out = {k: v.to_numpy()[rp, cp] if v.ndim == 2 else v.to_numpy()[rp] for k, v in d.items()}
    dates = panel.index.get_level_values("date")
    out["dow"] = dates.dayofweek.to_numpy()
    out["month"] = dates.month.to_numpy()
    out["span_days"] = (idx[rp + 5] - idx[rp + 1]).days.to_numpy() + 1
    return pd.DataFrame(out, index=panel.index)[CONFIG["features"]]


def fit_predict(X_tr, y_tr, rv_tr, dates_tr, X_va, cfg, seed):
    fit, tail = harness.inner_split(dates_tr, pd.DatetimeIndex(dates_tr).unique().sort_values())
    X_tr = np.asarray(X_tr, dtype=float)
    y_tr = np.asarray(y_tr, dtype=float)
    rv_tr = np.asarray(rv_tr, dtype=float)
    dfit = lgb.Dataset(X_tr[fit], y_tr[fit])
    dtail = lgb.Dataset(X_tr[tail], y_tr[tail], reference=dfit)
    bst = lgb.train(cfg["params"] | {"seed": seed}, dfit, num_boost_round=cfg["rounds"], valid_sets=[dtail], callbacks=[lgb.early_stopping(cfg["early_stop"], verbose=False)])
    best_iters.append(bst.best_iteration)
    c = harness.calibrate(rv_tr[tail], np.exp(bst.predict(X_tr[tail], num_iteration=bst.best_iteration)))
    return c * np.exp(bst.predict(np.asarray(X_va, dtype=float), num_iteration=bst.best_iteration))
