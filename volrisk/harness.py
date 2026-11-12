import os
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import statsmodels.api as sm
from arch import arch_model
from scipy.stats import norm
from pipeline.data import sessions

H = int(os.environ.get("VOLRISK_H", "5"))
HSUF = "" if H == 5 else f"_h{H}"
EPS = 1e-6 * H / 5
WARMUP = 252
DEV_END = "2022-01-03"
FOLD_YEARS = [2017, 2018, 2019, 2020, 2021]
LAMBDA = 0.94
FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]
COLS = ["rv5", "rv22", "ewma", "har_ticker", "har_pooled", "garch", "lgb_har"]
HAR = ["lrv1", "lrv5", "lrv22"]
CAL_BUCKETS = [(0, 5), (6, 21), (22, 42), (43, 63)]
CAL_COLS = ["lrv1", "lrv5", "lrv22", "lvix", "er5_est"]
RANGE = ["lpk1", "lpk5", "lpk22"]

garch_bad = []


def load_wide(path="data/prices/raw.parquet"):
    df = pd.read_parquet(path)
    df["date"] = df["date"].astype("datetime64[ns]")
    idx = sessions(df["date"].min(), df["date"].max())
    wide = {}
    for k in FIELDS:
        w = df.pivot(index="date", columns="ticker", values=k).reindex(idx).astype("float64")
        w.columns.name = "ticker"
        if w.isna().any().any():
            raise ValueError(f"missing cells in {k}")
        wide[k] = w
    f = wide["adj_close"] / wide["close"]
    for k in ["open", "high", "low"]:
        wide["a" + k] = wide[k] * f
    wide["aclose"] = wide["adj_close"]
    return wide


def load_external(path="data/prices/external", index=None):
    p = Path(path)
    if not p.is_dir():
        return None
    parts = []
    for name, pre in [("vix", "vix_"), ("gspc", "spx_")]:
        df = pd.read_parquet(p / f"{name}.parquet")
        df["date"] = df["date"].astype("datetime64[ns]")
        parts.append(df.set_index("date")[["open", "high", "low", "close"]].add_prefix(pre))
    ext = pd.concat(parts, axis=1)
    if index is None:
        index = sessions(ext.index.min(), ext.index.max())
    return ext.reindex(index).ffill(limit=3)


def log_returns(wide):
    return np.log(wide["aclose"] / wide["aclose"].shift(1))


def build_panel(wide):
    r = log_returns(wide)
    r2 = r**2
    idx = r.index
    n = len(idx)
    cols = {
        "r": r,
        "rv_fwd": r2.rolling(H).sum().shift(-H),
        "rv5": r2.rolling(5).sum() * (H / 5),
        "rv22_5": r2.rolling(22).sum() * (H / 22),
        "ewma5": H * r2.ewm(alpha=1 - LAMBDA, adjust=False).mean()
    }
    pos = np.arange(n)
    keep = (pos >= WARMUP) & (pos + H < n)
    tend = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    tend[: n - H] = idx.values[H:]
    mi = pd.MultiIndex.from_product([idx[keep], r.columns], names=["date", "ticker"])
    panel = pd.DataFrame({c: v.to_numpy()[keep].ravel() for c, v in cols.items()}, index=mi)
    panel["y"] = np.log(panel["rv_fwd"] + EPS)
    panel["lrv1"] = np.log(H * panel["r"] ** 2 + EPS)
    panel["lrv5"] = np.log(panel["rv5"] + EPS)
    panel["lrv22"] = np.log(panel["rv22_5"] + EPS)
    panel["tend"] = np.repeat(tend[keep], r.shape[1])
    panel["pos"] = np.repeat(pos[keep], r.shape[1])
    return panel


def dev_panel(panel):
    return panel[panel["tend"] < pd.Timestamp(DEV_END)]


def confirmation_enabled():
    return os.environ.get("VOLRISK_CONFIRMATION") == "1"


def confirmation_panel(panel):
    if not confirmation_enabled():
        raise RuntimeError("confirmation reads are locked")
    return panel[panel.index.get_level_values("date") >= pd.Timestamp(DEV_END)]


def load_holdout(path="data/prices/holdout/raw.parquet"):
    if not confirmation_enabled():
        raise RuntimeError("holdout reads are locked")
    return load_wide(path)


def load_fresh(path="data/prices/fresh/raw.parquet", log=None):
    if os.environ.get("VOLRISK_FRESH_CONFIRMATION") != "1":
        raise RuntimeError("fresh universe reads are locked")
    log = Path(log) if log else Path(__file__).resolve().parents[1] / "DONOTCOMMIT" / "fresh_reads.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()}\t{' '.join(sys.argv)}\t{path}\n")
    return load_wide(path)


def load_holdout_dev(path="data/prices/holdout/raw.parquet", index=None):
    if os.environ.get("VOLRISK_HOLDOUT_DEV") != "1":
        raise RuntimeError("holdout development reads are locked")
    wide = load_wide(path)
    if index is None:
        return wide
    if not index.isin(wide["close"].index).all():
        raise ValueError("index has dates missing from the holdout data")
    return {k: v.loc[index] for k, v in wide.items()}


def folds(panel, years=FOLD_YEARS):
    dates = panel.index.get_level_values("date")
    udates = dates.unique().sort_values()
    out = []
    for y in years:
        i = udates.searchsorted(pd.Timestamp(year=y, month=1, day=1))
        if i == len(udates):
            raise ValueError(f"no sessions in {y}")
        train = (panel["tend"] < udates[i]).to_numpy()
        val = np.asarray(dates.year == y)
        if not train.any() or not val.any():
            raise ValueError(f"empty fold {y}")
        out.append((y, train, val))
    return out


def inner_split(dates, sessions_idx):
    pos = sessions_idx.get_indexer(dates)
    tail = pos > pos.max() - WARMUP
    fit = pos + H < pos[tail].min()
    return fit, tail


def qlike_rows(rv, f):
    a = (np.asarray(rv) + EPS) / np.asarray(f)
    return a - np.log(a) - 1


def qlike(rv, f):
    return float(qlike_rows(rv, f).mean())


def log_mse(rv, f):
    return float(np.mean((np.log(np.asarray(rv) + EPS) - np.log(f)) ** 2))


def sqrt_mae(rv, f):
    return float(np.mean(np.abs(np.sqrt(rv) - np.sqrt(f))))


def date_spearman(dates, rv, f):
    d = pd.DataFrame({"d": np.asarray(dates), "a": np.asarray(rv), "b": np.asarray(f)})
    g = d.groupby("d")
    a = g["a"].rank()
    b = g["b"].rank()
    a = a - a.groupby(d["d"]).transform("mean")
    b = b - b.groupby(d["d"]).transform("mean")
    num = (a * b).groupby(d["d"]).sum()
    den = np.sqrt((a * a).groupby(d["d"]).sum() * (b * b).groupby(d["d"]).sum())
    return float((num / den).mean())


def daily_mean(dates, losses):
    s = pd.Series(np.asarray(losses), index=pd.DatetimeIndex(dates, name="date"))
    return s.groupby(level=0).mean()


def calibrate(rv, g):
    return float(np.mean((np.asarray(rv) + EPS) / np.asarray(g)))


def bl_rv5(panel, val):
    return panel["rv5"].to_numpy()[val]


def bl_rv22(panel, val):
    return panel["rv22_5"].to_numpy()[val]


def bl_ewma(panel, val):
    return panel["ewma5"].to_numpy()[val]


def bl_har_ticker(panel, train, val):
    x = np.column_stack([np.ones(len(panel)), panel[HAR].to_numpy()])
    y = panel["y"].to_numpy()
    rv = panel["rv_fwd"].to_numpy()
    tk = panel.index.get_level_values("ticker")
    f = np.full(len(panel), np.nan)
    for t in tk.unique():
        m = np.asarray(tk == t)
        tr = m & train
        b = np.linalg.lstsq(x[tr], y[tr], rcond=None)[0]
        c = calibrate(rv[tr], np.exp(x[tr] @ b))
        f[m & val] = c * np.exp(x[m & val] @ b)
    return f[val]


def har_pooled_fit(panel, train):
    dummies = pd.get_dummies(panel.index.get_level_values("ticker")).to_numpy(float)
    x = np.column_stack([dummies, panel[HAR].to_numpy()])
    b = np.linalg.lstsq(x[train], panel["y"].to_numpy()[train], rcond=None)[0]
    c = calibrate(panel["rv_fwd"].to_numpy()[train], np.exp(x[train] @ b))
    return x, b, c


def bl_har_pooled(panel, train, val):
    x, b, c = har_pooled_fit(panel, train)
    return c * np.exp(x[val] @ b)


def fe_design(panel, X, cols):
    tk = pd.get_dummies(panel.index.get_level_values("ticker")).to_numpy(float)
    return np.column_stack([tk, X[cols].to_numpy(float)])


def cal_design(panel, X):
    s = X["since_er"].to_numpy(float)
    b = np.column_stack([(s >= lo) & (s <= hi) for lo, hi in CAL_BUCKETS]).astype(float)
    return np.column_stack([fe_design(panel, X, CAL_COLS), b])


def har_cal_fit(panel, X, train):
    x = cal_design(panel, X)
    b = np.linalg.lstsq(x[train], panel["y"].to_numpy()[train], rcond=None)[0]
    c = calibrate(panel["rv_fwd"].to_numpy()[train], np.exp(x[train] @ b))
    return x, b, c


def bl_har_cal(panel, X, train, val):
    x, b, c = har_cal_fit(panel, X, train)
    return c * np.exp(x[val] @ b)


def har_range_fit(panel, X, train):
    x = fe_design(panel, X, RANGE)
    b = np.linalg.lstsq(x[train], panel["y"].to_numpy()[train], rcond=None)[0]
    c = calibrate(panel["rv_fwd"].to_numpy()[train], np.exp(x[train] @ b))
    return x, b, c


def bl_har_range(panel, X, train, val):
    x, b, c = har_range_fit(panel, X, train)
    return c * np.exp(x[val] @ b)


def garch_var(r, t, year, start):
    first = r.index[r.index.searchsorted(pd.Timestamp(year=year, month=1, day=1))]
    am = arch_model(r[t], mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(last_obs=first, disp="off", show_warning=False)
    if res.convergence_flag != 0:
        garch_bad.append((year, t))
    return res.forecast(horizon=H, start=start, reindex=False).variance.sum(axis=1) / 1e4


def bl_garch(wide, panel, train, val):
    r = 100 * log_returns(wide).iloc[1:]
    dates = panel.index.get_level_values("date")[val]
    tk = panel.index.get_level_values("ticker")[val]
    f = np.full(len(dates), np.nan)
    for t in tk.unique():
        m = np.asarray(tk == t)
        f[m] = garch_var(r, t, dates[0].year, dates[m][0]).reindex(dates[m]).to_numpy()
    return f


def bases(wide, panel, train, val, X=None):
    r = 100 * log_returns(wide).iloc[1:]
    dates = panel.index.get_level_values("date")
    tk = panel.index.get_level_values("ticker")
    year = dates[val][0].year
    g = np.full(len(panel), np.nan)
    for t in tk.unique():
        m = np.asarray(tk == t)
        use = m & (train | val)
        g[use] = garch_var(r, t, year, dates[m & train][0]).reindex(dates[use]).to_numpy()
    x, b, c = har_pooled_fit(panel, train)
    allb = pd.DataFrame({"garch": g, "ewma": panel["ewma5"].to_numpy(), "har_pooled": c * np.exp(x @ b)}, index=panel.index)
    if X is not None:
        xc, bc, cc = har_cal_fit(panel, X, train)
        allb["har_cal"] = cc * np.exp(xc @ bc)
    return allb[train], allb[val]


def lgb_predict(x, y, rv, fit, tail, x_va, params, rounds, es, categorical=None, init=None):
    cat = categorical or "auto"
    gamma = params["objective"] == "gamma"
    if init is not None and not gamma:
        raise ValueError("init needs the gamma objective")
    lab = rv + EPS if gamma else y
    sf, st = (None, None) if init is None else (np.log(init[0]), np.log(init[1]))
    dfit = lgb.Dataset(x[fit], lab[fit], init_score=sf, categorical_feature=cat)
    dtail = lgb.Dataset(x[tail], lab[tail], init_score=st, reference=dfit, categorical_feature=cat)
    bst = lgb.train(params, dfit, num_boost_round=rounds, valid_sets=[dtail], callbacks=[lgb.early_stopping(es, verbose=False)])
    it = bst.best_iteration
    if init is not None:
        return init[2] * np.exp(bst.predict(x_va, raw_score=True, num_iteration=it)), it, init[1] * np.exp(bst.predict(x[tail], raw_score=True, num_iteration=it))
    if gamma:
        return bst.predict(x_va, num_iteration=it), it, bst.predict(x[tail], num_iteration=it)
    c = calibrate(rv[fit], np.exp(bst.predict(x[fit], num_iteration=it)))
    return c * np.exp(bst.predict(x_va, num_iteration=it)), it, c * np.exp(bst.predict(x[tail], num_iteration=it))


def bl_lgb_har(panel, train, val, seed=0, rounds=2000):
    dates = panel.index.get_level_values("date")
    fit, tail = inner_split(dates[train], dates.unique().sort_values())
    x = panel[HAR].to_numpy()
    params = {"objective": "regression", "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 200, "lambda_l2": 1.0, "feature_fraction": 1.0, "num_threads": 8, "seed": seed, "verbose": -1}
    return lgb_predict(x[train], panel["y"].to_numpy()[train], panel["rv_fwd"].to_numpy()[train], fit, tail, x[val], params, rounds, 100)[0]


def run_baselines(wide, panel, train, val, X=None):
    out = [bl_rv5(panel, val), bl_rv22(panel, val), bl_ewma(panel, val), bl_har_ticker(panel, train, val), bl_har_pooled(panel, train, val), bl_garch(wide, panel, train, val), bl_lgb_har(panel, train, val)]
    cols = COLS
    if X is not None:
        out += [bl_har_cal(panel, X, train, val), bl_har_range(panel, X, train, val)]
        cols = COLS + ["har_cal", "har_range"]
    return pd.DataFrame(dict(zip(cols, out)), index=panel.index[val])


def block_bootstrap(delta, block=2 * H, n=2000, seed=0):
    d = np.asarray(delta, dtype=float)
    starts = np.arange(0, len(d), block)
    sums = np.add.reduceat(d, starts)
    lens = np.diff(np.append(starts, len(d)))
    idx = np.random.default_rng(seed).integers(0, len(starts), size=(n, len(starts)))
    means = sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def dm_test(delta, lags=max(10, H)):
    d = np.asarray(delta, dtype=float)
    res = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(res.tvalues[0])
    return t, float(2 * norm.sf(abs(t)))


def compare(dates, rv, f_model, f_ref):
    q = qlike(rv, f_model)
    q_ref = qlike(rv, f_ref)
    delta = (daily_mean(dates, qlike_rows(rv, f_model)) - daily_mean(dates, qlike_rows(rv, f_ref))).sort_index().to_numpy()
    lo, hi = block_bootstrap(delta)
    t, p = dm_test(delta)
    return {
        "qlike": q,
        "qlike_ref": q_ref,
        "rel_pct": 100 * (q - q_ref) / q_ref,
        "log_mse": log_mse(rv, f_model),
        "spearman": date_spearman(dates, rv, f_model),
        "sqrt_mae": sqrt_mae(rv, f_model),
        "lo": lo,
        "hi": hi,
        "lo_pct": 100 * lo / q_ref,
        "hi_pct": 100 * hi / q_ref,
        "dm_t": t,
        "dm_p": p
    }
