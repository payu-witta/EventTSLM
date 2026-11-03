import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.events import cal

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ["eps_diluted", "net_income", "revenue", "operating_income", "gross_profit", "assets", "equity", "shares_out", "shares_diluted", "dps", "debt"]
ITEM_ID = {k: i for i, k in enumerate(ITEMS)}
FIN_NAMES = ["ep", "sp", "bp", "sales_g", "earn_g", "oi_assets", "roe", "roa", "lev", "mom", "rev", "vol", "turn", "size", "dy"]
K = len(FIN_NAMES)
CLIP = 5.0
TS_COLS = ["origin_ts", "announce_ts", "lag_announce_ts", "lag_fin_ts"]
META_COLS = ["ticker", "period_end", "fy", "fp", "origin", "origin_ts", "announce_ts", "announce_source", "horizon_days", "sd_hist", "eps_consensus", "eps_actual", "close_origin", "n_known", "n_fin_quarters", "year", "qblock", "lag_announce_ts", "lag_fin_ts", "mean_known"]
FILES = {"consensus": "consensus.parquet", "fundamentals": "fundamentals.parquet", "filings": "filings.parquet", "prices": "prices/raw.parquet", "closes": "prices/closes.parquet"}

DAY = 86400 * 10**9
NAT = np.iinfo(np.int64).min
FAR = np.iinfo(np.int64).max
GRID = cal.closes
IDX = GRID.index
DAYS = IDX.to_numpy().astype("datetime64[D]").astype("int64")
CLOSE = GRID.dt.tz_convert(None).to_numpy().astype("datetime64[ns]").astype("int64")
EMPTY_PX = {k: np.full(len(DAYS), np.nan) for k in ["close", "mom", "rev", "vol", "vmean", "div12"]}


def load_tables(universe):
    d = ROOT / "data" / "surprise" / universe
    return {k: pd.read_parquet(d / f) for k, f in FILES.items()}


def days(s):
    return pd.to_datetime(pd.Series(s)).dt.as_unit("ns").to_numpy().astype("datetime64[D]").astype("int64")


def utc_ns(s):
    t = pd.to_datetime(pd.Series(s), utc=True).dt.tz_convert(None).dt.as_unit("ns")
    return t.to_numpy().astype("int64")


def stamp(x):
    return pd.Series(np.asarray(x, dtype="int64").astype("datetime64[ns]")).dt.tz_localize("UTC")


def lag(x, k, fill=np.nan):
    out = np.full(len(x), fill, dtype=x.dtype)
    out[k:] = x[:-k]
    return out


def price_arrays(raw, closes):
    adj = closes.copy()
    adj.index = pd.DatetimeIndex(adj.index).as_unit("ns")
    raw = raw.assign(date=pd.to_datetime(raw["date"]).dt.as_unit("ns"))
    out = {}
    for t, d in raw.groupby("ticker"):
        d = d.drop_duplicates("date").set_index("date")
        s = d["splits"].fillna(0)
        s = s[(s > 0) & (s != 1)]
        d = d.reindex(IDX)
        a = adj[t].reindex(IDX).to_numpy(float) if t in adj else np.full(len(IDX), np.nan)
        with np.errstate(all="ignore"):
            lr = np.log(a / lag(a, 1))
            out[t] = {
                "close": d["close"].to_numpy(float),
                "mom": lag(a, 21) / lag(a, 252) - 1,
                "rev": a / lag(a, 21) - 1,
                "vol": pd.Series(lr).rolling(60).std().to_numpy(),
                "vmean": d["volume"].astype(float).rolling(60).mean().to_numpy(),
                "div12": d["dividends"].fillna(0).astype(float).rolling(252).sum().to_numpy(),
                "sdays": s.index.to_numpy().astype("datetime64[D]").astype("int64"),
                "sfx": np.append(np.cumprod(s.to_numpy(float)[::-1])[::-1], 1.0)
            }
    return out


def split_factor(px, filed):
    return px["sfx"][px["sdays"].searchsorted(filed, "right")]


def fund_panels(df, px):
    df = df[df["item"].isin(ITEMS)]
    out = {}
    for t, d in df.groupby("ticker"):
        if d.duplicated(["period_end", "item"]).any():
            raise ValueError(f"duplicate (period_end, item) rows in fundamentals for {t}")
        pe = days(d["period_end"])
        av = utc_ns(d["available_ts"])
        av = np.where(av == NAT, FAR, av)
        up = np.unique(pe)
        q = up.searchsorted(pe)
        item = np.asarray(d["item"], dtype=str)
        sf = split_factor(px[t], days(d["filed"])) if t in px else np.ones(len(d))
        v = d["value"].to_numpy(float) * np.where(np.isin(item, ["shares_out", "shares_diluted"]), sf, np.where(item == "dps", 1 / sf, 1.0))
        k = np.array([ITEM_ID[i] for i in item])
        V = np.full((len(up), len(ITEMS)), np.nan)
        A = np.full((len(up), len(ITEMS)), FAR, dtype=np.int64)
        V[q, k] = v
        A[q, k] = av
        out[t] = {"pe": up, "V": V, "A": A, "p5": np.minimum(DAYS.searchsorted(up, "right") + 4, len(DAYS) - 1)}
    return out


def trail(x, c):
    ok = c & lag(c, 1, False) & lag(c, 2, False)
    return np.where(ok, x + lag(x, 1) + lag(x, 2) + lag(x, 3), np.nan)


def back4(x, c):
    ok = c & lag(c, 1, False) & lag(c, 2, False) & lag(c, 3, False)
    return np.where(ok, lag(x, 4), np.nan)


def features(V, pe, p, px):
    ni, rv, oi, eq, at, so, sd, db = (V[:, ITEM_ID[k]] for k in ["net_income", "revenue", "operating_income", "equity", "assets", "shares_out", "shares_diluted", "debt"])
    g = np.diff(pe)
    c = np.r_[False, (g >= 70) & (g <= 110)]
    cp = px["close"][p]
    sh = np.where(np.isfinite(so), so, sd)
    mc = cp * sh
    ni4 = trail(ni, c)
    with np.errstate(all="ignore"):
        lev = np.where(np.isfinite(db), db / (db + mc), (at - eq) / at)
        cols = [ni4 / mc, trail(rv, c) / mc, eq / mc, rv / back4(rv, c) - 1, (ni - back4(ni, c)) / back4(at, c), trail(oi, c) / at, ni4 / eq, ni4 / at, lev, px["mom"][p], px["rev"][p], px["vol"][p], px["vmean"][p] / sh, np.log(mc), px["div12"][p] / cp]
    f = np.column_stack(cols)
    f[~np.isfinite(f)] = np.nan
    return f


def fin_block(P, px, o_ns, oi):
    out = np.full((8, K), np.nan)
    if P is None:
        return out, 0, NAT
    vis = P["A"] <= o_ns
    keep = np.flatnonzero(vis.any(1))[-12:]
    n = len(keep)
    if n == 0:
        return out, 0, NAT
    V = np.full((12, len(ITEMS)), np.nan)
    V[12 - n:] = np.where(vis[keep], P["V"][keep], np.nan)
    pe = np.full(12, -10**9)
    pe[12 - n:] = P["pe"][keep]
    p = np.zeros(12, dtype=int)
    p[12 - n:] = np.minimum(P["p5"][keep], oi)
    f = features(V, pe, p, px or EMPTY_PX)
    f[:12 - n] = np.nan
    return f[4:], min(n, 8), P["A"][keep][vis[keep]].max()


def prep_cons(df, excl):
    nul = df["period_end"].isna()
    excl["no_period_end"] += int(nul.sum())
    df = df[~nul]
    df = df.assign(pe=days(df["period_end"]), ann=utc_ns(df["announce_ts"]), ad=days(df["announce_date"]))
    if df.duplicated(["ticker", "pe"]).any():
        raise ValueError("duplicate (ticker, period_end) rows in consensus")
    return df.sort_values(["ticker", "pe"]).reset_index(drop=True)


def one(r, k, P, px, rule):
    cp, ca, cs = k
    fpe = P["pe"] if P else np.array([], dtype=np.int64)
    j = fpe.searchsorted(r.pe) - 1
    if j < 0:
        return "no_prev_quarter"
    prev = fpe[j]
    if not 70 <= r.pe - prev <= 110:
        return "prev_gap"
    if rule == "paper":
        oi = DAYS.searchsorted(prev, "right") + 4
    else:
        m = cp == prev
        if not m.any():
            return "no_prev_consensus"
        oi = CLOSE.searchsorted(ca[m][0], "left")
    if oi >= len(DAYS):
        return "no_origin"
    o_ns = CLOSE[oi]
    if r.ann <= o_ns:
        raise ValueError(f"{r.ticker} {pd.Timestamp(int(r.pe) * DAY)}: announced at or before its own origin close")
    km = (ca <= o_ns) & (cp < r.pe)
    kn = cs[km]
    if len(kn) < 8:
        return "lt8_known"
    sd = max(kn.std(), 0.02)
    if abs(r.eps_consensus) < 0.10:
        return "consensus_small"
    close = px["close"][oi] if px else np.nan
    if not np.isfinite(close):
        return "no_close_origin"
    z = np.clip(kn / sd, -5, 5)
    fb, nq, lf = fin_block(P, px, o_ns, oi)
    meta = dict(ticker=r.ticker, period_end=r.pe, fy=r.fy, fp=r.fp, origin=DAYS[oi], origin_ts=o_ns, announce_ts=r.ann, announce_source=r.announce_source, horizon_days=r.ad - DAYS[oi], sd_hist=sd, eps_consensus=r.eps_consensus, eps_actual=r.eps_actual, close_origin=close, n_known=len(kn), n_fin_quarters=nq, lag_announce_ts=ca[km].max(), lag_fin_ts=lf, mean_known=z.mean())
    y = (np.clip(r.surprise_raw / sd, -5, 5), np.clip(100 * r.surprise_raw / close, -2, 2), r.surprise_raw)
    return meta, z[-8:], fb, y


def assert_causal(meta):
    o = meta["origin_ts"]
    if (meta["announce_ts"] <= o).any():
        raise ValueError("an example was announced at or before its origin")
    if (meta["lag_announce_ts"] > o).any():
        raise ValueError("a known announcement is newer than the origin")
    if (meta["lag_fin_ts"] > o).any():
        raise ValueError("a fundamentals row is newer than the origin")


def assemble(recs, excl):
    df = pd.DataFrame([r[0] for r in recs], columns=META_COLS)
    df = df.sort_values(["origin_ts", "ticker"], kind="stable")
    o = df.index.to_numpy()
    df = df.reset_index(drop=True)
    for c in TS_COLS:
        df[c] = stamp(df[c])
    for c in ["period_end", "origin"]:
        df[c] = pd.Series((df[c].to_numpy().astype("int64") * DAY).astype("datetime64[ns]"))
    df["year"] = df["period_end"].dt.year
    df["qblock"] = df["year"].astype(str) + "Q" + df["period_end"].dt.quarter.astype(str)
    assert_causal(df)
    y = np.array([r[3] for r in recs], dtype=np.float64).reshape(-1, 3)[o]
    blocks = {
        "ar": np.array([r[1] for r in recs], dtype=np.float32).reshape(-1, 8)[o],
        "fin": np.array([r[2] for r in recs], dtype=np.float32).reshape(-1, 8, K)[o],
        "y_sue": y[:, 0],
        "y_pct": y[:, 1],
        "y_raw": y[:, 2],
        "fin_names": list(FIN_NAMES)
    }
    df.attrs["exclusions"] = {"kept": len(df), "reasons": dict(excl)}
    return blocks, df


def build_examples(tables, origin_rule):
    if origin_rule not in ("paper", "post_release"):
        raise ValueError(f"unknown origin_rule {origin_rule}")
    excl = Counter()
    cons = prep_cons(tables["consensus"], excl)
    px = price_arrays(tables["prices"], tables["closes"])
    fund = fund_panels(tables["fundamentals"], px)
    recs = []
    for t, c in cons.groupby("ticker", sort=True):
        k = (c["pe"].to_numpy(), c["ann"].to_numpy(), c["surprise_raw"].to_numpy(float))
        for r in c.itertuples():
            res = one(r, k, fund.get(t), px.get(t), origin_rule)
            if isinstance(res, str):
                excl[res] += 1
            else:
                recs.append(res)
    return assemble(recs, excl)


def save_examples(blocks, meta, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "examples.npz", **{k: v for k, v in blocks.items() if k != "fin_names"}, fin_names=np.array(blocks["fin_names"]))
    meta.to_parquet(out / "examples.parquet", index=False)
    (out / "exclusions.json").write_text(json.dumps(meta.attrs.get("exclusions", {}), indent=2) + "\n")


def load_examples(out_dir):
    out = Path(out_dir)
    z = np.load(out / "examples.npz")
    blocks = {k: z[k] for k in ["ar", "fin", "y_sue", "y_pct", "y_raw"]}
    blocks["fin_names"] = [str(s) for s in z["fin_names"]]
    meta = pd.read_parquet(out / "examples.parquet")
    for c in ["period_end", "origin"] + TS_COLS:
        meta[c] = meta[c].dt.as_unit("ns")
    meta.attrs["exclusions"] = json.loads((out / "exclusions.json").read_text())
    return blocks, meta


def window(meta, a, b):
    pe = meta["period_end"]
    return np.flatnonzero(((pe >= pd.Timestamp(a)) & (pe <= pd.Timestamp(b))).to_numpy())


def purge(train, val, meta):
    if not len(val):
        return train
    cut = meta["origin_ts"].iloc[val].min()
    return train[(meta["announce_ts"].iloc[train] <= cut).to_numpy()]


def paper_split(meta):
    tr = window(meta, "2010-01-01", "2015-12-31")
    va = window(meta, "2016-01-01", "2016-12-31")
    te = window(meta, "2017-01-01", "2020-12-31")
    return {"train": purge(tr, va, meta), "val": purge(va, te, meta), "test": te}


def chrono_folds(meta):
    folds = []
    q = meta["period_end"].dt.to_period("Q")
    for p in pd.period_range("2016Q1", "2021Q4", freq="Q"):
        va = np.flatnonzero((q == p).to_numpy())
        tr = np.flatnonzero((meta["period_end"] < p.start_time).to_numpy())
        tr = purge(tr, va, meta)
        if len(tr) and len(va):
            folds.append((tr, va, str(p)))
    return folds


def chrono_test(meta, token):
    unlock = ROOT / "runs" / "surprise" / "UNLOCK"
    ok = unlock.exists() and token == hashlib.sha256(unlock.read_text(encoding="utf-8").strip().encode()).hexdigest()
    log = ROOT / "DONOTCOMMIT" / "test_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    f = sys._getframe(1)
    row = [datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), f"{f.f_code.co_filename}:{f.f_lineno}", "granted" if ok else "refused"]
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\t".join(row) + "\n")
    if not ok:
        raise PermissionError("the chrono test set is locked")
    return window(meta, "2022-01-01", "2026-06-30")


def metrics(y, pred):
    e = np.asarray(y, float) - np.asarray(pred, float)
    return {"mse": float(np.mean(e**2)), "mae": float(np.mean(np.abs(e)))}


def r2(mse_model, mse_ref):
    return 1 - mse_model / mse_ref


def by_year(years, loss):
    s = pd.Series(np.asarray(loss, float)).groupby(np.asarray(years)).agg(["mean", "size"])
    return {int(y): {"mean": float(r["mean"]), "n": int(r["size"])} for y, r in s.iterrows()}


def block_bootstrap(d, blocks, n=2000, seed=0):
    d = np.asarray(d, float)
    g = np.unique(np.asarray(blocks), return_inverse=True)[1]
    s = np.bincount(g, d)
    c = np.bincount(g)
    pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    lo, hi = np.percentile(s[pick].sum(1) / c[pick].sum(1), [2.5, 97.5])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def cluster_bootstrap(d, clusters, n=2000, seed=0):
    return block_bootstrap(d, clusters, n, seed)


def dm_hac(d, qblock):
    x = pd.Series(np.asarray(d, float)).groupby(np.asarray(qblock)).mean().sort_index().to_numpy()
    T = len(x)
    L = max(1, int(np.floor(4 * (T / 100) ** (2 / 9))))
    if not x.any():
        return {"t": 0.0, "p": 1.0, "lag": L, "T": T}
    fit = sm.OLS(x, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    return {"t": float(fit.tvalues[0]), "p": float(fit.pvalues[0]), "lag": L, "T": T}


def relative(mse_cand, mse_ref, d, qblock, tickers):
    z = 100 * np.asarray(d, float) / mse_ref
    return {"pct": 100 * (mse_cand - mse_ref) / mse_ref, "block": block_bootstrap(z, qblock), "cluster": cluster_bootstrap(z, tickers)}


def score(y, pred, ref):
    m = metrics(y, pred)
    mz = float(np.mean(y**2))
    mm = float(np.mean((y - ref) ** 2))
    return {"n": len(y), **m, "mse_zero": mz, "mse_mean": mm, "r2_zero": r2(m["mse"], mz), "r2_mean": r2(m["mse"], mm)}


def select_and_score(fit_fn, blocks, meta, folds, target="y_sue", seed=0):
    per, ys, ps, rs, ix, yr = {}, [], [], [], [], []
    for tr, va, year in folds:
        y = blocks[target]
        predict = fit_fn(blocks["ar"][tr], blocks["fin"][tr], meta.iloc[tr], y[tr], seed)
        p = clip_pred(predict(blocks["ar"][va], blocks["fin"][va], meta.iloc[va]))
        ref = np.full(len(va), y[tr].mean())
        per[year] = score(y[va], p, ref)
        ys.append(y[va])
        ps.append(p)
        rs.append(ref)
        ix.append(va)
        yr.append(np.full(len(va), year))
    pooled = score(np.concatenate(ys), np.concatenate(ps), np.concatenate(rs))
    pooled.update(idx=np.concatenate(ix), pred=np.concatenate(ps), ref=np.concatenate(rs), year=np.concatenate(yr))
    return per, pooled


def flat(ar, fin):
    return np.hstack([ar, fin.reshape(len(fin), -1)]).astype(np.float64)


def clip_pred(p):
    return np.clip(np.asarray(p, float), -CLIP, CLIP)


def bounds(x, axis=0):
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(x, [1, 99], axis=axis, keepdims=True)
    return np.where(np.isnan(lo), -np.inf, lo), np.where(np.isnan(hi), np.inf, hi)


def winsor(x, b):
    return np.clip(x, b[0], b[1])


def fit_zero(ar, fin, meta, y, seed):
    return lambda a, f, m: np.zeros(len(a))


def fit_last(ar, fin, meta, y, seed):
    return lambda a, f, m: a[:, -1].astype(np.float64)


def fit_mean_exp(ar, fin, meta, y, seed):
    return lambda a, f, m: m["mean_known"].to_numpy(float)


def fit_mean8(ar, fin, meta, y, seed):
    return lambda a, f, m: a.mean(axis=1).astype(np.float64)


def fit_ar_ols(ar, fin, meta, y, seed):
    w = np.linalg.lstsq(np.c_[np.ones(len(ar)), ar], y, rcond=None)[0]
    return lambda a, f, m: np.c_[np.ones(len(a)), a] @ w


def fit_ridge(ar, fin, meta, y, seed):
    x = flat(ar, fin)
    b = bounds(x)
    m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))
    m.fit(winsor(x, b), y)
    return lambda a, f, mt: m.predict(winsor(flat(a, f), b))


def fit_lgbm(ar, fin, meta, y, seed):
    x = flat(ar, fin)
    b = bounds(x)
    x = winsor(x, b)
    o = meta["origin_ts"].argsort(kind="stable").to_numpy()
    k = len(o) - max(1, int(0.15 * len(o)))
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, n_jobs=8, random_state=seed, verbose=-1)
    m.fit(x[o[:k]], y[o[:k]], eval_X=x[o[k:]], eval_y=y[o[k:]], callbacks=[lgb.early_stopping(50, verbose=False)])
    return lambda a, f, mt: m.predict(winsor(flat(a, f), b))


def fit_consensus_only(ar, fin, meta, y, seed):
    mu = float(np.mean(y))
    return lambda a, f, m: np.full(len(a), mu)


BASELINES = {"zero": fit_zero, "last": fit_last, "mean_exp": fit_mean_exp, "mean8": fit_mean8, "ar_ols": fit_ar_ols, "ridge": fit_ridge, "lgbm": fit_lgbm, "consensus_only": fit_consensus_only}
