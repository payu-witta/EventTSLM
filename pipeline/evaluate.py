import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COMMON_LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 2)


def at_levels(q, levels, targets):
    # linear interpolation along the quantile axis, nan where the model's levels don't cover a target
    out = np.full(q.shape[:-1] + (len(targets),), np.nan, dtype=np.float64)
    for i, t in enumerate(targets):
        j = np.searchsorted(levels, t)
        if j < len(levels) and np.isclose(levels[j], t):
            out[..., i] = q[..., j]
        elif 0 < j < len(levels):
            w = (t - levels[j - 1]) / (levels[j] - levels[j - 1])
            out[..., i] = q[..., j - 1] * (1 - w) + q[..., j] * w
    return out


def losses(windows, levels, q, horizons):
    levels = np.asarray(levels, dtype=np.float64)
    k = np.flatnonzero(np.isclose(levels, 0.5))
    assert len(k) == 1, "levels must include 0.5"
    y0 = windows["context"][:, -1].astype(np.float64)
    assert q.shape[0] == len(y0) and q.shape[1] >= max(horizons)
    rows = []
    for h in horizons:
        true = windows["target"][:, h - 1] / y0 - 1
        pred = q[:, h - 1, k[0]] / y0 - 1
        qc = at_levels(q[:, h - 1, :].astype(np.float64), levels, COMMON_LEVELS) / y0[:, None] - 1
        d = true[:, None] - qc
        pin = np.mean(np.maximum(COMMON_LEVELS * d, (COMMON_LEVELS - 1) * d), axis=1)
        rows.append(pd.DataFrame({"ticker": windows["ticker"], "origin": windows["origin"], "h": h, "true": true, "pred": pred, "abs_err": np.abs(pred - true), "zero_err": np.abs(true), "pinball": pin}))
    return pd.concat(rows, ignore_index=True)


def cross_ic(g, min_assets=10):
    ics = []
    for _, x in g.groupby("origin"):
        if len(x) >= min_assets and x["pred"].nunique() > 1:
            ics.append(spearmanr(x["pred"], x["true"]).statistic)
    return np.array(ics)


def summarize(df):
    out = []
    for h, g in df.groupby("h"):
        called = (g["pred"] != 0) & (g["true"] != 0)
        hit = (np.sign(g["pred"][called]) == np.sign(g["true"][called])).mean() if called.any() else np.nan
        ic = cross_ic(g)
        out.append({"h": h, "n": len(g), "origins": g["origin"].nunique(), "tickers": g["ticker"].nunique(), "mae_ret": g["abs_err"].mean(), "mase_rel": g["abs_err"].mean() / g["zero_err"].mean(), "hit_rate": hit, "up_rate": (g["true"] > 0).mean(), "pinball": g["pinball"].mean(), "ic": ic.mean() if len(ic) else np.nan, "ic_origins": len(ic)})
    return pd.DataFrame(out)


def paired_bootstrap(a, b, col, block, n=2000, seed=0):
    # moving block bootstrap over origins, since overlapping horizons make per-origin losses autocorrelated
    m = a.merge(b, on=["ticker", "origin", "h"], suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b), "models must be scored on identical windows"
    d = (m[col + "_a"] - m[col + "_b"]).groupby(m["origin"]).mean().sort_index().to_numpy()
    t = len(d)
    block = min(block, t)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t - block + 1, size=(n, -(-t // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :t]
    boots = d[idx].mean(axis=1)
    return {"diff": d.mean(), "lo": np.quantile(boots, 0.025), "hi": np.quantile(boots, 0.975), "origins": t}


def calendar_bootstrap(d, dates, sessions, block, n=5000, seed=0, levels=(0.95, 1 - 0.05 / 3)):
    # blocks run over the full calendar so empty dates count; ratio of sums keeps event weighting
    d = np.asarray(d, dtype=np.float64)
    pos = sessions.get_indexer(pd.DatetimeIndex(dates))
    if (pos < 0).any():
        raise ValueError("row dates must all be in sessions")
    t = len(sessions)
    s = np.bincount(pos, weights=d, minlength=t)
    c = np.bincount(pos, minlength=t)
    block = min(block, t)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t - block + 1, size=(n, -(-t // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :t]
    cnt = c[idx].sum(axis=1)
    keep = cnt > 0
    boots = s[idx].sum(axis=1)[keep] / cnt[keep]
    out = {"diff": d.mean(), "se": boots.std(ddof=1), "events": len(d), "sessions": t, "block": block, "resamples": int(keep.sum()), "dropped": int(n - keep.sum())}
    for lv in levels:
        a = (1 - lv) / 2
        out[f"lo_{lv:.4f}"] = np.quantile(boots, a)
        out[f"hi_{lv:.4f}"] = np.quantile(boots, 1 - a)
    return out


def interval_stats(windows, levels, q, horizons, lo=0.1, hi=0.9):
    levels = np.asarray(levels, dtype=np.float64)
    y0 = windows["context"][:, -1].astype(np.float64)
    assert q.shape[0] == len(y0) and q.shape[1] >= max(horizons)
    rows = []
    for h in horizons:
        true = windows["target"][:, h - 1] / y0 - 1
        raw = q[:, h - 1, :].astype(np.float64)
        ql, qh = (at_levels(np.sort(raw, axis=-1), levels, [lo, hi]) / y0[:, None] - 1).T
        cover = ((true >= ql) & (true <= qh)).astype(np.float64)
        cover[np.isnan(ql) | np.isnan(qh)] = np.nan
        crossed = (np.diff(raw, axis=-1) < 0).any(axis=-1).astype(np.float64)
        rows.append(pd.DataFrame({"ticker": windows["ticker"], "origin": windows["origin"], "h": h, "cover": cover, "width": qh - ql, "crossed": crossed}))
    return pd.concat(rows, ignore_index=True)
