import hashlib

import numpy as np
import pandas as pd

from pipeline.events import cal


def is_earnings(ev):
    # An Item 2.02 cohort proxy, not a semantic classifier for new quarterly
    # earnings: historical recasts and other financial disclosures can qualify.
    items = ev["items"].fillna("").str.split(",").map(lambda values: "2.02" in {v.strip() for v in values})
    return (ev["event_type"] == "8-K") & items


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def utc(s):
    return pd.DatetimeIndex(s).tz_convert("UTC").tz_localize(None).as_unit("ns").to_numpy()


def aggregate(f):
    # f has one row per usable filing, "row" points into the filing embedding matrix
    f = f.sort_values(["ticker", "origin", "available_at", "accession"]).reset_index(drop=True)
    g = f.groupby(["ticker", "origin"], sort=True)
    ex = g.agg(n=("accession", "size"), first_avail=("available_at", "min"), latest_avail=("available_at", "max"), exhibit=("exhibit", "mean"), tokens=("ntok", "sum"), accessions=("accession", ";".join), shas=("sha", lambda x: ";".join(sorted(x)))).reset_index()
    ex["close"] = pd.DatetimeIndex(cal.closes.loc[pd.DatetimeIndex(ex["origin"])]).tz_convert("UTC").as_unit("ns")
    ex["minutes"] = (ex["close"] - ex["latest_avail"]).dt.total_seconds() / 60
    if (ex["minutes"] < 0).any():
        raise ValueError("a filing is used at a session that closed before it was available")
    ex["id"] = ex["ticker"] + "-" + ex["origin"].dt.strftime("%Y-%m-%d")
    ex["content"] = ex["shas"].map(sha)
    row = f["row"].to_numpy()
    return ex, [row[g.indices[k]] for k in zip(ex["ticker"], ex["origin"])]


def chunk_sequences(chunks, counts, groups, cap):
    counts = np.asarray(counts)
    stored = np.array([len(c) for c in chunks])
    bad = np.flatnonzero((stored < np.minimum(counts, cap)) | (stored > counts))
    if len(bad):
        i = bad[0]
        raise ValueError(f"document {i} stores {stored[i]} of {counts[i]} chunks, need all of them or at least {cap}")
    x = np.zeros((len(groups), cap, chunks[0].shape[1]), np.float32)
    n = np.zeros(len(groups), int)
    for i, g in enumerate(groups):
        s = np.concatenate([chunks[j] for j in g])[:cap]
        x[i, :len(s)] = s
        n[i] = len(s)
    return x, np.arange(cap) < n[:, None], np.array([counts[g].sum() for g in groups])


def metadata(ex):
    return np.c_[np.log1p(ex["n"]), np.log1p(ex["minutes"]), ex["exhibit"], np.log1p(ex["tokens"])].astype(np.float64)


def standardize(u, fit):
    mu = u[fit].mean(axis=0)
    sd = u[fit].std(axis=0)
    # a constant feature would divide by zero, it just gets centered
    sd = np.where(sd > 0, sd, 1.0)
    return ((u - mu) / sd).astype(np.float32), {"mean": mu.tolist(), "std": sd.tolist()}


def price_windows(closes, tickers, origins, context_len, horizon):
    pos = closes.index.get_indexer(pd.DatetimeIndex(origins))
    col = closes.columns.get_indexer(pd.Index(tickers))
    if (pos < 0).any() or (col < 0).any():
        raise ValueError("origins and tickers must be in closes")
    x = closes.to_numpy(np.float64)
    ok = (pos >= context_len - 1) & (pos + horizon < len(x))
    i = np.clip(pos, context_len - 1, len(x) - horizon - 1)
    ctx = x[i[:, None] + np.arange(1 - context_len, 1), col[:, None]]
    tgt = x[i[:, None] + np.arange(1, horizon + 1), col[:, None]]
    # no forward fill: any missing or non-positive close drops the example
    ok &= (np.isfinite(ctx) & (ctx > 0)).all(axis=1) & (np.isfinite(tgt) & (tgt > 0)).all(axis=1)
    return ctx.astype(np.float32), tgt.astype(np.float32), ok


def assign_splits(origins, bounds):
    o = pd.DatetimeIndex(origins)
    out = np.full(len(o), "", dtype=object)
    for k, (a, b) in bounds.items():
        out[(o >= pd.Timestamp(a)) & (o <= pd.Timestamp(b))] = k
    return out


def check_label_gaps(sessions, origins, split, bounds, horizon):
    # every label of a split must end before the next split's first session
    pos = sessions.get_indexer(pd.DatetimeIndex(origins))
    names = list(bounds)
    for k, nxt in zip(names, names[1:]):
        start = sessions.searchsorted(pd.Timestamp(bounds[nxt][0]))
        m = split == k
        if m.any() and pos[m].max() + horizon >= start:
            raise ValueError(f"{k} labels reach into {nxt}")


def donor_candidates(ex, window_days):
    close = utc(ex["close"])
    latest = utc(ex["latest_avail"])
    tick = ex["ticker"].to_numpy()
    split = ex["split"].to_numpy()
    content = ex["content"].to_numpy()
    lag = np.timedelta64(window_days, "D")
    out = []
    for i in range(len(ex)):
        # donor text must be public by the recipient's close and at most window_days old
        ok = (split == split[i]) & (tick != tick[i]) & (latest <= close[i]) & (latest >= close[i] - lag) & (content != content[i])
        out.append(np.flatnonzero(ok))
    return out


def draw_donors(cands, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(c) if len(c) else -1 for c in cands])
