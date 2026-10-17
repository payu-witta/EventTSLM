import numpy as np
import pandas as pd
import exchange_calendars as xc
from numpy.lib.stride_tricks import sliding_window_view


def sessions(start, end):
    s = xc.get_calendar("XNYS").sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return pd.DatetimeIndex(s, name="date").as_unit("ns")


def load_closes(path):
    df = pd.read_parquet(path)
    return df.reindex(sessions(df.index.min(), df.index.max())).astype("float64")


def origins(closes, start, end, stride):
    idx = closes.index
    return idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))][::stride]


def make_windows(closes, origins, context_len, horizon, max_nan=0.1):
    closes = closes.sort_index(axis=1)
    origins = pd.DatetimeIndex(origins).sort_values()
    pos = closes.index.get_indexer(origins)
    if (pos < 0).any():
        raise ValueError("origins must be sessions present in closes")
    # nan padding so early origins and the last origins get a full-size (mostly nan) window
    xp = np.pad(closes.to_numpy(np.float32), ((context_len - 1, horizon), (0, 0)), constant_values=np.nan)
    ctx = sliding_window_view(xp, context_len, axis=0)[pos]
    tgt = sliding_window_view(xp, horizon, axis=0)[pos + context_len]
    ok = ~np.isnan(ctx[:, :, -1]) & ~np.isnan(tgt).any(axis=2) & (np.isnan(ctx).mean(axis=2) <= max_nan)
    o, k = np.nonzero(ok)
    return {
        "context": ctx[o, k],
        "target": tgt[o, k],
        "ticker": np.array(closes.columns, dtype=object)[k],
        "origin": origins.values.astype("datetime64[ns]")[o]
    }


def split_origins(closes, origins, horizon, val_start="2020-01-01", test_start="2022-01-01"):
    idx = closes.index
    pos = idx.get_indexer(origins)
    vs = idx.searchsorted(pd.Timestamp(val_start))
    ts = idx.searchsorted(pd.Timestamp(test_start))
    return {
        "train": origins[pos + horizon < vs],
        "val": origins[(pos >= vs) & (pos + horizon < ts)],
        "test": origins[pos >= ts]
    }
