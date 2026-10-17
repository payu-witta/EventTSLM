import numpy as np
import pandas as pd
import exchange_calendars as xc

cal = xc.get_calendar("XNYS")


def first_origin(avail):
    closes = cal.closes
    i = closes.searchsorted(pd.DatetimeIndex(avail).as_unit("ns"), side="left")
    ok = i < len(closes)
    out = np.full(len(i), np.datetime64("NaT", "ns"), "datetime64[ns]")
    out[ok] = closes.index.values[i[ok]]
    return out


def load_events(path, tickers=None):
    df = pd.read_parquet(path)
    a = pd.DatetimeIndex(df["available_at"])
    if a.tz is None:
        raise ValueError("available_at must be timezone aware")
    df = df.assign(available_at=a.tz_convert("UTC").as_unit("ns"))
    if tickers is not None:
        df = df[df["ticker"].isin(tickers)]
    df = df.drop_duplicates("event_id").sort_values(["available_at", "ticker", "event_id"]).reset_index(drop=True)
    df["origin"] = first_origin(df["available_at"])
    return df[df["origin"].notna()].reset_index(drop=True)


def check_causal(ev):
    i = cal.closes.index.get_indexer(pd.DatetimeIndex(ev["origin"]))
    if (i < 0).any():
        raise ValueError("origin is not a session")
    late = pd.DatetimeIndex(ev["available_at"]) > pd.DatetimeIndex(cal.closes.iloc[i])
    if late.any():
        raise ValueError(f"{int(late.sum())} events are used at a session that closed before they were available")


def shuffle_within_session(ev, rng):
    t = ev["ticker"].to_numpy().copy()
    for idx in ev.groupby("origin").indices.values():
        t[idx] = rng.permutation(t[idx])
    return ev.assign(ticker=t)


def mismatch_tickers(ev, tickers, rng):
    if len(tickers) < 2:
        raise ValueError("need at least two tickers")
    p = rng.permutation(np.asarray(tickers, dtype=object))
    return ev.assign(ticker=ev["ticker"].map(dict(zip(p, np.roll(p, 1)))))


def delay_events(ev, k):
    # forward only: a negative k would show events before they happened
    if k < 0:
        raise ValueError("k must be >= 0")
    closes = cal.closes
    i = closes.index.get_indexer(pd.DatetimeIndex(ev["origin"]))
    j = i + k
    if (j >= len(closes)).any():
        raise ValueError("shift runs past the end of the calendar")
    gap = pd.to_timedelta(closes.iloc[j].values - closes.iloc[i].values)
    return ev.assign(available_at=ev["available_at"] + gap, origin=closes.index.values[j])
