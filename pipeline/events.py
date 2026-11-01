import numpy as np
import pandas as pd
import exchange_calendars as xc

cal = xc.get_calendar("XNYS")


def aware_times(values, name):
    times = pd.DatetimeIndex(values)
    if times.tz is None or times.isna().any():
        raise ValueError(f"{name} must contain non-null timezone-aware timestamps")
    return times.tz_convert("UTC").as_unit("ns")


def first_origin(avail):
    closes = cal.closes
    i = closes.searchsorted(aware_times(avail, "available_at"), side="left")
    ok = i < len(closes)
    out = np.full(len(i), np.datetime64("NaT", "ns"), "datetime64[ns]")
    out[ok] = closes.index.values[i[ok]]
    return out


def load_events(path, tickers=None):
    df = pd.read_parquet(path)
    a = aware_times(df["available_at"], "available_at")
    df = df.assign(available_at=a)
    if tickers is not None:
        df = df[df["ticker"].isin(tickers)]
    if df[["ticker", "event_id"]].isna().any().any():
        raise ValueError("ticker and event_id must not be null")
    if "accepted_at" in df:
        accepted = aware_times(df["accepted_at"], "accepted_at")
        if (pd.DatetimeIndex(df["available_at"]) < accepted).any():
            raise ValueError("available_at precedes SEC accepted_at")
    duplicates = df[df["event_id"].duplicated(False)]
    if duplicates.drop_duplicates().event_id.duplicated().any():
        raise ValueError("conflicting rows share an event_id; audit before deduplication")
    df = df.drop_duplicates("event_id").sort_values(["available_at", "ticker", "event_id"]).reset_index(drop=True)
    df["origin"] = first_origin(df["available_at"])
    return df[df["origin"].notna()].reset_index(drop=True)


def check_causal(ev):
    i = cal.closes.index.get_indexer(pd.DatetimeIndex(ev["origin"]))
    if (i < 0).any():
        raise ValueError("origin is not a session")
    late = aware_times(ev["available_at"], "available_at") > pd.DatetimeIndex(cal.closes.iloc[i])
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
