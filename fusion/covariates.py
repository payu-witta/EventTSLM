import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from pipeline.events import check_causal


def daily_features(ev, x, sessions, tickers):
    check_causal(ev)
    x = np.asarray(x, dtype=np.float64)
    ti = pd.Index(tickers).get_indexer(ev["ticker"])
    si = pd.DatetimeIndex(sessions).get_indexer(pd.DatetimeIndex(ev["origin"]))
    ok = (ti >= 0) & (si >= 0)
    out = np.zeros((len(sessions), len(tickers), x.shape[1] + 1))
    np.add.at(out, (si[ok], ti[ok]), np.c_[x[ok], np.ones(ok.sum())])
    out[:, :, :-1] /= np.maximum(out[:, :, -1:], 1)
    return out.astype(np.float32)


def past_covariates(daily, sessions, tickers, windows, context_len):
    pos = pd.DatetimeIndex(sessions).get_indexer(pd.DatetimeIndex(windows["origin"]))
    ti = pd.Index(tickers).get_indexer(windows["ticker"])
    if (pos < 0).any() or (ti < 0).any():
        raise ValueError("window origins and tickers must be in sessions and tickers")
    xp = np.pad(daily, ((context_len - 1, 0), (0, 0), (0, 0)))
    return sliding_window_view(xp, context_len, axis=0)[pos, ti]


class Covariates:
    name = "covariates"
    kind = "covariates"

    def __init__(self, context_len):
        self.context_len = context_len

    # per-session mean of the event vectors plus a count, as (N, K, L) channels aligned with each context window
    def __call__(self, ev, x, sessions, tickers, windows):
        return past_covariates(daily_features(ev, x, sessions, tickers), sessions, tickers, windows, self.context_len)
